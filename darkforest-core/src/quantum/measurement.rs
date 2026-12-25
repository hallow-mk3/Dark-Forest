//! Differentiable readout / SPAM error models and finite-shot measurement losses.
//!
//! Real noisy quantum hardware does not return exact expectation values; it
//! produces finite-shot bitstring counts corrupted by asymmetric readout
//! assignment errors `M` (where `M_{i,j} = P(measure i | true state j)`):
//!
//! `p_noisy = M · diag(U ρ U†)`
//!
//! This module enables joint learning of physical open-system dynamics (Hamiltonian
//! + Lindblad rates) AND hardware readout confusion matrices directly from raw
//! experimental bitstring shot counts via negative log-likelihood (NLL).

use crate::autograd::grad_fn::GradFn;
use crate::autograd::tape::is_grad_enabled;
use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::ops::{one_minus, sigmoid};
use crate::quantum::operators::{hadamard, pauli_i};
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Single-qubit Pauli measurement basis (applied via unitary pre-rotation before
/// computational-basis Z readout, matching real hardware tomography protocols).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasurementBasis {
    X,
    Y,
    Z,
}

/// Extract computational-basis Born-rule probabilities `p_k = Re(ρ_{k,k})` from
/// a `[d, d]` density matrix `ρ`, returning a differentiable `[d]` `Value`.
pub fn diagonal_probabilities(rho: &ComplexValue) -> Result<Value> {
    let re_t = rho.re.tensor();
    if re_t.shape.len() != 2 || re_t.shape[0] != re_t.shape[1] {
        return Err(anyhow!(
            "diagonal_probabilities requires square 2D density matrix, got {:?}",
            re_t.shape
        ));
    }
    let d = re_t.shape[0];
    let data = re_t.to_vec();
    let mut diag = Vec::with_capacity(d);
    for i in 0..d {
        diag.push(data[i * d + i]);
    }
    let out = Tensor::from_vec_device(diag, vec![d], re_t.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct DiagGradFn {
        d: usize,
    }
    impl GradFn for DiagGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let mut grad_re = vec![0.0f32; self.d * self.d];
            for i in 0..self.d {
                grad_re[i * self.d + i] = g[i];
            }
            vec![Tensor::from_vec(grad_re, vec![self.d, self.d]).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(DiagGradFn { d }),
        vec![rho.re.clone()],
    ))
}

/// Rotate a single-qubit density matrix `ρ` into the requested Pauli measurement
/// basis (`X`, `Y`, or `Z`) and return its ideal computational-basis probabilities `[p0, p1]`.
pub fn measure_basis_probabilities(
    rho: &ComplexValue,
    basis: MeasurementBasis,
) -> Result<Value> {
    let rotated = match basis {
        MeasurementBasis::Z => rho.clone(),
        MeasurementBasis::X => {
            let h = hadamard();
            h.matmul(rho)?.matmul(&h.dagger()?)?
        }
        MeasurementBasis::Y => {
            // U_y = H · S† maps |+i> -> |0>, |-i> -> |1>
            let s_dag = ComplexValue::from_slices(
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, -1.0],
                vec![2, 2],
            )?;
            let u_y = hadamard().matmul(&s_dag)?;
            u_y.matmul(rho)?.matmul(&u_y.dagger()?)?
        }
    };
    diagonal_probabilities(&rotated)
}

/// Differentiable single-qubit asymmetric readout assignment error model:
///
/// `M = [[1 - p(1|0), p(0|1)], [p(1|0), 1 - p(0|1)]]`
///
/// Parameterized by unconstrained logits `(logit_p10, logit_p01)` mapped through
/// `sigmoid` so `p(1|0), p(0|1) ∈ (0, 1)` and `M` is strictly column-stochastic.
#[derive(Clone)]
pub struct SingleQubitReadoutModel {
    /// Unconstrained logit for `p(1|0)` (false excitation during readout).
    pub logit_p10: Value,
    /// Unconstrained logit for `p(0|1)` (relaxation/false-0 during readout).
    pub logit_p01: Value,
}

impl SingleQubitReadoutModel {
    pub fn new(logit_p10: Value, logit_p01: Value) -> Self {
        Self {
            logit_p10,
            logit_p01,
        }
    }

    /// Create from explicit initial probabilities `(p10, p01)` in `(0, 1)`.
    pub fn from_probs(p10: f32, p01: f32) -> Result<Self> {
        let p10 = p10.clamp(1e-5, 1.0 - 1e-5);
        let p01 = p01.clamp(1e-5, 1.0 - 1e-5);
        let l10 = (p10 / (1.0 - p10)).ln();
        let l01 = (p01 / (1.0 - p01)).ln();
        Ok(Self {
            logit_p10: Value::leaf(Tensor::from_vec(vec![l10], vec![1])?),
            logit_p01: Value::leaf(Tensor::from_vec(vec![l01], vec![1])?),
        })
    }

    pub fn parameters(&self) -> Vec<Value> {
        vec![self.logit_p10.clone(), self.logit_p01.clone()]
    }

    /// Effective `(p(1|0), p(0|1))` probabilities.
    pub fn error_rates(&self) -> Result<(f32, f32)> {
        let p10 = sigmoid(&self.logit_p10)?.tensor().get(0);
        let p01 = sigmoid(&self.logit_p01)?.tensor().get(0);
        Ok((p10, p01))
    }

    /// Apply readout confusion matrix `M` to a `[2]` ideal probability vector
    /// `[p0, p1]`, returning the noisy measurement probabilities `[q0, q1]`.
    pub fn apply(&self, ideal_probs: &Value) -> Result<Value> {
        if ideal_probs.shape() != vec![2] {
            return Err(anyhow!(
                "SingleQubitReadoutModel::apply expects shape [2], got {:?}",
                ideal_probs.shape()
            ));
        }
        let p10 = sigmoid(&self.logit_p10)?;
        let p01 = sigmoid(&self.logit_p01)?;
        let one_m_p10 = one_minus(&p10)?;
        let one_m_p01 = one_minus(&p01)?;

        // Build M as a differentiable [2, 2] Value via basis masks:
        // M = (1 - p10) E00 + p01 E01 + p10 E10 + (1 - p01) E11
        let e00 = Value::leaf(Tensor::from_vec(vec![1.0, 0.0, 0.0, 0.0], vec![2, 2])?);
        let e01 = Value::leaf(Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.0], vec![2, 2])?);
        let e10 = Value::leaf(Tensor::from_vec(vec![0.0, 0.0, 1.0, 0.0], vec![2, 2])?);
        let e11 = Value::leaf(Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0], vec![2, 2])?);

        let m = crate::quantum::ops::mul_scalar_val(&e00, &one_m_p10)?
            .add(&crate::quantum::ops::mul_scalar_val(&e01, &p01)?)?
            .add(&crate::quantum::ops::mul_scalar_val(&e10, &p10)?)?
            .add(&crate::quantum::ops::mul_scalar_val(&e11, &one_m_p01)?)?;

        let p_col = ideal_probs.reshape(vec![2, 1])?;
        m.matmul(&p_col)?.reshape(vec![2])
    }
}

/// General `d × d` multi-qubit differentiable readout confusion matrix.
/// Each column `j` is normalized by `softmax`, ensuring `M_{i,j} >= 0` and
/// `Σ_i M_{i,j} = 1` (exact column-stochasticity).
#[derive(Clone)]
pub struct ReadoutConfusionModel {
    /// Unconstrained `[d, d]` logits (transposed internally so softmax operates on columns).
    pub logits: Value,
}

impl ReadoutConfusionModel {
    pub fn new(logits: Value) -> Result<Self> {
        let s = logits.shape();
        if s.len() != 2 || s[0] != s[1] {
            return Err(anyhow!(
                "ReadoutConfusionModel requires square [d, d] logits, got {:?}",
                s
            ));
        }
        Ok(Self { logits })
    }

    /// Initialize near-identity confusion matrix with diagonal logit `diag_bias`
    /// (e.g. `3.0` gives ~95% readout fidelity for 1 qubit).
    pub fn near_identity(dim: usize, diag_bias: f32) -> Result<Self> {
        let mut data = vec![0.0f32; dim * dim];
        for i in 0..dim {
            data[i * dim + i] = diag_bias;
        }
        let logits = Value::leaf(Tensor::from_vec(data, vec![dim, dim])?);
        Self::new(logits)
    }

    /// Differentiable column-stochastic confusion matrix `M` (`[d, d]`).
    pub fn confusion_matrix(&self) -> Result<Value> {
        // softmax operates over the last dimension (rows), so transpose -> softmax -> transpose
        self.logits.transpose_last_two()?.softmax()?.transpose_last_two()
    }

    /// Apply `p_noisy = M · p_ideal` for a `[d]` probability vector.
    pub fn apply(&self, ideal_probs: &Value) -> Result<Value> {
        let d = self.logits.shape()[0];
        if ideal_probs.shape() != vec![d] {
            return Err(anyhow!(
                "ReadoutConfusionModel::apply expects shape [{}], got {:?}",
                d,
                ideal_probs.shape()
            ));
        }
        let m = self.confusion_matrix()?;
        let col = ideal_probs.reshape(vec![d, 1])?;
        m.matmul(&col)?.reshape(vec![d])
    }
}

/// Differentiable negative log-likelihood (cross-entropy) loss for finite-shot
/// bitstring counts `counts` given predicted outcome probabilities `probs`:
///
/// `L = -(1 / N) Σ_k counts[k] * ln(max(probs[k], 1e-7))`
pub fn shot_nll_loss(probs: &Value, counts: &[u32]) -> Result<Value> {
    let tp = probs.tensor();
    if tp.numel() != counts.len() || counts.is_empty() {
        return Err(anyhow!(
            "shot_nll_loss requires probs.numel() == counts.len() > 0, got {} vs {}",
            tp.numel(),
            counts.len()
        ));
    }
    let total_shots: u32 = counts.iter().sum();
    if total_shots == 0 {
        return Err(anyhow!("shot_nll_loss requires total_shots > 0"));
    }
    let inv_n = 1.0 / (total_shots as f32);
    let p_data = tp.to_vec();
    let eps = 1e-7f32;

    let mut nll = 0.0f32;
    for (&p, &c) in p_data.iter().zip(counts.iter()) {
        if c > 0 {
            nll -= (c as f32) * inv_n * p.max(eps).ln();
        }
    }
    let out = Tensor::from_vec_device(vec![nll], vec![1], tp.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct ShotNllGradFn {
        p_data: Vec<f32>,
        counts: Vec<u32>,
        inv_n: f32,
        shape: Vec<usize>,
    }
    impl GradFn for ShotNllGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.get(0);
            let eps = 1e-7f32;
            let grad_p: Vec<f32> = self
                .p_data
                .iter()
                .zip(self.counts.iter())
                .map(|(&p, &c)| {
                    if c == 0 {
                        0.0
                    } else {
                        -g * (c as f32) * self.inv_n / p.max(eps)
                    }
                })
                .collect();
            vec![Tensor::from_vec(grad_p, self.shape.clone()).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(ShotNllGradFn {
            p_data,
            counts: counts.to_vec(),
            inv_n,
            shape: tp.shape.clone(),
        }),
        vec![probs.clone()],
    ))
}

/// Deterministic seeded finite-shot multinomial sampler for simulating hardware
/// bitstring count experiments.
pub fn sample_shots(probs: &[f32], num_shots: u32, seed: u64) -> Vec<u32> {
    let mut counts = vec![0u32; probs.len()];
    if probs.is_empty() || num_shots == 0 {
        return counts;
    }
    // Simple deterministic SplitMix64 PRNG (zero extra dependencies)
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_f32 = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    };

    let sum: f32 = probs.iter().map(|&p| p.max(0.0)).sum();
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 };

    for _ in 0..num_shots {
        let u = next_f32();
        let mut cdf = 0.0f32;
        let mut chosen = probs.len() - 1;
        for (i, &p) in probs.iter().enumerate() {
            cdf += p.max(0.0) * inv_sum;
            if u < cdf {
                chosen = i;
                break;
            }
        }
        counts[chosen] += 1;
    }
    counts
}

/// Convenience helper: avoid unused import warning on `pauli_i` by exposing
/// computational-basis Z rotation identity when needed.
#[allow(dead_code)]
fn _basis_identity() -> ComplexValue {
    pauli_i()
}
