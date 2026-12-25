//! Differentiable Quantum Error Mitigation: Richardson Zero-Noise Extrapolation
//! (ZNE) & Probabilistic Error Cancellation (PEC).
//!
//! Pairs directly with Dark Forest's learned hardware noise models:
//! - **`richardson_zne`**: exact Lagrange-polynomial Richardson extrapolation of
//!   noise-amplified expectations `[E(λ_1), ..., E(λ_m)]` to the zero-noise limit `λ -> 0`.
//! - **`learn_pec_quasi_probabilities`**: uses Dark Forest's autograd to learn the
//!   optimal quasi-probability inverse `E^{-1} ≈ Σ_k q_k P_k (·) P_k` of any learned
//!   Pauli/Lindblad noise channel, returning the quasi-probabilities `q` and exact
//!   sampling overhead `γ = Σ_k |q_k|`.

use crate::autograd::{no_grad, Value};
use crate::optimizer::AdamW;
use crate::quantum::complex::ComplexValue;
use crate::quantum::operators::{pauli_i, pauli_x, pauli_y, pauli_z};
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Compute exact Richardson Zero-Noise Extrapolation (ZNE) weights `c_k` for
/// noise scale factors `lambdas` (`λ_k > 0`, distinct), satisfying:
/// `Σ_k c_k = 1` and `Σ_k c_k λ_k^p = 0` for `p = 1 .. len - 1`.
pub fn richardson_weights(lambdas: &[f32]) -> Result<Vec<f32>> {
    if lambdas.len() < 2 {
        return Err(anyhow!("richardson_weights requires at least 2 noise scales"));
    }
    let m = lambdas.len();
    let mut weights = Vec::with_capacity(m);
    for k in 0..m {
        let mut prod = 1.0f64;
        for j in 0..m {
            if j != k {
                let denom = (lambdas[j] - lambdas[k]) as f64;
                if denom.abs() < 1e-12 {
                    return Err(anyhow!("richardson_weights requires distinct noise scales"));
                }
                prod *= (lambdas[j] as f64) / denom;
            }
        }
        weights.push(prod as f32);
    }
    Ok(weights)
}

/// Extrapolate noisy observable expectations `expectations[k] = <O>(λ_k)` at
/// noise scales `lambdas` to the zero-noise limit `λ -> 0`.
pub fn richardson_zne(lambdas: &[f32], expectations: &[f32]) -> Result<f32> {
    if lambdas.len() != expectations.len() {
        return Err(anyhow!(
            "lambdas length {} != expectations length {}",
            lambdas.len(),
            expectations.len()
        ));
    }
    let w = richardson_weights(lambdas)?;
    Ok(w.iter().zip(expectations.iter()).map(|(c, e)| c * e).sum())
}

/// Learned Probabilistic Error Cancellation (PEC) quasi-probability inverse.
#[derive(Debug, Clone)]
pub struct PecInverse {
    /// Quasi-probabilities `[q_I, q_X, q_Y, q_Z]` (may be negative; sum ≈ 1).
    pub quasi_probs: [f32; 4],
    /// Sampling overhead `γ = Σ_k |q_k| >= 1` (shot variance scales as `γ^2`).
    pub sampling_overhead_gamma: f32,
    /// Residual Frobenius inversion error `Σ_P || E^{-1}(E(P)) - P ||_F^2`.
    pub residual_error: f32,
}

/// Learn the optimal 1-qubit Pauli Probabilistic Error Cancellation (PEC) inverse
/// `E^{-1}(ρ) = Σ_{k=0..3} q_k P_k ρ P_k` for any noisy channel `E` characterized
/// by its outputs on the 4 Pauli basis matrices `[E(I), E(X), E(Y), E(Z)]`.
pub fn learn_pec_quasi_probabilities(
    noisy_pauli_outputs: &[ComplexValue; 4],
    epochs: usize,
) -> Result<PecInverse> {
    let paulis = [pauli_i(), pauli_x(), pauli_y(), pauli_z()];

    let q_vals: Vec<Value> = [1.0f32, 0.0, 0.0, 0.0]
        .iter()
        .map(|&v| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap()))
        .collect();
    let mut opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);

    let mut final_err = 0.0f32;
    for _ in 0..epochs.max(1) {
        opt.zero_grad(&q_vals);
        let mut total_loss: Option<Value> = None;

        for (p_in, ep) in paulis.iter().zip(noisy_pauli_outputs.iter()) {
            // Apply quasi-probability map Σ_k q_k P_k E(P_in) P_k
            let mut inv_ep: Option<ComplexValue> = None;
            for (k, pk) in paulis.iter().enumerate() {
                let conj = pk.matmul(ep)?.matmul(pk)?;
                let scaled = conj.scale_real_val(&q_vals[k])?;
                inv_ep = Some(match inv_ep {
                    None => scaled,
                    Some(acc) => acc.add(&scaled)?,
                });
            }
            let diff_sq = inv_ep.unwrap().sub(p_in)?.frobenius_norm_sq()?;
            total_loss = Some(match total_loss {
                None => diff_sq,
                Some(acc) => acc.add(&diff_sq)?,
            });
        }
        let loss = total_loss.unwrap();
        final_err = loss.tensor().get(0);
        loss.backward();
        opt.step(&q_vals, Some(5.0));
    }

    let quasi_probs = [
        q_vals[0].tensor().get(0),
        q_vals[1].tensor().get(0),
        q_vals[2].tensor().get(0),
        q_vals[3].tensor().get(0),
    ];
    let gamma: f32 = quasi_probs.iter().map(|q| q.abs()).sum();
    Ok(PecInverse {
        quasi_probs,
        sampling_overhead_gamma: gamma,
        residual_error: final_err,
    })
}

/// Apply a learned PEC quasi-probability inverse to a noisy 1-qubit density matrix
/// `rho_noisy` and compute the error-mitigated expectation value `<O>_PEC`.
pub fn apply_pec_expectation(
    rho_noisy: &ComplexValue,
    observable: &ComplexValue,
    pec: &PecInverse,
) -> Result<f32> {
    let paulis = [pauli_i(), pauli_x(), pauli_y(), pauli_z()];
    let val = no_grad(|| {
        let mut acc = 0.0f32;
        for (k, pk) in paulis.iter().enumerate() {
            let rotated = pk.matmul(rho_noisy).unwrap().matmul(pk).unwrap();
            let exp_k = rotated.expectation(observable).unwrap().tensor().get(0);
            acc += pec.quasi_probs[k] * exp_k;
        }
        acc
    });
    Ok(val)
}
