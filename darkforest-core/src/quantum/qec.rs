//! Differentiable Quantum Error Correction (QEC) & Neural Syndrome Decoder
//! under Correlated Hardware Noise.
//!
//! Implements the 3-qubit Repetition Code (`8×8` density matrix, logical
//! `|0_L> = |000>`, `|1_L> = |111>`, stabilizers `S_1 = Z_0 Z_1 I`, `S_2 = I Z_1 Z_2`)
//! with:
//! - Exact syndrome measurement projectors `Π_s` (`s ∈ {0, 1, 2, 3}`)
//! - Correlated hardware bit-flip + pair-crosstalk Kraus noise channel
//!   (single-qubit `X_0, X_1, X_2` + correlated `X_0 X_1`, `X_1 X_2` bursts)
//! - Textbook Majority-Vote / Minimum-Weight LUT decoder baseline
//! - **`NeuralQECDecoder`**: a differentiable `QuantumMLP` that maps
//!   `[syndrome_one_hot(4), noise_context]` -> a `softmax` recovery distribution
//!   over all 8 Pauli recoveries, trained end-to-end by backpropagating exact
//!   logical state fidelity through the CPTP QEC recovery channel:
//!
//!   `ρ_rec = Σ_{s=0..3} Σ_{r=0..7} w_s[r] · R_r (Π_s ρ_noisy Π_s) R_r†`

use crate::autograd::Value;
use crate::quantum::channel::apply_kraus;
use crate::quantum::complex::ComplexValue;
use crate::quantum::neural_quantum::{select_scalar, QuantumMLP};
use crate::quantum::operators::{density_from_ket, pauli_string};
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Encode an arbitrary single-qubit logical ket `(α|0> + β|1>)` into the
/// 3-qubit repetition code `|ψ_L> = α|000> + β|111>` (`8×8` density matrix).
pub fn encode_repetition_3q(alpha_re: f32, alpha_im: f32, beta_re: f32, beta_im: f32) -> Result<ComplexValue> {
    let mut re = vec![0.0f32; 8];
    let mut im = vec![0.0f32; 8];
    re[0] = alpha_re;
    im[0] = alpha_im;
    re[7] = beta_re;
    im[7] = beta_im;
    density_from_ket(&re, &im)
}

/// The 4 orthogonal syndrome projectors `Π_s` for the 3-qubit repetition code
/// (`S_1 = ZZI`, `S_2 = IZZ`):
/// - `s = 0`: `(+1, +1)` (trivial / `XXX`)
/// - `s = 1`: `(-1, +1)` (`XII` or `IXX`)
/// - `s = 2`: `(-1, -1)` (`IXI` or `XIX`)
/// - `s = 3`: `(+1, -1)` (`IIX` or `XXI`)
pub fn repetition_syndrome_projectors() -> Result<Vec<ComplexValue>> {
    let eye = ComplexValue::eye(8);
    let s1 = pauli_string("ZZI")?;
    let s2 = pauli_string("IZZ")?;

    let mut projs = Vec::with_capacity(4);
    for &(e1, e2) in &[(1.0f32, 1.0f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let p1 = eye.add(&s1.scale_real(e1)?)?.scale_real(0.5)?;
        let p2 = eye.add(&s2.scale_real(e2)?)?.scale_real(0.5)?;
        projs.push(p1.matmul(&p2)?);
    }
    Ok(projs)
}

/// All 8 bit-flip Pauli recovery operators on 3 qubits:
/// `[III, XII, IXI, IIX, XXI, IXX, XIX, XXX]`.
pub fn repetition_recovery_ops() -> Result<Vec<ComplexValue>> {
    let specs = ["III", "XII", "IXI", "IIX", "XXI", "IXX", "XIX", "XXX"];
    specs.iter().map(|s| pauli_string(s)).collect()
}

/// Apply a correlated 3-qubit bit-flip + adjacent-pair crosstalk Kraus channel:
/// - `p_single`: probability of each single-qubit flip `X_0, X_1, X_2`
/// - `p_pair_01`: probability of correlated crosstalk burst `X_0 X_1`
/// - `p_pair_12`: probability of correlated crosstalk burst `X_1 X_2`
pub fn apply_correlated_qec_noise(
    rho: &ComplexValue,
    p_single: f32,
    p_pair_01: f32,
    p_pair_12: f32,
) -> Result<ComplexValue> {
    let p_err = 3.0 * p_single + p_pair_01 + p_pair_12;
    if p_err > 1.0 {
        return Err(anyhow!(
            "total error probability {p_err} exceeds 1.0 in apply_correlated_qec_noise"
        ));
    }
    let p_id = (1.0 - p_err).max(0.0);
    let kraus = vec![
        pauli_string("III")?.scale_real(p_id.sqrt())?,
        pauli_string("XII")?.scale_real(p_single.sqrt())?,
        pauli_string("IXI")?.scale_real(p_single.sqrt())?,
        pauli_string("IIX")?.scale_real(p_single.sqrt())?,
        pauli_string("XXI")?.scale_real(p_pair_01.sqrt())?,
        pauli_string("IXX")?.scale_real(p_pair_12.sqrt())?,
    ];
    apply_kraus(rho, &kraus)
}

/// Textbook Majority-Vote / Minimum-Weight Lookup Table (LUT) QEC decoder:
/// assumes independent single-qubit errors (`s=0 -> III, s=1 -> XII, s=2 -> IXI, s=3 -> IIX`).
pub fn decode_majority_vote_3q(rho_noisy: &ComplexValue) -> Result<ComplexValue> {
    let projs = repetition_syndrome_projectors()?;
    let recoveries = [
        pauli_string("III")?,
        pauli_string("XII")?,
        pauli_string("IXI")?,
        pauli_string("IIX")?,
    ];

    let mut acc: Option<ComplexValue> = None;
    for (pi_s, r_s) in projs.iter().zip(recoveries.iter()) {
        // R_s Π_s ρ Π_s R_s†
        let branch = r_s
            .matmul(pi_s)?
            .matmul(rho_noisy)?
            .matmul(pi_s)?
            .matmul(&r_s.dagger()?)?;
        acc = Some(match acc {
            None => branch,
            Some(s) => s.add(&branch)?,
        });
    }
    Ok(acc.unwrap())
}

/// **Differentiable Neural QEC Syndrome Decoder**:
///
/// Maps `[syndrome_one_hot(4), noise_context(context_dim)]` through a `QuantumMLP`
/// and `softmax` to a probability distribution `w_s[0..8]` over all 8 Pauli
/// recoveries. Trains end-to-end via exact logical state fidelity through the
/// CPTP density-matrix QEC cycle, automatically discovering correlated multi-qubit
/// crosstalk errors that defeat textbook Minimum-Weight / LUT decoders.
#[derive(Clone)]
pub struct NeuralQECDecoder {
    pub net: QuantumMLP,
    pub context_dim: usize,
}

impl NeuralQECDecoder {
    pub fn new(context_dim: usize, hidden_dim: usize, seed: u64) -> Result<Self> {
        let net = QuantumMLP::new(4 + context_dim, hidden_dim, 8, seed)?;
        Ok(Self { net, context_dim })
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.net.parameters()
    }

    /// Apply the differentiable CPTP neural syndrome recovery channel to `rho_noisy`:
    /// `ρ_rec = Σ_{s=0..3} Σ_{r=0..7} w_s[r] · R_r (Π_s ρ_noisy Π_s) R_r†`.
    pub fn decode_channel(
        &self,
        rho_noisy: &ComplexValue,
        noise_context: &[f32],
    ) -> Result<ComplexValue> {
        if noise_context.len() != self.context_dim {
            return Err(anyhow!(
                "expected {} noise context features, got {}",
                self.context_dim,
                noise_context.len()
            ));
        }

        let projs = repetition_syndrome_projectors()?;
        let ops = repetition_recovery_ops()?;
        let mut total: Option<ComplexValue> = None;

        for (s, pi_s) in projs.iter().enumerate() {
            // Projected unnormalized conditional state: Π_s ρ_noisy Π_s
            let rho_s = pi_s.matmul(rho_noisy)?.matmul(pi_s)?;

            // Neural decoder predicts softmax weights over the 8 Pauli recoveries
            let mut feat = vec![0.0f32; 4 + self.context_dim];
            feat[s] = 1.0;
            feat[4..].copy_from_slice(noise_context);
            let x = Value::leaf(Tensor::from_vec(feat, vec![1, 4 + self.context_dim])?);
            let probs = self.net.forward(&x)?.softmax()?; // [1, 8]

            for (r, op_r) in ops.iter().enumerate() {
                let w = select_scalar(&probs, r)?;
                let rec = op_r.matmul(&rho_s)?.matmul(&op_r.dagger()?)?;
                let weighted = rec.scale_real_val(&w)?;
                total = Some(match total {
                    None => weighted,
                    Some(acc) => acc.add(&weighted)?,
                });
            }
        }
        Ok(total.unwrap())
    }
}
