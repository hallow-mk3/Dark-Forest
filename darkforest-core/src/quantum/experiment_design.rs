//! Differentiable Optimal Experiment Design (Classical Fisher Information Matrix
//! & Active Probing) for Noisy Quantum Hardware.
//!
//! Real QPU shots are expensive. Given a current parameter estimate `θ` and a
//! pool of candidate experimental circuits `ξ = (probe_state, time_steps, basis)`,
//! Dark Forest uses reverse-mode autograd to compute the exact per-shot Classical
//! Fisher Information Matrix (FIM):
//!
//! `I_{ab}(θ; ξ) = Σ_k (1 / p_k(θ; ξ)) · (∂p_k / ∂θ_a) · (∂p_k / ∂θ_b)`
//!
//! and selects the next circuit maximizing **D-optimal** (`log det(I_accum + I_cand)`)
//! or **trace-optimal** (`Tr(I_cand)`) information gain per shot.

use crate::autograd::Value;
use crate::quantum::adjoint::lindblad_evolve_adjoint;
use crate::quantum::complex::ComplexValue;
use crate::quantum::measurement::{
    measure_basis_probabilities, MeasurementBasis, SingleQubitReadoutModel,
};
use crate::quantum::operators::{pauli_z, sigma_minus, state_one, state_plus, state_plus_i, state_zero};
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// A candidate single-qubit tomography experiment configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidateExperiment {
    pub probe_idx: usize,
    pub time_steps: usize,
    pub basis: MeasurementBasis,
}

/// Compute the exact `P × P` Classical Fisher Information Matrix (FIM) for a
/// discrete outcome probability vector `probs` (`[d]` `Value`) with respect to
/// a list of scalar parameters `params` (`&[Value]`).
///
/// Uses reverse-mode backpropagation once per outcome `k` to extract `∂p_k/∂θ`.
pub fn fisher_information_matrix(probs: &Value, params: &[Value]) -> Result<Vec<Vec<f64>>> {
    let p_vec = probs.tensor().to_vec();
    let d = p_vec.len();
    let n_params = params.len();
    if d == 0 || n_params == 0 {
        return Err(anyhow!(
            "fisher_information_matrix requires non-empty probs and params"
        ));
    }

    let mut fim = vec![vec![0.0f64; n_params]; n_params];
    let eps = 1e-6f64;

    for k in 0..d {
        let pk = (p_vec[k] as f64).max(eps);
        for p in params {
            p.zero_grad();
        }
        let mut seed = vec![0.0f32; d];
        seed[k] = 1.0;
        let seed_t = Tensor::from_vec(seed, probs.shape())?;
        probs.backward_with_grad(&seed_t);

        let grads: Vec<f64> = params.iter().map(|p| p.grad()[0] as f64).collect();
        for a in 0..n_params {
            for b in 0..n_params {
                fim[a][b] += (grads[a] * grads[b]) / pk;
            }
        }
    }
    Ok(fim)
}

/// Add two `P × P` Fisher Information Matrices: `out = A + B`.
pub fn fim_add(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut out = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

/// Trace of a `P × P` Fisher Information Matrix.
pub fn fim_trace(m: &[Vec<f64>]) -> f64 {
    (0..m.len()).map(|i| m[i][i]).sum()
}

/// Log-determinant `ln det(M + ridge * I)` of a symmetric positive semi-definite
/// `P × P` FIM via Cholesky factorization (D-optimality criterion).
pub fn fim_log_det(m: &[Vec<f64>], ridge: f64) -> f64 {
    let n = m.len();
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = m[i][j];
            if i == j {
                sum += ridge;
            }
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = sum.max(1e-12).sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut log_det = 0.0;
    for i in 0..n {
        log_det += 2.0 * l[i][i].ln();
    }
    log_det
}

/// Given the current parameter estimate `(ω_z, γ_1)` and readout model, evaluate
/// the exact Fisher Information Matrix of every candidate `(probe, time_steps, basis)`
/// circuit and return `(best_index, best_score, best_fim)` maximizing D-optimality
/// `ln det(I_accum + I_cand + ridge * I)`.
pub fn select_next_optimal_experiment(
    candidates: &[CandidateExperiment],
    accumulated_fim: &[Vec<f64>],
    est_wz: f32,
    est_g1: f32,
    readout: Option<&SingleQubitReadoutModel>,
    dt: f32,
) -> Result<(usize, f64, Vec<Vec<f64>>)> {
    if candidates.is_empty() {
        return Err(anyhow!("select_next_optimal_experiment requires at least one candidate"));
    }
    let probes = [state_zero(), state_one(), state_plus(), state_plus_i()];

    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_fim = vec![vec![0.0f64; 2]; 2];

    for (idx, cand) in candidates.iter().enumerate() {
        let rho0: &ComplexValue = probes
            .get(cand.probe_idx)
            .ok_or_else(|| anyhow!("invalid probe_idx {}", cand.probe_idx))?;

        let wz = Value::leaf(Tensor::from_vec(vec![est_wz], vec![1])?);
        let g1 = Value::leaf(Tensor::from_vec(vec![est_g1], vec![1])?);

        let rho_t = if cand.time_steps == 0 {
            rho0.clone()
        } else {
            lindblad_evolve_adjoint(
                rho0,
                &[(wz.clone(), pauli_z())],
                &[(g1.clone(), sigma_minus())],
                dt,
                cand.time_steps,
            )?
        };
        let ideal = measure_basis_probabilities(&rho_t, cand.basis)?;
        let probs = match readout {
            Some(rm) => rm.apply(&ideal)?,
            None => ideal,
        };

        let cand_fim = fisher_information_matrix(&probs, &[wz, g1])?;
        let combined = fim_add(accumulated_fim, &cand_fim);
        let score = fim_log_det(&combined, 1e-4);

        if score > best_score {
            best_score = score;
            best_idx = idx;
            best_fim = cand_fim;
        }
    }

    Ok((best_idx, best_score, best_fim))
}
