//! Split Fast-Loop / Slow-Loop Architecture for Online Single-Qubit Drift Tracking.
//!
//! Separates real-time execution from gradient-based physics adaptation:
//! - **Fast Loop (`FastSingleQubitDecider`)**: tiny, deterministic, zero-autograd,
//!   zero-allocation state (`p_err`, optimal readout/mitigation weight) updated
//!   periodically by the slow loop. Runs in nanoseconds per shot.
//! - **Slow Loop (`SlowDriftTracker`)**: runs asynchronously on batches of noisy
//!   finite-shot counts using Dark Forest's `Value` autograd (`sigmoid` +
//!   `amplitude_damping_kraus` + `shot_nll_loss`) to track a slowly drifting
//!   physical error rate `p_true(t)` and push updated parameters to the fast loop.

use crate::autograd::Value;
use crate::optimizer::AdamW;
use crate::quantum::channel::{amplitude_damping_kraus, apply_kraus};
use crate::quantum::measurement::{diagonal_probabilities, shot_nll_loss};
use crate::quantum::ops::sigmoid;
use crate::quantum::operators::state_one;
use crate::tensor::Tensor;
use anyhow::Result;

/// Tiny, deterministic, zero-autograd **Fast Loop** state for a single qubit.
/// Holds only the latest physical error estimate pushed by the slow loop.
#[derive(Debug, Clone, Copy)]
pub struct FastSingleQubitDecider {
    /// Current estimated `|1> -> |0>` relaxation probability `p_err ∈ (0, 1)`.
    pub est_error_rate: f32,
}

impl FastSingleQubitDecider {
    pub fn new(initial_error_rate: f32) -> Self {
        Self {
            est_error_rate: initial_error_rate.clamp(1e-4, 1.0 - 1e-4),
        }
    }

    /// Receive an updated error-rate estimate from the slow autograd loop.
    #[inline]
    pub fn update_from_slow_loop(&mut self, new_error_rate: f32) {
        self.est_error_rate = new_error_rate.clamp(1e-4, 1.0 - 1e-4);
    }

    /// Predict the probability `[P(0), P(1)]` of measuring `0` or `1` after
    /// preparing `|1>` under the current fast-loop noise model (zero allocation).
    #[inline]
    pub fn predict_excited_probs(&self) -> [f32; 2] {
        [self.est_error_rate, 1.0 - self.est_error_rate]
    }

    /// Instantaneous zero-allocation readout mitigation of an empirical `<Z>`
    /// expectation value under amplitude damping `p_err`:
    /// `<Z>_noisy = (1 - p) <Z>_ideal + p`  =>  `<Z>_mit = (<Z>_noisy - p) / (1 - p)`.
    #[inline]
    pub fn mitigate_z_expectation(&self, raw_z: f32) -> f32 {
        let p = self.est_error_rate;
        ((raw_z - p) / (1.0 - p).max(1e-4)).clamp(-1.0, 1.0)
    }

    /// Negative log-likelihood per shot of observed `[c0, c1]` counts under the
    /// current fast-loop model (used for held-out evaluation).
    #[inline]
    pub fn eval_nll(&self, counts: [u32; 2]) -> f32 {
        let n = (counts[0] + counts[1]).max(1) as f32;
        let [p0, p1] = self.predict_excited_probs();
        let eps = 1e-7f32;
        -((counts[0] as f32) * p0.max(eps).ln() + (counts[1] as f32) * p1.max(eps).ln()) / n
    }
}

/// **Slow Loop** autograd drift tracker.
///
/// Consumes windows of noisy finite-shot bitstring counts `[c0, c1]` from a
/// single qubit prepared in `|1>`, runs gradient steps through Dark Forest's
/// differentiable `amplitude_damping_kraus` + `shot_nll_loss` graph, and emits
/// the updated physical error rate `p_hat(t)` for the fast loop.
pub struct SlowDriftTracker {
    logit_p: Value,
    opt: AdamW,
    steps_per_window: usize,
    rho1: crate::quantum::ComplexValue,
}

impl SlowDriftTracker {
    pub fn new(initial_p: f32, lr: f32, steps_per_window: usize) -> Result<Self> {
        let p = initial_p.clamp(1e-4, 1.0 - 1e-4);
        let init_logit = (p / (1.0 - p)).ln();
        let logit_p = Value::leaf(Tensor::from_vec(vec![init_logit], vec![1])?);
        let opt = AdamW::new(lr, 0.7, 0.99, 1e-8, 0.0);
        Ok(Self {
            logit_p,
            opt,
            steps_per_window: steps_per_window.max(1),
            rho1: state_one(),
        })
    }

    /// Current estimated error rate `sigmoid(logit_p)`.
    pub fn current_estimate(&self) -> Result<f32> {
        Ok(sigmoid(&self.logit_p)?.tensor().get(0))
    }

    /// Ingest a new window of noisy finite-shot counts `[c0, c1]` (from `|1>`),
    /// take `steps_per_window` autograd updates, and return the updated error rate.
    pub fn observe_window_and_update(&mut self, counts: [u32; 2]) -> Result<f32> {
        let params = [self.logit_p.clone()];
        let counts_slice = [counts[0], counts[1]];

        for _ in 0..self.steps_per_window {
            self.opt.zero_grad(&params);
            let p_val = sigmoid(&self.logit_p)?;
            let kraus = amplitude_damping_kraus(&p_val)?;
            let rho_noisy = apply_kraus(&self.rho1, &kraus)?;
            let probs = diagonal_probabilities(&rho_noisy)?;
            let loss = shot_nll_loss(&probs, &counts_slice)?;
            loss.backward();
            self.opt.step(&params, Some(5.0));
        }

        self.current_estimate()
    }
}

/// Time-varying single-qubit error rate schedule combining smooth slow drift
/// and an optional sudden telegraphic jump (modeling a TLS defect switching in).
pub fn drifting_error_rate(step: usize, total_steps: usize, include_telegraphic_jump: bool) -> f32 {
    let frac = (step as f32) / (total_steps.max(1) as f32);
    // Smooth sinusoidal thermal/flux drift between ~0.06 and ~0.22
    let smooth = 0.14 + 0.08 * (2.0 * std::f32::consts::PI * frac).sin();
    // Optional sudden +0.12 jump at the midpoint (TLS defect switching into resonance)
    let jump = if include_telegraphic_jump && step >= total_steps / 2 {
        0.12
    } else {
        0.0
    };
    (smooth + jump).clamp(0.02, 0.60)
}
