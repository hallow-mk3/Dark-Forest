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

// ---------------------------------------------------------------------------
// 3-Qubit Repetition Code: 4-Byte Fast LUT Decoder + Slow Autograd Drift Loop
// ---------------------------------------------------------------------------

/// Recovery bitmasks on 3 qubits `(q0=bit2, q1=bit1, q2=bit0)`:
/// - `0b000`: `III`
/// - `0b100`: `XII` (flip q0)
/// - `0b010`: `IXI` (flip q1)
/// - `0b001`: `IIX` (flip q2)
/// - `0b110`: `XXI` (correlated q0-q1 flip)
/// - `0b011`: `IXX` (correlated q1-q2 flip)
pub const MASK_III: u8 = 0b000;
pub const MASK_XII: u8 = 0b100;
pub const MASK_IXI: u8 = 0b010;
pub const MASK_IIX: u8 = 0b001;
pub const MASK_XXI: u8 = 0b110;
pub const MASK_IXX: u8 = 0b011;

/// Compute the 2-bit repetition-code syndrome `s ∈ 0..4` from a 3-bit readout
/// `bits = (q0 << 2) | (q1 << 1) | q2`:
/// - bit 1 of `s`: parity `q0 ^ q1` (`S_1 = Z_0 Z_1`)
/// - bit 0 of `s`: parity `q1 ^ q2` (`S_2 = Z_1 Z_2`)
///
/// Mapping:
/// - `s = 0` (`00`): `III` (or `XXX`)
/// - `s = 2` (`10`): `XII` or `IXX`
/// - `s = 3` (`11`): `IXI` or `XIX`
/// - `s = 1` (`01`): `IIX` or `XXI`
#[inline]
pub fn syndrome_3q(bits: u8) -> usize {
    let q0 = (bits >> 2) & 1;
    let q1 = (bits >> 1) & 1;
    let q2 = bits & 1;
    let s1 = q0 ^ q1;
    let s2 = q1 ^ q2;
    ((s1 << 1) | s2) as usize
}

/// Tiny, deterministic, zero-allocation **Fast Loop** 3-qubit QEC decoder.
///
/// Entire state is a 4-byte lookup table `lut: [u8; 4]` mapping each 2-bit
/// syndrome to a 3-bit Pauli recovery mask. Zero floating-point ops, zero
/// autograd, sub-nanosecond execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fast3QubitLUTDecoder {
    /// Indexed by `syndrome_3q(bits)` (`0..4`).
    pub lut: [u8; 4],
}

impl Fast3QubitLUTDecoder {
    /// Textbook Majority-Vote / Minimum-Weight LUT (assumes independent errors).
    pub const fn majority_vote() -> Self {
        Self {
            lut: [MASK_III, MASK_IIX, MASK_XII, MASK_IXI],
        }
    }

    /// Receive an updated 4-byte LUT from the slow autograd loop.
    #[inline]
    pub fn update_lut(&mut self, new_lut: [u8; 4]) {
        self.lut = new_lut;
    }

    /// Decode a 3-bit noisy readout in O(1) (2 XORs + 1 table lookup + 1 XOR),
    /// returning the corrected 3-bit logical codeword (`0b000` or `0b111`).
    #[inline]
    pub fn decode(&self, bits: u8) -> u8 {
        let s = syndrome_3q(bits);
        bits ^ self.lut[s]
    }
}

/// Physical 3-qubit correlated bit-flip error probabilities for one time window:
/// `[p_id, p_x0, p_x1, p_x2, p_01, p_12]` (sum = 1).
#[derive(Debug, Clone, Copy)]
pub struct NoiseRegime3Q {
    pub p_x0: f32,
    pub p_x1: f32,
    pub p_x2: f32,
    pub p_01: f32,
    pub p_12: f32,
}

impl NoiseRegime3Q {
    /// Exact 8-outcome bitstring probability distribution `P(bits | |000>)`
    /// indexed by `bits ∈ 0..8`.
    pub fn probs_from_zero(&self) -> [f32; 8] {
        let p_err = self.p_x0 + self.p_x1 + self.p_x2 + self.p_01 + self.p_12;
        let p_id = (1.0 - p_err).max(0.0);
        let mut p = [0.0f32; 8];
        p[MASK_III as usize] = p_id;
        p[MASK_XII as usize] = self.p_x0;
        p[MASK_IXI as usize] = self.p_x1;
        p[MASK_IIX as usize] = self.p_x2;
        p[MASK_XXI as usize] = self.p_01;
        p[MASK_IXX as usize] = self.p_12;
        p
    }

    /// Exact Bayes-optimal (oracle) 4-byte LUT for this noise regime.
    pub fn oracle_lut(&self) -> [u8; 4] {
        let rec_s1 = if self.p_x2 >= self.p_01 {
            MASK_IIX
        } else {
            MASK_XXI
        };
        let rec_s2 = if self.p_x0 >= self.p_12 {
            MASK_XII
        } else {
            MASK_IXX
        };
        [MASK_III, rec_s1, rec_s2, MASK_IXI]
    }
}

/// Time-varying 3-qubit correlated noise schedule across 3 distinct hardware
/// phases:
/// - Phase 1 (`0..T/3`): independent-dominated noise
/// - Phase 2 (`T/3..2T/3`): Q0-Q1 correlated crosstalk burst (`XXI`)
/// - Phase 3 (`2T/3..T`): Q1-Q2 correlated crosstalk burst (`IXX`)
pub fn drifting_3q_noise_schedule(step: usize, total_steps: usize) -> NoiseRegime3Q {
    let t1 = total_steps / 3;
    let t2 = (2 * total_steps) / 3;
    if step < t1 {
        NoiseRegime3Q {
            p_x0: 0.06,
            p_x1: 0.06,
            p_x2: 0.06,
            p_01: 0.01,
            p_12: 0.01,
        }
    } else if step < t2 {
        NoiseRegime3Q {
            p_x0: 0.02,
            p_x1: 0.02,
            p_x2: 0.02,
            p_01: 0.18,
            p_12: 0.01,
        }
    } else {
        NoiseRegime3Q {
            p_x0: 0.02,
            p_x1: 0.02,
            p_x2: 0.02,
            p_01: 0.01,
            p_12: 0.18,
        }
    }
}

/// **Slow Loop** autograd 3-qubit correlated-noise tracker.
///
/// Learns the 6-channel physical error distribution `[p_id, p_x0, p_x1, p_x2, p_01, p_12]`
/// directly from observed 8-outcome bitstring counts via Dark Forest's `Value`
/// autograd (`softmax` + `shot_nll_loss`) and synthesizes the optimal 4-byte LUT
/// for `Fast3QubitLUTDecoder`.
pub struct Slow3QubitDriftTracker {
    /// Unconstrained `[1, 6]` logits for `[III, XII, IXI, IIX, XXI, IXX]`.
    logits: Value,
    opt: AdamW,
    steps_per_window: usize,
}

impl Slow3QubitDriftTracker {
    pub fn new(lr: f32, steps_per_window: usize) -> Result<Self> {
        // Initialize near independent-noise prior
        let logits = Value::leaf(Tensor::from_vec(
            vec![2.0, -0.5, -0.5, -0.5, -2.0, -2.0],
            vec![1, 6],
        )?);
        let opt = AdamW::new(lr, 0.7, 0.99, 1e-8, 0.0);
        Ok(Self {
            logits,
            opt,
            steps_per_window: steps_per_window.max(1),
        })
    }

    /// Current estimated error probabilities `[p_id, p_x0, p_x1, p_x2, p_01, p_12]`.
    pub fn current_probs(&self) -> Result<[f32; 6]> {
        let p = self.logits.softmax()?.tensor().to_vec();
        Ok([p[0], p[1], p[2], p[3], p[4], p[5]])
    }

    /// Derive the Bayes-optimal 4-byte recovery LUT from the current learned model.
    pub fn derive_lut(&self) -> Result<[u8; 4]> {
        let p = self.current_probs()?;
        let (_p_id, p_x0, _p_x1, p_x2, p_01, p_12) = (p[0], p[1], p[2], p[3], p[4], p[5]);
        let rec_s1 = if p_x2 >= p_01 { MASK_IIX } else { MASK_XXI };
        let rec_s2 = if p_x0 >= p_12 { MASK_XII } else { MASK_IXX };
        Ok([MASK_III, rec_s1, rec_s2, MASK_IXI])
    }

    /// Ingest a window of 8-outcome bitstring counts `counts_8[0..8]` observed
    /// on calibration shots prepared in `|000>`, take `steps_per_window` autograd
    /// updates, and return the updated 4-byte LUT for the fast decoder.
    pub fn observe_window_and_update(&mut self, counts_8: &[u32; 8]) -> Result<[u8; 4]> {
        // Extract counts matching the 6 supported Pauli error channels:
        // [III(0), XII(4), IXI(2), IIX(1), XXI(6), IXX(3)]
        let c6 = [
            counts_8[MASK_III as usize],
            counts_8[MASK_XII as usize],
            counts_8[MASK_IXI as usize],
            counts_8[MASK_IIX as usize],
            counts_8[MASK_XXI as usize],
            counts_8[MASK_IXX as usize],
        ];
        let params = [self.logits.clone()];

        for _ in 0..self.steps_per_window {
            self.opt.zero_grad(&params);
            let probs = self.logits.softmax()?.reshape(vec![6])?;
            let loss = shot_nll_loss(&probs, &c6)?;
            loss.backward();
            self.opt.step(&params, Some(5.0));
        }

        self.derive_lut()
    }
}
