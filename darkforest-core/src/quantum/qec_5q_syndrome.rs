//! Calibration-Free Syndrome-Only Fast/Slow QEC Drift Tracking (5-Qubit Repetition Code).
//!
//! Unlike calibration-based trackers, this slow autograd loop **never measures
//! data qubits or pauses the QPU**. It observes *only* the live 4-bit stabilizer
//! syndrome stream (`s ∈ 0..16`) from a 5-qubit distance-5 repetition code
//! (`|0_L> = |00000>`, `|1_L> = |11111>`), differentiates through the exact
//! 32-error -> 16-syndrome forward model via Dark Forest's `Value` autograd,
//! tracks drifting correlated pair-crosstalk bursts `(p_01, p_12, p_23, p_34)`
//! online, and pushes an updated **16-byte Bayes-optimal LUT (`[u8; 16]`)** to
//! the nanosecond fast decoder.

use crate::autograd::Value;
use crate::optimizer::AdamW;
use crate::quantum::measurement::shot_nll_loss;
use crate::quantum::ops::{one_minus, sigmoid};
use crate::tensor::Tensor;
use anyhow::Result;

/// Compute the 4-bit syndrome `s ∈ 0..16` of a 5-qubit bitstring
/// `bits = (q0<<4)|(q1<<3)|(q2<<2)|(q3<<1)|q4`:
/// - bit 3: `q0 ^ q1`
/// - bit 2: `q1 ^ q2`
/// - bit 1: `q2 ^ q3`
/// - bit 0: `q3 ^ q4`
#[inline]
pub fn syndrome_5q(bits: u8) -> usize {
    let q0 = (bits >> 4) & 1;
    let q1 = (bits >> 3) & 1;
    let q2 = (bits >> 2) & 1;
    let q3 = (bits >> 1) & 1;
    let q4 = bits & 1;
    let s0 = q0 ^ q1;
    let s1 = q1 ^ q2;
    let s2 = q2 ^ q3;
    let s3 = q3 ^ q4;
    ((s0 << 3) | (s1 << 2) | (s2 << 1) | s3) as usize
}

/// Tiny, deterministic, zero-allocation **Fast Loop** 5-qubit QEC decoder.
///
/// Entire state is a 16-byte lookup table `lut: [u8; 16]` mapping each 4-bit
/// syndrome to a 5-bit Pauli recovery mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fast5QubitLUTDecoder {
    pub lut: [u8; 16],
}

impl Fast5QubitLUTDecoder {
    /// Static Minimum-Weight (MWPM / Majority-Vote) 16-byte LUT: for each of the
    /// 16 syndromes, selects the lower-Hamming-weight coset representative
    /// (weight <= 2) assuming independent single-qubit errors.
    pub fn minimum_weight() -> Self {
        let mut lut = [0u8; 16];
        for e in 0u8..32 {
            let s = syndrome_5q(e);
            if e.count_ones() <= 2 {
                lut[s] = e;
            }
        }
        Self { lut }
    }

    /// Receive an updated 16-byte LUT from the slow autograd loop.
    #[inline]
    pub fn update_lut(&mut self, new_lut: [u8; 16]) {
        self.lut = new_lut;
    }

    /// Decode a 5-bit noisy readout in O(1), returning `0b00000` or `0b11111`.
    #[inline]
    pub fn decode(&self, bits: u8) -> u8 {
        let s = syndrome_5q(bits);
        bits ^ self.lut[s]
    }
}

/// Independent single-qubit + adjacent-pair crosstalk error model on 5 qubits:
/// - `p_single`: independent per-qubit bit-flip probability on each of q0..q4
/// - `p_pair[0..4]`: independent adjacent-pair crosstalk burst probabilities
///   for `(q0,q1)`, `(q1,q2)`, `(q2,q3)`, `(q3,q4)`
#[derive(Debug, Clone, Copy)]
pub struct NoiseRegime5Q {
    pub p_single: f32,
    pub p_pair: [f32; 4],
}

impl NoiseRegime5Q {
    /// Exact 32-outcome error probability distribution `P(e)` over `e ∈ 0..32`
    /// computed by exact convolution of the 5 independent single-qubit channels
    /// and 4 independent adjacent-pair crosstalk channels.
    pub fn error_probs_32(&self) -> [f32; 32] {
        // Start with 5 independent single-qubit flips
        let mut dist = [0.0f32; 32];
        dist[0] = 1.0;

        let single_masks = [0b10000u8, 0b01000, 0b00100, 0b00010, 0b00001];
        let ps = self.p_single.clamp(0.0, 0.49);
        for &m in &single_masks {
            let mut next = [0.0f32; 32];
            for e in 0..32 {
                next[e] += dist[e] * (1.0 - ps);
                next[e ^ (m as usize)] += dist[e] * ps;
            }
            dist = next;
        }

        // Convolve with 4 independent adjacent-pair crosstalk channels
        let pair_masks = [0b11000u8, 0b01100, 0b00110, 0b00011];
        for (&m, &pp_raw) in pair_masks.iter().zip(self.p_pair.iter()) {
            let pp = pp_raw.clamp(0.0, 0.49);
            let mut next = [0.0f32; 32];
            for e in 0..32 {
                next[e] += dist[e] * (1.0 - pp);
                next[e ^ (m as usize)] += dist[e] * pp;
            }
            dist = next;
        }

        dist
    }

    /// Exact Bayes-optimal (MAP) 16-byte recovery LUT for this noise regime:
    /// for each syndrome `s`, compares the two coset representatives `e` and
    /// `e ^ 0b11111` and chooses the higher-probability error pattern.
    pub fn bayes_optimal_lut(&self) -> [u8; 16] {
        let p32 = self.error_probs_32();
        let mut lut = [0u8; 16];
        for s in 0..16 {
            // Find the unique weight <= 2 representative `e0`; its logical-flip partner is `e1 = e0 ^ 31`
            let mut e0 = 0u8;
            for e in 0u8..32 {
                if syndrome_5q(e) == s && e.count_ones() <= 2 {
                    e0 = e;
                    break;
                }
            }
            let e1 = e0 ^ 0b11111;
            lut[s] = if p32[e0 as usize] >= p32[e1 as usize] {
                e0
            } else {
                e1
            };
        }
        lut
    }
}

/// Time-varying 5-qubit correlated noise schedule across 3 hardware phases:
/// - Phase 1 (`0..T/3`): independent noise
/// - Phase 2 (`T/3..2T/3`): strong `(q0,q1)` + `(q1,q2)` left-edge crosstalk burst
/// - Phase 3 (`2T/3..T`): strong `(q2,q3)` + `(q3,q4)` right-edge crosstalk burst
pub fn drifting_5q_noise_schedule(step: usize, total_steps: usize) -> NoiseRegime5Q {
    let t1 = total_steps / 3;
    let t2 = (2 * total_steps) / 3;
    if step < t1 {
        NoiseRegime5Q {
            p_single: 0.05,
            p_pair: [0.01, 0.01, 0.01, 0.01],
        }
    } else if step < t2 {
        NoiseRegime5Q {
            p_single: 0.07,
            p_pair: [0.28, 0.22, 0.01, 0.01],
        }
    } else {
        NoiseRegime5Q {
            p_single: 0.07,
            p_pair: [0.01, 0.01, 0.22, 0.28],
        }
    }
}

/// Differentiable exact forward syndrome distribution `P(s | p_single, p_pair[0..4])`
/// returning a `[16]` `Value` over the 16 live stabilizer syndromes.
///
/// Built via exact differentiable XOR-convolution over the 16-element syndrome
/// group `(Z_2)^4` (using `Value` linear mixing, zero approximations).
fn differentiable_syndrome_probs(p_single: &Value, p_pairs: &[Value; 4]) -> Result<Value> {
    // Helper: convolve a [16] syndrome distribution `d` with a binary flip of
    // syndrome mask `syn_mask` occurring with probability `p`:
    //   d_next[s] = (1 - p) * d[s] + p * d[s ^ syn_mask]
    let convolve = |dist: &Value, syn_mask: usize, p: &Value| -> Result<Value> {
        let mut perm = vec![0.0f32; 16 * 16];
        for s in 0..16 {
            perm[s * 16 + (s ^ syn_mask)] = 1.0;
        }
        let perm_val = Value::leaf(Tensor::from_vec(perm, vec![16, 16])?);
        let shifted = perm_val.matmul(&dist.reshape(vec![16, 1])?)?.reshape(vec![16])?;
        let keep = crate::quantum::ops::mul_scalar_val(dist, &one_minus(p)?)?;
        let flip = crate::quantum::ops::mul_scalar_val(&shifted, p)?;
        keep.add(&flip)
    };

    let mut init = vec![0.0f32; 16];
    init[0] = 1.0;
    let mut dist = Value::leaf(Tensor::from_vec(init, vec![16])?);

    // 5 independent single-qubit errors -> their exact 4-bit syndrome masks
    let single_syns = [
        syndrome_5q(0b10000),
        syndrome_5q(0b01000),
        syndrome_5q(0b00100),
        syndrome_5q(0b00010),
        syndrome_5q(0b00001),
    ];
    for &s_mask in &single_syns {
        dist = convolve(&dist, s_mask, p_single)?;
    }

    // 4 independent adjacent-pair crosstalk channels -> their exact 4-bit syndrome masks
    let pair_syns = [
        syndrome_5q(0b11000),
        syndrome_5q(0b01100),
        syndrome_5q(0b00110),
        syndrome_5q(0b00011),
    ];
    for (k, &s_mask) in pair_syns.iter().enumerate() {
        dist = convolve(&dist, s_mask, &p_pairs[k])?;
    }

    Ok(dist)
}

/// **Calibration-Free Syndrome-Only Slow Autograd Loop** for the 5-qubit code.
///
/// Observes *only* live 16-outcome stabilizer syndrome counts `syn_counts[0..16]`
/// (never measuring data qubits!), updates `(p_single, p_pair[0..4])` via exact
/// reverse-mode autograd through `differentiable_syndrome_probs` + `shot_nll_loss`,
/// and derives the updated 16-byte Bayes-optimal LUT for `Fast5QubitLUTDecoder`.
pub struct SyndromeOnly5QTracker {
    logit_single: Value,
    logit_pairs: [Value; 4],
    opt: AdamW,
    steps_per_window: usize,
}

impl SyndromeOnly5QTracker {
    pub fn new(lr: f32, steps_per_window: usize) -> Result<Self> {
        let mk = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());
        let opt = AdamW::new(lr, 0.7, 0.99, 1e-8, 0.0);
        Ok(Self {
            logit_single: mk(-2.5),
            logit_pairs: [mk(-3.5), mk(-3.5), mk(-3.5), mk(-3.5)],
            opt,
            steps_per_window: steps_per_window.max(1),
        })
    }

    /// Current inferred physical noise regime `(p_single, p_pair[0..4])`.
    /// Scaled into `(0, 0.45)` via `0.45 * sigmoid(logit)` to stay strictly below
    /// the 50% bit-flip identifiability boundary.
    pub fn current_regime(&self) -> Result<NoiseRegime5Q> {
        let ps = 0.45 * sigmoid(&self.logit_single)?.tensor().get(0);
        let mut pp = [0.0f32; 4];
        for k in 0..4 {
            pp[k] = 0.45 * sigmoid(&self.logit_pairs[k])?.tensor().get(0);
        }
        Ok(NoiseRegime5Q {
            p_single: ps,
            p_pair: pp,
        })
    }

    /// Ingest a window of live 16-syndrome counts `syn_counts[0..16]` (ZERO data
    /// qubit measurements!), update the physical noise model via autograd, and
    /// return the newly derived 16-byte Bayes-optimal LUT.
    pub fn observe_syndromes_and_update(&mut self, syn_counts: &[u32; 16]) -> Result<[u8; 16]> {
        let params = [
            self.logit_single.clone(),
            self.logit_pairs[0].clone(),
            self.logit_pairs[1].clone(),
            self.logit_pairs[2].clone(),
            self.logit_pairs[3].clone(),
        ];

        for _ in 0..self.steps_per_window {
            self.opt.zero_grad(&params);
            let ps = sigmoid(&self.logit_single)?.scale(0.45)?;
            let pp = [
                sigmoid(&self.logit_pairs[0])?.scale(0.45)?,
                sigmoid(&self.logit_pairs[1])?.scale(0.45)?,
                sigmoid(&self.logit_pairs[2])?.scale(0.45)?,
                sigmoid(&self.logit_pairs[3])?.scale(0.45)?,
            ];
            let syn_probs = differentiable_syndrome_probs(&ps, &pp)?;
            let loss = shot_nll_loss(&syn_probs, syn_counts)?;
            loss.backward();
            self.opt.step(&params, Some(5.0));
        }

        Ok(self.current_regime()?.bayes_optimal_lut())
    }
}
