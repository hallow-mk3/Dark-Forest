//! Closed-Loop "Syndrome-to-Pulse" Self-Healing QEC (5-Qubit Repetition Code).
//!
//! Unites Dark Forest's two core capabilities into a single zero-downtime loop:
//! 1. **Calibration-Free Syndrome-Only Localization (Slow Autograd Loop)**:
//!    Observes *only* the live 4-bit stabilizer syndrome histogram `syn_counts[0..16]`
//!    (zero data-qubit measurements, zero calibration pauses) and differentiates
//!    through the exact 9-generator `(Z_2)^4` syndrome convolution model to track
//!    all 5 individual physical qubit error rates `p_qubit[0..5]` and all 4
//!    adjacent-pair crosstalk rates `p_pair[0..4]`.
//! 2. **Dual Co-Adaptation (Software Decoder + Physical Pulse Healing)**:
//!    - *Fast Software Adaptation*: Pushes an updated 16-byte Bayes-optimal LUT
//!      `[u8; 16]` to `Fast5QubitLUTDecoder` for immediate O(1) decoding.
//!    - *Physical Hardware Healing*: Whenever any qubit `k`'s syndrome-inferred
//!      error exceeds `heal_threshold`, updates that qubit's estimated TLS coupling
//!      via syndrome-driven extremum-seeking control and invokes
//!      `NeuralQuantumController` (~25-35 us) to recompile its 3-axis `(ux, uy, uz)`
//!      decoupling pulse live — physically cancelling the defect on the real
//!      `4x4` `Qubit x TLS` Lindblad dynamics without ever stopping the logical qubit.

use crate::autograd::tape::no_grad;
use crate::autograd::Value;
use crate::optimizer::AdamW;
use crate::quantum::adjoint::lindblad_evolve_driven_adjoint_batch;
use crate::quantum::complex::ComplexValue;
use crate::quantum::measurement::shot_nll_loss;
use crate::quantum::neural_quantum::NeuralQuantumController;
use crate::quantum::non_markovian::partial_trace_env;
use crate::quantum::operators::{
    pauli_i, pauli_x, pauli_y, pauli_z, sigma_minus, sigma_plus, state_zero,
};
use crate::quantum::ops::{mul_scalar_val, one_minus, sigmoid};
use crate::quantum::process::{cardinal_states_1q, gate_process_infidelity_1q, gate_x};
use crate::quantum::pulse::ControlPulse;
use crate::quantum::qec_5q_syndrome::{syndrome_5q, Fast5QubitLUTDecoder};
use crate::tensor::Tensor;
use anyhow::Result;
use std::time::Instant;

/// Inhomogeneous 5-qubit physical noise regime:
/// - `p_qubit[0..5]`: per-qubit bit-flip error probabilities (e.g. from each
///   qubit's actual gate infidelity under its local hidden TLS defect)
/// - `p_pair[0..4]`: adjacent-pair crosstalk burst probabilities for
///   `(q0,q1)`, `(q1,q2)`, `(q2,q3)`, `(q3,q4)`
#[derive(Debug, Clone, Copy)]
pub struct InhomogeneousNoise5Q {
    pub p_qubit: [f32; 5],
    pub p_pair: [f32; 4],
}

impl InhomogeneousNoise5Q {
    /// Exact 32-outcome bitstring error distribution `P(e)` over `e in 0..32`
    /// via exact convolution of 5 per-qubit channels + 4 pair-crosstalk channels.
    pub fn error_probs_32(&self) -> [f32; 32] {
        let mut dist = [0.0f32; 32];
        dist[0] = 1.0;

        let single_masks = [0b10000u8, 0b01000, 0b00100, 0b00010, 0b00001];
        for (&m, &pq_raw) in single_masks.iter().zip(self.p_qubit.iter()) {
            let pq = pq_raw.clamp(0.0, 0.49);
            let mut next = [0.0f32; 32];
            for e in 0..32 {
                next[e] += dist[e] * (1.0 - pq);
                next[e ^ (m as usize)] += dist[e] * pq;
            }
            dist = next;
        }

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

    /// Exact Bayes-optimal (MAP) 16-byte recovery LUT for this inhomogeneous
    /// noise regime.
    pub fn bayes_optimal_lut(&self) -> [u8; 16] {
        let p32 = self.error_probs_32();
        let mut lut = [0u8; 16];
        for s in 0..16 {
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

/// Differentiable exact forward syndrome distribution
/// `P(s | p_qubit[0..5], p_pair[0..4])` returning a `[16]` `Value`.
///
/// All 9 error generators map to 9 distinct non-zero 4-bit syndromes:
/// - `q0..q4` -> `8, 12, 6, 3, 1`
/// - `pair0..3` -> `4, 10, 5, 2`
/// making every individual qubit error rate uniquely identifiable from the
/// live stabilizer syndrome stream alone.
pub fn differentiable_inhomogeneous_syndrome_probs(
    p_qubits: &[Value; 5],
    p_pairs: &[Value; 4],
) -> Result<Value> {
    let convolve = |dist: &Value, syn_mask: usize, p: &Value| -> Result<Value> {
        let mut perm = vec![0.0f32; 16 * 16];
        for s in 0..16 {
            perm[s * 16 + (s ^ syn_mask)] = 1.0;
        }
        let perm_val = Value::leaf(Tensor::from_vec(perm, vec![16, 16])?);
        let shifted = perm_val
            .matmul(&dist.reshape(vec![16, 1])?)?
            .reshape(vec![16])?;
        let keep = mul_scalar_val(dist, &one_minus(p)?)?;
        let flip = mul_scalar_val(&shifted, p)?;
        keep.add(&flip)
    };

    let mut init = vec![0.0f32; 16];
    init[0] = 1.0;
    let mut dist = Value::leaf(Tensor::from_vec(init, vec![16])?);

    let single_syns = [
        syndrome_5q(0b10000),
        syndrome_5q(0b01000),
        syndrome_5q(0b00100),
        syndrome_5q(0b00010),
        syndrome_5q(0b00001),
    ];
    for (k, &s_mask) in single_syns.iter().enumerate() {
        dist = convolve(&dist, s_mask, &p_qubits[k])?;
    }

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

/// Calibration-free syndrome-only slow autograd tracker that localizes
/// per-qubit error rates `p_qubit[0..5]` and adjacent-pair crosstalk
/// `p_pair[0..4]` purely from `syn_counts[0..16]`.
pub struct SyndromeOnlyPerQubitTracker {
    logit_qubits: [Value; 5],
    logit_pairs: [Value; 4],
    opt: AdamW,
    steps_per_window: usize,
}

impl SyndromeOnlyPerQubitTracker {
    pub fn new(lr: f32, steps_per_window: usize) -> Result<Self> {
        let mk = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());
        let opt = AdamW::new(lr, 0.7, 0.99, 1e-8, 0.0);
        Ok(Self {
            logit_qubits: [mk(-2.6), mk(-2.6), mk(-2.6), mk(-2.6), mk(-2.6)],
            logit_pairs: [mk(-3.6), mk(-3.6), mk(-3.6), mk(-3.6)],
            opt,
            steps_per_window: steps_per_window.max(1),
        })
    }

    /// Current inferred inhomogeneous noise regime `(p_qubit[0..5], p_pair[0..4])`.
    pub fn current_regime(&self) -> Result<InhomogeneousNoise5Q> {
        let mut pq = [0.0f32; 5];
        for k in 0..5 {
            pq[k] = 0.45 * sigmoid(&self.logit_qubits[k])?.tensor().get(0);
        }
        let mut pp = [0.0f32; 4];
        for k in 0..4 {
            pp[k] = 0.45 * sigmoid(&self.logit_pairs[k])?.tensor().get(0);
        }
        Ok(InhomogeneousNoise5Q {
            p_qubit: pq,
            p_pair: pp,
        })
    }

    /// Update the 9 physical noise parameters from live 16-syndrome counts
    /// (zero data-qubit measurements) and return the new Bayes-optimal 16-byte LUT.
    pub fn observe_syndromes_and_update(&mut self, syn_counts: &[u32; 16]) -> Result<[u8; 16]> {
        let params = [
            self.logit_qubits[0].clone(),
            self.logit_qubits[1].clone(),
            self.logit_qubits[2].clone(),
            self.logit_qubits[3].clone(),
            self.logit_qubits[4].clone(),
            self.logit_pairs[0].clone(),
            self.logit_pairs[1].clone(),
            self.logit_pairs[2].clone(),
            self.logit_pairs[3].clone(),
        ];

        for _ in 0..self.steps_per_window {
            self.opt.zero_grad(&params);
            let pq = [
                sigmoid(&self.logit_qubits[0])?.scale(0.45)?,
                sigmoid(&self.logit_qubits[1])?.scale(0.45)?,
                sigmoid(&self.logit_qubits[2])?.scale(0.45)?,
                sigmoid(&self.logit_qubits[3])?.scale(0.45)?,
                sigmoid(&self.logit_qubits[4])?.scale(0.45)?,
            ];
            let pp = [
                sigmoid(&self.logit_pairs[0])?.scale(0.45)?,
                sigmoid(&self.logit_pairs[1])?.scale(0.45)?,
                sigmoid(&self.logit_pairs[2])?.scale(0.45)?,
                sigmoid(&self.logit_pairs[3])?.scale(0.45)?,
            ];
            let syn_probs = differentiable_inhomogeneous_syndrome_probs(&pq, &pp)?;
            let loss = shot_nll_loss(&syn_probs, syn_counts)?;
            loss.backward();
            self.opt.step(&params, Some(5.0));
        }

        Ok(self.current_regime()?.bayes_optimal_lut())
    }
}

/// True local hidden-TLS hardware parameters for a single physical qubit.
#[derive(Debug, Clone, Copy)]
pub struct QubitTlsState {
    pub omega_s: f32,
    pub omega_e: f32,
    pub g_swap: f32,
}

/// Full 5-qubit chip physical state at a hardware window:
/// - `qubits[0..5]`: local hidden-TLS defect state per physical qubit
/// - `p_pair[0..4]`: residual adjacent-pair crosstalk probabilities
#[derive(Debug, Clone, Copy)]
pub struct ChipPhysicalState5Q {
    pub qubits: [QubitTlsState; 5],
    pub p_pair: [f32; 4],
}

/// Drifting 5-qubit TLS + crosstalk schedule across 3 hardware phases:
/// - Phase 1 (`0..T/3`): nominal weak TLS everywhere (`g_swap = 0.05`)
/// - Phase 2 (`T/3..2T/3`): strong hidden TLS defects activate on `q1` and `q2`
///   (`g_swap = 0.95, 0.85`) + mild left-edge pair crosstalk
/// - Phase 3 (`2T/3..T`): TLS defects migrate to `q3` and `q4`
///   (`g_swap = 0.90, 1.00`) while `q1, q2` relax back to nominal
pub fn drifting_5q_tls_schedule(step: usize, total_steps: usize) -> ChipPhysicalState5Q {
    let t1 = total_steps / 3;
    let t2 = (2 * total_steps) / 3;
    let nom = QubitTlsState {
        omega_s: 0.30,
        omega_e: 0.35,
        g_swap: 0.05,
    };

    if step < t1 {
        ChipPhysicalState5Q {
            qubits: [nom; 5],
            p_pair: [0.01, 0.01, 0.01, 0.01],
        }
    } else if step < t2 {
        let mut q = [nom; 5];
        q[1].g_swap = 0.95;
        q[2].g_swap = 0.85;
        ChipPhysicalState5Q {
            qubits: q,
            p_pair: [0.02, 0.14, 0.01, 0.01],
        }
    } else {
        let mut q = [nom; 5];
        q[3].g_swap = 0.90;
        q[4].g_swap = 1.00;
        ChipPhysicalState5Q {
            qubits: q,
            p_pair: [0.01, 0.01, 0.14, 0.02],
        }
    }
}

/// Precomputed `4x4` `Qubit x TLS` operators for fast exact `f64` Lindblad
/// evaluation and zero-shot neural pulse training.
pub struct QubitTlsOperators {
    pub cardinal_se: Vec<ComplexValue>,
    pub xi: ComplexValue,
    pub yi: ComplexValue,
    pub zi: ComplexValue,
    pub iz: ComplexValue,
    pub swap_op: ComplexValue,
    pub sm_i: ComplexValue,
    pub i_sm: ComplexValue,
    pub target_u: ComplexValue,
    pub slices: usize,
    pub dt: f32,
}

impl QubitTlsOperators {
    pub fn new_x_gate(slices: usize, dt: f32) -> Result<Self> {
        let id2 = pauli_i();
        let rho_e0 = state_zero();
        let cardinal_se: Vec<ComplexValue> = cardinal_states_1q()
            .iter()
            .map(|r| r.kron(&rho_e0).unwrap())
            .collect();
        let xi = pauli_x().kron(&id2)?;
        let yi = pauli_y().kron(&id2)?;
        let zi = pauli_z().kron(&id2)?;
        let iz = id2.kron(&pauli_z())?;
        let sp_sm = sigma_plus().kron(&sigma_minus())?;
        let sm_sp = sigma_minus().kron(&sigma_plus())?;
        let swap_op = sp_sm.add(&sm_sp)?;
        let sm_i = sigma_minus().kron(&id2)?;
        let i_sm = id2.kron(&sigma_minus())?;

        Ok(Self {
            cardinal_se,
            xi,
            yi,
            zi,
            iz,
            swap_op,
            sm_i,
            i_sm,
            target_u: gate_x(),
            slices,
            dt,
        })
    }

    /// Evaluate exact Bowdrey Haar-averaged gate infidelity `1 - F_avg` of a
    /// 3-axis pulse `(px, py, pz)` on a physical qubit coupled to a hidden TLS
    /// defect `tls` using Dark Forest's `f64` Heisenberg driven adjoint solver.
    pub fn evaluate_gate_infidelity(
        &self,
        tls: QubitTlsState,
        pulses: &[ControlPulse; 3],
    ) -> Result<f32> {
        let s = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());
        let infid = no_grad(|| -> Result<f32> {
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &self.cardinal_se,
                &[
                    (s(tls.omega_s), self.zi.clone()),
                    (s(tls.omega_e), self.iz.clone()),
                    (s(tls.g_swap), self.swap_op.clone()),
                ],
                pulses,
                &[(s(0.02), self.sm_i.clone()), (s(0.10), self.i_sm.clone())],
                self.dt,
                self.slices,
                2,
            )?;
            let evolved_s: Vec<ComplexValue> = evolved_se
                .iter()
                .map(|r| partial_trace_env(r, 2, 2))
                .collect::<Result<Vec<_>>>()?;
            Ok(gate_process_infidelity_1q(&evolved_s, &self.target_u)?
                .tensor()
                .get(0)
                .clamp(0.0, 0.49))
        })?;
        Ok(infid)
    }

    /// Build a naive static resonant `X` pulse (calibrating only `pi / (2 * T)`
    /// on `sigma_x`, blind to any hidden TLS).
    pub fn naive_x_pulses(&self) -> Result<[ControlPulse; 3]> {
        let total_t = (self.slices as f32) * self.dt;
        let amp_x = std::f32::consts::FRAC_PI_2 / total_t;
        let mk_const = |v: f32| -> Vec<Value> {
            (0..self.slices)
                .map(|_| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap()))
                .collect()
        };
        Ok([
            ControlPulse::new(self.xi.clone(), mk_const(amp_x)),
            ControlPulse::new(self.yi.clone(), mk_const(0.0)),
            ControlPulse::new(self.zi.clone(), mk_const(0.0)),
        ])
    }
}

/// Train a zero-shot `NeuralQuantumController` purely through Dark Forest's
/// `f64` Heisenberg driven adjoint over a grid of TLS coupling strengths
/// `g_swap in [0.05, 1.10]` (zero supervised pulse labels).
pub fn train_self_healing_pulse_compiler(
    ops: &QubitTlsOperators,
    hidden_dim: usize,
    epochs: usize,
    seed: u64,
) -> Result<NeuralQuantumController> {
    let controller = NeuralQuantumController::new(3, hidden_dim, ops.slices, 5.5, seed)?;
    let params = controller.parameters();
    let mut opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);
    let s = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());

    let train_g = [0.05f32, 0.35, 0.65, 0.95, 1.15];
    let ws = 0.30f32;
    let we = 0.35f32;

    for _ in 0..epochs {
        opt.zero_grad(&params);
        let mut total_loss: Option<Value> = None;
        for &g in &train_g {
            let (px, py, pz) = controller.predict_pulses(
                &[ws, we, g],
                ops.xi.clone(),
                ops.yi.clone(),
                ops.zi.clone(),
            )?;
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &ops.cardinal_se,
                &[
                    (s(ws), ops.zi.clone()),
                    (s(we), ops.iz.clone()),
                    (s(g), ops.swap_op.clone()),
                ],
                &[px, py, pz],
                &[(s(0.02), ops.sm_i.clone()), (s(0.10), ops.i_sm.clone())],
                ops.dt,
                ops.slices,
                2,
            )?;
            let evolved_s: Vec<ComplexValue> = evolved_se
                .iter()
                .map(|r| partial_trace_env(r, 2, 2))
                .collect::<Result<Vec<_>>>()?;
            let infid = gate_process_infidelity_1q(&evolved_s, &ops.target_u)?;
            total_loss = Some(match total_loss {
                None => infid,
                Some(acc) => acc.add(&infid)?,
            });
        }
        let loss = total_loss
            .unwrap()
            .scale(1.0 / (train_g.len() as f32))?;
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    Ok(controller)
}

/// Diagnostic summary emitted by `SelfHealingQECSystem::observe_and_heal`.
#[derive(Debug, Clone)]
pub struct HealingStepReport {
    pub inferred_p_qubit: [f32; 5],
    pub inferred_p_pair: [f32; 4],
    pub est_g_swap: [f32; 5],
    pub recompiled_qubits: Vec<usize>,
    pub slow_tracker_us: f64,
    pub pulse_compile_us: f64,
}

/// **Closed-Loop Syndrome-to-Pulse Self-Healing QEC System**.
///
/// Combines:
/// - `Fast5QubitLUTDecoder` (16-byte O(1) fast decoder)
/// - `SyndromeOnlyPerQubitTracker` (calibration-free slow autograd localizer)
/// - `NeuralQuantumController` (microsecond zero-shot TLS pulse compiler)
/// - Per-qubit live pulse bank + syndrome-driven extremum-seeking TLS tracker
pub struct SelfHealingQECSystem {
    pub fast_decoder: Fast5QubitLUTDecoder,
    pub slow_tracker: SyndromeOnlyPerQubitTracker,
    pub pulse_compiler: NeuralQuantumController,
    pub active_pulses: Vec<[ControlPulse; 3]>,
    pub est_g_swap: [f32; 5],
    step_dir: [f32; 5],
    last_inferred_p: [f32; 5],
    recompiled_prev: [bool; 5],
    heal_threshold: f32,
    omega_s_nom: f32,
    omega_e_nom: f32,
}

impl SelfHealingQECSystem {
    pub fn new(
        pulse_compiler: NeuralQuantumController,
        ops: &QubitTlsOperators,
        tracker_lr: f32,
        tracker_steps: usize,
        heal_threshold: f32,
    ) -> Result<Self> {
        let est_g_swap = [0.05f32; 5];
        let omega_s_nom = 0.30f32;
        let omega_e_nom = 0.35f32;

        // Initialize every qubit with a compiled nominal pulse
        let mut active_pulses = Vec::with_capacity(5);
        no_grad(|| -> Result<()> {
            for &g in &est_g_swap {
                let (px, py, pz) = pulse_compiler.predict_pulses(
                    &[omega_s_nom, omega_e_nom, g],
                    ops.xi.clone(),
                    ops.yi.clone(),
                    ops.zi.clone(),
                )?;
                active_pulses.push([px, py, pz]);
            }
            Ok(())
        })?;

        Ok(Self {
            fast_decoder: Fast5QubitLUTDecoder::minimum_weight(),
            slow_tracker: SyndromeOnlyPerQubitTracker::new(tracker_lr, tracker_steps)?,
            pulse_compiler,
            active_pulses,
            est_g_swap,
            step_dir: [1.0; 5],
            last_inferred_p: [0.03; 5],
            recompiled_prev: [false; 5],
            heal_threshold,
            omega_s_nom,
            omega_e_nom,
        })
    }

    /// Ingest ONLY the live 16-syndrome counts `syn_counts[0..16]` from the
    /// latest QEC window (zero data-qubit measurements, zero QPU pause):
    /// 1. Localize per-qubit & pair error rates via Dark Forest autograd.
    /// 2. Immediately push the updated 16-byte Bayes-optimal LUT to the fast decoder.
    /// 3. For any qubit whose syndrome-inferred error exceeds `heal_threshold`,
    ///    adapt its estimated TLS strength via extremum-seeking control and
    ///    recompile its 3-axis decoupling pulse in ~25-35 us.
    pub fn observe_and_heal(
        &mut self,
        syn_counts: &[u32; 16],
        ops: &QubitTlsOperators,
    ) -> Result<HealingStepReport> {
        // 1. Slow autograd localization + 16-byte LUT update
        let t_slow = Instant::now();
        let new_lut = self.slow_tracker.observe_syndromes_and_update(syn_counts)?;
        self.fast_decoder.update_lut(new_lut);
        let regime = self.slow_tracker.current_regime()?;
        let slow_tracker_us = t_slow.elapsed().as_secs_f64() * 1e6;

        // 2. Syndrome-to-Pulse physical healing
        let t_compile = Instant::now();
        let mut recompiled_qubits = Vec::new();

        no_grad(|| -> Result<()> {
            for k in 0..5 {
                let pk = regime.p_qubit[k];
                if pk > self.heal_threshold {
                    // Extremum-seeking direction update: if our previous recompile
                    // meaningfully worsened error (beyond finite-shot noise), reverse direction.
                    if self.recompiled_prev[k] && pk > self.last_inferred_p[k] + 0.035 {
                        self.step_dir[k] = -self.step_dir[k];
                    } else if self.est_g_swap[k] <= 0.06 {
                        self.step_dir[k] = 1.0;
                    } else if self.est_g_swap[k] >= 1.12 {
                        self.step_dir[k] = -1.0;
                    }

                    // Proportional step sized by excess physical error
                    let delta_g = ((pk - 0.03) * 1.45).clamp(0.14, 0.35);
                    self.est_g_swap[k] =
                        (self.est_g_swap[k] + self.step_dir[k] * delta_g).clamp(0.05, 1.15);

                    let (px, py, pz) = self.pulse_compiler.predict_pulses(
                        &[self.omega_s_nom, self.omega_e_nom, self.est_g_swap[k]],
                        ops.xi.clone(),
                        ops.yi.clone(),
                        ops.zi.clone(),
                    )?;
                    self.active_pulses[k] = [px, py, pz];
                    self.recompiled_prev[k] = true;
                    recompiled_qubits.push(k);
                } else {
                    self.recompiled_prev[k] = false;
                }
                self.last_inferred_p[k] = pk;
            }
            Ok(())
        })?;

        let pulse_compile_us = if recompiled_qubits.is_empty() {
            0.0
        } else {
            t_compile.elapsed().as_secs_f64() * 1e6
        };

        Ok(HealingStepReport {
            inferred_p_qubit: regime.p_qubit,
            inferred_p_pair: regime.p_pair,
            est_g_swap: self.est_g_swap,
            recompiled_qubits,
            slow_tracker_us,
            pulse_compile_us,
        })
    }
}
