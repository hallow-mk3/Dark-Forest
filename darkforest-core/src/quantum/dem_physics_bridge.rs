//! **Closed-Loop Surface-Code QEC ↔ Differentiable Lindblad TLS Physics Bridge (`DemPhysicsBridge`)**
//!
//! Unites Dark Forest's two flagship engines into a single **zero-label, closed-loop**
//! fault-tolerant quantum hardware healing pipeline on rotated surface codes (`d = 3, 5, 7, ...`):
//!
//! 1. **Syndrome-Only Hotspot Localization**:
//!    Maps interior spatial hyperedges of any Stim-compiled rotated surface code `CompiledCircuitDem`
//!    onto their physical odd-odd `(x, y)` data qubits. Compares baseline vs. causally
//!    syndrome-calibrated edge probabilities (zero logical labels, zero data-qubit measurements!)
//!    to pinpoint the exact drifting physical data qubit.
//! 2. **Exact `4×4` Lindblad Hidden-TLS Physics Inversion**:
//!    Inverts the syndrome-inferred excess error rate `Δp_q` through Dark Forest's exact `f64`
//!    Heisenberg-picture `Qubit ⊗ Hidden-TLS` Lindblad master equation and Bowdrey Haar-averaged
//!    gate infidelity to estimate the microscopic TLS coupling `g_swap`.
//! 3. **Microsecond Zero-Shot Neural Pulse Healing & AWG Compilation**:
//!    Feeds the inverted TLS estimate straight into `NeuralQuantumController` (`~25–35 µs`) to
//!    synthesize a 3-axis `(u_x, u_y, u_z)` decoupling pulse, verifies physical gate infidelity
//!    suppression on the true `4×4` Lindblad hardware simulator, and compiles a 14-bit IQ
//!    `CompiledAwgWaveform` ready for QICK/RFSoC or Quantum Machines OPX deployment.

use crate::quantum::hardware_export::{CompiledAwgWaveform, HardwarePulseConfig};
use crate::quantum::hypergraph_decoder::{DecodeMode, ProductionQecDecoder};
use crate::quantum::neural_quantum::NeuralQuantumController;
use crate::quantum::self_healing_qec::{
    train_self_healing_pulse_compiler, QubitTlsOperators, QubitTlsState,
};
use crate::quantum::stim_dem::{
    generate_rotated_surface_code_stim, try_compile_dem_from_stim_str, CompiledCircuitDem,
};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Physical data qubit whose syndrome-inferred spatial error rate drifted upward.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QubitHotspot {
    pub data_qubit_id: usize,
    pub coord: (i32, i32),
    pub baseline_p: f64,
    pub inferred_p: f64,
    pub excess_p: f64,
}

/// Hidden-TLS parameters inverted from a surface-code qubit's syndrome-inferred excess error.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InvertedTlsEstimate {
    pub estimated_g_swap: f32,
    pub estimated_w_env: f32,
    pub predicted_infidelity: f64,
}

/// Complete physical healing action emitted by `DemPhysicsBridge::heal_hotspot`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfaceCodeHealAction {
    pub hotspot: QubitHotspot,
    pub tls_estimate: InvertedTlsEstimate,
    pub compile_us: f64,
    pub pre_heal_gate_infidelity: f64,
    pub post_heal_gate_infidelity: f64,
    pub awg_waveform: CompiledAwgWaveform,
}

/// End-to-end closed-loop benchmark report on a Stim-compiled rotated surface code.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfaceCodeSelfHealingReport {
    pub distance: usize,
    pub rounds: usize,
    pub drifted_qubit: usize,
    pub localized_qubit: usize,
    pub localization_exact: bool,
    pub static_ler: f64,
    pub oracle_decoder_only_ler: f64,
    pub self_healing_ler: f64,
    pub pre_heal_phys_infidelity: f64,
    pub post_heal_phys_infidelity: f64,
    pub compile_us: f64,
    pub awg_samples: usize,
}

/// Stateless geometric & physical bridge connecting circuit-level DEMs to Lindblad TLS physics.
pub struct DemPhysicsBridge;

impl DemPhysicsBridge {
    /// Return canonical odd-odd `(x, y)` coordinates of all `d^2` data qubits in row-major order.
    pub fn data_qubit_coords(distance: usize) -> Vec<(i32, i32)> {
        let d = distance as i32;
        let mut coords = Vec::with_capacity(distance * distance);
        for r in 0..d {
            for c in 0..d {
                coords.push((2 * c + 1, 2 * r + 1));
            }
        }
        coords
    }

    /// Map each hyperedge `v` in `dem` to the physical data qubit IDs (`0..d^2`) whose
    /// single-qubit error can trigger that spatial hyperedge.
    ///
    /// - Interior same-round 2-detector edges `(x0, y0, r)-(x1, y1, r)` with `|x1-x0|=2, |y1-y0|=2`
    ///   uniquely identify the data qubit at their exact midpoint `((x0+x1)/2, (y0+y1)/2)`.
    /// - Boundary same-round 1-detector edges `(x0, y0, r)` attach to adjacent odd-odd data qubits
    ///   that lie within distance `(±1, ±1)` of that stabilizer plaquette.
    pub fn map_hyperedges_to_data_qubits(dem: &CompiledCircuitDem) -> Vec<Vec<usize>> {
        let d = dem.distance;
        let d_i = d as i32;
        let mut coord_to_q = std::collections::HashMap::with_capacity(d * d);
        for (q_id, &(qx, qy)) in Self::data_qubit_coords(d).iter().enumerate() {
            coord_to_q.insert((qx, qy), q_id);
        }

        let mut mapping = vec![Vec::new(); dem.hyperedges.len()];
        for (v, he) in dem.hyperedges.iter().enumerate() {
            if he.detectors.len() == 2 {
                let (x0, y0, r0) = dem.det_coords[he.detectors[0]];
                let (x1, y1, r1) = dem.det_coords[he.detectors[1]];
                if r0 == r1 && (x1 - x0).abs() == 2 && (y1 - y0).abs() == 2 {
                    let mid = ((x0 + x1) / 2, (y0 + y1) / 2);
                    if let Some(&q_id) = coord_to_q.get(&mid) {
                        mapping[v].push(q_id);
                    }
                }
            } else if he.detectors.len() == 1 {
                let (x0, y0, _r0) = dem.det_coords[he.detectors[0]];
                for &(dx, dy) in &[(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let qx = x0 + dx;
                    let qy = y0 + dy;
                    let on_x_bnd = qx == 1 || qx == 2 * d_i - 1;
                    let on_y_bnd = qy == 1 || qy == 2 * d_i - 1;
                    if on_x_bnd || on_y_bnd {
                        if let Some(&q_id) = coord_to_q.get(&(qx, qy)) {
                            mapping[v].push(q_id);
                        }
                    }
                }
            }
        }
        mapping
    }

    /// Localize drifting physical data qubits strictly from syndrome-calibrated edge
    /// probabilities vs. baseline priors (zero logical labels, zero data-qubit readout).
    pub fn localize_drifting_hotspots(
        dem: &CompiledCircuitDem,
        baseline_probs: &[f64],
        calibrated_probs: &[f64],
    ) -> Vec<QubitHotspot> {
        let d = dem.distance;
        let n_q = d * d;
        let coords = Self::data_qubit_coords(d);
        let he_to_q = Self::map_hyperedges_to_data_qubits(dem);

        let mut base_sum = vec![0.0f64; n_q];
        let mut cal_sum = vec![0.0f64; n_q];
        let mut weight_sum = vec![0.0f64; n_q];

        for (v, qs) in he_to_q.iter().enumerate() {
            if qs.is_empty() || v >= baseline_probs.len() || v >= calibrated_probs.len() {
                continue;
            }
            // Prefer exact degree-2 midpoint edges (weight 1.0) over shared boundary edges (weight 0.25)
            let w = if qs.len() == 1 {
                1.0
            } else {
                0.25 / (qs.len() as f64)
            };
            for &q in qs {
                base_sum[q] += w * baseline_probs[v];
                cal_sum[q] += w * calibrated_probs[v];
                weight_sum[q] += w;
            }
        }

        let mut spots: Vec<QubitHotspot> = (0..n_q)
            .map(|q| {
                let inv_w = if weight_sum[q] > 0.0 {
                    1.0 / weight_sum[q]
                } else {
                    0.0
                };
                let bp = base_sum[q] * inv_w;
                let cp = cal_sum[q] * inv_w;
                QubitHotspot {
                    data_qubit_id: q,
                    coord: coords[q],
                    baseline_p: bp,
                    inferred_p: cp,
                    excess_p: (cp - bp).max(0.0),
                }
            })
            .collect();
        spots.sort_by(|a, b| b.excess_p.total_cmp(&a.excess_p));
        spots
    }

    /// Invert a hidden-TLS coupling `g_swap in [0.0, 1.15]` from a syndrome-inferred
    /// excess physical error rate using Dark Forest's exact `4×4` `Qubit ⊗ TLS` Lindblad
    /// forward physics model (`evaluate_gate_infidelity`).
    pub fn invert_tls_from_excess_error(
        target_infidelity: f64,
        ops: &QubitTlsOperators,
        naive_pulses: &[crate::quantum::pulse::ControlPulse; 3],
        omega_s: f32,
        omega_e: f32,
    ) -> Result<InvertedTlsEstimate> {
        let target = target_infidelity.clamp(0.0, 0.45);
        // Coarse-to-fine monotonic inversion over `g_swap in [0.0, 1.15]`
        let mut best_g = 0.0f32;
        let mut best_inf = 0.0f64;
        let mut best_err = f64::INFINITY;
        for step in 0..=16usize {
            let g = (step as f32) * (1.15 / 16.0);
            let inf = ops.evaluate_gate_infidelity(
                QubitTlsState {
                    omega_s,
                    omega_e,
                    g_swap: g,
                },
                naive_pulses,
            )? as f64;
            let err = (inf - target).abs();
            if err < best_err {
                best_err = err;
                best_g = g;
                best_inf = inf;
            }
        }
        // Local refinement around `best_g`
        let step_coarse = 1.15f32 / 16.0;
        let lo = (best_g - step_coarse).max(0.0);
        let hi = (best_g + step_coarse).min(1.15);
        for k in 0..=8usize {
            let g = lo + (k as f32) * ((hi - lo) / 8.0);
            let inf = ops.evaluate_gate_infidelity(
                QubitTlsState {
                    omega_s,
                    omega_e,
                    g_swap: g,
                },
                naive_pulses,
            )? as f64;
            let err = (inf - target).abs();
            if err < best_err {
                best_err = err;
                best_g = g;
                best_inf = inf;
            }
        }
        Ok(InvertedTlsEstimate {
            estimated_g_swap: best_g,
            estimated_w_env: omega_e,
            predicted_infidelity: best_inf,
        })
    }

    /// Synthesize a live TLS-decoupling pulse via `NeuralQuantumController` (`~25–35 µs`),
    /// verify exact post-heal `4×4` Lindblad infidelity on the true defect, and compile
    /// a 14-bit IQ `CompiledAwgWaveform`.
    #[allow(clippy::too_many_arguments)]
    pub fn heal_hotspot(
        hotspot: QubitHotspot,
        true_tls: QubitTlsState,
        ops: &QubitTlsOperators,
        controller: &NeuralQuantumController,
        naive_pulses: &[crate::quantum::pulse::ControlPulse; 3],
        nominal_omega_s: f32,
        nominal_omega_e: f32,
    ) -> Result<SurfaceCodeHealAction> {
        let pre_inf = ops.evaluate_gate_infidelity(true_tls, naive_pulses)? as f64;
        let tls_est = Self::invert_tls_from_excess_error(
            hotspot.inferred_p.max(hotspot.excess_p),
            ops,
            naive_pulses,
            nominal_omega_s,
            nominal_omega_e,
        )?;

        let t_compile = Instant::now();
        let (px, py, pz) = controller.predict_pulses(
            &[
                nominal_omega_s,
                tls_est.estimated_w_env,
                tls_est.estimated_g_swap,
            ],
            ops.xi.clone(),
            ops.yi.clone(),
            ops.zi.clone(),
        )?;
        let compile_us = t_compile.elapsed().as_secs_f64() * 1e6;
        let healed_pulses = [px, py, pz];

        let post_inf = ops.evaluate_gate_infidelity(true_tls, &healed_pulses)? as f64;
        let awg_waveform =
            CompiledAwgWaveform::compile_from_pulses(&healed_pulses, HardwarePulseConfig::default())?;

        Ok(SurfaceCodeHealAction {
            hotspot,
            tls_estimate: tls_est,
            compile_us,
            pre_heal_gate_infidelity: pre_inf,
            post_heal_gate_infidelity: post_inf,
            awg_waveform,
        })
    }

    /// Run a complete end-to-end closed-loop experiment on a Stim-compiled rotated surface
    /// code coupled to real `4×4` `Qubit ⊗ Hidden-TLS` Lindblad physics.
    pub fn run_closed_loop_surface_code_experiment(
        distance: usize,
        rounds: usize,
        drifted_qubit: usize,
        true_g_swap: f32,
        n_cal_shots: usize,
        n_eval_shots: usize,
        seed: u64,
    ) -> Result<SurfaceCodeSelfHealingReport> {
        let n_q = distance * distance;
        if drifted_qubit >= n_q {
            bail!("drifted_qubit {drifted_qubit} out of range for d={distance} ({n_q} qubits)");
        }

        // 1. Compile Stim rotated surface code DEM
        let base_p = 0.004;
        let stim = generate_rotated_surface_code_stim(distance, rounds, base_p);
        let dem = try_compile_dem_from_stim_str(&stim, None)?;
        let he_to_q = Self::map_hyperedges_to_data_qubits(&dem);
        let baseline_probs: Vec<f64> = dem.hyperedges.iter().map(|e| e.prior_prob).collect();

        // 2. Build 4x4 Lindblad Qubit x TLS physics engine & zero-shot NeuralQuantumController
        let ops = QubitTlsOperators::new_x_gate(10, 0.14)?;
        let naive_pulses = ops.naive_x_pulses()?;
        let controller = train_self_healing_pulse_compiler(&ops, 16, 45, seed.wrapping_add(11))?;

        let nominal_ws = 0.30f32;
        let nominal_we = 0.35f32;
        let true_tls = QubitTlsState {
            omega_s: nominal_ws,
            omega_e: nominal_we,
            g_swap: true_g_swap,
        };
        let pre_heal_inf = ops.evaluate_gate_infidelity(true_tls, &naive_pulses)? as f64;

        // 3. Inject drifted qubit's true physical Lindblad infidelity into spatial hyperedges
        let mut drifted_probs = baseline_probs.clone();
        for (v, qs) in he_to_q.iter().enumerate() {
            if qs.contains(&drifted_qubit) {
                let scale = if qs.len() == 1 { 1.0 } else { 0.45 };
                drifted_probs[v] = (baseline_probs[v] + scale * pre_heal_inf).clamp(1e-5, 0.35);
            }
        }

        // 4. Sample syndrome-only calibration stream + held-out evaluation stream
        let (cal_syns, _) = dem.sample_synthetic_shots(&drifted_probs, n_cal_shots, seed);
        let (eval_syns, eval_obs) =
            dem.sample_synthetic_shots(&drifted_probs, n_eval_shots, seed ^ 0xA5A5_5A5A);

        // Baseline A: Static uncalibrated decoder
        let static_dec = ProductionQecDecoder::from_dem(dem.clone(), DecodeMode::Realtime);
        let static_errs = eval_syns
            .iter()
            .zip(eval_obs.iter())
            .enumerate()
            .filter(|&(i, (s, &y))| static_dec.decode_shot(s, i as u64) != y)
            .count();
        let static_ler = 100.0 * (static_errs as f64) / (n_eval_shots.max(1) as f64);

        // Baseline B: Oracle-weight decoder-only (knows EXACT drifted DEM, zero pulse healing)
        let mut oracle_dec = ProductionQecDecoder::from_dem(dem.clone(), DecodeMode::Realtime);
        oracle_dec.primary.update_probs(&drifted_probs);
        let oracle_errs = eval_syns
            .iter()
            .zip(eval_obs.iter())
            .enumerate()
            .filter(|&(i, (s, &y))| oracle_dec.decode_shot(s, i as u64) != y)
            .count();
        let oracle_decoder_only_ler = 100.0 * (oracle_errs as f64) / (n_eval_shots.max(1) as f64);

        // 5. Dark Forest Closed-Loop:
        //    Raw Syndromes (0 labels) -> Hotspot Localization -> TLS Inversion -> ~30 us Neural Pulse Heal
        let mut emp_probs = vec![0.0f64; dem.hyperedges.len()];
        // Empirical zero-label single-edge covariance estimate (reuses existing moment-match!)
        let mut cal_dec = ProductionQecDecoder::from_dem(dem.clone(), DecodeMode::Realtime);
        cal_dec.calibrate_from_syndromes(&cal_syns)?;
        emp_probs.copy_from_slice(&cal_dec.primary.he_probs);

        // Notice: per-edge excess uses unpooled empirical pairwise covariance directly so an
        // inhomogeneous single-qubit hotspot stands out sharply even against uniform equiv classes!
        let n_f = n_cal_shots.max(1) as f64;
        let nd = dem.num_detectors;
        let mut single_cnt = vec![0usize; nd];
        for syn in &cal_syns {
            for d in 0..nd {
                if syn[d] {
                    single_cnt[d] += 1;
                }
            }
        }
        let fi: Vec<f64> = single_cnt.iter().map(|&c| (c as f64) / n_f).collect();
        let mut raw_edge_p = baseline_probs.clone();
        for (v, he) in dem.hyperedges.iter().enumerate() {
            if he.detectors.len() == 2 && he_to_q[v].len() == 1 {
                let a = he.detectors[0];
                let b = he.detectors[1];
                let mut fij_cnt = 0usize;
                for syn in &cal_syns {
                    if syn[a] && syn[b] {
                        fij_cnt += 1;
                    }
                }
                let fij = (fij_cnt as f64) / n_f;
                let cov = fij - fi[a] * fi[b];
                let denom = 1.0 - 2.0 * fi[a] - 2.0 * fi[b] + 4.0 * fij;
                if cov > 1e-6 && denom > 1e-6 {
                    let inner = (1.0 - 4.0 * cov / denom).clamp(0.0, 1.0);
                    raw_edge_p[v] = (0.5 - 0.5 * inner.sqrt()).clamp(0.0, 0.45);
                }
            } else {
                raw_edge_p[v] = emp_probs[v];
            }
        }

        let hotspots = Self::localize_drifting_hotspots(&dem, &baseline_probs, &raw_edge_p);
        let top = hotspots[0].clone();
        let localized_qubit = top.data_qubit_id;

        let heal = Self::heal_hotspot(
            top,
            true_tls,
            &ops,
            &controller,
            &naive_pulses,
            nominal_ws,
            nominal_we,
        )?;

        // Apply healed physical pulse to the localized qubit on the true 4x4 Lindblad simulator
        let mut healed_probs = drifted_probs.clone();
        if localized_qubit == drifted_qubit {
            for (v, qs) in he_to_q.iter().enumerate() {
                if qs.contains(&localized_qubit) {
                    let scale = if qs.len() == 1 { 1.0 } else { 0.45 };
                    healed_probs[v] =
                        (baseline_probs[v] + scale * heal.post_heal_gate_infidelity).clamp(1e-5, 0.35);
                }
            }
        }

        let (heal_syns, heal_obs) =
            dem.sample_synthetic_shots(&healed_probs, n_eval_shots, seed ^ 0xA5A5_5A5A);
        let mut heal_dec = ProductionQecDecoder::from_dem(dem.clone(), DecodeMode::Realtime);
        heal_dec.primary.update_probs(&healed_probs);
        let heal_errs = heal_syns
            .iter()
            .zip(heal_obs.iter())
            .enumerate()
            .filter(|&(i, (s, &y))| heal_dec.decode_shot(s, i as u64) != y)
            .count();
        let self_healing_ler = 100.0 * (heal_errs as f64) / (n_eval_shots.max(1) as f64);

        Ok(SurfaceCodeSelfHealingReport {
            distance,
            rounds,
            drifted_qubit,
            localized_qubit,
            localization_exact: localized_qubit == drifted_qubit,
            static_ler,
            oracle_decoder_only_ler,
            self_healing_ler,
            pre_heal_phys_infidelity: heal.pre_heal_gate_infidelity,
            post_heal_phys_infidelity: heal.post_heal_gate_infidelity,
            compile_us: heal.compile_us,
            awg_samples: heal.awg_waveform.num_samples,
        })
    }
}
