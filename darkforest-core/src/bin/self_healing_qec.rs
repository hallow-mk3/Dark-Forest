//! Closed-Loop "Syndrome-to-Pulse" Self-Healing QEC Experiment (5-Qubit Code).
//!
//! Compares four QEC strategies across 45 drifting hardware windows (3 phases:
//! Nominal -> Strong Hidden TLS on q1,q2 -> Migrated Hidden TLS on q3,q4):
//!
//! 1. **Static MWPM + Static Pulses** (standard QEC baseline)
//! 2. **Decoder-Only Adaptive** (calibration-free 16-byte LUT, static pulses)
//! 3. **Self-Healing QEC (Dark Forest)** — observes ONLY live 4-bit syndromes
//!    (zero data-qubit measurements, zero QPU pauses), updates the 16-byte LUT
//!    immediately, AND recompiles affected qubits' 3-axis `(ux, uy, uz)` pulses
//!    via `NeuralQuantumController` (~25-35 us) to physically cancel the TLS!
//! 4. **Oracle** (knows exact drifting TLS on every qubit + exact Bayes LUT)

use darkforest_core::autograd::tape::no_grad;
use darkforest_core::quantum::{
    drifting_5q_tls_schedule, sample_shots, syndrome_5q, train_self_healing_pulse_compiler,
    Fast5QubitLUTDecoder, InhomogeneousNoise5Q, QubitTlsOperators, SelfHealingQECSystem,
    SyndromeOnlyPerQubitTracker,
};
use std::time::Instant;

fn main() {
    println!("=========================================================================================");
    println!("  Dark Forest: Closed-Loop Syndrome-to-Pulse Self-Healing QEC (5-Qubit Repetition Code)");
    println!("=========================================================================================\n");

    let slices = 10usize;
    let dt = 0.12f32;
    let ops = QubitTlsOperators::new_x_gate(slices, dt).unwrap();

    // 1. Offline zero-shot physics training of the Neural Quantum Pulse Compiler
    let t_train = Instant::now();
    let compiler = train_self_healing_pulse_compiler(&ops, 32, 120, 42).unwrap();
    let train_ms = t_train.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [Offline] Trained zero-shot NeuralQuantumController through f64 adjoint in {:.1} ms",
        train_ms
    );

    let naive_pulses = ops.naive_x_pulses().unwrap();

    // Quick physics sanity printout: naive vs compiled at nominal & resonant TLS
    let nom_tls = drifting_5q_tls_schedule(0, 45).qubits[0];
    let hot_tls = drifting_5q_tls_schedule(20, 45).qubits[1];
    let naive_nom_err = ops.evaluate_gate_infidelity(nom_tls, &naive_pulses).unwrap();
    let naive_hot_err = ops.evaluate_gate_infidelity(hot_tls, &naive_pulses).unwrap();
    let healed_hot_err = no_grad(|| {
        let (px, py, pz) = compiler
            .predict_pulses(
                &[hot_tls.omega_s, hot_tls.omega_e, hot_tls.g_swap],
                ops.xi.clone(),
                ops.yi.clone(),
                ops.zi.clone(),
            )
            .unwrap();
        ops.evaluate_gate_infidelity(hot_tls, &[px, py, pz]).unwrap()
    });
    println!(
        "  [Physics] Naive X-pulse infidelity: nominal TLS = {:.2}% -> hot TLS (g={:.2}) = {:.2}%",
        naive_nom_err * 100.0,
        hot_tls.g_swap,
        naive_hot_err * 100.0
    );
    println!(
        "  [Physics] Neural-compiled pulse on hot TLS (g={:.2}): infidelity = {:.2}% ({:.1}x lower)\n",
        hot_tls.g_swap,
        healed_hot_err * 100.0,
        naive_hot_err / healed_hot_err.max(1e-5)
    );

    // 2. Online 45-window drifting hardware experiment (strictly one-step-ahead)
    let total_windows = 45usize;
    let shots_per_window = 600u32;

    let static_mwpm = Fast5QubitLUTDecoder::minimum_weight();
    let mut dec_only_lut = Fast5QubitLUTDecoder::minimum_weight();
    let mut dec_only_tracker = SyndromeOnlyPerQubitTracker::new(0.28, 12).unwrap();
    let mut self_heal = SelfHealingQECSystem::new(compiler.clone(), &ops, 0.28, 12, 0.085).unwrap();

    let mut errs_static = 0u64;
    let mut errs_dec_only = 0u64;
    let mut errs_self_heal = 0u64;
    let mut errs_oracle = 0u64;
    let mut total_shots = 0u64;

    let mut total_recompiles = 0usize;
    let mut compile_us_sum = 0.0f64;
    let mut slow_us_sum = 0.0f64;

    println!("  win | phase          | Static  | Dec-Only | Self-Heal | Oracle  | Healed Qubits / est_g");
    println!("  ----+----------------+---------+----------+-----------+---------+------------------------------");

    for t in 0..total_windows {
        let chip = drifting_5q_tls_schedule(t, total_windows);

        // True physical gate error rates under STATIC naive pulses
        let mut p_static = [0.0f32; 5];
        for k in 0..5 {
            p_static[k] = ops
                .evaluate_gate_infidelity(chip.qubits[k], &naive_pulses)
                .unwrap();
        }
        let regime_static = InhomogeneousNoise5Q {
            p_qubit: p_static,
            p_pair: chip.p_pair,
        };

        // True physical gate error rates under SELF-HEALING live pulses
        let mut p_healed = [0.0f32; 5];
        for k in 0..5 {
            p_healed[k] = ops
                .evaluate_gate_infidelity(chip.qubits[k], &self_heal.active_pulses[k])
                .unwrap();
        }
        let regime_healed = InhomogeneousNoise5Q {
            p_qubit: p_healed,
            p_pair: chip.p_pair,
        };

        // True physical gate error rates under ORACLE pulses
        let mut p_oracle = [0.0f32; 5];
        no_grad(|| {
            for k in 0..5 {
                let q = chip.qubits[k];
                let (px, py, pz) = compiler
                    .predict_pulses(
                        &[q.omega_s, q.omega_e, q.g_swap],
                        ops.xi.clone(),
                        ops.yi.clone(),
                        ops.zi.clone(),
                    )
                    .unwrap();
                p_oracle[k] = ops
                    .evaluate_gate_infidelity(q, &[px, py, pz])
                    .unwrap();
            }
        });
        let regime_oracle = InhomogeneousNoise5Q {
            p_qubit: p_oracle,
            p_pair: chip.p_pair,
        };
        let oracle_lut = Fast5QubitLUTDecoder {
            lut: regime_oracle.bayes_optimal_lut(),
        };

        // Sample shots for Static / Dec-Only (static pulses)
        let counts_static = sample_shots(&regime_static.error_probs_32(), shots_per_window, 70_000 + t as u64);
        let mut syn_dec_only = [0u32; 16];
        let mut w_static = 0u64;
        let mut w_dec = 0u64;
        for (e, &cnt) in counts_static.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bits = e as u8;
            syn_dec_only[syndrome_5q(bits)] += cnt;
            if static_mwpm.decode(bits) != 0 {
                errs_static += cnt as u64;
                w_static += cnt as u64;
            }
            if dec_only_lut.decode(bits) != 0 {
                errs_dec_only += cnt as u64;
                w_dec += cnt as u64;
            }
        }

        // Sample shots for Self-Healing QEC (uses its own live compiled pulses!)
        let counts_heal = sample_shots(&regime_healed.error_probs_32(), shots_per_window, 80_000 + t as u64);
        let mut syn_heal = [0u32; 16];
        let mut w_heal = 0u64;
        for (e, &cnt) in counts_heal.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bits = e as u8;
            syn_heal[syndrome_5q(bits)] += cnt;
            if self_heal.fast_decoder.decode(bits) != 0 {
                errs_self_heal += cnt as u64;
                w_heal += cnt as u64;
            }
        }

        // Sample shots for Oracle
        let counts_oracle = sample_shots(&regime_oracle.error_probs_32(), shots_per_window, 90_000 + t as u64);
        let mut w_oracle = 0u64;
        for (e, &cnt) in counts_oracle.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            if oracle_lut.decode(e as u8) != 0 {
                errs_oracle += cnt as u64;
                w_oracle += cnt as u64;
            }
        }
        total_shots += shots_per_window as u64;

        // Slow feedback updates (ZERO data-qubit measurements, ZERO lookahead)
        let new_dec_lut = dec_only_tracker
            .observe_syndromes_and_update(&syn_dec_only)
            .unwrap();
        dec_only_lut.update_lut(new_dec_lut);

        let report = self_heal.observe_and_heal(&syn_heal, &ops).unwrap();
        slow_us_sum += report.slow_tracker_us;
        if !report.recompiled_qubits.is_empty() {
            total_recompiles += report.recompiled_qubits.len();
            compile_us_sum += report.pulse_compile_us;
        }

        if t == 0
            || t == 10
            || t == 15
            || t == 17
            || t == 20
            || t == 28
            || t == 30
            || t == 32
            || t == 35
            || t == 43
        {
            let phase = if t < 15 {
                "Nominal       "
            } else if t < 30 {
                "TLS on q1,q2  "
            } else {
                "TLS on q3,q4  "
            };
            println!(
                "  {:3} | {} | {:6.2}% |  {:6.2}% |   {:6.2}% | {:6.2}% | {:?} g=[{:.2},{:.2},{:.2},{:.2},{:.2}]",
                t,
                phase,
                100.0 * w_static as f64 / shots_per_window as f64,
                100.0 * w_dec as f64 / shots_per_window as f64,
                100.0 * w_heal as f64 / shots_per_window as f64,
                100.0 * w_oracle as f64 / shots_per_window as f64,
                report.recompiled_qubits,
                report.est_g_swap[0],
                report.est_g_swap[1],
                report.est_g_swap[2],
                report.est_g_swap[3],
                report.est_g_swap[4],
            );
        }
    }

    let r_static = 100.0 * errs_static as f64 / total_shots as f64;
    let r_dec = 100.0 * errs_dec_only as f64 / total_shots as f64;
    let r_heal = 100.0 * errs_self_heal as f64 / total_shots as f64;
    let r_oracle = 100.0 * errs_oracle as f64 / total_shots as f64;
    let avg_compile_us = if total_recompiles > 0 {
        compile_us_sum / (total_recompiles as f64)
    } else {
        0.0
    };

    println!("\n  ---------------------------------------------------------------------------------------");
    println!("  OVERALL LOGICAL ERROR RATE ({total_shots} live shots, ZERO data-qubit calibration):");
    println!("    1. Static MWPM + Static Pulses : {:6.2}%", r_static);
    println!("    2. Decoder-Only Adaptive LUT   : {:6.2}%  ({:.2}x lower than Static)", r_dec, r_static / r_dec.max(1e-6));
    println!("    3. Self-Healing QEC (DarkForest): {:6.2}%  ({:.2}x lower than Static, {:.2}x lower than Dec-Only)", r_heal, r_static / r_heal.max(1e-6), r_dec / r_heal.max(1e-6));
    println!("    4. Oracle (Exact TLS + Bayes)  : {:6.2}%", r_oracle);
    println!("  ---------------------------------------------------------------------------------------");
    println!(
        "  Slow autograd tracker avg: {:.1} us/window | Neural pulse recompile avg: {:.1} us/qubit ({} live heals)",
        slow_us_sum / (total_windows as f64),
        avg_compile_us,
        total_recompiles
    );
}
