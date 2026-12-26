//! Calibration-Free Syndrome-Only Fast/Slow QEC Drift Experiment (5-Qubit Code).
//!
//! The Slow Autograd Loop **never measures data qubits and never pauses the QPU**.
//! It observes ONLY the live 4-bit stabilizer syndrome stream (`s ∈ 0..16`),
//! tracks drifting correlated pair-crosstalk bursts `(p_01, p_12, p_23, p_34)`
//! online via Dark Forest's autograd (`differentiable_syndrome_probs` + `shot_nll_loss`),
//! and pushes an updated **16-byte Bayes-optimal LUT (`[u8; 16]`)** to the
//! nanosecond fast decoder.

use darkforest_core::quantum::{
    drifting_5q_noise_schedule, sample_shots, syndrome_5q, Fast5QubitLUTDecoder,
    SyndromeOnly5QTracker,
};
use std::time::Instant;

fn main() {
    println!("================================================================================");
    println!("  Calibration-Free Syndrome-Only QEC: 16-Byte Fast LUT + Slow Autograd Tracker");
    println!("================================================================================\n");

    let total_windows = 45usize;
    let shots_per_window = 600u32;

    let static_mwpm = Fast5QubitLUTDecoder::minimum_weight();
    let mut adaptive_lut = Fast5QubitLUTDecoder::minimum_weight();
    let mut slow_loop = SyndromeOnly5QTracker::new(0.25, 10).unwrap();

    let mut static_errs = 0u64;
    let mut adaptive_errs = 0u64;
    let mut oracle_errs = 0u64;
    let mut total_shots = 0u64;
    let mut slow_us_total = 0.0f64;

    println!("  win | phase       | inferred p_pair [01, 12, 23, 34] | Static MWPM | Adaptive | Oracle");
    println!("  ----+-------------+----------------------------------+-------------+----------+-------");

    for t in 0..total_windows {
        let regime = drifting_5q_noise_schedule(t, total_windows);
        let p32 = regime.error_probs_32();
        let oracle_lut = Fast5QubitLUTDecoder {
            lut: regime.bayes_optimal_lut(),
        };

        // Live QEC window: decode with current fast LUTs (one-step-ahead, no lookahead)
        // and collect ONLY the 16 live stabilizer syndrome counts!
        let err_counts = sample_shots(&p32, shots_per_window, 50_000 + t as u64);
        let mut syn_counts = [0u32; 16];
        let mut w_static = 0u64;
        let mut w_adapt = 0u64;
        let mut w_oracle = 0u64;

        for (e, &cnt) in err_counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bits = e as u8;
            syn_counts[syndrome_5q(bits)] += cnt;

            if static_mwpm.decode(bits) != 0 {
                static_errs += cnt as u64;
                w_static += cnt as u64;
            }
            if adaptive_lut.decode(bits) != 0 {
                adaptive_errs += cnt as u64;
                w_adapt += cnt as u64;
            }
            if oracle_lut.decode(bits) != 0 {
                oracle_errs += cnt as u64;
                w_oracle += cnt as u64;
            }
            total_shots += cnt as u64;
        }

        // Slow autograd loop sees ONLY syn_counts[0..16] (ZERO data-qubit measurements!)
        let t_slow = Instant::now();
        let new_lut = slow_loop.observe_syndromes_and_update(&syn_counts).unwrap();
        slow_us_total += t_slow.elapsed().as_secs_f64() * 1e6;
        adaptive_lut.update_lut(new_lut);

        if t == 0
            || t == 10
            || t == 15
            || t == 17
            || t == 25
            || t == 30
            || t == 32
            || t == 42
        {
            let est = slow_loop.current_regime().unwrap();
            let phase = if t < 15 {
                "Indep      "
            } else if t < 30 {
                "Left Burst "
            } else {
                "Right Burst"
            };
            println!(
                "  {:3} | {} | [{:.2}, {:.2}, {:.2}, {:.2}]             |      {:5.2}% |   {:5.2}% | {:5.2}%",
                t,
                phase,
                est.p_pair[0],
                est.p_pair[1],
                est.p_pair[2],
                est.p_pair[3],
                100.0 * (w_static as f64) / (shots_per_window as f64),
                100.0 * (w_adapt as f64) / (shots_per_window as f64),
                100.0 * (w_oracle as f64) / (shots_per_window as f64),
            );
        }
    }

    // Benchmark 16-byte Fast LUT latency (1,000,000 syndromes)
    let t_fast = Instant::now();
    let mut sink = 0u64;
    for i in 0..1_000_000u32 {
        sink += adaptive_lut.decode((i & 31) as u8) as u64;
    }
    let fast_ns = t_fast.elapsed().as_secs_f64() * 1e9 / 1_000_000.0;
    let _ = std::hint::black_box(sink);

    println!("\n  --- Honest One-Step-Ahead Summary (45 windows x 600 live QEC cycles, ZERO calibration shots) ---");
    println!(
        "  Static Minimum-Weight (MWPM) LUT LER : {:5.2}%",
        100.0 * (static_errs as f64) / (total_shots as f64)
    );
    println!(
        "  Syndrome-Only Adaptive Fast LUT LER  : {:5.2}%",
        100.0 * (adaptive_errs as f64) / (total_shots as f64)
    );
    println!(
        "  Omniscient Oracle 16-Byte LUT LER    : {:5.2}%",
        100.0 * (oracle_errs as f64) / (total_shots as f64)
    );
    println!(
        "  Latency split                        : Fast LUT = {:.2} ns/shot (16 bytes) | Slow Autograd = {:.2} ms/window",
        fast_ns,
        slow_us_total / (total_windows as f64) / 1000.0
    );
}
