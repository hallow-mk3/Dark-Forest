//! Split Fast-Loop / Slow-Loop 3-Qubit QEC Drift Tracking Experiment.
//!
//! - **Fast Loop (`Fast3QubitLUTDecoder`)**: 4-byte lookup table `[u8; 4]`,
//!   zero allocation, zero floats, zero autograd (~0.5 ns/shot).
//! - **Slow Loop (`Slow3QubitDriftTracker`)**: runs asynchronously on 400-shot
//!   calibration windows via Dark Forest's autograd (`softmax` + `shot_nll_loss`)
//!   and atomically pushes an updated 4-byte LUT to the fast decoder.
//!
//! Hardware noise shifts across 3 distinct phases (60 windows total):
//! - Windows  0..20: independent-dominated noise (`p_x = 0.06`, `p_pair = 0.01`)
//! - Windows 20..40: Q0-Q1 correlated crosstalk burst (`p_01 = 0.18`)
//! - Windows 40..60: Q1-Q2 correlated crosstalk burst (`p_12 = 0.18`)
//!
//! Evaluation is strictly one-step-ahead on separate held-out test QEC cycles.

use darkforest_core::quantum::{
    drifting_3q_noise_schedule, sample_shots, Fast3QubitLUTDecoder, Slow3QubitDriftTracker,
    MASK_III, MASK_IIX, MASK_IXI, MASK_IXX, MASK_XII, MASK_XXI,
};
use std::time::Instant;

fn mask_name(m: u8) -> &'static str {
    match m {
        MASK_III => "III",
        MASK_XII => "XII",
        MASK_IXI => "IXI",
        MASK_IIX => "IIX",
        MASK_XXI => "XXI",
        MASK_IXX => "IXX",
        _ => "???",
    }
}

fn main() {
    println!("================================================================================");
    println!("  Split Fast/Slow QEC: 4-Byte Fast LUT + Slow Autograd Correlated-Drift Tracker");
    println!("================================================================================\n");

    let total_windows = 60usize;
    let test_shots = 500u32;
    let cal_shots = 400u32;

    let static_lut = Fast3QubitLUTDecoder::majority_vote();
    let mut adaptive_lut = Fast3QubitLUTDecoder::majority_vote();
    let mut slow_loop = Slow3QubitDriftTracker::new(0.25, 10).unwrap();

    let mut raw_errs = 0u64;
    let mut static_errs = 0u64;
    let mut adaptive_errs = 0u64;
    let mut oracle_errs = 0u64;
    let mut total_test = 0u64;
    let mut slow_us_total = 0.0f64;

    println!("  win | phase      | fast LUT [s1, s2] | Static LER | Adaptive LER | Oracle LER");
    println!("  ----+------------+-------------------+------------+--------------+-----------");

    for t in 0..total_windows {
        let regime = drifting_3q_noise_schedule(t, total_windows);
        let probs = regime.probs_from_zero();
        let oracle_lut = Fast3QubitLUTDecoder {
            lut: regime.oracle_lut(),
        };

        // 1. Held-out test QEC cycles (evaluated BEFORE slow loop sees window t)
        let test_counts = sample_shots(&probs, test_shots, 30_000 + t as u64);
        let mut w_static = 0u64;
        let mut w_adapt = 0u64;
        let mut w_oracle = 0u64;
        for (bits, &cnt) in test_counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let b = bits as u8;
            if b != 0 {
                raw_errs += cnt as u64;
            }
            if static_lut.decode(b) != 0 {
                static_errs += cnt as u64;
                w_static += cnt as u64;
            }
            if adaptive_lut.decode(b) != 0 {
                adaptive_errs += cnt as u64;
                w_adapt += cnt as u64;
            }
            if oracle_lut.decode(b) != 0 {
                oracle_errs += cnt as u64;
                w_oracle += cnt as u64;
            }
            total_test += cnt as u64;
        }

        if t == 0
            || t == 10
            || t == 20
            || t == 21
            || t == 22
            || t == 30
            || t == 40
            || t == 41
            || t == 42
            || t == 55
        {
            let phase = if t < 20 {
                "Indep     "
            } else if t < 40 {
                "Q0-Q1 XXI "
            } else {
                "Q1-Q2 IXX "
            };
            println!(
                "  {:3} | {} | [{}, {}]        |     {:5.2}% |       {:5.2}% |     {:5.2}%",
                t,
                phase,
                mask_name(adaptive_lut.lut[1]),
                mask_name(adaptive_lut.lut[2]),
                100.0 * (w_static as f64) / (test_shots as f64),
                100.0 * (w_adapt as f64) / (test_shots as f64),
                100.0 * (w_oracle as f64) / (test_shots as f64),
            );
        }

        // 2. Slow autograd loop observes separate calibration shots -> pushes 4-byte LUT
        let cal_c = sample_shots(&probs, cal_shots, 40_000 + t as u64);
        let cal_arr: [u32; 8] = cal_c.try_into().unwrap();
        let t_slow = Instant::now();
        let new_lut = slow_loop.observe_window_and_update(&cal_arr).unwrap();
        slow_us_total += t_slow.elapsed().as_secs_f64() * 1e6;
        adaptive_lut.update_lut(new_lut);
    }

    // Benchmark pure 4-byte Fast LUT decoder latency (1,000,000 syndromes)
    let t_fast = Instant::now();
    let mut sink = 0u64;
    for i in 0..1_000_000u32 {
        let bits = (i & 7) as u8;
        sink += adaptive_lut.decode(bits) as u64;
    }
    let fast_ns = t_fast.elapsed().as_secs_f64() * 1e9 / 1_000_000.0;
    let _ = std::hint::black_box(sink);

    println!("\n  --- Honest One-Step-Ahead Summary (60 windows x 500 held-out cycles) ---");
    println!(
        "  Uncorrected Physical Error Rate : {:5.2}%",
        100.0 * (raw_errs as f64) / (total_test as f64)
    );
    println!(
        "  Static Majority-Vote LUT LER    : {:5.2}%",
        100.0 * (static_errs as f64) / (total_test as f64)
    );
    println!(
        "  Adaptive 4-Byte Fast LUT LER    : {:5.2}%  (updated by Slow Autograd Loop)",
        100.0 * (adaptive_errs as f64) / (total_test as f64)
    );
    println!(
        "  Omniscient Oracle LUT LER       : {:5.2}%",
        100.0 * (oracle_errs as f64) / (total_test as f64)
    );
    println!(
        "  Latency split                   : Fast LUT = {:.2} ns/shot (4 bytes) | Slow Autograd = {:.1} µs/window",
        fast_ns,
        slow_us_total / (total_windows as f64)
    );
}
