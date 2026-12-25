//! Split Fast-Loop / Slow-Loop Single-Qubit Drift Tracking Experiment.
//!
//! Simulates a single qubit whose `|1> -> |0>` relaxation probability `p_true(t)`
//! drifts smoothly over 60 windows and undergoes a sudden +0.12 telegraphic jump
//! at `t = 30`.
//!
//! - **Fast Loop (`FastSingleQubitDecider`)**: tiny, zero-allocation, zero-autograd
//!   decision & readout-mitigation state running in nanoseconds.
//! - **Slow Loop (`SlowDriftTracker`)**: runs asynchronously on 300-shot windows
//!   using Dark Forest's autograd (`amplitude_damping_kraus` + `shot_nll_loss`)
//!   and pushes updated error-rate estimates to the fast loop.
//!
//! Evaluation is strictly one-step-ahead (evaluated on held-out shots *before*
//! the slow loop sees window `t`).

use darkforest_core::quantum::{
    drifting_error_rate, sample_shots, FastSingleQubitDecider, SlowDriftTracker,
};
use std::time::Instant;

fn main() {
    println!("=============================================================================");
    println!("  Split Fast/Slow Loop: Single-Qubit Online Drift Tracking (One-Step-Ahead)");
    println!("=============================================================================\n");

    let total_windows = 60usize;
    let shots_per_window = 300u32;
    let init_p = drifting_error_rate(0, total_windows, true);

    let static_fast = FastSingleQubitDecider::new(init_p);
    let mut adaptive_fast = FastSingleQubitDecider::new(init_p);
    let mut slow_loop = SlowDriftTracker::new(init_p, 0.12, 8).unwrap();

    let mut static_sq_err = 0.0f32;
    let mut adaptive_sq_err = 0.0f32;
    let mut static_nll = 0.0f32;
    let mut adaptive_nll = 0.0f32;
    let mut oracle_nll = 0.0f32;
    let mut raw_z_sq = 0.0f32;
    let mut static_z_sq = 0.0f32;
    let mut adaptive_z_sq = 0.0f32;
    let mut slow_us_total = 0.0f64;

    println!("  win | p_true | p_static | p_slow | |err_slow| | note");
    println!("  ----+--------+----------+--------+------------+------------------------");

    for t in 0..total_windows {
        let p_true = drifting_error_rate(t, total_windows, true);
        let probs = [p_true, 1.0 - p_true];

        // 1. Held-out test batch (strictly before slow loop sees window t)
        let test_c = sample_shots(&probs, shots_per_window, 10_000 + t as u64);
        let test_counts = [test_c[0], test_c[1]];

        let oracle = FastSingleQubitDecider::new(p_true);
        static_sq_err += (static_fast.est_error_rate - p_true).powi(2);
        adaptive_sq_err += (adaptive_fast.est_error_rate - p_true).powi(2);
        static_nll += static_fast.eval_nll(test_counts);
        adaptive_nll += adaptive_fast.eval_nll(test_counts);
        oracle_nll += oracle.eval_nll(test_counts);

        // Empirical <Z> for ideal |1> (true ideal <Z> = -1.0)
        let raw_z = (test_counts[0] as f32 - test_counts[1] as f32) / (shots_per_window as f32);
        let mit_static_z = static_fast.mitigate_z_expectation(raw_z);
        let mit_adapt_z = adaptive_fast.mitigate_z_expectation(raw_z);
        raw_z_sq += (raw_z - (-1.0)).powi(2);
        static_z_sq += (mit_static_z - (-1.0)).powi(2);
        adaptive_z_sq += (mit_adapt_z - (-1.0)).powi(2);

        // 2. Slow autograd loop observes separate training shots and updates fast loop
        let train_c = sample_shots(&probs, shots_per_window, 20_000 + t as u64);
        let t_slow = Instant::now();
        let new_p = slow_loop
            .observe_window_and_update([train_c[0], train_c[1]])
            .unwrap();
        slow_us_total += t_slow.elapsed().as_secs_f64() * 1e6;
        adaptive_fast.update_from_slow_loop(new_p);

        if t % 6 == 0 || t == 29 || t == 30 || t == 31 || t == 33 || t == total_windows - 1 {
            let note = if t == 30 {
                "<- sudden +0.12 jump"
            } else if t == 31 || t == 33 {
                "<- slow loop catching up"
            } else {
                ""
            };
            println!(
                "  {:3} | {:.4} |   {:.4} | {:.4} |     {:.4} | {}",
                t,
                p_true,
                static_fast.est_error_rate,
                adaptive_fast.est_error_rate,
                (adaptive_fast.est_error_rate - p_true).abs(),
                note
            );
        }
    }

    // Benchmark pure fast-loop latency (100,000 calls, zero allocation)
    let t_fast = Instant::now();
    let mut sink = 0.0f32;
    for i in 0..100_000u32 {
        let z = -0.7 + ((i & 7) as f32) * 0.01;
        sink += adaptive_fast.mitigate_z_expectation(z);
    }
    let fast_ns = t_fast.elapsed().as_secs_f64() * 1e9 / 100_000.0;
    let _ = std::hint::black_box(sink);

    let n = total_windows as f32;
    println!("\n  --- Honest One-Step-Ahead Summary (60 windows x 300 shots) ---");
    println!(
        "  Tracking RMSE |p_hat - p_true| : Static = {:.4} | Adaptive Slow Loop = {:.4}",
        (static_sq_err / n).sqrt(),
        (adaptive_sq_err / n).sqrt()
    );
    println!(
        "  Held-out NLL (lower is better) : Static = {:.4} | Adaptive = {:.4} | Oracle = {:.4}",
        static_nll / n,
        adaptive_nll / n,
        oracle_nll / n
    );
    println!(
        "  Mitigated <Z> RMSE (ideal -1)  : Raw = {:.4} | Static = {:.4} | Adaptive = {:.4}",
        (raw_z_sq / n).sqrt(),
        (static_z_sq / n).sqrt(),
        (adaptive_z_sq / n).sqrt()
    );
    println!(
        "  Latency split                  : Fast Loop = {:.1} ns/call | Slow Loop = {:.1} µs/window",
        fast_ns,
        slow_us_total / (total_windows as f64)
    );
}
