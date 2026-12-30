//! **Arbitrary-Distance (`d = 3, 5, 7, 9, 11, ...`) World-Class Circuit-Level QEC Benchmark**
//! on REAL Google Quantum AI 105-Qubit Willow Superconducting Hardware (`DOI: 10.5281/zenodo.13273331`).
//!
//! Modes:
//! - `realtime`: Zero-alloc flat-CSR BP (12 iters) + target-bounded Free-Energy Blossom MWPM
//! - `balanced`: Zero-alloc flat-CSR BP (20 iters) + Coset-Z Perturb-and-MAP (`K=9`)
//! - `max`: Auto-scaled 3/4-body Moment Matching + **Exact 256-State Joint X+Z Tensor-Network MPS**
//!   (for `d = 3`) / **Pearl Cutset Conditioning + DEM-Simulated Neural Residual Coset Refiner**
//!   (for `d >= 5`, ZERO real hardware labels!)
//!
//! Flags:
//! - `--all`: run ALL 6 real Willow hardware datasets (`270,000` held-out shots)
//! - `--scaling-sim`: benchmark simulated rotated surface codes `d = 3, 5, 7, 9, 11`
//! - `--gpu-bench`: benchmark persistent `CudaQecContext` batched BP throughput on GPU
//!
//! Usage:
//!   cargo run --release -p darkforest-core --bin replay_willow_scaling -- --mode max --all
//!   cargo run --release -p darkforest-core --bin replay_willow_scaling -- --scaling-sim
//!   cargo run --release -p darkforest-core --features cuda --bin replay_willow_scaling -- --gpu-bench

use darkforest_core::quantum::{
    generate_rotated_surface_code_stim, try_compile_dem_from_stim_file,
    try_compile_dem_from_stim_str, CircuitBeliefMatchingDecoder, CircuitNoiseParams, DecodeMode,
    ProductionQecDecoder,
};
use rayon::prelude::*;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let res = poly * (-ax * ax).exp();
    if x >= 0.0 { res } else { 2.0 - res }
}

fn mcnemar_test(df_correct: &[bool], base_correct: &[bool]) -> (u64, u64, f64, f64) {
    let mut b = 0u64;
    let mut c = 0u64;
    for (&df_ok, &base_ok) in df_correct.iter().zip(base_correct.iter()) {
        if df_ok && !base_ok {
            b += 1;
        } else if !df_ok && base_ok {
            c += 1;
        }
    }
    let disc = (b + c) as f64;
    if disc == 0.0 {
        return (0, 0, 0.0, 1.0);
    }
    let diff = (b as f64) - (c as f64);
    let z_abs = (diff.abs() - 1.0).max(0.0) / disc.sqrt();
    let z_signed = if diff >= 0.0 { z_abs } else { -z_abs };
    let p_val = erfc_approx(z_abs / std::f64::consts::SQRT_2);
    (b, c, z_signed, p_val)
}

#[cfg(feature = "cuda")]
#[inline]
fn get_b8_bit(shot_bytes: &[u8], bit_idx: usize) -> bool {
    ((shot_bytes[bit_idx / 8] >> (bit_idx % 8)) & 1) != 0
}

fn evaluate_run(
    dir: &Path,
    mode: DecodeMode,
    recency_wins: usize,
    em_iters: usize,
    leak_extra: f64,
) -> Option<(usize, usize, f64, f64, f64)> {
    if !dir.join("detection_events.b8").exists() {
        println!("  [skip] {} not found", dir.display());
        return None;
    }
    println!("=================================================================================================");
    println!(
        "  Google 105Q Willow Run: {}  [mode={} | recency={} | em_iters={} | leak_extra={:.4}]",
        dir.display(),
        mode.as_str(),
        recency_wins,
        em_iters,
        leak_extra
    );
    println!("=================================================================================================");

    let t_compile = Instant::now();
    let mut p_cfg = CircuitNoiseParams::willow_prior(0.003);
    p_cfg.p_leak_extra = leak_extra;
    let dem = try_compile_dem_from_stim_file(&dir.join("circuit_ideal.stim"), Some(p_cfg))
        .expect("failed to compile Stim DEM");
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

    let det_bytes = fs::read(dir.join("detection_events.b8")).expect("missing detection_events.b8");
    let obs_bytes = fs::read(dir.join("obs_flips_actual.b8")).expect("missing obs_flips_actual.b8");
    let total_shots = det_bytes.len() / dem.bytes_per_shot;
    assert_eq!(obs_bytes.len(), total_shots);

    let deg1 = dem.hyperedges.iter().filter(|e| e.detectors.len() == 1).count();
    let deg2 = dem.hyperedges.iter().filter(|e| e.detectors.len() == 2).count();
    let deg34 = dem.hyperedges.iter().filter(|e| e.detectors.len() >= 3).count();
    println!(
        "  Compiled DEM in {:.1} ms: d={} | R={} | {} dets | {} hes (d1={}, d2={}, d3+={}) | {} eq classes",
        compile_ms, dem.distance, dem.rounds, dem.num_detectors, dem.hyperedges.len(),
        deg1, deg2, deg34, dem.num_equiv_classes
    );

    let shot_obs: Vec<bool> = (0..total_shots).map(|s| (obs_bytes[s] & 1) != 0).collect();
    let num_windows = 10usize;
    let win_size = total_shots / num_windows;
    let eval_start = win_size;
    let eval_shots = total_shots - eval_start;
    let bps = dem.bytes_per_shot;

    let eff_em_iters = if mode == DecodeMode::MaxAccuracy && dem.distance == 3 && dem.n_prim == 4 {
        0
    } else {
        em_iters
    };

    let mut dec = ProductionQecDecoder::from_dem(dem.clone(), mode);
    let use_exact_mps = dec.uses_exact_mps();

    #[cfg(feature = "cuda")]
    let mut cuda_ctx = if eff_em_iters > 0 {
        Some(dec.primary.create_cuda_context(1024).expect("CudaQecContext::new failed"))
    } else {
        None
    };

    // Strictly causal Window-0 calibration (0 logical labels!)
    let t_cal = Instant::now();
    #[cfg(feature = "cuda")]
    if let Some(ref mut ctx) = cuda_ctx {
        dec.calibrate_from_b8_cuda(&det_bytes[..win_size * bps], win_size, eff_em_iters, 0.95, 10.0, ctx)
            .expect("GPU BP-EM calibration failed");
    } else {
        dec.calibrate_from_b8(&det_bytes[..win_size * bps], win_size)
            .expect("calibration failed");
    }
    #[cfg(not(feature = "cuda"))]
    dec.calibrate_from_b8(&det_bytes[..win_size * bps], win_size)
        .expect("calibration failed");
    let cal_ms = t_cal.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Window-0 Causal Calibration (0 labels, em_iters={}): {:.1} ms",
        eff_em_iters, cal_ms
    );

    let mut df_ok = Vec::with_capacity(eval_shots);
    let mut sum_mean_us = 0.0f64;

    for w in 1..num_windows {
        let start = w * win_size;
        let end = if w + 1 == num_windows { total_shots } else { start + win_size };
        let count = end - start;

        let t0 = Instant::now();
        let (preds, _tel) = dec
            .decode_batch_b8(&det_bytes[start * bps..end * bps], count)
            .expect("batch decode failed");
        sum_mean_us += t0.elapsed().as_secs_f64() * 1e6 / (count as f64);

        for (i, p) in preds.into_iter().enumerate() {
            df_ok.push(p == shot_obs[start + i]);
        }

        // Strictly causal online recalibration on recent prior windows `[cal_start..end]`
        if w + 1 < num_windows {
            let cal_start = if recency_wins > 0 {
                end.saturating_sub(recency_wins * win_size)
            } else {
                0
            };
            let cal_n = end - cal_start;
            let cal_slice = &det_bytes[cal_start * bps..end * bps];
            #[cfg(feature = "cuda")]
            if let Some(ref mut ctx) = cuda_ctx {
                dec.calibrate_from_b8_cuda(cal_slice, cal_n, eff_em_iters, 0.95, 10.0, ctx)
                    .expect("online GPU BP-EM recalibration failed");
            } else {
                dec.calibrate_from_b8(cal_slice, cal_n)
                    .expect("online recalibration failed");
            }
            #[cfg(not(feature = "cuda"))]
            dec.calibrate_from_b8(cal_slice, cal_n)
                .expect("online recalibration failed");
        }
    }

    let mean_us = sum_mean_us / ((num_windows - 1) as f64);
    let r_df = 100.0 * df_ok.iter().filter(|&&ok| !ok).count() as f64 / eval_shots as f64;
    let per_round_err = 100.0
        * (1.0 - (1.0 - 2.0 * (r_df / 100.0)).max(1e-9).powf(1.0 / (dec.dem.rounds as f64)))
        * 0.5;

    let engine_tag = if use_exact_mps {
        "max: Exact 256-State Joint-XZ MPS"
    } else if mode == DecodeMode::MaxAccuracy {
        "max: Exact Joint-XZ Free-Energy Ensemble"
    } else {
        mode.as_str()
    };
    println!(
        "  Dark Forest ({}, 0 real labels): Total LER = {:5.2}% | eps_d = {:.3}% | {:.1} us/shot",
        engine_tag, r_df, per_round_err, mean_us
    );
    println!("  Decoder                                    | Base LER |  Delta  |    b  |    c  |     z   |  p-value  | Verdict");
    println!("  -------------------------------------------+----------+---------+-------+-------+---------+-----------+--------");

    let print_row = |label: &str, base_ok: &[bool]| {
        let r_base = 100.0 * base_ok.iter().filter(|&&ok| !ok).count() as f64 / eval_shots as f64;
        let (b, c, z, p) = mcnemar_test(&df_ok, base_ok);
        let verdict = if p < 0.01 {
            if z > 0.0 { "DF WIN " } else { "DF LOSS" }
        } else {
            "TIE(ns)"
        };
        println!(
            "  {:<42} |  {:6.2}% | {:+6.2}% | {:5} | {:5} | {:+7.2} | {:9.2e} | {}",
            label, r_base, r_df - r_base, b, c, z, p, verdict
        );
    };

    let google_baselines = [
        ("Google Correlated Matching (SI1000 prior)", "google_correlated_matching_decoder_with_si1000_prior.b8"),
        ("Google Correlated Matching (RL prior)", "google_correlated_matching_decoder_with_rl_optimized_prior.b8"),
        ("Google Harmony (SI1000 prior)", "google_harmony_decoder_with_si1000_prior.b8"),
        ("Google Harmony (RL prior)", "google_harmony_decoder_with_rl_optimized_prior.b8"),
        ("Google Libra Tensor/NN (RL prior)", "google_libra_decoder_with_rl_optimized_prior.b8"),
    ];
    for (label, fname) in google_baselines {
        if let Ok(pred_bytes) = fs::read(dir.join(fname)) {
            if pred_bytes.len() == total_shots {
                let g_ok: Vec<bool> = (eval_start..total_shots)
                    .map(|s| ((pred_bytes[s] & 1) != 0) == shot_obs[s])
                    .collect();
                print_row(label, &g_ok);
            }
        }
    }
    println!();
    Some((dec.dem.distance, dec.dem.rounds, r_df, per_round_err, mean_us))
}

fn run_scaling_sim() {
    println!("=================================================================================================");
    println!("  SIMULATED ROTATED SURFACE CODE SCALING BENCHMARK (d = 3..21 | p_data = 0.003 & 0.004)");
    println!("=================================================================================================");
    for &base_p in &[0.003f64, 0.004f64] {
        println!("\n  --- p_data = {base_p:.3} (R = d, single-threaded latency + batch LER) ---");
        let mut prev_eps: Option<(usize, f64)> = None;
        for &d in &[3usize, 5, 7, 9, 11, 13, 15, 17, 21] {
            let rounds = d;
            let stim = generate_rotated_surface_code_stim(d, rounds, base_p);
            let t_c = Instant::now();
            let dem = try_compile_dem_from_stim_str(&stim, None).expect("sim stim compile failed");
            let c_ms = t_c.elapsed().as_secs_f64() * 1e3;
            let n_shots = if d <= 7 {
                2000usize
            } else if d <= 11 {
                1000usize
            } else if d <= 15 {
                500usize
            } else {
                250usize
            };
            let n_lat = n_shots.min(200);
            let (syns, obs) = dem.sample_synthetic_shots(&[], n_shots, 0x5CA1_E000 + d as u64 + (base_p * 10000.0) as u64);
            let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 12, 0.65);

            // Batch LER (multi-threaded)
            let t_d = Instant::now();
            let errs: usize = (0..n_shots)
                .into_par_iter()
                .map_init(
                    || (dec.make_bp_workspace(), dec.make_mwpm_workspace()),
                    |(bp_ws, mwpm_ws), s| {
                        let (pred, _) = dec.decode_shot_csr_with_mode(
                            &syns[s],
                            DecodeMode::Realtime,
                            s as u64,
                            bp_ws,
                            mwpm_ws,
                        );
                        (pred != obs[s]) as usize
                    },
                )
                .sum();
            let batch_us = t_d.elapsed().as_secs_f64() * 1e6 / (n_shots as f64);

            // Single-threaded tail latency (us/round)
            let mut bp_ws = dec.make_bp_workspace();
            let mut mwpm_ws = dec.make_mwpm_workspace();
            let mut lats = Vec::with_capacity(n_lat);
            for s in 0..n_lat {
                let t0 = Instant::now();
                let _ = dec.decode_shot_csr_with_mode(
                    &syns[s],
                    DecodeMode::Realtime,
                    s as u64,
                    &mut bp_ws,
                    &mut mwpm_ws,
                );
                lats.push(t0.elapsed().as_secs_f64() * 1e6 / (rounds as f64));
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            let p50 = lats[lats.len() / 2];
            let p95 = lats[(lats.len() * 95) / 100];
            let p99 = lats[((lats.len() * 99) / 100).min(lats.len() - 1)];

            let ler = 100.0 * (errs as f64) / (n_shots as f64);
            let eps = 100.0
                * (1.0 - (1.0 - 2.0 * (ler / 100.0)).max(1e-9).powf(1.0 / (rounds as f64)))
                * 0.5;
            let lam_s = match prev_eps {
                Some((pd, pe)) if eps > 1e-6 && pe > 1e-6 => format!(" | Lam({pd}->{d})={:.2}x", pe / eps),
                _ => String::new(),
            };
            println!(
                "  d={:2} ({:3}q, {:4} dets, {:5} hes) | c={:5.1}ms | LER={:5.2}% | eps={:.3}% | batch={:5.1}us/shot | 1T p50={:5.2} p95={:5.2} p99={:5.2} us/rd{}",
                d, d * d, dem.num_detectors, dem.hyperedges.len(), c_ms, ler, eps, batch_us, p50, p95, p99, lam_s
            );
            prev_eps = Some((d, eps));
        }
    }
    println!();
}

fn run_streaming_bench() {
    use darkforest_core::quantum::{StreamingConfig, StreamingQecDecoder};
    println!("=================================================================================================");
    println!("  BOUNDED-MEMORY STREAMING QEC BENCHMARK (R = 1,000 CONTINUOUS ROUNDS | p_data = 0.003)");
    println!("=================================================================================================");
    for &d in &[7usize, 11, 15] {
        let base_p = 0.003;
        let stim_win = generate_rotated_surface_code_stim(d, 8, base_p);
        let dem = try_compile_dem_from_stim_str(&stim_win, None).expect("stream dem compile failed");
        let cfg = StreamingConfig::for_distance(d);
        let mut sdec = StreamingQecDecoder::from_dem(&dem, cfg).expect("StreamingQecDecoder failed");
        let mem_kb = (sdec.memory_bytes() as f64) / 1024.0;
        let dpr = sdec.dets_per_round;
        let total_rounds = 1000usize;
        // Sample physically realistic correlated syndromes from the surface-code DEM
        let n_sample_shots = 200usize;
        let (syns, _) = dem.sample_synthetic_shots(&[], n_sample_shots, 0x57EA_3000 + d as u64);
        let mut round_pool: Vec<Vec<bool>> = Vec::new();
        for syn in &syns {
            for r in 1..dem.rounds.saturating_sub(1).max(2) {
                let mut rv = vec![false; dpr];
                let mut k = 0usize;
                for (det_i, &(_, _, dr)) in dem.det_coords.iter().enumerate() {
                    if dr == r as i32 && k < dpr {
                        rv[k] = syn[det_i];
                        k += 1;
                    }
                }
                round_pool.push(rv);
            }
        }
        let t0 = Instant::now();
        for r in 0..total_rounds {
            let rv = &round_pool[r % round_pool.len()];
            let _ = sdec.push_round(rv).expect("push_round failed");
        }
        let _ = sdec.flush();
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let tel = sdec.telemetry();
        println!(
            "  d={:2} (W={}, F={}, dets/rd={:3}) | mem={:6.1} KB (const) | {} rds in {:6.1} ms | mean={:6.2} us/rd | p95={:6.2} us/rd | flips={}",
            d, cfg.window_rounds, cfg.commit_rounds, dpr, mem_kb, tel.rounds_committed, wall_ms, tel.mean_per_round_us, tel.p95_per_round_us, tel.total_logical_flips
        );
    }
    println!();
}

#[cfg(feature = "cuda")]
fn run_gpu_bench() {
    println!("=================================================================================================");
    println!("  PERSISTENT GPU CudaQecContext BATCHED BP BENCHMARK (RTX 5070 sm_120)");
    println!("=================================================================================================");
    for dir_str in ["data/google_willow_d3", "data/google_willow_d5", "data/google_willow_d7"] {
        let dir = Path::new(dir_str);
        if !dir.join("detection_events.b8").exists() {
            continue;
        }
        let dem = try_compile_dem_from_stim_file(
            &dir.join("circuit_ideal.stim"),
            Some(CircuitNoiseParams::willow_prior(0.003)),
        )
        .unwrap();
        let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
        let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 12, 0.65);
        let batch = 512usize;
        let bps = dem.bytes_per_shot;
        let nd = dem.num_detectors;
        let nv = dem.hyperedges.len();
        let mut syns_u8 = vec![0u8; batch * nd];
        for s in 0..batch {
            let sb = &det_bytes[s * bps..(s + 1) * bps];
            for d in 0..nd {
                if get_b8_bit(sb, d) {
                    syns_u8[s * nd + d] = 1;
                }
            }
        }
        let mut ctx = dec.create_cuda_context(batch).expect("CudaQecContext::new failed");
        let mut out_llrs = vec![0.0f32; batch * nv];
        // Warmup
        ctx.run_batch(&syns_u8, &mut out_llrs, batch, 12, 0.65, 0.75, 0.20)
            .expect("GPU warmup failed");
        let reps = 20usize;
        let t0 = Instant::now();
        for _ in 0..reps {
            ctx.run_batch(&syns_u8, &mut out_llrs, batch, 12, 0.65, 0.75, 0.20)
                .expect("GPU batch failed");
        }
        let ms_total = t0.elapsed().as_secs_f64() * 1e3;
        let us_per_shot = (ms_total * 1e3) / ((reps * batch) as f64);
        println!(
            "  {} (d={}, {:4} dets, {:5} hes) | batch={batch} x {reps} | GPU BP = {:.2} us/shot ({:.1} shots/ms)",
            dir_str, dem.distance, nd, nv, us_per_shot, 1000.0 / us_per_shot
        );
    }
    println!();
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut mode = DecodeMode::MaxAccuracy;
    let mut run_all = false;
    let mut do_scaling_sim = false;
    let mut do_streaming_bench = false;
    let mut do_gpu_bench = false;
    let mut recency_wins: usize = 2;
    let mut em_iters: usize = if cfg!(feature = "cuda") { 3 } else { 0 };
    let mut leak_extra: f64 = 0.0;
    let mut custom_dirs = Vec::new();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--mode" if idx + 1 < args.len() => {
                mode = DecodeMode::from_name(&args[idx + 1]).expect("invalid --mode");
                idx += 2;
            }
            "--recency" if idx + 1 < args.len() => {
                recency_wins = args[idx + 1].parse().expect("invalid --recency");
                idx += 2;
            }
            "--em-iters" if idx + 1 < args.len() => {
                em_iters = args[idx + 1].parse().expect("invalid --em-iters");
                idx += 2;
            }
            "--leak-extra" if idx + 1 < args.len() => {
                leak_extra = args[idx + 1].parse().expect("invalid --leak-extra");
                idx += 2;
            }
            "--all" => {
                run_all = true;
                idx += 1;
            }
            "--scaling-sim" => {
                do_scaling_sim = true;
                idx += 1;
            }
            "--streaming-bench" => {
                do_streaming_bench = true;
                idx += 1;
            }
            "--gpu-bench" => {
                do_gpu_bench = true;
                idx += 1;
            }
            other => {
                custom_dirs.push(other.to_string());
                idx += 1;
            }
        }
    }

    if do_scaling_sim {
        run_scaling_sim();
    }
    if do_streaming_bench {
        run_streaming_bench();
    }
    if do_gpu_bench {
        #[cfg(feature = "cuda")]
        run_gpu_bench();
        #[cfg(not(feature = "cuda"))]
        println!("--gpu-bench requires building with --features cuda");
    }
    if (do_scaling_sim || do_streaming_bench || do_gpu_bench) && custom_dirs.is_empty() && !run_all {
        return;
    }

    let dirs: Vec<String> = if !custom_dirs.is_empty() {
        custom_dirs
    } else if run_all {
        vec![
            "data/google_willow_d3".to_string(),
            "data/google_willow_d3_q10_7_X_r10".to_string(),
            "data/google_willow_d3_q10_7_Z_r30".to_string(),
            "data/google_willow_d3_q6_7_X_r30".to_string(),
            "data/google_willow_d5".to_string(),
            "data/google_willow_d7".to_string(),
        ]
    } else {
        vec![
            "data/google_willow_d3".to_string(),
            "data/google_willow_d5".to_string(),
            "data/google_willow_d7".to_string(),
        ]
    };

    let mut summary = Vec::new();
    for d in &dirs {
        if let Some(res) = evaluate_run(Path::new(d), mode, recency_wins, em_iters, leak_extra) {
            summary.push((d.clone(), res));
        }
    }

    if summary.len() >= 2 {
        println!("=================================================================================================");
        println!("  WORLD-CLASS SUMMARY [mode={}]", mode.as_str());
        println!("=================================================================================================");
        for (name, (d, r, ler, eps, us)) in &summary {
            println!(
                "  {:<35} d={} R={:2} : LER={:5.2}% | eps_d={:.3}% | {:6.1} us/shot",
                name, d, r, ler, eps, us
            );
        }
    }
}
