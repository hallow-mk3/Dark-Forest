//! Replay REAL Google Quantum AI 105-Qubit Willow Superconducting Hardware Data
//! (`DOI: 10.5281/zenodo.13273331`, `d3_at_q10_7/X/r30`, 50,000 real cryogenic shots)
//! through Dark Forest's calibration-free 3D Space-Time Surface Code tracker &
//! exact MWPM decoder!

use darkforest_core::quantum::{
    differentiable_dem_moment_loss, DemEdgeKind, FastSurfaceCodeDecoder, SurfaceCode3DDem,
};
use darkforest_core::autograd::Value;
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::ops::sigmoid;
use darkforest_core::tensor::Tensor;
use std::fs;
use std::time::Instant;

/// Map the 4 X-stabilizer detectors per round from Willow's 240-detector layout:
/// - Round 0: indices `[0, 1, 2, 3]` -> `(9,5), (9,7), (11,7), (11,9)`
/// - Round r in 1..=29: base = `4 + (r - 1) * 8`, X-stabs at offsets `[0, 2, 5, 7]`
/// - Round 30 (final data readout): indices `[236, 237, 238, 239]`
///
/// Reordered to match `SurfaceCode3DDem::rotated_d3(30)` stabilizer indexing:
/// - `stab 0` (bulk):     `(9,7)`  (weight-4)
/// - `stab 1` (bulk):     `(11,7)` (weight-4)
/// - `stab 2` (boundary): `(9,5)`  (weight-2)
/// - `stab 3` (boundary): `(11,9)` (weight-2)
fn willow_x_detector_index(stab: usize, round: usize) -> usize {
    if round == 0 {
        match stab {
            0 => 1, // (9,7)
            1 => 2, // (11,7)
            2 => 0, // (9,5)
            _ => 3, // (11,9)
        }
    } else if round < 30 {
        let base = 4 + (round - 1) * 8;
        match stab {
            0 => base + 2, // (9,7)
            1 => base + 5, // (11,7)
            2 => base + 0, // (9,5)
            _ => base + 7, // (11,9)
        }
    } else {
        match stab {
            0 => 237, // (9,7)
            1 => 238, // (11,7)
            2 => 236, // (9,5)
            _ => 239, // (11,9)
        }
    }
}

#[inline]
fn get_b8_bit(shot_bytes: &[u8], bit_idx: usize) -> bool {
    ((shot_bytes[bit_idx / 8] >> (bit_idx % 8)) & 1) != 0
}

fn main() {
    println!("=========================================================================================");
    println!("  Dark Forest on REAL Google Quantum AI 105Q Willow Hardware (DOI: 10.5281/zenodo.13273331)");
    println!("=========================================================================================\n");

    let det_path = "data/google_willow_d3/detection_events.b8";
    let obs_path = "data/google_willow_d3/obs_flips_actual.b8";

    let det_bytes = fs::read(det_path).expect("run scripts/fetch_google_willow_d3.py first");
    let obs_bytes = fs::read(obs_path).expect("run scripts/fetch_google_willow_d3.py first");

    let bytes_per_shot = 30usize; // 240 detectors / 8
    let total_shots = det_bytes.len() / bytes_per_shot;
    assert_eq!(obs_bytes.len(), total_shots);
    println!(
        "  Dataset: google_105Q_surface_code_d3_d5_d7/d3_at_q10_7/X/r30 | {} REAL cryogenic shots",
        total_shots
    );

    // Build exact 31-layer d=3 rotated surface code 3D DEM (124 X-basis detectors, 489 3D edges)
    let dem = SurfaceCode3DDem::rotated_d3(30);
    println!(
        "  3D DEM : d=3, R=30 rounds | {} X-basis detectors | {} 3D space-time edges\n",
        dem.num_detectors,
        dem.edges.len()
    );

    // Pre-extract fired X-detector lists per shot + real logical observable flip
    let mut shot_defects: Vec<Vec<usize>> = Vec::with_capacity(total_shots);
    let mut shot_obs: Vec<bool> = Vec::with_capacity(total_shots);
    let mut total_det_fires = 0u64;

    for s in 0..total_shots {
        let sb = &det_bytes[s * bytes_per_shot..(s + 1) * bytes_per_shot];
        let mut defs = Vec::new();
        for r in 0..=30 {
            for st in 0..4 {
                if get_b8_bit(sb, willow_x_detector_index(st, r)) {
                    defs.push(r * 4 + st);
                }
            }
        }
        total_det_fires += defs.len() as u64;
        shot_defects.push(defs);
        shot_obs.push((obs_bytes[s] & 1) != 0);
    }

    let avg_fire_rate =
        (total_det_fires as f64) / ((total_shots as f64) * (dem.num_detectors as f64));
    println!(
        "  Real Willow mean detector firing rate: {:.3}% ({:.2} defects/shot across 30 rounds)",
        avg_fire_rate * 100.0,
        (total_det_fires as f64) / (total_shots as f64)
    );

    // Evaluate 10 live sequential windows of 5,000 real Willow shots each:
    // Strictly one-step-ahead: window `w` is decoded with weights learned ONLY from prior windows!
    let num_windows = 10usize;
    let win_size = total_shots / num_windows;

    let uniform_p = vec![0.005f32; dem.edges.len()];
    let static_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &uniform_p);
    let mut adapt_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &uniform_p);

    // Calibration-free slow autograd tracker (16 physical parameters: 9 data + 4 meas + 3 hook)
    let mk = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());
    let logit_data: [Value; 9] = std::array::from_fn(|_| mk(-4.5));
    let logit_meas: [Value; 4] = std::array::from_fn(|_| mk(-4.5));
    let logit_hook: [Value; 3] = std::array::from_fn(|_| mk(-5.0));
    let mut opt = AdamW::new(0.20, 0.7, 0.99, 1e-8, 0.0);

    // Precompute unique 2-body pairs for fast moment extraction
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for e in &dem.edges {
        if e.v != darkforest_core::quantum::BOUNDARY_NODE {
            let p = if e.u < e.v { (e.u, e.v) } else { (e.v, e.u) };
            if !pairs.contains(&p) {
                pairs.push(p);
            }
        }
    }

    let mut static_errs = 0u64;
    let mut adapt_errs = 0u64;
    let mut eval_shots = 0u64;
    let mut decode_us_total = 0.0f64;

    println!("\n  win | real shots   | Static MWPM | Adaptive DEM (DF) | Inferred mean p_data / p_meas");
    println!("  ----+--------------+-------------+-------------------+------------------------------");

    for w in 0..num_windows {
        let start = w * win_size;
        let end = start + win_size;

        let t_dec = Instant::now();
        let mut w_static = 0u64;
        let mut w_adapt = 0u64;
        for s in start..end {
            let defs = &shot_defects[s];
            let truth = shot_obs[s];
            if static_dec.decode_defects(defs) != truth {
                w_static += 1;
            }
            if adapt_dec.decode_defects(defs) != truth {
                w_adapt += 1;
            }
        }
        decode_us_total += t_dec.elapsed().as_secs_f64() * 1e6 / (2.0 * win_size as f64);

        // Count windows 1..10 as strictly out-of-sample adapted evaluation (window 0 is cold start)
        if w > 0 {
            static_errs += w_static;
            adapt_errs += w_adapt;
            eval_shots += win_size as u64;
        }

        // Calibration-free syndrome-only empirical moments from Willow's `.b8` detector bits ONLY!
        let mut fire_cnt = vec![0u32; dem.num_detectors];
        let mut pair_xor_cnt = vec![0u32; pairs.len()];
        let mut bit_buf = vec![false; dem.num_detectors];
        for s in start..end {
            for &d_idx in &shot_defects[s] {
                fire_cnt[d_idx] += 1;
                bit_buf[d_idx] = true;
            }
            for (pi, &(u, v)) in pairs.iter().enumerate() {
                if bit_buf[u] ^ bit_buf[v] {
                    pair_xor_cnt[pi] += 1;
                }
            }
            for &d_idx in &shot_defects[s] {
                bit_buf[d_idx] = false;
            }
        }

        let n_f = win_size as f32;
        let emp_mu: Vec<f32> = fire_cnt.iter().map(|&c| 1.0 - 2.0 * (c as f32) / n_f).collect();
        let emp_corrs: Vec<(usize, usize, f32)> = pairs
            .iter()
            .zip(pair_xor_cnt.iter())
            .map(|(&(u, v), &c)| (u, v, 1.0 - 2.0 * (c as f32) / n_f))
            .collect();

        // Dark Forest autograd update on real Willow detector correlations
        let mut params = Vec::with_capacity(16);
        params.extend(logit_data.iter().cloned());
        params.extend(logit_meas.iter().cloned());
        params.extend(logit_hook.iter().cloned());

        for _ in 0..8 {
            opt.zero_grad(&params);
            let pd: Vec<Value> = logit_data
                .iter()
                .map(|l| sigmoid(l).unwrap().scale(0.25).unwrap())
                .collect();
            let pm: Vec<Value> = logit_meas
                .iter()
                .map(|l| sigmoid(l).unwrap().scale(0.25).unwrap())
                .collect();
            let ph: Vec<Value> = logit_hook
                .iter()
                .map(|l| sigmoid(l).unwrap().scale(0.25).unwrap())
                .collect();

            let edge_vals: Vec<Value> = dem
                .edges
                .iter()
                .map(|e| match e.kind {
                    DemEdgeKind::SpaceData { qubit, .. } => pd[qubit].clone(),
                    DemEdgeKind::TimeMeas { stab, .. } => pm[stab].clone(),
                    DemEdgeKind::HookCrosstalk { stab_a, stab_b, .. } => {
                        let idx = match (stab_a, stab_b) {
                            (0, 1) => 0,
                            (0, 2) => 1,
                            _ => 2,
                        };
                        ph[idx].clone()
                    }
                })
                .collect();

            let loss = differentiable_dem_moment_loss(&dem, &edge_vals, &emp_mu, &emp_corrs).unwrap();
            loss.backward();
            opt.step(&params, Some(5.0));
        }

        // Push updated calibration-free weights to the fast MWPM decoder for next window
        let pd_f: Vec<f32> = logit_data
            .iter()
            .map(|l| 0.25 * sigmoid(l).unwrap().tensor().get(0))
            .collect();
        let pm_f: Vec<f32> = logit_meas
            .iter()
            .map(|l| 0.25 * sigmoid(l).unwrap().tensor().get(0))
            .collect();
        let ph_f: Vec<f32> = logit_hook
            .iter()
            .map(|l| 0.25 * sigmoid(l).unwrap().tensor().get(0))
            .collect();

        let inferred_p: Vec<f32> = dem
            .edges
            .iter()
            .map(|e| match e.kind {
                DemEdgeKind::SpaceData { qubit, .. } => pd_f[qubit],
                DemEdgeKind::TimeMeas { stab, .. } => pm_f[stab],
                DemEdgeKind::HookCrosstalk { stab_a, stab_b, .. } => match (stab_a, stab_b) {
                    (0, 1) => ph_f[0],
                    (0, 2) => ph_f[1],
                    _ => ph_f[2],
                },
            })
            .collect();
        adapt_dec.update_weights(&dem, &inferred_p);

        let mean_pd: f32 = pd_f.iter().sum::<f32>() / 9.0;
        let mean_pm: f32 = pm_f.iter().sum::<f32>() / 4.0;
        println!(
            "  {:3} | {:5}..{:5} |     {:6.2}% |           {:6.2}% | p_data={:.3}%  p_meas={:.3}%",
            w,
            start,
            end,
            100.0 * w_static as f64 / win_size as f64,
            100.0 * w_adapt as f64 / win_size as f64,
            mean_pd * 100.0,
            mean_pm * 100.0,
        );
    }

    let r_static = 100.0 * static_errs as f64 / eval_shots as f64;
    let r_adapt = 100.0 * adapt_errs as f64 / eval_shots as f64;
    println!("\n  ---------------------------------------------------------------------------------------");
    println!("  REAL GOOGLE WILLOW QPU HELD-OUT LOGICAL ERROR RATE ({eval_shots} live cryogenic shots):");
    println!("    1. Static Uniform MWPM                 : {:6.2}%", r_static);
    println!(
        "    2. Dark Forest Calibration-Free 3D DEM : {:6.2}%  ({:.2}% relative error reduction vs Static)",
        r_adapt,
        100.0 * (r_static - r_adapt) / r_static.max(1e-6)
    );

    // Compare head-to-head against Google Quantum AI's own published Willow decoders (if extracted)
    let google_baselines = [
        ("Google Correlated Matching (SI1000 prior)", "data/google_willow_d3/google_correlated_matching_decoder_with_si1000_prior.b8"),
        ("Google Harmony (SI1000 prior)            ", "data/google_willow_d3/google_harmony_decoder_with_si1000_prior.b8"),
        ("Google Correlated Matching (RL prior)    ", "data/google_willow_d3/google_correlated_matching_decoder_with_rl_optimized_prior.b8"),
        ("Google Harmony (RL prior)                ", "data/google_willow_d3/google_harmony_decoder_with_rl_optimized_prior.b8"),
        ("Google Libra Tensor/NN (RL prior)        ", "data/google_willow_d3/google_libra_decoder_with_rl_optimized_prior.b8"),
    ];
    let mut printed_header = false;
    for (label, path) in google_baselines {
        if let Ok(pred_bytes) = fs::read(path) {
            if pred_bytes.len() == total_shots {
                if !printed_header {
                    println!("    --- Published Google Quantum AI Willow Decoders (same 45,000 held-out shots) ---");
                    printed_header = true;
                }
                let mut g_errs = 0u64;
                for s in win_size..total_shots {
                    if ((pred_bytes[s] & 1) != 0) != shot_obs[s] {
                        g_errs += 1;
                    }
                }
                let r_g = 100.0 * g_errs as f64 / eval_shots as f64;
                println!("       {label}: {:6.2}%", r_g);
            }
        }
    }
    println!("  ---------------------------------------------------------------------------------------");
    println!(
        "  Fast exact 30-round MWPM decode avg: {:.2} us/shot",
        decode_us_total / (num_windows as f64)
    );
}
