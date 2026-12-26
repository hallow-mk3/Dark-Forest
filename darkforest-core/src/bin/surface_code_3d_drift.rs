//! Calibration-Free 3D Space-Time Rotated Surface Code (`d = 3`) Drift Experiment.
//!
//! Runs a 9-data-qubit, 4-Z-stabilizer rotated surface code across `R = 3`
//! noisy syndrome rounds (16 space-time detectors, 57 DEM error mechanisms:
//! space-like data errors, time-like measurement errors, and diagonal hook/
//! crosstalk errors) over 36 drifting hardware windows.
//!
//! Compares:
//! 1. **Static MWPM** (uniform calibrated weights)
//! 2. **Adaptive Calibration-Free 3D DEM (Dark Forest)** — observes ONLY live
//!    3D detector bitmasks (zero logical readout, zero QPU pauses), differentiates
//!    through exact `O(|E|)` analytical detector correlations, and updates
//!    exact MWPM weights online.
//! 3. **Oracle MWPM** (exact true time-varying DEM weights).

use darkforest_core::quantum::{
    drifting_surface_code_3d_schedule, FastSurfaceCodeDecoder, SurfaceCode3DDem,
    SurfaceCode3DTracker,
};
use std::time::Instant;

fn main() {
    println!("=========================================================================================");
    println!("  Dark Forest: Calibration-Free 3D Space-Time Surface Code (d=3, R=3) MWPM Drift Tracker");
    println!("=========================================================================================\n");

    let dem = SurfaceCode3DDem::rotated_d3(3);
    println!(
        "  Geometry: d=3 rotated surface code | {} detectors (4 stabs x 4 layers) | {} 3D DEM edges",
        dem.num_detectors,
        dem.edges.len()
    );

    let total_windows = 36usize;
    let shots_per_window = 1200u32;

    let uniform_p = vec![0.02f32; dem.edges.len()];
    let static_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &uniform_p);
    let mut adaptive_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &uniform_p);
    let mut tracker = SurfaceCode3DTracker::new(0.25, 14).unwrap();

    let mut errs_static = 0u64;
    let mut errs_adapt = 0u64;
    let mut errs_oracle = 0u64;
    let mut total_shots = 0u64;
    let mut fast_ns_sum = 0.0f64;
    let mut slow_us_sum = 0.0f64;

    println!("\n  win | phase              | Static MWPM | Adaptive 3D | Oracle MWPM | Slow Autograd");
    println!("  ----+--------------------+-------------+-------------+-------------+--------------");

    for t in 0..total_windows {
        let true_p = drifting_surface_code_3d_schedule(&dem, t, total_windows);
        let oracle_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &true_p);

        let shots = dem.sample_shots(&true_p, shots_per_window, 120_000 + t as u64);
        let mut det_masks = Vec::with_capacity(shots.len());

        let mut w_static = 0u64;
        let mut w_adapt = 0u64;
        let mut w_oracle = 0u64;

        let t_fast = Instant::now();
        for &(det_mask, true_flip) in &shots {
            det_masks.push(det_mask);
            if static_dec.decode(det_mask) != true_flip {
                errs_static += 1;
                w_static += 1;
            }
            if adaptive_dec.decode(det_mask) != true_flip {
                errs_adapt += 1;
                w_adapt += 1;
            }
            if oracle_dec.decode(det_mask) != true_flip {
                errs_oracle += 1;
                w_oracle += 1;
            }
        }
        fast_ns_sum += t_fast.elapsed().as_secs_f64() * 1e9 / (3.0 * shots.len() as f64);
        total_shots += shots.len() as u64;

        // Slow calibration-free update: sees ONLY `det_masks` (ZERO logical labels!)
        let (inferred_p, slow_us) = tracker
            .observe_detectors_and_update(&dem, &det_masks)
            .unwrap();
        adaptive_dec.update_weights(&dem, &inferred_p);
        slow_us_sum += slow_us;

        if t == 0 || t == 10 || t == 12 || t == 15 || t == 22 || t == 24 || t == 27 || t == 35 {
            let phase = if t < 12 {
                "Uniform Nominal   "
            } else if t < 24 {
                "Left TLS + Z0 Meas"
            } else {
                "Right TLS + Hooks "
            };
            println!(
                "  {:3} | {} |     {:6.2}% |     {:6.2}% |     {:6.2}% | {:7.1} us",
                t,
                phase,
                100.0 * w_static as f64 / shots_per_window as f64,
                100.0 * w_adapt as f64 / shots_per_window as f64,
                100.0 * w_oracle as f64 / shots_per_window as f64,
                slow_us
            );
        }
    }

    let r_static = 100.0 * errs_static as f64 / total_shots as f64;
    let r_adapt = 100.0 * errs_adapt as f64 / total_shots as f64;
    let r_oracle = 100.0 * errs_oracle as f64 / total_shots as f64;

    println!("\n  ---------------------------------------------------------------------------------------");
    println!("  OVERALL 3D SURFACE CODE LOGICAL ERROR RATE ({total_shots} shots, ZERO calibration):");
    println!("    1. Static MWPM               : {:6.2}%", r_static);
    println!(
        "    2. Adaptive 3D DEM (DarkForest): {:6.2}%  ({:.2}x lower than Static)",
        r_adapt,
        r_static / r_adapt.max(1e-6)
    );
    println!("    3. Oracle MWPM               : {:6.2}%", r_oracle);
    println!("  ---------------------------------------------------------------------------------------");
    println!(
        "  Fast exact 3D MWPM avg: {:.0} ns/shot | Slow O(|E|) autograd avg: {:.1} us/window",
        fast_ns_sum / (total_windows as f64),
        slow_us_sum / (total_windows as f64)
    );
}
