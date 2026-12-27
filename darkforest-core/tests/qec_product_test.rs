//! Comprehensive Production Integration Tests for Dark Forest QEC Decoder.
//!
//! Covers:
//! 1. Full Stim syntax (`REPEAT`, `SHIFT_COORDS`, `CX`/`CNOT`, `S`, `SQRT_X`, `MR`, embedded noise)
//! 2. Error handling on malformed Stim inputs (no panics)
//! 3. `CompiledCircuitDem` and `QecWeightsCheckpoint` JSON save/load round-trip
//! 4. Fast zero-allocation CSR `f32` BP vs reference `f64` BP equivalence on Willow `d=3`
//! 5. `StreamingQecDecoder` over 100 continuous rounds (bounded memory + seam handoff)
//! 6. Soft analog IQ readout (`decode_shot_soft`) vs hard-threshold decoding
//! 7. C99 FFI ABI round-trip (`df_qec_decoder_*` including null-pointer guards)
//! 8. Optional `#[cfg(feature = "cuda")]` GPU batched BP vs CPU equivalence

use darkforest_core::quantum::qec_ffi::{
    df_qec_decoder_bytes_per_shot, df_qec_decoder_calibrate_b8, df_qec_decoder_decode_batch_b8,
    df_qec_decoder_decode_shot, df_qec_decoder_decode_shot_multi, df_qec_decoder_decode_shot_soft,
    df_qec_decoder_free, df_qec_decoder_from_stim_file, df_qec_decoder_from_stim_str,
    df_qec_decoder_load_weights, df_qec_decoder_memory_bytes, df_qec_decoder_num_detectors,
    df_qec_decoder_num_observables, df_qec_decoder_save_weights, df_qec_last_error,
    df_qec_stream_dets_per_round, df_qec_stream_flush, df_qec_stream_free,
    df_qec_stream_from_decoder, df_qec_stream_memory_bytes, df_qec_stream_push_round,
    df_qec_stream_reset, df_qec_version, DfStreamChunk,
};
use darkforest_core::quantum::{
    simulate_gaussian_iq_readout, try_compile_dem_from_stim_file, try_compile_dem_from_stim_str,
    CircuitNoiseParams, CompiledCircuitDem, DecodeMode, ProductionQecDecoder, StreamingConfig,
    StreamingQecDecoder,
};
#[cfg(feature = "cuda")]
use darkforest_core::quantum::CircuitBeliefMatchingDecoder;
use std::ffi::CString;
use std::fs;
use std::path::Path;

#[test]
fn test_full_stim_syntax_and_cliffords() {
    let stim = r#"
QUBIT_COORDS(0, 0) 0
QUBIT_COORDS(1, 0) 1
QUBIT_COORDS(2, 0) 2
QUBIT_COORDS(3, 0) 3
R 0 1 2 3
H 0
S 0
S_DAG 0
SQRT_X 1
SQRT_X_DAG 1
SQRT_Y 2
SQRT_Y_DAG 2
H_XY 3
H_XY 3
H_YZ 3
H_YZ 3
ISWAP 0 1
ISWAP 0 1
REPEAT 2 {
    REPEAT 2 {
        SHIFT_COORDS(0, 0, 1)
        CNOT 0 1
        CNOT 2 1
        CY 2 3
        CY 2 3
        DEPOLARIZE2(0.008) 0 1
        DEPOLARIZE2(0.008) 2 1
        DEPOLARIZE1(0.002) 0 2
        PAULI_CHANNEL_1(0.001, 0.001, 0.001) 1
        X_ERROR(0.015) 1
        MR 1
        DETECTOR(1, 0, 0) rec[-1]
    }
}
M 0 2
DETECTOR(1, 0, 1) rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
"#;
    let dem = try_compile_dem_from_stim_str(stim, None).expect("full Stim compile should succeed");
    assert_eq!(dem.num_detectors, 5);
    assert!(dem.hyperedges.iter().any(|e| e.flips_logical));
    assert!(dem.hyperedges.iter().any(|e| e.detectors.len() == 2));
}

#[test]
fn test_malformed_stim_returns_err() {
    assert!(try_compile_dem_from_stim_str("", None).is_err());
    assert!(try_compile_dem_from_stim_str("UNKNOWN_GATE 0 1\n", None).is_err());
    assert!(try_compile_dem_from_stim_str("REPEAT 3 {\nH 0\n", None).is_err());
    assert!(try_compile_dem_from_stim_str("DETECTOR(0,0,0) rec[-1]\n", None).is_err());
    assert!(try_compile_dem_from_stim_str("R 0\nM 0\n", None).is_err());
}

#[test]
fn test_dem_and_weights_json_roundtrip() {
    let stim_path = Path::new("../data/google_willow_d3/circuit_ideal.stim");
    if !stim_path.exists() {
        return;
    }
    let tmp_dir = std::env::temp_dir().join("darkforest_qec_test_rt");
    let _ = fs::create_dir_all(&tmp_dir);
    let dem_path = tmp_dir.join("willow_d3_dem.json");
    let w_path = tmp_dir.join("willow_d3_weights.json");

    let dec = ProductionQecDecoder::from_stim_file(
        stim_path,
        Some(CircuitNoiseParams::willow_prior(0.003)),
        DecodeMode::Realtime,
    )
    .expect("from_stim_file failed");
    dec.dem.save_json(&dem_path).expect("save_json failed");
    let loaded_dem = CompiledCircuitDem::load_json(&dem_path).expect("load_json failed");
    assert_eq!(loaded_dem.num_detectors, dec.dem.num_detectors);
    assert_eq!(loaded_dem.hyperedges.len(), dec.dem.hyperedges.len());

    dec.save_weights(&w_path).expect("save_weights failed");
    let mut dec2 = ProductionQecDecoder::from_dem(loaded_dem, DecodeMode::Realtime);
    dec2.load_weights(&w_path).expect("load_weights failed");
    for (a, b) in dec.primary.he_probs.iter().zip(dec2.primary.he_probs.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let _ = fs::remove_file(&dem_path);
    let _ = fs::remove_file(&w_path);
    let _ = fs::remove_dir(&tmp_dir);
}

#[test]
fn test_csr_f32_bp_matches_reference_f64_on_willow_d3() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let mut dec = ProductionQecDecoder::from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
        DecodeMode::Realtime,
    )
    .expect("compile failed");
    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    let bps = dec.dem.bytes_per_shot;
    dec.calibrate_from_b8(&det_bytes, 1000).unwrap();

    let mut ref_dec = dec.primary.clone();
    ref_dec.bp_iters = 20;
    let csr_dec = ref_dec.clone();
    let mut bp_ws = csr_dec.make_bp_workspace();
    let mut mwpm_ws = csr_dec.make_mwpm_workspace();

    let test_shots = 200usize;
    let mut max_llr_diff = 0.0f64;
    let mut agree = 0usize;
    for s in 1000..(1000 + test_shots) {
        let sb = &det_bytes[s * bps..(s + 1) * bps];
        let syn: Vec<bool> = (0..dec.dem.num_detectors)
            .map(|d| ((sb[d / 8] >> (d % 8)) & 1) != 0)
            .collect();
        let (_, _, ref_post) = ref_dec.run_sum_product_bp(&syn);
        csr_dec.run_sum_product_bp_csr(&syn, &mut bp_ws);
        for (&a, &b) in ref_post.iter().zip(bp_ws.avg_llr.iter()) {
            let diff = (a - b as f64).abs();
            if diff > max_llr_diff {
                max_llr_diff = diff;
            }
        }
        let ref_pred = ref_dec.decode_shot_coset_log_odds(&syn, 1, 0.0, s as u64) > 0.0;
        let csr_pred = csr_dec.coset_log_odds_from_post_f32(
            &syn,
            &bp_ws.avg_llr,
            1,
            0.0,
            s as u64,
            &mut mwpm_ws,
        ) > 0.0;
        if ref_pred == csr_pred {
            agree += 1;
        }
    }
    let agree_pct = 100.0 * (agree as f64) / (test_shots as f64);
    assert!(
        agree_pct >= 98.0,
        "CSR f32 vs f64 agreement too low: {agree_pct:.1}% (max LLR diff {max_llr_diff:.4})"
    );
}

#[test]
fn test_streaming_decoder_100_rounds_bounded_memory() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("circuit_ideal.stim").exists() {
        return;
    }
    let dem = try_compile_dem_from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
    )
    .unwrap();
    let cfg = StreamingConfig::for_distance(dem.distance);
    let mut stream = StreamingQecDecoder::from_dem(&dem, cfg).expect("StreamingQecDecoder init");

    let mut total_committed = 0usize;
    let dpr = stream.dets_per_round;
    for r in 0..100usize {
        let mut bits = vec![false; dpr];
        if r % 17 == 3 {
            bits[0] = true;
            bits[1] = true;
        }
        if let Some(chunk) = stream.push_round(&bits).expect("push_round failed") {
            total_committed += chunk.committed_rounds;
            assert!(chunk.latency_us.is_finite());
        }
    }
    let tail = stream.flush();
    total_committed += tail.committed_rounds;
    assert_eq!(total_committed, 100);
    let tel = stream.telemetry();
    assert_eq!(tel.rounds_ingested, 100);
    assert_eq!(tel.rounds_committed, 100);
    assert!(tel.commits >= 10);
}

#[test]
fn test_soft_iq_readout_beats_or_matches_hard_decoding() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let dec = ProductionQecDecoder::from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
        DecodeMode::Realtime,
    )
    .unwrap();
    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    let obs_bytes = fs::read(dir.join("obs_flips_actual.b8")).unwrap();
    let bps = dec.dem.bytes_per_shot;

    let mut hard_err = 0usize;
    let mut soft_err = 0usize;
    let n = 400usize;
    for s in 0..n {
        let sb = &det_bytes[s * bps..(s + 1) * bps];
        let clean: Vec<bool> = (0..dec.dem.num_detectors)
            .map(|d| ((sb[d / 8] >> (d % 8)) & 1) != 0)
            .collect();
        let truth = (obs_bytes[s] & 1) != 0;
        let (noisy_hard, soft_llrs) = simulate_gaussian_iq_readout(&clean, 1.8, s as u64 + 77);
        if dec.decode_shot(&noisy_hard, s as u64) != truth {
            hard_err += 1;
        }
        if dec.decode_shot_soft(&noisy_hard, &soft_llrs, s as u64) != truth {
            soft_err += 1;
        }
    }
    assert!(
        soft_err <= hard_err,
        "soft IQ decoding ({soft_err}/{n}) should match or beat hard decoding ({hard_err}/{n})"
    );
}

#[test]
fn test_c_ffi_roundtrip_and_null_guards() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    unsafe {
        assert!(df_qec_decoder_from_stim_file(std::ptr::null(), 0.003, 0).is_null());
        assert_eq!(df_qec_decoder_num_detectors(std::ptr::null()), 0);
        let mut dummy = 0u8;
        assert_eq!(
            df_qec_decoder_decode_shot(std::ptr::null(), &dummy, 1, &mut dummy),
            -1
        );

        let stim_c = CString::new(dir.join("circuit_ideal.stim").to_str().unwrap()).unwrap();
        let dec = df_qec_decoder_from_stim_file(stim_c.as_ptr(), 0.003, 0);
        assert!(!dec.is_null());
        assert_eq!(df_qec_decoder_num_detectors(dec), 240);

        let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
        assert_eq!(
            df_qec_decoder_calibrate_b8(dec, det_bytes.as_ptr(), det_bytes.len(), 500),
            0
        );

        let mut single_flip = 0u8;
        assert_eq!(
            df_qec_decoder_decode_shot(dec, det_bytes.as_ptr(), 30, &mut single_flip),
            0
        );
        assert!(single_flip <= 1);

        let mut batch_flips = vec![0u8; 20];
        assert_eq!(
            df_qec_decoder_decode_batch_b8(
                dec,
                det_bytes.as_ptr(),
                20 * 30,
                20,
                batch_flips.as_mut_ptr()
            ),
            0
        );
        assert_eq!(batch_flips[0], single_flip);

        let tmp_w = std::env::temp_dir().join("darkforest_ffi_test_weights.json");
        let w_c = CString::new(tmp_w.to_str().unwrap()).unwrap();
        assert_eq!(df_qec_decoder_save_weights(dec, w_c.as_ptr()), 0);
        assert_eq!(df_qec_decoder_load_weights(dec, w_c.as_ptr()), 0);
        let _ = fs::remove_file(&tmp_w);

        df_qec_decoder_free(dec);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_batched_bp_runs_and_agrees_with_cpu() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let dem = try_compile_dem_from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
    )
    .unwrap();
    let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 12, 0.65);
    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    let n = 128usize;

    let (cpu_preds, cpu_tel) = dec
        .decode_batch_b8(&det_bytes, n, DecodeMode::Realtime)
        .expect("CPU batch decode failed");
    let (gpu_preds, gpu_tel) = dec
        .decode_batch_b8_cuda(&det_bytes, n, DecodeMode::Realtime)
        .expect("CUDA batch decode failed");
    assert_eq!(cpu_preds.len(), n);
    assert_eq!(gpu_preds.len(), n);
    assert!(cpu_tel.mean_us > 0.0 && gpu_tel.mean_us > 0.0);

    // Note: CPU uses serial Forward-Backward schedule, GPU uses parallel flooding schedule;
    // both should strongly agree on the vast majority of shots.
    let agree = cpu_preds
        .iter()
        .zip(gpu_preds.iter())
        .filter(|(&a, &b)| a == b)
        .count();
    let agree_pct = 100.0 * (agree as f64) / (n as f64);
    assert!(
        agree_pct >= 85.0,
        "GPU vs CPU prediction agreement too low: {agree_pct:.1}% ({agree}/{n})"
    );
}

#[test]
fn test_mpp_and_multi_observable_obs_mask() {
    let stim = r#"
R 0 1 2 3
MPP Z0*Z1 Z1*Z2 Z2*Z3
DETECTOR(0, 0, 0) rec[-3]
DETECTOR(1, 0, 0) rec[-2]
DETECTOR(2, 0, 0) rec[-1]
X_ERROR(0.05) 0 1 2 3
M 0 1 2 3
DETECTOR(0, 0, 1) rec[-4] rec[-3] rec[-7]
DETECTOR(1, 0, 1) rec[-3] rec[-2] rec[-6]
DETECTOR(2, 0, 1) rec[-2] rec[-1] rec[-5]
OBSERVABLE_INCLUDE(0) rec[-4]
OBSERVABLE_INCLUDE(1) rec[-1]
"#;
    let dem = try_compile_dem_from_stim_str(stim, None).expect("MPP multi-obs compile failed");
    assert_eq!(dem.num_observables, 2);
    assert!(dem.hyperedges.iter().any(|e| (e.obs_mask & 1) != 0));
    assert!(dem.hyperedges.iter().any(|e| (e.obs_mask & 2) != 0));
}

#[test]
fn test_joint_xz_mps_from_compiled_dem_willow_d3() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let mut dec = ProductionQecDecoder::from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
        DecodeMode::Realtime,
    )
    .unwrap();
    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    dec.calibrate_from_b8(&det_bytes, 500).unwrap();
    let (mps, det_map) = darkforest_core::quantum::JointXZMpsDecoder::from_compiled_dem(
        &dec.dem,
        &dec.primary.he_probs,
    )
    .expect("from_compiled_dem failed");
    let bps = dec.dem.bytes_per_shot;
    let syn: Vec<bool> = (0..dec.dem.num_detectors)
        .map(|d| ((det_bytes[d / 8] >> (d % 8)) & 1) != 0)
        .collect();
    let llr = mps.decode_syndrome_llr(&det_map, &syn);
    assert!(llr.is_finite());
    let _ = bps;
}

#[test]
fn test_cutset_conditioning_and_neural_coset_refiner() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let dem = try_compile_dem_from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
    )
    .unwrap();
    let bp = darkforest_core::quantum::CircuitBeliefMatchingDecoder::from_dem(&dem, 12, 0.65);
    let (syns, _) = dem.sample_synthetic_shots(&[], 20, 42);
    let mut bp_ws = bp.make_bp_workspace();
    let mut mwpm_ws = bp.make_mwpm_workspace();
    let (cut_lo, base_lo, e0, e1) =
        bp.decode_shot_cutset_log_odds(&syns[0], 3, 2.5, &mut bp_ws, &mut mwpm_ws);
    assert!(cut_lo.is_finite() && base_lo.is_finite() && e0 >= 0.0 && e1 >= 0.0);

    let nn = darkforest_core::quantum::NeuralCosetRefiner::train_from_dem(&dem, &bp, 300, 4, 99);
    let tmp_p = std::env::temp_dir().join("df_neural_coset_test.json");
    nn.save_json(&tmp_p).unwrap();
    let nn2 = darkforest_core::quantum::NeuralCosetRefiner::load_json(&tmp_p).unwrap();
    let _ = fs::remove_file(&tmp_p);
    let feat = darkforest_core::quantum::NeuralCosetRefiner::extract_features(
        &dem, &bp, &syns[0], &bp_ws.avg_llr, base_lo, cut_lo, e0, e1,
    );
    let r1 = nn.refine_log_odds(cut_lo, &feat);
    let r2 = nn2.refine_log_odds(cut_lo, &feat);
    assert!((r1 - r2).abs() < 1e-6);
}

#[test]
fn test_distance_9_rotated_surface_code_compiles_and_decodes() {
    let stim = darkforest_core::quantum::generate_rotated_surface_code_stim(9, 4, 0.003);
    let dem = try_compile_dem_from_stim_str(&stim, None).expect("d=9 compile failed");
    assert_eq!(dem.distance, 9);
    let (syns, _obs) = dem.sample_synthetic_shots(&[], 5, 7);
    let dec = darkforest_core::quantum::ProductionQecDecoder::from_dem(dem, DecodeMode::Realtime);
    let flip = dec.decode_shot(&syns[0], 0);
    let _ = flip;
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_persistent_context_reuse() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let dem = try_compile_dem_from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
    )
    .unwrap();
    let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 12, 0.65);
    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    let batch = 64usize;
    let bps = dem.bytes_per_shot;
    let nd = dem.num_detectors;
    let nv = dem.hyperedges.len();
    let mut syns_u8 = vec![0u8; batch * nd];
    for s in 0..batch {
        let sb = &det_bytes[s * bps..(s + 1) * bps];
        for d in 0..nd {
            if ((sb[d / 8] >> (d % 8)) & 1) != 0 {
                syns_u8[s * nd + d] = 1;
            }
        }
    }
    let mut ctx = dec.create_cuda_context(batch).expect("create_cuda_context failed");
    let mut out1 = vec![0.0f32; batch * nv];
    let mut out2 = vec![0.0f32; batch * nv];
    ctx.run_batch(&syns_u8, &mut out1, batch, 12, 0.65, 0.75, 0.20).unwrap();
    ctx.run_batch(&syns_u8, &mut out2, batch, 12, 0.65, 0.75, 0.20).unwrap();
    for (a, b) in out1.iter().zip(out2.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn test_production_decoder_exact_mps_and_dem_json_roundtrip() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let mut dec = ProductionQecDecoder::from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
        DecodeMode::MaxAccuracy,
    )
    .expect("from_stim_file failed");
    assert!(dec.uses_exact_mps());

    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    dec.calibrate_from_b8(&det_bytes, 400).unwrap();
    assert!(dec.uses_exact_mps());

    // Direct JointXZMpsDecoder must match ProductionQecDecoder(MaxAccuracy) bit-for-bit
    let (mps, det_map) = darkforest_core::quantum::JointXZMpsDecoder::from_compiled_dem(
        &dec.dem,
        &dec.primary.he_probs,
    )
    .unwrap();
    let bps = dec.dem.bytes_per_shot;
    let nd = dec.dem.num_detectors;
    let n = 32usize;
    let (batch_preds, tel) = dec.decode_batch_b8(&det_bytes[..n * bps], n).unwrap();
    assert_eq!(tel.shots_decoded, n as u64);
    for s in 0..n {
        let sb = &det_bytes[s * bps..(s + 1) * bps];
        let syn: Vec<bool> = (0..nd)
            .map(|d| ((sb[d / 8] >> (d % 8)) & 1) != 0)
            .collect();
        let expected = mps.decode_syndrome_llr(&det_map, &syn) > 0.0;
        assert_eq!(dec.decode_shot(&syn, s as u64), expected);
        assert_eq!(batch_preds[s], expected);
    }

    // Round-trip through DEM JSON
    let tmp_dem = std::env::temp_dir().join("df_prod_dem_rt.json");
    dec.dem.save_json(&tmp_dem).unwrap();
    let dec_json = ProductionQecDecoder::from_dem_json(&tmp_dem, DecodeMode::Realtime).unwrap();
    assert_eq!(dec_json.dem.num_detectors, dec.dem.num_detectors);
    let _ = fs::remove_file(&tmp_dem);

    // StreamingQecDecoder::from_decoder uses calibrated weights
    let mut stream =
        StreamingQecDecoder::from_decoder(&dec, StreamingConfig::for_distance(dec.dem.distance))
            .expect("from_decoder failed");
    let dpr = stream.dets_per_round;
    let mut committed = 0usize;
    for _ in 0..20 {
        if let Some(chunk) = stream.push_round(&vec![false; dpr]).unwrap() {
            committed += chunk.committed_rounds;
        }
    }
    committed += stream.flush().committed_rounds;
    assert_eq!(committed, 20);
}

#[test]
fn test_extended_c_ffi_str_soft_and_streaming() {
    let stim = r#"
QUBIT_COORDS(0, 0) 0
QUBIT_COORDS(1, 0) 1
QUBIT_COORDS(2, 0) 2
R 0 1 2
REPEAT 3 {
    SHIFT_COORDS(0, 0, 1)
    CNOT 0 1
    CNOT 2 1
    DEPOLARIZE2(0.01) 0 1
    DEPOLARIZE2(0.01) 2 1
    MR 1
    DETECTOR(1, 0, 0) rec[-1]
}
M 0 2
DETECTOR(1, 0, 1) rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
"#;
    unsafe {
        let ver = std::ffi::CStr::from_ptr(df_qec_version()).to_str().unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));

        // Trigger error and confirm thread-local error message is populated
        assert!(df_qec_decoder_from_stim_str(std::ptr::null(), 0.0, 0).is_null());
        let err = std::ffi::CStr::from_ptr(df_qec_last_error()).to_str().unwrap();
        assert!(!err.is_empty());

        let c_stim = CString::new(stim).unwrap();
        let dec = df_qec_decoder_from_stim_str(c_stim.as_ptr(), 0.0, 0);
        assert!(!dec.is_null());
        assert_eq!(df_qec_decoder_num_detectors(dec), 4);
        assert_eq!(df_qec_decoder_bytes_per_shot(dec), 1);

        let shot = [0u8];
        let llrs = [8.0f64; 4];
        let mut flip = 9u8;
        assert_eq!(
            df_qec_decoder_decode_shot_soft(dec, shot.as_ptr(), 1, llrs.as_ptr(), 4, &mut flip),
            0
        );
        assert_eq!(flip, 0);

        let stream = df_qec_stream_from_decoder(dec, 0, 0);
        assert!(!stream.is_null());
        let dpr = df_qec_stream_dets_per_round(stream);
        assert!(dpr >= 1);
        let bits = vec![0u8; dpr];
        let mut total_committed = 0usize;
        for _ in 0..15 {
            let mut committed = 0u8;
            let mut chunk = DfStreamChunk::default();
            assert_eq!(
                df_qec_stream_push_round(
                    stream,
                    bits.as_ptr(),
                    dpr,
                    &mut committed,
                    &mut chunk
                ),
                0
            );
            if committed != 0 {
                total_committed += chunk.committed_rounds;
            }
        }
        let mut tail = DfStreamChunk::default();
        assert_eq!(df_qec_stream_flush(stream, &mut tail), 0);
        total_committed += tail.committed_rounds;
        assert_eq!(total_committed, 15);
        assert_eq!(df_qec_stream_reset(stream), 0);
        df_qec_stream_free(stream);
        df_qec_decoder_free(dec);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_production_decoder_cuda_batch() {
    let dir = Path::new("../data/google_willow_d3");
    if !dir.join("detection_events.b8").exists() {
        return;
    }
    let mut dec = ProductionQecDecoder::from_stim_file(
        &dir.join("circuit_ideal.stim"),
        Some(CircuitNoiseParams::willow_prior(0.003)),
        DecodeMode::Realtime,
    )
    .unwrap();
    let det_bytes = fs::read(dir.join("detection_events.b8")).unwrap();
    let n = 64usize;
    let bps = dec.dem.bytes_per_shot;
    let (preds, tel) = dec
        .decode_batch_b8_cuda(&det_bytes[..n * bps], n)
        .expect("ProductionQecDecoder::decode_batch_b8_cuda failed");
    assert_eq!(preds.len(), n);
    assert_eq!(tel.shots_decoded, n as u64);
    assert!(tel.mean_us > 0.0);
}

#[test]
fn test_multi_observable_decoding_and_memory_telemetry() {
    let stim = r#"
R 0 1 2 3
MPP Z0*Z1 Z1*Z2 Z2*Z3
DETECTOR(0, 0, 0) rec[-3]
DETECTOR(1, 0, 0) rec[-2]
DETECTOR(2, 0, 0) rec[-1]
X_ERROR(0.05) 0 1 2 3
M 0 1 2 3
DETECTOR(0, 0, 1) rec[-4] rec[-3] rec[-7]
DETECTOR(1, 0, 1) rec[-3] rec[-2] rec[-6]
DETECTOR(2, 0, 1) rec[-2] rec[-1] rec[-5]
OBSERVABLE_INCLUDE(0) rec[-4]
OBSERVABLE_INCLUDE(1) rec[-1]
"#;
    let mut dec = ProductionQecDecoder::from_stim_str(stim, None, DecodeMode::Realtime).unwrap();
    assert_eq!(dec.dem.num_observables, 2);
    assert!(dec.memory_bytes() > 0);
    assert_eq!(dec.decode_shot_multi(&vec![false; dec.dem.num_detectors], 0), 0u64);

    // Fault on q0 flips det 3 only (observable 0 = bit 0 -> mask 1)
    let mut syn_obs0 = vec![false; dec.dem.num_detectors];
    syn_obs0[3] = true;
    let mask0 = dec.decode_shot_multi(&syn_obs0, 0);
    assert_eq!(mask0 & 1, 1, "expected observable 0 flip, got mask {mask0:#b}");

    // Fault on q3 flips det 5 only (observable 1 = bit 1 -> mask 2)
    let mut syn_obs1 = vec![false; dec.dem.num_detectors];
    syn_obs1[5] = true;
    let mask1 = dec.decode_shot_multi(&syn_obs1, 0);
    assert_eq!(mask1 & 2, 2, "expected observable 1 flip, got mask {mask1:#b}");

    let batch = [0u8; 2];
    let (masks, tel) = dec.decode_batch_b8_multi(&batch, 2).unwrap();
    assert_eq!(masks, vec![0u64, 0u64]);
    assert_eq!(tel.shots_decoded, 2);

    // Verify C99 FFI multi-observable & memory telemetry
    unsafe {
        let c_stim = CString::new(stim).unwrap();
        let c_dec = df_qec_decoder_from_stim_str(c_stim.as_ptr(), 0.0, 0);
        assert!(!c_dec.is_null());
        assert_eq!(df_qec_decoder_num_observables(c_dec), 2);
        assert!(df_qec_decoder_memory_bytes(c_dec) > 0);
        let mut out_mask = 99u64;
        let shot = [0u8];
        assert_eq!(df_qec_decoder_decode_shot_multi(c_dec, shot.as_ptr(), 1, &mut out_mask), 0);
        assert_eq!(out_mask, 0);
        let stream = df_qec_stream_from_decoder(c_dec, 0, 0);
        if !stream.is_null() {
            assert!(df_qec_stream_memory_bytes(stream) > 0);
            df_qec_stream_free(stream);
        }
        df_qec_decoder_free(c_dec);
    }
}

#[test]
fn test_dem_physics_bridge_closed_loop_surface_code_healing() {
    let report = darkforest_core::quantum::DemPhysicsBridge::run_closed_loop_surface_code_experiment(
        3, 3, 4, 0.95, 3000, 2000, 42,
    )
    .expect("DemPhysicsBridge closed-loop experiment failed");
    assert!(report.localization_exact, "expected exact localization of Q4, got Q{}", report.localized_qubit);
    assert!(
        report.post_heal_phys_infidelity < report.pre_heal_phys_infidelity * 0.5,
        "expected >2x physical gate infidelity reduction: pre={}, post={}",
        report.pre_heal_phys_infidelity,
        report.post_heal_phys_infidelity
    );
    assert!(
        report.self_healing_ler < report.oracle_decoder_only_ler,
        "expected self-healing LER ({:.2}%) < oracle decoder-only LER ({:.2}%)",
        report.self_healing_ler,
        report.oracle_decoder_only_ler
    );
    assert!(report.awg_samples > 0);
}
