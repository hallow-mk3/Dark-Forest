//! Dark Forest Standalone Engine CLI.
//!
//! Provides a direct, native command-line interface for:
//! - Interactive chat/REPL completion
//! - Autoregressive prompt generation with real-time streaming
//! - Model training and validation
//! - Parameter count and memory inspection
//!
//! Run:
//!   cargo run --release --bin darkforest_cli --features cuda -- generate --prompt "Once upon a time" --tokens 64

use anyhow::Result;
use darkforest_core::{Engine, EngineConfig, SamplerConfig};
use std::io::{self, Write};

struct CharTokenizer {
    vocab: Vec<char>,
    index_by_char: std::collections::HashMap<char, usize>,
}

impl CharTokenizer {
    fn build(text: &str) -> Self {
        let chars: Vec<char> = text
            .chars()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let index_by_char = chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        CharTokenizer {
            vocab: chars,
            index_by_char,
        }
    }
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| self.index_by_char.get(&c).copied())
            .collect()
    }
    #[allow(dead_code)]
    fn decode(&self, tokens: &[usize]) -> String {
        tokens
            .iter()
            .map(|&idx| self.vocab.get(idx).copied().unwrap_or('?'))
            .collect()
    }
}

fn load_dataset() -> String {
    let path = "data/tinyshakespeare/input.txt";
    if std::path::Path::new(path).exists() {
        return std::fs::read_to_string(path).unwrap();
    }
    "Dark Forest — High-Performance Rust & CUDA Machine Learning Runtime.\n".repeat(200)
}

fn print_help() {
    println!("Dark Forest CLI v{} — Rust Autograd & Circuit-Level QEC Engine", env!("CARGO_PKG_VERSION"));
    println!("Quantum Hardware & Production QEC Commands:");
    println!("  darkforest_cli --version | -V");
    println!("  darkforest_cli calibrate-shots <PATH> [--epochs N]    Learn ω_z, γ_1, SPAM readout from Qiskit/IBM JSON shots");
    println!("  darkforest_cli synthesize-gate [--gate X|H|SX|CZ|ISWAP] [--distortion R] [--epochs N]");
    println!("                                                        Synthesize exact Haar-fidelity TLS-decoupled gate pulse");
    println!("  darkforest_cli qec-compile <circuit.stim> [--out dem.json] [--prior willow|si1000|circuit] [--p 0.003]");
    println!("  darkforest_cli qec-calibrate <circuit.stim|dem.json> <detection_events.b8> --out weights.json [--prior ...] [--p 0.003] [--shots N] [--cuda]");
    println!("  darkforest_cli qec-decode <circuit.stim|dem.json> <detection_events.b8> [--weights weights.json] [--prior ...] [--p 0.003] [--mode realtime|balanced|max] [--shots N] [--cuda] [--out preds.b8]");
    println!("  darkforest_cli qec-stream <circuit.stim|dem.json> <detection_events.b8> [--weights weights.json] [--prior ...] [--p 0.003] [--window W] [--commit F] [--shots N]");
    println!("  darkforest_cli qec-bench <willow_dir> [--prior ...] [--p 0.003] [--mode realtime|balanced|max]");
    println!("\nLegacy ML / Runtime Commands:");
    println!("  darkforest_cli generate [OPTIONS]     Generate text from a prompt");
    println!("  darkforest_cli chat     [OPTIONS]     Start interactive completion REPL");
    println!("  darkforest_cli info     [OPTIONS]     Print engine configuration and parameters");
    println!("  darkforest_cli help                   Show this help message");
}

fn parse_noise_prior(
    prior: &str,
    base_p: f64,
) -> Result<Option<darkforest_core::quantum::CircuitNoiseParams>> {
    match prior.to_ascii_lowercase().as_str() {
        "willow" => Ok(Some(darkforest_core::quantum::CircuitNoiseParams::willow_prior(base_p))),
        "si1000" => Ok(Some(darkforest_core::quantum::CircuitNoiseParams::si1000(base_p))),
        "circuit" | "embedded" | "none" => Ok(None),
        other => anyhow::bail!("unknown prior '{other}' (expected willow, si1000, or circuit)"),
    }
}

fn load_qec_decoder(
    input_path: &std::path::Path,
    prior: &str,
    base_p: f64,
    mode: darkforest_core::quantum::DecodeMode,
) -> Result<darkforest_core::quantum::ProductionQecDecoder> {
    let is_json = input_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    if is_json {
        darkforest_core::quantum::ProductionQecDecoder::from_dem_json(input_path, mode)
    } else {
        let params = parse_noise_prior(prior, base_p)?;
        darkforest_core::quantum::ProductionQecDecoder::from_stim_file(input_path, params, mode)
    }
}

fn require_arg(args: &[String], idx: usize, flag: &str) -> Result<String> {
    if idx + 1 >= args.len() {
        anyhow::bail!("missing value for flag {flag}");
    }
    Ok(args[idx + 1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "help" | "--help" | "-h") {
        print_help();
        return Ok(());
    }
    if matches!(args[0].as_str(), "--version" | "-V" | "version") {
        println!(
            "darkforest_cli {} (cuda={})",
            env!("CARGO_PKG_VERSION"),
            if cfg!(feature = "cuda") { "enabled" } else { "disabled" }
        );
        return Ok(());
    }

    let command = args[0].as_str();

    // Fast-path Quantum Hardware subcommands (zero legacy GPT-2 engine init)
    if command == "qec-compile" {
        if args.len() < 2 {
            anyhow::bail!("Usage: darkforest_cli qec-compile <circuit.stim> [--out dem.json] [--prior willow|si1000|circuit] [--p 0.003]");
        }
        let stim_path = std::path::Path::new(&args[1]);
        let mut out_path: Option<String> = None;
        let mut prior = "willow".to_string();
        let mut base_p = 0.003f64;
        let mut idx = 2;
        while idx < args.len() {
            match args[idx].as_str() {
                "--out" => {
                    out_path = Some(require_arg(&args, idx, "--out")?);
                    idx += 2;
                }
                "--prior" => {
                    prior = require_arg(&args, idx, "--prior")?;
                    idx += 2;
                }
                "--p" => {
                    base_p = require_arg(&args, idx, "--p")?.parse()?;
                    idx += 2;
                }
                other => anyhow::bail!("unknown qec-compile flag: {other}"),
            }
        }
        let params = parse_noise_prior(&prior, base_p)?;
        let t0 = std::time::Instant::now();
        let dem = darkforest_core::quantum::try_compile_dem_from_stim_file(stim_path, params)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "Compiled DEM in {:.1} ms: d={} | R={} rounds | {} detectors | {} hyperedges | {} equiv classes",
            ms, dem.distance, dem.rounds, dem.num_detectors, dem.hyperedges.len(), dem.num_equiv_classes
        );
        if let Some(out) = out_path {
            dem.save_json(std::path::Path::new(&out))?;
            println!("Saved compiled DEM to {out}");
        }
        return Ok(());
    }

    if command == "qec-calibrate" {
        if args.len() < 3 {
            anyhow::bail!("Usage: darkforest_cli qec-calibrate <circuit.stim|dem.json> <detection_events.b8> --out weights.json [--prior willow|si1000|circuit] [--p 0.003] [--shots N] [--cuda]");
        }
        let input_path = std::path::Path::new(&args[1]);
        let det_path = std::path::Path::new(&args[2]);
        let mut out_path = "qec_weights.json".to_string();
        let mut prior = "willow".to_string();
        let mut base_p = 0.003f64;
        let mut max_shots: Option<usize> = None;
        let mut use_cuda = false;
        let mut idx = 3;
        while idx < args.len() {
            match args[idx].as_str() {
                "--out" => {
                    out_path = require_arg(&args, idx, "--out")?;
                    idx += 2;
                }
                "--prior" => {
                    prior = require_arg(&args, idx, "--prior")?;
                    idx += 2;
                }
                "--p" => {
                    base_p = require_arg(&args, idx, "--p")?.parse()?;
                    idx += 2;
                }
                "--shots" => {
                    max_shots = Some(require_arg(&args, idx, "--shots")?.parse()?);
                    idx += 2;
                }
                "--cuda" => {
                    use_cuda = true;
                    idx += 1;
                }
                other => anyhow::bail!("unknown qec-calibrate flag: {other}"),
            }
        }
        let mut dec = load_qec_decoder(
            input_path,
            &prior,
            base_p,
            darkforest_core::quantum::DecodeMode::Realtime,
        )?;
        let det_bytes = std::fs::read(det_path)?;
        let total = det_bytes.len() / dec.dem.bytes_per_shot;
        let n_shots = max_shots.unwrap_or(total).min(total);
        let t0 = std::time::Instant::now();
        if use_cuda {
            #[cfg(feature = "cuda")]
            {
                let mut ctx = dec.primary.create_cuda_context(n_shots.clamp(64, 1024))?;
                dec.calibrate_from_b8_cuda(&det_bytes, n_shots, 3, 0.95, 10.0, &mut ctx)?;
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("--cuda requires building darkforest_cli with --features cuda");
            }
        } else {
            dec.calibrate_from_b8(&det_bytes, n_shots)?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        dec.save_weights(std::path::Path::new(&out_path))?;
        println!(
            "Calibrated on {n_shots} raw shots (0 labels, cuda={use_cuda}) in {ms:.1} ms -> {out_path}"
        );
        return Ok(());
    }

    if command == "qec-decode" {
        if args.len() < 3 {
            anyhow::bail!("Usage: darkforest_cli qec-decode <circuit.stim|dem.json> <detection_events.b8> [--weights weights.json] [--prior willow|si1000|circuit] [--p 0.003] [--mode realtime|balanced|max] [--shots N] [--cuda] [--out preds.b8]");
        }
        let input_path = std::path::Path::new(&args[1]);
        let det_path = std::path::Path::new(&args[2]);
        let mut weights_path: Option<String> = None;
        let mut out_path: Option<String> = None;
        let mut prior = "willow".to_string();
        let mut base_p = 0.003f64;
        let mut mode_str = "realtime".to_string();
        let mut max_shots: Option<usize> = None;
        let mut use_cuda = false;
        let mut idx = 3;
        while idx < args.len() {
            match args[idx].as_str() {
                "--weights" => {
                    weights_path = Some(require_arg(&args, idx, "--weights")?);
                    idx += 2;
                }
                "--prior" => {
                    prior = require_arg(&args, idx, "--prior")?;
                    idx += 2;
                }
                "--p" => {
                    base_p = require_arg(&args, idx, "--p")?.parse()?;
                    idx += 2;
                }
                "--mode" => {
                    mode_str = require_arg(&args, idx, "--mode")?;
                    idx += 2;
                }
                "--shots" => {
                    max_shots = Some(require_arg(&args, idx, "--shots")?.parse()?);
                    idx += 2;
                }
                "--cuda" => {
                    use_cuda = true;
                    idx += 1;
                }
                "--out" => {
                    out_path = Some(require_arg(&args, idx, "--out")?);
                    idx += 2;
                }
                other => anyhow::bail!("unknown qec-decode flag: {other}"),
            }
        }
        let mode = darkforest_core::quantum::DecodeMode::from_name(&mode_str)?;
        let mut dec = load_qec_decoder(input_path, &prior, base_p, mode)?;
        if let Some(wp) = weights_path {
            dec.load_weights(std::path::Path::new(&wp))?;
        }
        let det_bytes = std::fs::read(det_path)?;
        let total = det_bytes.len() / dec.dem.bytes_per_shot;
        let n_shots = max_shots.unwrap_or(total).min(total);
        if !use_cuda && dec.dem.num_observables > 1 {
            let (masks, tel) =
                dec.decode_batch_b8_multi(&det_bytes[..n_shots * dec.dem.bytes_per_shot], n_shots)?;
            let any_flips = masks.iter().filter(|&&m| m != 0).count();
            println!(
                "Decoded {} shots (mode={}, observables={}, mem={} KB) | shots w/ flip={} | mean={:.1} us/shot | p50={:.1} us | p95={:.1} us | p99={:.1} us",
                tel.shots_decoded, mode.as_str(), dec.dem.num_observables, dec.memory_bytes() / 1024,
                any_flips, tel.mean_us, tel.p50_us, tel.p95_us, tel.p99_us
            );
            if let Some(out) = out_path {
                let mut bytes = Vec::with_capacity(masks.len() * 8);
                for m in masks {
                    bytes.extend_from_slice(&m.to_le_bytes());
                }
                std::fs::write(&out, bytes)?;
                println!("Wrote u64 observable flip masks to {out}");
            }
            return Ok(());
        }
        let (preds, tel) = if use_cuda {
            #[cfg(feature = "cuda")]
            {
                dec.decode_batch_b8_cuda(&det_bytes[..n_shots * dec.dem.bytes_per_shot], n_shots)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("--cuda requires building darkforest_cli with --features cuda");
            }
        } else {
            dec.decode_batch_b8(&det_bytes[..n_shots * dec.dem.bytes_per_shot], n_shots)?
        };
        let flips = preds.iter().filter(|&&p| p).count();
        println!(
            "Decoded {} shots (mode={}, cuda={}) | predicted flips={} | mean={:.1} us/shot | p50={:.1} us | p95={:.1} us | p99={:.1} us",
            tel.shots_decoded, mode.as_str(), use_cuda, flips, tel.mean_us, tel.p50_us, tel.p95_us, tel.p99_us
        );
        if let Some(out) = out_path {
            let bytes: Vec<u8> = preds.iter().map(|&p| if p { 1u8 } else { 0u8 }).collect();
            std::fs::write(&out, bytes)?;
            println!("Wrote predictions to {out}");
        }
        return Ok(());
    }

    if command == "qec-stream" {
        if args.len() < 3 {
            anyhow::bail!("Usage: darkforest_cli qec-stream <circuit.stim|dem.json> <detection_events.b8> [--weights weights.json] [--prior willow|si1000|circuit] [--p 0.003] [--window W] [--commit F] [--shots N]");
        }
        let input_path = std::path::Path::new(&args[1]);
        let det_path = std::path::Path::new(&args[2]);
        let mut weights_path: Option<String> = None;
        let mut prior = "willow".to_string();
        let mut base_p = 0.003f64;
        let mut win_override: Option<usize> = None;
        let mut commit_override: Option<usize> = None;
        let mut max_shots: usize = 100;
        let mut idx = 3;
        while idx < args.len() {
            match args[idx].as_str() {
                "--weights" => {
                    weights_path = Some(require_arg(&args, idx, "--weights")?);
                    idx += 2;
                }
                "--prior" => {
                    prior = require_arg(&args, idx, "--prior")?;
                    idx += 2;
                }
                "--p" => {
                    base_p = require_arg(&args, idx, "--p")?.parse()?;
                    idx += 2;
                }
                "--window" => {
                    win_override = Some(require_arg(&args, idx, "--window")?.parse()?);
                    idx += 2;
                }
                "--commit" => {
                    commit_override = Some(require_arg(&args, idx, "--commit")?.parse()?);
                    idx += 2;
                }
                "--shots" => {
                    max_shots = require_arg(&args, idx, "--shots")?.parse()?;
                    idx += 2;
                }
                other => anyhow::bail!("unknown qec-stream flag: {other}"),
            }
        }
        let mut dec = load_qec_decoder(
            input_path,
            &prior,
            base_p,
            darkforest_core::quantum::DecodeMode::Realtime,
        )?;
        if let Some(wp) = weights_path {
            dec.load_weights(std::path::Path::new(&wp))?;
        }
        let mut cfg = darkforest_core::quantum::StreamingConfig::for_distance(dec.dem.distance);
        if let Some(w) = win_override {
            cfg.window_rounds = w;
        }
        if let Some(f) = commit_override {
            cfg.commit_rounds = f;
        }
        let mut stream = darkforest_core::quantum::StreamingQecDecoder::from_decoder(&dec, cfg)?;
        let det_bytes = std::fs::read(det_path)?;
        let bps = dec.dem.bytes_per_shot;
        let total_shots = det_bytes.len() / bps;
        let n_shots = max_shots.min(total_shots);
        let dpr = stream.dets_per_round;

        // Collect interior rounds whose detector count equals `dets_per_round`
        let ref_round = if dec.dem.rounds >= 2 { 1 } else { 0 };
        let mut round_slots: Vec<usize> = (0..dec.dem.num_detectors)
            .filter(|&d| dec.dem.det_coords[d].2 == ref_round as i32)
            .collect();
        round_slots.truncate(dpr);
        let mut det_indices_by_round: Vec<Vec<usize>> = Vec::new();
        for r in 1..dec.dem.rounds {
            let idxs: Vec<usize> = (0..dec.dem.num_detectors)
                .filter(|&d| dec.dem.det_coords[d].2 == r as i32)
                .collect();
            if idxs.len() == dpr {
                det_indices_by_round.push(idxs);
            }
        }
        if det_indices_by_round.is_empty() && round_slots.len() == dpr {
            det_indices_by_round.push(round_slots);
        }

        let mut buf = vec![false; dpr];
        for s in 0..n_shots {
            let sb = &det_bytes[s * bps..(s + 1) * bps];
            for idxs in &det_indices_by_round {
                for (slot, &d) in idxs.iter().enumerate() {
                    buf[slot] = ((sb[d / 8] >> (d % 8)) & 1) != 0;
                }
                let _ = stream.push_round(&buf)?;
            }
        }
        let _ = stream.flush();
        let tel = stream.telemetry();
        println!(
            "Streamed {} shots ({} rounds ingested, {} committed, {} commits) | W={} F={} | flips={} | mean={:.2} us/round | p95={:.2} us/round",
            n_shots, tel.rounds_ingested, tel.rounds_committed, tel.commits,
            cfg.window_rounds, cfg.commit_rounds, tel.total_logical_flips,
            tel.mean_per_round_us, tel.p95_per_round_us
        );
        return Ok(());
    }

    if command == "qec-bench" {
        if args.len() < 2 {
            anyhow::bail!("Usage: darkforest_cli qec-bench <willow_dir> [--prior willow|si1000|circuit] [--p 0.003] [--mode realtime|balanced|max]");
        }
        let dir = std::path::Path::new(&args[1]);
        let mut prior = "willow".to_string();
        let mut base_p = 0.003f64;
        let mut mode_str = "realtime".to_string();
        let mut idx = 2;
        while idx < args.len() {
            match args[idx].as_str() {
                "--prior" => {
                    prior = require_arg(&args, idx, "--prior")?;
                    idx += 2;
                }
                "--p" => {
                    base_p = require_arg(&args, idx, "--p")?.parse()?;
                    idx += 2;
                }
                "--mode" => {
                    mode_str = require_arg(&args, idx, "--mode")?;
                    idx += 2;
                }
                other => anyhow::bail!("unknown qec-bench flag: {other}"),
            }
        }
        let mode = darkforest_core::quantum::DecodeMode::from_name(&mode_str)?;
        let mut dec = load_qec_decoder(&dir.join("circuit_ideal.stim"), &prior, base_p, mode)?;
        let det_bytes = std::fs::read(dir.join("detection_events.b8"))?;
        let obs_bytes = std::fs::read(dir.join("obs_flips_actual.b8"))?;
        let bps = dec.dem.bytes_per_shot;
        let total = det_bytes.len() / bps;
        let cal_shots = total / 10;
        let t_cal = std::time::Instant::now();
        dec.calibrate_from_b8(&det_bytes[..cal_shots * bps], cal_shots)?;
        let cal_ms = t_cal.elapsed().as_secs_f64() * 1e3;
        let (preds, tel) = dec.decode_batch_b8(&det_bytes[cal_shots * bps..], total - cal_shots)?;
        let errs = preds
            .iter()
            .enumerate()
            .filter(|&(i, &p)| p != ((obs_bytes[cal_shots + i] & 1) != 0))
            .count();
        let ler = 100.0 * (errs as f64) / (preds.len() as f64);
        println!(
            "{} (mode={}, d={}, R={}, eval={} shots) | cal={:.1} ms | LER={:.2}% | mean={:.1} us/shot | p50={:.1} | p95={:.1} | p99={:.1}",
            dir.display(), mode.as_str(), dec.dem.distance, dec.dem.rounds, preds.len(),
            cal_ms, ler, tel.mean_us, tel.p50_us, tel.p95_us, tel.p99_us
        );
        return Ok(());
    }

    if command == "calibrate-shots" {
        if args.len() < 2 {
            anyhow::bail!("Usage: darkforest_cli calibrate-shots <dataset.json> [--epochs 90]");
        }
        let path = &args[1];
        let mut epochs = 90usize;
        let mut idx = 2;
        while idx < args.len() {
            if args[idx] == "--epochs" && idx + 1 < args.len() {
                epochs = args[idx + 1].parse()?;
                idx += 2;
            } else {
                idx += 1;
            }
        }
        let raw = std::fs::read_to_string(path)?;
        let dataset: darkforest_core::quantum::HardwareDataset = serde_json::from_str(&raw)?;
        let report =
            darkforest_core::quantum::learn_hardware_physics_from_dataset(&dataset, epochs)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    if command == "synthesize-gate" {
        let mut gate = "X".to_string();
        let mut distortion = 0.45f32;
        let mut epochs = 70usize;
        let mut idx = 1;
        while idx < args.len() {
            match args[idx].as_str() {
                "--gate" if idx + 1 < args.len() => {
                    gate = args[idx + 1].clone();
                    idx += 2;
                }
                "--distortion" if idx + 1 < args.len() => {
                    distortion = args[idx + 1].parse()?;
                    idx += 2;
                }
                "--epochs" if idx + 1 < args.len() => {
                    epochs = args[idx + 1].parse()?;
                    idx += 2;
                }
                _ => idx += 1,
            }
        }
        let upper = gate.to_uppercase();
        if upper == "CZ" || upper == "ISWAP" {
            let pulse = darkforest_core::quantum::synthesize_2q_entangling_gate(
                0.30, -0.25, 0.15, 0.20, 0.45, 0.01, 0.08, &upper, 10, 0.12, epochs,
            )?;
            println!("{}", serde_json::to_string_pretty(&pulse)?);
        } else {
            let pulse = darkforest_core::quantum::synthesize_non_markovian_gate(
                0.40, 0.55, 1.00, 0.03, 0.14, &upper, 16, 0.1, distortion, epochs,
            )?;
            println!("{}", serde_json::to_string_pretty(&pulse)?);
        }
        return Ok(());
    }

    let mut config_preset = "small".to_string();
    let mut prompt = "Dark Forest: ".to_string();
    let mut n_tokens: usize = 64;
    let mut temp: f32 = 0.8;
    let mut top_k: usize = 40;
    let mut top_p: f32 = 0.9;
    let mut rep_penalty: f32 = 1.15;
    let mut checkpoint_path: Option<String> = None;
    let mut stream = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                config_preset = require_arg(&args, i, "--config")?;
                i += 2;
            }
            "--prompt" => {
                prompt = require_arg(&args, i, "--prompt")?;
                i += 2;
            }
            "--tokens" => {
                n_tokens = require_arg(&args, i, "--tokens")?.parse()?;
                i += 2;
            }
            "--temp" => {
                temp = require_arg(&args, i, "--temp")?.parse()?;
                i += 2;
            }
            "--top-k" => {
                top_k = require_arg(&args, i, "--top-k")?.parse()?;
                i += 2;
            }
            "--top-p" => {
                top_p = require_arg(&args, i, "--top-p")?.parse()?;
                i += 2;
            }
            "--rep-penalty" => {
                rep_penalty = require_arg(&args, i, "--rep-penalty")?.parse()?;
                i += 2;
            }
            "--checkpoint" => {
                checkpoint_path = Some(require_arg(&args, i, "--checkpoint")?);
                i += 2;
            }
            "--stream" => {
                stream = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let data_text = load_dataset();
    let tokenizer = CharTokenizer::build(&data_text);
    let vocab_size = tokenizer.vocab_size();

    let config = match config_preset.as_str() {
        "gpt2" | "gpt2_124m" => EngineConfig::gpt2_124m().with_vocab_size(vocab_size),
        "micro" => EngineConfig::micro(vocab_size, 128),
        _ => EngineConfig::small().with_vocab_size(vocab_size),
    };

    let mut engine = Engine::new(config)?;
    if let Some(ref path) = checkpoint_path {
        println!("Loading checkpoint from {}...", path);
        engine.load_checkpoint(std::path::Path::new(path))?;
    }

    let sampler_cfg = SamplerConfig {
        temperature: temp,
        top_k,
        top_p,
        repetition_penalty: rep_penalty,
        stop_tokens: Vec::new(),
        min_tokens: 0,
    };

    match command {
        "info" => {
            println!("=======================================================");
            println!(" Dark Forest Engine Configuration");
            println!("=======================================================");
            println!("  {}", engine.summary());
            println!("  Vocab Size:   {}", engine.vocab_size());
            println!("  Hidden Dim:   {}", engine.d_model());
            println!("  Layers:       {}", engine.n_layers());
            println!("  Heads:        {}", engine.n_heads());
            println!("  Context:      {} tokens", engine.seq_len());
            println!("=======================================================");
        }
        "generate" => {
            let prompt_tokens = tokenizer.encode(&prompt);
            println!("Prompt: {:?}", prompt);
            println!("Generating {} tokens (temp={temp}, top_k={top_k}, top_p={top_p}, rep={rep_penalty})...\n", n_tokens);
            print!("{prompt}");
            io::stdout().flush()?;

            let vocab_chars = tokenizer.vocab.clone();
            let report = engine.generate_stream(&prompt_tokens, n_tokens, &sampler_cfg, |tok| {
                if stream {
                    let ch = vocab_chars.get(tok).copied().unwrap_or('?');
                    print!("{}", ch);
                    let _ = io::stdout().flush();
                }
                true
            })?;
            println!("\n");
            println!("-------------------------------------------------------");
            println!(
                "Latency: {:.3} ms/token | Throughput: {:.1} tok/s | Total: {:.2} ms",
                report.ms_per_token, report.tokens_per_sec, report.total_time_ms
            );
            println!("-------------------------------------------------------");
        }
        "chat" => {
            println!("=======================================================");
            println!(" Dark Forest Interactive Completion REPL");
            println!(" Type 'quit' or 'exit' to terminate session.");
            println!("=======================================================\n");

            let stdin = io::stdin();
            let vocab_chars = tokenizer.vocab.clone();
            loop {
                print!("> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if stdin.read_line(&mut line).is_err() || line.trim().is_empty() {
                    continue;
                }
                let input = line.trim();
                if input == "exit" || input == "quit" {
                    break;
                }
                let input_tokens = tokenizer.encode(input);
                if input_tokens.is_empty() {
                    println!("[Input could not be tokenized by current vocabulary]");
                    continue;
                }
                print!("{input}");
                io::stdout().flush()?;
                let _ = engine.generate_stream(&input_tokens, n_tokens, &sampler_cfg, |tok| {
                    let ch = vocab_chars.get(tok).copied().unwrap_or('?');
                    print!("{}", ch);
                    let _ = io::stdout().flush();
                    true
                });
                println!("\n");
            }
        }
        other => {
            eprintln!("Unknown command: '{}'. Run 'darkforest_cli help' for usage.", other);
            std::process::exit(1);
        }
    }

    Ok(())
}
