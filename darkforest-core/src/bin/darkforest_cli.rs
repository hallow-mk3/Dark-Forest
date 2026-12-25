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
    println!("Dark Forest CLI — Rust Autograd Engine for Noisy Quantum Hardware");
    println!("Quantum Hardware Commands:");
    println!("  darkforest_cli calibrate-shots <PATH> [--epochs N]    Learn ω_z, γ_1, SPAM readout from Qiskit/IBM JSON shots");
    println!("  darkforest_cli synthesize-gate [--gate X|H|SX|CZ|ISWAP] [--distortion R] [--epochs N]");
    println!("                                                        Synthesize exact Haar-fidelity TLS-decoupled gate pulse");
    println!("\nLegacy ML / Runtime Commands:");
    println!("  darkforest_cli generate [OPTIONS]     Generate text from a prompt");
    println!("  darkforest_cli chat     [OPTIONS]     Start interactive completion REPL");
    println!("  darkforest_cli info     [OPTIONS]     Print engine configuration and parameters");
    println!("  darkforest_cli help                   Show this help message");
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "help" || args[0] == "--help" {
        print_help();
        return Ok(());
    }

    let command = args[0].as_str();

    // Fast-path Quantum Hardware subcommands (zero legacy GPT-2 engine init)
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
                config_preset = args[i + 1].clone();
                i += 2;
            }
            "--prompt" => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--tokens" => {
                n_tokens = args[i + 1].parse()?;
                i += 2;
            }
            "--temp" => {
                temp = args[i + 1].parse()?;
                i += 2;
            }
            "--top-k" => {
                top_k = args[i + 1].parse()?;
                i += 2;
            }
            "--top-p" => {
                top_p = args[i + 1].parse()?;
                i += 2;
            }
            "--rep-penalty" => {
                rep_penalty = args[i + 1].parse()?;
                i += 2;
            }
            "--checkpoint" => {
                checkpoint_path = Some(args[i + 1].clone());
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
