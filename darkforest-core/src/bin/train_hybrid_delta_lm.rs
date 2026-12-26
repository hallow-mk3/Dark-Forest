//! Train and benchmark Dark Forest's full differentiable **HybridDeltaLM**
//! (`Local Sliding-Window Attention + O(1) Delta-Rule Fast-Weight Memory`)
//! on TinyShakespeare, comparing convergence, learned memory gates, and
//! $O(1)$-RAM long-context streaming against standard `GPT2`.
//!
//! Usage:
//!   cargo run --release -p darkforest-core --bin train_hybrid_delta_lm

use darkforest_core::autograd::tape::no_grad;
use darkforest_core::engine::{HybridDeltaLM, HybridDeltaLMConfig};
use darkforest_core::nn::transformer::{GPT2Config, GPT2};
use darkforest_core::optimizer::AdamW;
use std::fs;
use std::time::Instant;

fn main() {
    println!("==========================================================================================");
    println!("  Dark Forest AI Architecture: Full Trainable HybridDeltaLM vs. Standard GPT-2");
    println!("  (Differentiable Sliding-Window Attention + O(1) Delta-Rule Fast-Weight Recurrence)");
    println!("==========================================================================================");

    let text = fs::read_to_string("data/tinyshakespeare/input.txt")
        .unwrap_or_else(|_| {
            "To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer \
             the slings and arrows of outrageous fortune, or to take arms against a sea of troubles. "
                .repeat(120)
        });
    let bytes: Vec<usize> = text.bytes().map(|b| (b as usize).min(127)).collect();
    let split = (bytes.len() * 9) / 10;
    let train_data = &bytes[..split];
    let val_data = &bytes[split..];

    let seq_len = 32usize;
    let steps = 80usize;

    // 1. Train HybridDeltaLM
    let h_cfg = HybridDeltaLMConfig {
        vocab_size: 128,
        d_model: 48,
        n_heads: 4,
        d_mem: 12,
        n_layers: 2,
        d_ff: 96,
        local_window: 12,
        max_seq_len: 64,
    };
    let h_model = HybridDeltaLM::new(h_cfg.clone());
    let h_params = h_model.parameters();
    let mut h_opt = AdamW::new(8e-3, 0.9, 0.999, 1e-8, 1e-3);

    println!(
        "\n[1] Training HybridDeltaLM | params={} | d_model={} | d_mem={} | W={} | L={}",
        h_cfg.param_count(),
        h_cfg.d_model,
        h_cfg.d_mem,
        h_cfg.local_window,
        h_cfg.n_layers
    );

    let t0 = Instant::now();
    let mut h_init_loss = 0.0f32;
    let mut h_final_loss = 0.0f32;
    for step in 0..steps {
        let offset = (step * 17) % (train_data.len().saturating_sub(seq_len + 2));
        let chunk = &train_data[offset..offset + seq_len + 1];
        h_opt.zero_grad(&h_params);
        let loss = h_model.loss(chunk).unwrap();
        let lv = loss.tensor().get(0);
        if step == 0 {
            h_init_loss = lv;
        }
        h_final_loss = lv;
        loss.backward();
        h_opt.step(&h_params, Some(5.0));
        if step % 20 == 0 || step + 1 == steps {
            let (a0, b0, g0) = h_model.blocks[0].learned_gates();
            println!(
                "    step {:3}/{steps} | loss={:.4} | L0(alpha={:.3}, beta={:.3}, gate={:.3})",
                step + 1,
                lv,
                a0,
                b0,
                g0
            );
        }
    }
    let h_train_s = t0.elapsed().as_secs_f64();

    // Eval validation loss over 8 held-out chunks
    let h_val_loss: f32 = no_grad(|| {
        let mut acc = 0.0f32;
        for k in 0..8 {
            let off = (k * 37) % (val_data.len().saturating_sub(seq_len + 2));
            acc += h_model.loss(&val_data[off..off + seq_len + 1]).unwrap().tensor().get(0);
        }
        acc / 8.0
    });

    // 2. Train matched-size standard GPT-2 baseline
    let g_cfg = GPT2Config {
        vocab_size: 128,
        d_model: 48,
        n_heads: 4,
        n_layers: 2,
        d_ff: 96,
        max_seq_len: 64,
    };
    let g_model = GPT2::new(g_cfg.clone());
    let g_params = g_model.parameters();
    let mut g_opt = AdamW::new(8e-3, 0.9, 0.999, 1e-8, 1e-3);

    println!(
        "\n[2] Training Standard GPT-2 Baseline | params={} | d_model={} | L={}",
        g_cfg.param_count(),
        g_cfg.d_model,
        g_cfg.n_layers
    );
    let t1 = Instant::now();
    let mut g_init_loss = 0.0f32;
    let mut g_final_loss = 0.0f32;
    for step in 0..steps {
        let offset = (step * 17) % (train_data.len().saturating_sub(seq_len + 2));
        let chunk = &train_data[offset..offset + seq_len + 1];
        g_opt.zero_grad(&g_params);
        let loss = g_model.loss(chunk).unwrap();
        let lv = loss.tensor().get(0);
        if step == 0 {
            g_init_loss = lv;
        }
        g_final_loss = lv;
        loss.backward();
        g_opt.step(&g_params, Some(5.0));
    }
    let g_train_s = t1.elapsed().as_secs_f64();
    let g_val_loss: f32 = no_grad(|| {
        let mut acc = 0.0f32;
        for k in 0..8 {
            let off = (k * 37) % (val_data.len().saturating_sub(seq_len + 2));
            acc += g_model.loss(&val_data[off..off + seq_len + 1]).unwrap().tensor().get(0);
        }
        acc / 8.0
    });

    // 3. O(1)-RAM long-context streaming benchmark (4,096 tokens)
    let stream_len = 4096usize;
    let mut st = h_model.new_streaming_state();
    let ram_init = st.memory_bytes();
    let ts = Instant::now();
    for i in 0..stream_len {
        let tok = bytes[i % bytes.len()];
        let _ = h_model.step_token(tok, &mut st).unwrap();
    }
    let stream_s = ts.elapsed().as_secs_f64();
    let ram_final = st.memory_bytes();
    assert_eq!(ram_init, ram_final);

    // Equivalent standard KV cache bytes at L=4,096: 2 * n_layers * L * d_model * 4 bytes
    let kv_bytes_4k = 2 * g_cfg.n_layers * stream_len * g_cfg.d_model * 4;
    let kv_bytes_64k = 2 * g_cfg.n_layers * 65536 * g_cfg.d_model * 4;

    println!("\n==========================================================================================");
    println!("  Summary Comparison");
    println!("==========================================================================================");
    println!(
        "  HybridDeltaLM : train {:.3} -> {:.3} | val_loss={:.4} (ppl={:.2}) | train_time={:.2}s",
        h_init_loss,
        h_final_loss,
        h_val_loss,
        h_val_loss.exp(),
        h_train_s
    );
    println!(
        "  Standard GPT2 : train {:.3} -> {:.3} | val_loss={:.4} (ppl={:.2}) | train_time={:.2}s",
        g_init_loss,
        g_final_loss,
        g_val_loss,
        g_val_loss.exp(),
        g_train_s
    );
    println!(
        "  O(1) Streaming: {stream_len} tokens in {:.3}s ({:.0} tok/s) | State RAM = {:.1} KB (constant!)",
        stream_s,
        (stream_len as f64) / stream_s,
        (ram_final as f64) / 1024.0
    );
    println!(
        "  Memory Savings: {:.1}x smaller than KV cache at 4K ({:.1} KB) | {:.1}x smaller at 64K ({:.1} KB)",
        (kv_bytes_4k as f64) / (ram_final as f64),
        (kv_bytes_4k as f64) / 1024.0,
        (kv_bytes_64k as f64) / (ram_final as f64),
        (kv_bytes_64k as f64) / 1024.0,
    );
}
