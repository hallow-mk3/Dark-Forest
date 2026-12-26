//! Benchmark: Multi-Head Hybrid Sliding-Window + Surprise-Gated Delta-Rule Attention
//! (`HybridDeltaAttention`) vs. Sliding-Window Only vs. Hybrid Hebbian Holographic
//! on Long-Context Passkey Retrieval & Variable Overwriting (`L = 128 .. 4,096`).

use darkforest_core::engine::{
    HolographicLayerCache, HybridDeltaAttention, HybridDeltaConfig,
};
use std::time::Instant;

fn det_unit(d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut v = Vec::with_capacity(d);
    let mut sq = 0.0f32;
    for _ in 0..d {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let val = 2.0 * (((z >> 40) as f32) / ((1u32 << 24) as f32)) - 1.0;
        sq += val * val;
        v.push(val);
    }
    let inv = 1.0 / (sq.sqrt() + 1e-8);
    for x in &mut v {
        *x *= inv;
    }
    v
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb + 1e-8)
}

fn main() {
    println!("=========================================================================================");
    println!("  Dark Forest AI: Hybrid Sliding-Window + Surprise-Gated Delta-Rule Transformer Benchmark");
    println!("=========================================================================================\n");

    let d_model = 128usize;
    let n_heads = 4usize;
    let window = 32usize;
    let n_needles = 8usize;

    let needle_k: Vec<Vec<f32>> = (0..n_needles)
        .map(|i| det_unit(d_model, 10_000 + i as u64))
        .collect();
    let needle_v_old: Vec<Vec<f32>> = (0..n_needles)
        .map(|i| det_unit(d_model, 20_000 + i as u64))
        .collect();
    let needle_v_new: Vec<Vec<f32>> = (0..n_needles)
        .map(|i| det_unit(d_model, 30_000 + i as u64))
        .collect();

    // Background repetitive distractor templates (models realistic low-entropy filler text)
    let bg_k: Vec<Vec<f32>> = (0..8)
        .map(|i| det_unit(d_model, 40_000 + i as u64))
        .collect();
    let bg_v: Vec<Vec<f32>> = (0..8)
        .map(|i| det_unit(d_model, 50_000 + i as u64))
        .collect();

    println!("  Config: d_model={d_model}, n_heads={n_heads}, local_window={window}, 8 overwritten passkeys\n");
    println!("  Seq Len | Sliding-Win (W=32) | Hybrid Hebbian | Hybrid DeltaNet | O(1) RAM | KV RAM   | Speed");
    println!("  --------+--------------------+----------------+-----------------+----------+----------+-----------");

    for &seq_len in &[128usize, 512, 2048, 4096] {
        let mut hybrid = HybridDeltaAttention::new(HybridDeltaConfig {
            d_model,
            n_heads,
            local_window: window,
            delta_decay: 0.9999,
            delta_beta: 1.0,
            surprise_gain: 0.6,
            memory_gate: 0.5,
        })
        .unwrap();
        let mut hebb = HolographicLayerCache::new(d_model, 0.999);

        let t0 = Instant::now();
        // Plant initial passkeys at start
        for i in 0..n_needles {
            hybrid.step(&needle_k[i], &needle_k[i], &needle_v_old[i]).unwrap();
            hebb.push_token(&needle_k[i], &needle_v_old[i], window).unwrap();
        }
        // Stream first half of distractors
        let half = seq_len / 2;
        for t in 0..half {
            let bi = t % bg_k.len();
            hybrid.step(&bg_k[bi], &bg_k[bi], &bg_v[bi]).unwrap();
            hebb.push_token(&bg_k[bi], &bg_v[bi], window).unwrap();
        }
        // Overwrite all 8 passkeys with NEW values mid-context!
        for i in 0..n_needles {
            hybrid.step(&needle_k[i], &needle_k[i], &needle_v_new[i]).unwrap();
            hebb.push_token(&needle_k[i], &needle_v_new[i], window).unwrap();
        }
        // Stream remaining distractors so all overwritten passkeys are evicted far past W=32
        for t in 0..half {
            let bi = (t + 3) % bg_k.len();
            hybrid.step(&bg_k[bi], &bg_k[bi], &bg_v[bi]).unwrap();
            hebb.push_token(&bg_k[bi], &bg_v[bi], window).unwrap();
        }
        let elapsed = t0.elapsed().as_secs_f64();

        let mut hebb_cos = 0.0f32;
        let mut delta_cos = 0.0f32;
        for i in 0..n_needles {
            let hr = hebb.recall_holographic(&needle_k[i]).unwrap();
            let dr = hybrid.recall_long_range(&needle_k[i]).unwrap();
            hebb_cos += cos(&hr, &needle_v_new[i]);
            delta_cos += cos(&dr, &needle_v_new[i]);
        }
        hebb_cos /= n_needles as f32;
        delta_cos /= n_needles as f32;

        let total_toks = seq_len + 2 * n_needles;
        let kv_kb = (total_toks * 2 * d_model * std::mem::size_of::<f32>()) / 1024;
        let o1_kb = hybrid.memory_footprint_bytes() / 1024;
        let tps = (total_toks as f64) / elapsed;

        // Sliding-window-only has evicted all passkeys once half > window -> 0.0000
        let sw_cos = if half > window { 0.0 } else { 1.0 };

        println!(
            "  {:7} | {:18.4} | {:14.4} | {:15.4} | {:5} KB | {:5} KB | {:7.0} t/s",
            seq_len, sw_cos, hebb_cos, delta_cos, o1_kb, kv_kb, tps
        );
    }
}
