//! Hybrid Sliding-Window Attention + Surprise-Gated Delta-Rule Memory (`HybridDeltaNet`).
//!
//! Combines the exact short-range precision of **Multi-Head Sliding-Window Softmax
//! Attention** (for the last `W` tokens) with **Per-Head $O(1)$ Surprise-Gated
//! Delta-Rule Associative Memory** (`DeltaMemoryCache`) for every token that
//! slides out of the local window:
//!
//! - When the local window reaches `W` tokens, the oldest `(k_old, v_old)` is
//!   evicted directly into that head's error-correcting Delta-Rule fast-weight
//!   matrix $M_h \in \mathbb{R}^{d_h \times d_h}$ instead of being dropped.
//! - Each head fuses exact local attention and long-range Delta-Rule recall via
//!   a per-head gate $g_h \in (0, 1)$:
//!   $$y_h = (1 - g_h) \cdot \text{SoftmaxAttn}_{\text{local}}(q_h, K_{\text{win}}, V_{\text{win}})
//!         + g_h \cdot \text{DeltaRecall}(q_h, M_h)$$
//! - **Memory complexity:** Strictly $O(L_{\text{layers}} \cdot (W \cdot D + H \cdot d_h^2))$
//!   — completely independent of total sequence length $T$ (100K+ tokens in constant RAM).

use crate::engine::delta_memory::{DeltaMemoryCache, DeltaMemoryConfig};
use anyhow::{bail, Result};

/// Configuration for `HybridDeltaAttention` and `HybridDeltaLM`.
#[derive(Clone, Debug)]
pub struct HybridDeltaConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub local_window: usize,
    pub delta_decay: f32,
    pub delta_beta: f32,
    pub surprise_gain: f32,
    /// Per-head long-range Delta-Rule recall blend weight `g in (0, 1)`.
    pub memory_gate: f32,
}

impl Default for HybridDeltaConfig {
    fn default() -> Self {
        Self {
            d_model: 128,
            n_heads: 4,
            local_window: 32,
            delta_decay: 0.9995,
            delta_beta: 1.0,
            surprise_gain: 0.5,
            memory_gate: 0.5,
        }
    }
}

/// Per-head ring buffer for exact sliding-window attention + evicted-token Delta-Rule memory.
#[derive(Clone, Debug)]
struct HybridHeadCache {
    d_head: usize,
    window_cap: usize,
    /// Ring buffer of recent keys: `[window_cap * d_head]`
    win_k: Vec<f32>,
    /// Ring buffer of recent values: `[window_cap * d_head]`
    win_v: Vec<f32>,
    /// Current number of active tokens in local window (`<= window_cap`).
    len: usize,
    /// Ring write cursor (points to oldest entry once `len == window_cap`).
    head: usize,
    /// Long-range $O(1)$ error-correcting Delta-Rule fast-weight memory for evicted tokens.
    delta_mem: DeltaMemoryCache,
    /// Scratch buffer for local attention scores.
    scores_buf: Vec<f32>,
}

impl HybridHeadCache {
    fn new(d_head: usize, window_cap: usize, delta_cfg: DeltaMemoryConfig) -> Self {
        Self {
            d_head,
            window_cap,
            win_k: vec![0.0f32; window_cap * d_head],
            win_v: vec![0.0f32; window_cap * d_head],
            len: 0,
            head: 0,
            delta_mem: DeltaMemoryCache::new(delta_cfg),
            scores_buf: vec![0.0f32; window_cap],
        }
    }

    fn reset(&mut self) {
        self.win_k.fill(0.0);
        self.win_v.fill(0.0);
        self.len = 0;
        self.head = 0;
        self.delta_mem.reset();
    }

    /// Push `(k, v)` into the ring buffer; if full, evict the oldest `(k_old, v_old)`
    /// into the head's Surprise-Gated Delta-Rule memory.
    fn push_and_evict(&mut self, k: &[f32], v: &[f32]) -> Result<Option<f32>> {
        let dh = self.d_head;
        let mut evicted_surprise = None;

        if self.window_cap == 0 {
            let s = self.delta_mem.write(k, v)?;
            return Ok(Some(s));
        }

        if self.len == self.window_cap {
            let off = self.head * dh;
            let k_old = &self.win_k[off..off + dh];
            let v_old = &self.win_v[off..off + dh];
            evicted_surprise = Some(self.delta_mem.write(k_old, v_old)?);
            self.win_k[off..off + dh].copy_from_slice(k);
            self.win_v[off..off + dh].copy_from_slice(v);
            self.head = (self.head + 1) % self.window_cap;
        } else {
            let off = self.len * dh;
            self.win_k[off..off + dh].copy_from_slice(k);
            self.win_v[off..off + dh].copy_from_slice(v);
            self.len += 1;
        }

        Ok(evicted_surprise)
    }

    /// Exact causal softmax attention over the active local window `[0..self.len]`.
    fn local_attention(&mut self, q: &[f32], out: &mut [f32]) {
        let dh = self.d_head;
        out.fill(0.0);
        if self.len == 0 {
            return;
        }
        let inv_sqrt_d = 1.0 / (dh as f32).sqrt();
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..self.len {
            let k_slice = &self.win_k[t * dh..(t + 1) * dh];
            let mut dot = 0.0f32;
            for i in 0..dh {
                dot += q[i] * k_slice[i];
            }
            let s = dot * inv_sqrt_d;
            self.scores_buf[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for t in 0..self.len {
            let e = (self.scores_buf[t] - max_s).exp();
            self.scores_buf[t] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / (sum_exp + 1e-8);
        for t in 0..self.len {
            let w = self.scores_buf[t] * inv_sum;
            let v_slice = &self.win_v[t * dh..(t + 1) * dh];
            for i in 0..dh {
                out[i] += w * v_slice[i];
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        (self.win_k.len() + self.win_v.len() + self.scores_buf.len()) * std::mem::size_of::<f32>()
            + self.delta_mem.memory_footprint_bytes()
    }
}

/// Multi-Head **Hybrid Sliding-Window Attention + Surprise-Gated Delta-Rule Memory** layer.
#[derive(Clone, Debug)]
pub struct HybridDeltaAttention {
    pub cfg: HybridDeltaConfig,
    pub d_head: usize,
    heads: Vec<HybridHeadCache>,
    /// Per-head gate weights `g_h in [0, 1]` controlling local vs. Delta-Rule fusion.
    pub head_gates: Vec<f32>,
    pub total_tokens: usize,
    pub total_evicted: usize,
}

impl HybridDeltaAttention {
    pub fn new(cfg: HybridDeltaConfig) -> Result<Self> {
        if cfg.n_heads == 0 || cfg.d_model % cfg.n_heads != 0 {
            bail!(
                "d_model ({}) must be divisible by n_heads ({})",
                cfg.d_model,
                cfg.n_heads
            );
        }
        let d_head = cfg.d_model / cfg.n_heads;
        let delta_cfg = DeltaMemoryConfig {
            d_model: d_head,
            base_decay: cfg.delta_decay,
            base_beta: cfg.delta_beta,
            surprise_gain: cfg.surprise_gain,
            momentum: 0.0,
        };
        let heads = (0..cfg.n_heads)
            .map(|_| HybridHeadCache::new(d_head, cfg.local_window, delta_cfg.clone()))
            .collect();
        let head_gates = vec![cfg.memory_gate.clamp(0.0, 1.0); cfg.n_heads];
        Ok(Self {
            cfg,
            d_head,
            heads,
            head_gates,
            total_tokens: 0,
            total_evicted: 0,
        })
    }

    pub fn reset(&mut self) {
        for h in &mut self.heads {
            h.reset();
        }
        self.total_tokens = 0;
        self.total_evicted = 0;
    }

    /// Ingest one token's `(q, k, v)` vectors (each of length `d_model`) in
    /// streaming mode and return the fused multi-head output of length `d_model`.
    ///
    /// Automatically uses exact local attention when `total_tokens <= local_window`
    /// and blends in long-range Delta-Rule recall once tokens have been compacted.
    pub fn step(&mut self, q: &[f32], k: &[f32], v: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        if q.len() != d || k.len() != d || v.len() != d {
            bail!("q, k, v must each have length d_model={d}");
        }

        let mut out = vec![0.0f32; d];
        let mut local_buf = vec![0.0f32; self.d_head];
        let mut did_evict = false;

        for (h_idx, head) in self.heads.iter_mut().enumerate() {
            let off = h_idx * self.d_head;
            let qh = &q[off..off + self.d_head];
            let kh = &k[off..off + self.d_head];
            let vh = &v[off..off + self.d_head];

            if head.push_and_evict(kh, vh)?.is_some() {
                did_evict = true;
            }
            head.local_attention(qh, &mut local_buf);

            if head.delta_mem.tokens_ingested > 0 {
                let mem_out = head.delta_mem.read(qh)?;
                let g = self.head_gates[h_idx];
                let one_m_g = 1.0 - g;
                for i in 0..self.d_head {
                    out[off + i] = one_m_g * local_buf[i] + g * mem_out[i];
                }
            } else {
                out[off..off + self.d_head].copy_from_slice(&local_buf);
            }
        }

        self.total_tokens += 1;
        if did_evict {
            self.total_evicted += 1;
        }
        Ok(out)
    }

    /// Query long-range Delta-Rule memory directly across all heads (useful for
    /// evaluating pure out-of-window passkey recall without local-window mixing).
    pub fn recall_long_range(&self, q: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        if q.len() != d {
            bail!("q must have length d_model={d}");
        }
        let mut out = vec![0.0f32; d];
        for (h_idx, head) in self.heads.iter().enumerate() {
            let off = h_idx * self.d_head;
            let rec = head.delta_mem.read(&q[off..off + self.d_head])?;
            out[off..off + self.d_head].copy_from_slice(&rec);
        }
        Ok(out)
    }

    /// Strictly constant $O(W \cdot D + H \cdot d_h^2)$ memory footprint in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        self.heads.iter().map(|h| h.memory_bytes()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn hybrid_deltanet_recalls_passkey_beyond_sliding_window_at_constant_memory() {
        let cfg = HybridDeltaConfig {
            d_model: 64,
            n_heads: 2,
            local_window: 16,
            delta_decay: 0.999,
            delta_beta: 1.0,
            surprise_gain: 0.5,
            memory_gate: 0.65,
        };
        let mut attn = HybridDeltaAttention::new(cfg).unwrap();
        let mem_init = attn.memory_footprint_bytes();

        // Plant a passkey at token 0
        let k_needle = det_unit(64, 777);
        let v_needle = det_unit(64, 888);
        attn.step(&k_needle, &k_needle, &v_needle).unwrap();

        // Stream 128 low-surprise / orthogonal-ish distractor tokens (8x past the window!)
        let k_bg = det_unit(64, 100);
        let v_bg = det_unit(64, 200);
        for _ in 0..128 {
            attn.step(&k_bg, &k_bg, &v_bg).unwrap();
        }

        // Memory footprint must remain strictly O(1) constant
        assert_eq!(attn.memory_footprint_bytes(), mem_init);
        assert!(attn.total_evicted >= 112);

        // Recall the needle planted 128 tokens ago (far outside W=16!)
        let recalled = attn.recall_long_range(&k_needle).unwrap();
        let sim = cos(&recalled, &v_needle);
        assert!(
            sim > 0.85,
            "HybridDeltaAttention should recall evicted needle 128 tokens later, got cos={sim:.4}"
        );
    }
}
