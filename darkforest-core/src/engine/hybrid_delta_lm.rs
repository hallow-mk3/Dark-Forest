//! Full Trainable & $O(1)$-Streaming **Hybrid DeltaNet Language Model (`HybridDeltaLM`)**.
//!
//! Unites Dark Forest's differentiable `Value` autograd engine with **Hybrid
//! Sliding-Window Softmax Attention + Error-Correcting Delta-Rule Fast-Weight Memory**:
//!
//! Each `HybridDeltaBlock` computes two parallel pathways from `LN(x)`:
//! 1. **Local Sliding-Window Causal Attention** (`window = W`):
//!    Exact softmax attention over the most recent `W` tokens, capturing sharp
//!    local syntax, copying, and induction heads.
//! 2. **Global $O(1)$ Delta-Rule Fast-Weight Recurrence** (`M_t in R^{d_mem x d_mem}`):
//!    $$\hat{v}_t = \tilde{k}_t^\top M_{t-1}, \quad e_t = v_t - \alpha \hat{v}_t, \quad
//!      M_t = \alpha M_{t-1} + \beta \tilde{k}_t e_t^\top, \quad r_t = \tilde{q}_t^\top M_{t-1}$$
//!    with learnable retention $\alpha = \sigma(a)$, write rate $\beta = 1.2\sigma(b)$,
//!    and learned local-vs-global fusion gate $g = \sigma(\gamma)$:
//!    $$y = W_o\bigl((1 - g)\,\text{LocalAttn}(x) + g\,W_{\text{mem}}\,\text{DeltaRec}(x)\bigr).$$
//!
//! - **Training**: End-to-end differentiable on Dark Forest's `Value` tape with `AdamW`
//!   (gradients flow directly through the Delta-Rule fast-weight inner loop).
//! - **Streaming Inference**: `HybridDeltaLM::step_token` executes the exact same
//!   trained weights in strictly $O(L \cdot (W \cdot D + d_{\text{mem}}^2))$ constant RAM,
//!   independent of total sequence length $T$.

use crate::autograd::Value;
use crate::nn::transformer::LayerNorm;
use crate::nn::{Embedding, Linear, PosEmbedding};
use crate::quantum::ops::{div_scalar_val, mul_scalar_val, one_minus, sigmoid, sqrt_safe};
use crate::tensor::Tensor;
use anyhow::{bail, Result};

/// Configuration for `HybridDeltaLM`.
#[derive(Debug, Clone)]
pub struct HybridDeltaLMConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    /// Dimension of the Delta-Rule fast-weight associative state `M in R^{d_mem x d_mem}`.
    pub d_mem: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    /// Local sliding-window attention span `W`.
    pub local_window: usize,
    pub max_seq_len: usize,
}

impl HybridDeltaLMConfig {
    /// Tiny config for finite-difference gradient checks and fast unit tests.
    pub fn tiny() -> Self {
        Self {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            d_mem: 8,
            n_layers: 2,
            d_ff: 32,
            local_window: 4,
            max_seq_len: 32,
        }
    }

    /// Compact char-level config for TinyShakespeare training & $O(1)$ streaming benchmarks.
    pub fn shakespeare_small() -> Self {
        Self {
            vocab_size: 128,
            d_model: 64,
            n_heads: 4,
            d_mem: 16,
            n_layers: 2,
            d_ff: 128,
            local_window: 16,
            max_seq_len: 128,
        }
    }

    pub fn param_count(&self) -> usize {
        let emb = self.vocab_size * self.d_model + self.max_seq_len * self.d_model;
        let per_layer = 4 * (self.d_model * self.d_model + self.d_model) // Q,K,V,O
            + 3 * (self.d_model * self.d_mem)                            // mem Q,K,V
            + (self.d_mem * self.d_model)                                // mem out
            + 3                                                          // alpha, beta, gate
            + 4 * self.d_model                                           // 2 LayerNorms
            + (self.d_model * self.d_ff + self.d_ff)                     // fc1
            + (self.d_ff * self.d_model + self.d_model);                 // fc2
        let head = 2 * self.d_model + self.d_model * self.vocab_size;
        emb + self.n_layers * per_layer + head
    }
}

/// Apply causal sliding-window mask to `[T, T]` attention scores:
/// position `i` attends ONLY to `j` with `j <= i` and `i - j < window`.
fn apply_sliding_window_causal_mask(scores: &Value, seq_len: usize, window: usize) -> Result<Value> {
    let w = window.max(1);
    let mut mask = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        let start = i.saturating_sub(w - 1);
        for j in 0..seq_len {
            if j > i || j < start {
                mask[i * seq_len + j] = -1e9;
            }
        }
    }
    let mask_val = Value::leaf(Tensor::from_vec(mask, vec![seq_len, seq_len])?);
    scores.add(&mask_val)
}

/// Differentiable L2 normalization of a `[1, d]` row vector: `x / sqrt(sum(x^2) + eps)`.
fn l2_normalize_row(x: &Value, d: usize) -> Result<Value> {
    let sq = x.mul(x)?;
    let ones = Value::leaf(Tensor::from_vec(vec![1.0f32; d], vec![d, 1])?);
    let norm_sq = sq.matmul(&ones)?.reshape(vec![1])?;
    let eps = Value::leaf(Tensor::from_vec(vec![1e-5f32], vec![1])?);
    let norm = sqrt_safe(&norm_sq.add(&eps)?)?;
    div_scalar_val(x, &norm)
}

/// Differentiable Hybrid Sliding-Window Attention + Delta-Rule Fast-Weight Block.
pub struct HybridDeltaBlock {
    pub d_model: usize,
    pub d_head: usize,
    pub d_mem: usize,
    pub local_window: usize,

    pub ln1: LayerNorm,
    // Local sliding-window attention projections
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,

    // Long-range Delta-Rule fast-weight memory projections
    pub mem_q_proj: Linear,
    pub mem_k_proj: Linear,
    pub mem_v_proj: Linear,
    pub mem_out_proj: Linear,
    /// Learnable retention logit: `alpha = sigmoid(alpha_logit) in (0, 1)`.
    pub alpha_logit: Value,
    /// Learnable delta-rule step logit: `beta = 1.2 * sigmoid(beta_logit) in (0, 1.2)`.
    pub beta_logit: Value,
    /// Learnable fusion gate logit: `g = sigmoid(gate_logit) in (0, 1)`.
    pub gate_logit: Value,

    // Feed-forward MLP
    pub ln2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl HybridDeltaBlock {
    pub fn new(cfg: &HybridDeltaLMConfig) -> Self {
        assert_eq!(
            cfg.d_model % cfg.n_heads,
            0,
            "d_model must be divisible by n_heads"
        );
        let d_head = cfg.d_model / cfg.n_heads;
        Self {
            d_model: cfg.d_model,
            d_head,
            d_mem: cfg.d_mem,
            local_window: cfg.local_window.max(1),
            ln1: LayerNorm::new(cfg.d_model),
            q_proj: Linear::new(cfg.d_model, cfg.d_model, true),
            k_proj: Linear::new(cfg.d_model, cfg.d_model, true),
            v_proj: Linear::new(cfg.d_model, cfg.d_model, true),
            out_proj: Linear::new(cfg.d_model, cfg.d_model, true),
            mem_q_proj: Linear::new(cfg.d_model, cfg.d_mem, false),
            mem_k_proj: Linear::new(cfg.d_model, cfg.d_mem, false),
            mem_v_proj: Linear::new(cfg.d_model, cfg.d_mem, false),
            mem_out_proj: Linear::new(cfg.d_mem, cfg.d_model, false),
            alpha_logit: Value::leaf(Tensor::from_vec(vec![2.2], vec![1]).unwrap()),
            beta_logit: Value::leaf(Tensor::from_vec(vec![0.4], vec![1]).unwrap()),
            gate_logit: Value::leaf(Tensor::from_vec(vec![-0.5], vec![1]).unwrap()),
            ln2: LayerNorm::new(cfg.d_model),
            fc1: Linear::new(cfg.d_model, cfg.d_ff, true),
            fc2: Linear::new(cfg.d_ff, cfg.d_model, true),
        }
    }

    /// Differentiable forward pass: `x` has shape `[seq_len, d_model]`.
    pub fn forward(&self, x: &Value, seq_len: usize) -> Result<Value> {
        let h = self.ln1.forward(x)?;

        // 1. Local Causal Sliding-Window Softmax Attention
        let q = self.q_proj.forward(&h)?;
        let k = self.k_proj.forward(&h)?;
        let v = self.v_proj.forward(&h)?;

        let scale = (self.d_head as f32).powf(-0.5);
        let scores = q.matmul(&k.transpose_last_two()?)?.scale(scale)?;
        let masked = apply_sliding_window_causal_mask(&scores, seq_len, self.local_window)?;
        let weights = masked.softmax()?;
        let local_out = weights.matmul(&v)?;

        // 2. Global O(1) Differentiable Delta-Rule Fast-Weight Recurrence
        let mq = self.mem_q_proj.forward(&h)?; // [T, d_mem]
        let mk = self.mem_k_proj.forward(&h)?; // [T, d_mem]
        let mv = self.mem_v_proj.forward(&h)?; // [T, d_mem]

        let alpha = sigmoid(&self.alpha_logit)?;
        let beta = sigmoid(&self.beta_logit)?.scale(1.2)?;
        let gate = sigmoid(&self.gate_logit)?;
        let one_m_gate = one_minus(&gate)?;

        let dm = self.d_mem;
        let mut mem = Value::leaf(Tensor::zeros(vec![dm, dm]));
        let mut mem_seq_acc: Option<Value> = None;

        for t in 0..seq_len {
            let mut e_vec = vec![0.0f32; seq_len];
            e_vec[t] = 1.0;
            let e_row = Value::leaf(Tensor::from_vec(e_vec.clone(), vec![1, seq_len])?);
            let e_col = Value::leaf(Tensor::from_vec(e_vec, vec![seq_len, 1])?);

            let q_t = l2_normalize_row(&e_row.matmul(&mq)?, dm)?; // [1, dm]
            let k_t = l2_normalize_row(&e_row.matmul(&mk)?, dm)?; // [1, dm]
            let v_t = e_row.matmul(&mv)?; // [1, dm]

            // Strictly causal read from M_{t-1} (prior tokens only)
            let r_t = q_t.matmul(&mem)?; // [1, dm]
            let scattered = e_col.matmul(&r_t)?; // [T, dm]
            mem_seq_acc = Some(match mem_seq_acc {
                None => scattered,
                Some(prev) => prev.add(&scattered)?,
            });

            // Delta-Rule error-correcting write:
            //   pred = k_t * M_{t-1}
            //   err  = v_t - alpha * pred
            //   M_t  = alpha * M_{t-1} + beta * (k_t^T * err)
            let pred = k_t.matmul(&mem)?;
            let err = v_t.sub(&mul_scalar_val(&pred, &alpha)?)?;
            let delta = k_t.transpose_last_two()?.matmul(&err)?;
            mem = mul_scalar_val(&mem, &alpha)?.add(&mul_scalar_val(&delta, &beta)?)?;
        }

        let mem_seq = mem_seq_acc.unwrap_or_else(|| Value::leaf(Tensor::zeros(vec![seq_len, dm])));
        let mem_out = self.mem_out_proj.forward(&mem_seq)?;

        // 3. Learned gated fusion + output projection + residual
        let fused = mul_scalar_val(&local_out, &one_m_gate)?.add(&mul_scalar_val(&mem_out, &gate)?)?;
        let attn_proj = self.out_proj.forward(&fused)?;
        let res1 = x.add(&attn_proj)?;

        // 4. Feed-forward MLP sub-layer with residual
        let h2 = self.ln2.forward(&res1)?;
        let mlp = self.fc2.forward(&self.fc1.forward(&h2)?.gelu()?)?;
        res1.add(&mlp)
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut p = self.ln1.parameters();
        p.extend(self.q_proj.parameters());
        p.extend(self.k_proj.parameters());
        p.extend(self.v_proj.parameters());
        p.extend(self.out_proj.parameters());
        p.extend(self.mem_q_proj.parameters());
        p.extend(self.mem_k_proj.parameters());
        p.extend(self.mem_v_proj.parameters());
        p.extend(self.mem_out_proj.parameters());
        p.push(self.alpha_logit.clone());
        p.push(self.beta_logit.clone());
        p.push(self.gate_logit.clone());
        p.extend(self.ln2.parameters());
        p.extend(self.fc1.parameters());
        p.extend(self.fc2.parameters());
        p
    }

    /// Inspect learned `(alpha, beta, gate)` scalar hyperparameters.
    pub fn learned_gates(&self) -> (f32, f32, f32) {
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let a = sig(self.alpha_logit.tensor().get(0));
        let b = 1.2 * sig(self.beta_logit.tensor().get(0));
        let g = sig(self.gate_logit.tensor().get(0));
        (a, b, g)
    }

    /// Zero-graph $O(1)$-RAM streaming step for a single token `x_t: [d_model]`.
    pub fn step_streaming(&self, x_t: &[f32], st: &mut HybridDeltaLayerState) -> Result<Vec<f32>> {
        let d = self.d_model;
        let dm = self.d_mem;
        let h = layernorm_1d(
            x_t,
            &self.ln1.gamma.tensor().to_vec(),
            &self.ln1.beta.tensor().to_vec(),
        );

        let q = linear_1d(&h, &self.q_proj);
        let k = linear_1d(&h, &self.k_proj);
        let v = linear_1d(&h, &self.v_proj);

        // Push (k, v) into fixed-size sliding-window ring buffer
        let w = self.local_window;
        let slot = st.cursor;
        st.win_k[slot * d..(slot + 1) * d].copy_from_slice(&k);
        st.win_v[slot * d..(slot + 1) * d].copy_from_slice(&v);
        st.cursor = (st.cursor + 1) % w;
        if st.len < w {
            st.len += 1;
        }

        // Exact causal softmax over active window entries
        let scale = (self.d_head as f32).powf(-0.5);
        let mut max_s = f32::NEG_INFINITY;
        for i in 0..st.len {
            let ks = &st.win_k[i * d..(i + 1) * d];
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += q[j] * ks[j];
            }
            let s = dot * scale;
            st.scores[i] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for i in 0..st.len {
            let e = (st.scores[i] - max_s).exp();
            st.scores[i] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / (sum_exp + 1e-8);
        let mut local_out = vec![0.0f32; d];
        for i in 0..st.len {
            let wt = st.scores[i] * inv_sum;
            let vs = &st.win_v[i * d..(i + 1) * d];
            for j in 0..d {
                local_out[j] += wt * vs[j];
            }
        }

        // Global O(1) Delta-Rule fast-weight read + write
        let (alpha, beta, gate) = self.learned_gates();
        let mq = l2_norm_1d(&linear_1d(&h, &self.mem_q_proj));
        let mk = l2_norm_1d(&linear_1d(&h, &self.mem_k_proj));
        let mv = linear_1d(&h, &self.mem_v_proj);

        // Causal read from M_{t-1}
        let mut r_t = vec![0.0f32; dm];
        for i in 0..dm {
            let qi = mq[i];
            let row = &st.mem[i * dm..(i + 1) * dm];
            for j in 0..dm {
                r_t[j] += qi * row[j];
            }
        }

        // Predictive read & Delta-Rule error-correcting write -> M_t
        let mut pred = vec![0.0f32; dm];
        for i in 0..dm {
            let ki = mk[i];
            let row = &st.mem[i * dm..(i + 1) * dm];
            for j in 0..dm {
                pred[j] += ki * row[j];
            }
        }
        let mut err = vec![0.0f32; dm];
        for j in 0..dm {
            err[j] = mv[j] - alpha * pred[j];
        }
        for i in 0..dm {
            let ki = mk[i];
            let row = &mut st.mem[i * dm..(i + 1) * dm];
            for j in 0..dm {
                row[j] = alpha * row[j] + beta * ki * err[j];
            }
        }

        let mem_out = linear_1d(&r_t, &self.mem_out_proj);
        let one_m_gate = 1.0 - gate;
        let mut fused = vec![0.0f32; d];
        for j in 0..d {
            fused[j] = one_m_gate * local_out[j] + gate * mem_out[j];
        }
        let attn_proj = linear_1d(&fused, &self.out_proj);
        let mut res1 = vec![0.0f32; d];
        for j in 0..d {
            res1[j] = x_t[j] + attn_proj[j];
        }

        // MLP sub-layer
        let h2 = layernorm_1d(
            &res1,
            &self.ln2.gamma.tensor().to_vec(),
            &self.ln2.beta.tensor().to_vec(),
        );
        let mut mlp_h = linear_1d(&h2, &self.fc1);
        for v in &mut mlp_h {
            *v = gelu_scalar(*v);
        }
        let mlp_out = linear_1d(&mlp_h, &self.fc2);
        let mut out = vec![0.0f32; d];
        for j in 0..d {
            out[j] = res1[j] + mlp_out[j];
        }
        Ok(out)
    }
}

/// Strictly constant-RAM per-layer streaming state (`O(W*D + d_mem^2)`).
#[derive(Clone, Debug)]
pub struct HybridDeltaLayerState {
    pub win_k: Vec<f32>,
    pub win_v: Vec<f32>,
    pub scores: Vec<f32>,
    pub len: usize,
    pub cursor: usize,
    pub mem: Vec<f32>,
}

impl HybridDeltaLayerState {
    pub fn new(d_model: usize, d_mem: usize, local_window: usize) -> Self {
        let w = local_window.max(1);
        Self {
            win_k: vec![0.0f32; w * d_model],
            win_v: vec![0.0f32; w * d_model],
            scores: vec![0.0f32; w],
            len: 0,
            cursor: 0,
            mem: vec![0.0f32; d_mem * d_mem],
        }
    }

    pub fn memory_bytes(&self) -> usize {
        (self.win_k.len() + self.win_v.len() + self.scores.len() + self.mem.len())
            * std::mem::size_of::<f32>()
    }
}

/// Full $O(1)$-RAM streaming state for `HybridDeltaLM`.
#[derive(Clone, Debug)]
pub struct HybridDeltaLMState {
    pub layers: Vec<HybridDeltaLayerState>,
    pub step: usize,
}

impl HybridDeltaLMState {
    pub fn memory_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.memory_bytes()).sum()
    }
}

/// Complete Trainable & $O(1)$-Streaming **Hybrid DeltaNet Language Model**.
pub struct HybridDeltaLM {
    pub cfg: HybridDeltaLMConfig,
    pub tok_emb: Embedding,
    pub pos_emb: PosEmbedding,
    pub blocks: Vec<HybridDeltaBlock>,
    pub ln_final: LayerNorm,
    pub lm_head: Linear,
}

impl HybridDeltaLM {
    pub fn new(cfg: HybridDeltaLMConfig) -> Self {
        let tok_emb = Embedding::new(cfg.vocab_size, cfg.d_model);
        let pos_emb = PosEmbedding::new(cfg.max_seq_len, cfg.d_model);
        let blocks = (0..cfg.n_layers)
            .map(|_| HybridDeltaBlock::new(&cfg))
            .collect();
        let ln_final = LayerNorm::new(cfg.d_model);
        let lm_head = Linear::new(cfg.d_model, cfg.vocab_size, false);
        Self {
            cfg,
            tok_emb,
            pos_emb,
            blocks,
            ln_final,
            lm_head,
        }
    }

    /// Differentiable forward pass: `tokens: [seq_len]` -> logits `[seq_len, vocab_size]`.
    pub fn forward(&self, tokens: &[usize]) -> Result<Value> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            bail!("HybridDeltaLM::forward requires at least 1 token");
        }
        let tok = self.tok_emb.forward(tokens)?;
        let pos = self.pos_emb.forward(seq_len)?;
        let mut x = tok.add(&pos)?;
        for block in &self.blocks {
            x = block.forward(&x, seq_len)?;
        }
        let x_norm = self.ln_final.forward(&x)?;
        self.lm_head.forward(&x_norm)
    }

    /// Autoregressive cross-entropy loss on `tokens[..T-1] -> tokens[1..T]`.
    pub fn loss(&self, tokens: &[usize]) -> Result<Value> {
        if tokens.len() < 2 {
            bail!("HybridDeltaLM::loss requires at least 2 tokens");
        }
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];
        let logits = self.forward(inputs)?;
        logits.cross_entropy_loss(targets)
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut p = self.tok_emb.parameters();
        p.extend(self.pos_emb.parameters());
        for block in &self.blocks {
            p.extend(block.parameters());
        }
        p.extend(self.ln_final.parameters());
        p.extend(self.lm_head.parameters());
        p
    }

    /// Allocate a fresh $O(1)$-RAM streaming state for infinite-length generation.
    pub fn new_streaming_state(&self) -> HybridDeltaLMState {
        let layers = (0..self.cfg.n_layers)
            .map(|_| {
                HybridDeltaLayerState::new(
                    self.cfg.d_model,
                    self.cfg.d_mem,
                    self.cfg.local_window,
                )
            })
            .collect();
        HybridDeltaLMState { layers, step: 0 }
    }

    /// Stream one token through the trained weights in strictly $O(1)$ RAM.
    /// Returns the next-token logits `[vocab_size]`.
    pub fn step_token(&self, token_id: usize, state: &mut HybridDeltaLMState) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        if token_id >= self.cfg.vocab_size {
            bail!(
                "token_id {token_id} out of range for vocab_size {}",
                self.cfg.vocab_size
            );
        }
        let tok_w = self.tok_emb.weight.tensor().to_vec();
        let pos_w = self.pos_emb.weight.tensor().to_vec();
        let pos_idx = state.step % self.cfg.max_seq_len;

        let mut x = vec![0.0f32; d];
        for j in 0..d {
            x[j] = tok_w[token_id * d + j] + pos_w[pos_idx * d + j];
        }
        for (block, lstate) in self.blocks.iter().zip(state.layers.iter_mut()) {
            x = block.step_streaming(&x, lstate)?;
        }
        let x_norm = layernorm_1d(
            &x,
            &self.ln_final.gamma.tensor().to_vec(),
            &self.ln_final.beta.tensor().to_vec(),
        );
        state.step += 1;
        Ok(linear_1d(&x_norm, &self.lm_head))
    }

    /// Greedy streaming generation in strictly $O(1)$ RAM.
    /// Returns `(generated_tokens, constant_state_bytes)`.
    pub fn generate_greedy(&self, prompt: &[usize], max_new_tokens: usize) -> Result<(Vec<usize>, usize)> {
        if prompt.is_empty() {
            bail!("prompt cannot be empty");
        }
        let mut state = self.new_streaming_state();
        let mut last_logits = Vec::new();
        for &tok in prompt {
            last_logits = self.step_token(tok, &mut state)?;
        }
        let mut out = prompt.to_vec();
        for _ in 0..max_new_tokens {
            let next = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            out.push(next);
            last_logits = self.step_token(next, &mut state)?;
        }
        Ok((out, state.memory_bytes()))
    }
}

// ---------------------------------------------------------------------------
// Fast 1D math helpers for zero-graph O(1) streaming inference
// ---------------------------------------------------------------------------

fn linear_1d(x: &[f32], layer: &Linear) -> Vec<f32> {
    let w = layer.weight.tensor().to_vec(); // [out_features, in_features]
    let in_f = layer.in_features;
    let out_f = layer.out_features;
    let bias = layer.bias.as_ref().map(|b| b.tensor().to_vec());
    let mut y = vec![0.0f32; out_f];
    for o in 0..out_f {
        let mut acc = bias.as_ref().map_or(0.0f32, |b| b[o]);
        let row = &w[o * in_f..(o + 1) * in_f];
        for i in 0..in_f {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    y
}

fn layernorm_1d(x: &[f32], gamma: &[f32], beta: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    let mut out = vec![0.0f32; x.len()];
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
    }
    out
}

fn l2_norm_1d(x: &[f32]) -> Vec<f32> {
    let sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sq + 1e-5).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

#[inline]
fn gelu_scalar(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::AdamW;

    #[test]
    fn hybrid_delta_lm_gradients_match_finite_difference() {
        let cfg = HybridDeltaLMConfig {
            vocab_size: 8,
            d_model: 8,
            n_heads: 2,
            d_mem: 4,
            n_layers: 1,
            d_ff: 12,
            local_window: 3,
            max_seq_len: 16,
        };
        let model = HybridDeltaLM::new(cfg);
        let tokens = vec![1usize, 3, 2, 5, 4, 1];

        let loss = model.loss(&tokens).unwrap();
        loss.backward();

        let eps = 2e-3f32;
        let check_param = |name: &str, p: &Value, idx: usize| {
            let analytical = p.grad()[idx];
            let orig = p.tensor().get(idx);
            let shape = p.tensor().shape.clone();

            {
                let mut d = p.tensor().to_vec();
                d[idx] = orig + eps;
                p.0.lock().unwrap().tensor = Tensor::from_vec(d, shape.clone()).unwrap();
            }
            let lp = crate::autograd::tape::no_grad(|| model.loss(&tokens).unwrap().tensor().get(0));

            {
                let mut d = p.tensor().to_vec();
                d[idx] = orig - eps;
                p.0.lock().unwrap().tensor = Tensor::from_vec(d, shape.clone()).unwrap();
            }
            let lm = crate::autograd::tape::no_grad(|| model.loss(&tokens).unwrap().tensor().get(0));

            {
                let mut d = p.tensor().to_vec();
                d[idx] = orig;
                p.0.lock().unwrap().tensor = Tensor::from_vec(d, shape).unwrap();
            }

            let numerical = (lp - lm) / (2.0 * eps);
            let diff = (analytical - numerical).abs();
            let tol = 1.5e-2 * (1.0 + analytical.abs().max(numerical.abs()));
            assert!(
                diff <= tol,
                "{name}[{idx}] grad mismatch: analytical={analytical:.6}, numerical={numerical:.6}, diff={diff:.6}"
            );
        };

        check_param("alpha_logit", &model.blocks[0].alpha_logit, 0);
        check_param("beta_logit", &model.blocks[0].beta_logit, 0);
        check_param("gate_logit", &model.blocks[0].gate_logit, 0);
        check_param("mem_k_proj", &model.blocks[0].mem_k_proj.weight, 3);
        check_param("mem_v_proj", &model.blocks[0].mem_v_proj.weight, 5);
        check_param("q_proj", &model.blocks[0].q_proj.weight, 2);
    }

    #[test]
    fn hybrid_delta_lm_streaming_matches_forward_and_trains() {
        let cfg = HybridDeltaLMConfig::tiny();
        let model = HybridDeltaLM::new(cfg.clone());
        let tokens = vec![1usize, 4, 2, 7, 3, 5, 2, 6];

        // 1. Streaming logits must match full forward pass logits at every step!
        let full_logits = model.forward(&tokens).unwrap().tensor().to_vec();
        let mut st = model.new_streaming_state();
        let ram_init = st.memory_bytes();
        for (t, &tok) in tokens.iter().enumerate() {
            let step_logits = model.step_token(tok, &mut st).unwrap();
            let row = &full_logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size];
            let max_err = step_logits
                .iter()
                .zip(row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "streaming mismatch at t={t}: max_err={max_err:.6}"
            );
        }

        // 2. Stream 256 more tokens (8x max_seq_len, 64x local_window) -> RAM stays O(1)!
        for i in 0..256 {
            let _ = model.step_token(i % cfg.vocab_size, &mut st).unwrap();
        }
        assert_eq!(st.memory_bytes(), ram_init);

        // 3. Verify AdamW training drives cross-entropy loss down cleanly
        let params = model.parameters();
        let mut opt = AdamW::new(1e-2, 0.9, 0.999, 1e-8, 0.0);
        let loss0 = model.loss(&tokens).unwrap().tensor().get(0);
        let mut last_loss = loss0;
        for _ in 0..25 {
            opt.zero_grad(&params);
            let loss = model.loss(&tokens).unwrap();
            last_loss = loss.tensor().get(0);
            loss.backward();
            opt.step(&params, Some(5.0));
        }
        assert!(
            last_loss < loss0 * 0.4,
            "HybridDeltaLM failed to converge: start={loss0:.4}, end={last_loss:.4}"
        );
    }
}
