//! Differentiable Surprise-Gated Delta-Rule & Test-Time Training (TTT) Associative Memory.
//!
//! Upgrades Dark Forest's $O(1)$-memory AI architecture beyond naive Hebbian
//! outer-product accumulation (`holographic.rs`, $M \leftarrow \lambda M + k^\top v$):
//!
//! 1. **`DeltaMemoryCache` (Zero-Alloc Fast Inference Path)**:
//!    Implements the exact error-correcting **Gated Delta-Rule** (DeltaNet / Titans):
//!    - Predictive read: $\hat{v}_t = \tilde{k}_t^\top M_{t-1}$
//!    - Prediction error / surprise: $e_t = v_t - \alpha_t \hat{v}_t$
//!    - Adaptive surprise gate: boosts write gain on surprising tokens / variable
//!      overwrites while protecting stored memories from redundant distractors
//!    - Rank-1 Householder-like error-correcting update:
//!      $$M_t = \alpha_t M_{t-1} + \beta_t^{\text{eff}} \tilde{k}_t e_t^\top$$
//!    When $\alpha = 1, \beta = 1, \|\tilde{k}\|_2 = 1$, writing $(k, v_{\text{new}})$
//!    **exactly erases the stale value and writes $v_{\text{new}}$** ($\tilde{k}^\top M_t = v_{\text{new}}$)
//!    while keeping strictly $O(D^2)$ constant memory regardless of context length.
//!
//! 2. **`DifferentiableDeltaMemoryCell` (End-to-End `Value` Autograd Meta-Learner)**:
//!    Unrolls the Delta-Rule fast-weight inner loop directly on Dark Forest's
//!    `Value` autograd tape so gradients flow *through* test-time memory updates
//!    back into projections `(W_q, W_k, W_v)` and adaptive gates `(alpha, beta)`.

use crate::autograd::Value;
use crate::tensor::Tensor;
use anyhow::{bail, Result};

/// Configuration for `DeltaMemoryCache`.
#[derive(Clone, Debug)]
pub struct DeltaMemoryConfig {
    pub d_model: usize,
    /// Base retention factor $\alpha \in (0, 1]$ (1.0 = no uniform decay).
    pub base_decay: f32,
    /// Base delta-rule learning rate $\beta \in (0, 1.5]$ (1.0 = exact overwrite).
    pub base_beta: f32,
    /// Surprise-gating strength $\gamma \ge 0$: scales write gain by surprise
    /// $\sigma_t = \|e_t\|_2 / (\|v_t\|_2 + \epsilon)$ (0.0 = standard DeltaNet).
    pub surprise_gain: f32,
    /// Momentum factor $\eta \in [0, 0.9)$ on fast-weight updates (Titans-style).
    pub momentum: f32,
}

impl Default for DeltaMemoryConfig {
    fn default() -> Self {
        Self {
            d_model: 64,
            base_decay: 0.999,
            base_beta: 1.0,
            surprise_gain: 0.5,
            momentum: 0.0,
        }
    }
}

/// $O(1)$-memory Surprise-Gated Delta-Rule Associative Memory (fast Rust path).
#[derive(Clone, Debug)]
pub struct DeltaMemoryCache {
    pub cfg: DeltaMemoryConfig,
    /// Fast-weight associative matrix $M \in \mathbb{R}^{D \times D}$ (row-major).
    pub state: Vec<f32>,
    /// Momentum buffer $S \in \mathbb{R}^{D \times D}$ (used when `momentum > 0`).
    pub velocity: Vec<f32>,
    /// Reusable scratch buffers for zero-allocation token ingestion.
    k_norm_buf: Vec<f32>,
    pred_buf: Vec<f32>,
    err_buf: Vec<f32>,
    pub tokens_ingested: usize,
    pub last_surprise: f32,
}

impl DeltaMemoryCache {
    pub fn new(cfg: DeltaMemoryConfig) -> Self {
        let d = cfg.d_model;
        Self {
            cfg,
            state: vec![0.0f32; d * d],
            velocity: vec![0.0f32; d * d],
            k_norm_buf: vec![0.0f32; d],
            pred_buf: vec![0.0f32; d],
            err_buf: vec![0.0f32; d],
            tokens_ingested: 0,
            last_surprise: 0.0,
        }
    }

    /// Reset memory state to zero without reallocating buffers.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.velocity.fill(0.0);
        self.tokens_ingested = 0;
        self.last_surprise = 0.0;
    }

    /// Zero-allocation Delta-Rule write of `(key, value)` into the $D \times D$
    /// fast-weight manifold. Returns the normalized surprise $\sigma_t \in [0, \infty)$.
    pub fn write(&mut self, key: &[f32], value: &[f32]) -> Result<f32> {
        let d = self.cfg.d_model;
        if key.len() != d || value.len() != d {
            bail!(
                "Key/Value length ({}, {}) does not match d_model {}",
                key.len(),
                value.len(),
                d
            );
        }

        // 1. L2-normalize key into scratch buffer
        let mut k_sq = 0.0f32;
        for &ki in key {
            k_sq += ki * ki;
        }
        let inv_k = 1.0 / (k_sq.sqrt() + 1e-6);
        for i in 0..d {
            self.k_norm_buf[i] = key[i] * inv_k;
        }

        // 2. Predictive read: pred = k_norm^T * M
        self.pred_buf.fill(0.0);
        for i in 0..d {
            let ki = self.k_norm_buf[i];
            if ki == 0.0 {
                continue;
            }
            let row = &self.state[i * d..(i + 1) * d];
            for j in 0..d {
                self.pred_buf[j] += ki * row[j];
            }
        }

        // 3. Prediction error e = v - alpha * pred, and surprise metric
        let alpha = self.cfg.base_decay;
        let mut err_sq = 0.0f32;
        let mut val_sq = 0.0f32;
        for j in 0..d {
            let ej = value[j] - alpha * self.pred_buf[j];
            self.err_buf[j] = ej;
            err_sq += ej * ej;
            val_sq += value[j] * value[j];
        }
        let surprise = err_sq.sqrt() / (val_sq.sqrt() + 1e-6);
        self.last_surprise = surprise;

        // 4. Surprise-modulated effective write rate:
        //    low surprise -> conservative update; high surprise -> full delta overwrite
        let gate = if self.cfg.surprise_gain > 0.0 {
            let s_scale = (surprise * (1.0 + self.cfg.surprise_gain)).clamp(0.15, 1.0);
            self.cfg.base_beta * s_scale
        } else {
            self.cfg.base_beta
        };

        // 5. Rank-1 error-correcting update (with optional Titans momentum)
        let eta = self.cfg.momentum;
        if eta > 0.0 {
            for i in 0..d {
                let ki = self.k_norm_buf[i];
                let row_off = i * d;
                for j in 0..d {
                    let grad_ij = ki * self.err_buf[j];
                    let v_ij = eta * self.velocity[row_off + j] + gate * grad_ij;
                    self.velocity[row_off + j] = v_ij;
                    self.state[row_off + j] = alpha * self.state[row_off + j] + v_ij;
                }
            }
        } else {
            for i in 0..d {
                let ki = self.k_norm_buf[i];
                let row_off = i * d;
                for j in 0..d {
                    self.state[row_off + j] =
                        alpha * self.state[row_off + j] + gate * ki * self.err_buf[j];
                }
            }
        }

        self.tokens_ingested += 1;
        Ok(surprise)
    }

    /// Query the associative memory with `query`: $\hat{v} = \tilde{q}^\top M$.
    pub fn read(&self, query: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        if query.len() != d {
            bail!("Query length {} does not match d_model {}", query.len(), d);
        }
        let mut q_sq = 0.0f32;
        for &qi in query {
            q_sq += qi * qi;
        }
        let inv_q = 1.0 / (q_sq.sqrt() + 1e-6);

        let mut out = vec![0.0f32; d];
        for i in 0..d {
            let qi = query[i] * inv_q;
            let row = &self.state[i * d..(i + 1) * d];
            for j in 0..d {
                out[j] += qi * row[j];
            }
        }
        Ok(out)
    }

    /// Strictly constant $O(D^2)$ memory footprint in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut bytes = self.state.len() * std::mem::size_of::<f32>()
            + (self.k_norm_buf.len() + self.pred_buf.len() + self.err_buf.len())
                * std::mem::size_of::<f32>();
        if self.cfg.momentum > 0.0 {
            bytes += self.velocity.len() * std::mem::size_of::<f32>();
        }
        bytes
    }
}

/// Deterministic SplitMix64 weight initializer.
fn det_init(rows: usize, cols: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((2.0 * u - 1.0) * scale);
    }
    out
}

/// End-to-End **Differentiable Test-Time Training (TTT) / Delta-Rule Cell**
/// built directly on Dark Forest's `Value` autograd tape.
///
/// Gradients flow cleanly through the inner-loop Delta-Rule fast-weight updates
/// $M_t = \alpha M_{t-1} + \beta k_t^\top (v_t - \alpha k_t M_{t-1})$ back into
/// the projection matrices `(w_k, w_v, w_q)` and learnable gate logits
/// `(alpha_logit, beta_logit)`.
pub struct DifferentiableDeltaMemoryCell {
    pub d_in: usize,
    pub d_mem: usize,
    pub w_k: Value,         // [d_in, d_mem]
    pub w_v: Value,         // [d_in, d_mem]
    pub w_q: Value,         // [d_in, d_mem]
    pub alpha_logit: Value, // [1] -> sigmoid in (0, 1)
    pub beta_logit: Value,  // [1] -> 1.2 * sigmoid in (0, 1.2)
}

impl DifferentiableDeltaMemoryCell {
    pub fn new(d_in: usize, d_mem: usize, seed: u64) -> Result<Self> {
        let s = (1.0 / (d_in as f32)).sqrt();
        Ok(Self {
            d_in,
            d_mem,
            w_k: Value::leaf(Tensor::from_vec(
                det_init(d_in, d_mem, s, seed),
                vec![d_in, d_mem],
            )?),
            w_v: Value::leaf(Tensor::from_vec(
                det_init(d_in, d_mem, s, seed.wrapping_add(101)),
                vec![d_in, d_mem],
            )?),
            w_q: Value::leaf(Tensor::from_vec(
                det_init(d_in, d_mem, s, seed.wrapping_add(202)),
                vec![d_in, d_mem],
            )?),
            alpha_logit: Value::leaf(Tensor::from_vec(vec![2.5], vec![1])?),
            beta_logit: Value::leaf(Tensor::from_vec(vec![0.5], vec![1])?),
        })
    }

    pub fn parameters(&self) -> Vec<Value> {
        vec![
            self.w_k.clone(),
            self.w_v.clone(),
            self.w_q.clone(),
            self.alpha_logit.clone(),
            self.beta_logit.clone(),
        ]
    }

    /// Differentiable L2 normalization of a `[1, d]` row vector: `x / sqrt(sum(x^2) + eps)`.
    fn l2_normalize_row(x: &Value, d: usize) -> Result<Value> {
        let sq = x.mul(x)?;
        let ones = Value::leaf(Tensor::from_vec(vec![1.0f32; d], vec![d, 1])?);
        let norm_sq = sq.matmul(&ones)?.reshape(vec![1])?; // [1]
        let eps = Value::leaf(Tensor::from_vec(vec![1e-5f32], vec![1])?);
        let norm = crate::quantum::ops::sqrt_safe(&norm_sq.add(&eps)?)?;
        crate::quantum::ops::div_scalar_val(x, &norm)
    }

    /// Run a sequence of context tokens `(ctx_keys[t], ctx_vals[t])` (each `[1, d_in]`)
    /// through the differentiable Delta-Rule fast-weight inner loop, then query
    /// with `query_x` (`[1, d_in]`) and return the predicted value `[1, d_mem]`.
    pub fn forward_sequence(
        &self,
        ctx_keys: &[Value],
        ctx_vals: &[Value],
        query_x: &Value,
    ) -> Result<Value> {
        let d = self.d_mem;
        let alpha = crate::quantum::ops::sigmoid(&self.alpha_logit)?;
        let beta = crate::quantum::ops::sigmoid(&self.beta_logit)?.scale(1.2)?;

        let mut mem = Value::leaf(Tensor::zeros(vec![d, d]));

        for (xk, xv) in ctx_keys.iter().zip(ctx_vals.iter()) {
            let k_raw = xk.matmul(&self.w_k)?; // [1, d]
            let k = Self::l2_normalize_row(&k_raw, d)?; // [1, d]
            let v = xv.matmul(&self.w_v)?; // [1, d]

            // Predictive read: pred = k * M -> [1, d]
            let pred = k.matmul(&mem)?;
            let decayed_pred = crate::quantum::ops::mul_scalar_val(&pred, &alpha)?;
            let err = v.sub(&decayed_pred)?; // [1, d]

            // Outer product delta = k^T * err -> [d, d]
            let k_t = k.transpose_last_two()?; // [d, 1]
            let delta = k_t.matmul(&err)?; // [d, d]

            // M_t = alpha * M_{t-1} + beta * delta
            let decayed_m = crate::quantum::ops::mul_scalar_val(&mem, &alpha)?;
            let step_m = crate::quantum::ops::mul_scalar_val(&delta, &beta)?;
            mem = decayed_m.add(&step_m)?;
        }

        let q_raw = query_x.matmul(&self.w_q)?;
        let q = Self::l2_normalize_row(&q_raw, d)?;
        q.matmul(&mem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::tape::no_grad;
    use crate::optimizer::AdamW;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-8)
    }

    #[test]
    fn delta_memory_exact_variable_overwrite() {
        let cfg = DeltaMemoryConfig {
            d_model: 32,
            base_decay: 1.0,
            base_beta: 1.0,
            surprise_gain: 0.0,
            momentum: 0.0,
        };
        let mut mem = DeltaMemoryCache::new(cfg);

        let k = det_init(1, 32, 1.0, 11);
        let v_old = det_init(1, 32, 1.0, 22);
        let v_new = det_init(1, 32, 1.0, 33);

        mem.write(&k, &v_old).unwrap();
        let r1 = mem.read(&k).unwrap();
        assert!(cosine_sim(&r1, &v_old) > 0.9999);

        // Overwrite same key with completely different value v_new
        mem.write(&k, &v_new).unwrap();
        let r2 = mem.read(&k).unwrap();
        assert!(
            cosine_sim(&r2, &v_new) > 0.9999,
            "delta-rule must cleanly overwrite stale value, got cos={}",
            cosine_sim(&r2, &v_new)
        );
    }

    #[test]
    fn differentiable_delta_memory_grad_matches_finite_diff_and_trains() {
        let cell = DifferentiableDeltaMemoryCell::new(4, 4, 7).unwrap();
        let k1 = Value::leaf(Tensor::from_vec(vec![1.0, 0.2, -0.3, 0.5], vec![1, 4]).unwrap());
        let v1 = Value::leaf(Tensor::from_vec(vec![0.4, -0.8, 0.2, 0.6], vec![1, 4]).unwrap());
        let k2 = Value::leaf(Tensor::from_vec(vec![-0.2, 0.9, 0.4, -0.1], vec![1, 4]).unwrap());
        let v2 = Value::leaf(Tensor::from_vec(vec![-0.5, 0.3, 0.9, -0.2], vec![1, 4]).unwrap());
        let target = Value::leaf(Tensor::from_vec(vec![0.4, -0.8, 0.2, 0.6], vec![1, 4]).unwrap());

        let ones4 = Value::leaf(Tensor::from_vec(vec![0.25f32; 4], vec![4, 1]).unwrap());
        // 1. Finite-difference gradient check on beta_logit
        let eval_loss = |beta_val: f32| -> f32 {
            no_grad(|| {
                let mut c = DifferentiableDeltaMemoryCell::new(4, 4, 7).unwrap();
                c.beta_logit = Value::leaf(Tensor::from_vec(vec![beta_val], vec![1]).unwrap());
                let pred = c.forward_sequence(&[k1.clone(), k2.clone()], &[v1.clone(), v2.clone()], &k1).unwrap();
                let diff = pred.sub(&target).unwrap();
                diff.mul(&diff).unwrap().matmul(&ones4).unwrap().tensor().get(0)
            })
        };

        let pred = cell.forward_sequence(&[k1.clone(), k2.clone()], &[v1.clone(), v2.clone()], &k1).unwrap();
        let diff = pred.sub(&target).unwrap();
        let loss = diff.mul(&diff).unwrap().matmul(&ones4).unwrap().reshape(vec![1]).unwrap();
        loss.backward();
        let ag_beta = cell.beta_logit.grad()[0];
        let eps = 1e-3f32;
        let fd_beta = (eval_loss(0.5 + eps) - eval_loss(0.5 - eps)) / (2.0 * eps);
        assert!(
            (ag_beta - fd_beta).abs() < 2e-3,
            "beta_logit grad mismatch: autograd={ag_beta:.6}, fd={fd_beta:.6}"
        );

        // 2. Meta-training reduces recall MSE dramatically
        let params = cell.parameters();
        let mut opt = AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.0);
        let init_loss = loss.tensor().get(0);
        let mut final_loss = init_loss;
        for _ in 0..40 {
            opt.zero_grad(&params);
            let p = cell.forward_sequence(&[k1.clone(), k2.clone()], &[v1.clone(), v2.clone()], &k1).unwrap();
            let d = p.sub(&target).unwrap();
            let l = d.mul(&d).unwrap().matmul(&ones4).unwrap().reshape(vec![1]).unwrap();
            final_loss = l.tensor().get(0);
            l.backward();
            opt.step(&params, Some(5.0));
        }
        assert!(
            final_loss < init_loss * 0.15,
            "TTT meta-training should slash recall MSE: init={init_loss:.5}, final={final_loss:.5}"
        );
    }
}
