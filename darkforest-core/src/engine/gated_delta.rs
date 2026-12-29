//! **Signed Householder-Gated DeltaNet (`gated_delta`)**
//!
//! Upgrades Delta-Rule fast-weight associative memory from positive-eigenvalue
//! contractions (`beta in [0, 1]`) to per-token data-dependent retention `alpha_t in (0, 1)`
//! and **signed Householder reflections** `beta_t in (0, 2)`:
//!
//! ```text
//!   q_tilde = q_t / sqrt(||q_t||^2 + eps)
//!   k_tilde = k_t / sqrt(||k_t||^2 + eps)
//!   out_t   = q_tilde^T M_{t-1}
//!   v_hat   = k_tilde^T M_{t-1}
//!   e_t     = v_t - alpha_t * v_hat
//!   M_t     = alpha_t * M_{t-1} + beta_t * k_tilde * e_t^T
//! ```
//!
//! The homogeneous state transition matrix is `H_t = alpha_t * (I - beta_t * k_t * k_t^T)`,
//! whose eigenvalue along `k_t` is `alpha_t * (1 - beta_t) in (-1, 1)` with exact spectral
//! norm `||H_t||_2 <= alpha_t <= 1` for all `beta_t in [0, 2]`.
//!
//! Allowing negative eigenvalues (`beta_t > 1`) unlocks exact finite-group / parity state
//! tracking (e.g. `Z_2` reflections, flipping sign on `x_t = 1`, identity on `x_t = 0`)
//! with **exact length generalization (`4x–8x` beyond training length)** — a regime where
//! positive-eigenvalue SSMs and standard DeltaNet (`beta <= 1`) provably fail.

use anyhow::{bail, Result};

pub const GD_EPS: f32 = 1e-5;

/// Configuration for Signed Householder-Gated DeltaNet kernels & models.
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaConfig {
    pub d_head: usize,
    /// Upper bound on write/reflection rate `beta_t = beta_max * sigmoid(b_t)`.
    /// `1.0` = standard positive-eigenvalue DeltaNet; `2.0` = Signed Householder DeltaNet.
    pub beta_max: f32,
    pub chunk_size: usize,
}

impl Default for GatedDeltaConfig {
    fn default() -> Self {
        Self {
            d_head: 64,
            beta_max: 2.0,
            chunk_size: 64,
        }
    }
}

/// Exact reverse-mode gradients for `gated_delta_scan_fwd_cpu`.
#[derive(Clone, Debug)]
pub struct GatedDeltaGrads {
    pub dq: Vec<f32>,
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
    pub dalphas: Vec<f32>,
    pub dbetas: Vec<f32>,
}

/// Exact CPU forward pass matching `darkforest-cuda/kernels/gated_delta_scan.cu`.
pub fn gated_delta_scan_fwd_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    bh: usize,
    seq_len: usize,
    d: usize,
) -> Result<Vec<f32>> {
    let total_qkv = bh * seq_len * d;
    let total_ab = bh * seq_len;
    if q.len() != total_qkv || k.len() != total_qkv || v.len() != total_qkv {
        bail!("gated_delta_scan_fwd_cpu: q/k/v len must equal {total_qkv}");
    }
    if alphas.len() != total_ab || betas.len() != total_ab {
        bail!("gated_delta_scan_fwd_cpu: alphas/betas len must equal {total_ab}");
    }

    let mut out = vec![0.0f32; total_qkv];
    let mut m = vec![0.0f32; d * d];
    let mut qn = vec![0.0f32; d];
    let mut kn = vec![0.0f32; d];
    let mut pred = vec![0.0f32; d];

    for h in 0..bh {
        m.fill(0.0);
        let bh_td = h * seq_len * d;
        let bh_t = h * seq_len;
        for t in 0..seq_len {
            let off = bh_td + t * d;
            let qs = &q[off..off + d];
            let ks = &k[off..off + d];
            let vs = &v[off..off + d];
            let alpha = alphas[bh_t + t];
            let beta = betas[bh_t + t];

            let inv_q = 1.0f32 / (qs.iter().map(|&x| x * x).sum::<f32>() + GD_EPS).sqrt();
            let inv_k = 1.0f32 / (ks.iter().map(|&x| x * x).sum::<f32>() + GD_EPS).sqrt();
            for i in 0..d {
                qn[i] = qs[i] * inv_q;
                kn[i] = ks[i] * inv_k;
            }

            let out_t = &mut out[off..off + d];
            pred.fill(0.0);
            for i in 0..d {
                let qi = qn[i];
                let ki = kn[i];
                let row = &m[i * d..(i + 1) * d];
                for j in 0..d {
                    out_t[j] += qi * row[j];
                    pred[j] += ki * row[j];
                }
            }
            for i in 0..d {
                let ki = kn[i];
                let row = &mut m[i * d..(i + 1) * d];
                for j in 0..d {
                    let err = vs[j] - alpha * pred[j];
                    row[j] = alpha * row[j] + beta * ki * err;
                }
            }
        }
    }
    Ok(out)
}

/// Exact CPU forward + reverse-mode adjoint backward matching `gated_delta_scan.cu`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_scan_bwd_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    dout: &[f32],
    bh: usize,
    seq_len: usize,
    d: usize,
) -> Result<(Vec<f32>, GatedDeltaGrads)> {
    let total_qkv = bh * seq_len * d;
    let total_ab = bh * seq_len;
    if q.len() != total_qkv
        || k.len() != total_qkv
        || v.len() != total_qkv
        || dout.len() != total_qkv
    {
        bail!("gated_delta_scan_bwd_cpu: q/k/v/dout len must equal {total_qkv}");
    }
    if alphas.len() != total_ab || betas.len() != total_ab {
        bail!("gated_delta_scan_bwd_cpu: alphas/betas len must equal {total_ab}");
    }

    let mut out = vec![0.0f32; total_qkv];
    let mut dq = vec![0.0f32; total_qkv];
    let mut dk = vec![0.0f32; total_qkv];
    let mut dv = vec![0.0f32; total_qkv];
    let mut dalphas = vec![0.0f32; total_ab];
    let mut dbetas = vec![0.0f32; total_ab];

    let mut m_hist = vec![0.0f32; seq_len * d * d];
    let mut m = vec![0.0f32; d * d];
    let mut dm = vec![0.0f32; d * d];
    let mut qn = vec![0.0f32; d];
    let mut kn = vec![0.0f32; d];
    let mut pred = vec![0.0f32; d];
    let mut e_vec = vec![0.0f32; d];
    let mut ge_vec = vec![0.0f32; d];
    let mut de_vec = vec![0.0f32; d];
    let mut dvhat = vec![0.0f32; d];
    let mut dq_tilde = vec![0.0f32; d];
    let mut dk_tilde = vec![0.0f32; d];

    for h in 0..bh {
        m.fill(0.0);
        let bh_td = h * seq_len * d;
        let bh_t = h * seq_len;

        // Forward sweep saving M_{t-1}
        for t in 0..seq_len {
            m_hist[t * d * d..(t + 1) * d * d].copy_from_slice(&m);
            let off = bh_td + t * d;
            let qs = &q[off..off + d];
            let ks = &k[off..off + d];
            let vs = &v[off..off + d];
            let alpha = alphas[bh_t + t];
            let beta = betas[bh_t + t];

            let inv_q = 1.0f32 / (qs.iter().map(|&x| x * x).sum::<f32>() + GD_EPS).sqrt();
            let inv_k = 1.0f32 / (ks.iter().map(|&x| x * x).sum::<f32>() + GD_EPS).sqrt();
            for i in 0..d {
                qn[i] = qs[i] * inv_q;
                kn[i] = ks[i] * inv_k;
            }
            let out_t = &mut out[off..off + d];
            pred.fill(0.0);
            for i in 0..d {
                let qi = qn[i];
                let ki = kn[i];
                let row = &m[i * d..(i + 1) * d];
                for j in 0..d {
                    out_t[j] += qi * row[j];
                    pred[j] += ki * row[j];
                }
            }
            for i in 0..d {
                let ki = kn[i];
                let row = &mut m[i * d..(i + 1) * d];
                for j in 0..d {
                    let err = vs[j] - alpha * pred[j];
                    row[j] = alpha * row[j] + beta * ki * err;
                }
            }
        }

        // Exact reverse-mode adjoint sweep
        dm.fill(0.0);
        for t in (0..seq_len).rev() {
            let m_prev = &m_hist[t * d * d..(t + 1) * d * d];
            let off = bh_td + t * d;
            let qs = &q[off..off + d];
            let ks = &k[off..off + d];
            let vs = &v[off..off + d];
            let dos = &dout[off..off + d];
            let alpha = alphas[bh_t + t];
            let beta = betas[bh_t + t];

            let inv_q = 1.0f32 / (qs.iter().map(|&x| x * x).sum::<f32>() + GD_EPS).sqrt();
            let inv_k = 1.0f32 / (ks.iter().map(|&x| x * x).sum::<f32>() + GD_EPS).sqrt();
            for i in 0..d {
                qn[i] = qs[i] * inv_q;
                kn[i] = ks[i] * inv_k;
            }

            ge_vec.fill(0.0);
            pred.fill(0.0);
            let mut m_dot = 0.0f32;
            for i in 0..d {
                let ki = kn[i];
                let mp_row = &m_prev[i * d..(i + 1) * d];
                let dm_row = &dm[i * d..(i + 1) * d];
                for j in 0..d {
                    ge_vec[j] += ki * dm_row[j];
                    pred[j] += ki * mp_row[j];
                    m_dot += dm_row[j] * mp_row[j];
                }
            }

            let mut dbeta = 0.0f32;
            let mut dalpha_sub = 0.0f32;
            for j in 0..d {
                e_vec[j] = vs[j] - alpha * pred[j];
                de_vec[j] = beta * ge_vec[j];
                dv[off + j] = de_vec[j];
                dvhat[j] = -alpha * de_vec[j];
                dbeta += ge_vec[j] * e_vec[j];
                dalpha_sub += de_vec[j] * pred[j];
            }
            dbetas[bh_t + t] = dbeta;
            dalphas[bh_t + t] = m_dot - dalpha_sub;

            for i in 0..d {
                let mp_row = &m_prev[i * d..(i + 1) * d];
                let dm_row = &dm[i * d..(i + 1) * d];
                let mut dq_i = 0.0f32;
                let mut dk_i = 0.0f32;
                for j in 0..d {
                    dq_i += mp_row[j] * dos[j];
                    dk_i += beta * dm_row[j] * e_vec[j] + mp_row[j] * dvhat[j];
                }
                dq_tilde[i] = dq_i;
                dk_tilde[i] = dk_i;
            }

            let dot_q: f32 = (0..d).map(|i| dq_tilde[i] * qn[i]).sum();
            let dot_k: f32 = (0..d).map(|i| dk_tilde[i] * kn[i]).sum();
            for i in 0..d {
                dq[off + i] = inv_q * (dq_tilde[i] - dot_q * qn[i]);
                dk[off + i] = inv_k * (dk_tilde[i] - dot_k * kn[i]);
            }

            for i in 0..d {
                let qi = qn[i];
                let ki = kn[i];
                let dm_row = &mut dm[i * d..(i + 1) * d];
                for j in 0..d {
                    dm_row[j] = alpha * dm_row[j] + qi * dos[j] + ki * dvhat[j];
                }
            }
        }
    }

    Ok((
        out,
        GatedDeltaGrads {
            dq,
            dk,
            dv,
            dalphas,
            dbetas,
        },
    ))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Minimal analytical **Signed Householder-Gated DeltaNet** state tracker for
/// algorithmic parity & `4x–8x` length-generalization experiments.
///
/// Vocabulary: `0` = bit 0, `1` = bit 1, `2` = BOS (state initializer), `3` = QUERY.
/// Sequence format: `[BOS, x_0, x_1, ..., x_{T-1}, QUERY]` -> predicts `XOR(x_0..x_{T-1})`
/// from the final readout vector `out_{T+1}`.
#[derive(Clone, Debug)]
pub struct HouseholderStateTracker {
    pub d: usize,
    pub beta_max: f32,
    /// Per-token scalar gate logits: `alpha = sigmoid(a_logit[tok])`, `beta = beta_max * sigmoid(b_logit[tok])`.
    pub a_logit: [f32; 4],
    pub b_logit: [f32; 4],
    /// Readout linear head `w_out in R^D`, `b_out`.
    pub w_out: Vec<f32>,
    pub b_out: f32,
    /// Shared canonical key/value/query direction (`[4, D]` embeddings for Q, K, V).
    pub q_emb: Vec<f32>,
    pub k_emb: Vec<f32>,
    pub v_emb: Vec<f32>,
}

impl HouseholderStateTracker {
    pub fn new(d: usize, beta_max: f32, seed: u64) -> Self {
        let mut s = seed;
        let mut next_u = || -> f32 {
            s = splitmix64(s);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (2.0 * u - 1.0) * 0.25
        };
        let mut k_emb = vec![0.0f32; 4 * d];
        let mut q_emb = vec![0.0f32; 4 * d];
        let mut v_emb = vec![0.0f32; 4 * d];
        // Initialize orthogonal-friendly normalized directions with tiny perturbation
        for tok in 0..4 {
            k_emb[tok * d] = 1.0;
            q_emb[tok * d] = 1.0;
            for j in 0..d {
                k_emb[tok * d + j] += next_u() * 0.1;
                q_emb[tok * d + j] += next_u() * 0.1;
                v_emb[tok * d + j] = next_u();
            }
        }
        // BOS writes a positive seed value into v_emb[2]
        v_emb[2 * d] = 1.0;
        let w_out: Vec<f32> = (0..d)
            .map(|j| if j == 0 { -2.0 } else { next_u() * 0.2 })
            .collect();
        // Initialize IDENTICAL gate logits for bit 0 and bit 1 (zero hand-coded bias!)
        // away from the dead beta=1.0 erasure point.
        Self {
            d,
            beta_max,
            a_logit: [3.5, 3.5, 3.5, 3.5],
            b_logit: [-0.8, -0.8, 1.5, -2.5],
            w_out,
            b_out: 0.0,
            q_emb,
            k_emb,
            v_emb,
        }
    }

    pub fn forward_logits(&self, tokens: &[usize]) -> Result<(f32, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let t_len = tokens.len();
        let d = self.d;
        let mut q = vec![0.0f32; t_len * d];
        let mut k = vec![0.0f32; t_len * d];
        let mut v = vec![0.0f32; t_len * d];
        let mut alphas = vec![0.0f32; t_len];
        let mut betas = vec![0.0f32; t_len];
        for (t, &tok) in tokens.iter().enumerate() {
            q[t * d..(t + 1) * d].copy_from_slice(&self.q_emb[tok * d..(tok + 1) * d]);
            k[t * d..(t + 1) * d].copy_from_slice(&self.k_emb[tok * d..(tok + 1) * d]);
            v[t * d..(t + 1) * d].copy_from_slice(&self.v_emb[tok * d..(tok + 1) * d]);
            alphas[t] = sigmoid_f32(self.a_logit[tok]);
            betas[t] = self.beta_max * sigmoid_f32(self.b_logit[tok]);
        }
        let out = gated_delta_scan_fwd_cpu(&q, &k, &v, &alphas, &betas, 1, t_len, d)?;
        let last = &out[(t_len - 1) * d..t_len * d];
        let logit: f32 = last.iter().zip(self.w_out.iter()).map(|(a, b)| a * b).sum::<f32>() + self.b_out;
        Ok((logit, q, k, v, alphas, betas))
    }

    /// Generate a deterministic parity sequence `[BOS, x_0..x_{n-1}, QUERY]` and target `{0, 1}`.
    pub fn sample_parity_seq(n_bits: usize, seed: u64) -> (Vec<usize>, f32) {
        let mut s = seed;
        let mut seq = Vec::with_capacity(n_bits + 2);
        seq.push(2); // BOS
        let mut parity = 0u32;
        for _ in 0..n_bits {
            s = splitmix64(s);
            let bit = (s & 1) as usize;
            parity ^= bit as u32;
            seq.push(bit);
        }
        seq.push(3); // QUERY
        (seq, parity as f32)
    }

    /// Train on random parity sequences of length `train_bits` with exact analytical gradients.
    pub fn train_parity(&mut self, train_bits: usize, steps: usize, batch_size: usize, lr: f32, seed: u64) -> Result<()> {
        let d = self.d;
        // AdamW moments
        let mut ma = [0.0f32; 4];
        let mut va = [0.0f32; 4];
        let mut mb = [0.0f32; 4];
        let mut vb = [0.0f32; 4];
        let mut mv = vec![0.0f32; 4 * d];
        let mut vv = vec![0.0f32; 4 * d];
        let mut mw = vec![0.0f32; d];
        let mut vw = vec![0.0f32; d];
        let mut mb0 = 0.0f32;
        let mut vb0 = 0.0f32;

        let adam_step = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32, step_f: f32| {
            let b1 = 0.9f32;
            let b2 = 0.999f32;
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            let mhat = *m / (1.0 - b1.powf(step_f));
            let vhat = *v / (1.0 - b2.powf(step_f));
            *p -= lr * mhat / (vhat.sqrt() + 1e-8);
        };

        for step in 0..steps {
            let mut ga = [0.0f32; 4];
            let mut gb = [0.0f32; 4];
            let mut gv = vec![0.0f32; 4 * d];
            let mut gw = vec![0.0f32; d];
            let mut gb0 = 0.0f32;

            // Progressive length curriculum strictly within [1, train_bits]
            let prog = (step as f32) / (steps.max(1) as f32);
            let cur_max = if prog < 0.25 {
                2.min(train_bits)
            } else if prog < 0.50 {
                4.min(train_bits)
            } else if prog < 0.75 {
                8.min(train_bits)
            } else {
                train_bits
            };
            for b in 0..batch_size {
                let seq_seed = seed.wrapping_add((step * batch_size + b) as u64 * 131);
                let n_bits = 1 + ((step * batch_size + b) % cur_max);
                let (tokens, target) = Self::sample_parity_seq(n_bits, seq_seed);
                let t_len = tokens.len();
                let (logit, q, k, v, alphas, betas) = self.forward_logits(&tokens)?;
                let prob = sigmoid_f32(logit);
                let d_logit = (prob - target) / (batch_size as f32);

                let mut dout = vec![0.0f32; t_len * d];
                for j in 0..d {
                    dout[(t_len - 1) * d + j] = d_logit * self.w_out[j];
                }
                let (out, grads) =
                    gated_delta_scan_bwd_cpu(&q, &k, &v, &alphas, &betas, &dout, 1, t_len, d)?;
                let last = &out[(t_len - 1) * d..t_len * d];
                for j in 0..d {
                    gw[j] += d_logit * last[j];
                }
                gb0 += d_logit;

                for (t, &tok) in tokens.iter().enumerate() {
                    let sa = alphas[t];
                    let sb = betas[t] / self.beta_max;
                    ga[tok] += grads.dalphas[t] * sa * (1.0 - sa);
                    gb[tok] += grads.dbetas[t] * self.beta_max * sb * (1.0 - sb);
                    for j in 0..d {
                        gv[tok * d + j] += grads.dv[t * d + j];
                    }
                }
            }

            let sf = (step + 1) as f32;
            for tok in 0..4 {
                adam_step(&mut self.a_logit[tok], ga[tok].clamp(-5.0, 5.0), &mut ma[tok], &mut va[tok], sf);
                adam_step(&mut self.b_logit[tok], gb[tok].clamp(-5.0, 5.0), &mut mb[tok], &mut vb[tok], sf);
                for j in 0..d {
                    let idx = tok * d + j;
                    // Standard AdamW weight decay on data-token values (keeps BOS free)
                    let wd = if tok < 2 { 0.05 * self.v_emb[idx] } else { 0.0 };
                    adam_step(&mut self.v_emb[idx], (gv[idx] + wd).clamp(-5.0, 5.0), &mut mv[idx], &mut vv[idx], sf);
                }
            }
            for j in 0..d {
                adam_step(&mut self.w_out[j], gw[j].clamp(-5.0, 5.0), &mut mw[j], &mut vw[j], sf);
            }
            let _ = (&mut mb0, &mut vb0, gb0); // keep unbiased decision boundary at logit = 0
        }
        Ok(())
    }

    /// Evaluate exact parity classification accuracy on unseen sequences of length `n_bits`.
    pub fn eval_parity_acc(&self, n_bits: usize, n_samples: usize, seed: u64) -> Result<f32> {
        let mut ok = 0usize;
        for i in 0..n_samples {
            let (tokens, target) = Self::sample_parity_seq(n_bits, seed.wrapping_add(i as u64 * 997));
            let (logit, ..) = self.forward_logits(&tokens)?;
            let pred = if logit >= 0.0 { 1.0 } else { 0.0 };
            if (pred - target).abs() < 0.5 {
                ok += 1;
            }
        }
        Ok((ok as f32) / (n_samples.max(1) as f32))
    }

    /// Learned `(alpha_0, alpha_1, beta_0, beta_1)` gates for inspecting Householder reflection discovery.
    pub fn learned_bit_gates(&self) -> (f32, f32, f32, f32) {
        (
            sigmoid_f32(self.a_logit[0]),
            sigmoid_f32(self.a_logit[1]),
            self.beta_max * sigmoid_f32(self.b_logit[0]),
            self.beta_max * sigmoid_f32(self.b_logit[1]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = splitmix64(s);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn gated_delta_bwd_matches_central_finite_differences() {
        let bh = 2;
        let t = 5;
        let d = 4;
        let q = rand_vec(bh * t * d, 11, 0.8);
        let k = rand_vec(bh * t * d, 22, 0.8);
        let v = rand_vec(bh * t * d, 33, 0.8);
        // Include beta values across identity (0.2), overwrite (1.0), and Householder reflection (1.85)!
        let alphas = vec![0.95, 0.72, 0.88, 0.65, 0.99, 0.91, 0.55, 0.84, 0.97, 0.79];
        let betas = vec![0.20, 1.00, 1.85, 0.55, 1.65, 1.92, 0.10, 1.40, 0.80, 1.75];
        let dout = rand_vec(bh * t * d, 44, 0.7);

        let (_out, grads) =
            gated_delta_scan_bwd_cpu(&q, &k, &v, &alphas, &betas, &dout, bh, t, d).unwrap();
        let loss_fn = |q: &[f32], k: &[f32], v: &[f32], a: &[f32], b: &[f32]| -> f32 {
            let o = gated_delta_scan_fwd_cpu(q, k, v, a, b, bh, t, d).unwrap();
            o.iter().zip(dout.iter()).map(|(x, y)| x * y).sum()
        };

        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        for idx in 0..q.len() {
            let mut qp = q.clone(); qp[idx] += eps;
            let mut qm = q.clone(); qm[idx] -= eps;
            max_err = max_err.max(((loss_fn(&qp, &k, &v, &alphas, &betas) - loss_fn(&qm, &k, &v, &alphas, &betas)) / (2.0 * eps) - grads.dq[idx]).abs());

            let mut kp = k.clone(); kp[idx] += eps;
            let mut km = k.clone(); km[idx] -= eps;
            max_err = max_err.max(((loss_fn(&q, &kp, &v, &alphas, &betas) - loss_fn(&q, &km, &v, &alphas, &betas)) / (2.0 * eps) - grads.dk[idx]).abs());

            let mut vp = v.clone(); vp[idx] += eps;
            let mut vm = v.clone(); vm[idx] -= eps;
            max_err = max_err.max(((loss_fn(&q, &k, &vp, &alphas, &betas) - loss_fn(&q, &k, &vm, &alphas, &betas)) / (2.0 * eps) - grads.dv[idx]).abs());
        }
        for idx in 0..alphas.len() {
            let mut ap = alphas.clone(); ap[idx] += eps;
            let mut am = alphas.clone(); am[idx] -= eps;
            max_err = max_err.max(((loss_fn(&q, &k, &v, &ap, &betas) - loss_fn(&q, &k, &v, &am, &betas)) / (2.0 * eps) - grads.dalphas[idx]).abs());

            let mut bp = betas.clone(); bp[idx] += eps;
            let mut bm = betas.clone(); bm[idx] -= eps;
            max_err = max_err.max(((loss_fn(&q, &k, &v, &alphas, &bp) - loss_fn(&q, &k, &v, &alphas, &bm)) / (2.0 * eps) - grads.dbetas[idx]).abs());
        }
        assert!(max_err < 3e-3, "finite-difference max error too high: {max_err}");
    }

    #[test]
    fn householder_beta2_solves_parity_where_positive_deltanet_fails() {
        let mut std_delta = HouseholderStateTracker::new(4, 1.0, 123);
        let mut householder = HouseholderStateTracker::new(4, 2.0, 123);

        std_delta.train_parity(16, 1200, 16, 0.10, 1000).unwrap();
        householder.train_parity(16, 1200, 16, 0.10, 1000).unwrap();

        let std_16 = std_delta.eval_parity_acc(16, 256, 9000).unwrap();
        let std_64 = std_delta.eval_parity_acc(64, 256, 9500).unwrap();
        let hh_16 = householder.eval_parity_acc(16, 256, 9000).unwrap();
        let hh_64 = householder.eval_parity_acc(64, 256, 9500).unwrap();

        assert!(
            hh_16 >= 0.98 && hh_64 >= 0.98,
            "Householder beta=2 failed parity generalization: T=16:{hh_16:.3}, T=64:{hh_64:.3}, gates={:?}",
            householder.learned_bit_gates()
        );
        assert!(
            std_64 < 0.65,
            "Positive DeltaNet beta<=1 should fail long parity: T=16:{std_16:.3}, T=64:{std_64:.3}"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gated_delta_fwd_bwd_matches_cpu_exact() {
        let bh = 4;
        let t = 200; // non-multiple of chunk_size=32 to test tail chunk boundary
        let d = 32;
        let chunk_size = 32;
        let q = rand_vec(bh * t * d, 101, 0.9);
        let k = rand_vec(bh * t * d, 202, 0.9);
        let v = rand_vec(bh * t * d, 303, 0.9);
        let alphas: Vec<f32> = rand_vec(bh * t, 404, 1.0)
            .into_iter()
            .map(|x| 0.55 + 0.43 * (0.5 * (x + 1.0)))
            .collect();
        let betas: Vec<f32> = rand_vec(bh * t, 505, 1.0)
            .into_iter()
            .map(|x| 0.10 + 1.85 * (0.5 * (x + 1.0)))
            .collect();
        let dout = rand_vec(bh * t * d, 606, 0.5);

        let (cpu_out, cpu_g) =
            gated_delta_scan_bwd_cpu(&q, &k, &v, &alphas, &betas, &dout, bh, t, d).unwrap();
        let gpu = darkforest_cuda::kernels::cuda_gated_delta_fwd_bwd_host(
            &q, &k, &v, &alphas, &betas, &dout, bh, t, d, chunk_size,
        )
        .expect("CUDA gated_delta_fwd_bwd failed");

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let e_out = max_diff(&cpu_out, &gpu.out);
        let e_dq = max_diff(&cpu_g.dq, &gpu.dq);
        let e_dk = max_diff(&cpu_g.dk, &gpu.dk);
        let e_dv = max_diff(&cpu_g.dv, &gpu.dv);
        let e_da = max_diff(&cpu_g.dalphas, &gpu.dalphas);
        let e_db = max_diff(&cpu_g.dbetas, &gpu.dbetas);
        assert!(
            e_out < 1e-4 && e_dq < 1e-4 && e_dk < 1e-4 && e_dv < 1e-4 && e_da < 1e-4 && e_db < 1e-4,
            "CUDA vs CPU parity mismatch: out={e_out:.2e} dq={e_dq:.2e} dk={e_dk:.2e} dv={e_dv:.2e} da={e_da:.2e} db={e_db:.2e}"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gated_delta_wy_matches_cpu_exact() {
        for &(bh, t, d, chunk_size) in &[(4usize, 200usize, 32usize, 32usize), (4, 128, 64, 64)] {
            let q = rand_vec(bh * t * d, 111 + d as u64, 0.9);
            let k = rand_vec(bh * t * d, 222 + d as u64, 0.9);
            let v = rand_vec(bh * t * d, 333 + d as u64, 0.9);
            let alphas: Vec<f32> = rand_vec(bh * t, 444 + d as u64, 1.0)
                .into_iter()
                .map(|x| 0.70 + 0.28 * (0.5 * (x + 1.0)))
                .collect();
            let betas: Vec<f32> = rand_vec(bh * t, 555 + d as u64, 1.0)
                .into_iter()
                .map(|x| 0.10 + 1.85 * (0.5 * (x + 1.0)))
                .collect();
            let dout = rand_vec(bh * t * d, 666 + d as u64, 0.5);

            let (cpu_out, cpu_g) =
                gated_delta_scan_bwd_cpu(&q, &k, &v, &alphas, &betas, &dout, bh, t, d).unwrap();
            let wy = darkforest_cuda::kernels::cuda_gated_delta_wy_fwd_bwd_host(
                &q, &k, &v, &alphas, &betas, &dout, bh, t, d, chunk_size, false,
            )
            .expect("CUDA WY gated_delta failed");

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let e_out = max_diff(&cpu_out, &wy.out);
            let e_dq = max_diff(&cpu_g.dq, &wy.dq);
            let e_dk = max_diff(&cpu_g.dk, &wy.dk);
            let e_dv = max_diff(&cpu_g.dv, &wy.dv);
            let e_da = max_diff(&cpu_g.dalphas, &wy.dalphas);
            let e_db = max_diff(&cpu_g.dbetas, &wy.dbetas);
            assert!(
                e_out < 1e-4 && e_dq < 1e-4 && e_dk < 1e-4 && e_dv < 1e-4 && e_da < 1e-4 && e_db < 1e-4,
                "WY vs CPU mismatch (BH={bh}, T={t}, D={d}, C={chunk_size}): out={e_out:.2e} dq={e_dq:.2e} dk={e_dk:.2e} dv={e_dv:.2e} da={e_da:.2e} db={e_db:.2e}"
            );
        }
    }
}
