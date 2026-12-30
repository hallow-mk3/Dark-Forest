//! Flat-CSR Sum-Product BP, 1-hop local Min-Sum BP, reference f64 BP, and CUDA BP dispatch.

use super::*;

impl CircuitBeliefMatchingDecoder {
    /// **Zero-Allocation Flat-CSR Forward-Backward Fractional Sum-Product BP (`f32`)**.
    ///
    /// Writes final extrinsic-adjusted posterior LLRs into `ws.avg_llr`.
    /// Returns `(converged, bp_logical_flip)`.
    pub fn run_sum_product_bp_csr(
        &self,
        syndrome: &[bool],
        ws: &mut BpWorkspace,
    ) -> (bool, bool) {
        self.run_sum_product_bp_csr_with_priors(syndrome, &self.he_prior_llr_f32, ws)
    }

    /// Zero-allocation CSR BP accepting custom per-variable prior LLRs (for soft IQ readout).
    pub fn run_sum_product_bp_csr_with_priors(
        &self,
        syndrome: &[bool],
        prior_llr: &[f32],
        ws: &mut BpWorkspace,
    ) -> (bool, bool) {
        let num_vars = prior_llr.len();
        let num_checks = self.num_detectors;
        ws.c2v.fill(0.0);
        ws.post_llr.copy_from_slice(prior_llr);
        ws.avg_llr.fill(0.0);

        let gamma = self.bp_damping as f32;
        let one_minus_gamma = 1.0 - gamma;
        let p_mscale = self.msg_scale as f32;
        let d_mscale = self.dual_msg_scale as f32;
        let avg_start = self.bp_iters / 2;
        let mut avg_cnt = 0usize;

        for iter in 0..self.bp_iters {
            let forward = (iter & 1) == 0;
            for step in 0..num_checks {
                let c = if forward { step } else { num_checks - 1 - step };
                let s = self.check_ptr[c] as usize;
                let e = self.check_ptr[c + 1] as usize;
                let deg = e - s;
                if deg == 0 {
                    continue;
                }
                let syn_sign = if syndrome[c] { -1.0f32 } else { 1.0f32 };
                let mscale = if self.det_is_prim_u8[c] != 0 {
                    p_mscale
                } else {
                    d_mscale
                };

                ws.tanh_buf.clear();
                ws.pref_buf.clear();
                let mut acc = 1.0f32;
                for idx in s..e {
                    let v = self.check_vars[idx] as usize;
                    let old_c2v = ws.c2v[idx];
                    let v2c = (ws.post_llr[v] - old_c2v).clamp(-10.0, 10.0);
                    let th = fast_tanh_f32(0.5 * v2c);
                    ws.tanh_buf.push(th);
                    ws.pref_buf.push(acc);
                    acc *= th;
                }

                let mut suff = 1.0f32;
                for k in (0..deg).rev() {
                    let idx = s + k;
                    let prod = (syn_sign * ws.pref_buf[k] * suff).clamp(-0.99999, 0.99999);
                    let new_msg = (mscale * 2.0 * fast_atanh_f32(prod)).clamp(-16.0, 16.0);
                    let old_msg = ws.c2v[idx];
                    let damped = one_minus_gamma * old_msg + gamma * new_msg;
                    ws.c2v[idx] = damped;
                    let v = self.check_vars[idx] as usize;
                    ws.post_llr[v] += damped - old_msg;
                    suff *= ws.tanh_buf[k];
                }
            }

            // Early convergence check
            ws.syn_check.fill(0);
            let mut logical_flip = false;
            for v in 0..num_vars {
                if ws.post_llr[v] < 0.0 {
                    logical_flip ^= self.he_flips_u8[v] != 0;
                    let vs = self.var_ptr[v] as usize;
                    let ve = self.var_ptr[v + 1] as usize;
                    for vi in vs..ve {
                        ws.syn_check[self.var_checks[vi] as usize] ^= 1;
                    }
                }
            }
            let mut matched = true;
            for c in 0..num_checks {
                if (ws.syn_check[c] != 0) != syndrome[c] {
                    matched = false;
                    break;
                }
            }
            if matched {
                ws.syn_check.fill(0);
                ws.avg_llr.copy_from_slice(&ws.post_llr);
                return (true, logical_flip);
            }

            if iter >= avg_start {
                for v in 0..num_vars {
                    ws.avg_llr[v] += ws.post_llr[v];
                }
                avg_cnt += 1;
            }
        }

        if self.use_avg_llr && avg_cnt > 0 {
            let inv = 1.0f32 / (avg_cnt as f32);
            for v in 0..num_vars {
                ws.avg_llr[v] *= inv;
            }
        } else {
            ws.avg_llr.copy_from_slice(&ws.post_llr);
        }

        let pmw = self.prim_msg_weight as f32;
        if (pmw - 1.0).abs() > 1e-5 {
            let scale_p = 1.0 - pmw;
            for v in 0..num_vars {
                let vs = self.var_ptr[v] as usize;
                let ve = self.var_ptr[v + 1] as usize;
                let mut p_msg = 0.0f32;
                for vi in vs..ve {
                    let c = self.var_checks[vi] as usize;
                    if self.det_is_prim_u8[c] != 0 {
                        p_msg += ws.c2v[self.var_c2v_slots[vi] as usize];
                    }
                }
                ws.avg_llr[v] -= scale_p * p_msg;
            }
        }

        ws.syn_check.fill(0);
        (false, false)
    }

    /// Generation-stamped **sparse active-subgraph** CSR `f32` Sum-Product BP.
    ///
    /// Runs in `O(|active|)` time around fired detectors with zero `O(N)` clears on
    /// low-weight syndromes. Falls back cleanly to dense `run_sum_product_bp_csr_with_priors`
    /// when the active subgraph covers `>= 40%` of detectors.
    /// Returns `(converged, logical_flip, used_sparse)`.
    pub fn run_sum_product_bp_csr_sparse(
        &self,
        syndrome: &[bool],
        prior_llr: &[f32],
        ws: &mut BpWorkspace,
    ) -> (bool, bool, bool) {
        let num_checks = self.num_detectors;
        ws.gen = ws.gen.wrapping_add(1);
        if ws.gen == 0 {
            ws.active_check_gen.fill(0);
            ws.active_var_gen.fill(0);
            ws.gen = 1;
        }
        let g = ws.gen;
        ws.active_checks.clear();
        ws.active_vars.clear();
        ws.ext_touched_checks.clear();

        // Seed from fired checks
        for (c, &fired) in syndrome.iter().enumerate().take(num_checks) {
            if fired {
                ws.active_check_gen[c] = g;
                ws.active_checks.push(c);
            }
        }
        if ws.active_checks.is_empty() {
            return (true, false, true);
        }

        // Hop 1: vars incident to fired checks
        let seed_len = ws.active_checks.len();
        for i in 0..seed_len {
            let c = ws.active_checks[i];
            let s = self.check_ptr[c] as usize;
            let e = self.check_ptr[c + 1] as usize;
            for idx in s..e {
                let v = self.check_vars[idx] as usize;
                if ws.active_var_gen[v] != g {
                    ws.active_var_gen[v] = g;
                    ws.active_vars.push(v);
                }
            }
        }
        // Hop 2: neighbor checks incident to Hop-1 vars
        let hop1_vars = ws.active_vars.len();
        for i in 0..hop1_vars {
            let v = ws.active_vars[i];
            let vs = self.var_ptr[v] as usize;
            let ve = self.var_ptr[v + 1] as usize;
            for vi in vs..ve {
                let c2 = self.var_checks[vi] as usize;
                if ws.active_check_gen[c2] != g {
                    ws.active_check_gen[c2] = g;
                    ws.active_checks.push(c2);
                }
            }
        }
        // Dense syndrome fallback (>= 75% of detectors active)
        if ws.active_checks.len() * 4 >= num_checks * 3 {
            let (conv, fl) = self.run_sum_product_bp_csr_with_priors(syndrome, prior_llr, ws);
            return (conv, fl, false);
        }
        // Include all vars incident to active checks so every active check's updates stay closed
        let n_active_checks = ws.active_checks.len();
        for i in 0..n_active_checks {
            let c = ws.active_checks[i];
            let s = self.check_ptr[c] as usize;
            let e = self.check_ptr[c + 1] as usize;
            for idx in s..e {
                let v = self.check_vars[idx] as usize;
                if ws.active_var_gen[v] != g {
                    ws.active_var_gen[v] = g;
                    ws.active_vars.push(v);
                }
                ws.c2v[idx] = 0.0;
            }
        }
        ws.active_avg.clear();
        ws.active_avg.resize(ws.active_vars.len(), 0.0);
        for &v in &ws.active_vars {
            ws.post_llr[v] = prior_llr[v];
        }

        let gamma = self.bp_damping as f32;
        let one_minus_gamma = 1.0 - gamma;
        let p_mscale = self.msg_scale as f32;
        let d_mscale = self.dual_msg_scale as f32;
        let avg_start = self.bp_iters / 2;
        let mut avg_cnt = 0usize;

        for iter in 0..self.bp_iters {
            let forward = (iter & 1) == 0;
            for step in 0..n_active_checks {
                let c = if forward {
                    ws.active_checks[step]
                } else {
                    ws.active_checks[n_active_checks - 1 - step]
                };
                let s = self.check_ptr[c] as usize;
                let e = self.check_ptr[c + 1] as usize;
                let deg = e - s;
                if deg == 0 {
                    continue;
                }
                let syn_sign = if syndrome[c] { -1.0f32 } else { 1.0f32 };
                let mscale = if self.det_is_prim_u8[c] != 0 { p_mscale } else { d_mscale };

                ws.tanh_buf.clear();
                ws.pref_buf.clear();
                let mut acc = 1.0f32;
                for idx in s..e {
                    let v = self.check_vars[idx] as usize;
                    let old_c2v = ws.c2v[idx];
                    let v2c = (ws.post_llr[v] - old_c2v).clamp(-10.0, 10.0);
                    let th = fast_tanh_f32(0.5 * v2c);
                    ws.tanh_buf.push(th);
                    ws.pref_buf.push(acc);
                    acc *= th;
                }
                let mut suff = 1.0f32;
                for k in (0..deg).rev() {
                    let idx = s + k;
                    let prod = (syn_sign * ws.pref_buf[k] * suff).clamp(-0.99999, 0.99999);
                    let new_msg = (mscale * 2.0 * fast_atanh_f32(prod)).clamp(-16.0, 16.0);
                    let old_msg = ws.c2v[idx];
                    let damped = one_minus_gamma * old_msg + gamma * new_msg;
                    ws.c2v[idx] = damped;
                    let v = self.check_vars[idx] as usize;
                    ws.post_llr[v] += damped - old_msg;
                    suff *= ws.tanh_buf[k];
                }
            }

            // Exact global parity convergence check in O(|active|)
            let mut logical_flip = false;
            ws.ext_touched_checks.clear();
            for &v in &ws.active_vars {
                if ws.post_llr[v] < 0.0 {
                    logical_flip ^= self.he_flips_u8[v] != 0;
                    let vs = self.var_ptr[v] as usize;
                    let ve = self.var_ptr[v + 1] as usize;
                    for vi in vs..ve {
                        let c = self.var_checks[vi] as usize;
                        if ws.active_check_gen[c] != g && ws.syn_check[c] == 0 {
                            ws.ext_touched_checks.push(c);
                        }
                        ws.syn_check[c] ^= 1;
                    }
                }
            }
            let mut matched = true;
            for &c in &ws.active_checks {
                if (ws.syn_check[c] != 0) != syndrome[c] {
                    matched = false;
                }
                ws.syn_check[c] = 0;
            }
            for &c in &ws.ext_touched_checks {
                if ws.syn_check[c] != 0 {
                    matched = false;
                }
                ws.syn_check[c] = 0;
            }
            ws.ext_touched_checks.clear();
            if matched {
                return (true, logical_flip, true);
            }

            if iter >= avg_start {
                for (i, &v) in ws.active_vars.iter().enumerate() {
                    ws.active_avg[i] += ws.post_llr[v];
                }
                avg_cnt += 1;
            }
        }

        // Did not converge: reconstruct full avg_llr slice for MWPM fallback
        let pmw = self.prim_msg_weight as f32;
        let scale_p = 1.0 - pmw;
        ws.avg_llr.copy_from_slice(prior_llr);
        let inv = if self.use_avg_llr && avg_cnt > 0 {
            1.0f32 / (avg_cnt as f32)
        } else {
            1.0f32
        };
        for (i, &v) in ws.active_vars.iter().enumerate() {
            let mut val = if self.use_avg_llr && avg_cnt > 0 {
                ws.active_avg[i] * inv
            } else {
                ws.post_llr[v]
            };
            if (pmw - 1.0).abs() > 1e-5 {
                let vs = self.var_ptr[v] as usize;
                let ve = self.var_ptr[v + 1] as usize;
                let mut p_msg = 0.0f32;
                for vi in vs..ve {
                    let c = self.var_checks[vi] as usize;
                    if ws.active_check_gen[c] == g && self.det_is_prim_u8[c] != 0 {
                        p_msg += ws.c2v[self.var_c2v_slots[vi] as usize];
                    }
                }
                val -= scale_p * p_msg;
            }
            ws.avg_llr[v] = val;
        }
        (false, false, false)
    }

    /// **Ultra-Fast 1-Hop Local Damped Normalized Min-Sum BP (`f32`)**.
    ///
    /// Designed for `Realtime` mode at large code distances (`d = 7..21`, up to 9,240+
    /// detectors):
    /// - Touches ONLY hyperedges incident to at least one fired detector (1-hop, ZERO
    ///   2-hop explosion and ZERO dense fallback).
    /// - Pure `abs`/`min`/`add` normalized min-sum updates (ZERO `tanh`/`atanh`/`ln`).
    /// - Exact global parity check over `active_vars`.
    ///
    /// Returns `(converged, logical_flip)`.
    pub fn run_local_min_sum_bp_csr(
        &self,
        syndrome: &[bool],
        fired_checks: &[usize],
        max_iters: usize,
        ws: &mut BpWorkspace,
    ) -> (bool, bool) {
        if fired_checks.is_empty() {
            return (true, false);
        }
        ws.gen = ws.gen.wrapping_add(1);
        if ws.gen == 0 {
            ws.active_check_gen.fill(0);
            ws.active_var_gen.fill(0);
            ws.gen = 1;
        }
        let g = ws.gen;
        ws.active_checks.clear();
        ws.active_vars.clear();
        ws.ext_touched_checks.clear();

        for &c in fired_checks {
            ws.active_check_gen[c] = g;
            ws.active_checks.push(c);
        }
        // 1-hop: ONLY hyperedges incident to fired checks
        for &c in fired_checks {
            let s = self.check_ptr[c] as usize;
            let e = self.check_ptr[c + 1] as usize;
            for idx in s..e {
                let v = self.check_vars[idx] as usize;
                if ws.active_var_gen[v] != g {
                    ws.active_var_gen[v] = g;
                    ws.active_vars.push(v);
                    ws.post_llr[v] = self.he_prior_llr_f32[v];
                }
                ws.c2v[idx] = 0.0;
            }
        }
        let n_active_checks = ws.active_checks.len();
        let damp = 0.7f32;
        let one_m_damp = 1.0 - damp;
        let scale = 0.85f32;

        for _iter in 0..max_iters {
            for &c in &ws.active_checks {
                let s = self.check_ptr[c] as usize;
                let e = self.check_ptr[c + 1] as usize;
                if e <= s {
                    continue;
                }
                let syn_sign = if syndrome[c] { -1.0f32 } else { 1.0f32 };
                let mut total_sign = syn_sign;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut argmin1 = s;

                for idx in s..e {
                    let v = self.check_vars[idx] as usize;
                    let v2c = ws.post_llr[v] - ws.c2v[idx];
                    if v2c < 0.0 {
                        total_sign = -total_sign;
                    }
                    let am = v2c.abs();
                    if am < min1 {
                        min2 = min1;
                        min1 = am;
                        argmin1 = idx;
                    } else if am < min2 {
                        min2 = am;
                    }
                }
                for idx in s..e {
                    let v = self.check_vars[idx] as usize;
                    let v2c = ws.post_llr[v] - ws.c2v[idx];
                    let sg = if v2c < 0.0 { -total_sign } else { total_sign };
                    let mag = if idx == argmin1 { min2 } else { min1 };
                    let raw = (sg * scale * mag).clamp(-15.0, 15.0);
                    let old_c2v = ws.c2v[idx];
                    let new_c2v = damp * raw + one_m_damp * old_c2v;
                    ws.c2v[idx] = new_c2v;
                    ws.post_llr[v] = (ws.post_llr[v] + (new_c2v - old_c2v)).clamp(-20.0, 20.0);
                }
            }

            // Exact global parity check across ALL checks touched by active_vars
            let mut logical_flip = false;
            ws.ext_touched_checks.clear();
            for &v in &ws.active_vars {
                if ws.post_llr[v] < 0.0 {
                    logical_flip ^= self.he_flips_u8[v] != 0;
                    let vs = self.var_ptr[v] as usize;
                    let ve = self.var_ptr[v + 1] as usize;
                    for vi in vs..ve {
                        let c = self.var_checks[vi] as usize;
                        if ws.active_check_gen[c] != g && ws.syn_check[c] == 0 {
                            ws.ext_touched_checks.push(c);
                        }
                        ws.syn_check[c] ^= 1;
                    }
                }
            }
            let mut matched = true;
            for i in 0..n_active_checks {
                let c = ws.active_checks[i];
                if (ws.syn_check[c] != 0) != syndrome[c] {
                    matched = false;
                }
                ws.syn_check[c] = 0;
            }
            for &c in &ws.ext_touched_checks {
                if ws.syn_check[c] != 0 {
                    matched = false;
                }
                ws.syn_check[c] = 0;
            }
            ws.ext_touched_checks.clear();
            if matched {
                return (true, logical_flip);
            }
        }
        (false, false)
    }

    /// Reference `f64` Forward-Backward Serial Damped Fractional Sum-Product BP.
    pub fn run_sum_product_bp(&self, syndrome: &[bool]) -> (bool, bool, Vec<f64>) {
        let num_vars = self.he_probs.len();
        let num_checks = self.num_detectors;

        let mut c2v: Vec<Vec<f64>> = self
            .check_adj
            .iter()
            .map(|adj| vec![0.0f64; adj.len()])
            .collect();
        let mut post_llr: Vec<f64> = self.he_prior_llr.clone();
        let mut avg_llr: Vec<f64> = vec![0.0; num_vars];
        let mut avg_cnt = 0usize;

        let gamma = self.bp_damping;
        let mscale = self.msg_scale;
        let avg_start = self.bp_iters / 2;

        let mut tanh_buf: Vec<f64> = Vec::with_capacity(32);
        let mut pref: Vec<f64> = Vec::with_capacity(32);
        let mut syn_check: Vec<bool> = vec![false; num_checks];

        for iter in 0..self.bp_iters {
            let forward = (iter & 1) == 0;
            for step in 0..num_checks {
                let c = if forward { step } else { num_checks - 1 - step };
                let adj = &self.check_adj[c];
                let deg = adj.len();
                if deg == 0 {
                    continue;
                }
                let syn_sign = if syndrome[c] { -1.0 } else { 1.0 };
                let mscale_c = if self.det_is_prim_u8[c] != 0 {
                    mscale
                } else {
                    self.dual_msg_scale
                };

                tanh_buf.clear();
                pref.clear();
                let mut acc = 1.0f64;
                for (slot, &(v, _)) in adj.iter().enumerate() {
                    let old_c2v = c2v[c][slot];
                    let v2c = (post_llr[v] - old_c2v).clamp(-24.0, 24.0);
                    let th = (0.5 * v2c).tanh();
                    tanh_buf.push(th);
                    pref.push(acc);
                    acc *= th;
                }

                let mut suff = 1.0f64;
                for slot in (0..deg).rev() {
                    let prod = (syn_sign * pref[slot] * suff).clamp(-0.9999995, 0.9999995);
                    let new_msg = (mscale_c * 2.0 * prod.atanh()).clamp(-24.0, 24.0);
                    let old_msg = c2v[c][slot];
                    let damped = (1.0 - gamma) * old_msg + gamma * new_msg;
                    c2v[c][slot] = damped;
                    let v = adj[slot].0;
                    post_llr[v] += damped - old_msg;
                    suff *= tanh_buf[slot];
                }
            }

            syn_check.fill(false);
            let mut logical_flip = false;
            for v in 0..num_vars {
                if post_llr[v] < 0.0 {
                    logical_flip ^= self.he_flips[v];
                    for &(c, _) in &self.var_adj[v] {
                        syn_check[c] ^= true;
                    }
                }
            }
            if syn_check == syndrome {
                return (true, logical_flip, post_llr);
            }

            if iter >= avg_start {
                for v in 0..num_vars {
                    avg_llr[v] += post_llr[v];
                }
                avg_cnt += 1;
            }
        }

        if self.use_avg_llr && avg_cnt > 0 {
            let inv = 1.0 / (avg_cnt as f64);
            for v in 0..num_vars {
                avg_llr[v] *= inv;
            }
            if (self.prim_msg_weight - 1.0).abs() > 1e-6 {
                let scale_p = 1.0 - self.prim_msg_weight;
                for v in 0..num_vars {
                    let mut p_msg = 0.0f64;
                    for &(c, slot) in &self.var_adj[v] {
                        if self.det_to_prim[c] != usize::MAX {
                            p_msg += c2v[c][slot];
                        }
                    }
                    avg_llr[v] -= scale_p * p_msg;
                }
            }
            (false, false, avg_llr)
        } else {
            (false, false, post_llr)
        }
    }

    /// Create a persistent GPU-resident `CudaQecContext` (zero per-batch `cudaMalloc`/`cudaFree`).
    #[cfg(feature = "cuda")]
    pub fn create_cuda_context(
        &self,
        max_batch: usize,
    ) -> Result<darkforest_cuda::kernels::CudaQecContext> {
        darkforest_cuda::kernels::CudaQecContext::new(
            &self.check_ptr,
            &self.check_vars,
            &self.var_ptr,
            &self.var_checks,
            &self.var_c2v_slots,
            &self.he_prior_llr_f32,
            &self.det_is_prim_u8,
            max_batch,
            self.num_detectors,
            self.he_probs.len(),
        )
    }

    /// **GPU-Accelerated Batched Sum-Product BP (`darkforest-cuda/kernels/qec_bp.cu`)**
    /// followed by parallel CPU bounded Free-Energy MWPM on the GPU-computed posteriors.
    #[cfg(feature = "cuda")]
    pub fn decode_batch_b8_cuda(
        &self,
        det_bytes: &[u8],
        n_shots: usize,
        mode: DecodeMode,
    ) -> Result<(Vec<bool>, QecTelemetry)> {
        let bps = (self.num_detectors + 7) / 8;
        if det_bytes.len() < n_shots * bps {
            bail!(
                "detection_events buffer too small: got {} bytes, need {} for {} shots",
                det_bytes.len(),
                n_shots * bps,
                n_shots
            );
        }
        if n_shots == 0 {
            return Ok((Vec::new(), QecTelemetry::default()));
        }
        let num_det = self.num_detectors;
        let num_vars = self.he_probs.len();
        let mut syns_u8 = vec![0u8; n_shots * num_det];
        for s in 0..n_shots {
            let sb = &det_bytes[s * bps..(s + 1) * bps];
            for d in 0..num_det {
                if get_b8_bit(sb, d) {
                    syns_u8[s * num_det + d] = 1;
                }
            }
        }

        let t_wall = Instant::now();
        let post_all = darkforest_cuda::kernels::cuda_qec_bp_batch(
            &self.check_ptr,
            &self.check_vars,
            &self.var_ptr,
            &self.var_checks,
            &self.var_c2v_slots,
            &self.he_prior_llr_f32,
            &self.det_is_prim_u8,
            &syns_u8,
            n_shots,
            num_det,
            num_vars,
            self.bp_iters,
            self.bp_damping as f32,
            self.msg_scale as f32,
            self.prim_msg_weight as f32,
        )?;

        let (n_samples, noise_sigma) = match mode {
            DecodeMode::Realtime => (1, 0.0),
            DecodeMode::Balanced => (9, 1.0),
            DecodeMode::MaxAccuracy => (13, 1.0),
        };

        let out: Vec<(bool, f64)> = (0..n_shots)
            .into_par_iter()
            .map_init(
                || (self.make_mwpm_workspace(), vec![false; num_det]),
                |(mwpm_ws, syn_buf), s| {
                    let t0 = Instant::now();
                    let row = &syns_u8[s * num_det..(s + 1) * num_det];
                    for d in 0..num_det {
                        syn_buf[d] = row[d] != 0;
                    }
                    let post_slice = &post_all[s * num_vars..(s + 1) * num_vars];
                    let lo = self.coset_log_odds_from_post_f32(
                        syn_buf,
                        post_slice,
                        n_samples,
                        noise_sigma,
                        s as u64,
                        mwpm_ws,
                    );
                    (lo > 0.0, t0.elapsed().as_secs_f64() * 1e6)
                },
            )
            .collect();
        let wall_us = t_wall.elapsed().as_secs_f64() * 1e6;

        let mut preds = Vec::with_capacity(n_shots);
        let mut lats = Vec::with_capacity(n_shots);
        for (p, us) in out {
            preds.push(p);
            lats.push(us);
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        Ok((
            preds,
            QecTelemetry {
                shots_decoded: n_shots as u64,
                mean_us: wall_us / (n_shots as f64),
                p50_us: percentile_sorted(&lats, 0.50),
                p95_us: percentile_sorted(&lats, 0.95),
                p99_us: percentile_sorted(&lats, 0.99),
                bp_conv_rate: 0.0,
            },
        ))
    }
}
