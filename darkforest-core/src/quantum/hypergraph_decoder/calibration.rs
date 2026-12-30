//! Strictly causal zero-label calibration: moment matching, MAP-EM, CUDA BP-EM, and Walsh-Hadamard cumulants.

use super::*;

impl CircuitBeliefMatchingDecoder {
    /// **Fast Zero-Bias Syndrome-Only Empirical Correlation Moment-Matching Calibrator**
    pub fn moment_match_calibrate(
        &self,
        syndromes: &[Vec<bool>],
        prior_probs: &[f64],
        gis_iters: usize,
        prior_blend: f64,
    ) -> Vec<f64> {
        let nd = self.num_detectors;
        let n_shots = syndromes.len().max(1) as f64;
        let num_vars = self.he_probs.len();
        let num_eq = self.num_equiv;

        let mut pair_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut pair_hes: Vec<Vec<usize>> = Vec::new();
        let mut he_pairs: Vec<Vec<usize>> = vec![Vec::new(); num_vars];
        for (v, dets) in self.he_dets.iter().enumerate() {
            for i in 0..dets.len() {
                for j in (i + 1)..dets.len() {
                    let key = (dets[i].min(dets[j]), dets[i].max(dets[j]));
                    let pid = *pair_map.entry(key).or_insert_with(|| {
                        let id = pairs.len();
                        pairs.push(key);
                        pair_hes.push(Vec::new());
                        id
                    });
                    pair_hes[pid].push(v);
                    he_pairs[v].push(pid);
                }
            }
        }
        let n_pairs = pairs.len();

        let (single_cnt, pair_cnt) = syndromes
            .par_iter()
            .fold(
                || (vec![0u64; nd], vec![0u64; n_pairs]),
                |(mut sc, mut pc), syn| {
                    for d in 0..nd {
                        if syn[d] {
                            sc[d] += 1;
                        }
                    }
                    for (pid, &(a, b)) in pairs.iter().enumerate() {
                        if syn[a] && syn[b] {
                            pc[pid] += 1;
                        }
                    }
                    (sc, pc)
                },
            )
            .reduce(
                || (vec![0u64; nd], vec![0u64; n_pairs]),
                |(mut sc1, mut pc1), (sc2, pc2)| {
                    for (x, y) in sc1.iter_mut().zip(sc2.iter()) {
                        *x += *y;
                    }
                    for (x, y) in pc1.iter_mut().zip(pc2.iter()) {
                        *x += *y;
                    }
                    (sc1, pc1)
                },
            );

        let emp_fi: Vec<f64> = single_cnt.iter().map(|&c| (c as f64) / n_shots).collect();
        let emp_pij: Vec<f64> = (0..n_pairs)
            .map(|pid| {
                let (a, b) = pairs[pid];
                let fij = (pair_cnt[pid] as f64) / n_shots;
                analytical_cov_p(emp_fi[a], emp_fi[b], fij)
            })
            .collect();

        let mut p: Vec<f64> = prior_probs.to_vec();
        let mut eq_log_ratio_sum = vec![0.0f64; num_eq];
        let mut eq_weight_sum = vec![0.0f64; num_eq];
        let mut eq_p_sum = vec![0.0f64; num_eq];
        let mut eq_cnt = vec![0usize; num_eq];
        for v in 0..num_vars {
            eq_cnt[self.he_equiv[v]] += 1;
        }

        for _ in 0..gis_iters {
            let mut mod_pij = vec![0.0f64; n_pairs];
            for pid in 0..n_pairs {
                let mut prod = 1.0f64;
                for &v in &pair_hes[pid] {
                    prod *= 1.0 - 2.0 * p[v];
                }
                mod_pij[pid] = (0.5 * (1.0 - prod)).max(1e-7);
            }

            let mut mod_fi = vec![0.0f64; nd];
            for d in 0..nd {
                let mut prod = 1.0f64;
                for &(v, _) in &self.check_adj[d] {
                    prod *= 1.0 - 2.0 * p[v];
                }
                mod_fi[d] = (0.5 * (1.0 - prod)).max(1e-7);
            }

            eq_log_ratio_sum.fill(0.0);
            eq_weight_sum.fill(0.0);
            for v in 0..num_vars {
                let eq = self.he_equiv[v];
                let deg = self.he_dets[v].len();
                if deg == 1 {
                    let d = self.he_dets[v][0];
                    let ratio = ((emp_fi[d] + 1e-4) / (mod_fi[d] + 1e-4)).clamp(0.25, 4.0);
                    eq_log_ratio_sum[eq] += ratio.ln();
                    eq_weight_sum[eq] += 1.0;
                } else {
                    for &pid in &he_pairs[v] {
                        let resp = (p[v] / mod_pij[pid]).clamp(0.05, 1.0);
                        let target = (1.0 - prior_blend) * emp_pij[pid] + prior_blend * mod_pij[pid];
                        let ratio = ((target + 2e-5) / (mod_pij[pid] + 2e-5)).clamp(0.3, 3.0);
                        eq_log_ratio_sum[eq] += resp * ratio.ln();
                        eq_weight_sum[eq] += resp;
                    }
                }
            }

            eq_p_sum.fill(0.0);
            for v in 0..num_vars {
                eq_p_sum[self.he_equiv[v]] += p[v];
            }
            let mut eq_new_p = vec![0.0f64; num_eq];
            for eq in 0..num_eq {
                if eq_cnt[eq] == 0 {
                    continue;
                }
                let mean_p = eq_p_sum[eq] / (eq_cnt[eq] as f64);
                let step = if eq_weight_sum[eq] > 0.0 {
                    (0.5 * eq_log_ratio_sum[eq] / eq_weight_sum[eq]).clamp(-0.6, 0.6)
                } else {
                    0.0
                };
                eq_new_p[eq] = (mean_p * step.exp()).clamp(1e-6, 0.35);
            }
            for v in 0..num_vars {
                p[v] = eq_new_p[self.he_equiv[v]];
            }
        }
        p
    }

    /// Perform one strictly causal **Syndrome-Only MAP-EM** step on raw `.b8` syndromes.
    ///
    /// **CRITICAL**: Forces `prim_msg_weight = 1.0` during the E-step so `post_llr`
    /// represents true joint X+Z posterior marginals `q_v = 1 / (1 + exp(post_llr[v]))`.
    pub fn em_calibrate_step(
        &self,
        syndromes: &[Vec<bool>],
        prior_probs: &[f64],
        prior_strength: f64,
    ) -> Vec<f64> {
        let num_vars = self.he_probs.len();
        let num_eq = self.num_equiv;
        let n_shots = syndromes.len().max(1) as f64;
        let mut e_dec = self.clone();
        e_dec.prim_msg_weight = 1.0;

        let eq_post_sum: Vec<f64> = syndromes
            .par_iter()
            .fold(
                || vec![0.0f64; num_eq],
                |mut acc, syn| {
                    let (_, _, post_llr) = e_dec.run_sum_product_bp(syn);
                    for v in 0..num_vars {
                        let q = 1.0 / (1.0 + post_llr[v].clamp(-24.0, 24.0).exp());
                        acc[self.he_equiv[v]] += q;
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0f64; num_eq],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );

        let mut eq_cnt = vec![0usize; num_eq];
        let mut eq_prior_sum = vec![0.0f64; num_eq];
        for v in 0..num_vars {
            let eq = self.he_equiv[v];
            eq_cnt[eq] += 1;
            eq_prior_sum[eq] += prior_probs[v];
        }

        let mut eq_new_p = vec![0.0f64; num_eq];
        for eq in 0..num_eq {
            if eq_cnt[eq] == 0 {
                continue;
            }
            let p0 = eq_prior_sum[eq] / (eq_cnt[eq] as f64);
            let denom = n_shots * (eq_cnt[eq] as f64) + prior_strength;
            let num = eq_post_sum[eq] + prior_strength * p0;
            eq_new_p[eq] = (num / denom).clamp(1e-6, 0.35);
        }

        (0..num_vars).map(|v| eq_new_p[self.he_equiv[v]]).collect()
    }

    /// **GPU-Accelerated Strictly Causal Syndrome-Only BP-EM Step** (`prim_msg_weight = 1.0`).
    ///
    /// Runs the E-step in chunks of `batch = 1024` on a persistent `CudaQecContext` using
    /// true joint X+Z posterior marginals (`prim_msg_weight = 1.0`) and updates each
    /// equivalence class with Dirichlet MAP regularization `prior_strength`.
    #[cfg(feature = "cuda")]
    pub fn cuda_em_calibrate_step(
        &self,
        det_bytes: &[u8],
        n_shots: usize,
        prior_probs: &[f64],
        prior_strength: f64,
        e_msg_scale: f32,
        ctx: &mut darkforest_cuda::kernels::CudaQecContext,
    ) -> Result<Vec<f64>> {
        let num_det = self.num_detectors;
        let num_vars = self.he_probs.len();
        let num_eq = self.num_equiv;
        let bps = (num_det + 7) / 8;
        if det_bytes.len() < n_shots * bps {
            bail!(
                "cuda_em_calibrate_step buffer too small: got {} bytes, need {}",
                det_bytes.len(),
                n_shots * bps
            );
        }
        ctx.update_priors(&self.he_prior_llr_f32)?;

        let chunk = ctx.max_batch.min(1024).max(1);
        let mut syns_u8 = vec![0u8; chunk * num_det];
        let mut out_llrs = vec![0.0f32; chunk * num_vars];
        let mut eq_post_sum = vec![0.0f64; num_eq];

        let mut offset = 0usize;
        while offset < n_shots {
            let bsz = (n_shots - offset).min(chunk);
            for s in 0..bsz {
                let sb = &det_bytes[(offset + s) * bps..(offset + s + 1) * bps];
                let dst = &mut syns_u8[s * num_det..(s + 1) * num_det];
                for d in 0..num_det {
                    dst[d] = if get_b8_bit(sb, d) { 1 } else { 0 };
                }
            }
            ctx.run_batch(
                &syns_u8[..bsz * num_det],
                &mut out_llrs[..bsz * num_vars],
                bsz,
                12,
                0.65,
                e_msg_scale,
                1.0, // TRUE joint X+Z posterior marginals!
            )?;
            let partial = (0..bsz)
                .into_par_iter()
                .fold(
                    || vec![0.0f64; num_eq],
                    |mut acc, s| {
                        let row = &out_llrs[s * num_vars..(s + 1) * num_vars];
                        for v in 0..num_vars {
                            let q = 1.0f64 / (1.0 + (row[v].clamp(-20.0, 20.0) as f64).exp());
                            acc[self.he_equiv[v]] += q;
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; num_eq],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
            for eq in 0..num_eq {
                eq_post_sum[eq] += partial[eq];
            }
            offset += bsz;
        }

        let mut eq_cnt = vec![0usize; num_eq];
        let mut eq_prior_sum = vec![0.0f64; num_eq];
        for v in 0..num_vars {
            let eq = self.he_equiv[v];
            eq_cnt[eq] += 1;
            eq_prior_sum[eq] += prior_probs[v];
        }

        let n_f = n_shots.max(1) as f64;
        let mut eq_new_p = vec![0.0f64; num_eq];
        for eq in 0..num_eq {
            if eq_cnt[eq] == 0 {
                continue;
            }
            let p0 = eq_prior_sum[eq] / (eq_cnt[eq] as f64);
            let denom = n_f * (eq_cnt[eq] as f64) + prior_strength;
            let num = eq_post_sum[eq] + prior_strength * p0;
            eq_new_p[eq] = (num / denom).clamp(1e-6, 0.35);
        }

        Ok((0..num_vars).map(|v| eq_new_p[self.he_equiv[v]]).collect())
    }

    /// **Exact Analytical F_2 Walsh-Hadamard 3-Body & 4-Body Syndrome Cumulant Estimator**
    ///
    /// Recovers exact probabilities of degree-3 and degree-4 Pauli-Y / hook hyperedges
    /// via Möbius inversion over the Boolean subset lattice of parity expectations
    /// `z_A = E[(-1)^(sum_{i in A} s_i)]`, cancelling ALL lower-order (degree-1, 2, ...)
    /// noise mechanisms identically without iterative optimization or logical labels.
    ///
    /// - Degree-4: `R_4^{-1}(a,b,c,d) = (prod_{|A|=3} z_A)(prod_{|A|=1} z_A) / (z_{abcd} prod_{|A|=2} z_A) = prod_{e' >= T} (1 - 2p_{e'})^8`
    /// - Degree-3: `R_3(a,b,c) = z_{abc} z_a z_b z_c / (z_{ab} z_{ac} z_{bc}) = prod_{e' >= T} (1 - 2p_{e'})^4`
    ///
    /// Degree-4 hyperedges are inverted first and divided out from any nested degree-3 subsets.
    pub fn exact_walsh_cumulant_hyperedge_probs(
        &self,
        syndromes: &[Vec<bool>],
    ) -> Vec<Option<f64>> {
        let n_shots = syndromes.len();
        if n_shots == 0 {
            return vec![None; self.he_dets.len()];
        }
        let inv_n = 1.0 / (n_shots as f64);
        let expect_parity = |subset: &[usize]| -> f64 {
            let mut sum = 0i64;
            for syn in syndromes {
                let mut par = false;
                for &d in subset {
                    par ^= syn[d];
                }
                sum += if par { -1 } else { 1 };
            }
            (sum as f64) * inv_n
        };
        self.exact_walsh_cumulant_with_oracle(expect_parity)
    }

    /// Exact Walsh-Hadamard cumulant inversion from a complete syndrome distribution table
    /// (length `1 << num_detectors`, used for analytical zero-variance verification).
    #[cfg(test)]
    pub(crate) fn exact_walsh_cumulant_from_distribution(&self, probs: &[f64]) -> Vec<Option<f64>> {
        let expect_parity = |subset: &[usize]| -> f64 {
            let mut mask = 0usize;
            for &d in subset {
                mask |= 1usize << d;
            }
            let mut z = 0.0f64;
            for (state, &p) in probs.iter().enumerate() {
                if ((state & mask).count_ones() & 1) == 0 {
                    z += p;
                } else {
                    z -= p;
                }
            }
            z
        };
        self.exact_walsh_cumulant_with_oracle(expect_parity)
    }

    fn exact_walsh_cumulant_with_oracle<F>(&self, expect_parity: F) -> Vec<Option<f64>>
    where
        F: Fn(&[usize]) -> f64,
    {
        let nv = self.he_dets.len();
        let mut out: Vec<Option<f64>> = vec![None; nv];
        let mut cache: HashMap<Vec<usize>, f64> = HashMap::new();
        let get_z = |subset: &[usize], c: &mut HashMap<Vec<usize>, f64>| -> f64 {
            if let Some(&v) = c.get(subset) {
                return v;
            }
            let v = expect_parity(subset);
            c.insert(subset.to_vec(), v);
            v
        };

        // Pass 1: invert all degree-4 hyperedges first and record log(1 - 2p)
        let mut deg4_lambdas: Vec<(Vec<usize>, f64)> = Vec::new();
        for (v, dets) in self.he_dets.iter().enumerate() {
            if dets.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [dets[0], dets[1], dets[2], dets[3]];
            let z1 = get_z(&[a], &mut cache)
                * get_z(&[b], &mut cache)
                * get_z(&[c], &mut cache)
                * get_z(&[d], &mut cache);
            let z2 = get_z(&[a, b], &mut cache)
                * get_z(&[a, c], &mut cache)
                * get_z(&[a, d], &mut cache)
                * get_z(&[b, c], &mut cache)
                * get_z(&[b, d], &mut cache)
                * get_z(&[c, d], &mut cache);
            let z3 = get_z(&[a, b, c], &mut cache)
                * get_z(&[a, b, d], &mut cache)
                * get_z(&[a, c, d], &mut cache)
                * get_z(&[b, c, d], &mut cache);
            let z4 = get_z(&[a, b, c, d], &mut cache);
            let denom = z4 * z2;
            if denom.abs() < 1e-12 {
                continue;
            }
            let r4_inv = (z3 * z1) / denom;
            if r4_inv > 1e-12 && r4_inv.is_finite() {
                let lam = (r4_inv.ln() / 8.0).min(0.0);
                let p = (0.5 * (1.0 - lam.exp())).clamp(0.0, 0.45);
                out[v] = Some(p);
                deg4_lambdas.push((dets.clone(), lam));
            }
        }

        // Pass 2: invert all degree-3 hyperedges, subtracting any enclosing degree-4 hyperedges
        for (v, dets) in self.he_dets.iter().enumerate() {
            if dets.len() != 3 {
                continue;
            }
            let [a, b, c] = [dets[0], dets[1], dets[2]];
            let z1 = get_z(&[a], &mut cache) * get_z(&[b], &mut cache) * get_z(&[c], &mut cache);
            let z2 = get_z(&[a, b], &mut cache)
                * get_z(&[a, c], &mut cache)
                * get_z(&[b, c], &mut cache);
            let z3 = get_z(&[a, b, c], &mut cache);
            if z2.abs() < 1e-12 {
                continue;
            }
            let r3 = (z3 * z1) / z2;
            if r3 > 1e-12 && r3.is_finite() {
                let mut lam = r3.ln() / 4.0;
                for (d4, lam4) in &deg4_lambdas {
                    if dets.iter().all(|x| d4.contains(x)) {
                        lam -= *lam4;
                    }
                }
                let p = (0.5 * (1.0 - lam.min(0.0).exp())).clamp(0.0, 0.45);
                out[v] = Some(p);
            }
        }

        out
    }

    /// Fast Rayon-parallel **equivalence-class-pooled** 3-body and 4-body `F_2` Walsh-Hadamard
    /// cumulant initializer (zero logical labels, ~25x lower variance than per-hyperedge).
    ///
    /// Pools parity expectations `E[(-1)^(sum_{i in A} s_i)]` across all hyperedges sharing
    /// each `equiv_id` (degree 3 or 4) and blends the Möbius-inverted probabilities into
    /// `probs` with weight `blend` (`0.0..=1.0`).
    pub fn apply_walsh_cumulant_equiv_init(
        &self,
        syndromes: &[Vec<bool>],
        probs: &mut [f64],
        blend: f64,
    ) {
        if syndromes.is_empty() || blend <= 0.0 || probs.len() != self.he_dets.len() {
            return;
        }
        // Group deg-3 and deg-4 hyperedges by equiv_id
        let mut eq_deg4: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut eq_deg3: HashMap<usize, Vec<usize>> = HashMap::new();
        for (v, dets) in self.he_dets.iter().enumerate() {
            let eq = self.he_equiv[v];
            if dets.len() == 4 {
                eq_deg4.entry(eq).or_default().push(v);
            } else if dets.len() == 3 {
                eq_deg3.entry(eq).or_default().push(v);
            }
        }
        if eq_deg4.is_empty() && eq_deg3.is_empty() {
            return;
        }

        // Precompute exact single-detector expectations z_d = 1 - 2 * P(s_d = 1)
        let n_shots = syndromes.len();
        let nd = self.num_detectors;
        let single_cnt: Vec<u64> = syndromes
            .par_iter()
            .fold(
                || vec![0u64; nd],
                |mut acc, syn| {
                    for d in 0..nd {
                        if syn[d] {
                            acc[d] += 1;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0u64; nd],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
        let inv_n = 1.0 / (n_shots as f64);
        let z_single: Vec<f64> = single_cnt.iter().map(|&c| 1.0 - 2.0 * (c as f64) * inv_n).collect();

        // Subsample up to 4000 shots for ultra-fast O(1ms) cumulant estimation on large windows
        let stride = (n_shots / 4000).max(1);
        let eval_syns: Vec<&Vec<bool>> = syndromes.iter().step_by(stride).collect();
        let inv_e = 1.0 / (eval_syns.len().max(1) as f64);

        let expect_par = |a: usize, b: usize, c_opt: Option<usize>, d_opt: Option<usize>| -> f64 {
            let mut sum = 0i64;
            for syn in &eval_syns {
                let mut p = syn[a] ^ syn[b];
                if let Some(c) = c_opt {
                    p ^= syn[c];
                }
                if let Some(d) = d_opt {
                    p ^= syn[d];
                }
                sum += if p { -1 } else { 1 };
            }
            (sum as f64) * inv_e
        };

        // Pass 1: pooled degree-4 equivalence classes
        let deg4_groups: Vec<(usize, Vec<usize>)> = eq_deg4.into_iter().collect();
        let deg4_res: Vec<(usize, Vec<usize>, f64)> = deg4_groups
            .into_par_iter()
            .filter_map(|(eq, hes)| {
                let mut p_sum = 0.0f64;
                let mut cnt = 0usize;
                for &v in &hes {
                    let [a, b, c, d] = [
                        self.he_dets[v][0],
                        self.he_dets[v][1],
                        self.he_dets[v][2],
                        self.he_dets[v][3],
                    ];
                    let z1 = z_single[a] * z_single[b] * z_single[c] * z_single[d];
                    let z2 = expect_par(a, b, None, None)
                        * expect_par(a, c, None, None)
                        * expect_par(a, d, None, None)
                        * expect_par(b, c, None, None)
                        * expect_par(b, d, None, None)
                        * expect_par(c, d, None, None);
                    let z3 = expect_par(a, b, Some(c), None)
                        * expect_par(a, b, Some(d), None)
                        * expect_par(a, c, Some(d), None)
                        * expect_par(b, c, Some(d), None);
                    let z4 = expect_par(a, b, Some(c), Some(d));
                    let denom = z4 * z2;
                    if denom.abs() > 1e-10 {
                        let r4_inv = (z3 * z1) / denom;
                        if r4_inv > 1e-8 && r4_inv.is_finite() {
                            let lam = (r4_inv.ln() / 8.0).clamp(-0.5, 0.0);
                            p_sum += (0.5 * (1.0 - lam.exp())).clamp(1e-5, 0.20);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    Some((eq, hes, p_sum / (cnt as f64)))
                } else {
                    None
                }
            })
            .collect();
        for (_eq, hes, p_est) in &deg4_res {
            for &v in hes {
                probs[v] = ((1.0 - blend) * probs[v] + blend * *p_est).clamp(1e-6, 0.35);
            }
        }

        // Pass 2: pooled degree-3 equivalence classes
        let deg3_groups: Vec<(usize, Vec<usize>)> = eq_deg3.into_iter().collect();
        let deg3_res: Vec<(Vec<usize>, f64)> = deg3_groups
            .into_par_iter()
            .filter_map(|(_eq, hes)| {
                let mut p_sum = 0.0f64;
                let mut cnt = 0usize;
                for &v in &hes {
                    let [a, b, c] = [self.he_dets[v][0], self.he_dets[v][1], self.he_dets[v][2]];
                    let z1 = z_single[a] * z_single[b] * z_single[c];
                    let z2 = expect_par(a, b, None, None)
                        * expect_par(a, c, None, None)
                        * expect_par(b, c, None, None);
                    let z3 = expect_par(a, b, Some(c), None);
                    if z2.abs() > 1e-10 {
                        let r3 = (z3 * z1) / z2;
                        if r3 > 1e-8 && r3.is_finite() {
                            let lam = (r3.ln() / 4.0).clamp(-0.5, 0.0);
                            p_sum += (0.5 * (1.0 - lam.exp())).clamp(1e-5, 0.20);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    Some((hes, p_sum / (cnt as f64)))
                } else {
                    None
                }
            })
            .collect();
        for (hes, p_est) in &deg3_res {
            for &v in hes {
                probs[v] = ((1.0 - blend) * probs[v] + blend * *p_est).clamp(1e-6, 0.35);
            }
        }
    }
}
