//! Primary/dual graph projection, Free-Energy Dijkstra, Joint X+Z rescoring, and batch decode.

use super::*;

impl CircuitBeliefMatchingDecoder {
    /// Project `f32` BP posterior LLRs onto primary graph weights & residual defect list.
    pub(crate) fn project_post_llr_f32(
        &self,
        syndrome: &[bool],
        post_llr: &[f32],
        ws: &mut MwpmWorkspace,
    ) -> bool {
        let np = self.num_prim;
        ws.eff_syn.fill(0);
        for d in 0..self.num_detectors {
            let pd = self.det_to_prim[d];
            if pd != usize::MAX && syndrome[d] {
                ws.eff_syn[pd] = 1;
            }
        }
        let mut base_flip = false;
        let temp = self.posterior_temp as f32;
        for (ei, pe) in self.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f32;
            for &he_idx in &pe.hyperedge_indices {
                let llr = (post_llr[he_idx] * temp).clamp(-10.0, 10.0);
                prod_tanh *= fast_tanh_f32(0.5 * llr);
            }
            let llr_comb = 2.0 * fast_atanh_f32(prod_tanh);
            if llr_comb < 0.0 {
                ws.eff_syn[pe.u] ^= 1;
                if pe.v != BOUNDARY_NODE {
                    ws.eff_syn[pe.v] ^= 1;
                }
                base_flip ^= pe.flips_logical;
                ws.edge_w[ei] = (-llr_comb).max(1e-4);
            } else {
                ws.edge_w[ei] = llr_comb.max(1e-4);
            }
        }
        ws.defects.clear();
        for u in 0..np {
            if ws.eff_syn[u] != 0 {
                ws.defects.push(u);
            }
        }
        base_flip
    }

    /// **Exact Target-Bounded Free-Energy Dijkstra** using reusable `MwpmWorkspace`.
    /// Stops exploring each Dijkstra tree as soon as the virtual boundary and all
    /// remaining defects `j > i` are settled (100% exact, skips far spacetime rounds).
    fn compute_free_energy_apsp_ws(
        &self,
        ws: &mut MwpmWorkspace,
    ) -> (Vec<Vec<f32>>, Vec<Vec<bool>>, Vec<f32>, Vec<bool>) {
        let np = self.num_prim;
        let m = ws.defects.len();
        let mut pair_d = vec![vec![1e9f32; m]; m];
        let mut pair_fl = vec![vec![false; m]; m];
        let mut bnd_d = vec![1e9f32; m];
        let mut bnd_fl = vec![false; m];

        let b_idx = np;
        let beta = self.fe_beta as f32;
        let inv_beta = 1.0 / beta.max(1e-3);

        // Pass 1: reverse multi-source Dijkstra from `b_idx` to get exact shortest-path
        // boundary upper bounds so per-defect Free-Energy Dijkstra prunes early!
        let mut bnd_ub = vec![1e9f32; m];
        let bg = ws.next_gen();
        ws.seen_gen[b_idx] = bg;
        ws.dist[b_idx] = 0.0;
        ws.heap.clear();
        for &(nbr, ei) in &self.prim_bnd_adj {
            let u = nbr as usize;
            let w = ws.edge_w[ei as usize];
            if ws.seen_gen[u] != bg || w < ws.dist[u] {
                ws.seen_gen[u] = bg;
                ws.dist[u] = w;
                ws.heap.push(HeapItem { cost: w, node: u, flip: false });
            }
        }
        while let Some(HeapItem { cost, node, .. }) = ws.heap.pop() {
            if cost > ws.dist[node] {
                continue;
            }
            let s = self.prim_adj_ptr[node] as usize;
            let e = self.prim_adj_ptr[node + 1] as usize;
            for idx in s..e {
                let nxt = self.prim_adj_nbr[idx] as usize;
                if nxt == b_idx {
                    continue;
                }
                let ei = self.prim_adj_edge[idx] as usize;
                let nc = cost + ws.edge_w[ei];
                if ws.seen_gen[nxt] != bg || nc < ws.dist[nxt] {
                    ws.seen_gen[nxt] = bg;
                    ws.dist[nxt] = nc;
                    ws.heap.push(HeapItem { cost: nc, node: nxt, flip: false });
                }
            }
        }
        let mut top1_ub = 0.0f32;
        let mut top1_idx = 0usize;
        let mut top2_ub = 0.0f32;
        for i in 0..m {
            let d = ws.defects[i];
            let ub = if ws.seen_gen[d] == bg { ws.dist[d] } else { 1e9f32 };
            bnd_ub[i] = ub;
            if ub >= top1_ub {
                top2_ub = top1_ub;
                top1_ub = ub;
                top1_idx = i;
            } else if ub > top2_ub {
                top2_ub = ub;
            }
        }

        // Pass 2: generation-stamped Free-Energy Dijkstra pruned at `bnd_ub[i] + max_other_bnd_ub + slack`
        // (extra margin accounts for entropic lowering of free energy relative to shortest path).
        let fe_margin = 2.0 * inv_beta;
        for i in 0..m {
            let src = ws.defects[i];
            let other_max = if i == top1_idx { top2_ub } else { top1_ub };
            let limit = bnd_ub[i] + other_max + fe_margin;

            let g = ws.next_gen();
            ws.is_target[b_idx] = 1;
            let mut remaining = 1usize; // boundary
            for j in (i + 1)..m {
                let d = ws.defects[j];
                if ws.is_target[d] == 0 {
                    ws.is_target[d] = 1;
                    remaining += 1;
                }
            }

            ws.seen_gen[src] = g;
            ws.dist[src] = 0.0;
            ws.z0[src] = 0.0;
            ws.z1[src] = f32::NEG_INFINITY;
            ws.heap.clear();
            ws.heap.push(HeapItem {
                cost: 0.0,
                node: src,
                flip: false,
            });

            while let Some(HeapItem { cost, node, .. }) = ws.heap.pop() {
                if cost > limit && remaining == 0 {
                    break;
                }
                if cost > ws.dist[node] {
                    continue;
                }
                if ws.is_target[node] != 0 {
                    ws.is_target[node] = 0;
                    remaining -= 1;
                    if remaining == 0 {
                        break;
                    }
                }
                if cost > limit || node == b_idx {
                    continue;
                }
                let nz0 = ws.z0[node];
                let nz1 = ws.z1[node];
                let s = self.prim_adj_ptr[node] as usize;
                let e = self.prim_adj_ptr[node + 1] as usize;
                for idx in s..e {
                    let ei = self.prim_adj_edge[idx] as usize;
                    let nxt = self.prim_adj_nbr[idx] as usize;
                    let w = ws.edge_w[ei];
                    let nc = cost + w;
                    let unvisited = ws.seen_gen[nxt] != g;
                    let nxt_dist = if unvisited { 1e9f32 } else { ws.dist[nxt] };
                    if unvisited {
                        ws.seen_gen[nxt] = g;
                        ws.dist[nxt] = 1e9f32;
                        ws.z0[nxt] = f32::NEG_INFINITY;
                        ws.z1[nxt] = f32::NEG_INFINITY;
                    }
                    if cost < nxt_dist {
                        let wf = w * beta;
                        if self.prim_edge_flips[ei] != 0 {
                            if nz0 > f32::NEG_INFINITY {
                                ws.z1[nxt] = lse_f32(ws.z1[nxt], nz0 - wf);
                            }
                            if nz1 > f32::NEG_INFINITY {
                                ws.z0[nxt] = lse_f32(ws.z0[nxt], nz1 - wf);
                            }
                        } else {
                            if nz0 > f32::NEG_INFINITY {
                                ws.z0[nxt] = lse_f32(ws.z0[nxt], nz0 - wf);
                            }
                            if nz1 > f32::NEG_INFINITY {
                                ws.z1[nxt] = lse_f32(ws.z1[nxt], nz1 - wf);
                            }
                        }
                    }
                    if nc < nxt_dist {
                        ws.dist[nxt] = nc;
                        ws.heap.push(HeapItem {
                            cost: nc,
                            node: nxt,
                            flip: false,
                        });
                    }
                }
            }
            // Clear only the marked target flags (O(m) instead of O(|V|)!)
            ws.is_target[b_idx] = 0;
            for j in (i + 1)..m {
                ws.is_target[ws.defects[j]] = 0;
            }

            if ws.seen_gen[b_idx] == g {
                let zb = lse_f32(ws.z0[b_idx], ws.z1[b_idx]);
                bnd_d[i] = (-zb * inv_beta).max(1e-4);
                bnd_fl[i] = ws.z1[b_idx] > ws.z0[b_idx];
            } else {
                bnd_d[i] = bnd_ub[i].max(1e-4);
                bnd_fl[i] = false;
            }
            pair_d[i][i] = 0.0;
            for j in (i + 1)..m {
                let dst = ws.defects[j];
                if ws.seen_gen[dst] == g {
                    let z = lse_f32(ws.z0[dst], ws.z1[dst]);
                    let fe = (-z * inv_beta).max(1e-4);
                    let fl = ws.z1[dst] > ws.z0[dst];
                    pair_d[i][j] = fe;
                    pair_d[j][i] = fe;
                    pair_fl[i][j] = fl;
                    pair_fl[j][i] = fl;
                } else {
                    // Strictly dominated by matching both to boundary; keep exact parity on ties
                    let ub = (bnd_ub[i] + bnd_ub[j] + 10.0).max(1e-4);
                    pair_d[i][j] = ub;
                    pair_d[j][i] = ub;
                }
            }
        }
        // Ensure any pruned pair `(i, j)` carries the exact boundary-match parity `bnd_fl[i] ^ bnd_fl[j]`
        for i in 0..m {
            for j in (i + 1)..m {
                if pair_d[i][j] >= bnd_ub[i] + bnd_ub[j] + 9.0 {
                    let fl = bnd_fl[i] ^ bnd_fl[j];
                    pair_fl[i][j] = fl;
                    pair_fl[j][i] = fl;
                }
            }
        }
        (pair_d, pair_fl, bnd_d, bnd_fl)
    }

    /// Compute the minimum free-energy matching in the optimal coset `(e0, l0)` AND
    /// the best matching in the **opposite** logical coset `e1` via Lagrange parity sweep.
    pub fn compute_two_coset_energies_ws(
        &self,
        base_flip: bool,
        base_pair_d: &[Vec<f32>],
        base_pair_fl: &[Vec<bool>],
        base_bnd_d: &[f32],
        base_bnd_fl: &[bool],
    ) -> (f64, bool, f64) {
        let m = base_bnd_d.len();
        let partner0 = solve_surface_code_mwpm(base_pair_d, base_bnd_d);
        let (e0, l0) = Self::eval_matching_energy(
            &partner0,
            base_flip,
            base_pair_d,
            base_pair_fl,
            base_bnd_d,
            base_bnd_fl,
        );
        let mut e_opp = 1e9f64;
        let mut biased_pair = vec![vec![0.0f32; m]; m];
        let mut biased_bnd = vec![0.0f32; m];
        let deltas = [0.5f32, 1.5, 3.0, 6.0, 12.0];
        let flip_sign = if l0 { 1.0f32 } else { -1.0f32 };
        for &delta in &deltas {
            for i in 0..m {
                biased_bnd[i] = if base_bnd_fl[i] {
                    (base_bnd_d[i] + flip_sign * delta).max(1e-3)
                } else {
                    base_bnd_d[i]
                };
                for j in (i + 1)..m {
                    let v = if base_pair_fl[i][j] {
                        (base_pair_d[i][j] + flip_sign * delta).max(1e-3)
                    } else {
                        base_pair_d[i][j]
                    };
                    biased_pair[i][j] = v;
                    biased_pair[j][i] = v;
                }
            }
            let p_cand = solve_surface_code_mwpm(&biased_pair, &biased_bnd);
            let (e_c, l_c) = Self::eval_matching_energy(
                &p_cand,
                base_flip,
                base_pair_d,
                base_pair_fl,
                base_bnd_d,
                base_bnd_fl,
            );
            if l_c != l0 && e_c < e_opp {
                e_opp = e_c;
            }
        }
        (e0, l0, e_opp)
    }

    /// **Pearl Cutset Conditioning (Branch-and-Sum Exact Local Contraction)**.
    ///
    /// Runs fast CSR BP + exact two-coset free-energy margin `(E_0, L_0, E_1)`.
    /// On ambiguous shots (`|E_1 - E_0| < cutset_threshold`), selects the top `k = 3`
    /// most uncertain active hyperedges touching fired defects, enumerates all `2^k = 8`
    /// exact assignments (removing them from the BP graph and conditioning the syndrome),
    /// and sums exact Log-Sum-Exp coset energies `log Z(L=1) - log Z(L=0)`!
    ///
    /// Returns `(cutset_log_odds, base_log_odds, e0, e1)`.
    pub fn decode_shot_cutset_log_odds(
        &self,
        syndrome: &[bool],
        cutset_k: usize,
        cutset_threshold: f64,
        bp_ws: &mut BpWorkspace,
        mwpm_ws: &mut MwpmWorkspace,
    ) -> (f64, f64, f64, f64) {
        self.run_sum_product_bp_csr(syndrome, bp_ws);
        let base_flip = self.project_post_llr_f32(syndrome, &bp_ws.avg_llr, mwpm_ws);
        let m = mwpm_ws.defects.len();
        if m == 0 {
            let lo = if base_flip { 10.0 } else { -10.0 };
            return (lo, lo, 0.0, 10.0);
        }
        let (base_pair_d, base_pair_fl, base_bnd_d, base_bnd_fl) =
            self.compute_free_energy_apsp_ws(mwpm_ws);
        let (e0, l0, e1) = self.compute_two_coset_energies_ws(
            base_flip,
            &base_pair_d,
            &base_pair_fl,
            &base_bnd_d,
            &base_bnd_fl,
        );
        let beta = self.fe_beta;
        let signed_margin = if e1 > 1e8 {
            if l0 { 10.0 } else { -10.0 }
        } else {
            let raw = beta * (e1 - e0);
            if l0 { raw } else { -raw }
        }
        .clamp(-15.0, 15.0);

        if cutset_k == 0 || signed_margin.abs() >= cutset_threshold {
            return (signed_margin, signed_margin, e0, e1);
        }

        // Select top `k` most uncertain active hyperedges touching at least one fired detector,
        // preferring degree-3/4 cross-sector hyperedges where loopy BP is most biased.
        let k = cutset_k.min(4);
        let mut cands: Vec<(f32, usize)> = Vec::new();
        for (v, dets) in self.he_dets.iter().enumerate() {
            if dets.iter().any(|&d| syndrome[d]) {
                let absl = bp_ws.avg_llr[v].abs();
                let deg_bonus = if dets.len() >= 3 { -0.35 } else { 0.0 };
                cands.push((absl + deg_bonus, v));
            }
        }
        if cands.is_empty() {
            return (signed_margin, signed_margin, e0, e1);
        }
        cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let chosen: Vec<usize> = cands.into_iter().take(k).map(|(_, v)| v).collect();
        let kk = chosen.len();

        let lse = |a: f64, b: f64| -> f64 {
            if a == f64::NEG_INFINITY {
                return b;
            }
            if b == f64::NEG_INFINITY {
                return a;
            }
            let hi = a.max(b);
            let lo = a.min(b);
            hi + (lo - hi).exp().ln_1p()
        };

        let mut lz = [f64::NEG_INFINITY; 2];
        let mut syn_buf = syndrome.to_vec();
        let mut prior_buf = self.he_prior_llr_f32.clone();
        for &v in &chosen {
            // Clamp cutset variables out of BP (their exact binary states are enumerated!)
            prior_buf[v] = 18.0;
        }

        let n_worlds = 1usize << kk;
        for mask in 0..n_worlds {
            syn_buf.copy_from_slice(syndrome);
            let mut w_prior = 0.0f64;
            let mut branch_flip = false;
            for j in 0..kk {
                if ((mask >> j) & 1) != 0 {
                    let v = chosen[j];
                    w_prior -= self.he_prior_llr[v];
                    branch_flip ^= self.he_flips[v];
                    for &d in &self.he_dets[v] {
                        syn_buf[d] ^= true;
                    }
                }
            }
            self.run_sum_product_bp_csr_with_priors(&syn_buf, &prior_buf, bp_ws);
            let b_fl = self.project_post_llr_f32(&syn_buf, &bp_ws.avg_llr, mwpm_ws);
            if mwpm_ws.defects.is_empty() {
                let cls = (b_fl ^ branch_flip) as usize;
                lz[cls] = lse(lz[cls], w_prior);
            } else {
                let (pd, pfl, bd, bfl) = self.compute_free_energy_apsp_ws(mwpm_ws);
                let (eb, lb, eo) =
                    self.compute_two_coset_energies_ws(b_fl, &pd, &pfl, &bd, &bfl);
                let cls_b = (lb ^ branch_flip) as usize;
                lz[cls_b] = lse(lz[cls_b], w_prior - beta * eb);
                if eo < 1e8 {
                    let cls_o = (1 ^ cls_b) as usize;
                    lz[cls_o] = lse(lz[cls_o], w_prior - beta * eo);
                }
            }
        }

        let cutset_lo = if lz[0] == f64::NEG_INFINITY {
            15.0
        } else if lz[1] == f64::NEG_INFINITY {
            -15.0
        } else {
            (lz[1] - lz[0]).clamp(-15.0, 15.0)
        };
        (cutset_lo, signed_margin, e0, e1)
    }

    /// Deterministic, smooth exact two-coset signed margin `beta * (e_opp - e0)`.
    /// Uses `compute_two_coset_energies_ws` (Lagrange parity sweep) so log-odds never
    /// saturate artificially to `±10.0` on ambiguous shots.
    pub fn two_coset_margin_from_post_f32(
        &self,
        syndrome: &[bool],
        post_llr: &[f32],
        mwpm_ws: &mut MwpmWorkspace,
    ) -> f64 {
        let base_flip = self.project_post_llr_f32(syndrome, post_llr, mwpm_ws);
        if mwpm_ws.defects.is_empty() {
            return if base_flip { 15.0 } else { -15.0 };
        }
        let (base_pair_d, base_pair_fl, base_bnd_d, base_bnd_fl) =
            self.compute_free_energy_apsp_ws(mwpm_ws);
        let (e0, l0, e_opp) = self.compute_two_coset_energies_ws(
            base_flip,
            &base_pair_d,
            &base_pair_fl,
            &base_bnd_d,
            &base_bnd_fl,
        );
        if e_opp > 1e8 {
            return if l0 { 15.0 } else { -15.0 };
        }
        let raw = self.fe_beta * (e_opp - e0);
        (if l0 { raw } else { -raw }).clamp(-15.0, 15.0)
    }

    /// Target-bounded Free-Energy APSP **with shortest-path parent pointers** so any
    /// candidate primary matching can be reconstructed into its exact matched edge list.
    fn compute_free_energy_apsp_with_parents_ws(
        &self,
        ws: &mut MwpmWorkspace,
    ) -> (Vec<Vec<f32>>, Vec<Vec<bool>>, Vec<f32>, Vec<bool>, Vec<Vec<(usize, usize)>>) {
        let np = self.num_prim;
        let m = ws.defects.len();
        let mut pair_d = vec![vec![1e9f32; m]; m];
        let mut pair_fl = vec![vec![false; m]; m];
        let mut bnd_d = vec![1e9f32; m];
        let mut bnd_fl = vec![false; m];
        let mut parents: Vec<Vec<(usize, usize)>> = Vec::with_capacity(m);

        let b_idx = np;
        let beta = self.fe_beta as f32;
        let inv_beta = 1.0 / beta.max(1e-3);

        for i in 0..m {
            let src = ws.defects[i];
            let g = ws.next_gen();
            ws.is_target[b_idx] = 1;
            let mut remaining = 1usize;
            for j in (i + 1)..m {
                let d = ws.defects[j];
                if ws.is_target[d] == 0 {
                    ws.is_target[d] = 1;
                    remaining += 1;
                }
            }

            let mut par = vec![(usize::MAX, usize::MAX); np + 1];
            ws.seen_gen[src] = g;
            ws.dist[src] = 0.0;
            ws.z0[src] = 0.0;
            ws.z1[src] = f32::NEG_INFINITY;
            ws.heap.clear();
            ws.heap.push(HeapItem {
                cost: 0.0,
                node: src,
                flip: false,
            });

            while let Some(HeapItem { cost, node, .. }) = ws.heap.pop() {
                if cost > ws.dist[node] {
                    continue;
                }
                if ws.is_target[node] != 0 {
                    ws.is_target[node] = 0;
                    remaining -= 1;
                    if remaining == 0 {
                        break;
                    }
                }
                if node == b_idx {
                    continue;
                }
                let nz0 = ws.z0[node];
                let nz1 = ws.z1[node];
                let s = self.prim_adj_ptr[node] as usize;
                let e = self.prim_adj_ptr[node + 1] as usize;
                for idx in s..e {
                    let ei = self.prim_adj_edge[idx] as usize;
                    let nxt = self.prim_adj_nbr[idx] as usize;
                    let w = ws.edge_w[ei];
                    let nc = cost + w;
                    let unvisited = ws.seen_gen[nxt] != g;
                    let nxt_dist = if unvisited { 1e9f32 } else { ws.dist[nxt] };
                    if unvisited {
                        ws.seen_gen[nxt] = g;
                        ws.dist[nxt] = 1e9f32;
                        ws.z0[nxt] = f32::NEG_INFINITY;
                        ws.z1[nxt] = f32::NEG_INFINITY;
                    }
                    if cost < nxt_dist {
                        let wf = w * beta;
                        if self.prim_edge_flips[ei] != 0 {
                            if nz0 > f32::NEG_INFINITY {
                                ws.z1[nxt] = lse_f32(ws.z1[nxt], nz0 - wf);
                            }
                            if nz1 > f32::NEG_INFINITY {
                                ws.z0[nxt] = lse_f32(ws.z0[nxt], nz1 - wf);
                            }
                        } else {
                            if nz0 > f32::NEG_INFINITY {
                                ws.z0[nxt] = lse_f32(ws.z0[nxt], nz0 - wf);
                            }
                            if nz1 > f32::NEG_INFINITY {
                                ws.z1[nxt] = lse_f32(ws.z1[nxt], nz1 - wf);
                            }
                        }
                    }
                    if nc < nxt_dist {
                        ws.dist[nxt] = nc;
                        par[nxt] = (node, ei);
                        ws.heap.push(HeapItem {
                            cost: nc,
                            node: nxt,
                            flip: false,
                        });
                    }
                }
            }
            ws.is_target[b_idx] = 0;
            for j in (i + 1)..m {
                ws.is_target[ws.defects[j]] = 0;
            }

            let zb = lse_f32(ws.z0[b_idx], ws.z1[b_idx]);
            bnd_d[i] = (-zb * inv_beta).max(1e-4);
            bnd_fl[i] = ws.z1[b_idx] > ws.z0[b_idx];
            pair_d[i][i] = 0.0;
            for j in (i + 1)..m {
                let dst = ws.defects[j];
                let z = lse_f32(ws.z0[dst], ws.z1[dst]);
                let fe = (-z * inv_beta).max(1e-4);
                let fl = ws.z1[dst] > ws.z0[dst];
                pair_d[i][j] = fe;
                pair_d[j][i] = fe;
                pair_fl[i][j] = fl;
                pair_fl[j][i] = fl;
            }
            parents.push(par);
        }
        (pair_d, pair_fl, bnd_d, bnd_fl, parents)
    }

    /// Solve exact Dual-Sector **Free-Energy** Blossom MWPM (Log-Sum-Exp Dijkstra at
    /// `self.fe_beta`) under conditioned edge weights `dual_w` and residual syndrome
    /// `dual_eff_syn`, capturing multi-path entropic degeneracy in the dual sector too!
    fn solve_dual_mwpm_cost(&self, dual_eff_syn: &[u8], dual_w: &[f32]) -> f64 {
        let nd = self.num_dual;
        let defects: Vec<usize> = (0..nd).filter(|&u| dual_eff_syn[u] != 0).collect();
        let m = defects.len();
        if m == 0 {
            return 0.0;
        }
        let beta = self.fe_beta as f32;
        let inv_beta = 1.0 / beta.max(1e-3);
        let mut pair_d = vec![vec![1e9f32; m]; m];
        let mut bnd_d = vec![1e9f32; m];
        let b_idx = nd;
        let mut dist = vec![1e9f32; nd + 1];
        let mut z = vec![f32::NEG_INFINITY; nd + 1];
        let mut is_target = vec![0u8; nd + 1];
        let mut heap = BinaryHeap::with_capacity(128);

        for i in 0..m {
            let src = defects[i];
            is_target.fill(0);
            is_target[b_idx] = 1;
            let mut rem = 1usize;
            for j in (i + 1)..m {
                let dj = defects[j];
                if is_target[dj] == 0 {
                    is_target[dj] = 1;
                    rem += 1;
                }
            }
            dist.fill(1e9f32);
            z.fill(f32::NEG_INFINITY);
            dist[src] = 0.0;
            z[src] = 0.0;
            heap.clear();
            heap.push(HeapItem { cost: 0.0, node: src, flip: false });
            while let Some(HeapItem { cost, node, .. }) = heap.pop() {
                if cost > dist[node] {
                    continue;
                }
                if is_target[node] != 0 {
                    is_target[node] = 0;
                    rem -= 1;
                    if rem == 0 {
                        break;
                    }
                }
                if node == b_idx {
                    continue;
                }
                let zn = z[node];
                for &(ei, nxt_raw) in &self.dual_adj[node] {
                    let nxt = if nxt_raw == BOUNDARY_NODE { b_idx } else { nxt_raw };
                    let w = dual_w[ei];
                    let nc = cost + w;
                    if cost < dist[nxt] && zn > f32::NEG_INFINITY {
                        z[nxt] = lse_f32(z[nxt], zn - w * beta);
                    }
                    if nc < dist[nxt] {
                        dist[nxt] = nc;
                        heap.push(HeapItem { cost: nc, node: nxt, flip: false });
                    }
                }
            }
            bnd_d[i] = if z[b_idx] > f32::NEG_INFINITY {
                (-z[b_idx] * inv_beta).max(1e-4)
            } else {
                dist[b_idx]
            };
            pair_d[i][i] = 0.0;
            for j in (i + 1)..m {
                let dj = defects[j];
                let d = if z[dj] > f32::NEG_INFINITY {
                    (-z[dj] * inv_beta).max(1e-4)
                } else {
                    dist[dj]
                };
                pair_d[i][j] = d;
                pair_d[j][i] = d;
            }
        }
        let partner = solve_surface_code_mwpm(&pair_d, &bnd_d);
        let mut total = 0.0f64;
        for i in 0..m {
            match partner[i] {
                None => total += bnd_d[i] as f64,
                Some(j) if i < j => total += pair_d[i][j] as f64,
                _ => {}
            }
        }
        total
    }

    /// Evaluate the **EXACT Joint X+Z Negative-Free-Energy** of a candidate primary
    /// matching `matched_pe` by conditioning every coupled dual edge weight `w_dual(de | M_k)`
    /// via exact Pauli-Y Bayes factors and solving exact Dual Free-Energy Blossom MWPM.
    ///
    /// Guards against 2-for-1 double-discounting when a single pure-Y primary edge
    /// (`p_X < 1e-4`) couples to multiple dual edges: only the single strongest dual
    /// edge receives the `1 / p_X_eff` cancellation bonus per pure-Y primary edge.
    fn score_primary_matching_joint_xz(
        &self,
        matched_pe: &[usize],
        dual_syn_base: &[u8],
    ) -> f64 {
        let mut e_prim_base = 0.0f64;
        let nde = self.dual_edges.len();
        let mut dual_extra = vec![0.0f64; nde];
        let mut dual_touched = vec![false; nde];

        for &ei in matched_pe {
            let p_x_raw = self.prim_pure_prob[ei];
            let p_x_eff = p_x_raw.clamp(1e-6, 0.49);
            e_prim_base += -((p_x_eff / (1.0 - p_x_eff)).ln());
            let coups = &self.prim_to_dual_couplings[ei];
            if coups.is_empty() {
                continue;
            }
            if p_x_raw < 1e-4 && coups.len() > 1 {
                // Pure-Y edge touching multiple dual edges: credit only the single strongest
                // coupled dual edge so two dual edges can NEVER double-cancel `1 / p_X_eff`!
                let mut best_de = coups[0].0;
                let mut best_py = coups[0].1;
                for &(de_idx, p_y) in &coups[1..] {
                    if p_y > best_py {
                        best_py = p_y;
                        best_de = de_idx;
                    }
                }
                if best_py > 1e-10 {
                    dual_extra[best_de] += best_py / ((1.0 - best_py) * p_x_eff);
                    dual_touched[best_de] = true;
                }
            } else {
                for &(de_idx, p_y) in coups {
                    if p_y > 1e-10 {
                        dual_extra[de_idx] += p_y / ((1.0 - p_y) * p_x_eff);
                        dual_touched[de_idx] = true;
                    }
                }
            }
        }

        let mut dual_eff_syn = dual_syn_base.to_vec();
        let mut dual_w = vec![0.0f32; nde];
        let mut e_dual_offset = 0.0f64;

        for de_idx in 0..nde {
            let p_z = self.dual_pure_prob[de_idx].clamp(1e-6, 0.49);
            let inv_qz = 1.0 / (1.0 - p_z);
            let r_eff = if dual_touched[de_idx] {
                p_z * inv_qz + dual_extra[de_idx] * inv_qz
            } else {
                p_z * inv_qz
            };
            let w_dual = -(r_eff.max(1e-12).ln());
            if w_dual < 0.0 {
                let de = &self.dual_edges[de_idx];
                dual_eff_syn[de.u] ^= 1;
                if de.v != BOUNDARY_NODE {
                    dual_eff_syn[de.v] ^= 1;
                }
                e_dual_offset += w_dual;
                dual_w[de_idx] = (-w_dual).max(1e-4) as f32;
            } else {
                dual_w[de_idx] = w_dual.max(1e-4) as f32;
            }
        }

        e_prim_base + e_dual_offset + self.solve_dual_mwpm_cost(&dual_eff_syn, &dual_w)
    }

    /// **Exact Joint X+Z Conditioned Dual-MWPM Coset Rescoring Decoder**.
    ///
    /// Runs fast CSR BP + primary two-coset margin. On confident shots (`|margin| >= ambig_thresh`)
    /// exits immediately with zero overhead. On ambiguous shots, enumerates distinct candidate
    /// primary matchings across BOTH logical cosets (optimal + Lagrange parity sweep +
    /// `n_perturb` Perturb-and-MAP samples), reconstructs each exact `matched_pe` edge set,
    /// scores its **exact Joint X+Z likelihood** via conditioned Dual Blossom MWPM, and
    /// aggregates via Boltzmann LSE `log Z_1 - log Z_0`.
    ///
    /// Returns `(joint_log_odds, primary_log_odds)`.
    pub fn decode_shot_joint_xz_coset_log_odds(
        &self,
        syndrome: &[bool],
        ambig_thresh: f64,
        n_perturb: usize,
        noise_sigma: f32,
        beta_joint: f64,
        seed: u64,
        bp_ws: &mut BpWorkspace,
        mwpm_ws: &mut MwpmWorkspace,
    ) -> (f64, f64) {
        self.run_sum_product_bp_csr(syndrome, bp_ws);
        let temp = self.posterior_temp as f32;
        let np = self.num_prim;
        mwpm_ws.eff_syn.fill(0);
        for d in 0..self.num_detectors {
            let pd = self.det_to_prim[d];
            if pd != usize::MAX && syndrome[d] {
                mwpm_ws.eff_syn[pd] = 1;
            }
        }
        let mut base_flip = false;
        let mut pre_flipped: Vec<usize> = Vec::new();
        for (ei, pe) in self.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f32;
            for &he_idx in &pe.hyperedge_indices {
                let llr = (bp_ws.avg_llr[he_idx] * temp).clamp(-10.0, 10.0);
                prod_tanh *= fast_tanh_f32(0.5 * llr);
            }
            let llr_comb = 2.0 * fast_atanh_f32(prod_tanh);
            if llr_comb < 0.0 {
                mwpm_ws.eff_syn[pe.u] ^= 1;
                if pe.v != BOUNDARY_NODE {
                    mwpm_ws.eff_syn[pe.v] ^= 1;
                }
                base_flip ^= pe.flips_logical;
                pre_flipped.push(ei);
                mwpm_ws.edge_w[ei] = (-llr_comb).max(1e-4);
            } else {
                mwpm_ws.edge_w[ei] = llr_comb.max(1e-4);
            }
        }
        mwpm_ws.defects.clear();
        for u in 0..np {
            if mwpm_ws.eff_syn[u] != 0 {
                mwpm_ws.defects.push(u);
            }
        }
        let m = mwpm_ws.defects.len();
        if m == 0 {
            let lo = if base_flip { 15.0 } else { -15.0 };
            return (lo, lo);
        }

        let (base_pair_d, base_pair_fl, base_bnd_d, base_bnd_fl, parents) =
            self.compute_free_energy_apsp_with_parents_ws(mwpm_ws);
        let partner0 = solve_surface_code_mwpm(&base_pair_d, &base_bnd_d);
        let (e0, l0) = Self::eval_matching_energy(
            &partner0,
            base_flip,
            &base_pair_d,
            &base_pair_fl,
            &base_bnd_d,
            &base_bnd_fl,
        );

        let mut e_opp = 1e9f64;
        let mut opp_cands: Vec<(Vec<Option<usize>>, bool)> = Vec::new();
        let mut biased_pair = vec![vec![0.0f32; m]; m];
        let mut biased_bnd = vec![0.0f32; m];
        let flip_sign = if l0 { 1.0f32 } else { -1.0f32 };
        for &delta in &[0.25f32, 0.75, 1.5, 3.0, 6.0, 12.0] {
            for i in 0..m {
                biased_bnd[i] = if base_bnd_fl[i] {
                    (base_bnd_d[i] + flip_sign * delta).max(1e-3)
                } else {
                    base_bnd_d[i]
                };
                for j in (i + 1)..m {
                    let v = if base_pair_fl[i][j] {
                        (base_pair_d[i][j] + flip_sign * delta).max(1e-3)
                    } else {
                        base_pair_d[i][j]
                    };
                    biased_pair[i][j] = v;
                    biased_pair[j][i] = v;
                }
            }
            let p_cand = solve_surface_code_mwpm(&biased_pair, &biased_bnd);
            let (e_c, l_c) = Self::eval_matching_energy(
                &p_cand,
                base_flip,
                &base_pair_d,
                &base_pair_fl,
                &base_bnd_d,
                &base_bnd_fl,
            );
            if l_c != l0 {
                if e_c < e_opp {
                    e_opp = e_c;
                }
                if !opp_cands.iter().any(|(prev, _)| *prev == p_cand) {
                    opp_cands.push((p_cand, l_c));
                }
            }
        }

        let prim_lo = if e_opp > 1e8 {
            if l0 { 15.0 } else { -15.0 }
        } else {
            let raw = self.fe_beta * (e_opp - e0);
            (if l0 { raw } else { -raw }).clamp(-15.0, 15.0)
        };

        if prim_lo.abs() >= ambig_thresh || opp_cands.is_empty() {
            return (prim_lo, prim_lo);
        }

        // Collect unique candidate matchings from optimal, Lagrange opposite-coset, and Perturb-and-MAP
        let mut cands: Vec<(Vec<Option<usize>>, bool)> = Vec::with_capacity(2 + opp_cands.len() + n_perturb);
        cands.push((partner0, l0));
        cands.extend(opp_cands);

        if n_perturb > 0 && noise_sigma > 0.0 {
            let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut next_gauss = || -> f32 {
                let mut s = 0.0f32;
                for _ in 0..4 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    s += ((state >> 40) as f32) * (1.0 / 16777216.0);
                }
                (s - 2.0) * 1.7320508
            };
            let mut pert_pair = base_pair_d.clone();
            let mut pert_bnd = base_bnd_d.clone();
            for _ in 0..n_perturb {
                for i in 0..m {
                    pert_bnd[i] = (base_bnd_d[i] + noise_sigma * next_gauss()).max(1e-3);
                    for j in (i + 1)..m {
                        let v = (base_pair_d[i][j] + noise_sigma * next_gauss()).max(1e-3);
                        pert_pair[i][j] = v;
                        pert_pair[j][i] = v;
                    }
                }
                let p_cand = solve_surface_code_mwpm(&pert_pair, &pert_bnd);
                if !cands.iter().any(|(prev, _)| *prev == p_cand) {
                    let (_, l_c) = Self::eval_matching_energy(
                        &p_cand,
                        base_flip,
                        &base_pair_d,
                        &base_pair_fl,
                        &base_bnd_d,
                        &base_bnd_fl,
                    );
                    cands.push((p_cand, l_c));
                }
            }
        }

        // Prepare baseline dual syndrome
        let mut dual_syn_base = vec![0u8; self.num_dual];
        for d in 0..self.num_detectors {
            let dd = self.det_to_dual[d];
            if dd != usize::MAX && syndrome[d] {
                dual_syn_base[dd] = 1;
            }
        }

        let b_idx = np;
        let lse = |a: f64, b: f64| -> f64 {
            if a == f64::NEG_INFINITY { return b; }
            if b == f64::NEG_INFINITY { return a; }
            let hi = a.max(b);
            hi + (a.min(b) - hi).exp().ln_1p()
        };

        let mut lz0 = f64::NEG_INFINITY;
        let mut lz1 = f64::NEG_INFINITY;
        let mut seen_edge_sets: Vec<Vec<usize>> = Vec::with_capacity(cands.len());
        let mut toggle = vec![false; self.prim_edges.len()];

        for (partner, fl) in &cands {
            // Reconstruct exact symmetric difference: pre_flipped XOR all matched shortest paths
            toggle.fill(false);
            for &ei in &pre_flipped {
                toggle[ei] ^= true;
            }
            for i in 0..m {
                let target = match partner[i] {
                    None => Some(b_idx),
                    Some(j) if i < j => Some(mwpm_ws.defects[j]),
                    _ => None,
                };
                if let Some(mut cur) = target {
                    let src = mwpm_ws.defects[i];
                    let par = &parents[i];
                    while cur != src && cur != usize::MAX {
                        let (prev, ei) = par[cur];
                        if ei == usize::MAX {
                            break;
                        }
                        toggle[ei] ^= true;
                        cur = prev;
                    }
                }
            }
            let matched_pe: Vec<usize> = (0..toggle.len()).filter(|&ei| toggle[ei]).collect();
            if seen_edge_sets.iter().any(|prev| *prev == matched_pe) {
                continue;
            }
            let e_joint = self.score_primary_matching_joint_xz(&matched_pe, &dual_syn_base);
            seen_edge_sets.push(matched_pe);
            if *fl {
                lz1 = lse(lz1, -beta_joint * e_joint);
            } else {
                lz0 = lse(lz0, -beta_joint * e_joint);
            }
        }

        let joint_lo = if lz0 == f64::NEG_INFINITY {
            15.0
        } else if lz1 == f64::NEG_INFINITY {
            -15.0
        } else {
            (lz1 - lz0).clamp(-15.0, 15.0)
        };
        (joint_lo, prim_lo)
    }

    /// Solve Free-Energy Coset-Z log-odds from precomputed `f32` BP posterior LLRs.
    pub fn coset_log_odds_from_post_f32(
        &self,
        syndrome: &[bool],
        post_llr: &[f32],
        n_samples: usize,
        noise_sigma: f32,
        seed: u64,
        mwpm_ws: &mut MwpmWorkspace,
    ) -> f64 {
        let base_flip = self.project_post_llr_f32(syndrome, post_llr, mwpm_ws);
        let m = mwpm_ws.defects.len();
        if m == 0 {
            return if base_flip { 10.0 } else { -10.0 };
        }
        let (base_pair_d, base_pair_fl, base_bnd_d, base_bnd_fl) =
            self.compute_free_energy_apsp_ws(mwpm_ws);

        if n_samples <= 1 || noise_sigma <= 0.0 {
            let mut partner = Vec::new();
            solve_pruned_components_mwpm_ws(
                &base_pair_d,
                &base_bnd_d,
                &mut mwpm_ws.blossom,
                &mut partner,
            );
            let (_, fl) = Self::eval_matching_energy(
                &partner,
                base_flip,
                &base_pair_d,
                &base_pair_fl,
                &base_bnd_d,
                &base_bnd_fl,
            );
            return if fl { 10.0 } else { -10.0 };
        }

        let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut next_gauss = || -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                s += ((state >> 40) as f32) * (1.0 / 16777216.0);
            }
            (s - 2.0) * 1.7320508
        };

        let mut seen_matchings: Vec<(Vec<Option<usize>>, f64, bool)> = Vec::with_capacity(n_samples);
        let mut pert_pair_d = base_pair_d.clone();
        let mut pert_bnd_d = base_bnd_d.clone();
        let mut blossom_ws = BlossomWorkspace::new();
        for k in 0..n_samples {
            let mut partner = Vec::new();
            if k == 0 {
                solve_pruned_components_mwpm_ws(
                    &base_pair_d,
                    &base_bnd_d,
                    &mut blossom_ws,
                    &mut partner,
                );
            } else {
                for i in 0..m {
                    pert_bnd_d[i] = (base_bnd_d[i] + noise_sigma * next_gauss()).max(1e-3);
                    for j in (i + 1)..m {
                        let v = (base_pair_d[i][j] + noise_sigma * next_gauss()).max(1e-3);
                        pert_pair_d[i][j] = v;
                        pert_pair_d[j][i] = v;
                    }
                }
                solve_pruned_components_mwpm_ws(
                    &pert_pair_d,
                    &pert_bnd_d,
                    &mut blossom_ws,
                    &mut partner,
                );
            }
            if !seen_matchings.iter().any(|(m_prev, _, _)| *m_prev == partner) {
                let (true_energy, fl) = Self::eval_matching_energy(
                    &partner,
                    base_flip,
                    &base_pair_d,
                    &base_pair_fl,
                    &base_bnd_d,
                    &base_bnd_fl,
                );
                seen_matchings.push((partner, true_energy, fl));
            }
        }

        let mut lz0 = f64::NEG_INFINITY;
        let mut lz1 = f64::NEG_INFINITY;
        let lse = |a: f64, b: f64| -> f64 {
            if a == f64::NEG_INFINITY {
                return b;
            }
            if b == f64::NEG_INFINITY {
                return a;
            }
            let hi = a.max(b);
            let lo = a.min(b);
            hi + (lo - hi).exp().ln_1p()
        };
        let beta = self.fe_beta;
        for &(_, energy, fl) in &seen_matchings {
            if fl {
                lz1 = lse(lz1, -beta * energy);
            } else {
                lz0 = lse(lz0, -beta * energy);
            }
        }
        // If all Perturb-and-MAP samples landed in a single coset, find the exact
        // opposite-coset free energy via Lagrange parity sweep to avoid artificial ±10 saturation.
        if (lz0 == f64::NEG_INFINITY || lz1 == f64::NEG_INFINITY) && m > 0 {
            let (_e0, l0, e_opp) = self.compute_two_coset_energies_ws(
                base_flip,
                &base_pair_d,
                &base_pair_fl,
                &base_bnd_d,
                &base_bnd_fl,
            );
            if e_opp < 1e8 {
                if l0 {
                    lz0 = lse(lz0, -beta * e_opp);
                } else {
                    lz1 = lse(lz1, -beta * e_opp);
                }
            }
        }
        if lz0 == f64::NEG_INFINITY {
            10.0
        } else if lz1 == f64::NEG_INFINITY {
            -10.0
        } else {
            (lz1 - lz0).clamp(-10.0, 10.0)
        }
    }

    /// Decode a single shot using the fast zero-allocation CSR BP + bounded Free-Energy MWPM
    /// according to `mode` (`Realtime` or `Balanced`). Returns `(logical_flip, bp_converged)`.
    pub fn decode_shot_csr_with_mode(
        &self,
        syndrome: &[bool],
        mode: DecodeMode,
        seed: u64,
        bp_ws: &mut BpWorkspace,
        mwpm_ws: &mut MwpmWorkspace,
    ) -> (bool, bool) {
        if !syndrome.iter().any(|&b| b) {
            return (false, true);
        }
        if mode == DecodeMode::Realtime {
            // Fast O(num_fired) path powered by exact Higgott-Gidney Sparse Blossom!
            // Zero O(|V|) clears, zero O(|E|) sweeps, zero steady-state heap allocations.
            mwpm_ws.fired_prim_buf.clear();
            mwpm_ws.fired_dual_buf.clear();
            for (c, &fired) in syndrome.iter().enumerate() {
                if fired {
                    let pd = self.det_to_prim[c];
                    if pd != usize::MAX {
                        mwpm_ws.fired_prim_buf.push(pd);
                    } else {
                        let dd = self.det_to_dual[c];
                        if dd != usize::MAX {
                            mwpm_ws.fired_dual_buf.push(dd);
                        }
                    }
                }
            }
            if mwpm_ws.fired_prim_buf.is_empty() {
                return (false, true);
            }

            let cur_ovr_gen = if self.has_cross_sector && !mwpm_ws.fired_dual_buf.is_empty() {
                // Pass 1: Exact Sparse Blossom on the dual (Z) sector to recover matched dual edges.
                let mut sb_dual = std::mem::replace(
                    &mut mwpm_ws.sparse_blossom_dual,
                    SparseBlossomWorkspace::empty(),
                );
                let fired_dual = std::mem::take(&mut mwpm_ws.fired_dual_buf);
                let mut matched_dual = std::mem::take(&mut mwpm_ws.matched_dual_buf);
                let _ = sb_dual.solve_obs_and_edges(
                    self.num_dual,
                    &fired_dual,
                    &self.dual_adj_ptr,
                    &self.dual_adj_edge,
                    &self.dual_adj_nbr,
                    &self.dual_edge_obs_masks,
                    &self.dual_prior_w,
                    &[],
                    &[],
                    0,
                    0,
                    &mut matched_dual,
                );
                let gen = mwpm_ws.next_edge_gen();
                for &de_idx in &matched_dual {
                    for &(pe_idx, new_w) in &self.dual_to_prim_bayes[de_idx] {
                        if mwpm_ws.edge_w_gen[pe_idx] != gen || new_w < mwpm_ws.edge_w[pe_idx] {
                            mwpm_ws.edge_w_gen[pe_idx] = gen;
                            mwpm_ws.edge_w[pe_idx] = new_w;
                        }
                    }
                }
                mwpm_ws.matched_dual_buf = matched_dual;
                mwpm_ws.fired_dual_buf = fired_dual;
                mwpm_ws.sparse_blossom_dual = sb_dual;
                gen
            } else {
                0
            };

            // Pass 2: Exact Sparse Blossom on the primary (X) sector with optional sparse Bayes overrides.
            let mut sb_prim = std::mem::replace(
                &mut mwpm_ws.sparse_blossom_prim,
                SparseBlossomWorkspace::empty(),
            );
            let fired_prim = std::mem::take(&mut mwpm_ws.fired_prim_buf);
            let obs_mask = sb_prim.solve_obs(
                self.num_prim,
                &fired_prim,
                &self.prim_adj_ptr,
                &self.prim_adj_edge,
                &self.prim_adj_nbr,
                &self.prim_edge_obs_masks,
                &self.prim_prior_w,
                &mwpm_ws.edge_w,
                &mwpm_ws.edge_w_gen,
                cur_ovr_gen,
                0,
            );
            mwpm_ws.fired_prim_buf = fired_prim;
            mwpm_ws.sparse_blossom_prim = sb_prim;
            let _ = bp_ws;
            return ((obs_mask & 1) != 0, false);
        }
        let (conv, _bp_fl) = self.run_sum_product_bp_csr(syndrome, bp_ws);
        let (n_samples, noise_sigma) = match mode {
            DecodeMode::Realtime => (1, 0.0),
            DecodeMode::Balanced => (9, 1.0),
            DecodeMode::MaxAccuracy => (13, 1.0),
        };
        let lo = self.coset_log_odds_from_post_f32(
            syndrome,
            &bp_ws.avg_llr,
            n_samples,
            noise_sigma,
            seed,
            mwpm_ws,
        );
        (lo > 0.0, conv)
    }

    /// Decode a single shot with **Soft Analog IQ Readout LLRs**.
    ///
    /// `soft_det_llrs[d]` is the absolute IQ readout confidence `|LLR_IQ[d]| >= 0` for
    /// detector `d` (small values near `0.0` mark ambiguous measurements right on the
    /// readout decision boundary; large values `>= 8.0` indicate high confidence).
    pub fn decode_shot_soft(
        &self,
        hard_syndrome: &[bool],
        soft_det_llrs: &[f64],
        mode: DecodeMode,
        seed: u64,
    ) -> bool {
        let mut eff_priors = self.he_prior_llr_f32.clone();
        // Exact Bayesian XOR of base measurement prior `p_base` and IQ ambiguity `p_iq = sigmoid(-|LLR_IQ|)`
        for (d, &llr_mag) in soft_det_llrs.iter().enumerate() {
            if d >= self.num_detectors {
                break;
            }
            let mag = llr_mag.max(0.0);
            if mag >= 10.0 {
                continue;
            }
            let p_iq = 1.0 / (1.0 + mag.exp());
            for &he_idx in &self.det_meas_hes[d] {
                let p_base = self.he_probs[he_idx];
                let p_eff = (p_base * (1.0 - p_iq) + p_iq * (1.0 - p_base)).clamp(1e-6, 0.49);
                let llr_eff = ((1.0 - p_eff) / p_eff).ln() as f32;
                eff_priors[he_idx] = eff_priors[he_idx].min(llr_eff);
            }
        }
        let mut bp_ws = self.make_bp_workspace();
        let mut mwpm_ws = self.make_mwpm_workspace();
        self.run_sum_product_bp_csr_with_priors(hard_syndrome, &eff_priors, &mut bp_ws);
        let (n_samples, noise_sigma) = match mode {
            DecodeMode::Realtime => (1, 0.0),
            DecodeMode::Balanced => (9, 1.0),
            DecodeMode::MaxAccuracy => (13, 1.0),
        };
        let lo = self.coset_log_odds_from_post_f32(
            hard_syndrome,
            &bp_ws.avg_llr,
            n_samples,
            noise_sigma,
            seed,
            &mut mwpm_ws,
        );
        lo > 0.0
    }

    /// **Decode a batch of packed `.b8` shots in parallel with Rayon + zero-allocation
    /// per-thread CSR workspaces, returning `(predictions, QecTelemetry)`.**
    pub fn decode_batch_b8(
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
        let t_wall = Instant::now();
        let out: Vec<(bool, bool, f64)> = (0..n_shots)
            .into_par_iter()
            .map_init(
                || (self.make_bp_workspace(), self.make_mwpm_workspace(), vec![false; num_det]),
                |(bp_ws, mwpm_ws, syn_buf), s| {
                    let t0 = Instant::now();
                    let sb = &det_bytes[s * bps..(s + 1) * bps];
                    for d in 0..num_det {
                        syn_buf[d] = get_b8_bit(sb, d);
                    }
                    let (pred, conv) =
                        self.decode_shot_csr_with_mode(syn_buf, mode, s as u64, bp_ws, mwpm_ws);
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    (pred, conv, us)
                },
            )
            .collect();
        let wall_us = t_wall.elapsed().as_secs_f64() * 1e6;

        let mut preds = Vec::with_capacity(n_shots);
        let mut lats = Vec::with_capacity(n_shots);
        let mut conv_cnt = 0u64;
        for (p, c, us) in out {
            preds.push(p);
            if c {
                conv_cnt += 1;
            }
            lats.push(us);
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        let tel = QecTelemetry {
            shots_decoded: n_shots as u64,
            mean_us: wall_us / (n_shots as f64),
            p50_us: percentile_sorted(&lats, 0.50),
            p95_us: percentile_sorted(&lats, 0.95),
            p99_us: percentile_sorted(&lats, 0.99),
            bp_conv_rate: (conv_cnt as f64) / (n_shots as f64),
        };
        Ok((preds, tel))
    }

    /// Solve Exact Blossom MWPM on the **dual (Z) sector** and return matched dual edge indices.
    fn solve_dual_mwpm_matched_edges(&self, syndrome: &[bool], post_llr: &[f64]) -> Vec<usize> {
        let nd = self.num_dual;
        let mut eff_syn = vec![false; nd];
        for d in 0..self.num_detectors {
            let dd = self.det_to_dual[d];
            if dd != usize::MAX && syndrome[d] {
                eff_syn[dd] = true;
            }
        }

        let mut matched_edges: Vec<usize> = Vec::new();
        let mut edge_w = vec![0.0f32; self.dual_edges.len()];
        for (ei, de) in self.dual_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f64;
            for &he_idx in &de.hyperedge_indices {
                let llr = post_llr[he_idx].clamp(-24.0, 24.0);
                prod_tanh *= (0.5 * llr).tanh();
            }
            let llr_comb = (2.0 * prod_tanh.clamp(-0.9999995, 0.9999995).atanh()) as f32;
            if llr_comb < 0.0 {
                eff_syn[de.u] ^= true;
                if de.v != BOUNDARY_NODE {
                    eff_syn[de.v] ^= true;
                }
                matched_edges.push(ei);
                edge_w[ei] = (-llr_comb).max(1e-4);
            } else {
                edge_w[ei] = llr_comb.max(1e-4);
            }
        }

        let defects: Vec<usize> = (0..nd).filter(|&u| eff_syn[u]).collect();
        let m = defects.len();
        if m == 0 {
            return matched_edges;
        }

        let mut pair_d = vec![vec![1e9f32; m]; m];
        let mut bnd_d = vec![1e9f32; m];
        let b_idx = nd;
        let mut parents: Vec<Vec<(usize, usize)>> = Vec::with_capacity(m);
        let mut dist = vec![1e9f32; nd + 1];
        let mut heap = BinaryHeap::new();

        for i in 0..m {
            let src = defects[i];
            dist.fill(1e9f32);
            let mut par = vec![(usize::MAX, usize::MAX); nd + 1];
            dist[src] = 0.0;
            heap.clear();
            heap.push(HeapItem {
                cost: 0.0,
                node: src,
                flip: false,
            });
            while let Some(HeapItem { cost, node, .. }) = heap.pop() {
                if cost > dist[node] || node == b_idx {
                    continue;
                }
                for &(ei, nxt_raw) in &self.dual_adj[node] {
                    let nxt = if nxt_raw == BOUNDARY_NODE {
                        b_idx
                    } else {
                        nxt_raw
                    };
                    let nc = cost + edge_w[ei];
                    if nc < dist[nxt] {
                        dist[nxt] = nc;
                        par[nxt] = (node, ei);
                        heap.push(HeapItem {
                            cost: nc,
                            node: nxt,
                            flip: false,
                        });
                    }
                }
            }
            bnd_d[i] = dist[b_idx];
            pair_d[i][i] = 0.0;
            for j in (i + 1)..m {
                let d = dist[defects[j]];
                pair_d[i][j] = d;
                pair_d[j][i] = d;
            }
            parents.push(par);
        }

        let partner = solve_surface_code_mwpm(&pair_d, &bnd_d);
        for i in 0..m {
            let target = match partner[i] {
                None => Some(b_idx),
                Some(j) if i < j => Some(defects[j]),
                _ => None,
            };
            if let Some(mut cur) = target {
                let src = defects[i];
                let par = &parents[i];
                while cur != src && cur != usize::MAX {
                    let (prev, ei) = par[cur];
                    if ei == usize::MAX {
                        break;
                    }
                    matched_edges.push(ei);
                    cur = prev;
                }
            }
        }
        matched_edges
    }

    /// Reference `f64` Coset-Z continuous log-odds `log Z(L=1) - log Z(L=0)`.
    pub fn decode_shot_coset_log_odds(
        &self,
        syndrome: &[bool],
        n_samples: usize,
        noise_sigma: f32,
        seed: u64,
    ) -> f64 {
        let (_, _, post_llr) = self.run_sum_product_bp(syndrome);
        let np = self.num_prim;
        let mut eff_syn = vec![false; np];
        for d in 0..self.num_detectors {
            let pd = self.det_to_prim[d];
            if pd != usize::MAX && syndrome[d] {
                eff_syn[pd] = true;
            }
        }

        let mut base_flip = false;
        let temp = self.posterior_temp;
        let mut base_w = vec![0.0f32; self.prim_edges.len()];
        for (ei, pe) in self.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f64;
            for &he_idx in &pe.hyperedge_indices {
                let llr = (post_llr[he_idx] * temp).clamp(-24.0, 24.0);
                prod_tanh *= (0.5 * llr).tanh();
            }
            let llr_comb = (2.0 * prod_tanh.clamp(-0.9999995, 0.9999995).atanh()) as f32;
            if llr_comb < 0.0 {
                eff_syn[pe.u] ^= true;
                if pe.v != BOUNDARY_NODE {
                    eff_syn[pe.v] ^= true;
                }
                base_flip ^= pe.flips_logical;
                base_w[ei] = (-llr_comb).max(1e-4);
            } else {
                base_w[ei] = llr_comb.max(1e-4);
            }
        }

        let defects: Vec<usize> = (0..np).filter(|&u| eff_syn[u]).collect();
        let m = defects.len();
        if m == 0 {
            return if base_flip { 10.0 } else { -10.0 };
        }

        let (base_pair_d, base_pair_fl, base_bnd_d, base_bnd_fl) =
            self.compute_free_energy_apsp(&defects, &base_w);

        let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut next_gauss = || -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                s += ((state >> 40) as f32) * (1.0 / 16777216.0);
            }
            (s - 2.0) * 1.7320508
        };

        let samples = n_samples.max(1);
        let mut seen_matchings: Vec<(Vec<Option<usize>>, f64, bool)> = Vec::with_capacity(samples);
        let mut pert_pair_d = base_pair_d.clone();
        let mut pert_bnd_d = base_bnd_d.clone();
        for k in 0..samples {
            let partner = if k == 0 || noise_sigma <= 0.0 {
                solve_surface_code_mwpm(&base_pair_d, &base_bnd_d)
            } else {
                for i in 0..m {
                    pert_bnd_d[i] = (base_bnd_d[i] + noise_sigma * next_gauss()).max(1e-3);
                    for j in (i + 1)..m {
                        let v = (base_pair_d[i][j] + noise_sigma * next_gauss()).max(1e-3);
                        pert_pair_d[i][j] = v;
                        pert_pair_d[j][i] = v;
                    }
                }
                solve_surface_code_mwpm(&pert_pair_d, &pert_bnd_d)
            };
            if !seen_matchings.iter().any(|(m_prev, _, _)| *m_prev == partner) {
                let (true_energy, fl) = Self::eval_matching_energy(
                    &partner,
                    base_flip,
                    &base_pair_d,
                    &base_pair_fl,
                    &base_bnd_d,
                    &base_bnd_fl,
                );
                seen_matchings.push((partner, true_energy, fl));
            }
        }

        let mut lz0 = f64::NEG_INFINITY;
        let mut lz1 = f64::NEG_INFINITY;
        let lse = |a: f64, b: f64| -> f64 {
            if a == f64::NEG_INFINITY {
                return b;
            }
            if b == f64::NEG_INFINITY {
                return a;
            }
            let hi = a.max(b);
            let lo = a.min(b);
            hi + (lo - hi).exp().ln_1p()
        };
        let beta = self.fe_beta;
        for &(_, energy, fl) in &seen_matchings {
            if fl {
                lz1 = lse(lz1, -beta * energy);
            } else {
                lz0 = lse(lz0, -beta * energy);
            }
        }
        // If all Perturb-and-MAP samples landed in a single coset, find the exact
        // opposite-coset free energy via Lagrange parity sweep to avoid artificial ±10 saturation.
        if (lz0 == f64::NEG_INFINITY || lz1 == f64::NEG_INFINITY) && m > 0 {
            let (_e0, l0, e_opp) = self.compute_two_coset_energies_ws(
                base_flip,
                &base_pair_d,
                &base_pair_fl,
                &base_bnd_d,
                &base_bnd_fl,
            );
            if e_opp < 1e8 {
                if l0 {
                    lz0 = lse(lz0, -beta * e_opp);
                } else {
                    lz1 = lse(lz1, -beta * e_opp);
                }
            }
        }
        if lz0 == f64::NEG_INFINITY {
            10.0
        } else if lz1 == f64::NEG_INFINITY {
            -10.0
        } else {
            (lz1 - lz0).clamp(-10.0, 10.0)
        }
    }

    pub fn decode_shot_perturb_and_map(
        &self,
        syndrome: &[bool],
        n_samples: usize,
        noise_sigma: f32,
        seed: u64,
    ) -> bool {
        let (converged, bp_flip, post_llr) = self.run_sum_product_bp(syndrome);
        if converged && n_samples <= 1 && self.dual_corr_strength <= 0.0 {
            return bp_flip;
        }

        let np = self.num_prim;
        let mut eff_syn = vec![false; np];
        for d in 0..self.num_detectors {
            let pd = self.det_to_prim[d];
            if pd != usize::MAX && syndrome[d] {
                eff_syn[pd] = true;
            }
        }

        let mut dual_cond_p: Vec<f64> = vec![0.0; self.prim_edges.len()];
        if self.dual_corr_strength > 0.0 {
            let matched_dual = self.solve_dual_mwpm_matched_edges(syndrome, &post_llr);
            let alpha = self.dual_corr_strength;
            for de_idx in matched_dual {
                let de = &self.dual_edges[de_idx];
                let mut p_dual_tot = 0.0f64;
                for &he_idx in &de.hyperedge_indices {
                    p_dual_tot += self.he_probs[he_idx];
                }
                if p_dual_tot <= 1e-9 {
                    continue;
                }
                for &(pe_idx, he_idx) in &self.dual_to_prim_couplings[de_idx] {
                    let cond = (alpha * self.he_probs[he_idx] / p_dual_tot).clamp(0.0, 0.48);
                    let cur = dual_cond_p[pe_idx];
                    dual_cond_p[pe_idx] = cur * (1.0 - cond) + cond * (1.0 - cur);
                }
            }
        }

        let mut base_flip = false;
        let temp = self.posterior_temp;
        let mut base_w = vec![0.0f32; self.prim_edges.len()];
        for (ei, pe) in self.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f64;
            for &he_idx in &pe.hyperedge_indices {
                let llr = (post_llr[he_idx] * temp).clamp(-24.0, 24.0);
                prod_tanh *= (0.5 * llr).tanh();
            }
            if dual_cond_p[ei] > 0.0 {
                prod_tanh *= 1.0 - 2.0 * dual_cond_p[ei];
            }
            let llr_comb = (2.0 * prod_tanh.clamp(-0.9999995, 0.9999995).atanh()) as f32;
            if llr_comb < 0.0 {
                eff_syn[pe.u] ^= true;
                if pe.v != BOUNDARY_NODE {
                    eff_syn[pe.v] ^= true;
                }
                base_flip ^= pe.flips_logical;
                base_w[ei] = (-llr_comb).max(1e-4);
            } else {
                base_w[ei] = llr_comb.max(1e-4);
            }
        }

        let defects: Vec<usize> = (0..np).filter(|&u| eff_syn[u]).collect();
        let m = defects.len();
        if m == 0 {
            return base_flip;
        }
        if n_samples <= 1 || noise_sigma <= 0.0 {
            return self.solve_mwpm_with_weights(&defects, base_flip, &base_w);
        }

        let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut next_gauss = || -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                s += ((state >> 40) as f32) * (1.0 / 16777216.0);
            }
            (s - 2.0) * 1.7320508
        };

        let (base_pair_d, base_pair_fl, base_bnd_d, base_bnd_fl) =
            self.compute_free_energy_apsp(&defects, &base_w);

        let mut seen_matchings: Vec<(Vec<Option<usize>>, f64, bool)> = Vec::with_capacity(n_samples);
        let mut pert_pair_d = base_pair_d.clone();
        let mut pert_bnd_d = base_bnd_d.clone();
        let mut blossom_ws = BlossomWorkspace::new();
        for k in 0..n_samples {
            let mut partner = Vec::new();
            if k == 0 {
                solve_pruned_components_mwpm_ws(
                    &base_pair_d,
                    &base_bnd_d,
                    &mut blossom_ws,
                    &mut partner,
                );
            } else {
                for i in 0..m {
                    pert_bnd_d[i] = (base_bnd_d[i] + noise_sigma * next_gauss()).max(1e-3);
                    for j in (i + 1)..m {
                        let v = (base_pair_d[i][j] + noise_sigma * next_gauss()).max(1e-3);
                        pert_pair_d[i][j] = v;
                        pert_pair_d[j][i] = v;
                    }
                }
                solve_pruned_components_mwpm_ws(
                    &pert_pair_d,
                    &pert_bnd_d,
                    &mut blossom_ws,
                    &mut partner,
                );
            }
            if !seen_matchings.iter().any(|(m_prev, _, _)| *m_prev == partner) {
                let (true_energy, fl) = Self::eval_matching_energy(
                    &partner,
                    base_flip,
                    &base_pair_d,
                    &base_pair_fl,
                    &base_bnd_d,
                    &base_bnd_fl,
                );
                seen_matchings.push((partner, true_energy, fl));
            }
        }

        let mut lz0 = f64::NEG_INFINITY;
        let mut lz1 = f64::NEG_INFINITY;
        let lse = |a: f64, b: f64| -> f64 {
            if a == f64::NEG_INFINITY {
                return b;
            }
            if b == f64::NEG_INFINITY {
                return a;
            }
            let hi = a.max(b);
            let lo = a.min(b);
            hi + (lo - hi).exp().ln_1p()
        };
        let beta = self.fe_beta;
        for &(_, energy, fl) in &seen_matchings {
            if fl {
                lz1 = lse(lz1, -beta * energy);
            } else {
                lz0 = lse(lz0, -beta * energy);
            }
        }
        lz1 > lz0
    }

    pub(crate) fn eval_matching_energy(
        partner: &[Option<usize>],
        base_flip: bool,
        pair_d: &[Vec<f32>],
        pair_fl: &[Vec<bool>],
        bnd_d: &[f32],
        bnd_fl: &[bool],
    ) -> (f64, bool) {
        let mut energy = 0.0f64;
        let mut fl = base_flip;
        for i in 0..partner.len() {
            match partner[i] {
                None => {
                    energy += bnd_d[i] as f64;
                    fl ^= bnd_fl[i];
                }
                Some(j) if i < j => {
                    energy += pair_d[i][j] as f64;
                    fl ^= pair_fl[i][j];
                }
                _ => {}
            }
        }
        (energy, fl)
    }

    fn compute_free_energy_apsp(
        &self,
        defects: &[usize],
        edge_w: &[f32],
    ) -> (Vec<Vec<f32>>, Vec<Vec<bool>>, Vec<f32>, Vec<bool>) {
        let mut ws = self.make_mwpm_workspace();
        ws.edge_w.copy_from_slice(edge_w);
        ws.defects.extend_from_slice(defects);
        self.compute_free_energy_apsp_ws(&mut ws)
    }

    fn solve_mwpm_with_weights(
        &self,
        defects: &[usize],
        base_flip: bool,
        edge_w: &[f32],
    ) -> bool {
        if defects.is_empty() {
            return base_flip;
        }
        let (pair_d, pair_fl, bnd_d, bnd_fl) = self.compute_free_energy_apsp(defects, edge_w);
        let partner = solve_surface_code_mwpm(&pair_d, &bnd_d);
        Self::eval_matching_energy(&partner, base_flip, &pair_d, &pair_fl, &bnd_d, &bnd_fl).1
    }

    pub fn decode_shot(&self, syndrome: &[bool], early_exit_on_bp_conv: bool) -> bool {
        let (converged, bp_flip, post_llr) = self.run_sum_product_bp(syndrome);
        if converged && early_exit_on_bp_conv {
            return bp_flip;
        }
        self.belief_matching_from_post_llr(syndrome, &post_llr)
    }

    pub fn belief_matching_from_post_llr(&self, syndrome: &[bool], post_llr: &[f64]) -> bool {
        let np = self.num_prim;
        let mut eff_syn = vec![false; np];
        for d in 0..self.num_detectors {
            let pd = self.det_to_prim[d];
            if pd != usize::MAX && syndrome[d] {
                eff_syn[pd] = true;
            }
        }

        let mut base_flip = false;
        let temp = self.posterior_temp;
        let mut edge_w = vec![0.0f32; self.prim_edges.len()];
        for (ei, pe) in self.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f64;
            for &he_idx in &pe.hyperedge_indices {
                let llr = (post_llr[he_idx] * temp).clamp(-24.0, 24.0);
                prod_tanh *= (0.5 * llr).tanh();
            }
            let llr_comb = (2.0 * prod_tanh.clamp(-0.9999995, 0.9999995).atanh()) as f32;
            if llr_comb < 0.0 {
                eff_syn[pe.u] ^= true;
                if pe.v != BOUNDARY_NODE {
                    eff_syn[pe.v] ^= true;
                }
                base_flip ^= pe.flips_logical;
                edge_w[ei] = (-llr_comb).max(1e-4);
            } else {
                edge_w[ei] = llr_comb.max(1e-4);
            }
        }

        let defects: Vec<usize> = (0..np).filter(|&u| eff_syn[u]).collect();
        self.solve_mwpm_with_weights(&defects, base_flip, &edge_w)
    }

    /// Approximate resident heap memory footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.det_to_prim.len() * std::mem::size_of::<usize>()
            + self.det_to_dual.len() * std::mem::size_of::<usize>()
            + self.he_probs.len() * (std::mem::size_of::<f64>() * 2 + std::mem::size_of::<f32>() + std::mem::size_of::<u64>() + 2)
            + self.check_vars.len() * std::mem::size_of::<u32>()
            + self.var_checks.len() * std::mem::size_of::<u32>() * 2
            + self.prim_adj_edge.len() * std::mem::size_of::<u32>() * 2
            + self.prim_edge_obs_masks.len() * std::mem::size_of::<u64>()
    }

    /// Multi-observable (`u64`, up to 64 logical observables) CSR Belief-Matching decoder.
    pub fn decode_shot_multi_csr(
        &self,
        syndrome: &[bool],
        bp_ws: &mut BpWorkspace,
        mwpm_ws: &mut MwpmWorkspace,
    ) -> u64 {
        self.run_sum_product_bp_csr(syndrome, bp_ws);

        let np = self.num_prim;
        mwpm_ws.eff_syn.fill(0);
        for d in 0..self.num_detectors {
            let pd = self.det_to_prim[d];
            if pd != usize::MAX && syndrome[d] {
                mwpm_ws.eff_syn[pd] = 1;
            }
        }

        let mut base_mask = 0u64;
        for (ei, pe) in self.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f32;
            for &he_idx in &pe.hyperedge_indices {
                let llr = bp_ws.avg_llr[he_idx].clamp(-10.0, 10.0);
                prod_tanh *= fast_tanh_f32(0.5 * llr);
            }
            let llr_comb = 2.0 * fast_atanh_f32(prod_tanh);
            if llr_comb < 0.0 {
                mwpm_ws.eff_syn[pe.u] ^= 1;
                if pe.v != BOUNDARY_NODE {
                    mwpm_ws.eff_syn[pe.v] ^= 1;
                }
                base_mask ^= pe.obs_mask;
                mwpm_ws.edge_w[ei] = (-llr_comb).max(1e-4);
            } else {
                mwpm_ws.edge_w[ei] = llr_comb.max(1e-4);
            }
        }

        let defects: Vec<usize> = (0..np).filter(|&u| mwpm_ws.eff_syn[u] != 0).collect();
        let m = defects.len();
        if m == 0 {
            return base_mask;
        }

        let b_idx = np;
        let mut pair_d = vec![vec![1e9f32; m]; m];
        let mut pair_m = vec![vec![0u64; m]; m];
        let mut bnd_d = vec![1e9f32; m];
        let mut bnd_m = vec![0u64; m];
        let mut dist = vec![1e9f32; np + 1];
        let mut mask_arr = vec![0u64; np + 1];
        let mut is_target = vec![0u8; np + 1];
        let mut heap: BinaryHeap<(std::cmp::Reverse<u32>, usize, u64)> = BinaryHeap::with_capacity(128);

        for i in 0..m {
            let src = defects[i];
            is_target.fill(0);
            is_target[b_idx] = 1;
            let mut rem = 1usize;
            for j in (i + 1)..m {
                if is_target[defects[j]] == 0 {
                    is_target[defects[j]] = 1;
                    rem += 1;
                }
            }
            dist.fill(1e9f32);
            mask_arr.fill(0);
            dist[src] = 0.0;
            heap.clear();
            heap.push((std::cmp::Reverse(0.0f32.to_bits()), src, 0u64));
            while let Some((std::cmp::Reverse(cbits), node, cmask)) = heap.pop() {
                let cost = f32::from_bits(cbits);
                if cost > dist[node] {
                    continue;
                }
                if is_target[node] != 0 {
                    is_target[node] = 0;
                    rem -= 1;
                    if rem == 0 {
                        break;
                    }
                }
                if node == b_idx {
                    continue;
                }
                let s = self.prim_adj_ptr[node] as usize;
                let e = self.prim_adj_ptr[node + 1] as usize;
                for idx in s..e {
                    let ei = self.prim_adj_edge[idx] as usize;
                    let nxt = self.prim_adj_nbr[idx] as usize;
                    let nc = cost + mwpm_ws.edge_w[ei];
                    if nc < dist[nxt] {
                        dist[nxt] = nc;
                        let nm = cmask ^ self.prim_edge_obs_masks[ei];
                        mask_arr[nxt] = nm;
                        heap.push((std::cmp::Reverse(nc.to_bits()), nxt, nm));
                    }
                }
            }
            bnd_d[i] = dist[b_idx];
            bnd_m[i] = mask_arr[b_idx];
            pair_d[i][i] = 0.0;
            for j in (i + 1)..m {
                let dst = defects[j];
                pair_d[i][j] = dist[dst];
                pair_d[j][i] = dist[dst];
                pair_m[i][j] = mask_arr[dst];
                pair_m[j][i] = mask_arr[dst];
            }
        }

        let partner = solve_surface_code_mwpm(&pair_d, &bnd_d);
        for i in 0..m {
            match partner[i] {
                None => base_mask ^= bnd_m[i],
                Some(j) if i < j => base_mask ^= pair_m[i][j],
                _ => {}
            }
        }
        base_mask
    }
}
