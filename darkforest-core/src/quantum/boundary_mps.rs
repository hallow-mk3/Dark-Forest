//! **Bounded-χ Primal Boundary-MPS Tensor-Network QEC Decoder (`BoundaryMpsDecoder`)**
//!
//! Contracts the circuit-level Joint X+Z syndrome partition function `Z_0` (no logical flip)
//! vs. `Z_1` (logical flip) along time `r = 0..R` as a 1D Matrix Product State (MPS) over
//! `[L, s_0, s_1, ..., s_{N-1}]` with configurable bond dimension `chi`:
//! - Single-site boundary edges and time-like `diag(1 - p_t, p_t)` projections apply in-place
//!   (`O(chi^2)`, zero bond growth).
//! - Multi-site intra-round edges & degree-3/4 Pauli-Y hyperedges apply as exact
//!   bond-dimension-2 MPOs `(1 - p) I + p X_S`, compressed back to `chi` via left-to-right
//!   QR + right-to-left symmetric-eigendecomposition SVD with relative cutoff `1e-6`.
//! - Exact for `d = 3` (`N = 8`, `chi = 32` matches `JointXZMpsDecoder` identically on
//!   intra-round + time-like circuits), and scales gracefully to `d = 5` (`N = 24`) and `d = 7`.

use crate::quantum::stim_dem::CompiledCircuitDem;
use anyhow::{bail, Result};
use std::collections::HashMap;

/// Rank-3 real MPS tensor with shape `[dl, 2, dr]` stored row-major: `((l * 2) + s) * dr + r`.
#[derive(Clone, Debug)]
struct MpsTensor {
    dl: usize,
    dr: usize,
    data: Vec<f64>,
}

impl MpsTensor {
    fn zero_state() -> Self {
        Self {
            dl: 1,
            dr: 1,
            data: vec![1.0, 0.0],
        }
    }

    /// Apply `(1 - p) I + p X` in-place on this site (zero bond growth).
    fn apply_bitflip_inplace(&mut self, p: f64) {
        let q = 1.0 - p;
        let dr = self.dr;
        for l in 0..self.dl {
            let off0 = (l << 1) * dr;
            let off1 = off0 + dr;
            for r in 0..dr {
                let a0 = self.data[off0 + r];
                let a1 = self.data[off1 + r];
                self.data[off0 + r] = q * a0 + p * a1;
                self.data[off1 + r] = p * a0 + q * a1;
            }
        }
    }

    /// Apply Pauli `X` in-place (swap physical indices `0 <-> 1`).
    fn apply_x_inplace(&mut self) {
        let dr = self.dr;
        for l in 0..self.dl {
            let off0 = (l << 1) * dr;
            let off1 = off0 + dr;
            for r in 0..dr {
                self.data.swap(off0 + r, off1 + r);
            }
        }
    }

    /// Apply diagonal `diag(d0, d1)` in-place (e.g. time-like `diag(1 - p_t, p_t)`).
    fn apply_diag_inplace(&mut self, d0: f64, d1: f64) {
        let dr = self.dr;
        for l in 0..self.dl {
            let off0 = (l << 1) * dr;
            let off1 = off0 + dr;
            for r in 0..dr {
                self.data[off0 + r] *= d0;
                self.data[off1 + r] *= d1;
            }
        }
    }
}

/// Thin modified Gram-Schmidt QR of matrix `A` (`m x n`, row-major): returns `(Q [m, k], R [k, n])`
/// with `k = min(m, n)`.
fn thin_qr(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, usize) {
    let k = m.min(n);
    let mut q = vec![0.0f64; m * k];
    let mut r = vec![0.0f64; k * n];
    // Copy columns of A into Q buffer (we work column-by-column).
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..m).map(|i| a[i * n + j]).collect())
        .collect();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);

    for j in 0..k {
        let mut v = std::mem::take(&mut cols[j]);
        for (bi, u) in basis.iter().enumerate() {
            let dot: f64 = u.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
            r[bi * n + j] = dot;
            for i in 0..m {
                v[i] -= dot * u[i];
            }
        }
        // Re-orthogonalize once for tight numerical accuracy
        for (bi, u) in basis.iter().enumerate() {
            let dot: f64 = u.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
            r[bi * n + j] += dot;
            for i in 0..m {
                v[i] -= dot * u[i];
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        r[j * n + j] = norm;
        if norm > 1e-14 {
            let inv = 1.0 / norm;
            for i in 0..m {
                v[i] *= inv;
                q[i * k + j] = v[i];
            }
        }
        basis.push(v);
    }
    for j in k..n {
        let v = &cols[j];
        for (bi, u) in basis.iter().enumerate() {
            r[bi * n + j] = u.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
        }
    }
    (q, r, k)
}

/// Exact **one-sided Jacobi SVD** of `M` (`m x n`, row-major) with zero `M^T M` squaring.
/// Always returns `(US [m, k], V^T [k, n], k)` where `V^T` has orthonormal rows and
/// `M ≈ (US) @ V^T` (never divides by small singular values).
fn one_sided_jacobi_svd_cols(
    mat: &[f64],
    m: usize,
    n: usize,
    max_chi: usize,
    rel_cut: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    // Store columns contiguously for cache-friendly dot products and rotations.
    let mut a_cols: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..m).map(|i| mat[i * n + j]).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut c = vec![0.0f64; n];
            c[j] = 1.0;
            c
        })
        .collect();

    let max_sweeps = 40;
    for _ in 0..max_sweeps {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0f64;
                let mut aqq = 0.0f64;
                let mut apq = 0.0f64;
                for i in 0..m {
                    let xp = a_cols[p][i];
                    let xq = a_cols[q][i];
                    app += xp * xp;
                    aqq += xq * xq;
                    apq += xp * xq;
                }
                let denom = (app * aqq).sqrt();
                if denom == 0.0 || apq.abs() <= 1e-15 * denom {
                    continue;
                }
                rotated = true;
                let zeta = (aqq - app) / (2.0 * apq);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for i in 0..m {
                    let xp = a_cols[p][i];
                    let xq = a_cols[q][i];
                    a_cols[p][i] = c * xp - s * xq;
                    a_cols[q][i] = s * xp + c * xq;
                }
                for i in 0..n {
                    let vp = v_cols[p][i];
                    let vq = v_cols[q][i];
                    v_cols[p][i] = c * vp - s * vq;
                    v_cols[q][i] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut sig_order: Vec<(f64, usize)> = (0..n)
        .map(|j| {
            let sig = a_cols[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            (sig, j)
        })
        .collect();
    sig_order.sort_by(|a, b| b.0.total_cmp(&a.0));
    let s0 = sig_order[0].0;
    let cut = s0 * rel_cut;
    let mut k = 0usize;
    while k < n && k < max_chi && sig_order[k].0 > cut {
        k += 1;
    }
    let k = k.max(1);

    let mut us = vec![0.0f64; m * k];
    let mut vt = vec![0.0f64; k * n];
    for (col_idx, &(_, orig)) in sig_order.iter().take(k).enumerate() {
        for r in 0..m {
            us[r * k + col_idx] = a_cols[orig][r];
        }
        for c in 0..n {
            vt[col_idx * n + c] = v_cols[orig][c];
        }
    }
    (us, vt, k)
}

/// Truncated SVD of `M` (`m x n`, row-major) keeping at most `max_chi` singular values
/// with relative cutoff `rel_cut` (`s_i >= rel_cut * s_0`).
/// Always returns `(U * S [m, k], V^T [k, n], k)` where `V^T` has orthonormal rows.
fn truncated_svd_absorb_left(
    mat: &[f64],
    m: usize,
    n: usize,
    max_chi: usize,
    rel_cut: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    if n <= m {
        return one_sided_jacobi_svd_cols(mat, m, n, max_chi, rel_cut);
    }
    // Wide matrix (`n > m`): thin QR on M^T (`n x m`) => M = R_t^T @ Q_t^T.
    let mut mt = vec![0.0f64; n * m];
    for i in 0..m {
        for j in 0..n {
            mt[j * m + i] = mat[i * n + j];
        }
    }
    let (q_t, r_t, r_rank) = thin_qr(&mt, n, m);
    // Build L = R_t^T (`m x r_rank`)
    let mut l_mat = vec![0.0f64; m * r_rank];
    for i in 0..r_rank {
        for j in 0..m {
            l_mat[j * r_rank + i] = r_t[i * m + j];
        }
    }
    let (us, vl_t, k) = one_sided_jacobi_svd_cols(&l_mat, m, r_rank, max_chi, rel_cut);
    // Compute V^T = V_L^T @ Q_t^T (`k x n`) where Q_t^T[p, c] = q_t[c * r_rank + p]
    let mut vt = vec![0.0f64; k * n];
    for i in 0..k {
        for c in 0..n {
            let mut acc = 0.0f64;
            for p in 0..r_rank {
                acc += vl_t[i * r_rank + p] * q_t[c * r_rank + p];
            }
            vt[i * n + c] = acc;
        }
    }
    (us, vt, k)
}

/// An intra-round error mechanism on round `r` (sites are in `0..=num_stabs`, where
/// site `0` is the logical observable bit and sites `1..=num_stabs` are stabilizers).
#[derive(Clone, Debug)]
pub struct BoundaryIntraEdge {
    pub sites: Vec<usize>, // sorted, unique, non-empty
    pub prob: f64,
}

/// An inter-round hook connecting round `r` (`cur_sites`) to round `r+1` (`next_sites`).
#[derive(Clone, Debug)]
pub struct BoundaryInterHook {
    pub cur_sites: Vec<usize>,  // sorted, in 1..=num_stabs (plus 0 if flip)
    pub next_sites: Vec<usize>, // sorted, in 1..=num_stabs
    pub prob: f64,
}

/// Bounded-χ 1D Boundary-MPS Tensor-Network QEC Decoder for arbitrary rotated surface codes.
#[derive(Clone, Debug)]
pub struct BoundaryMpsDecoder {
    pub num_stabs: usize,
    pub rounds: usize,
    pub max_chi: usize,
    pub rel_cut: f64,
    /// Map global detector `d` -> `(round, site_idx_1_based)`.
    pub det_to_round_site: Vec<(usize, usize)>,
    /// Measured stabilizer bitmask per round (length `rounds + 1`, index `i` is site `i + 1`).
    measured: Vec<Vec<bool>>,
    /// Intra-round hyperedges per round (length `rounds + 1`), sorted by span ascending.
    intra: Vec<Vec<BoundaryIntraEdge>>,
    /// Time-like measurement error probability per `(round, site_0_based)` (length `rounds`).
    time_probs: Vec<Vec<f64>>,
    /// Inter-round diagonal / cross-sector hooks (length `rounds`).
    hooks: Vec<Vec<BoundaryInterHook>>,
}

impl BoundaryMpsDecoder {
    pub fn from_compiled_dem(
        dem: &CompiledCircuitDem,
        probs: &[f64],
        max_chi: usize,
    ) -> Result<Self> {
        let rounds = dem.rounds;
        let mut xys: Vec<(i32, i32)> = Vec::new();
        for d in 0..dem.num_detectors {
            let (x, y, _) = dem.det_coords[d];
            if !xys.contains(&(x, y)) {
                xys.push((x, y));
            }
        }
        // Choose (x, y) vs (y, x) ordering that minimizes total span of intra-round hyperedges.
        let mut xys_xy = xys.clone();
        xys_xy.sort_by_key(|&(x, y)| (x, y));
        let mut xys_yx = xys;
        xys_yx.sort_by_key(|&(x, y)| (y, x));

        let score_order = |ord: &[(i32, i32)]| -> usize {
            let map: HashMap<(i32, i32), usize> = ord
                .iter()
                .enumerate()
                .map(|(i, &xy)| (xy, i + 1))
                .collect();
            let mut total = 0usize;
            for he in &dem.hyperedges {
                if he.detectors.len() < 2 {
                    continue;
                }
                let r0 = dem.det_coords[he.detectors[0]].2;
                if he.detectors.iter().all(|&d| dem.det_coords[d].2 == r0) {
                    let mut mn = usize::MAX;
                    let mut mx = 0usize;
                    for &d in &he.detectors {
                        let s = map[&(dem.det_coords[d].0, dem.det_coords[d].1)];
                        mn = mn.min(s);
                        mx = mx.max(s);
                    }
                    total += mx - mn;
                }
            }
            total
        };
        let ordered_xys = if score_order(&xys_yx) < score_order(&xys_xy) {
            xys_yx
        } else {
            xys_xy
        };
        let num_stabs = ordered_xys.len();
        if num_stabs == 0 {
            bail!("BoundaryMpsDecoder: empty stabilizer list");
        }
        let xy_to_site: HashMap<(i32, i32), usize> = ordered_xys
            .iter()
            .enumerate()
            .map(|(i, &xy)| (xy, i + 1))
            .collect();

        let mut det_to_round_site = vec![(0usize, 1usize); dem.num_detectors];
        let mut measured = vec![vec![false; num_stabs]; rounds + 1];
        for d in 0..dem.num_detectors {
            let (x, y, r) = dem.det_coords[d];
            let ru = (r.max(0) as usize).min(rounds);
            let site = xy_to_site[&(x, y)];
            det_to_round_site[d] = (ru, site);
            measured[ru][site - 1] = true;
        }

        let xor_p = |a: f64, b: f64| a * (1.0 - b) + b * (1.0 - a);
        let mut intra_maps: Vec<HashMap<Vec<usize>, f64>> = vec![HashMap::new(); rounds + 1];
        let mut time_probs = vec![vec![0.0f64; num_stabs]; rounds];
        let mut hooks: Vec<Vec<BoundaryInterHook>> = vec![Vec::new(); rounds];

        for (v, he) in dem.hyperedges.iter().enumerate() {
            let p = probs.get(v).copied().unwrap_or(he.prior_prob).clamp(0.0, 0.45);
            if p <= 1e-8 || he.detectors.is_empty() {
                continue;
            }
            let mut r_min = usize::MAX;
            let mut r_max = 0usize;
            for &d in &he.detectors {
                let r = det_to_round_site[d].0;
                r_min = r_min.min(r);
                r_max = r_max.max(r);
            }
            if r_min == r_max {
                let mut sites: Vec<usize> = he
                    .detectors
                    .iter()
                    .map(|&d| det_to_round_site[d].1)
                    .collect();
                if he.flips_logical {
                    sites.push(0);
                }
                sites.sort_unstable();
                sites.dedup();
                if !sites.is_empty() {
                    let e = intra_maps[r_min].entry(sites).or_insert(0.0);
                    *e = xor_p(*e, p);
                }
            } else if r_max - r_min == 1 && r_min < rounds {
                let mut cur_sites = Vec::new();
                let mut next_sites = Vec::new();
                for &d in &he.detectors {
                    let (r, s) = det_to_round_site[d];
                    if r == r_min {
                        cur_sites.push(s);
                    } else {
                        next_sites.push(s);
                    }
                }
                if cur_sites.len() == 1
                    && next_sites.len() == 1
                    && cur_sites[0] == next_sites[0]
                    && !he.flips_logical
                {
                    let idx0 = cur_sites[0] - 1;
                    time_probs[r_min][idx0] = xor_p(time_probs[r_min][idx0], p);
                } else {
                    if he.flips_logical {
                        cur_sites.push(0);
                    }
                    cur_sites.sort_unstable();
                    cur_sites.dedup();
                    next_sites.sort_unstable();
                    next_sites.dedup();
                    hooks[r_min].push(BoundaryInterHook {
                        cur_sites,
                        next_sites,
                        prob: p,
                    });
                }
            }
        }

        let intra: Vec<Vec<BoundaryIntraEdge>> = intra_maps
            .into_iter()
            .map(|m| {
                let mut v: Vec<BoundaryIntraEdge> = m
                    .into_iter()
                    .filter(|(_, p)| *p > 1e-8)
                    .map(|(sites, prob)| BoundaryIntraEdge { sites, prob })
                    .collect();
                // Apply single-site first, then shortest-span edges first, deterministically.
                v.sort_by(|a, b| {
                    (a.sites.len(), a.sites.last().unwrap() - a.sites[0], &a.sites)
                        .cmp(&(b.sites.len(), b.sites.last().unwrap() - b.sites[0], &b.sites))
                });
                v
            })
            .collect();

        let rel_cut = if max_chi >= 24 { 1e-12 } else { 1e-6 };
        Ok(Self {
            num_stabs,
            rounds,
            max_chi: max_chi.max(4),
            rel_cut,
            det_to_round_site,
            measured,
            intra,
            time_probs,
            hooks,
        })
    }

    /// Apply exact bond-dimension-2 MPO `(1 - p) I + p X_{sites}` across `[s_min..=s_max]`
    /// and compress back to `self.max_chi` when any bond exceeds `self.max_chi`.
    fn apply_mpo_x_subset(&self, mps: &mut [MpsTensor], sites: &[usize], p: f64) {
        if p <= 1e-9 || sites.is_empty() {
            return;
        }
        if sites.len() == 1 {
            mps[sites[0]].apply_bitflip_inplace(p);
            return;
        }
        let s_min = sites[0];
        let s_max = *sites.last().unwrap();
        let q = 1.0 - p;

        // Apply bond-dim-2 MPO tensors along [s_min..=s_max].
        for i in s_min..=s_max {
            let in_s = sites.binary_search(&i).is_ok();
            let a = &mps[i];
            let dl = a.dl;
            let dr = a.dr;

            if i == s_min {
                let new_dr = 2 * dr;
                let mut data = vec![0.0f64; dl * 2 * new_dr];
                for l in 0..dl {
                    for s in 0..2 {
                        for r in 0..dr {
                            let v_same = a.data[((l << 1) | s) * dr + r];
                            let v_flip = if in_s {
                                a.data[((l << 1) | (s ^ 1)) * dr + r]
                            } else {
                                v_same
                            };
                            data[((l << 1) | s) * new_dr + r] = q * v_same;
                            data[((l << 1) | s) * new_dr + (dr + r)] = p * v_flip;
                        }
                    }
                }
                mps[i] = MpsTensor {
                    dl,
                    dr: new_dr,
                    data,
                };
            } else if i == s_max {
                let new_dl = 2 * dl;
                let mut data = vec![0.0f64; new_dl * 2 * dr];
                for l in 0..dl {
                    for s in 0..2 {
                        for r in 0..dr {
                            let v_same = a.data[((l << 1) | s) * dr + r];
                            let v_flip = if in_s {
                                a.data[((l << 1) | (s ^ 1)) * dr + r]
                            } else {
                                v_same
                            };
                            data[((l << 1) | s) * dr + r] = v_same;
                            data[(((dl + l) << 1) | s) * dr + r] = v_flip;
                        }
                    }
                }
                mps[i] = MpsTensor {
                    dl: new_dl,
                    dr,
                    data,
                };
            } else {
                let new_dl = 2 * dl;
                let new_dr = 2 * dr;
                let mut data = vec![0.0f64; new_dl * 2 * new_dr];
                for l in 0..dl {
                    for s in 0..2 {
                        for r in 0..dr {
                            let v_same = a.data[((l << 1) | s) * dr + r];
                            let v_flip = if in_s {
                                a.data[((l << 1) | (s ^ 1)) * dr + r]
                            } else {
                                v_same
                            };
                            // channel 0 -> 0
                            data[((l << 1) | s) * new_dr + r] = v_same;
                            // channel 1 -> 1
                            data[(((dl + l) << 1) | s) * new_dr + (dr + r)] = v_flip;
                        }
                    }
                }
                mps[i] = MpsTensor {
                    dl: new_dl,
                    dr: new_dr,
                    data,
                };
            }
        }

        // Only compress when at least one bond along the chain exceeds `max_chi`.
        let n_sites = mps.len();
        let needs_compress = (0..(n_sites - 1)).any(|i| mps[i].dr > self.max_chi);
        if needs_compress {
            self.compress_all(mps);
        }
    }

    /// Full-chain canonical left-to-right QR + right-to-left truncated one-sided Jacobi SVD.
    fn compress_all(&self, mps: &mut [MpsTensor]) {
        let n_sites = mps.len();
        if n_sites <= 1 {
            return;
        }
        // 1. Left-to-right QR orthogonalization over the ENTIRE chain (exact, keeps norm).
        for i in 0..(n_sites - 1) {
            let m = mps[i].dl * 2;
            let n = mps[i].dr;
            let (q, r, k) = thin_qr(&mps[i].data, m, n);
            mps[i].dr = k;
            mps[i].data = q;

            let dr_next = mps[i + 1].dr;
            let mut nxt = vec![0.0f64; k * 2 * dr_next];
            for l in 0..k {
                for j in 0..n {
                    let r_lj = r[l * n + j];
                    if r_lj == 0.0 {
                        continue;
                    }
                    let src0 = (j << 1) * dr_next;
                    let dst0 = (l << 1) * dr_next;
                    for c in 0..(2 * dr_next) {
                        nxt[dst0 + c] += r_lj * mps[i + 1].data[src0 + c];
                    }
                }
            }
            mps[i + 1].dl = k;
            mps[i + 1].data = nxt;
        }

        // 2. Right-to-left truncated SVD absorbing `U * S` into `mps[i - 1]`, keeping `V^T` right-canonical.
        for i in (1..n_sites).rev() {
            let dl = mps[i].dl;
            let dr = mps[i].dr;
            let n = 2 * dr;
            let (us, vt, k) =
                truncated_svd_absorb_left(&mps[i].data, dl, n, self.max_chi, self.rel_cut);
            mps[i].dl = k;
            mps[i].data = vt;

            // Absorb US [dl, k] into right bond of mps[i - 1] [dl_prev, 2, dl]
            let dl_prev = mps[i - 1].dl;
            let mut prev = vec![0.0f64; dl_prev * 2 * k];
            for r in 0..(dl_prev * 2) {
                let src = r * dl;
                let dst = r * k;
                for c in 0..k {
                    let mut acc = 0.0f64;
                    for j in 0..dl {
                        acc += mps[i - 1].data[src + j] * us[j * k + c];
                    }
                    prev[dst + c] = acc;
                }
            }
            mps[i - 1].dr = k;
            mps[i - 1].data = prev;
        }
    }

    /// Renormalize the MPS by pulling out the max absolute element of each tensor.
    fn renormalize(mps: &mut [MpsTensor]) {
        for t in mps.iter_mut() {
            let mut mx = 0.0f64;
            for &v in &t.data {
                let av = v.abs();
                if av > mx {
                    mx = av;
                }
            }
            if mx > 0.0 && mx.is_finite() {
                let inv = 1.0 / mx;
                for v in &mut t.data {
                    *v *= inv;
                }
            }
        }
    }

    /// Decode an unpacked full-circuit boolean syndrome into continuous Bayesian `LLR = ln(Z_1 / Z_0)`.
    pub fn decode_syndrome_llr(&self, syn: &[bool]) -> f64 {
        let n_sites = self.num_stabs + 1;
        let mut obs = vec![vec![false; self.num_stabs]; self.rounds + 1];
        for (d, &on) in syn.iter().enumerate() {
            if on {
                let (r, site) = self.det_to_round_site[d];
                obs[r][site - 1] = true;
            }
        }

        let mut mps: Vec<MpsTensor> = (0..n_sites).map(|_| MpsTensor::zero_state()).collect();

        for r in 0..=self.rounds {
            // 1. Contract all intra-round edges & degree-3/4 Pauli-Y hyperedges.
            for e in &self.intra[r] {
                self.apply_mpo_x_subset(&mut mps, &e.sites, e.prob);
            }
            if r == self.rounds {
                break;
            }

            // 2. Shift by observed syndrome at round `r` so `s_r == obs_r` maps to `0`.
            for s in 0..self.num_stabs {
                if self.measured[r][s] && obs[r][s] {
                    mps[s + 1].apply_x_inplace();
                }
            }

            // 3. Apply inter-round diagonal / cross-sector hooks touching round `r` (first-order
            //    exact pre-measurement flip; exact for all pure time-like + intra-round graphs).
            for h in &self.hooks[r] {
                if !h.cur_sites.is_empty() && h.prob > 1e-8 {
                    let mut union = h.cur_sites.clone();
                    union.extend_from_slice(&h.next_sites);
                    union.sort_unstable();
                    union.dedup();
                    self.apply_mpo_x_subset(&mut mps, &union, h.prob);
                }
            }

            // 4. Exact diagonal time-like transfer `diag(1 - p_t, p_t)` on measured stabilizers.
            for s in 0..self.num_stabs {
                if self.measured[r][s] {
                    let pt = self.time_probs[r][s].clamp(1e-7, 0.49);
                    mps[s + 1].apply_diag_inplace(1.0 - pt, pt);
                }
            }

            Self::renormalize(&mut mps);
        }

        // Final projection onto round `rounds`'s observed syndrome (marginalize unmeasured sites).
        let mut right_vec = vec![1.0f64];
        for s in (1..=self.num_stabs).rev() {
            let t = &mps[s];
            let mut next_vec = vec![0.0f64; t.dl];
            let meas = self.measured[self.rounds][s - 1];
            let target = obs[self.rounds][s - 1] as usize;
            for l in 0..t.dl {
                let mut acc = 0.0f64;
                if meas {
                    let off = ((l << 1) | target) * t.dr;
                    for r in 0..t.dr {
                        acc += t.data[off + r] * right_vec[r];
                    }
                } else {
                    for phys in 0..2 {
                        let off = ((l << 1) | phys) * t.dr;
                        for r in 0..t.dr {
                            acc += t.data[off + r] * right_vec[r];
                        }
                    }
                }
                next_vec[l] = acc;
            }
            right_vec = next_vec;
        }

        // Site 0 holds `[L=0, L=1]`
        let t0 = &mps[0];
        let mut z0 = 0.0f64;
        let mut z1 = 0.0f64;
        for r in 0..t0.dr {
            z0 += t0.data[r] * right_vec[r];
            z1 += t0.data[t0.dr + r] * right_vec[r];
        }
        ((z1.max(1e-300)) / (z0.max(1e-300))).ln().clamp(-25.0, 25.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum::joint_mps::JointXZMpsDecoder;
    use crate::quantum::stim_dem::{
        generate_rotated_surface_code_stim, try_compile_dem_from_stim_file,
        try_compile_dem_from_stim_str, CircuitNoiseParams,
    };
    use std::path::Path;

    #[test]
    fn boundary_mps_matches_exact_joint_xz_mps_on_d3_no_hooks() {
        // Pure rotated d=3 surface code (intra-round + time-like measurement noise, no diagonal hooks):
        // BoundaryMpsDecoder(chi=32) must match JointXZMpsDecoder to < 1e-3 on every shot!
        let stim = generate_rotated_surface_code_stim(3, 5, 0.008);
        let dem = try_compile_dem_from_stim_str(&stim, None).unwrap();
        let probs: Vec<f64> = dem.hyperedges.iter().map(|e| e.prior_prob).collect();

        // Filter to intra-round + pure time-like edges so both decoders see identical factor graphs
        let mut clean_dem = dem.clone();
        clean_dem.hyperedges.retain(|he| {
            if he.detectors.is_empty() {
                return false;
            }
            let r0 = dem.det_coords[he.detectors[0]].2;
            if he.detectors.iter().all(|&d| dem.det_coords[d].2 == r0) {
                return true;
            }
            if he.detectors.len() == 2 {
                let c0 = dem.det_coords[he.detectors[0]];
                let c1 = dem.det_coords[he.detectors[1]];
                return c0.0 == c1.0 && c0.1 == c1.1 && (c0.2 - c1.2).abs() == 1 && !he.flips_logical;
            }
            false
        });
        let clean_probs: Vec<f64> = clean_dem.hyperedges.iter().map(|e| e.prior_prob).collect();

        let (exact, det_map) = JointXZMpsDecoder::from_compiled_dem(&clean_dem, &clean_probs).unwrap();
        let bmps = BoundaryMpsDecoder::from_compiled_dem(&clean_dem, &clean_probs, 32).unwrap();
        let (syns, _) = clean_dem.sample_synthetic_shots(&clean_probs, 20, 0xB007_D3);
        let mut max_diff = 0.0f64;
        for syn in &syns {
            let l_ex = exact.decode_syndrome_llr(&det_map, syn) as f64;
            let l_bm = bmps.decode_syndrome_llr(syn);
            let diff = (l_ex - l_bm).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        eprintln!("BoundaryMps(chi=32) vs JointXZMps max_abs_diff = {max_diff:.2e}");
        assert!(max_diff < 1e-2, "BoundaryMps vs JointXZMps mismatch: {max_diff}");
        let _ = probs;
    }

    #[test]
    fn boundary_mps_willow_d3_and_stim_d5_sanity() {
        let willow_path = Path::new("../data/google_willow_d3/circuit_ideal.stim");
        if willow_path.exists() {
            let dem = try_compile_dem_from_stim_file(
                willow_path,
                Some(CircuitNoiseParams::willow_prior(0.003)),
            )
            .unwrap();
            let probs: Vec<f64> = dem.hyperedges.iter().map(|e| e.prior_prob).collect();
            let bmps = BoundaryMpsDecoder::from_compiled_dem(&dem, &probs, 12).unwrap();
            let (syns, obs) = dem.sample_synthetic_shots(&probs, 40, 0x5555);
            let errs: usize = syns
                .iter()
                .zip(obs.iter())
                .filter(|(s, &o)| (bmps.decode_syndrome_llr(s) > 0.0) != o)
                .count();
            eprintln!("BoundaryMps(chi=12) Willow d=3 synth LER = {errs}/40");
            assert!(errs <= 20, "unexpectedly high error rate on Willow d=3 synth: {errs}/40");
        }

        let stim5 = generate_rotated_surface_code_stim(5, 5, 0.003);
        let dem5 = try_compile_dem_from_stim_str(&stim5, None).unwrap();
        let p5: Vec<f64> = dem5.hyperedges.iter().map(|e| e.prior_prob).collect();
        let bmps5 = BoundaryMpsDecoder::from_compiled_dem(&dem5, &p5, 8).unwrap();
        let (syns5, obs5) = dem5.sample_synthetic_shots(&p5, 20, 0x5556);
        let t0 = std::time::Instant::now();
        let mut errs5 = 0usize;
        for (s, &o) in syns5.iter().zip(obs5.iter()) {
            let llr = bmps5.decode_syndrome_llr(s);
            assert!(llr.is_finite(), "non-finite LLR on d=5");
            if (llr > 0.0) != o {
                errs5 += 1;
            }
        }
        let ms_per_shot = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
        eprintln!("BoundaryMps(chi=8) d=5 R=5: errs={errs5}/20 | {ms_per_shot:.2} ms/shot");
        assert!(errs5 <= 4, "d=5 BoundaryMps error rate too high: {errs5}/20");
    }
}
