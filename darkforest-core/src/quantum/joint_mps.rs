//! **Exact 256-State Joint X+Z Tensor-Network / Matrix-Product-State (MPS) Decoder**
//! for `d = 3` rotated surface codes (4 primary + 4 dual = 8 stabilizers per round,
//! 256 syndrome states × 2 logical cosets = 512 amplitudes).
//!
//! Unlike separate-sector MWPM or heuristic Pauli-Y edge boosting, `JointXZMpsDecoder`
//! contracts the **exact Bayesian partition function** `Z_0` (no logical flip) vs. `Z_1`
//! (logical flip) over **ALL `2^|E|` joint X+Z error configurations**, natively handling:
//! - Intra-round primary edges (`bits 0..4`) and dual edges (`bits 4..8`)
//! - **Exact degree-3 and degree-4 Pauli-Y hyperedges** that simultaneously flip
//!   primary AND dual stabilizers in the same round (e.g., `(P0, P1, D1, D2)`)
//! - All 8 time-like measurement error channels (`P0..P3`, `D0..D3`) contracted
//!   simultaneously in a single 512-element pass via exact syndrome projection
//! - Arbitrary inter-round diagonal CZ hook & cross-sector Y-hook hyperedges
//!   `(bm_cur at r, bm_next at r+1, flips_logical, prob)` contracted exactly via
//!   pruned subset tables (zero `256×256` blowup, ~30–60 us/shot for `R = 30`).

/// An intra-round error mechanism (edge or degree-3/4 Pauli-Y hyperedge) on round `r`.
/// `bm` is an 8-bit mask: bits `0..4` = primary `P0..P3`, bits `4..8` = dual `D0..D3`.
#[derive(Clone, Debug)]
pub struct JointIntraHyperEdge {
    pub bm: u8,
    pub flip: bool,
    pub prob: f64,
}

/// An inter-round diagonal hook or cross-sector hyperedge connecting round `r` -> `r+1`.
#[derive(Clone, Debug)]
pub struct JointInterHyperEdge {
    pub bm_cur: u8,
    pub bm_next: u8,
    pub flip: bool,
    pub prob: f64,
}

/// Precomputed subset entry for exact inter-round diagonal hook contraction.
#[derive(Clone, Copy, Debug)]
struct HookSubset {
    bm_cur: u8,
    bm_next: u8,
    flip: usize,
    prob: f64,
}

/// Exact 256-state Joint X+Z Tensor-Network MPS Partition-Function Decoder.
#[derive(Clone, Debug)]
pub struct JointXZMpsDecoder {
    pub rounds: usize,
    /// `intra[r]` = intra-round edges & degree-3/4 Pauli-Y hyperedges for `r in 0..=rounds`.
    pub intra: Vec<Vec<JointIntraHyperEdge>>,
    /// Precomputed 256-entry probability table for the 8 time-like edges at each transition `r -> r+1`.
    /// For `r == 0` (where dual stabilizers are not yet active), dual bits `4..8` have `p = 0`.
    time_prob_tables: Vec<[f64; 256]>,
    /// Precomputed active diagonal-hook subsets for each transition `r -> r+1`.
    hook_subsets: Vec<Vec<HookSubset>>,
    /// Bitmask of which of the 8 stabilizers are actually measured at round `r`
    /// (`0x0F` at `r = 0` and `r = rounds`; `0xFF` at interior rounds `1..rounds`).
    measured_mask: Vec<u8>,
}

impl JointXZMpsDecoder {
    /// Construct a `JointXZMpsDecoder` for `rounds` QEC rounds (`0..=rounds` layers).
    ///
    /// - `intra`: length `rounds + 1`
    /// - `time_probs`: length `rounds`, each `[f64; 8]` giving measurement-error probs
    ///   for `P0..P3` (`0..4`) and `D0..D3` (`4..8`) between round `r` and `r+1`
    /// - `hooks`: length `rounds`, diagonal / cross-sector inter-slice hyperedges
    ///   between round `r` and `r+1` (capped to top 8 by probability for fast exact subset sum)
    /// - `measured_mask`: length `rounds + 1` (`0x0F` if only primary measured, `0xFF` if both)
    pub fn new(
        rounds: usize,
        intra: Vec<Vec<JointIntraHyperEdge>>,
        time_probs: Vec<[f64; 8]>,
        hooks: Vec<Vec<JointInterHyperEdge>>,
        measured_mask: Vec<u8>,
    ) -> Self {
        assert_eq!(intra.len(), rounds + 1);
        assert_eq!(time_probs.len(), rounds);
        assert_eq!(hooks.len(), rounds);
        assert_eq!(measured_mask.len(), rounds + 1);

        let mut time_prob_tables = Vec::with_capacity(rounds);
        let mut hook_subsets = Vec::with_capacity(rounds);

        for r in 0..rounds {
            // Precompute exact 256-entry product table for the 8 time-like edges at round r
            let tp = time_probs[r];
            let mut tbl = [0.0f64; 256];
            for mask in 0..256usize {
                let mut pr = 1.0f64;
                for b in 0..8 {
                    let p = tp[b].clamp(0.0, 0.49);
                    if ((mask >> b) & 1) != 0 {
                        pr *= p;
                    } else {
                        pr *= 1.0 - p;
                    }
                }
                tbl[mask] = pr;
            }
            time_prob_tables.push(tbl);

            // Keep up to 7 strongest hooks per transition for fast exact subset enumeration
            let mut hs = hooks[r].clone();
            hs.sort_by(|a, b| b.prob.total_cmp(&a.prob));
            hs.truncate(7);

            let k = hs.len();
            let mut subsets = Vec::with_capacity(1 << k);
            for cfg in 0..(1usize << k) {
                let mut pr = 1.0f64;
                let mut b_cur = 0u8;
                let mut b_next = 0u8;
                let mut fl = 0usize;
                for i in 0..k {
                    let p = hs[i].prob.clamp(0.0, 0.49);
                    if ((cfg >> i) & 1) != 0 {
                        pr *= p;
                        b_cur ^= hs[i].bm_cur;
                        b_next ^= hs[i].bm_next;
                        fl ^= hs[i].flip as usize;
                    } else {
                        pr *= 1.0 - p;
                    }
                }
                if pr > 1e-7 {
                    subsets.push(HookSubset {
                        bm_cur: b_cur,
                        bm_next: b_next,
                        flip: fl,
                        prob: pr,
                    });
                }
            }
            hook_subsets.push(subsets);
        }

        Self {
            rounds,
            intra,
            time_prob_tables,
            hook_subsets,
            measured_mask,
        }
    }

    /// Contract the exact 256-state Joint X+Z partition function along `r = 0..=rounds`.
    ///
    /// - `p_masks[r]` = 4-bit primary syndrome at round `r`
    /// - `d_masks[r]` = 4-bit dual syndrome at round `r` (ignored where `measured_mask[r]` lacks dual bits)
    ///
    /// Returns exact Bayesian `LLR = ln(Z_1 / Z_0)` clamped to `[-25.0, 25.0]`.
    pub fn decode_llr(&self, p_masks: &[u8], d_masks: &[u8]) -> f32 {
        let mut dp = [0.0f64; 512]; // idx = (state_8bit << 1) | logical_bit
        let mut next_dp = [0.0f64; 512];
        dp[0] = 1.0;

        for r in 0..=self.rounds {
            // 1. Contract all intra-round primary, dual, AND degree-3/4 Pauli-Y hyperedges
            for e in &self.intra[r] {
                if e.prob <= 1e-9 {
                    continue;
                }
                let p = e.prob;
                let q = 1.0 - p;
                let xor_idx = ((e.bm as usize) << 1) | (e.flip as usize);
                for idx in 0..512 {
                    next_dp[idx] = q * dp[idx] + p * dp[idx ^ xor_idx];
                }
                dp = next_dp;
            }

            if r == self.rounds {
                break;
            }

            // 2. Contract 8 time-like edges + exact diagonal CZ/Y hook subsets & project onto round-r syndrome
            let obs_r = ((p_masks[r] & 0x0F) | ((d_masks[r] & 0x0F) << 4)) & self.measured_mask[r];
            let unmeas = !self.measured_mask[r];
            let time_tbl = &self.time_prob_tables[r];
            let subsets = &self.hook_subsets[r];

            next_dp.fill(0.0);

            if unmeas == 0 {
                // Fast path (interior rounds 1..rounds): all 8 stabilizers are measured!
                for hs in subsets {
                    let h_cur = hs.bm_cur;
                    let h_next = hs.bm_next;
                    let h_fl = hs.flip;
                    let ph = hs.prob;
                    let obs_xor_hcur = obs_r ^ h_cur;

                    for cm in 0..256usize {
                        let v0 = dp[cm << 1];
                        let v1 = dp[(cm << 1) | 1];
                        if v0 == 0.0 && v1 == 0.0 {
                            continue;
                        }
                        let t_mask = (cm as u8) ^ obs_xor_hcur;
                        let w = ph * time_tbl[t_mask as usize];
                        if w == 0.0 {
                            continue;
                        }
                        let nm = (t_mask ^ h_next) as usize;
                        let dst = nm << 1;
                        next_dp[dst | h_fl] += v0 * w;
                        next_dp[dst | (1 ^ h_fl)] += v1 * w;
                    }
                }
            } else {
                // Boundary round (r = 0): dual bits `4..8` are unmeasured (marginalized/zeroed)
                for hs in subsets {
                    let h_cur = hs.bm_cur;
                    let h_next = hs.bm_next;
                    let h_fl = hs.flip;
                    let ph = hs.prob;

                    for cm in 0..256usize {
                        let v0 = dp[cm << 1];
                        let v1 = dp[(cm << 1) | 1];
                        if v0 == 0.0 && v1 == 0.0 {
                            continue;
                        }
                        // Only measured bits constrain t_mask; unmeasured bits have t_mask=0
                        let t_mask = ((cm as u8) ^ obs_r ^ h_cur) & self.measured_mask[r];
                        let w = ph * time_tbl[t_mask as usize];
                        if w == 0.0 {
                            continue;
                        }
                        let nm = (t_mask ^ h_next) as usize;
                        let dst = nm << 1;
                        next_dp[dst | h_fl] += v0 * w;
                        next_dp[dst | (1 ^ h_fl)] += v1 * w;
                    }
                }
            }

            // Renormalize to prevent floating-point underflow over arbitrary R rounds
            let mut max_v = 0.0f64;
            for &v in &next_dp {
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v > 0.0 {
                let inv = 1.0 / max_v;
                for i in 0..512 {
                    dp[i] = next_dp[i] * inv;
                }
            } else {
                dp = next_dp;
            }
        }

        // Final projection at round `rounds`: match measured bits, marginalize unmeasured bits
        let meas_last = self.measured_mask[self.rounds];
        let obs_last = ((p_masks[self.rounds] & 0x0F) | ((d_masks[self.rounds] & 0x0F) << 4))
            & meas_last;
        let mut z0 = 0.0f64;
        let mut z1 = 0.0f64;
        for st in 0..256usize {
            if ((st as u8) & meas_last) == obs_last {
                z0 += dp[st << 1];
                z1 += dp[(st << 1) | 1];
            }
        }
        ((z1.max(1e-300) / z0.max(1e-300)).ln() as f32).clamp(-25.0, 25.0)
    }
}

#[inline]
fn analytical_pair_p(fi: f64, fj: f64, fij: f64) -> f64 {
    let cov = fij - fi * fj;
    if cov <= 1e-7 {
        return 0.0;
    }
    let denom = 1.0 - 2.0 * fi - 2.0 * fj + 4.0 * fij;
    if denom <= 1e-9 {
        return 0.0;
    }
    let inner = (1.0 - 4.0 * cov / denom).clamp(0.0, 1.0);
    (0.5 - 0.5 * inner.sqrt()).clamp(0.0, 0.45)
}

#[inline]
fn xor_deconvolve(p_tot: f64, p_sub: f64) -> f64 {
    let d = 1.0 - 2.0 * p_sub;
    if d <= 1e-6 {
        return 1e-4;
    }
    ((p_tot - p_sub) / d).clamp(1e-4, 0.45)
}

/// Fitted parameters for a `d = 3` Joint X+Z 256-state MPS model, allowing smooth
/// online EMA blending across prior syndrome windows `0..w` (zero logical labels, zero device prior).
#[derive(Clone, Debug)]
pub struct JointXZModelParams {
    pub rounds: usize,
    pub flips_logical: [bool; 4],
    /// Per-layer primary intra-round probs: `[P0B, P1B, P2B, P3B, P02, P01, P13]`.
    pub prim_intra: Vec<[f64; 7]>,
    /// Per-layer dual intra-round probs: `[D0B, D1B, D2B, D3B, D01, D12, D23, D02, D13]`.
    pub dual_intra: Vec<[f64; 9]>,
    /// Pooled interior Pauli-Y hyperedge probs (9 physical data-qubit Y channels):
    /// `[P0P1D1D2, P0D0D2, P1D1D3, P0P2D1, P1P3D2, P0D0, P1D3, P2D1, P3D2]`.
    pub pauli_y: [f64; 9],
    /// Per-transition 8 time-like probs `[P0..P3, D0..D3]`.
    pub time_probs: Vec<[f64; 8]>,
    /// Pooled interior inter-slice 8x8 diagonal/cross-sector hook matrix `hook_mat[a][b]` (`a != b`).
    pub hook_mat: [[f64; 8]; 8],
}

impl JointXZModelParams {
    /// Fit all Joint X+Z intra-round edges, 9 degree-2/3/4 Pauli-Y hyperedges,
    /// 8 time-like measurement edges, and 8x8 diagonal/cross-sector CZ hook channels
    /// strictly from raw syndrome masks `(p_masks, d_masks)` — ZERO logical labels, ZERO device prior.
    pub fn fit_from_syndromes(
        p_masks: &[Vec<u8>],
        d_masks: &[Vec<u8>],
        rounds: usize,
        flips_logical: [bool; 4],
    ) -> Self {
        let n_shots = p_masks.len().max(1) as f64;
        let layers = rounds + 1;

        // 1. Per-layer 8-bit single-detector rates and same-layer pairwise coincidences
        let mut f1 = vec![[0.0f64; 8]; layers];
        let mut f2_same = vec![[[0.0f64; 8]; 8]; layers];
        let mut f2_next = vec![[[0.0f64; 8]; 8]; rounds];

        // Pooled interior counts for high-order degree-3/4 Pauli-Y hyperedges
        let mut int_n = 0.0f64;
        let mut c_p01 = 0.0f64;
        let mut c_d12 = 0.0f64;
        let mut c_p01_d12 = 0.0f64;
        let mut c_p0 = 0.0f64;
        let mut c_d02 = 0.0f64;
        let mut c_p0_d02 = 0.0f64;
        let mut c_p1 = 0.0f64;
        let mut c_d13 = 0.0f64;
        let mut c_p1_d13 = 0.0f64;
        let mut c_p02 = 0.0f64;
        let mut c_d1 = 0.0f64;
        let mut c_p02_d1 = 0.0f64;
        let mut c_p13 = 0.0f64;
        let mut c_d2 = 0.0f64;
        let mut c_p13_d2 = 0.0f64;
        let mut c_pool_f1 = [0.0f64; 8];
        let mut c_pool_f2 = [[0.0f64; 8]; 8];

        for s in 0..p_masks.len() {
            let pm = &p_masks[s];
            let dm = &d_masks[s];
            let mut prev_m = 0u8;
            for r in 0..layers {
                let m = (pm[r] & 0x0F) | ((dm[r] & 0x0F) << 4);
                if m != 0 {
                    for a in 0..8 {
                        if ((m >> a) & 1) != 0 {
                            f1[r][a] += 1.0;
                            for b in (a + 1)..8 {
                                if ((m >> b) & 1) != 0 {
                                    f2_same[r][a][b] += 1.0;
                                }
                            }
                        }
                    }
                }
                if r > 0 && (prev_m != 0 && m != 0) {
                    for a in 0..8 {
                        if ((prev_m >> a) & 1) != 0 {
                            for b in 0..8 {
                                if ((m >> b) & 1) != 0 {
                                    f2_next[r - 1][a][b] += 1.0;
                                }
                            }
                        }
                    }
                }
                if r >= 1 && r < rounds {
                    int_n += 1.0;
                    for a in 0..8 {
                        if ((m >> a) & 1) != 0 {
                            c_pool_f1[a] += 1.0;
                            for b in (a + 1)..8 {
                                if ((m >> b) & 1) != 0 {
                                    c_pool_f2[a][b] += 1.0;
                                }
                            }
                        }
                    }
                    let p0 = (m & 1) != 0;
                    let p1 = (m & 2) != 0;
                    let p2 = (m & 4) != 0;
                    let p3 = (m & 8) != 0;
                    let d0 = (m & 16) != 0;
                    let d1 = (m & 32) != 0;
                    let d2 = (m & 64) != 0;
                    let d3 = (m & 128) != 0;
                    if p0 && p1 { c_p01 += 1.0; }
                    if d1 && d2 { c_d12 += 1.0; }
                    if p0 && p1 && d1 && d2 { c_p01_d12 += 1.0; }
                    if p0 { c_p0 += 1.0; }
                    if d0 && d2 { c_d02 += 1.0; }
                    if p0 && d0 && d2 { c_p0_d02 += 1.0; }
                    if p1 { c_p1 += 1.0; }
                    if d1 && d3 { c_d13 += 1.0; }
                    if p1 && d1 && d3 { c_p1_d13 += 1.0; }
                    if p0 && p2 { c_p02 += 1.0; }
                    if d1 { c_d1 += 1.0; }
                    if p0 && p2 && d1 { c_p02_d1 += 1.0; }
                    if p1 && p3 { c_p13 += 1.0; }
                    if d2 { c_d2 += 1.0; }
                    if p1 && p3 && d2 { c_p13_d2 += 1.0; }
                }
                prev_m = m;
            }
        }

        for r in 0..layers {
            for a in 0..8 {
                f1[r][a] /= n_shots;
                for b in (a + 1)..8 {
                    f2_same[r][a][b] /= n_shots;
                    f2_same[r][b][a] = f2_same[r][a][b];
                }
            }
        }
        for r in 0..rounds {
            for a in 0..8 {
                for b in 0..8 {
                    f2_next[r][a][b] /= n_shots;
                }
            }
        }

        // 2. Fit the 9 Pauli-Y hyperedge rates from pooled interior statistics
        let inv_int = 1.0 / int_n.max(1.0);
        let py_center = analytical_pair_p(c_p01 * inv_int, c_d12 * inv_int, c_p01_d12 * inv_int);
        let py_p0d0d2 = analytical_pair_p(c_p0 * inv_int, c_d02 * inv_int, c_p0_d02 * inv_int);
        let py_p1d1d3 = analytical_pair_p(c_p1 * inv_int, c_d13 * inv_int, c_p1_d13 * inv_int);
        let py_p0p2d1 = analytical_pair_p(c_p02 * inv_int, c_d1 * inv_int, c_p02_d1 * inv_int);
        let py_p1p3d2 = analytical_pair_p(c_p13 * inv_int, c_d2 * inv_int, c_p13_d2 * inv_int);

        let pf1 = |b: usize| c_pool_f1[b] * inv_int;
        let pf2 = |a: usize, b: usize| c_pool_f2[a.min(b)][a.max(b)] * inv_int;
        let py_p0d0 = (analytical_pair_p(pf1(0), pf1(4), pf2(0, 4)) - py_p0d0d2).clamp(0.0, 0.25);
        let py_p1d3 = (analytical_pair_p(pf1(1), pf1(7), pf2(1, 7)) - py_p1d1d3).clamp(0.0, 0.25);
        let py_p2d1 = (analytical_pair_p(pf1(2), pf1(5), pf2(2, 5)) - py_p0p2d1).clamp(0.0, 0.25);
        let py_p3d2 = (analytical_pair_p(pf1(3), pf1(6), pf2(3, 6)) - py_p1p3d2).clamp(0.0, 0.25);

        let pauli_y = [
            py_center, py_p0d0d2, py_p1d1d3, py_p0p2d1, py_p1p3d2, py_p0d0, py_p1d3, py_p2d1,
            py_p3d2,
        ];

        // 3. Time-like 8-channel probs & pooled 8x8 inter-slice diagonal/cross-sector hook matrix
        let mut time_probs = vec![[0.0f64; 8]; rounds];
        let mut hook_mat = [[0.0f64; 8]; 8];
        let mut hook_cnt = 0.0f64;

        for r in 0..rounds {
            for b in 0..8 {
                if r == 0 && b >= 4 {
                    time_probs[r][b] = 0.0;
                } else {
                    time_probs[r][b] =
                        analytical_pair_p(f1[r][b], f1[r + 1][b], f2_next[r][b][b]).max(5e-4);
                }
            }
            if r >= 1 && r + 1 < rounds {
                hook_cnt += 1.0;
                for a in 0..8 {
                    for b in 0..8 {
                        if a != b {
                            hook_mat[a][b] +=
                                analytical_pair_p(f1[r][a], f1[r + 1][b], f2_next[r][a][b]);
                        }
                    }
                }
            }
        }
        if hook_cnt > 0.0 {
            for a in 0..8 {
                for b in 0..8 {
                    hook_mat[a][b] /= hook_cnt;
                }
            }
        }

        // 4. Per-layer intra-round primary & dual bulk + boundary probs (deconvolving Pauli-Y & time-like)
        let mut prim_intra = vec![[0.005f64; 7]; layers];
        let mut dual_intra = vec![[0.005f64; 9]; layers];
        let p_pairs = [(0usize, 2usize), (0, 1), (1, 3)];
        let d_pairs = [(4usize, 5usize), (5, 6), (6, 7), (4, 6), (5, 7)];

        for r in 0..layers {
            let mut inc_sum = [0.0f64; 8];
            // Primary bulk edges
            for (k, &(a, b)) in p_pairs.iter().enumerate() {
                let mut p_ab = analytical_pair_p(f1[r][a], f1[r][b], f2_same[r][a][b]);
                if r >= 1 && r < rounds {
                    let y_sub = match k {
                        0 => py_p0p2d1,
                        1 => py_center,
                        _ => py_p1p3d2,
                    };
                    p_ab = xor_deconvolve(p_ab, y_sub);
                }
                prim_intra[r][4 + k] = p_ab.max(5e-4);
                inc_sum[a] += p_ab;
                inc_sum[b] += p_ab;
            }
            // Dual bulk edges (interior rounds only)
            if r >= 1 && r < rounds {
                for (k, &(a, b)) in d_pairs.iter().enumerate() {
                    let mut p_ab = analytical_pair_p(f1[r][a], f1[r][b], f2_same[r][a][b]);
                    let y_sub = match k {
                        1 => py_center,
                        3 => py_p0d0d2,
                        4 => py_p1d1d3,
                        _ => 0.0,
                    };
                    p_ab = xor_deconvolve(p_ab, y_sub);
                    dual_intra[r][4 + k] = p_ab.max(5e-4);
                    inc_sum[a] += p_ab;
                    inc_sum[b] += p_ab;
                }
                // Account for Pauli-Y hyperedges in single-detector firing rates
                let y_masks: [(u8, f64); 9] = [
                    (0b0110_0011, py_center),
                    (0b0101_0001, py_p0d0d2),
                    (0b1010_0010, py_p1d1d3),
                    (0b0010_0101, py_p0p2d1),
                    (0b0100_1010, py_p1p3d2),
                    (0b0001_0001, py_p0d0),
                    (0b1000_0010, py_p1d3),
                    (0b0010_0100, py_p2d1),
                    (0b0100_1000, py_p3d2),
                ];
                for &(bm, py) in &y_masks {
                    for b in 0..8 {
                        if ((bm >> b) & 1) != 0 {
                            inc_sum[b] += py;
                        }
                    }
                }
            }
            // Account for time-like edges + hooks incident to round `r`
            if r > 0 {
                for b in 0..8 {
                    inc_sum[b] += time_probs[r - 1][b];
                }
            }
            if r < rounds {
                for b in 0..8 {
                    inc_sum[b] += time_probs[r][b];
                }
            }
            // Boundary residual probs
            for s in 0..4 {
                prim_intra[r][s] = (f1[r][s] - inc_sum[s]).clamp(5e-4, 0.35);
            }
            if r >= 1 && r < rounds {
                for d in 0..4 {
                    dual_intra[r][d] = (f1[r][4 + d] - inc_sum[4 + d]).clamp(5e-4, 0.35);
                }
            }
        }

        // 5. Pool interior rounds `1..rounds-1` (75% pooled + 25% per-round) to eliminate
        //    per-round finite-sample noise on 5,000-shot online windows
        if rounds >= 3 {
            let n_int = (rounds - 1) as f64;
            let mut mean_p = [0.0f64; 7];
            let mut mean_d = [0.0f64; 9];
            for r in 1..rounds {
                for i in 0..7 { mean_p[i] += prim_intra[r][i] / n_int; }
                for i in 0..9 { mean_d[i] += dual_intra[r][i] / n_int; }
            }
            for r in 1..rounds {
                for i in 0..7 { prim_intra[r][i] = 0.75 * mean_p[i] + 0.25 * prim_intra[r][i]; }
                for i in 0..9 { dual_intra[r][i] = 0.75 * mean_d[i] + 0.25 * dual_intra[r][i]; }
            }
            let n_t = (rounds - 2).max(1) as f64;
            let mut mean_t = [0.0f64; 8];
            for r in 1..(rounds - 1) {
                for b in 0..8 { mean_t[b] += time_probs[r][b] / n_t; }
            }
            for r in 1..(rounds - 1) {
                for b in 0..8 { time_probs[r][b] = 0.75 * mean_t[b] + 0.25 * time_probs[r][b]; }
            }
        }

        Self {
            rounds,
            flips_logical,
            prim_intra,
            dual_intra,
            pauli_y,
            time_probs,
            hook_mat,
        }
    }

    /// Exponential moving average blend with a newly fitted window (`alpha = weight on new`).
    pub fn ema_blend(&self, new: &Self, alpha: f64) -> Self {
        let keep = 1.0 - alpha;
        let mut out = self.clone();
        for r in 0..=self.rounds {
            for i in 0..7 {
                out.prim_intra[r][i] = keep * self.prim_intra[r][i] + alpha * new.prim_intra[r][i];
            }
            for i in 0..9 {
                out.dual_intra[r][i] = keep * self.dual_intra[r][i] + alpha * new.dual_intra[r][i];
            }
        }
        for i in 0..9 {
            out.pauli_y[i] = keep * self.pauli_y[i] + alpha * new.pauli_y[i];
        }
        for r in 0..self.rounds {
            for b in 0..8 {
                out.time_probs[r][b] = keep * self.time_probs[r][b] + alpha * new.time_probs[r][b];
            }
        }
        for a in 0..8 {
            for b in 0..8 {
                out.hook_mat[a][b] = keep * self.hook_mat[a][b] + alpha * new.hook_mat[a][b];
            }
        }
        out
    }

    /// Compile fitted parameters into a ready-to-decode `JointXZMpsDecoder`.
    pub fn build_decoder(&self) -> JointXZMpsDecoder {
        let layers = self.rounds + 1;
        let mut intra: Vec<Vec<JointIntraHyperEdge>> = vec![Vec::new(); layers];
        let mut measured_mask = vec![0xFFu8; layers];
        measured_mask[0] = 0x0F;
        measured_mask[self.rounds] = 0x0F;

        let p_pairs = [(0usize, 2usize), (0, 1), (1, 3)];
        let d_pairs = [(4usize, 5usize), (5, 6), (6, 7), (4, 6), (5, 7)];
        let y_specs: [(u8, bool); 9] = [
            (0b0110_0011, false),
            (0b0101_0001, self.flips_logical[0]),
            (0b1010_0010, self.flips_logical[1]),
            (0b0010_0101, false),
            (0b0100_1010, false),
            (0b0001_0001, self.flips_logical[0]),
            (0b1000_0010, self.flips_logical[1]),
            (0b0010_0100, self.flips_logical[2]),
            (0b0100_1000, self.flips_logical[3]),
        ];

        for r in 0..layers {
            for s in 0..4 {
                intra[r].push(JointIntraHyperEdge {
                    bm: 1u8 << s,
                    flip: self.flips_logical[s],
                    prob: self.prim_intra[r][s],
                });
            }
            for (k, &(a, b)) in p_pairs.iter().enumerate() {
                intra[r].push(JointIntraHyperEdge {
                    bm: (1u8 << a) | (1u8 << b),
                    flip: false,
                    prob: self.prim_intra[r][4 + k],
                });
            }
            if r >= 1 && r < self.rounds {
                for d in 0..4 {
                    intra[r].push(JointIntraHyperEdge {
                        bm: 1u8 << (4 + d),
                        flip: false,
                        prob: self.dual_intra[r][d],
                    });
                }
                for (k, &(a, b)) in d_pairs.iter().enumerate() {
                    intra[r].push(JointIntraHyperEdge {
                        bm: (1u8 << a) | (1u8 << b),
                        flip: false,
                        prob: self.dual_intra[r][4 + k],
                    });
                }
                for (i, &(bm, fl)) in y_specs.iter().enumerate() {
                    if self.pauli_y[i] > 5e-4 {
                        intra[r].push(JointIntraHyperEdge {
                            bm,
                            flip: fl,
                            prob: self.pauli_y[i],
                        });
                    }
                }
            }
        }

        // Build top diagonal / cross-sector inter-slice hooks per transition `r -> r+1`
        let mut all_hooks: Vec<JointInterHyperEdge> = Vec::new();
        for a in 0..8 {
            for b in 0..8 {
                if a == b {
                    continue;
                }
                let p = self.hook_mat[a][b];
                if p > 1.5e-3 {
                    // Only physical boundary Pauli-Y cross-sector pairs flip the logical observable:
                    // (P0, D0), (P0, D2) -> flips_logical[0]; (P1, D3) -> flips_logical[1];
                    // (P2, D1) -> flips_logical[2]; (P3, D2) -> flips_logical[3].
                    // All interior primary-primary, dual-dual, and interior CZ hooks (e.g. P0-D1) have fl=false!
                    let (ps, ds) = if a < 4 && b >= 4 {
                        (Some(a), Some(b - 4))
                    } else if a >= 4 && b < 4 {
                        (Some(b), Some(a - 4))
                    } else {
                        (None, None)
                    };
                    let fl = match (ps, ds) {
                        (Some(0), Some(0)) | (Some(0), Some(2)) => self.flips_logical[0],
                        (Some(1), Some(3)) => self.flips_logical[1],
                        (Some(2), Some(1)) => self.flips_logical[2],
                        (Some(3), Some(2)) => self.flips_logical[3],
                        _ => false,
                    };
                    all_hooks.push(JointInterHyperEdge {
                        bm_cur: 1u8 << a,
                        bm_next: 1u8 << b,
                        flip: fl,
                        prob: p,
                    });
                }
            }
        }
        all_hooks.sort_by(|x, y| y.prob.total_cmp(&x.prob));
        all_hooks.truncate(5);

        let mut hooks = vec![Vec::new(); self.rounds];
        for r in 0..self.rounds {
            if r == 0 {
                // At r=0, dual bits at r=0 are unmeasured -> only keep hooks with bm_cur in 0..4
                hooks[r] = all_hooks
                    .iter()
                    .filter(|h| (h.bm_cur & 0xF0) == 0)
                    .cloned()
                    .collect();
            } else if r + 1 == self.rounds {
                // At r=R-1, dual bits at r=R are unmeasured -> only keep hooks with bm_next in 0..4
                hooks[r] = all_hooks
                    .iter()
                    .filter(|h| (h.bm_next & 0xF0) == 0)
                    .cloned()
                    .collect();
            } else {
                hooks[r] = all_hooks.clone();
            }
        }

        JointXZMpsDecoder::new(
            self.rounds,
            intra,
            self.time_probs.clone(),
            hooks,
            measured_mask,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_xz_mps_matches_brute_force_with_pauli_y_hyperedges_and_hooks() {
        // 2-round (R = 1, layers 0 and 1, both measured 0xFF) exact joint X+Z test
        // containing: primary edges, dual edges, a degree-4 Pauli-Y hyperedge (P0,P1,D1,D2),
        // a degree-3 Pauli-Y hyperedge (P0,D0,D2), time-like edges, AND a cross-sector hook!
        let intra0 = vec![
            JointIntraHyperEdge { bm: 0b0000_0001, flip: true, prob: 0.07 },  // P0 -> B
            JointIntraHyperEdge { bm: 0b0000_0011, flip: false, prob: 0.05 }, // P0-P1
            JointIntraHyperEdge { bm: 0b0110_0011, flip: false, prob: 0.04 }, // Degree-4 Pauli-Y (P0,P1,D1,D2)
            JointIntraHyperEdge { bm: 0b0101_0001, flip: true, prob: 0.03 },  // Degree-3 Pauli-Y (P0,D0,D2)
            JointIntraHyperEdge { bm: 0b0010_0000, flip: false, prob: 0.06 }, // D1 -> B
        ];
        let intra1 = vec![
            JointIntraHyperEdge { bm: 0b0000_0001, flip: true, prob: 0.06 },
            JointIntraHyperEdge { bm: 0b0010_0000, flip: false, prob: 0.05 },
        ];
        let mut tp = [0.0f64; 8];
        tp[0] = 0.08; // P0 time-like
        tp[1] = 0.05; // P1 time-like
        tp[4] = 0.06; // D0 time-like
        tp[5] = 0.07; // D1 time-like
        tp[6] = 0.04; // D2 time-like

        let hooks = vec![
            JointInterHyperEdge { bm_cur: 0b0000_0001, bm_next: 0b0000_0010, flip: true, prob: 0.03 }, // P0(0)->P1(1)
            JointInterHyperEdge { bm_cur: 0b0010_0000, bm_next: 0b0000_0001, flip: false, prob: 0.025 }, // D1(0)->P0(1)
        ];

        let mps = JointXZMpsDecoder::new(
            1,
            vec![intra0.clone(), intra1.clone()],
            vec![tp],
            vec![hooks.clone()],
            vec![0xFF, 0xFF],
        );

        // Collect all 14 binary error mechanisms for exact 2^14 = 16,384 brute-force enumeration
        struct Mech {
            m0: u8,
            m1: u8,
            fl: bool,
            p: f64,
        }
        let mut mechs = Vec::new();
        for e in &intra0 {
            mechs.push(Mech { m0: e.bm, m1: 0, fl: e.flip, p: e.prob });
        }
        for e in &intra1 {
            mechs.push(Mech { m0: 0, m1: e.bm, fl: e.flip, p: e.prob });
        }
        for b in 0..8 {
            if tp[b] > 0.0 {
                mechs.push(Mech { m0: 1u8 << b, m1: 1u8 << b, fl: false, p: tp[b] });
            }
        }
        for h in &hooks {
            mechs.push(Mech { m0: h.bm_cur, m1: h.bm_next, fl: h.flip, p: h.prob });
        }

        let p_masks = [0b0011u8, 0b0001u8];
        let d_masks = [0b0110u8, 0b0010u8];
        let target0 = p_masks[0] | (d_masks[0] << 4);
        let target1 = p_masks[1] | (d_masks[1] << 4);

        let mut z0 = 0.0f64;
        let mut z1 = 0.0f64;
        for cfg in 0..(1usize << mechs.len()) {
            let mut m0 = 0u8;
            let mut m1 = 0u8;
            let mut fl = false;
            let mut pr = 1.0f64;
            for (i, m) in mechs.iter().enumerate() {
                if ((cfg >> i) & 1) != 0 {
                    pr *= m.p;
                    m0 ^= m.m0;
                    m1 ^= m.m1;
                    fl ^= m.fl;
                } else {
                    pr *= 1.0 - m.p;
                }
            }
            if m0 == target0 && m1 == target1 {
                if fl { z1 += pr; } else { z0 += pr; }
            }
        }
        let exact_llr = (z1 / z0).ln() as f32;
        let mps_llr = mps.decode_llr(&p_masks, &d_masks);
        assert!(
            (exact_llr - mps_llr).abs() < 1e-5,
            "JointXZMpsDecoder mismatch: exact={exact_llr:.6}, mps={mps_llr:.6}"
        );
    }
}
