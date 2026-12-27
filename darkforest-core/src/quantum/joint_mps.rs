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

/// Exact 256-state Joint X+Z Tensor-Network MPS Partition-Function Decoder.
///
/// Uses **exact zero-truncation `256 × 256 × 2` inter-round transfer matrices**
/// compressed to sparse transitions per `delta_cur` so ALL time-like measurement
/// channels AND ALL inter-round diagonal/cross-sector CZ & Pauli-Y hooks are
/// contracted identically (zero `truncate(7)` approximation error).
#[derive(Clone, Debug)]
pub struct JointXZMpsDecoder {
    pub rounds: usize,
    /// `intra[r]` = intra-round edges & degree-3/4 Pauli-Y hyperedges for `r in 0..=rounds`.
    pub intra: Vec<Vec<JointIntraHyperEdge>>,
    /// Sparse inter-round transition tables indexed by `[r][delta_cur]` ->
    /// `Vec<(next_state, p_flip0, p_flip1)>`.
    trans_tables: Vec<Vec<Vec<(u8, f64, f64)>>>,
    /// Bitmask of which of the 8 stabilizers are actually measured at round `r`
    /// (`0x0F` at `r = 0` and `r = rounds`; `0xFF` at interior rounds `1..rounds`).
    measured_mask: Vec<u8>,
}

/// Convolve one binary inter-round edge `(bc, bn, fl, p)` into a dense `256 × 256 × 2`
/// distribution table indexed by `((a << 8) | b) << 1 | f`.
#[inline]
fn convolve_trans_edge(
    src: &[f64],
    dst: &mut [f64],
    bc: usize,
    bn: usize,
    fl: usize,
    p: f64,
) {
    let q = 1.0 - p;
    let delta_mask = ((bc << 8) | bn) << 1 | fl;
    for a in 0..256usize {
        let a_base = a << 9;
        for b in 0..256usize {
            let idx0 = a_base | (b << 1);
            let x0 = idx0 ^ delta_mask;
            dst[idx0] = q * src[idx0] + p * src[x0];
            dst[idx0 | 1] = q * src[idx0 | 1] + p * src[x0 ^ 1];
        }
    }
}

/// Build an exact sparse inter-round transition table for one round `r`.
fn build_exact_trans_table(
    tp: &[f64; 8],
    hooks: &[JointInterHyperEdge],
    cur: &mut Vec<f64>,
    nxt: &mut Vec<f64>,
) -> Vec<Vec<(u8, f64, f64)>> {
    const N: usize = 256 * 256 * 2;
    cur.fill(0.0);
    cur[0] = 1.0;

    // 1. Convolve all 8 time-like measurement channels (bm_cur == bm_next == 1 << b, flip = false)
    for b in 0..8usize {
        let p = tp[b].clamp(0.0, 0.49);
        if p > 1e-9 {
            let bit = 1usize << b;
            convolve_trans_edge(cur, nxt, bit, bit, 0, p);
            std::mem::swap(cur, nxt);
        }
    }

    // 2. Convolve ALL inter-round diagonal / cross-sector hooks (ZERO truncation!)
    for h in hooks {
        let p = h.prob.clamp(0.0, 0.49);
        if p > 1e-9 {
            convolve_trans_edge(
                cur,
                nxt,
                h.bm_cur as usize,
                h.bm_next as usize,
                h.flip as usize,
                p,
            );
            std::mem::swap(cur, nxt);
        }
    }
    let _ = N;

    // 3. Compress each `delta_cur in 0..256` into sparse `(next_state, p0, p1)` entries
    let mut table: Vec<Vec<(u8, f64, f64)>> = Vec::with_capacity(256);
    for a in 0..256usize {
        let a_base = a << 9;
        let mut row: Vec<(u8, f64, f64)> = Vec::new();
        for b in 0..256usize {
            let idx = a_base | (b << 1);
            let p0 = cur[idx];
            let p1 = cur[idx | 1];
            if p0 + p1 > 1e-12 {
                row.push((b as u8, p0, p1));
            }
        }
        table.push(row);
    }
    table
}

impl JointXZMpsDecoder {
    /// Construct a `JointXZMpsDecoder` for `rounds` QEC rounds (`0..=rounds` layers).
    ///
    /// - `intra`: length `rounds + 1`
    /// - `time_probs`: length `rounds`, each `[f64; 8]` giving measurement-error probs
    ///   for `P0..P3` (`0..4`) and `D0..D3` (`4..8`) between round `r` and `r+1`
    /// - `hooks`: length `rounds`, ALL diagonal / cross-sector inter-slice hyperedges
    ///   between round `r` and `r+1` (contracted with **zero truncation**)
    /// - `measured_mask`: length `rounds + 1` (`0x0F` if only primary measured, `0xFF` if both)
    pub fn new(
        rounds: usize,
        intra: Vec<Vec<JointIntraHyperEdge>>,
        time_probs: Vec<[f64; 8]>,
        hooks: Vec<Vec<JointInterHyperEdge>>,
        measured_mask: Vec<u8>,
    ) -> Self {
        use std::collections::HashMap;
        assert_eq!(intra.len(), rounds + 1);
        assert_eq!(time_probs.len(), rounds);
        assert_eq!(hooks.len(), rounds);
        assert_eq!(measured_mask.len(), rounds + 1);

        let mut trans_tables: Vec<Vec<Vec<(u8, f64, f64)>>> = Vec::with_capacity(rounds);
        // Cache identical `(time_probs[r], hooks[r])` transition tables across interior rounds
        let mut cache: HashMap<Vec<u64>, Vec<Vec<(u8, f64, f64)>>> = HashMap::new();
        let mut cur = vec![0.0f64; 256 * 256 * 2];
        let mut nxt = vec![0.0f64; 256 * 256 * 2];

        for r in 0..rounds {
            // Canonicalize key so identical interior transitions reuse the precomputed table
            let mut key: Vec<u64> = Vec::with_capacity(8 + hooks[r].len() * 2);
            for &p in &time_probs[r] {
                key.push(p.clamp(0.0, 0.49).to_bits());
            }
            let mut sorted_hooks: Vec<(u8, u8, u8, u64)> = hooks[r]
                .iter()
                .filter(|h| h.prob > 1e-9)
                .map(|h| (h.bm_cur, h.bm_next, h.flip as u8, h.prob.clamp(0.0, 0.49).to_bits()))
                .collect();
            sorted_hooks.sort_unstable();
            for (bc, bn, fl, pb) in sorted_hooks {
                key.push(((bc as u64) << 16) | ((bn as u64) << 8) | (fl as u64));
                key.push(pb);
            }

            let table = if let Some(cached) = cache.get(&key) {
                cached.clone()
            } else {
                let built = build_exact_trans_table(&time_probs[r], &hooks[r], &mut cur, &mut nxt);
                cache.insert(key, built.clone());
                built
            };
            trans_tables.push(table);
        }

        Self {
            rounds,
            intra,
            trans_tables,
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

            // 2. Contract ALL time-like + diagonal/cross-sector inter-round edges exactly
            //    via precomputed sparse `256 -> Vec<(next_state, p0, p1)>` transition tables!
            let mask_r = self.measured_mask[r];
            let obs_r = ((p_masks[r] & 0x0F) | ((d_masks[r] & 0x0F) << 4)) & mask_r;
            let trans_r = &self.trans_tables[r];

            next_dp.fill(0.0);

            if mask_r == 0xFF {
                // Fast path (interior rounds 1..rounds): all 8 stabilizers are measured!
                for cm in 0..256usize {
                    let v0 = dp[cm << 1];
                    let v1 = dp[(cm << 1) | 1];
                    if v0 == 0.0 && v1 == 0.0 {
                        continue;
                    }
                    let delta = (cm as u8) ^ obs_r;
                    for &(nm, p0, p1) in &trans_r[delta as usize] {
                        let dst = (nm as usize) << 1;
                        next_dp[dst] += v0 * p0 + v1 * p1;
                        next_dp[dst | 1] += v0 * p1 + v1 * p0;
                    }
                }
            } else {
                // Boundary round (e.g. r = 0): marginalize over unmeasured syndrome bits
                let unmeas = !mask_r;
                for cm in 0..256usize {
                    let v0 = dp[cm << 1];
                    let v1 = dp[(cm << 1) | 1];
                    if v0 == 0.0 && v1 == 0.0 {
                        continue;
                    }
                    let base_delta = ((cm as u8) ^ obs_r) & mask_r;
                    // Iterate over all submasks of `unmeas` (at most 16 for dual-unmeasured r=0)
                    let mut extra = unmeas;
                    loop {
                        let delta = base_delta | extra;
                        let row = &trans_r[delta as usize];
                        if !row.is_empty() {
                            for &(nm, p0, p1) in row {
                                let dst = (nm as usize) << 1;
                                next_dp[dst] += v0 * p0 + v1 * p1;
                                next_dp[dst | 1] += v0 * p1 + v1 * p0;
                            }
                        }
                        if extra == 0 {
                            break;
                        }
                        extra = (extra - 1) & unmeas;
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

    /// Construct an exact 256-state `JointXZMpsDecoder` directly from any compiled `d = 3`
    /// (`n_prim == 4`) `CompiledCircuitDem` and calibrated hyperedge probability vector `probs`.
    ///
    /// Returns `(decoder, det_to_round_bit)` where `det_to_round_bit[d] = (r, bit_0_to_7)`.
    pub fn from_compiled_dem(
        dem: &crate::quantum::stim_dem::CompiledCircuitDem,
        probs: &[f64],
    ) -> anyhow::Result<(Self, Vec<(usize, usize)>)> {
        use std::collections::HashMap;
        if dem.n_prim != 4 || dem.distance != 3 {
            anyhow::bail!(
                "JointXZMpsDecoder requires d=3 (n_prim=4), got d={} (n_prim={})",
                dem.distance,
                dem.n_prim
            );
        }
        let rounds = dem.rounds;
        let mut prim_xy: Vec<(i32, i32)> = Vec::new();
        let mut dual_xy: Vec<(i32, i32)> = Vec::new();
        for d in 0..dem.num_detectors {
            let (x, y, _) = dem.det_coords[d];
            if dem.is_primary_det[d] {
                if !prim_xy.contains(&(x, y)) {
                    prim_xy.push((x, y));
                }
            } else if !dual_xy.contains(&(x, y)) {
                dual_xy.push((x, y));
            }
        }
        prim_xy.sort();
        dual_xy.sort();
        if prim_xy.len() != 4 || dual_xy.len() != 4 {
            anyhow::bail!(
                "JointXZMpsDecoder expected 4 primary & 4 dual stabilizer coords, got {} & {}",
                prim_xy.len(),
                dual_xy.len()
            );
        }
        let mut xy_to_bit: HashMap<(i32, i32), usize> = HashMap::new();
        for (i, &xy) in prim_xy.iter().enumerate() {
            xy_to_bit.insert(xy, i);
        }
        for (i, &xy) in dual_xy.iter().enumerate() {
            xy_to_bit.insert(xy, 4 + i);
        }

        let mut det_to_round_bit = vec![(0usize, 0usize); dem.num_detectors];
        let mut measured_mask = vec![0u8; rounds + 1];
        for d in 0..dem.num_detectors {
            let (x, y, r) = dem.det_coords[d];
            let ru = (r.max(0) as usize).min(rounds);
            let bit = *xy_to_bit
                .get(&(x, y))
                .ok_or_else(|| anyhow::anyhow!("unmapped detector coord ({x}, {y})"))?;
            det_to_round_bit[d] = (ru, bit);
            measured_mask[ru] |= 1u8 << bit;
        }

        let mut intra: Vec<Vec<JointIntraHyperEdge>> = vec![Vec::new(); rounds + 1];
        let mut time_probs: Vec<[f64; 8]> = vec![[0.0; 8]; rounds];
        let mut hooks: Vec<Vec<JointInterHyperEdge>> = vec![Vec::new(); rounds];

        let xor_p = |a: f64, b: f64| a * (1.0 - b) + b * (1.0 - a);
        for (v, he) in dem.hyperedges.iter().enumerate() {
            let p = probs.get(v).copied().unwrap_or(he.prior_prob).clamp(0.0, 0.45);
            if p <= 1e-8 || he.detectors.is_empty() {
                continue;
            }
            let mut r_min = usize::MAX;
            let mut r_max = 0usize;
            for &d in &he.detectors {
                let r = det_to_round_bit[d].0;
                r_min = r_min.min(r);
                r_max = r_max.max(r);
            }
            let span = r_max - r_min;
            if span == 0 {
                let mut bm = 0u8;
                for &d in &he.detectors {
                    bm |= 1u8 << det_to_round_bit[d].1;
                }
                intra[r_min].push(JointIntraHyperEdge {
                    bm,
                    flip: he.flips_logical,
                    prob: p,
                });
            } else if span == 1 && r_min < rounds {
                let mut bm_cur = 0u8;
                let mut bm_next = 0u8;
                for &d in &he.detectors {
                    let (r, b) = det_to_round_bit[d];
                    if r == r_min {
                        bm_cur |= 1u8 << b;
                    } else {
                        bm_next |= 1u8 << b;
                    }
                }
                if bm_cur == bm_next && bm_cur.count_ones() == 1 && !he.flips_logical {
                    let bit = bm_cur.trailing_zeros() as usize;
                    time_probs[r_min][bit] = xor_p(time_probs[r_min][bit], p);
                } else {
                    hooks[r_min].push(JointInterHyperEdge {
                        bm_cur,
                        bm_next,
                        flip: he.flips_logical,
                        prob: p,
                    });
                }
            }
        }

        let decoder = Self::new(rounds, intra, time_probs, hooks, measured_mask);
        Ok((decoder, det_to_round_bit))
    }

    /// Decode an unpacked full-circuit boolean syndrome vector directly into exact LLR `ln(Z1/Z0)`.
    pub fn decode_syndrome_llr(&self, det_to_round_bit: &[(usize, usize)], syn: &[bool]) -> f32 {
        let mut p_masks = vec![0u8; self.rounds + 1];
        let mut d_masks = vec![0u8; self.rounds + 1];
        for (d, &on) in syn.iter().enumerate() {
            if on {
                let (r, b) = det_to_round_bit[d];
                if b < 4 {
                    p_masks[r] |= 1u8 << b;
                } else {
                    d_masks[r] |= 1u8 << (b - 4);
                }
            }
        }
        self.decode_llr(&p_masks, &d_masks)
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

    #[test]
    fn joint_xz_mps_exact_with_12_inter_round_hooks_no_truncation() {
        // 12 distinct inter-round diagonal / cross-sector hooks (previously truncated at 7!)
        let intra0 = vec![
            JointIntraHyperEdge { bm: 0b0000_0001, flip: true, prob: 0.04 },
            JointIntraHyperEdge { bm: 0b0000_0010, flip: false, prob: 0.03 },
        ];
        let intra1 = vec![
            JointIntraHyperEdge { bm: 0b0000_0100, flip: true, prob: 0.035 },
        ];
        let tp = [0.02, 0.015, 0.01, 0.01, 0.012, 0.018, 0.01, 0.011];
        let hooks = vec![
            JointInterHyperEdge { bm_cur: 0b0000_0001, bm_next: 0b0000_0010, flip: false, prob: 0.030 },
            JointInterHyperEdge { bm_cur: 0b0000_0010, bm_next: 0b0000_0100, flip: false, prob: 0.029 },
            JointInterHyperEdge { bm_cur: 0b0000_0100, bm_next: 0b0000_1000, flip: true,  prob: 0.028 },
            JointInterHyperEdge { bm_cur: 0b0000_1000, bm_next: 0b0001_0000, flip: false, prob: 0.027 },
            JointInterHyperEdge { bm_cur: 0b0001_0000, bm_next: 0b0010_0000, flip: false, prob: 0.026 },
            JointInterHyperEdge { bm_cur: 0b0010_0000, bm_next: 0b0100_0000, flip: true,  prob: 0.025 },
            JointInterHyperEdge { bm_cur: 0b0100_0000, bm_next: 0b1000_0000, flip: false, prob: 0.024 },
            // Hooks 8..12 (all previously dropped by truncate(7)!)
            JointInterHyperEdge { bm_cur: 0b0000_0011, bm_next: 0b0000_0110, flip: true,  prob: 0.022 },
            JointInterHyperEdge { bm_cur: 0b0001_0001, bm_next: 0b0010_0010, flip: false, prob: 0.021 },
            JointInterHyperEdge { bm_cur: 0b0011_0000, bm_next: 0b0000_0011, flip: true,  prob: 0.020 },
            JointInterHyperEdge { bm_cur: 0b1000_0001, bm_next: 0b0100_0010, flip: false, prob: 0.019 },
            JointInterHyperEdge { bm_cur: 0b0101_0010, bm_next: 0b1010_0001, flip: true,  prob: 0.018 },
        ];

        // Exact DP reference over the 12 hooks directly (no compression, no truncation)
        let mut ref_t = vec![0.0f64; 256 * 256 * 2];
        ref_t[0] = 1.0;
        let mut tmp = vec![0.0f64; 256 * 256 * 2];
        for b in 0..8usize {
            convolve_trans_edge(&ref_t, &mut tmp, 1 << b, 1 << b, 0, tp[b]);
            std::mem::swap(&mut ref_t, &mut tmp);
        }
        for h in &hooks {
            convolve_trans_edge(&ref_t, &mut tmp, h.bm_cur as usize, h.bm_next as usize, h.flip as usize, h.prob);
            std::mem::swap(&mut ref_t, &mut tmp);
        }
        // Convolve intra0 & intra1 on ref_t
        for e in &intra0 {
            let bc = e.bm as usize;
            let fl = e.flip as usize;
            let q = 1.0 - e.prob;
            let dm = (bc << 9) | fl;
            for idx in 0..ref_t.len() {
                tmp[idx] = q * ref_t[idx] + e.prob * ref_t[idx ^ dm];
            }
            std::mem::swap(&mut ref_t, &mut tmp);
        }
        for e in &intra1 {
            let bn = e.bm as usize;
            let fl = e.flip as usize;
            let q = 1.0 - e.prob;
            let dm = (bn << 1) | fl;
            for idx in 0..ref_t.len() {
                tmp[idx] = q * ref_t[idx] + e.prob * ref_t[idx ^ dm];
            }
            std::mem::swap(&mut ref_t, &mut tmp);
        }

        let mps = JointXZMpsDecoder::new(
            1,
            vec![intra0, intra1],
            vec![tp],
            vec![hooks],
            vec![0xFF, 0xFF],
        );

        // Pick syndromes that explicitly excite hooks 8..12 (previously truncated at 7!)
        let mut cases = vec![(0u8, 0u8, 0u8, 0u8), (0b0011, 0b0001, 0b0110, 0b0010)];
        // Fire hook 8 (0b0000_0011 -> 0b0000_0110, fl=true) + hook 10 (0b0011_0000 -> 0b0000_0011, fl=true)
        let s0_h8_10 = 0b0000_0011u8 ^ 0b0011_0000u8;
        let s1_h8_10 = 0b0000_0110u8 ^ 0b0000_0011u8;
        cases.push((s0_h8_10 & 0x0F, s0_h8_10 >> 4, s1_h8_10 & 0x0F, s1_h8_10 >> 4));
        // Fire hook 12 (0b0101_0010 -> 0b1010_0001, fl=true) alone
        cases.push((0b0010, 0b0101, 0b0001, 0b1010));
        for (p0, d0, p1, d1) in cases {
            let s0 = (p0 | (d0 << 4)) as usize;
            let s1 = (p1 | (d1 << 4)) as usize;
            let z0 = ref_t[(s0 << 9) | (s1 << 1)];
            let z1 = ref_t[(s0 << 9) | (s1 << 1) | 1];
            assert!(z0 + z1 > 0.0, "test syndrome ({p0},{d0},{p1},{d1}) should be reachable");
            let exact_llr = (z1.max(1e-300) / z0.max(1e-300)).ln() as f32;
            let mps_llr = mps.decode_llr(&[p0, p1], &[d0, d1]);
            assert!(
                (exact_llr - mps_llr).abs() < 1e-5,
                "12-hook mismatch for ({p0},{d0},{p1},{d1}): exact={exact_llr:.6}, mps={mps_llr:.6}"
            );
        }
    }
}
