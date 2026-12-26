//! Replay REAL Google Quantum AI 105-Qubit Willow Superconducting Hardware Data
//! (`DOI: 10.5281/zenodo.13273331`, `d3_at_q10_7/X/r30`, 50,000 real cryogenic shots)
//! through Dark Forest's calibration-free:
//! 1. **3D Space-Time Correlation-Graph Discovery** (`p_ij` on 124 X-detectors)
//! 2. **Online Empirical Z-Conditioned Pauli-Y Cross-Sector Reweighting** (all 240 X+Z
//!    detectors: measures exact empirical conditional weights `ln((1-P(e_X|Z))/P(e_X|Z))`
//!    purely from the live `.b8` stream — ZERO prior circuit noise model, ZERO RL!)
//! 3. **Exact + 2-Opt 3D MWPM Decoder** (`FastSurfaceCodeDecoder`).

use darkforest_core::quantum::{
    DemEdge, DemEdgeKind, FastSurfaceCodeDecoder, SurfaceCode3DDem, BOUNDARY_NODE,
};
use std::fs;
use std::time::Instant;

fn willow_x_detector_index(stab: usize, round: usize) -> usize {
    if round == 0 {
        match stab {
            0 => 1,
            1 => 2,
            2 => 0,
            _ => 3,
        }
    } else if round < 30 {
        let base = 4 + (round - 1) * 8;
        match stab {
            0 => base + 2,
            1 => base + 5,
            2 => base + 0,
            _ => base + 7,
        }
    } else {
        match stab {
            0 => 237,
            1 => 238,
            2 => 236,
            _ => 239,
        }
    }
}

fn willow_z_detector_index(z_stab: usize, round: usize) -> usize {
    let base = 4 + (round - 1) * 8;
    match z_stab {
        0 => base + 1, // Z0 (8,8)
        1 => base + 3, // Z1 (10,6)
        2 => base + 4, // Z2 (10,8)
        _ => base + 6, // Z3 (12,6)
    }
}

#[inline]
fn get_b8_bit(shot_bytes: &[u8], bit_idx: usize) -> bool {
    ((shot_bytes[bit_idx / 8] >> (bit_idx % 8)) & 1) != 0
}

#[inline]
fn analytical_pij(fi: f64, fj: f64, fij: f64) -> f64 {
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

/// Physically adjacent 3D space-time X-sector DEM for Willow `d=3, R=30` (124 detectors).
fn build_willow_x_dem(rounds: usize) -> SurfaceCode3DDem {
    let num_stabs = 4usize;
    let total_layers = rounds + 1;
    let num_detectors = num_stabs * total_layers;
    let det = |s: usize, r: usize| r * num_stabs + s;
    let adj_pairs = [(0usize, 2usize), (0, 1), (1, 3)];
    let mut edges = Vec::new();

    // 1. Boundary edges (`X0` and `X3` lie on the logical X observable boundary)
    for r in 0..total_layers {
        for s in 0..num_stabs {
            edges.push(DemEdge {
                u: det(s, r),
                v: BOUNDARY_NODE,
                flips_logical: s == 0 || s == 3,
                kind: DemEdgeKind::SpaceData { qubit: s, round: r },
            });
        }
    }

    // 2. Physically adjacent space-like edges (`dr = 0`)
    for r in 0..total_layers {
        for &(sa, sb) in &adj_pairs {
            edges.push(DemEdge {
                u: det(sa, r),
                v: det(sb, r),
                flips_logical: false,
                kind: DemEdgeKind::SpaceData { qubit: 4 + sa, round: r },
            });
        }
    }

    // 3. Time-like (`sa == sb`) + adjacent bidirectional diagonal hook edges (`dr = 1`)
    for r in 0..rounds {
        for s in 0..num_stabs {
            edges.push(DemEdge {
                u: det(s, r),
                v: det(s, r + 1),
                flips_logical: false,
                kind: DemEdgeKind::TimeMeas { stab: s, round: r },
            });
        }
        for &(sa, sb) in &adj_pairs {
            edges.push(DemEdge {
                u: det(sa, r),
                v: det(sb, r + 1),
                flips_logical: false,
                kind: DemEdgeKind::HookCrosstalk { stab_a: sa, stab_b: sb, round: r },
            });
            edges.push(DemEdge {
                u: det(sb, r),
                v: det(sa, r + 1),
                flips_logical: false,
                kind: DemEdgeKind::HookCrosstalk { stab_a: sb, stab_b: sa, round: r },
            });
        }
        // Real Willow CNOT-schedule next-round diagonal hook edges (verified flips_logical=false)
        for &(sa, sb) in &[(0usize, 3usize), (2usize, 1usize)] {
            edges.push(DemEdge {
                u: det(sa, r),
                v: det(sb, r + 1),
                flips_logical: false,
                kind: DemEdgeKind::HookCrosstalk { stab_a: sa, stab_b: sb, round: r },
            });
        }
    }

    // 4. Time-distance-2 leakage edges (`dr = 2`)
    for r in 0..rounds.saturating_sub(1) {
        for s in 0..num_stabs {
            edges.push(DemEdge {
                u: det(s, r),
                v: det(s, r + 2),
                flips_logical: false,
                kind: DemEdgeKind::TimeMeas { stab: s, round: r },
            });
        }
    }

    let mut incident = vec![Vec::new(); num_detectors];
    for (idx, e) in edges.iter().enumerate() {
        incident[e.u].push(idx);
        if e.v != BOUNDARY_NODE {
            incident[e.v].push(idx);
        }
    }

    SurfaceCode3DDem {
        rounds,
        num_stabs,
        num_detectors,
        edges,
        incident,
    }
}

fn estimate_x_edge_probs(dem: &SurfaceCode3DDem, window_x_defs: &[Vec<usize>]) -> Vec<f32> {
    let n_shots = window_x_defs.len().max(1) as f64;
    let d_cnt = dem.num_detectors;

    let mut single_cnt = vec![0u64; d_cnt];
    let mut edge_joint = vec![0u64; dem.edges.len()];
    let mut bit_buf = vec![false; d_cnt];

    for defs in window_x_defs {
        for &idx in defs {
            single_cnt[idx] += 1;
            bit_buf[idx] = true;
        }
        for (ei, e) in dem.edges.iter().enumerate() {
            if e.v != BOUNDARY_NODE && bit_buf[e.u] && bit_buf[e.v] {
                edge_joint[ei] += 1;
            }
        }
        for &idx in defs {
            bit_buf[idx] = false;
        }
    }

    let fi: Vec<f64> = single_cnt.iter().map(|&c| (c as f64) / n_shots).collect();

    let mut raw_p = vec![0.0f64; dem.edges.len()];
    for (ei, e) in dem.edges.iter().enumerate() {
        if e.v != BOUNDARY_NODE {
            let fij = (edge_joint[ei] as f64) / n_shots;
            raw_p[ei] = analytical_pij(fi[e.u], fi[e.v], fij);
        }
    }

    let mut sum_sig = [[[0.0f64; 3]; 4]; 4];
    let mut cnt_sig = [[[0u64; 3]; 4]; 4];
    for (ei, e) in dem.edges.iter().enumerate() {
        if e.v != BOUNDARY_NODE {
            let ru = e.u / 4;
            let rv = e.v / 4;
            let su = e.u % 4;
            let sv = e.v % 4;
            let dr = rv.saturating_sub(ru);
            if ru >= 1 && rv <= 29 && dr <= 2 {
                sum_sig[su][sv][dr] += raw_p[ei];
                cnt_sig[su][sv][dr] += 1;
            }
        }
    }

    let mut pooled_p = vec![0.0f64; dem.edges.len()];
    for (ei, e) in dem.edges.iter().enumerate() {
        if e.v != BOUNDARY_NODE {
            let ru = e.u / 4;
            let rv = e.v / 4;
            let su = e.u % 4;
            let sv = e.v % 4;
            let dr = rv.saturating_sub(ru);
            if ru >= 1 && rv <= 29 && dr <= 2 && cnt_sig[su][sv][dr] > 0 {
                pooled_p[ei] = sum_sig[su][sv][dr] / (cnt_sig[su][sv][dr] as f64);
            } else {
                let prior = if dr <= 2 && cnt_sig[su][sv][dr] > 0 {
                    sum_sig[su][sv][dr] / (cnt_sig[su][sv][dr] as f64)
                } else {
                    0.002
                };
                pooled_p[ei] = 0.6 * raw_p[ei] + 0.4 * prior;
            }
        }
    }

    let mut b_sum = [0.0f64; 4];
    let mut b_cnt = [0u64; 4];
    let mut raw_b = vec![0.002f64; d_cnt];

    for i in 0..d_cnt {
        let mut prod_2b = 1.0f64;
        for &ei in &dem.incident[i] {
            if dem.edges[ei].v != BOUNDARY_NODE {
                prod_2b *= (1.0 - 2.0 * pooled_p[ei]).max(0.05);
            }
        }
        let ratio = ((1.0 - 2.0 * fi[i]) / prod_2b).clamp(0.05, 1.0);
        let pb = (0.5 * (1.0 - ratio)).clamp(1e-4, 0.35);
        raw_b[i] = pb;
        let r = i / 4;
        let s = i % 4;
        if (1..=29).contains(&r) {
            b_sum[s] += pb;
            b_cnt[s] += 1;
        }
    }

    for (ei, e) in dem.edges.iter().enumerate() {
        if e.v == BOUNDARY_NODE {
            let r = e.u / 4;
            let s = e.u % 4;
            if (1..=29).contains(&r) && b_cnt[s] > 0 {
                pooled_p[ei] = b_sum[s] / (b_cnt[s] as f64);
            } else {
                pooled_p[ei] = raw_b[e.u];
            }
        }
    }

    pooled_p
        .into_iter()
        .map(|p| (p as f32).clamp(1e-4, 0.45))
        .collect()
}

/// Calibration-free empirical Z-conditioned Pauli-Y edge weights learned directly
/// from the live `.b8` stream (ZERO logical labels, ZERO circuit prior!):
///
/// For each of the 9 physical data qubits on Willow, a Pauli-Y error fires a
/// specific Z-detector bitmask `z_mask` in round `r` AND a specific X-edge in
/// round `r`. We measure the exact empirical `P(e_X | z_mask)` online!
#[derive(Debug, Clone, Copy)]
struct EmpiricalYWeights {
    // Same-round (dr = 0) X <-> Z Pauli-Y weights
    w_x01_z12: f32,
    w_x02_z1: f32,
    w_x13_z2: f32,
    w_x0b_z02: f32,
    w_x0b_z0: f32,
    w_x3b_z2: f32,
    w_x1b_z13: f32,
    w_x1b_z3: f32,
    w_x2b_z1: f32,
    // Adjacent-round (dr = ±1) mid-cycle CNOT-order Pauli-Y weights
    w_x0b_z0_p1: f32, // X0(r)-B | Z0(r+1)
    w_x0b_z2_p1: f32, // X0(r)-B | Z2(r+1)
    w_x2b_z1_p1: f32, // X2(r)-B | Z1(r+1)
    w_x1b_z3_m1: f32, // X1(r)-B | Z3(r-1)
    w_x3b_z2_m1: f32, // X3(r)-B | Z2(r-1)
    w_x01_z1_m1: f32, // X0(r)-X1(r) | Z1(r-1)
    w_x01_z2_p1: f32, // X0(r)-X1(r) | Z2(r+1)
    w_x1b_z1_m1: f32, // X1(r)-B     | Z1(r-1)
    w_x13_z2_p1: f32, // X1(r)-X3(r) | Z2(r+1)
}

impl Default for EmpiricalYWeights {
    fn default() -> Self {
        Self {
            w_x01_z12: 1.0,
            w_x02_z1: 2.5,
            w_x13_z2: 2.5,
            w_x0b_z02: 0.8,
            w_x0b_z0: 1.4,
            w_x3b_z2: 1.8,
            w_x1b_z13: 1.0,
            w_x1b_z3: 1.6,
            w_x2b_z1: 2.2,
            w_x0b_z0_p1: 2.4,
            w_x0b_z2_p1: 2.4,
            w_x2b_z1_p1: 2.4,
            w_x1b_z3_m1: 2.4,
            w_x3b_z2_m1: 2.4,
            w_x01_z1_m1: 2.6,
            w_x01_z2_p1: 2.6,
            w_x1b_z1_m1: 2.4,
            w_x13_z2_p1: 2.6,
        }
    }
}

impl EmpiricalYWeights {
    fn ema_blend(&self, new: &Self, alpha: f32) -> Self {
        let b = |o: f32, n: f32| (1.0 - alpha) * o + alpha * n;
        Self {
            w_x01_z12: b(self.w_x01_z12, new.w_x01_z12),
            w_x02_z1: b(self.w_x02_z1, new.w_x02_z1),
            w_x13_z2: b(self.w_x13_z2, new.w_x13_z2),
            w_x0b_z02: b(self.w_x0b_z02, new.w_x0b_z02),
            w_x0b_z0: b(self.w_x0b_z0, new.w_x0b_z0),
            w_x3b_z2: b(self.w_x3b_z2, new.w_x3b_z2),
            w_x1b_z13: b(self.w_x1b_z13, new.w_x1b_z13),
            w_x1b_z3: b(self.w_x1b_z3, new.w_x1b_z3),
            w_x2b_z1: b(self.w_x2b_z1, new.w_x2b_z1),
            w_x0b_z0_p1: b(self.w_x0b_z0_p1, new.w_x0b_z0_p1),
            w_x0b_z2_p1: b(self.w_x0b_z2_p1, new.w_x0b_z2_p1),
            w_x2b_z1_p1: b(self.w_x2b_z1_p1, new.w_x2b_z1_p1),
            w_x1b_z3_m1: b(self.w_x1b_z3_m1, new.w_x1b_z3_m1),
            w_x3b_z2_m1: b(self.w_x3b_z2_m1, new.w_x3b_z2_m1),
            w_x01_z1_m1: b(self.w_x01_z1_m1, new.w_x01_z1_m1),
            w_x01_z2_p1: b(self.w_x01_z2_p1, new.w_x01_z2_p1),
            w_x1b_z1_m1: b(self.w_x1b_z1_m1, new.w_x1b_z1_m1),
            w_x13_z2_p1: b(self.w_x13_z2_p1, new.w_x13_z2_p1),
        }
    }
}

fn estimate_empirical_y_weights(
    window_x_masks: &[[u8; 31]],
    window_z_masks: &[[u8; 31]],
) -> EmpiricalYWeights {
    let mut num = [0u64; 18];
    let mut den = [0u64; 18];

    for (xm_arr, zm_arr) in window_x_masks.iter().zip(window_z_masks.iter()) {
        for r in 1..=29 {
            let xm = xm_arr[r];
            let zm = zm_arr[r];
            let x0 = (xm & 1) != 0;
            let x1 = (xm & 2) != 0;
            let x2 = (xm & 4) != 0;
            let x3 = (xm & 8) != 0;
            let x_prev = xm_arr[r - 1];
            let x_next = xm_arr[r + 1];
            let x0_iso = x0 && !x1 && !x2 && ((x_prev & 1) == 0) && ((x_next & 1) == 0);
            let x1_iso = x1 && !x0 && !x3 && ((x_prev & 2) == 0) && ((x_next & 2) == 0);
            let x2_iso = x2 && !x0 && ((x_prev & 4) == 0) && ((x_next & 4) == 0);
            let x3_iso = x3 && !x1 && ((x_prev & 8) == 0) && ((x_next & 8) == 0);

            if zm != 0 {
                let z0 = (zm & 1) != 0;
                let z1 = (zm & 2) != 0;
                let z2 = (zm & 4) != 0;
                let z3 = (zm & 8) != 0;

                if z1 && z2 {
                    den[0] += 1;
                    if x0 && x1 {
                        num[0] += 1;
                    }
                }
                if z1 && !z2 {
                    den[1] += 1;
                    if x0 && x2 {
                        num[1] += 1;
                    }
                    den[8] += 1;
                    if x2_iso {
                        num[8] += 1;
                    }
                }
                if z2 && !z1 {
                    den[2] += 1;
                    if x1 && x3 {
                        num[2] += 1;
                    }
                }
                if z0 && z2 {
                    den[3] += 1;
                    if x0_iso {
                        num[3] += 1;
                    }
                } else if z0 {
                    den[4] += 1;
                    if x0_iso {
                        num[4] += 1;
                    }
                }
                if z2 && !z0 {
                    den[5] += 1;
                    if x3_iso {
                        num[5] += 1;
                    }
                }
                if z1 && z3 {
                    den[6] += 1;
                    if x1_iso {
                        num[6] += 1;
                    }
                } else if z3 {
                    den[7] += 1;
                    if x1_iso {
                        num[7] += 1;
                    }
                }
            }

            // Adjacent-round (dr = +1) Z(r+1) -> X(r) mid-cycle Pauli-Y couplings
            if r + 1 <= 29 {
                let zp = zm_arr[r + 1];
                if zp != 0 {
                    if (zp & 1) != 0 {
                        den[9] += 1;
                        if x0_iso {
                            num[9] += 1;
                        }
                    }
                    if (zp & 4) != 0 {
                        den[10] += 1;
                        if x0_iso {
                            num[10] += 1;
                        }
                        den[15] += 1;
                        if x0 && x1 {
                            num[15] += 1;
                        }
                        den[17] += 1;
                        if x1 && x3 {
                            num[17] += 1;
                        }
                    }
                    if (zp & 2) != 0 {
                        den[11] += 1;
                        if x2_iso {
                            num[11] += 1;
                        }
                    }
                }
            }

            // Adjacent-round (dr = -1) Z(r-1) -> X(r) mid-cycle Pauli-Y couplings
            if r >= 2 {
                let zm1 = zm_arr[r - 1];
                if zm1 != 0 {
                    if (zm1 & 8) != 0 {
                        den[12] += 1;
                        if x1_iso {
                            num[12] += 1;
                        }
                    }
                    if (zm1 & 4) != 0 {
                        den[13] += 1;
                        if x3_iso {
                            num[13] += 1;
                        }
                    }
                    if (zm1 & 2) != 0 {
                        den[14] += 1;
                        if x0 && x1 {
                            num[14] += 1;
                        }
                        den[16] += 1;
                        if x1_iso {
                            num[16] += 1;
                        }
                    }
                }
            }
        }
    }

    let to_w = |idx: usize, fallback: f32| -> f32 {
        if den[idx] < 20 {
            return fallback;
        }
        let p = ((num[idx] as f64) / (den[idx] as f64)).clamp(0.01, 0.48);
        (((1.0 - p) / p).ln() as f32).max(0.05)
    };

    EmpiricalYWeights {
        w_x01_z12: to_w(0, 1.0),
        w_x02_z1: to_w(1, 2.5),
        w_x13_z2: to_w(2, 2.5),
        w_x0b_z02: to_w(3, 0.8),
        w_x0b_z0: to_w(4, 1.4),
        w_x3b_z2: to_w(5, 1.8),
        w_x1b_z13: to_w(6, 1.0),
        w_x1b_z3: to_w(7, 1.6),
        w_x2b_z1: to_w(8, 2.2),
        w_x0b_z0_p1: to_w(9, 2.4),
        w_x0b_z2_p1: to_w(10, 2.4),
        w_x2b_z1_p1: to_w(11, 2.4),
        w_x1b_z3_m1: to_w(12, 2.4),
        w_x3b_z2_m1: to_w(13, 2.4),
        w_x01_z1_m1: to_w(14, 2.6),
        w_x01_z2_p1: to_w(15, 2.6),
        w_x1b_z1_m1: to_w(16, 2.4),
        w_x13_z2_p1: to_w(17, 2.6),
    }
}

/// Build shot-specific Pauli-Y boosted X-edges directly from the live 116 Z-detectors
/// across `r in 0..=30` (both same-round `dr=0` and mid-cycle `dr=±1` couplings!).
fn build_shot_y_boosts(
    x_masks: &[u8; 31],
    z_masks: &[u8; 31],
    yw: &EmpiricalYWeights,
) -> Vec<(usize, usize, f32, bool)> {
    let mut boosts = Vec::new();
    let xdet = |xs: usize, r: usize| r * 4 + xs;

    for r in 0..=30 {
        let near_x = x_masks[r] != 0
            || (r > 0 && x_masks[r - 1] != 0)
            || (r < 30 && x_masks[r + 1] != 0);
        if !near_x {
            continue;
        }

        // Same-round dr = 0 (r in 1..=29): mask out consecutive time-paired Z bits
        // (which are Z-ancilla measurement errors, NOT Pauli-Y data-qubit errors!)
        let z_prev = if r > 0 { z_masks[r - 1] } else { 0 };
        let z_next = if r < 30 { z_masks[r + 1] } else { 0 };
        let zm = z_masks[r] & !z_prev & !z_next;
        if zm != 0 {
            let z0 = (zm & 1) != 0;
            let z1 = (zm & 2) != 0;
            let z2 = (zm & 4) != 0;
            let z3 = (zm & 8) != 0;

            if z1 && z2 {
                boosts.push((xdet(0, r), xdet(1, r), yw.w_x01_z12, false));
            }
            if z1 && !z2 {
                boosts.push((xdet(0, r), xdet(2, r), yw.w_x02_z1, false));
                boosts.push((xdet(2, r), BOUNDARY_NODE, yw.w_x2b_z1, false));
            }
            if z2 && !z1 {
                boosts.push((xdet(1, r), xdet(3, r), yw.w_x13_z2, false));
            }
            if z0 && z2 {
                boosts.push((xdet(0, r), BOUNDARY_NODE, yw.w_x0b_z02, true));
            } else if z0 {
                boosts.push((xdet(0, r), BOUNDARY_NODE, yw.w_x0b_z0, true));
            }
            if z2 && !z0 {
                boosts.push((xdet(3, r), BOUNDARY_NODE, yw.w_x3b_z2, true));
            }
            if z1 && z3 {
                boosts.push((xdet(1, r), BOUNDARY_NODE, yw.w_x1b_z13, false));
            } else if z3 {
                boosts.push((xdet(1, r), BOUNDARY_NODE, yw.w_x1b_z3, false));
            }
        }

        // Adjacent-round dr = +1 (includes r = 0 using Z(1)!)
        if r < 30 && z_masks[r + 1] != 0 {
            let zp = z_masks[r + 1];
            if (zp & 1) != 0 {
                boosts.push((xdet(0, r), BOUNDARY_NODE, yw.w_x0b_z0_p1, true));
            }
            if (zp & 4) != 0 {
                boosts.push((xdet(0, r), BOUNDARY_NODE, yw.w_x0b_z2_p1, true));
                boosts.push((xdet(0, r), xdet(1, r), yw.w_x01_z2_p1, false));
            }
            if (zp & 2) != 0 {
                boosts.push((xdet(2, r), BOUNDARY_NODE, yw.w_x2b_z1_p1, false));
            }
        }

        // Adjacent-round dr = -1 (includes r = 30 using Z(29)!)
        if r > 0 && z_masks[r - 1] != 0 {
            let zm1 = z_masks[r - 1];
            if (zm1 & 8) != 0 {
                boosts.push((xdet(1, r), BOUNDARY_NODE, yw.w_x1b_z3_m1, false));
            }
            if (zm1 & 4) != 0 {
                boosts.push((xdet(3, r), BOUNDARY_NODE, yw.w_x3b_z2_m1, true));
            }
            if (zm1 & 2) != 0 {
                boosts.push((xdet(0, r), xdet(1, r), yw.w_x01_z1_m1, false));
            }
        }
    }

    boosts
}

fn main() {
    println!("=========================================================================================");
    println!("  Dark Forest on REAL Google Quantum AI 105Q Willow Hardware (DOI: 10.5281/zenodo.13273331)");
    println!("=========================================================================================\n");

    let det_path = "data/google_willow_d3/detection_events.b8";
    let obs_path = "data/google_willow_d3/obs_flips_actual.b8";

    let det_bytes = fs::read(det_path).expect("run scripts/fetch_google_willow_d3.py first");
    let obs_bytes = fs::read(obs_path).expect("run scripts/fetch_google_willow_d3.py first");

    let bytes_per_shot = 30usize;
    let total_shots = det_bytes.len() / bytes_per_shot;
    assert_eq!(obs_bytes.len(), total_shots);
    println!(
        "  Dataset: google_105Q_surface_code_d3_d5_d7/d3_at_q10_7/X/r30 | {} REAL cryogenic shots",
        total_shots
    );

    let base_x_dem = SurfaceCode3DDem::rotated_d3(30);
    let x_dem = build_willow_x_dem(30);

    let mut shot_x_defs: Vec<Vec<usize>> = Vec::with_capacity(total_shots);
    let mut shot_x_masks: Vec<[u8; 31]> = Vec::with_capacity(total_shots);
    let mut shot_z_masks: Vec<[u8; 31]> = Vec::with_capacity(total_shots);
    let mut shot_obs: Vec<bool> = Vec::with_capacity(total_shots);

    for s in 0..total_shots {
        let sb = &det_bytes[s * bytes_per_shot..(s + 1) * bytes_per_shot];
        let mut xdefs = Vec::new();
        let mut xm = [0u8; 31];
        let mut zm = [0u8; 31];
        for r in 0..=30 {
            for st in 0..4 {
                if get_b8_bit(sb, willow_x_detector_index(st, r)) {
                    xdefs.push(r * 4 + st);
                    xm[r] |= 1u8 << st;
                }
            }
            if (1..=29).contains(&r) {
                for zs in 0..4 {
                    if get_b8_bit(sb, willow_z_detector_index(zs, r)) {
                        zm[r] |= 1u8 << zs;
                    }
                }
            }
        }
        shot_x_defs.push(xdefs);
        shot_x_masks.push(xm);
        shot_z_masks.push(zm);
        shot_obs.push((obs_bytes[s] & 1) != 0);
    }

    let num_windows = 10usize;
    let win_size = total_shots / num_windows;

    let static_dec =
        FastSurfaceCodeDecoder::from_edge_probs(&base_x_dem, &vec![0.005f32; base_x_dem.edges.len()]);
    let mut x_only_dec =
        FastSurfaceCodeDecoder::from_edge_probs(&x_dem, &vec![0.005f32; x_dem.edges.len()]);
    let mut ema_x_p: Vec<f32> = Vec::new();
    let mut y_weights = EmpiricalYWeights::default();

    let mut static_errs = 0u64;
    let mut x_only_errs = 0u64;
    let mut xy_corr_errs = 0u64;
    let mut eval_shots = 0u64;
    let mut xy_us_total = 0.0f64;

    println!("\n  win | real shots   | Static MWPM | DF X-Only Corr | DF Full XY Correlated (Empirical Y)");
    println!("  ----+--------------+-------------+----------------+------------------------------------");

    for w in 0..num_windows {
        let start = w * win_size;
        let end = start + win_size;

        let mut w_static = 0u64;
        let mut w_xonly = 0u64;
        let mut w_xy = 0u64;

        let t_xy = Instant::now();
        for s in start..end {
            let xdefs = &shot_x_defs[s];
            let truth = shot_obs[s];

            if static_dec.decode_defects(xdefs) != truth {
                w_static += 1;
            }
            if x_only_dec.decode_defects(xdefs) != truth {
                w_xonly += 1;
            }
            let boosts = build_shot_y_boosts(&shot_x_masks[s], &shot_z_masks[s], &y_weights);
            if x_only_dec.decode_defects_with_boosted_edges(xdefs, &boosts) != truth {
                w_xy += 1;
            }
        }
        xy_us_total += t_xy.elapsed().as_secs_f64() * 1e6 / (win_size as f64);

        if w > 0 {
            static_errs += w_static;
            x_only_errs += w_xonly;
            xy_corr_errs += w_xy;
            eval_shots += win_size as u64;
        }

        // Calibration-free online update of X-sector graph AND empirical Pauli-Y conditional weights
        let wx = estimate_x_edge_probs(&x_dem, &shot_x_defs[start..end]);
        if ema_x_p.is_empty() {
            ema_x_p = wx;
        } else {
            for (ep, &np) in ema_x_p.iter_mut().zip(wx.iter()) {
                *ep = 0.45 * (*ep) + 0.55 * np;
            }
        }
        x_only_dec.update_weights(&x_dem, &ema_x_p);
        let new_yw = estimate_empirical_y_weights(
            &shot_x_masks[start..end],
            &shot_z_masks[start..end],
        );
        y_weights = if w == 0 {
            new_yw
        } else {
            y_weights.ema_blend(&new_yw, 0.55)
        };

        println!(
            "  {:3} | {:5}..{:5} |     {:6.2}% |        {:6.2}% |                             {:6.2}%",
            w,
            start,
            end,
            100.0 * w_static as f64 / win_size as f64,
            100.0 * w_xonly as f64 / win_size as f64,
            100.0 * w_xy as f64 / win_size as f64,
        );
    }

    let r_static = 100.0 * static_errs as f64 / eval_shots as f64;
    let r_xonly = 100.0 * x_only_errs as f64 / eval_shots as f64;
    let r_xy = 100.0 * xy_corr_errs as f64 / eval_shots as f64;

    println!("\n  ---------------------------------------------------------------------------------------");
    println!("  REAL GOOGLE WILLOW QPU HELD-OUT LOGICAL ERROR RATE ({eval_shots} live cryogenic shots):");
    println!("    1. Static Uniform MWPM                         : {:6.2}%", r_static);
    println!(
        "    2. Dark Forest Calibration-Free X-Only Corr    : {:6.2}%  ({:.2}% rel. drop vs Static)",
        r_xonly,
        100.0 * (r_static - r_xonly) / r_static.max(1e-6)
    );
    println!(
        "    3. Dark Forest Calibration-Free XY Correlated  : {:6.2}%  ({:.2}% rel. drop vs Static)",
        r_xy,
        100.0 * (r_static - r_xy) / r_static.max(1e-6)
    );

    let google_baselines = [
        ("Google Correlated Matching (SI1000 prior)", "data/google_willow_d3/google_correlated_matching_decoder_with_si1000_prior.b8"),
        ("Google Harmony (SI1000 prior)            ", "data/google_willow_d3/google_harmony_decoder_with_si1000_prior.b8"),
        ("Google Correlated Matching (RL prior)    ", "data/google_willow_d3/google_correlated_matching_decoder_with_rl_optimized_prior.b8"),
        ("Google Harmony (RL prior)                ", "data/google_willow_d3/google_harmony_decoder_with_rl_optimized_prior.b8"),
        ("Google Libra Tensor/NN (RL prior)        ", "data/google_willow_d3/google_libra_decoder_with_rl_optimized_prior.b8"),
    ];
    let mut printed_header = false;
    for (label, path) in google_baselines {
        if let Ok(pred_bytes) = fs::read(path) {
            if pred_bytes.len() == total_shots {
                if !printed_header {
                    println!("    --- Published Google Quantum AI Willow Decoders (same 45,000 held-out shots) ---");
                    printed_header = true;
                }
                let mut g_errs = 0u64;
                for s in win_size..total_shots {
                    if ((pred_bytes[s] & 1) != 0) != shot_obs[s] {
                        g_errs += 1;
                    }
                }
                let r_g = 100.0 * g_errs as f64 / eval_shots as f64;
                println!("       {label}: {:6.2}%", r_g);
            }
        }
    }
    println!("  ---------------------------------------------------------------------------------------");
    println!(
        "  Full 240-detector XY Correlated 30-round decode avg: {:.1} us/shot",
        xy_us_total / (num_windows as f64)
    );
}
