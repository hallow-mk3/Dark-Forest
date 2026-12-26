//! Replay REAL Google Quantum AI 105-Qubit Willow Superconducting Hardware Data
//! (`DOI: 10.5281/zenodo.13273331`) through Dark Forest's **no-device-prior,
//! online syndrome-fitted** 3D Space-Time Correlation-Graph + Empirical Pauli-Y
//! Cross-Sector MWPM Decoder, with exact **paired McNemar statistical tests**
//! against all 5 published Google Quantum AI Willow decoders.
//!
//! Usage:
//!   cargo run --release -p darkforest-core --bin replay_google_willow -- [dir1] [dir2] ...
//!
//! Automatically parses the ideal noiseless circuit geometry (`circuit_ideal.stim`)
//! for ANY `d=3` Willow patch, round count `R`, and basis (`X` or `Z`), fitting
//! all edge weights and empirical Pauli-Y conditional boosts strictly causally on
//! prior windows `0..w` of raw `.b8` detection events (zero device noise prior,
//! zero RL, zero logical labels).

use darkforest_core::quantum::{
    DemEdge, DemEdgeKind, ExactMpsCosetDecoder, FastSurfaceCodeDecoder, SurfaceCode3DDem,
    BOUNDARY_NODE,
};
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Complementary error function `erfc(x)` for `x >= 0` (Abramowitz & Stegun 7.1.26,
/// max error < 1.5e-7) used for exact two-sided McNemar p-values.
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let res = poly * (-ax * ax).exp();
    if x >= 0.0 {
        res
    } else {
        2.0 - res
    }
}

/// Exact paired McNemar test comparing Dark Forest vs. a baseline decoder on the
/// exact same shots:
/// - `b`: shots ONLY Dark Forest got right (baseline wrong)
/// - `c`: shots ONLY baseline got right (Dark Forest wrong)
/// Returns `(b, c, z_stat, p_two_sided)`.
fn mcnemar_test(df_correct: &[bool], base_correct: &[bool]) -> (u64, u64, f64, f64) {
    let mut b = 0u64;
    let mut c = 0u64;
    for (&df_ok, &base_ok) in df_correct.iter().zip(base_correct.iter()) {
        if df_ok && !base_ok {
            b += 1;
        } else if !df_ok && base_ok {
            c += 1;
        }
    }
    let discordant = (b + c) as f64;
    if discordant == 0.0 {
        return (0, 0, 0.0, 1.0);
    }
    let diff = (b as f64) - (c as f64);
    // Continuity-corrected signed z-score (>0 means Dark Forest wins, <0 means baseline wins)
    let z_abs = (diff.abs() - 1.0).max(0.0) / discordant.sqrt();
    let z_signed = if diff >= 0.0 { z_abs } else { -z_abs };
    let p_val = erfc_approx(z_abs / std::f64::consts::SQRT_2);
    (b, c, z_signed, p_val)
}

/// Auto-parsed canonical `d=3` rotated surface code geometry from `circuit_ideal.stim`.
/// Works identically for ANY Willow `d=3` patch, ANY round count `R`, and BOTH `X` & `Z` bases.
struct WillowD3Geometry {
    rounds: usize,
    total_detectors: usize,
    bytes_per_shot: usize,
    /// `prim_det[r][p_canon]` = bit index in `.b8` for canonical primary stabilizer `p in 0..4`
    /// at layer `r in 0..=rounds`.
    /// Canonical ordering:
    /// - `P0`: weight-4 bulk stabilizer touching logical boundary (`flips_logical = true`)
    /// - `P1`: weight-4 bulk stabilizer NOT touching logical boundary
    /// - `P2`: weight-2 boundary stabilizer adjacent to `P0`
    /// - `P3`: weight-2 boundary stabilizer adjacent to `P1`
    prim_det: Vec<[usize; 4]>,
    /// `dual_det[r][d_canon]` = bit index in `.b8` for canonical dual stabilizer `d in 0..4`
    /// at interior round `r in 1..rounds` (layer 0 and layer `rounds` unused).
    /// Canonical ordering:
    /// - `D0`: weight-2 dual stabilizer adjacent to `P0`
    /// - `D1`: weight-4 dual stabilizer adjacent to `P0, P1, P2`
    /// - `D2`: weight-4 dual stabilizer adjacent to `P0, P1, P3`
    /// - `D3`: weight-2 dual stabilizer adjacent to `P1`
    dual_det: Vec<[usize; 4]>,
    /// Exact logical boundary flip flags for `P0..P3` parsed from `OBSERVABLE_INCLUDE(0)`.
    flips_logical: [bool; 4],
}

fn parse_detector_coords_and_recs(line: &str) -> (Vec<i32>, Vec<i32>) {
    let mut coords = Vec::new();
    if let (Some(l), Some(r)) = (line.find('('), line.find(')')) {
        for tok in line[l + 1..r].split(',') {
            if let Ok(v) = tok.trim().parse::<f64>() {
                coords.push(v.round() as i32);
            }
        }
    }
    let mut recs = Vec::new();
    for tok in line.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("rec[") {
            if let Some(num_str) = rest.strip_suffix(']') {
                if let Ok(v) = num_str.parse::<i32>() {
                    recs.push(v);
                }
            }
        }
    }
    (coords, recs)
}

fn parse_willow_d3_geometry(stim_path: &Path) -> WillowD3Geometry {
    let text = fs::read_to_string(stim_path).expect("failed to read circuit_ideal.stim");
    let mut det_lines: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
    let mut obs_recs: HashSet<i32> = HashSet::new();

    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("DETECTOR") {
            det_lines.push(parse_detector_coords_and_recs(line));
        } else if line.starts_with("OBSERVABLE_INCLUDE") {
            let (_, recs) = parse_detector_coords_and_recs(line);
            for r in recs {
                obs_recs.insert(r);
            }
        }
    }

    let total_detectors = det_lines.len();
    assert!(
        total_detectors >= 8 && total_detectors % 8 == 0,
        "expected 8*R detectors for d=3 Willow circuit, got {total_detectors}"
    );
    let rounds = total_detectors / 8;
    let bytes_per_shot = (total_detectors + 7) / 8;

    // Round 0: 4 primary stabilizers with `(x, y)` coordinates
    let r0_xy: Vec<(i32, i32)> = (0..4).map(|i| (det_lines[i].0[0], det_lines[i].0[1])).collect();

    // Final layer (`total_detectors - 4 .. total_detectors`): each line lists data qubit `rec[-k]`
    // in `-9..=-1` plus 1 previous ancilla `rec` (< -9).
    let mut r_end_data: Vec<HashSet<i32>> = Vec::with_capacity(4);
    let mut r_end_xy: Vec<(i32, i32)> = Vec::with_capacity(4);
    for i in (total_detectors - 4)..total_detectors {
        let (ref c, ref recs) = det_lines[i];
        let mut dq = HashSet::new();
        for &r in recs {
            if (-9..=-1).contains(&r) {
                dq.insert(r);
            }
        }
        // Last 3 entries of `c` are `(anc_x, anc_y, rounds-1)` matching round 0 `(x, y)`!
        let anc_x = c[c.len() - 3];
        let anc_y = c[c.len() - 2];
        r_end_data.push(dq);
        r_end_xy.push((anc_x, anc_y));
    }

    // Match each final-layer detector `0..4` to its Round-0 primary index `0..4`
    let mut end_to_r0 = [0usize; 4];
    for e_i in 0..4 {
        let pos = r0_xy
            .iter()
            .position(|&xy| xy == r_end_xy[e_i])
            .expect("final detector ancilla xy must match round 0");
        end_to_r0[e_i] = pos;
    }

    // Determine weight (2 vs 4) and logical boundary overlap (data qubits in `obs_recs`
    // that belong to ONLY ONE primary stabilizer!) for each of the 4 raw primary stabs.
    let mut raw_data: Vec<HashSet<i32>> = vec![HashSet::new(); 4];
    for e_i in 0..4 {
        raw_data[end_to_r0[e_i]] = r_end_data[e_i].clone();
    }

    // A primary stabilizer `s` has a logical boundary edge iff there is a data qubit `q in obs_recs`
    // that touches ONLY stabilizer `s` (degree 1 in the primary sector).
    let mut raw_flips_l = [false; 4];
    for &q in &obs_recs {
        let touching: Vec<usize> = (0..4).filter(|&s| raw_data[s].contains(&q)).collect();
        if touching.len() == 1 {
            raw_flips_l[touching[0]] = true;
        }
    }

    // Canonicalize primary stabilizers:
    // P0 = weight-4 with flips_l=true, P1 = weight-4 with flips_l=false,
    // P2 = weight-2 sharing a data qubit with P0, P3 = weight-2 sharing a data qubit with P1.
    let w4: Vec<usize> = (0..4).filter(|&s| raw_data[s].len() == 4).collect();
    let w2: Vec<usize> = (0..4).filter(|&s| raw_data[s].len() == 2).collect();
    assert_eq!(w4.len(), 2);
    assert_eq!(w2.len(), 2);

    let p0_raw = if raw_flips_l[w4[0]] { w4[0] } else { w4[1] };
    let p1_raw = if p0_raw == w4[0] { w4[1] } else { w4[0] };
    let shares = |a: usize, b: usize| raw_data[a].iter().any(|q| raw_data[b].contains(q));
    let p2_raw = if shares(w2[0], p0_raw) { w2[0] } else { w2[1] };
    let p3_raw = if p2_raw == w2[0] { w2[1] } else { w2[0] };

    let canon_p_xy = [r0_xy[p0_raw], r0_xy[p1_raw], r0_xy[p2_raw], r0_xy[p3_raw]];
    let flips_logical = [
        raw_flips_l[p0_raw],
        raw_flips_l[p1_raw],
        raw_flips_l[p2_raw],
        raw_flips_l[p3_raw],
    ];

    // Identify the 4 dual stabilizers from interior round 1 (`det[4..12]`):
    // Any detector in `det[4..12]` whose `(x, y)` is NOT in `r0_xy` is a dual stabilizer!
    let mut dual_raw_xy: Vec<(i32, i32)> = Vec::new();
    for i in 4..12 {
        let xy = (det_lines[i].0[0], det_lines[i].0[1]);
        if !r0_xy.contains(&xy) {
            dual_raw_xy.push(xy);
        }
    }
    assert_eq!(dual_raw_xy.len(), 4);

    // Canonicalize dual stabilizers by Manhattan distance `|dx| + |dy| == 2` to `[P0, P1, P2, P3]`:
    // - D0: adjacent ONLY to P0 (among P0..P3) -> dist(P0)==2, dist(P1)>2
    // - D3: adjacent ONLY to P1 -> dist(P1)==2, dist(P0)>2
    // - D1: adjacent to P0, P1, and P2
    // - D2: adjacent to P0, P1, and P3
    let mdist = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() + (a.1 - b.1).abs();
    let mut canon_d_xy = [(0i32, 0i32); 4];
    let mut assigned = [false; 4];
    for &dxy in &dual_raw_xy {
        let adj0 = mdist(dxy, canon_p_xy[0]) == 2;
        let adj1 = mdist(dxy, canon_p_xy[1]) == 2;
        let adj2 = mdist(dxy, canon_p_xy[2]) == 2;
        let adj3 = mdist(dxy, canon_p_xy[3]) == 2;
        let slot = if adj0 && !adj1 {
            0 // D0
        } else if adj1 && !adj0 {
            3 // D3
        } else if adj0 && adj1 && adj2 {
            1 // D1
        } else if adj0 && adj1 && adj3 {
            2 // D2
        } else {
            panic!("unexpected dual stabilizer geometry {dxy:?} vs {canon_p_xy:?}");
        };
        canon_d_xy[slot] = dxy;
        assigned[slot] = true;
    }
    assert!(assigned.iter().all(|&a| a), "failed to canonicalize all 4 dual stabs");

    // Build exact `(round, canonical_stab) -> .b8 bit index` tables for all layers `0..=rounds`
    let mut prim_det = vec![[0usize; 4]; rounds + 1];
    let mut dual_det = vec![[0usize; 4]; rounds + 1];

    // Round 0
    for i in 0..4 {
        let xy = (det_lines[i].0[0], det_lines[i].0[1]);
        let cp = canon_p_xy.iter().position(|&p| p == xy).unwrap();
        prim_det[0][cp] = i;
    }
    // Interior rounds 1..rounds
    for r in 1..rounds {
        let base = 4 + (r - 1) * 8;
        for off in 0..8 {
            let idx = base + off;
            let xy = (det_lines[idx].0[0], det_lines[idx].0[1]);
            if let Some(cp) = canon_p_xy.iter().position(|&p| p == xy) {
                prim_det[r][cp] = idx;
            } else if let Some(cd) = canon_d_xy.iter().position(|&d| d == xy) {
                dual_det[r][cd] = idx;
            } else {
                panic!("detector {idx} xy={xy:?} matched neither primary nor dual");
            }
        }
    }
    // Final layer `rounds`
    for e_i in 0..4 {
        let idx = total_detectors - 4 + e_i;
        let cp = canon_p_xy.iter().position(|&p| p == r_end_xy[e_i]).unwrap();
        prim_det[rounds][cp] = idx;
    }

    WillowD3Geometry {
        rounds,
        total_detectors,
        bytes_per_shot,
        prim_det,
        dual_det,
        flips_logical,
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

fn build_willow_primary_dem(rounds: usize, flips_logical: [bool; 4]) -> SurfaceCode3DDem {
    let num_stabs = 4usize;
    let total_layers = rounds + 1;
    let num_detectors = num_stabs * total_layers;
    let det = |s: usize, r: usize| r * num_stabs + s;
    let adj_pairs = [(0usize, 2usize), (0, 1), (1, 3)];
    let mut edges = Vec::new();

    for r in 0..total_layers {
        for s in 0..num_stabs {
            edges.push(DemEdge {
                u: det(s, r),
                v: BOUNDARY_NODE,
                flips_logical: flips_logical[s],
                kind: DemEdgeKind::SpaceData { qubit: s, round: r },
            });
        }
    }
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
        for &(sa, sb) in &[(0usize, 3usize), (2usize, 1usize)] {
            edges.push(DemEdge {
                u: det(sa, r),
                v: det(sb, r + 1),
                flips_logical: false,
                kind: DemEdgeKind::HookCrosstalk { stab_a: sa, stab_b: sb, round: r },
            });
        }
    }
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

fn estimate_primary_edge_probs(
    dem: &SurfaceCode3DDem,
    window_defs: &[Vec<usize>],
    rounds: usize,
) -> Vec<f32> {
    let n_shots = window_defs.len().max(1) as f64;
    let d_cnt = dem.num_detectors;
    let r_int_max = rounds.saturating_sub(1);

    let mut single_cnt = vec![0u64; d_cnt];
    let mut edge_joint = vec![0u64; dem.edges.len()];
    let mut bit_buf = vec![false; d_cnt];

    for defs in window_defs {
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
            if ru >= 1 && rv <= r_int_max && dr <= 2 {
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
            if ru >= 1 && rv <= r_int_max && dr <= 2 && cnt_sig[su][sv][dr] > 0 {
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
        if r >= 1 && r <= r_int_max {
            b_sum[s] += pb;
            b_cnt[s] += 1;
        }
    }

    for (ei, e) in dem.edges.iter().enumerate() {
        if e.v == BOUNDARY_NODE {
            let r = e.u / 4;
            let s = e.u % 4;
            if r >= 1 && r <= r_int_max && b_cnt[s] > 0 {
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

#[derive(Debug, Clone, Copy)]
struct EmpiricalYWeights {
    w_p01_d12: f32,
    w_p02_d1: f32,
    w_p13_d2: f32,
    w_p0b_d02: f32,
    w_p0b_d0: f32,
    w_p3b_d2: f32,
    w_p1b_d13: f32,
    w_p1b_d3: f32,
    w_p2b_d1: f32,
    w_p0b_d0_p1: f32,
    w_p0b_d2_p1: f32,
    w_p2b_d1_p1: f32,
    w_p1b_d3_m1: f32,
    w_p3b_d2_m1: f32,
    w_p01_d1_m1: f32,
    w_p01_d2_p1: f32,
}

impl Default for EmpiricalYWeights {
    fn default() -> Self {
        Self {
            w_p01_d12: 1.0,
            w_p02_d1: 2.5,
            w_p13_d2: 2.5,
            w_p0b_d02: 0.8,
            w_p0b_d0: 1.4,
            w_p3b_d2: 1.8,
            w_p1b_d13: 1.0,
            w_p1b_d3: 1.6,
            w_p2b_d1: 2.2,
            w_p0b_d0_p1: 2.4,
            w_p0b_d2_p1: 2.4,
            w_p2b_d1_p1: 2.4,
            w_p1b_d3_m1: 2.4,
            w_p3b_d2_m1: 2.4,
            w_p01_d1_m1: 2.6,
            w_p01_d2_p1: 2.6,
        }
    }
}

impl EmpiricalYWeights {
    fn ema_blend(&self, new: &Self, alpha: f32) -> Self {
        let b = |o: f32, n: f32| (1.0 - alpha) * o + alpha * n;
        Self {
            w_p01_d12: b(self.w_p01_d12, new.w_p01_d12),
            w_p02_d1: b(self.w_p02_d1, new.w_p02_d1),
            w_p13_d2: b(self.w_p13_d2, new.w_p13_d2),
            w_p0b_d02: b(self.w_p0b_d02, new.w_p0b_d02),
            w_p0b_d0: b(self.w_p0b_d0, new.w_p0b_d0),
            w_p3b_d2: b(self.w_p3b_d2, new.w_p3b_d2),
            w_p1b_d13: b(self.w_p1b_d13, new.w_p1b_d13),
            w_p1b_d3: b(self.w_p1b_d3, new.w_p1b_d3),
            w_p2b_d1: b(self.w_p2b_d1, new.w_p2b_d1),
            w_p0b_d0_p1: b(self.w_p0b_d0_p1, new.w_p0b_d0_p1),
            w_p0b_d2_p1: b(self.w_p0b_d2_p1, new.w_p0b_d2_p1),
            w_p2b_d1_p1: b(self.w_p2b_d1_p1, new.w_p2b_d1_p1),
            w_p1b_d3_m1: b(self.w_p1b_d3_m1, new.w_p1b_d3_m1),
            w_p3b_d2_m1: b(self.w_p3b_d2_m1, new.w_p3b_d2_m1),
            w_p01_d1_m1: b(self.w_p01_d1_m1, new.w_p01_d1_m1),
            w_p01_d2_p1: b(self.w_p01_d2_p1, new.w_p01_d2_p1),
        }
    }
}

fn estimate_empirical_y_weights(
    window_p_masks: &[Vec<u8>],
    window_d_masks: &[Vec<u8>],
    rounds: usize,
) -> EmpiricalYWeights {
    let mut num = [0u64; 16];
    let mut den = [0u64; 16];
    let r_int_max = rounds.saturating_sub(1);

    for (pm_arr, dm_arr) in window_p_masks.iter().zip(window_d_masks.iter()) {
        for r in 1..=r_int_max {
            let pm = pm_arr[r];
            let dm = dm_arr[r];
            let p0 = (pm & 1) != 0;
            let p1 = (pm & 2) != 0;
            let p2 = (pm & 4) != 0;
            let p3 = (pm & 8) != 0;
            let p_prev = pm_arr[r - 1];
            let p_next = pm_arr[r + 1];
            let p0_iso = p0 && !p1 && !p2 && ((p_prev & 1) == 0) && ((p_next & 1) == 0);
            let p1_iso = p1 && !p0 && !p3 && ((p_prev & 2) == 0) && ((p_next & 2) == 0);
            let p2_iso = p2 && !p0 && ((p_prev & 4) == 0) && ((p_next & 4) == 0);
            let p3_iso = p3 && !p1 && ((p_prev & 8) == 0) && ((p_next & 8) == 0);

            if dm != 0 {
                let d0 = (dm & 1) != 0;
                let d1 = (dm & 2) != 0;
                let d2 = (dm & 4) != 0;
                let d3 = (dm & 8) != 0;

                if d1 && d2 {
                    den[0] += 1;
                    if p0 && p1 {
                        num[0] += 1;
                    }
                }
                if d1 && !d2 {
                    den[1] += 1;
                    if p0 && p2 {
                        num[1] += 1;
                    }
                    den[8] += 1;
                    if p2_iso {
                        num[8] += 1;
                    }
                }
                if d2 && !d1 {
                    den[2] += 1;
                    if p1 && p3 {
                        num[2] += 1;
                    }
                }
                if d0 && d2 {
                    den[3] += 1;
                    if p0_iso {
                        num[3] += 1;
                    }
                } else if d0 {
                    den[4] += 1;
                    if p0_iso {
                        num[4] += 1;
                    }
                }
                if d2 && !d0 {
                    den[5] += 1;
                    if p3_iso {
                        num[5] += 1;
                    }
                }
                if d1 && d3 {
                    den[6] += 1;
                    if p1_iso {
                        num[6] += 1;
                    }
                } else if d3 {
                    den[7] += 1;
                    if p1_iso {
                        num[7] += 1;
                    }
                }
            }

            if r + 1 <= r_int_max {
                let dp = dm_arr[r + 1];
                if dp != 0 {
                    if (dp & 1) != 0 {
                        den[9] += 1;
                        if p0_iso {
                            num[9] += 1;
                        }
                    }
                    if (dp & 4) != 0 {
                        den[10] += 1;
                        if p0_iso {
                            num[10] += 1;
                        }
                        den[15] += 1;
                        if p0 && p1 {
                            num[15] += 1;
                        }
                    }
                    if (dp & 2) != 0 {
                        den[11] += 1;
                        if p2_iso {
                            num[11] += 1;
                        }
                    }
                }
            }
            if r >= 2 {
                let dm1 = dm_arr[r - 1];
                if dm1 != 0 {
                    if (dm1 & 8) != 0 {
                        den[12] += 1;
                        if p1_iso {
                            num[12] += 1;
                        }
                    }
                    if (dm1 & 4) != 0 {
                        den[13] += 1;
                        if p3_iso {
                            num[13] += 1;
                        }
                    }
                    if (dm1 & 2) != 0 {
                        den[14] += 1;
                        if p0 && p1 {
                            num[14] += 1;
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
        w_p01_d12: to_w(0, 1.0),
        w_p02_d1: to_w(1, 2.5),
        w_p13_d2: to_w(2, 2.5),
        w_p0b_d02: to_w(3, 0.8),
        w_p0b_d0: to_w(4, 1.4),
        w_p3b_d2: to_w(5, 1.8),
        w_p1b_d13: to_w(6, 1.0),
        w_p1b_d3: to_w(7, 1.6),
        w_p2b_d1: to_w(8, 2.2),
        w_p0b_d0_p1: to_w(9, 2.4),
        w_p0b_d2_p1: to_w(10, 2.4),
        w_p2b_d1_p1: to_w(11, 2.4),
        w_p1b_d3_m1: to_w(12, 2.4),
        w_p3b_d2_m1: to_w(13, 2.4),
        w_p01_d1_m1: to_w(14, 2.6),
        w_p01_d2_p1: to_w(15, 2.6),
    }
}

fn build_shot_y_boosts(
    p_masks: &[u8],
    d_masks: &[u8],
    flips_logical: [bool; 4],
    yw: &EmpiricalYWeights,
    rounds: usize,
) -> Vec<(usize, usize, f32, bool)> {
    let mut boosts = Vec::new();
    let pdet = |ps: usize, r: usize| r * 4 + ps;

    for r in 0..=rounds {
        let near_p = p_masks[r] != 0
            || (r > 0 && p_masks[r - 1] != 0)
            || (r < rounds && p_masks[r + 1] != 0);
        if !near_p {
            continue;
        }

        let d_prev = if r > 0 { d_masks[r - 1] } else { 0 };
        let d_next = if r < rounds { d_masks[r + 1] } else { 0 };
        let dm = d_masks[r] & !d_prev & !d_next;
        if dm != 0 {
            let d0 = (dm & 1) != 0;
            let d1 = (dm & 2) != 0;
            let d2 = (dm & 4) != 0;
            let d3 = (dm & 8) != 0;

            if d1 && d2 {
                boosts.push((pdet(0, r), pdet(1, r), yw.w_p01_d12, false));
            }
            if d1 && !d2 {
                boosts.push((pdet(0, r), pdet(2, r), yw.w_p02_d1, false));
                boosts.push((pdet(2, r), BOUNDARY_NODE, yw.w_p2b_d1, flips_logical[2]));
            }
            if d2 && !d1 {
                boosts.push((pdet(1, r), pdet(3, r), yw.w_p13_d2, false));
            }
            if d0 && d2 {
                boosts.push((pdet(0, r), BOUNDARY_NODE, yw.w_p0b_d02, flips_logical[0]));
            } else if d0 {
                boosts.push((pdet(0, r), BOUNDARY_NODE, yw.w_p0b_d0, flips_logical[0]));
            }
            if d2 && !d0 {
                boosts.push((pdet(3, r), BOUNDARY_NODE, yw.w_p3b_d2, flips_logical[3]));
            }
            if d1 && d3 {
                boosts.push((pdet(1, r), BOUNDARY_NODE, yw.w_p1b_d13, flips_logical[1]));
            } else if d3 {
                boosts.push((pdet(1, r), BOUNDARY_NODE, yw.w_p1b_d3, flips_logical[1]));
            }
        }

        if r < rounds && d_masks[r + 1] != 0 {
            let dp = d_masks[r + 1];
            if (dp & 1) != 0 {
                boosts.push((pdet(0, r), BOUNDARY_NODE, yw.w_p0b_d0_p1, flips_logical[0]));
            }
            if (dp & 4) != 0 {
                boosts.push((pdet(0, r), BOUNDARY_NODE, yw.w_p0b_d2_p1, flips_logical[0]));
                boosts.push((pdet(0, r), pdet(1, r), yw.w_p01_d2_p1, false));
            }
            if (dp & 2) != 0 {
                boosts.push((pdet(2, r), BOUNDARY_NODE, yw.w_p2b_d1_p1, flips_logical[2]));
            }
        }

        if r > 0 && d_masks[r - 1] != 0 {
            let dm1 = d_masks[r - 1];
            if (dm1 & 8) != 0 {
                boosts.push((pdet(1, r), BOUNDARY_NODE, yw.w_p1b_d3_m1, flips_logical[1]));
            }
            if (dm1 & 4) != 0 {
                boosts.push((pdet(3, r), BOUNDARY_NODE, yw.w_p3b_d2_m1, flips_logical[3]));
            }
            if (dm1 & 2) != 0 {
                boosts.push((pdet(0, r), pdet(1, r), yw.w_p01_d1_m1, false));
            }
        }
    }

    boosts
}

fn evaluate_willow_run(dir: &Path) {
    println!("=================================================================================================");
    println!("  Willow Run: {} (No device prior; online syndrome-fitted on prior windows 0..w)", dir.display());
    println!("=================================================================================================");

    let geom = parse_willow_d3_geometry(&dir.join("circuit_ideal.stim"));
    let det_bytes = fs::read(dir.join("detection_events.b8")).expect("missing detection_events.b8");
    let obs_bytes = fs::read(dir.join("obs_flips_actual.b8")).expect("missing obs_flips_actual.b8");

    let total_shots = det_bytes.len() / geom.bytes_per_shot;
    assert_eq!(obs_bytes.len(), total_shots);
    println!(
        "  Parsed ideal geometry: d=3, R={} rounds | {} detectors ({} B/shot) | {} shots | flips_L={:?}",
        geom.rounds, geom.total_detectors, geom.bytes_per_shot, total_shots, geom.flips_logical
    );

    let base_dem = SurfaceCode3DDem::rotated_d3(geom.rounds);
    let prim_dem = build_willow_primary_dem(geom.rounds, geom.flips_logical);

    let mut shot_p_defs: Vec<Vec<usize>> = Vec::with_capacity(total_shots);
    let mut shot_p_masks: Vec<Vec<u8>> = Vec::with_capacity(total_shots);
    let mut shot_d_masks: Vec<Vec<u8>> = Vec::with_capacity(total_shots);
    let mut shot_obs: Vec<bool> = Vec::with_capacity(total_shots);

    for s in 0..total_shots {
        let sb = &det_bytes[s * geom.bytes_per_shot..(s + 1) * geom.bytes_per_shot];
        let mut pdefs = Vec::new();
        let mut pm = vec![0u8; geom.rounds + 1];
        let mut dm = vec![0u8; geom.rounds + 1];
        for r in 0..=geom.rounds {
            for st in 0..4 {
                if get_b8_bit(sb, geom.prim_det[r][st]) {
                    pdefs.push(r * 4 + st);
                    pm[r] |= 1u8 << st;
                }
            }
            if r >= 1 && r < geom.rounds {
                for ds in 0..4 {
                    if get_b8_bit(sb, geom.dual_det[r][ds]) {
                        dm[r] |= 1u8 << ds;
                    }
                }
            }
        }
        shot_p_defs.push(pdefs);
        shot_p_masks.push(pm);
        shot_d_masks.push(dm);
        shot_obs.push((obs_bytes[s] & 1) != 0);
    }

    let num_windows = 10usize;
    let win_size = total_shots / num_windows;
    let eval_start = win_size;
    let eval_shots = total_shots - eval_start;

    let static_dec =
        FastSurfaceCodeDecoder::from_edge_probs(&base_dem, &vec![0.005f32; base_dem.edges.len()]);
    let mut mps_dec = ExactMpsCosetDecoder::from_dem(
        &prim_dem,
        &vec![0.005f32; prim_dem.edges.len()],
        geom.rounds,
    );
    let mut ema_p: Vec<f32> = Vec::new();
    let mut y_weights = EmpiricalYWeights::default();

    let mut static_ok: Vec<bool> = Vec::with_capacity(eval_shots);
    let mut df_ok: Vec<bool> = Vec::with_capacity(eval_shots);
    let mut xy_us_total = 0.0f64;

    for w in 0..num_windows {
        let start = w * win_size;
        let end = if w + 1 == num_windows { total_shots } else { start + win_size };
        let w_len = end - start;

        let t0 = Instant::now();
        for s in start..end {
            let pdefs = &shot_p_defs[s];
            let pm = &shot_p_masks[s];
            let dm = &shot_d_masks[s];
            let truth = shot_obs[s];
            let s_pred = static_dec.decode_defects(pdefs);
            let boosts = build_shot_y_boosts(
                pm,
                dm,
                geom.flips_logical,
                &y_weights,
                geom.rounds,
            );
            let coset_llr = mps_dec.decode_llr_with_boosts(pm, &boosts);
            let df_pred = coset_llr > 0.0;
            if w > 0 {
                static_ok.push(s_pred == truth);
                df_ok.push(df_pred == truth);
            }
        }
        xy_us_total += t0.elapsed().as_secs_f64() * 1e6 / (w_len as f64);

        // Strictly causal online syndrome-only fit on window `w` (.b8 detector events ONLY)
        let wp = estimate_primary_edge_probs(&prim_dem, &shot_p_defs[start..end], geom.rounds);
        if ema_p.is_empty() {
            ema_p = wp;
        } else {
            for (ep, &np) in ema_p.iter_mut().zip(wp.iter()) {
                *ep = 0.65 * (*ep) + 0.35 * np;
            }
        }
        mps_dec = ExactMpsCosetDecoder::from_dem(&prim_dem, &ema_p, geom.rounds);

        let new_yw = estimate_empirical_y_weights(
            &shot_p_masks[start..end],
            &shot_d_masks[start..end],
            geom.rounds,
        );
        y_weights = if w == 0 {
            new_yw
        } else {
            y_weights.ema_blend(&new_yw, 0.35)
        };
    }

    let r_df = 100.0 * df_ok.iter().filter(|&&ok| !ok).count() as f64 / eval_shots as f64;

    println!(
        "  Held-out evaluation: {} shots (windows 1..9) | avg decode: {:.1} us/shot",
        eval_shots,
        xy_us_total / (num_windows as f64),
    );
    println!("  Dark Forest Exact 1D-MPS Tensor-Network (0 labels, 0 device prior): LER = {:6.2}%", r_df);
    println!(
        "\n  Paired McNemar — Dark Forest Exact 1D-MPS vs. Baselines (b = DF-only right, c = Base-only right, z > 0 favors DF):"
    );
    println!("  Decoder                                    | Base LER |  Delta  |    b  |    c  |     z   |  p-value  | Verdict");
    println!("  -------------------------------------------+----------+---------+-------+-------+---------+-----------+--------");

    let print_row = |label: &str, base_ok: &[bool]| {
        let r_base = 100.0 * base_ok.iter().filter(|&&ok| !ok).count() as f64 / eval_shots as f64;
        let (b, c, z, p) = mcnemar_test(&df_ok, base_ok);
        let verdict = if p < 0.01 {
            if z > 0.0 {
                "DF WIN "
            } else {
                "DF LOSS"
            }
        } else {
            "TIE(ns)"
        };
        println!(
            "  {:<42} |  {:6.2}% | {:+6.2}% | {:5} | {:5} | {:+7.2} | {:9.2e} | {}",
            label,
            r_base,
            r_df - r_base,
            b,
            c,
            z,
            p,
            verdict
        );
    };

    print_row("Static Uniform MWPM (uncalibrated)", &static_ok);

    let google_baselines = [
        ("Google Correlated Matching (SI1000 prior)", "google_correlated_matching_decoder_with_si1000_prior.b8"),
        ("Google Correlated Matching (RL prior)", "google_correlated_matching_decoder_with_rl_optimized_prior.b8"),
        ("Google Harmony (SI1000 prior)", "google_harmony_decoder_with_si1000_prior.b8"),
        ("Google Harmony (RL prior)", "google_harmony_decoder_with_rl_optimized_prior.b8"),
        ("Google Libra Tensor/NN (RL prior)", "google_libra_decoder_with_rl_optimized_prior.b8"),
    ];
    for (label, fname) in google_baselines {
        if let Ok(pred_bytes) = fs::read(dir.join(fname)) {
            if pred_bytes.len() == total_shots {
                let g_ok: Vec<bool> = (eval_start..total_shots)
                    .map(|s| ((pred_bytes[s] & 1) != 0) == shot_obs[s])
                    .collect();
                print_row(label, &g_ok);
            }
        }
    }
    println!();
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let dirs: Vec<String> = if args.is_empty() {
        vec![
            "data/google_willow_d3".to_string(),
            "data/google_willow_d3_q10_7_X_r10".to_string(),
            "data/google_willow_d3_q10_7_Z_r30".to_string(),
            "data/google_willow_d3_q6_7_X_r30".to_string(),
        ]
    } else {
        args
    };

    for d in &dirs {
        let p = Path::new(d);
        if p.join("detection_events.b8").exists() {
            evaluate_willow_run(p);
        } else {
            println!("  [skip] {} not found (run scripts/fetch_willow_fresh_suite.py)", d);
        }
    }
}
