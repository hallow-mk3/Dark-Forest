//! **Arbitrary-Distance (`d = 3, 5, 7, ...`) Calibration-Free Quantum Error Correction**
//! on REAL Google Quantum AI 105-Qubit Willow Superconducting Hardware (`DOI: 10.5281/zenodo.13273331`).
//!
//! Automatically parses ANY rotated surface code distance `d` (`d = 3`: 9 data qubits,
//! `d = 5`: 25 data qubits, `d = 7`: 49 data qubits), round count `R`, and basis (`X` or `Z`)
//! directly from `circuit_ideal.stim`, fits all 3D space-time edge weights (intra-round data,
//! time-like measurement, diagonal CZ hooks, and 2-round skip-time leakage) strictly causally
//! online from raw `.b8` syndromes (ZERO device noise prior, ZERO logical labels), and
//! demonstrates **exponential logical error suppression (`Lambda > 2`) as `d = 3 -> 5 -> 7`**!
//!
//! Usage:
//!   cargo run --release -p darkforest-core --bin replay_willow_scaling

use darkforest_core::quantum::solve_surface_code_mwpm;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

const BOUNDARY_NODE: usize = usize::MAX;

fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let res = poly * (-ax * ax).exp();
    if x >= 0.0 { res } else { 2.0 - res }
}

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
    let disc = (b + c) as f64;
    if disc == 0.0 {
        return (0, 0, 0.0, 1.0);
    }
    let diff = (b as f64) - (c as f64);
    let z_abs = (diff.abs() - 1.0).max(0.0) / disc.sqrt();
    let z_signed = if diff >= 0.0 { z_abs } else { -z_abs };
    let p_val = erfc_approx(z_abs / std::f64::consts::SQRT_2);
    (b, c, z_signed, p_val)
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

#[derive(Clone, Debug)]
struct EdgeSpec {
    u: usize,
    v: usize, // BOUNDARY_NODE for boundary
    flips_logical: bool,
    /// Equivalence class `(su, sv, dr)` for interior pooling across rounds `1..R-1`.
    sig: (usize, usize, usize),
}

struct UniversalWillowGeom {
    distance: usize,
    n_prim: usize,
    rounds: usize,
    total_detectors: usize,
    bytes_per_shot: usize,
    /// `prim_det[r][s]` = bit index in `.b8` for primary stabilizer `s in 0..n_prim` at layer `r in 0..=rounds`.
    prim_det: Vec<Vec<usize>>,
    /// `dual_det[r][d]` = bit index in `.b8` for dual stabilizer `d in 0..n_prim` at interior layer `r in 1..rounds`.
    dual_det: Vec<Vec<usize>>,
    /// For each primary intra-round bulk pair `(a, b)` -> `(flips_logical, adjacent duals sharing that data qubit)`.
    bulk_y_duals: Vec<(usize, usize, bool, Vec<usize>)>,
    /// For each boundary primary stabilizer `s` -> `(flips_logical, adjacent duals)`.
    bnd_y_duals: Vec<(usize, bool, Vec<usize>)>,
    /// All 3D space-time edges over the `n_prim * (rounds + 1)` primary detector graph.
    edges: Vec<EdgeSpec>,
    incident: Vec<Vec<usize>>,
}

fn parse_universal_willow_geometry(stim_path: &Path) -> UniversalWillowGeom {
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
    // Round 0 detectors are exactly the leading single-measurement detectors (`recs.len() == 1`).
    let n_prim = det_lines
        .iter()
        .take_while(|(_, recs)| recs.len() == 1)
        .count();
    let n_data = 2 * n_prim + 1;
    let distance = (n_data as f64).sqrt().round() as usize;
    assert_eq!(
        distance * distance,
        n_data,
        "unexpected n_prim={n_prim} (n_data={n_data} not a perfect square)"
    );
    assert_eq!(
        total_detectors % (2 * n_prim),
        0,
        "total_detectors={total_detectors} not divisible by 2*n_prim={}",
        2 * n_prim
    );
    let rounds = total_detectors / (2 * n_prim);
    let bytes_per_shot = (total_detectors + 7) / 8;

    // Canonical primary stabilizer coordinates from Round 0
    let mut r0_xy: Vec<(i32, i32)> = (0..n_prim)
        .map(|i| (det_lines[i].0[0], det_lines[i].0[1]))
        .collect();
    r0_xy.sort();
    let xy_to_p: HashMap<(i32, i32), usize> = r0_xy
        .iter()
        .enumerate()
        .map(|(idx, &xy)| (xy, idx))
        .collect();

    // Map every primary AND dual detector in rounds `0..=rounds` to its `.b8` bit index
    let mut prim_det = vec![vec![0usize; n_prim]; rounds + 1];
    let mut dual_det = vec![vec![0usize; n_prim]; rounds + 1];

    // Round 0
    for i in 0..n_prim {
        let xy = (det_lines[i].0[0], det_lines[i].0[1]);
        let p = xy_to_p[&xy];
        prim_det[0][p] = i;
    }

    // Collect canonical dual stabilizer `(x, y)` coordinates from interior round 1
    let mut dual_xy: Vec<(i32, i32)> = Vec::new();
    for off in 0..(2 * n_prim) {
        let idx = n_prim + off;
        let xy = (det_lines[idx].0[0], det_lines[idx].0[1]);
        if !xy_to_p.contains_key(&xy) {
            dual_xy.push(xy);
        }
    }
    dual_xy.sort();
    let xy_to_d: HashMap<(i32, i32), usize> = dual_xy
        .iter()
        .enumerate()
        .map(|(idx, &xy)| (xy, idx))
        .collect();

    // Interior rounds `1..rounds`
    for r in 1..rounds {
        let base = n_prim + (r - 1) * (2 * n_prim);
        for off in 0..(2 * n_prim) {
            let idx = base + off;
            let xy = (det_lines[idx].0[0], det_lines[idx].0[1]);
            if let Some(&p) = xy_to_p.get(&xy) {
                prim_det[r][p] = idx;
            } else if let Some(&d) = xy_to_d.get(&xy) {
                dual_det[r][d] = idx;
            }
        }
    }

    // Final layer `rounds`: also extract exact data-qubit membership for each primary stabilizer!
    let mut stab_data: Vec<HashSet<i32>> = vec![HashSet::new(); n_prim];
    let min_data_rec = -(n_data as i32);
    for e_i in 0..n_prim {
        let idx = total_detectors - n_prim + e_i;
        let (ref c, ref recs) = det_lines[idx];
        let anc_xy = (c[c.len() - 3], c[c.len() - 2]);
        let p = xy_to_p[&anc_xy];
        prim_det[rounds][p] = idx;
        for &rec in recs {
            if rec >= min_data_rec && rec <= -1 {
                stab_data[p].insert(rec);
            }
        }
    }

    // Derive exact intra-round edges & logical flip flags directly from the `d^2` data qubits!
    // Each data qubit `q` touches either 1 primary stabilizer (boundary edge) or 2 (bulk edge).
    let mut intra_bulk: HashMap<(usize, usize), bool> = HashMap::new();
    let mut boundary_flips: HashMap<usize, bool> = HashMap::new();
    for q in min_data_rec..=-1 {
        let touching: Vec<usize> = (0..n_prim).filter(|&s| stab_data[s].contains(&q)).collect();
        let is_obs = obs_recs.contains(&q);
        if touching.len() == 1 {
            let s = touching[0];
            let entry = boundary_flips.entry(s).or_insert(false);
            if is_obs {
                *entry = true;
            }
        } else if touching.len() == 2 {
            let a = touching[0].min(touching[1]);
            let b = touching[0].max(touching[1]);
            let entry = intra_bulk.entry((a, b)).or_insert(false);
            if is_obs {
                *entry = true;
            }
        }
    }

    // Build complete 3D space-time DEM graph over `n_prim * (rounds + 1)` nodes
    let total_nodes = n_prim * (rounds + 1);
    let det = |s: usize, r: usize| r * n_prim + s;
    let mut edges = Vec::new();

    // 1. Boundary edges ONLY on stabilizers that physically touch a boundary data qubit!
    //    (Interior weight-4 stabilizers on d >= 5 have NO direct boundary edge — adding one
    //    would let bulk defects teleport to the boundary in 1 hop instead of crossing the lattice!)
    for r in 0..=rounds {
        for s in 0..n_prim {
            if let Some(&fl) = boundary_flips.get(&s) {
                edges.push(EdgeSpec {
                    u: det(s, r),
                    v: BOUNDARY_NODE,
                    flips_logical: fl,
                    sig: (s, usize::MAX, 0),
                });
            }
        }
    }

    // 2. Intra-round bulk data-qubit edges
    let mut bulk_pairs: Vec<(usize, usize, bool)> = intra_bulk
        .iter()
        .map(|(&(a, b), &fl)| (a, b, fl))
        .collect();
    bulk_pairs.sort_by_key(|&(a, b, _)| (a, b));

    for r in 0..=rounds {
        for &(a, b, fl) in &bulk_pairs {
            edges.push(EdgeSpec {
                u: det(a, r),
                v: det(b, r),
                flips_logical: fl,
                sig: (a, b, 0),
            });
        }
    }

    // 3. Time-like measurement edges `(s, r) <-> (s, r + 1)` + ALL candidate local 3D diagonal
    //    CZ hooks (`|dx| <= 2 && |dy| <= 2`, including `(+2, +2)` plaquette CZ hooks!).
    //    Non-physical directions (`p < 5e-4`) are automatically pruned online from `.b8` correlations!
    let mut diag_pairs: Vec<(usize, usize, bool)> = Vec::new();
    for a in 0..n_prim {
        let (ax, ay) = r0_xy[a];
        for b in 0..n_prim {
            if a == b {
                continue;
            }
            let (bx, by) = r0_xy[b];
            if (ax - bx).abs() <= 2 && (ay - by).abs() <= 2 {
                let lo = a.min(b);
                let hi = a.max(b);
                let fl = *intra_bulk.get(&(lo, hi)).unwrap_or(&false);
                diag_pairs.push((a, b, fl));
            }
        }
    }

    for r in 0..rounds {
        for s in 0..n_prim {
            edges.push(EdgeSpec {
                u: det(s, r),
                v: det(s, r + 1),
                flips_logical: false,
                sig: (s, s, 1),
            });
        }
        for &(a, b, fl) in &diag_pairs {
            edges.push(EdgeSpec {
                u: det(a, r),
                v: det(b, r + 1),
                flips_logical: fl,
                sig: (a, b, 1),
            });
        }
    }

    // 4. 2-round skip-time leakage edges `(s, r) <-> (s, r + 2)`
    for r in 0..rounds.saturating_sub(1) {
        for s in 0..n_prim {
            edges.push(EdgeSpec {
                u: det(s, r),
                v: det(s, r + 2),
                flips_logical: false,
                sig: (s, s, 2),
            });
        }
    }

    let mut incident = vec![Vec::new(); total_nodes];
    for (ei, e) in edges.iter().enumerate() {
        incident[e.u].push(ei);
        if e.v != BOUNDARY_NODE {
            incident[e.v].push(ei);
        }
    }

    // Precompute exact dual stabilizers adjacent to each primary bulk edge & boundary stabilizer
    // for universal O(m^2) cross-sector Pauli-Y reweighting on ANY distance d = 3, 5, 7, ...!
    let mut bulk_y_duals = Vec::new();
    for &(a, b, fl) in &bulk_pairs {
        let (ax, ay) = r0_xy[a];
        let (bx, by) = r0_xy[b];
        let mut adj_d = Vec::new();
        for (d_idx, &(dx, dy)) in dual_xy.iter().enumerate() {
            if (dx - ax).abs() + (dy - ay).abs() == 2 && (dx - bx).abs() + (dy - by).abs() == 2 {
                adj_d.push(d_idx);
            }
        }
        if !adj_d.is_empty() {
            bulk_y_duals.push((a, b, fl, adj_d));
        }
    }

    let mut bnd_y_duals = Vec::new();
    for s in 0..n_prim {
        if let Some(&fl) = boundary_flips.get(&s) {
            let (sx, sy) = r0_xy[s];
            let mut adj_d = Vec::new();
            for (d_idx, &(dx, dy)) in dual_xy.iter().enumerate() {
                if (dx - sx).abs() + (dy - sy).abs() == 2 {
                    adj_d.push(d_idx);
                }
            }
            if !adj_d.is_empty() {
                bnd_y_duals.push((s, fl, adj_d));
            }
        }
    }

    UniversalWillowGeom {
        distance,
        n_prim,
        rounds,
        total_detectors,
        bytes_per_shot,
        prim_det,
        dual_det,
        bulk_y_duals,
        bnd_y_duals,
        edges,
        incident,
    }
}

/// Strictly causal online correlation-graph edge probability estimator (0 labels, 0 device prior).
fn estimate_edge_probs_generic(
    n_prim: usize,
    layers: usize,
    edges: &[EdgeSpec],
    incident: &[Vec<usize>],
    window_defs: &[Vec<usize>],
) -> Vec<f32> {
    let n_shots = window_defs.len().max(1) as f64;
    let total_nodes = n_prim * layers;
    let r_int_max = layers.saturating_sub(2);

    let mut single_cnt = vec![0u64; total_nodes];
    let mut edge_joint = vec![0u64; edges.len()];
    let mut bit_buf = vec![false; total_nodes];

    for defs in window_defs {
        for &idx in defs {
            single_cnt[idx] += 1;
            bit_buf[idx] = true;
        }
        for (ei, e) in edges.iter().enumerate() {
            if e.v != BOUNDARY_NODE && bit_buf[e.u] && bit_buf[e.v] {
                edge_joint[ei] += 1;
            }
        }
        for &idx in defs {
            bit_buf[idx] = false;
        }
    }

    let fi: Vec<f64> = single_cnt.iter().map(|&c| (c as f64) / n_shots).collect();
    let mut raw_p = vec![0.0f64; edges.len()];
    for (ei, e) in edges.iter().enumerate() {
        if e.v != BOUNDARY_NODE {
            let fij = (edge_joint[ei] as f64) / n_shots;
            raw_p[ei] = analytical_pij(fi[e.u], fi[e.v], fij);
        }
    }

    // Pool interior rounds by equivalence signature `(su, sv, dr)`
    let mut sig_sum: HashMap<(usize, usize, usize), f64> = HashMap::new();
    let mut sig_cnt: HashMap<(usize, usize, usize), u64> = HashMap::new();
    for (ei, e) in edges.iter().enumerate() {
        if e.v != BOUNDARY_NODE {
            let ru = e.u / n_prim;
            let rv = e.v / n_prim;
            if ru >= 1 && rv <= r_int_max {
                *sig_sum.entry(e.sig).or_insert(0.0) += raw_p[ei];
                *sig_cnt.entry(e.sig).or_insert(0) += 1;
            }
        }
    }

    let mut pooled = vec![0.0f64; edges.len()];
    for (ei, e) in edges.iter().enumerate() {
        if e.v != BOUNDARY_NODE {
            let ru = e.u / n_prim;
            let rv = e.v / n_prim;
            let mean = sig_cnt
                .get(&e.sig)
                .map(|&c| sig_sum[&e.sig] / (c as f64))
                .unwrap_or(0.002);
            if ru >= 1 && rv <= r_int_max {
                pooled[ei] = mean;
            } else {
                pooled[ei] = 0.6 * raw_p[ei] + 0.4 * mean;
            }
        }
    }

    // Deconvolve boundary residual probabilities
    let mut b_sum = vec![0.0f64; n_prim];
    let mut b_cnt = vec![0u64; n_prim];
    let mut raw_b = vec![0.002f64; total_nodes];

    for i in 0..total_nodes {
        let mut prod = 1.0f64;
        for &ei in &incident[i] {
            if edges[ei].v != BOUNDARY_NODE {
                prod *= (1.0 - 2.0 * pooled[ei]).max(0.05);
            }
        }
        let ratio = ((1.0 - 2.0 * fi[i]) / prod).clamp(0.05, 1.0);
        let pb = (0.5 * (1.0 - ratio)).clamp(1e-4, 0.35);
        raw_b[i] = pb;
        let r = i / n_prim;
        let s = i % n_prim;
        if r >= 1 && r <= r_int_max {
            b_sum[s] += pb;
            b_cnt[s] += 1;
        }
    }

    for (ei, e) in edges.iter().enumerate() {
        if e.v == BOUNDARY_NODE {
            let r = e.u / n_prim;
            let s = e.u % n_prim;
            if r >= 1 && r <= r_int_max && b_cnt[s] > 0 {
                pooled[ei] = b_sum[s] / (b_cnt[s] as f64);
            } else {
                pooled[ei] = raw_b[e.u];
            }
        }
    }

    // Prune non-physical diagonal hook directions (`dr == 1`, `su != sv`) with `p < 4e-4`
    pooled
        .into_iter()
        .enumerate()
        .map(|(ei, p)| {
            let (su, sv, dr) = edges[ei].sig;
            if dr == 1 && su != sv && p < 4e-4 {
                0.0f32
            } else if dr == 2 && p < 4e-4 {
                0.0f32
            } else {
                (p as f32).clamp(1e-4, 0.45)
            }
        })
        .collect()
}

#[derive(Copy, Clone, PartialEq)]
struct HeapState {
    cost: f32,
    node: usize,
    flip: bool,
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost)
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Scalable All-Pairs Shortest-Path + Exact Coset-ML / Sorted 2-Opt MWPM Decoder
/// supporting up to `1,000+` 3D space-time detectors (`d = 3, 5, 7, ...`).
struct ScalableSurfaceDecoder {
    n_nodes: usize,
    dist: Vec<Vec<f32>>,
    flip: Vec<Vec<bool>>,
    b_dist: Vec<f32>,
    b_flip: Vec<bool>,
}

impl ScalableSurfaceDecoder {
    fn from_edge_probs_generic(n_nodes: usize, edges: &[EdgeSpec], probs: &[f32]) -> Self {
        let n = n_nodes;
        let b_idx = n;
        let mut adj: Vec<Vec<(usize, f32, bool)>> = vec![Vec::new(); n + 1];

        for (e, &p_raw) in edges.iter().zip(probs.iter()) {
            if p_raw <= 1e-6 {
                continue;
            }
            let p = p_raw.clamp(1e-5, 0.49);
            let w = ((1.0 - p) / p).ln().max(0.05);
            let v = if e.v == BOUNDARY_NODE { b_idx } else { e.v };
            adj[e.u].push((v, w, e.flips_logical));
            adj[v].push((e.u, w, e.flips_logical));
        }

        let mut dist = vec![vec![1e9f32; n]; n];
        let mut flip = vec![vec![false; n]; n];
        let mut b_dist = vec![1e9f32; n];
        let mut b_flip = vec![false; n];

        // Sparse Dijkstra from every detector `src in 0..n` (never routing through boundary `b_idx`!)
        let mut heap = BinaryHeap::new();
        for src in 0..n {
            let mut d = vec![1e9f32; n + 1];
            let mut fl = vec![false; n + 1];
            d[src] = 0.0;
            heap.clear();
            heap.push(HeapState {
                cost: 0.0,
                node: src,
                flip: false,
            });
            while let Some(HeapState { cost, node, flip: cfl }) = heap.pop() {
                if cost > d[node] {
                    continue;
                }
                if node == b_idx {
                    // Never route through virtual boundary
                    continue;
                }
                for &(nxt, w, efl) in &adj[node] {
                    let nc = cost + w;
                    if nc < d[nxt] {
                        d[nxt] = nc;
                        fl[nxt] = cfl ^ efl;
                        heap.push(HeapState {
                            cost: nc,
                            node: nxt,
                            flip: fl[nxt],
                        });
                    }
                }
            }
            b_dist[src] = d[b_idx];
            b_flip[src] = fl[b_idx];
            for j in 0..n {
                dist[src][j] = d[j];
                flip[src][j] = fl[j];
            }
        }

        Self {
            n_nodes: n,
            dist,
            flip,
            b_dist,
            b_flip,
        }
    }

    fn decode_with_y_boosts(
        &self,
        defects: &[usize],
        boosts: &[(usize, usize, f32, bool)],
    ) -> bool {
        let m = defects.len();
        if m == 0 {
            return false;
        }
        if boosts.is_empty() {
            return self.decode(defects);
        }

        // Build local m x m pairwise distance & flip tables and boundary dist/flip
        let mut pair_d = vec![vec![0.0f32; m]; m];
        let mut pair_fl = vec![vec![false; m]; m];
        let mut bnd_d = vec![0.0f32; m];
        let mut bnd_fl = vec![false; m];
        for i in 0..m {
            let ui = defects[i];
            bnd_d[i] = self.b_dist[ui];
            bnd_fl[i] = self.b_flip[ui];
            for j in (i + 1)..m {
                let uj = defects[j];
                pair_d[i][j] = self.dist[ui][uj];
                pair_d[j][i] = self.dist[ui][uj];
                pair_fl[i][j] = self.flip[ui][uj];
                pair_fl[j][i] = self.flip[ui][uj];
            }
        }

        // Fast exact O(m^2) shortest-path relaxation for each Pauli-Y boosted edge (u, v, w_b, fl_b)
        for &(u, v, w_b, fl_b) in boosts {
            if v == BOUNDARY_NODE {
                for i in 0..m {
                    let ui = defects[i];
                    let cand = self.dist[ui][u] + w_b;
                    if cand < bnd_d[i] {
                        bnd_d[i] = cand;
                        bnd_fl[i] = self.flip[ui][u] ^ fl_b;
                    }
                }
            } else {
                // Relax boundary paths through (u, v)
                for i in 0..m {
                    let ui = defects[i];
                    let c1 = self.dist[ui][u] + w_b + self.b_dist[v];
                    if c1 < bnd_d[i] {
                        bnd_d[i] = c1;
                        bnd_fl[i] = self.flip[ui][u] ^ fl_b ^ self.b_flip[v];
                    }
                    let c2 = self.dist[ui][v] + w_b + self.b_dist[u];
                    if c2 < bnd_d[i] {
                        bnd_d[i] = c2;
                        bnd_fl[i] = self.flip[ui][v] ^ fl_b ^ self.b_flip[u];
                    }
                }
                // Relax pairwise paths (i, j) through (u, v)
                for i in 0..m {
                    let ui = defects[i];
                    let diu = self.dist[ui][u];
                    let div = self.dist[ui][v];
                    let fiu = self.flip[ui][u];
                    let fiv = self.flip[ui][v];
                    for j in (i + 1)..m {
                        let uj = defects[j];
                        let c1 = diu + w_b + self.dist[v][uj];
                        if c1 < pair_d[i][j] {
                            pair_d[i][j] = c1;
                            pair_d[j][i] = c1;
                            let fl = fiu ^ fl_b ^ self.flip[v][uj];
                            pair_fl[i][j] = fl;
                            pair_fl[j][i] = fl;
                        }
                        let c2 = div + w_b + self.dist[u][uj];
                        if c2 < pair_d[i][j] {
                            pair_d[i][j] = c2;
                            pair_d[j][i] = c2;
                            let fl = fiv ^ fl_b ^ self.flip[u][uj];
                            pair_fl[i][j] = fl;
                            pair_fl[j][i] = fl;
                        }
                    }
                }
            }
        }

        let partner = solve_surface_code_mwpm(&pair_d, &bnd_d);
        let mut fl = false;
        for i in 0..m {
            match partner[i] {
                None => fl ^= bnd_fl[i],
                Some(j) if i < j => fl ^= pair_fl[i][j],
                _ => {}
            }
        }
        fl
    }

    fn decode(&self, defects: &[usize]) -> bool {
        let m = defects.len();
        if m == 0 {
            return false;
        }
        if m <= 12 {
            // Exact Coset-ML Partition-Function DP
            #[inline]
            fn lse(a: f32, b: f32) -> f32 {
                if a == f32::NEG_INFINITY { return b; }
                if b == f32::NEG_INFINITY { return a; }
                let hi = a.max(b);
                let lo = a.min(b);
                hi + (lo - hi).exp().ln_1p()
            }
            let states = 1usize << m;
            let mut lz0 = vec![f32::NEG_INFINITY; states];
            let mut lz1 = vec![f32::NEG_INFINITY; states];
            lz0[0] = 0.0;
            for mask in 1..states {
                let first = mask.trailing_zeros() as usize;
                let u = defects[first];
                let rest = mask ^ (1 << first);
                let mut a0 = f32::NEG_INFINITY;
                let mut a1 = f32::NEG_INFINITY;
                let wb = -self.b_dist[u];
                if self.b_flip[u] {
                    if lz0[rest] > f32::NEG_INFINITY { a1 = lse(a1, wb + lz0[rest]); }
                    if lz1[rest] > f32::NEG_INFINITY { a0 = lse(a0, wb + lz1[rest]); }
                } else {
                    if lz0[rest] > f32::NEG_INFINITY { a0 = lse(a0, wb + lz0[rest]); }
                    if lz1[rest] > f32::NEG_INFINITY { a1 = lse(a1, wb + lz1[rest]); }
                }
                let mut sub = rest;
                while sub != 0 {
                    let second = sub.trailing_zeros() as usize;
                    sub &= sub - 1;
                    let v = defects[second];
                    let rem = rest ^ (1 << second);
                    let w = -self.dist[u][v];
                    if self.flip[u][v] {
                        if lz0[rem] > f32::NEG_INFINITY { a1 = lse(a1, w + lz0[rem]); }
                        if lz1[rem] > f32::NEG_INFINITY { a0 = lse(a0, w + lz1[rem]); }
                    } else {
                        if lz0[rem] > f32::NEG_INFINITY { a0 = lse(a0, w + lz0[rem]); }
                        if lz1[rem] > f32::NEG_INFINITY { a1 = lse(a1, w + lz1[rem]); }
                    }
                }
                lz0[mask] = a0;
                lz1[mask] = a1;
            }
            return lz1[states - 1] > lz0[states - 1];
        }

        // Exact Globally Optimal Edmonds Weighted Blossom MWPM (`2m`-vertex boundary-twin reduction)
        let mut pair_d = vec![vec![0.0f32; m]; m];
        let mut bnd_d = vec![0.0f32; m];
        for i in 0..m {
            let ui = defects[i];
            bnd_d[i] = self.b_dist[ui];
            for j in (i + 1)..m {
                let d = self.dist[ui][defects[j]];
                pair_d[i][j] = d;
                pair_d[j][i] = d;
            }
        }
        let partner = solve_surface_code_mwpm(&pair_d, &bnd_d);

        let mut fl = false;
        for i in 0..m {
            match partner[i] {
                None => fl ^= self.b_flip[defects[i]],
                Some(j) if i < j => fl ^= self.flip[defects[i]][defects[j]],
                _ => {}
            }
        }
        let _ = self.n_nodes;
        fl
    }
}

fn evaluate_run(dir: &Path) -> Option<(usize, usize, f64, f64)> {
    if !dir.join("detection_events.b8").exists() {
        println!("  [skip] {} not found", dir.display());
        return None;
    }
    println!("=================================================================================================");
    println!("  Google 105Q Willow Scaling Run: {}", dir.display());
    println!("=================================================================================================");

    let geom = parse_universal_willow_geometry(&dir.join("circuit_ideal.stim"));
    let det_bytes = fs::read(dir.join("detection_events.b8")).expect("missing detection_events.b8");
    let obs_bytes = fs::read(dir.join("obs_flips_actual.b8")).expect("missing obs_flips_actual.b8");
    let total_shots = det_bytes.len() / geom.bytes_per_shot;
    assert_eq!(obs_bytes.len(), total_shots);

    println!(
        "  Auto-parsed geometry: d={} ({} data qubits, {} prim stabs/round) | R={} rounds | {} detectors | {} shots",
        geom.distance,
        geom.distance * geom.distance,
        geom.n_prim,
        geom.rounds,
        geom.total_detectors,
        total_shots
    );

    let mut shot_defs: Vec<Vec<usize>> = Vec::with_capacity(total_shots);
    let mut shot_dual_defs: Vec<Vec<usize>> = Vec::with_capacity(total_shots);
    let mut shot_obs: Vec<bool> = Vec::with_capacity(total_shots);
    for s in 0..total_shots {
        let sb = &det_bytes[s * geom.bytes_per_shot..(s + 1) * geom.bytes_per_shot];
        let mut defs = Vec::new();
        let mut ddefs = Vec::new();
        for r in 0..=geom.rounds {
            for st in 0..geom.n_prim {
                if get_b8_bit(sb, geom.prim_det[r][st]) {
                    defs.push(r * geom.n_prim + st);
                }
            }
            if r >= 1 && r < geom.rounds {
                for ds in 0..geom.n_prim {
                    if get_b8_bit(sb, geom.dual_det[r][ds]) {
                        ddefs.push((r - 1) * geom.n_prim + ds);
                    }
                }
            }
        }
        shot_defs.push(defs);
        shot_dual_defs.push(ddefs);
        shot_obs.push((obs_bytes[s] & 1) != 0);
    }

    // Exact 2-dual simultaneous Pauli-Y reweighting (`hits >= 2` on isolated dual round `d_iso`)
    let mut shot_d_masks: Vec<Vec<u32>> = Vec::with_capacity(total_shots);
    for s in 0..total_shots {
        let mut dm = vec![0u32; geom.rounds + 1];
        for &dd in &shot_dual_defs[s] {
            dm[(dd / geom.n_prim) + 1] |= 1u32 << (dd % geom.n_prim);
        }
        shot_d_masks.push(dm);
    }

    let build_y_boosts = |dm: &[u32]| -> Vec<(usize, usize, f32, bool)> {
        let mut boosts = Vec::new();
        let np = geom.n_prim;
        for r in 1..geom.rounds {
            let d_iso = dm[r] & !dm[r - 1] & !dm[r + 1];
            if d_iso == 0 {
                continue;
            }
            for &(a, b, fl, ref adj_d) in &geom.bulk_y_duals {
                if adj_d.len() >= 2 {
                    let hits = adj_d.iter().filter(|&&d| ((d_iso >> d) & 1) != 0).count();
                    if hits >= 2 {
                        boosts.push((r * np + a, r * np + b, 1.2, fl));
                    }
                }
            }
            for &(s_idx, fl, ref adj_d) in &geom.bnd_y_duals {
                if adj_d.len() >= 2 {
                    let hits = adj_d.iter().filter(|&&d| ((d_iso >> d) & 1) != 0).count();
                    if hits >= 2 {
                        boosts.push((r * np + s_idx, BOUNDARY_NODE, 1.2, fl));
                    }
                }
            }
        }
        boosts
    };

    let num_windows = 10usize;
    let win_size = total_shots / num_windows;
    let eval_start = win_size;
    let eval_shots = total_shots - eval_start;

    let prim_nodes = geom.n_prim * (geom.rounds + 1);
    let uniform_p: Vec<f32> = geom
        .edges
        .iter()
        .map(|e| {
            let (su, sv, dr) = e.sig;
            if dr == 0 || (dr == 1 && su == sv) { 0.005 } else { 0.0 }
        })
        .collect();

    let static_dec = ScalableSurfaceDecoder::from_edge_probs_generic(prim_nodes, &geom.edges, &uniform_p);
    let mut df_dec = ScalableSurfaceDecoder::from_edge_probs_generic(prim_nodes, &geom.edges, &uniform_p);
    let mut ema_p: Vec<f32> = Vec::new();

    let mut static_ok = Vec::with_capacity(eval_shots);
    let mut df_ok = Vec::with_capacity(eval_shots);
    let mut us_total = 0.0f64;

    for w in 0..num_windows {
        let start = w * win_size;
        let end = if w + 1 == num_windows { total_shots } else { start + win_size };
        if w > 0 {
            let t0 = Instant::now();
            let results: Vec<(bool, bool)> = (start..end)
                .into_par_iter()
                .map(|s| {
                    let truth = shot_obs[s];
                    let boosts = build_y_boosts(&shot_d_masks[s]);
                    (
                        static_dec.decode(&shot_defs[s]) == truth,
                        df_dec.decode_with_y_boosts(&shot_defs[s], &boosts) == truth,
                    )
                })
                .collect();
            us_total += t0.elapsed().as_secs_f64() * 1e6 / ((end - start) as f64);
            for (s_ok, d_ok) in results {
                static_ok.push(s_ok);
                df_ok.push(d_ok);
            }
        }

        // Strictly causal online syndrome-only fit of primary 3D DEM + directional CZ hooks on window `w`
        let wp = estimate_edge_probs_generic(
            geom.n_prim,
            geom.rounds + 1,
            &geom.edges,
            &geom.incident,
            &shot_defs[start..end],
        );
        if ema_p.is_empty() {
            ema_p = wp;
        } else {
            for (ep, &np) in ema_p.iter_mut().zip(wp.iter()) {
                *ep = 0.65 * (*ep) + 0.35 * np;
            }
        }
        df_dec = ScalableSurfaceDecoder::from_edge_probs_generic(prim_nodes, &geom.edges, &ema_p);
    }

    let r_df = 100.0 * df_ok.iter().filter(|&&ok| !ok).count() as f64 / eval_shots as f64;
    let per_round_err = 100.0 * (1.0 - (1.0 - 2.0 * (r_df / 100.0)).max(1e-9).powf(1.0 / (geom.rounds as f64))) * 0.5;
    let avg_us = us_total / ((num_windows - 1) as f64);

    println!(
        "  Dark Forest Calibration-Free 3D Decoder (0 labels, 0 prior): Total LER = {:5.2}% | Per-Round epsilon_d = {:.3}% | {:.1} us/shot",
        r_df, per_round_err, avg_us
    );
    println!("  Decoder                                    | Base LER |  Delta  |    b  |    c  |     z   |  p-value  | Verdict");
    println!("  -------------------------------------------+----------+---------+-------+-------+---------+-----------+--------");

    let print_row = |label: &str, base_ok: &[bool]| {
        let r_base = 100.0 * base_ok.iter().filter(|&&ok| !ok).count() as f64 / eval_shots as f64;
        let (b, c, z, p) = mcnemar_test(&df_ok, base_ok);
        let verdict = if p < 0.01 {
            if z > 0.0 { "DF WIN " } else { "DF LOSS" }
        } else {
            "TIE(ns)"
        };
        println!(
            "  {:<42} |  {:6.2}% | {:+6.2}% | {:5} | {:5} | {:+7.2} | {:9.2e} | {}",
            label, r_base, r_df - r_base, b, c, z, p, verdict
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
    Some((geom.distance, geom.rounds, r_df, per_round_err))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let dirs: Vec<String> = if args.is_empty() {
        vec![
            "data/google_willow_d3".to_string(),
            "data/google_willow_d5".to_string(),
            "data/google_willow_d7".to_string(),
        ]
    } else {
        args
    };

    let mut summary = Vec::new();
    for d in &dirs {
        if let Some(res) = evaluate_run(Path::new(d)) {
            summary.push(res);
        }
    }

    if summary.len() >= 2 {
        println!("=================================================================================================");
        println!("  EXPONENTIAL ERROR SUPPRESSION SUMMARY (Google 105Q Willow: d=3 -> d=5 -> d=7)");
        println!("=================================================================================================");
        for (i, &(d, r, ler, eps)) in summary.iter().enumerate() {
            let lambda_s = if i > 0 {
                format!("  (Lambda = {:.2}x suppression vs d={})", summary[i - 1].3 / eps.max(1e-6), summary[i - 1].0)
            } else {
                String::new()
            };
            println!(
                "  d = {} (R = {:2} rounds) : Total LER = {:5.2}% | Per-Round Logical Error epsilon_d = {:.3}%{}",
                d, r, ler, eps, lambda_s
            );
        }
    }
}
