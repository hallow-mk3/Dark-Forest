//! **Joint X+Z Sum-Product Belief Propagation + Dual-Correlated Belief-Matching + Perturb-and-MAP**
//! **+ Causal Syndrome-Only Moment-Matching & BP-EM Hardware Calibrator**
//! **+ Zero-Allocation CSR Engine, Soft Analog IQ Readout & Production Facade**
//!
//! Operates directly on a `CompiledCircuitDem` produced from any Stim circuit:
//! 1. **Serial Damped Fractional Sum-Product BP** (`msg_scale` check-to-variable attenuation
//!    correcting 4-cycle Bethe overcounting) in both reference `f64` and zero-allocation
//!    flat-CSR `f32` engines (with fast Forward-Backward symmetric sweeps).
//! 2. **Exact Negative-Weight Free-Energy Belief-Matching & Coset-Z Ensemble**:
//!    Projects the Joint X+Z posteriors onto the primary-sector 3D matching graph, handles
//!    `q > 0.5` (`w < 0`) exactly by pre-flipping endpoints and observable parity, runs
//!    exact target-bounded Free-Energy (Log-Sum-Exp) Dijkstra, and solves exact globally
//!    optimal Edmonds Weighted Blossom MWPM.
//! 3. **Soft Analog IQ Readout Support**:
//!    Accepts continuous per-detector readout log-likelihood ratios (`|LLR_IQ[d]|`) and
//!    combines them Bayesian-exact with measurement-error hyperedges.
//! 4. **Strictly Causal Syndrome-Only Hardware Calibration (0 Logical Labels)**:
//!    Zero-bias empirical pairwise/marginal moment matching (GIS/IPF) and Dirichlet MAP-EM.
//! 5. **Production Facade (`ProductionQecDecoder`)**:
//!    Clean fallible Rust API with `DecodeMode::{Realtime, Balanced, MaxAccuracy}`,
//!    latency/convergence `QecTelemetry` (`p50/p95/p99`), and JSON weight checkpoints.

use crate::quantum::blossom_mwpm::{solve_surface_code_mwpm, BlossomWorkspace};
use crate::quantum::joint_mps::JointXZMpsDecoder;
use crate::quantum::mwpm_sparse::{solve_pruned_components_mwpm_ws, SparseMwpmWorkspace};
use crate::quantum::sparse_blossom::SparseBlossomWorkspace;
use crate::quantum::stim_dem::{
    try_compile_dem_from_stim_file, try_compile_dem_from_stim_str, CircuitNoiseParams,
    CompiledCircuitDem,
};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
use std::time::Instant;


mod bp;
mod calibration;
mod matching;
mod production;

pub use production::ProductionQecDecoder;
const BOUNDARY_NODE: usize = usize::MAX;

/// Operational latency/accuracy profile for production QEC decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecodeMode {
    /// Fastest single-shot CSR BP (12 iters) + bounded Free-Energy MWPM (`K=1`).
    Realtime,
    /// Balanced CSR BP (20 iters) + Coset-Z Perturb-and-MAP (`K=9, sigma=1.0`).
    Balanced,
    /// Adaptive Cascade 4-Member Continuous Log-Odds Soft Coset-Z Ensemble.
    MaxAccuracy,
}

impl DecodeMode {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "realtime" | "rt" | "fast" => Ok(Self::Realtime),
            "balanced" | "bal" => Ok(Self::Balanced),
            "max" | "max_accuracy" | "maxaccuracy" | "accuracy" => Ok(Self::MaxAccuracy),
            other => bail!("unknown decode mode '{other}' (expected realtime, balanced, or max)"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Realtime => "realtime",
            Self::Balanced => "balanced",
            Self::MaxAccuracy => "max",
        }
    }
}

/// Latency and BP convergence telemetry for a batch decode run.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct QecTelemetry {
    pub shots_decoded: u64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub bp_conv_rate: f64,
}

/// Serializable checkpoint of calibrated DEM hyperedge probabilities.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QecWeightsCheckpoint {
    pub num_detectors: usize,
    pub num_hyperedges: usize,
    pub he_probs: Vec<f64>,
}

/// Reusable zero-allocation scratch workspace for flat-CSR `f32` Sum-Product BP.
#[derive(Clone, Debug)]
pub struct BpWorkspace {
    pub c2v: Vec<f32>,
    pub post_llr: Vec<f32>,
    pub avg_llr: Vec<f32>,
    pub tanh_buf: Vec<f32>,
    pub pref_buf: Vec<f32>,
    pub syn_check: Vec<u8>,
    pub active_check_gen: Vec<u32>,
    pub active_var_gen: Vec<u32>,
    pub active_checks: Vec<usize>,
    pub active_vars: Vec<usize>,
    pub active_avg: Vec<f32>,
    pub ext_touched_checks: Vec<usize>,
    pub gen: u32,
}

impl BpWorkspace {
    pub fn new(num_checks: usize, num_vars: usize, total_incidences: usize) -> Self {
        Self {
            c2v: vec![0.0f32; total_incidences],
            post_llr: vec![0.0f32; num_vars],
            avg_llr: vec![0.0f32; num_vars],
            tanh_buf: Vec::with_capacity(32),
            pref_buf: Vec::with_capacity(32),
            syn_check: vec![0u8; num_checks],
            active_check_gen: vec![0u32; num_checks],
            active_var_gen: vec![0u32; num_vars],
            active_checks: Vec::with_capacity(num_checks.min(128)),
            active_vars: Vec::with_capacity(num_vars.min(512)),
            active_avg: Vec::with_capacity(num_vars.min(512)),
            ext_touched_checks: Vec::with_capacity(64),
            gen: 0,
        }
    }
}

/// Reusable zero-allocation scratch workspace for bounded Free-Energy Dijkstra & MWPM.
#[derive(Clone, Debug)]
pub struct MwpmWorkspace {
    pub eff_syn: Vec<u8>,
    pub edge_w: Vec<f32>,
    pub dist: Vec<f32>,
    pub z0: Vec<f32>,
    pub z1: Vec<f32>,
    pub seen_gen: Vec<u32>,
    pub gen: u32,
    pub heap: BinaryHeap<HeapItem>,
    pub defects: Vec<usize>,
    pub is_target: Vec<u8>,
    pub edge_w_gen: Vec<u32>,
    pub edge_w_cur_gen: u32,
    pub touched_edges: Vec<usize>,
    pub touched_prim_nodes: Vec<usize>,
    pub prim_syn_gen: Vec<u32>,
    pub prim_syn_cur_gen: u32,
    pub sparse: SparseMwpmWorkspace,
    pub sparse_blossom_prim: SparseBlossomWorkspace,
    pub sparse_blossom_dual: SparseBlossomWorkspace,
    pub matched_dual_buf: Vec<usize>,
    pub fired_prim_buf: Vec<usize>,
    pub fired_dual_buf: Vec<usize>,
    pub blossom: BlossomWorkspace,
}

impl MwpmWorkspace {
    pub fn new(num_prim: usize, num_prim_edges: usize) -> Self {
        Self::new_with_dual(num_prim, num_prim_edges, 0)
    }

    pub fn new_with_dual(num_prim: usize, num_prim_edges: usize, num_dual: usize) -> Self {
        Self {
            eff_syn: vec![0u8; num_prim],
            edge_w: vec![0.0f32; num_prim_edges],
            dist: vec![1e9f32; num_prim + 1],
            z0: vec![f32::NEG_INFINITY; num_prim + 1],
            z1: vec![f32::NEG_INFINITY; num_prim + 1],
            seen_gen: vec![0u32; num_prim + 1],
            gen: 0,
            heap: BinaryHeap::with_capacity(128),
            defects: Vec::with_capacity(64),
            is_target: vec![0u8; num_prim + 1],
            edge_w_gen: vec![0u32; num_prim_edges],
            edge_w_cur_gen: 0,
            touched_edges: Vec::with_capacity(128),
            touched_prim_nodes: Vec::with_capacity(128),
            prim_syn_gen: vec![0u32; num_prim],
            prim_syn_cur_gen: 0,
            sparse: SparseMwpmWorkspace::new(num_prim),
            sparse_blossom_prim: SparseBlossomWorkspace::new(num_prim),
            sparse_blossom_dual: SparseBlossomWorkspace::new(num_dual),
            matched_dual_buf: Vec::with_capacity(64),
            fired_prim_buf: Vec::with_capacity(64),
            fired_dual_buf: Vec::with_capacity(64),
            blossom: BlossomWorkspace::new(),
        }
    }

    #[inline(always)]
    pub fn next_edge_gen(&mut self) -> u32 {
        self.edge_w_cur_gen = self.edge_w_cur_gen.wrapping_add(1);
        if self.edge_w_cur_gen == 0 {
            self.edge_w_gen.fill(0);
            self.edge_w_cur_gen = 1;
        }
        self.edge_w_cur_gen
    }

    #[inline(always)]
    pub fn next_prim_syn_gen(&mut self) -> u32 {
        self.prim_syn_cur_gen = self.prim_syn_cur_gen.wrapping_add(1);
        if self.prim_syn_cur_gen == 0 {
            self.prim_syn_gen.fill(0);
            self.prim_syn_cur_gen = 1;
        }
        self.prim_syn_cur_gen
    }

    #[inline(always)]
    pub fn next_gen(&mut self) -> u32 {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.seen_gen.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

/// Fast rational `tanh(x)` approximation (`f32`), accurate within `< 2e-4` over `[-5, 5]`.
#[inline(always)]
pub fn fast_tanh_f32(x: f32) -> f32 {
    if x >= 4.97 {
        return 0.99990;
    }
    if x <= -4.97 {
        return -0.99990;
    }
    let x2 = x * x;
    let a = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let b = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    a / b
}

/// Fast log-free-ish `atanh(x)` for `|x| < 1` using exact `f32::ln` (faster than libm `f64::atanh`).
#[inline(always)]
pub fn fast_atanh_f32(x: f32) -> f32 {
    let xc = x.clamp(-0.999995, 0.999995);
    0.5 * ((1.0 + xc) / (1.0 - xc)).ln()
}

#[inline(always)]
fn lse_f32(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

/// A single-sector projected edge in the 3D matching graph (primary or dual),
/// linking to all underlying Joint X+Z hyperedges that project onto `(u, v, obs_mask)`.
#[derive(Clone, Debug)]
pub struct ProjectedPrimEdge {
    pub u: usize,
    pub v: usize, // BOUNDARY_NODE for boundary
    pub flips_logical: bool,
    pub obs_mask: u64,
    /// Indices into `dem.hyperedges` that project onto this edge.
    pub hyperedge_indices: Vec<usize>,
}

/// Reusable Joint X+Z Sum-Product BP + Dual-Correlated Perturb-and-MAP Belief-Matching decoder.
#[derive(Clone)]
pub struct CircuitBeliefMatchingDecoder {
    pub num_detectors: usize,
    pub num_prim: usize,
    pub num_dual: usize,
    pub num_observables: usize,
    /// Map global detector index -> primary local index (`0..num_prim`), or `usize::MAX` if dual.
    pub det_to_prim: Vec<usize>,
    /// Map global detector index -> dual local index (`0..num_dual`), or `usize::MAX` if primary.
    pub det_to_dual: Vec<usize>,
    /// Hyperedge detector lists (`0..num_detectors`).
    pub he_dets: Vec<Vec<usize>>,
    pub he_flips: Vec<bool>,
    pub he_obs_masks: Vec<u64>,
    pub he_probs: Vec<f64>,
    pub he_prior_llr: Vec<f64>,
    pub he_equiv: Vec<usize>,
    pub num_equiv: usize,
    /// Adjacency for reference `f64` BP.
    check_adj: Vec<Vec<(usize, usize)>>,
    var_adj: Vec<Vec<(usize, usize)>>,
    /// Flat CSR arrays for zero-allocation `f32` BP (CPU & CUDA upload!).
    pub check_ptr: Vec<u32>,
    pub check_vars: Vec<u32>,
    pub var_ptr: Vec<u32>,
    pub var_checks: Vec<u32>,
    pub var_c2v_slots: Vec<u32>,
    pub he_prior_llr_f32: Vec<f32>,
    pub he_flips_u8: Vec<u8>,
    pub det_is_prim_u8: Vec<u8>,
    /// Measurement-error hyperedges touching each detector `d` (for soft analog IQ readout).
    pub det_meas_hes: Vec<Vec<usize>>,
    /// Projected primary-sector edges (with deduplicated `(u, v, obs_mask)`).
    pub prim_edges: Vec<ProjectedPrimEdge>,
    #[allow(dead_code)]
    prim_adj: Vec<Vec<(usize, usize)>>,
    /// Flat CSR arrays for primary matching graph.
    pub prim_adj_ptr: Vec<u32>,
    pub prim_adj_edge: Vec<u32>,
    pub prim_adj_nbr: Vec<u32>,
    /// Reverse adjacency for virtual boundary node `b_idx`: `(prim_node, edge_idx)`.
    pub prim_bnd_adj: Vec<(u32, u32)>,
    /// Precomputed static non-negative primary edge prior weights (zero `O(|E|)` work per shot).
    pub prim_prior_w: Vec<f32>,
    pub prim_edge_flips: Vec<u8>,
    pub prim_edge_obs_masks: Vec<u64>,
    /// Projected dual-sector edges `(du, dv)` for global Dual-MWPM conditioning.
    pub dual_edges: Vec<ProjectedPrimEdge>,
    dual_adj: Vec<Vec<(usize, usize)>>,
    /// Flat CSR arrays for zero-allocation Sparse Blossom on the dual sector.
    pub dual_adj_ptr: Vec<u32>,
    pub dual_adj_edge: Vec<u32>,
    pub dual_adj_nbr: Vec<u32>,
    pub dual_prior_w: Vec<f32>,
    pub dual_edge_obs_masks: Vec<u64>,
    dual_to_prim_couplings: Vec<Vec<(usize, usize)>>,
    /// Precomputed exact Bayes-reweighted primary edge weights `(pe_idx, new_w)` when a dual edge fires.
    pub dual_to_prim_bayes: Vec<Vec<(usize, f32)>>,
    pub has_cross_sector: bool,
    /// Exact Joint X+Z conditioned likelihood couplings (recomputed in `update_probs`):
    he_to_prim_edge: Vec<Option<usize>>,
    he_to_dual_edge: Vec<Option<usize>>,
    prim_pure_prob: Vec<f64>,
    dual_pure_prob: Vec<f64>,
    /// For each primary edge `pe_idx`: `Vec<(de_idx, p_y_effective)>` aggregated over cross-sector hyperedges.
    prim_to_dual_couplings: Vec<Vec<(usize, f64)>>,
    /// BP & decoding hyperparameters
    pub bp_iters: usize,
    pub bp_damping: f64,
    pub msg_scale: f64,
    pub dual_msg_scale: f64,
    pub use_avg_llr: bool,
    pub posterior_temp: f64,
    pub dual_corr_strength: f64,
    pub fe_beta: f64,
    pub prim_msg_weight: f64,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HeapItem {
    pub cost: f32,
    pub node: usize,
    pub flip: bool,
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost)
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn analytical_cov_p(fi: f64, fj: f64, fij: f64) -> f64 {
    let cov = fij - fi * fj;
    if cov <= 1e-8 {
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
fn get_b8_bit(shot_bytes: &[u8], bit_idx: usize) -> bool {
    ((shot_bytes[bit_idx / 8] >> (bit_idx % 8)) & 1) != 0
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round().clamp(0.0, (sorted.len() - 1) as f64) as usize;
    sorted[idx]
}

impl CircuitBeliefMatchingDecoder {
    pub fn from_dem(dem: &CompiledCircuitDem, bp_iters: usize, bp_damping: f64) -> Self {
        let num_detectors = dem.num_detectors;
        let mut det_to_prim = vec![usize::MAX; num_detectors];
        let mut det_to_dual = vec![usize::MAX; num_detectors];
        let mut det_is_prim_u8 = vec![0u8; num_detectors];
        let mut num_prim = 0usize;
        let mut num_dual = 0usize;
        for d in 0..num_detectors {
            if dem.is_primary_det[d] {
                det_to_prim[d] = num_prim;
                det_is_prim_u8[d] = 1;
                num_prim += 1;
            } else {
                det_to_dual[d] = num_dual;
                num_dual += 1;
            }
        }

        let num_vars = dem.hyperedges.len();
        let mut he_dets = Vec::with_capacity(num_vars);
        let mut he_flips = Vec::with_capacity(num_vars);
        let mut he_obs_masks = Vec::with_capacity(num_vars);
        let mut he_flips_u8 = Vec::with_capacity(num_vars);
        let mut he_probs = Vec::with_capacity(num_vars);
        let mut he_prior_llr = Vec::with_capacity(num_vars);
        let mut he_prior_llr_f32 = Vec::with_capacity(num_vars);
        let mut he_equiv = Vec::with_capacity(num_vars);

        let mut check_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_detectors];
        let mut var_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_vars];
        let mut det_meas_hes: Vec<Vec<usize>> = vec![Vec::new(); num_detectors];

        let mut prim_map: HashMap<(usize, usize, u64), usize> = HashMap::new();
        let mut prim_edges: Vec<ProjectedPrimEdge> = Vec::new();
        let mut dual_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut dual_edges: Vec<ProjectedPrimEdge> = Vec::new();
        let mut he_to_prim_edge: Vec<Option<usize>> = vec![None; num_vars];
        let mut he_to_dual_edge: Vec<Option<usize>> = vec![None; num_vars];

        for (v, he) in dem.hyperedges.iter().enumerate() {
            let p = he.prior_prob.clamp(1e-7, 0.45);
            let llr = ((1.0 - p) / p).ln();
            let eff_mask = if he.obs_mask != 0 {
                he.obs_mask
            } else if he.flips_logical {
                1u64
            } else {
                0u64
            };
            he_dets.push(he.detectors.clone());
            he_flips.push(he.flips_logical);
            he_obs_masks.push(eff_mask);
            he_flips_u8.push(if he.flips_logical { 1 } else { 0 });
            he_probs.push(p);
            he_prior_llr.push(llr);
            he_prior_llr_f32.push(llr as f32);
            he_equiv.push(he.equiv_id);

            // Identify measurement/readout hyperedges for soft analog IQ weighting
            if he.detectors.len() == 1 {
                det_meas_hes[he.detectors[0]].push(v);
            } else if he.detectors.len() == 2 {
                let c0 = dem.det_coords[he.detectors[0]];
                let c1 = dem.det_coords[he.detectors[1]];
                if c0.0 == c1.0 && c0.1 == c1.1 && (c0.2 - c1.2).abs() == 1 {
                    det_meas_hes[he.detectors[0]].push(v);
                    det_meas_hes[he.detectors[1]].push(v);
                }
            }

            for (v_slot, &c) in he.detectors.iter().enumerate() {
                let c_slot = check_adj[c].len();
                check_adj[c].push((v, v_slot));
                var_adj[v].push((c, c_slot));
            }

            // Cross-sector `bp_only` leakage edges participate in Joint X+Z BP & BP-EM
            // ONLY — never projected as fake 1-hop boundary edges in matching graphs!
            if he.bp_only {
                continue;
            }

            let mut p_dets = Vec::with_capacity(2);
            let mut d_dets = Vec::with_capacity(2);
            for &d in &he.detectors {
                let pd = det_to_prim[d];
                if pd != usize::MAX {
                    p_dets.push(pd);
                } else {
                    d_dets.push(det_to_dual[d]);
                }
            }

            let eff_mask = he_obs_masks[v];
            if p_dets.len() == 1 {
                let key = (p_dets[0], BOUNDARY_NODE, eff_mask);
                let idx = *prim_map.entry(key).or_insert_with(|| {
                    let id = prim_edges.len();
                    prim_edges.push(ProjectedPrimEdge {
                        u: p_dets[0],
                        v: BOUNDARY_NODE,
                        flips_logical: (eff_mask & 1) != 0,
                        obs_mask: eff_mask,
                        hyperedge_indices: Vec::new(),
                    });
                    id
                });
                prim_edges[idx].hyperedge_indices.push(v);
                he_to_prim_edge[v] = Some(idx);
            } else if p_dets.len() == 2 {
                let u = p_dets[0].min(p_dets[1]);
                let w = p_dets[0].max(p_dets[1]);
                let key = (u, w, eff_mask);
                let idx = *prim_map.entry(key).or_insert_with(|| {
                    let id = prim_edges.len();
                    prim_edges.push(ProjectedPrimEdge {
                        u,
                        v: w,
                        flips_logical: (eff_mask & 1) != 0,
                        obs_mask: eff_mask,
                        hyperedge_indices: Vec::new(),
                    });
                    id
                });
                prim_edges[idx].hyperedge_indices.push(v);
                he_to_prim_edge[v] = Some(idx);
            }

            if d_dets.len() == 1 {
                let key = (d_dets[0], BOUNDARY_NODE);
                let idx = *dual_map.entry(key).or_insert_with(|| {
                    let id = dual_edges.len();
                    dual_edges.push(ProjectedPrimEdge {
                        u: d_dets[0],
                        v: BOUNDARY_NODE,
                        flips_logical: false,
                        obs_mask: 0,
                        hyperedge_indices: Vec::new(),
                    });
                    id
                });
                dual_edges[idx].hyperedge_indices.push(v);
                he_to_dual_edge[v] = Some(idx);
            } else if d_dets.len() == 2 {
                let u = d_dets[0].min(d_dets[1]);
                let w = d_dets[0].max(d_dets[1]);
                let key = (u, w);
                let idx = *dual_map.entry(key).or_insert_with(|| {
                    let id = dual_edges.len();
                    dual_edges.push(ProjectedPrimEdge {
                        u,
                        v: w,
                        flips_logical: false,
                        obs_mask: 0,
                        hyperedge_indices: Vec::new(),
                    });
                    id
                });
                dual_edges[idx].hyperedge_indices.push(v);
                he_to_dual_edge[v] = Some(idx);
            }
        }

        // Build flat CSR structures for check nodes & variable nodes
        let mut check_ptr = Vec::with_capacity(num_detectors + 1);
        let mut check_vars = Vec::new();
        check_ptr.push(0u32);
        for c in 0..num_detectors {
            for &(v, _) in &check_adj[c] {
                check_vars.push(v as u32);
            }
            check_ptr.push(check_vars.len() as u32);
        }

        let mut var_ptr = Vec::with_capacity(num_vars + 1);
        let mut var_checks = Vec::new();
        let mut var_c2v_slots = Vec::new();
        var_ptr.push(0u32);
        for v in 0..num_vars {
            for &(c, c_slot) in &var_adj[v] {
                var_checks.push(c as u32);
                var_c2v_slots.push(check_ptr[c] + c_slot as u32);
            }
            var_ptr.push(var_checks.len() as u32);
        }

        let mut prim_adj = vec![Vec::new(); num_prim];
        let mut prim_edge_flips = Vec::with_capacity(prim_edges.len());
        let mut prim_edge_obs_masks = Vec::with_capacity(prim_edges.len());
        for (ei, pe) in prim_edges.iter().enumerate() {
            prim_edge_flips.push(if pe.flips_logical { 1 } else { 0 });
            prim_edge_obs_masks.push(pe.obs_mask);
            prim_adj[pe.u].push((ei, pe.v));
            if pe.v != BOUNDARY_NODE {
                prim_adj[pe.v].push((ei, pe.u));
            }
        }

        let mut prim_adj_ptr = Vec::with_capacity(num_prim + 1);
        let mut prim_adj_edge = Vec::new();
        let mut prim_adj_nbr = Vec::new();
        let mut prim_bnd_adj = Vec::new();
        prim_adj_ptr.push(0u32);
        for u in 0..num_prim {
            for &(ei, nbr) in &prim_adj[u] {
                prim_adj_edge.push(ei as u32);
                if nbr == BOUNDARY_NODE {
                    prim_adj_nbr.push(num_prim as u32);
                    prim_bnd_adj.push((u as u32, ei as u32));
                } else {
                    prim_adj_nbr.push(nbr as u32);
                }
            }
            prim_adj_ptr.push(prim_adj_edge.len() as u32);
        }

        let mut dual_adj = vec![Vec::new(); num_dual];
        for (ei, de) in dual_edges.iter().enumerate() {
            dual_adj[de.u].push((ei, de.v));
            if de.v != BOUNDARY_NODE {
                dual_adj[de.v].push((ei, de.u));
            }
        }
        let mut dual_adj_ptr = Vec::with_capacity(num_dual + 1);
        let mut dual_adj_edge = Vec::new();
        let mut dual_adj_nbr = Vec::new();
        dual_adj_ptr.push(0u32);
        for u in 0..num_dual {
            for &(ei, nbr) in &dual_adj[u] {
                dual_adj_edge.push(ei as u32);
                if nbr == BOUNDARY_NODE {
                    dual_adj_nbr.push(num_dual as u32);
                } else {
                    dual_adj_nbr.push(nbr as u32);
                }
            }
            dual_adj_ptr.push(dual_adj_edge.len() as u32);
        }
        let dual_edge_obs_masks = vec![0u64; dual_edges.len()];

        let mut dual_to_prim_couplings = vec![Vec::new(); dual_edges.len()];
        let mut has_cross_sector = false;
        for v in 0..num_vars {
            if let (Some(de_idx), Some(pe_idx)) = (he_to_dual_edge[v], he_to_prim_edge[v]) {
                dual_to_prim_couplings[de_idx].push((pe_idx, v));
                has_cross_sector = true;
            }
        }

        let mut dec = Self {
            num_detectors,
            num_prim,
            num_dual,
            num_observables: dem.num_observables.max(1),
            det_to_prim,
            det_to_dual,
            he_dets,
            he_flips,
            he_obs_masks,
            he_probs,
            he_prior_llr,
            he_equiv,
            num_equiv: dem.num_equiv_classes,
            check_adj,
            var_adj,
            check_ptr,
            check_vars,
            var_ptr,
            var_checks,
            var_c2v_slots,
            he_prior_llr_f32,
            he_flips_u8,
            det_is_prim_u8,
            det_meas_hes,
            prim_edges,
            prim_adj,
            prim_adj_ptr,
            prim_adj_edge,
            prim_adj_nbr,
            prim_bnd_adj,
            prim_prior_w: Vec::new(),
            prim_edge_flips,
            prim_edge_obs_masks,
            dual_edges,
            dual_adj,
            dual_adj_ptr,
            dual_adj_edge,
            dual_adj_nbr,
            dual_prior_w: Vec::new(),
            dual_edge_obs_masks,
            dual_to_prim_couplings,
            dual_to_prim_bayes: Vec::new(),
            has_cross_sector,
            he_to_prim_edge,
            he_to_dual_edge,
            prim_pure_prob: Vec::new(),
            dual_pure_prob: Vec::new(),
            prim_to_dual_couplings: Vec::new(),
            bp_iters,
            bp_damping,
            msg_scale: 0.75,
            dual_msg_scale: 0.75,
            use_avg_llr: true,
            posterior_temp: 1.0,
            dual_corr_strength: 0.0,
            fe_beta: 0.85,
            prim_msg_weight: 0.20,
        };
        dec.recompute_joint_couplings();
        dec
    }

    /// Recompute exact pure-primary (`p_X`), pure-dual (`p_Z`), and cross-sector
    /// Pauli-Y (`p_Y`) coupling odds from the current `self.he_probs`.
    fn recompute_joint_couplings(&mut self) {
        let npe = self.prim_edges.len();
        let nde = self.dual_edges.len();
        let mut prim_pure = vec![0.0f64; npe];
        let mut dual_pure = vec![0.0f64; nde];
        let mut coup_maps: Vec<HashMap<usize, f64>> = vec![HashMap::new(); npe];

        let xor_p = |a: f64, b: f64| a * (1.0 - b) + b * (1.0 - a);
        for v in 0..self.he_probs.len() {
            let p = self.he_probs[v].clamp(1e-8, 0.45);
            match (self.he_to_prim_edge[v], self.he_to_dual_edge[v]) {
                (Some(pe), None) => prim_pure[pe] = xor_p(prim_pure[pe], p),
                (None, Some(de)) => dual_pure[de] = xor_p(dual_pure[de], p),
                (Some(pe), Some(de)) => {
                    let e = coup_maps[pe].entry(de).or_insert(0.0);
                    *e = xor_p(*e, p);
                }
                (None, None) => {}
            }
        }
        self.prim_pure_prob = prim_pure;
        self.dual_pure_prob = dual_pure;
        self.prim_to_dual_couplings = coup_maps
            .into_iter()
            .map(|m| m.into_iter().collect())
            .collect();

        // Precompute static combined primary edge prior weights (for zero-O(|E|) sparse MWPM)
        self.prim_prior_w.clear();
        self.prim_prior_w.reserve(npe);
        for pe in &self.prim_edges {
            let mut prod_tanh = 1.0f32;
            for &he_idx in &pe.hyperedge_indices {
                let llr = self.he_prior_llr_f32[he_idx].clamp(-12.0, 12.0);
                prod_tanh *= fast_tanh_f32(0.5 * llr);
            }
            let llr_comb = 2.0 * fast_atanh_f32(prod_tanh);
            self.prim_prior_w.push(llr_comb.max(1e-4));
        }

        // Precompute static combined dual edge prior weights & exact Bayes reweight table
        self.dual_prior_w.clear();
        self.dual_prior_w.reserve(nde);
        for de in &self.dual_edges {
            let mut prod_tanh = 1.0f32;
            for &he_idx in &de.hyperedge_indices {
                let llr = self.he_prior_llr_f32[he_idx].clamp(-12.0, 12.0);
                prod_tanh *= fast_tanh_f32(0.5 * llr);
            }
            let llr_comb = 2.0 * fast_atanh_f32(prod_tanh);
            self.dual_prior_w.push(llr_comb.max(1e-4));
        }
        self.dual_to_prim_bayes.clear();
        self.dual_to_prim_bayes.reserve(nde);
        for (de_idx, de) in self.dual_edges.iter().enumerate() {
            let mut p_dual_tot = 0.0f64;
            for &he_idx in &de.hyperedge_indices {
                p_dual_tot += self.he_probs[he_idx];
            }
            let mut list: Vec<(usize, f32)> = Vec::new();
            if p_dual_tot > 1e-9 {
                let mut pe_py: HashMap<usize, f64> = HashMap::new();
                for &(pe_idx, he_idx) in &self.dual_to_prim_couplings[de_idx] {
                    let e = pe_py.entry(pe_idx).or_insert(0.0);
                    *e += self.he_probs[he_idx];
                }
                for (pe_idx, py_sum) in pe_py {
                    let cond = (py_sum / p_dual_tot).clamp(0.0, 0.49);
                    let w_base = self.prim_prior_w[pe_idx];
                    if cond > 1e-6 {
                        // Combine prior odds with conditional Pauli-Y probability
                        let llr_base = w_base.clamp(1e-4, 14.0);
                        let prod_th = fast_tanh_f32(0.5 * llr_base) * (1.0 - 2.0 * (cond as f32));
                        let w_new = (2.0 * fast_atanh_f32(prod_th)).max(1e-3);
                        if w_new < w_base {
                            list.push((pe_idx, w_new));
                        }
                    }
                }
            }
            self.dual_to_prim_bayes.push(list);
        }
    }

    pub fn make_bp_workspace(&self) -> BpWorkspace {
        BpWorkspace::new(self.num_detectors, self.he_probs.len(), self.check_vars.len())
    }

    pub fn make_mwpm_workspace(&self) -> MwpmWorkspace {
        MwpmWorkspace::new_with_dual(self.num_prim, self.prim_edges.len(), self.num_dual)
    }

    pub fn update_probs(&mut self, new_probs: &[f64]) {
        assert_eq!(new_probs.len(), self.he_probs.len());
        for (v, &p_raw) in new_probs.iter().enumerate() {
            let p = p_raw.clamp(1e-7, 0.45);
            let llr = ((1.0 - p) / p).ln();
            self.he_probs[v] = p;
            self.he_prior_llr[v] = llr;
            self.he_prior_llr_f32[v] = llr as f32;
        }
        self.recompute_joint_couplings();
    }

    /// Save calibrated hyperedge probabilities to a JSON checkpoint file.
    pub fn save_weights_json(&self, path: &Path) -> Result<()> {
        let ckpt = QecWeightsCheckpoint {
            num_detectors: self.num_detectors,
            num_hyperedges: self.he_probs.len(),
            he_probs: self.he_probs.clone(),
        };
        let json = serde_json::to_string(&ckpt).context("failed to serialize QEC weights")?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("failed to create directory {}", parent.display()))?;
            }
        }
        fs::write(path, json)
            .with_context(|| format!("failed to write QEC weights to {}", path.display()))?;
        Ok(())
    }

    /// Load calibrated hyperedge probabilities from a JSON checkpoint file.
    pub fn load_weights_json(&mut self, path: &Path) -> Result<()> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read QEC weights from {}", path.display()))?;
        let ckpt: QecWeightsCheckpoint =
            serde_json::from_str(&raw).context("failed to deserialize QEC weights")?;
        if ckpt.num_detectors != self.num_detectors || ckpt.num_hyperedges != self.he_probs.len() {
            bail!(
                "QEC weights mismatch: checkpoint has ({} dets, {} hes), decoder expects ({}, {})",
                ckpt.num_detectors,
                ckpt.num_hyperedges,
                self.num_detectors,
                self.he_probs.len()
            );
        }
        self.update_probs(&ckpt.he_probs);
        Ok(())
    }
}

/// Simulate noisy analog Gaussian IQ readout on clean boolean detector outcomes.
///
/// Returns `(hard_decisions, soft_abs_llrs)` where `soft_abs_llrs[i] = |2 * snr * y_i|`.
pub fn simulate_gaussian_iq_readout(clean_bits: &[bool], snr: f64, seed: u64) -> (Vec<bool>, Vec<f64>) {
    let mut state = seed.wrapping_add(0xD1B54A32D192ED03);
    let mut next_gauss = || -> f64 {
        let mut s = 0.0f64;
        for _ in 0..12 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            s += ((state >> 40) as f64) * (1.0 / 16777216.0);
        }
        s - 6.0
    };
    let mut hard = Vec::with_capacity(clean_bits.len());
    let mut soft_llrs = Vec::with_capacity(clean_bits.len());
    for &bit in clean_bits {
        let mu = if bit { snr } else { -snr };
        let y = mu + next_gauss();
        hard.push(y >= 0.0);
        soft_llrs.push((2.0 * snr * y).abs());
    }
    (hard, soft_llrs)
}
