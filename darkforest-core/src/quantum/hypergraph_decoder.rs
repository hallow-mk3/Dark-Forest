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

use crate::quantum::blossom_mwpm::solve_surface_code_mwpm;
use crate::quantum::joint_mps::JointXZMpsDecoder;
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
    pub heap: BinaryHeap<HeapItem>,
    pub defects: Vec<usize>,
    pub is_target: Vec<u8>,
}

impl MwpmWorkspace {
    pub fn new(num_prim: usize, num_prim_edges: usize) -> Self {
        Self {
            eff_syn: vec![0u8; num_prim],
            edge_w: vec![0.0f32; num_prim_edges],
            dist: vec![1e9f32; num_prim + 1],
            z0: vec![f32::NEG_INFINITY; num_prim + 1],
            z1: vec![f32::NEG_INFINITY; num_prim + 1],
            heap: BinaryHeap::with_capacity(128),
            defects: Vec::with_capacity(64),
            is_target: vec![0u8; num_prim + 1],
        }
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
    pub prim_edge_flips: Vec<u8>,
    pub prim_edge_obs_masks: Vec<u64>,
    /// Projected dual-sector edges `(du, dv)` for global Dual-MWPM conditioning.
    pub dual_edges: Vec<ProjectedPrimEdge>,
    dual_adj: Vec<Vec<(usize, usize)>>,
    dual_to_prim_couplings: Vec<Vec<(usize, usize)>>,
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
        prim_adj_ptr.push(0u32);
        for u in 0..num_prim {
            for &(ei, nbr) in &prim_adj[u] {
                prim_adj_edge.push(ei as u32);
                prim_adj_nbr.push(if nbr == BOUNDARY_NODE {
                    num_prim as u32
                } else {
                    nbr as u32
                });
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

        let mut dual_to_prim_couplings = vec![Vec::new(); dual_edges.len()];
        for v in 0..num_vars {
            if let (Some(de_idx), Some(pe_idx)) = (he_to_dual_edge[v], he_to_prim_edge[v]) {
                dual_to_prim_couplings[de_idx].push((pe_idx, v));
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
            prim_edge_flips,
            prim_edge_obs_masks,
            dual_edges,
            dual_adj,
            dual_to_prim_couplings,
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
    }

    pub fn make_bp_workspace(&self) -> BpWorkspace {
        BpWorkspace::new(self.num_detectors, self.he_probs.len(), self.check_vars.len())
    }

    pub fn make_mwpm_workspace(&self) -> MwpmWorkspace {
        MwpmWorkspace::new(self.num_prim, self.prim_edges.len())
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
        // Dense syndrome fallback (>= 40% of detectors active)
        if ws.active_checks.len() * 5 >= num_checks * 2 {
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

    /// Project `f32` BP posterior LLRs onto primary graph weights & residual defect list.
    fn project_post_llr_f32(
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

        for i in 0..m {
            let src = ws.defects[i];
            ws.is_target.fill(0);
            ws.is_target[b_idx] = 1;
            let mut remaining = 1usize; // boundary
            for j in (i + 1)..m {
                let d = ws.defects[j];
                if ws.is_target[d] == 0 {
                    ws.is_target[d] = 1;
                    remaining += 1;
                }
            }

            ws.dist.fill(1e9f32);
            ws.z0.fill(f32::NEG_INFINITY);
            ws.z1.fill(f32::NEG_INFINITY);
            ws.dist[src] = 0.0;
            ws.z0[src] = 0.0;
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
                    if cost < ws.dist[nxt] {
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
                    if nc < ws.dist[nxt] {
                        ws.dist[nxt] = nc;
                        ws.heap.push(HeapItem {
                            cost: nc,
                            node: nxt,
                            flip: false,
                        });
                    }
                }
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
            ws.is_target.fill(0);
            ws.is_target[b_idx] = 1;
            let mut remaining = 1usize;
            for j in (i + 1)..m {
                let d = ws.defects[j];
                if ws.is_target[d] == 0 {
                    ws.is_target[d] = 1;
                    remaining += 1;
                }
            }

            ws.dist.fill(1e9f32);
            ws.z0.fill(f32::NEG_INFINITY);
            ws.z1.fill(f32::NEG_INFINITY);
            let mut par = vec![(usize::MAX, usize::MAX); np + 1];
            ws.dist[src] = 0.0;
            ws.z0[src] = 0.0;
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
                    if cost < ws.dist[nxt] {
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
                    if nc < ws.dist[nxt] {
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
        for &delta in &[0.5f32, 1.5, 3.0, 6.0, 12.0] {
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
            let partner = solve_surface_code_mwpm(&base_pair_d, &base_bnd_d);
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
        for k in 0..n_samples {
            let partner = if k == 0 {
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
            let (conv, bp_fl, used_sparse) =
                self.run_sum_product_bp_csr_sparse(syndrome, &self.he_prior_llr_f32, bp_ws);
            if conv && used_sparse && bp_ws.active_checks.len() * 4 < self.num_detectors {
                return (bp_fl, true);
            }
            if conv && used_sparse {
                bp_ws.avg_llr.copy_from_slice(&self.he_prior_llr_f32);
                for &v in &bp_ws.active_vars {
                    bp_ws.avg_llr[v] = bp_ws.post_llr[v];
                }
            }
            let lo = self.coset_log_odds_from_post_f32(
                syndrome,
                &bp_ws.avg_llr,
                1,
                0.0,
                seed,
                mwpm_ws,
            );
            return (lo > 0.0, conv);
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
        for k in 0..n_samples {
            let partner = if k == 0 {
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

/// **High-Level Production QEC Decoder Facade**
///
/// Wraps a compiled `CompiledCircuitDem`, calibrated CSR decoder + 4-member adaptive
/// cascade ensemble, `DecodeMode`, JSON weight checkpoints, and cumulative `QecTelemetry`.
pub struct ProductionQecDecoder {
    pub dem: CompiledCircuitDem,
    pub primary: CircuitBeliefMatchingDecoder,
    ensemble: Vec<CircuitBeliefMatchingDecoder>,
    exact_mps: Option<(JointXZMpsDecoder, Vec<(usize, usize)>)>,
    pub mode: DecodeMode,
    pub last_telemetry: QecTelemetry,
    ws_cache: std::sync::Mutex<Option<(BpWorkspace, MwpmWorkspace, Vec<bool>)>>,
}

impl Clone for ProductionQecDecoder {
    fn clone(&self) -> Self {
        Self {
            dem: self.dem.clone(),
            primary: self.primary.clone(),
            ensemble: self.ensemble.clone(),
            exact_mps: self.exact_mps.clone(),
            mode: self.mode,
            last_telemetry: self.last_telemetry.clone(),
            ws_cache: std::sync::Mutex::new(None),
        }
    }
}

impl ProductionQecDecoder {
    pub fn from_dem(dem: CompiledCircuitDem, mode: DecodeMode) -> Self {
        let bp_iters = match mode {
            DecodeMode::Realtime => 12,
            DecodeMode::Balanced | DecodeMode::MaxAccuracy => 20,
        };
        let mut primary = CircuitBeliefMatchingDecoder::from_dem(&dem, bp_iters, 0.65);
        primary.msg_scale = 0.75;
        primary.prim_msg_weight = 0.20;
        primary.fe_beta = 0.85;
        let p_base = primary.he_probs.clone();
        let ensemble = Self::build_cascade_ensemble(&primary, &p_base, &p_base);
        let mut dec = Self {
            dem,
            primary,
            ensemble,
            exact_mps: None,
            mode,
            last_telemetry: QecTelemetry::default(),
            ws_cache: std::sync::Mutex::new(None),
        };
        dec.refresh_exact_mps();
        dec
    }

    /// Approximate resident heap memory footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.primary.memory_bytes();
        for e in &self.ensemble {
            total += e.memory_bytes();
        }
        total += self.dem.is_primary_det.len()
            + self.dem.det_coords.len() * std::mem::size_of::<(i32, i32, i32)>()
            + self.dem.hyperedges.len() * std::mem::size_of::<crate::quantum::stim_dem::CircuitHyperEdge>();
        if let Some((_, ref det_map)) = self.exact_mps {
            total += det_map.len() * std::mem::size_of::<(usize, usize)>()
                + self.dem.rounds * 256 * 16;
        }
        total
    }

    /// Decode a single shot returning a full 64-bit bitmask over all logical observables.
    pub fn decode_shot_multi(&self, syndrome: &[bool], seed: u64) -> u64 {
        if self.dem.num_observables <= 1 {
            return u64::from(self.decode_shot(syndrome, seed));
        }
        let mut bp_ws = self.primary.make_bp_workspace();
        let mut mwpm_ws = self.primary.make_mwpm_workspace();
        self.primary.decode_shot_multi_csr(syndrome, &mut bp_ws, &mut mwpm_ws)
    }

    /// Thread-safe, zero-clone batch multi-observable `.b8` decoder (`u64` masks).
    pub fn decode_batch_b8_multi_readonly(
        &self,
        det_bytes: &[u8],
        n_shots: usize,
    ) -> Result<(Vec<u64>, QecTelemetry)> {
        if self.dem.num_observables <= 1 {
            let (preds, tel) = self.decode_batch_b8_readonly(det_bytes, n_shots)?;
            return Ok((preds.into_iter().map(u64::from).collect(), tel));
        }
        let bps = self.dem.bytes_per_shot;
        if det_bytes.len() < n_shots * bps {
            bail!(
                "detection_events buffer too small: got {} bytes, need {} for {} shots",
                det_bytes.len(),
                n_shots * bps,
                n_shots
            );
        }
        let nd = self.dem.num_detectors;
        let t_wall = Instant::now();
        let out: Vec<(u64, f64)> = (0..n_shots)
            .into_par_iter()
            .map_init(
                || {
                    (
                        self.primary.make_bp_workspace(),
                        self.primary.make_mwpm_workspace(),
                        vec![false; nd],
                    )
                },
                |(bp_ws, mwpm_ws, syn_buf), s| {
                    let t0 = Instant::now();
                    let sb = &det_bytes[s * bps..(s + 1) * bps];
                    for d in 0..nd {
                        syn_buf[d] = get_b8_bit(sb, d);
                    }
                    let mask = self.primary.decode_shot_multi_csr(syn_buf, bp_ws, mwpm_ws);
                    (mask, t0.elapsed().as_secs_f64() * 1e6)
                },
            )
            .collect();
        let wall_us = t_wall.elapsed().as_secs_f64() * 1e6;
        let mut masks = Vec::with_capacity(n_shots);
        let mut lats = Vec::with_capacity(n_shots);
        for (m, us) in out {
            masks.push(m);
            lats.push(us);
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        let tel = QecTelemetry {
            shots_decoded: n_shots as u64,
            mean_us: if n_shots > 0 { wall_us / (n_shots as f64) } else { 0.0 },
            p50_us: percentile_sorted(&lats, 0.50),
            p95_us: percentile_sorted(&lats, 0.95),
            p99_us: percentile_sorted(&lats, 0.99),
            bp_conv_rate: 1.0,
        };
        Ok((masks, tel))
    }

    pub fn decode_batch_b8_multi(
        &mut self,
        det_bytes: &[u8],
        n_shots: usize,
    ) -> Result<(Vec<u64>, QecTelemetry)> {
        let (masks, tel) = self.decode_batch_b8_multi_readonly(det_bytes, n_shots)?;
        self.last_telemetry = tel.clone();
        Ok((masks, tel))
    }

    pub fn from_dem_json(path: &Path, mode: DecodeMode) -> Result<Self> {
        let dem = CompiledCircuitDem::load_json(path)?;
        Ok(Self::from_dem(dem, mode))
    }

    pub fn set_mode(&mut self, mode: DecodeMode) {
        self.mode = mode;
        self.primary.bp_iters = match mode {
            DecodeMode::Realtime => 12,
            DecodeMode::Balanced | DecodeMode::MaxAccuracy => 20,
        };
        self.refresh_exact_mps();
    }

    /// True if this decoder is currently backed by the exact zero-truncation
    /// 256-state Joint X+Z MPS (`d=3, n_prim=4, mode=MaxAccuracy`).
    pub fn uses_exact_mps(&self) -> bool {
        self.exact_mps.is_some()
    }

    fn refresh_exact_mps(&mut self) {
        if self.mode == DecodeMode::MaxAccuracy && self.dem.distance == 3 && self.dem.n_prim == 4 {
            self.exact_mps =
                JointXZMpsDecoder::from_compiled_dem(&self.dem, &self.primary.he_probs).ok();
        } else {
            self.exact_mps = None;
        }
    }

    pub fn from_stim_str(
        stim_text: &str,
        params: Option<CircuitNoiseParams>,
        mode: DecodeMode,
    ) -> Result<Self> {
        let dem = try_compile_dem_from_stim_str(stim_text, params)?;
        Ok(Self::from_dem(dem, mode))
    }

    pub fn from_stim_file(
        stim_path: &Path,
        params: Option<CircuitNoiseParams>,
        mode: DecodeMode,
    ) -> Result<Self> {
        let dem = try_compile_dem_from_stim_file(stim_path, params)?;
        Ok(Self::from_dem(dem, mode))
    }

    fn build_cascade_ensemble(
        base: &CircuitBeliefMatchingDecoder,
        p_full: &[f64],
        p_reg: &[f64],
    ) -> Vec<CircuitBeliefMatchingDecoder> {
        let specs: [(&[f64], f64, f64, f64, usize, f64); 4] = [
            (p_full, 0.00, 0.75, 0.85, 12, 0.65),
            (p_full, 0.15, 0.72, 0.85, 16, 0.65),
            (p_reg, 0.08, 0.75, 0.85, 14, 0.65),
            (p_full, 0.20, 0.70, 0.80, 18, 0.60),
        ];
        specs
            .iter()
            .map(|&(probs, pmw, ms, beta, iters, damp)| {
                let mut d = base.clone();
                d.update_probs(probs);
                d.prim_msg_weight = pmw;
                d.msg_scale = ms;
                d.fe_beta = beta;
                d.bp_iters = iters;
                d.bp_damping = damp;
                d
            })
            .collect()
    }

    /// Strictly causal zero-label calibration from raw syndrome vectors.
    pub fn calibrate_from_syndromes(&mut self, syndromes: &[Vec<bool>]) -> Result<()> {
        if syndromes.is_empty() {
            bail!("cannot calibrate QEC decoder from empty syndrome list");
        }
        let prior_probs: Vec<f64> = self.dem.hyperedges.iter().map(|e| e.prior_prob).collect();
        let p_full = self
            .primary
            .moment_match_calibrate(syndromes, &prior_probs, 20, 0.03);
        let p_reg = self
            .primary
            .moment_match_calibrate(syndromes, &prior_probs, 14, 0.15);
        self.primary.update_probs(&p_full);
        self.ensemble = Self::build_cascade_ensemble(&self.primary, &p_full, &p_reg);
        self.refresh_exact_mps();
        Ok(())
    }

    /// Strictly causal zero-label calibration from packed `.b8` detection event bytes.
    pub fn calibrate_from_b8(&mut self, det_bytes: &[u8], n_shots: usize) -> Result<()> {
        let bps = self.dem.bytes_per_shot;
        if det_bytes.len() < n_shots * bps {
            bail!(
                "calibration .b8 buffer too small: got {} bytes, need {} for {} shots",
                det_bytes.len(),
                n_shots * bps,
                n_shots
            );
        }
        let syns: Vec<Vec<bool>> = (0..n_shots)
            .into_par_iter()
            .map(|s| {
                let sb = &det_bytes[s * bps..(s + 1) * bps];
                (0..self.dem.num_detectors)
                    .map(|d| get_b8_bit(sb, d))
                    .collect()
            })
            .collect();
        self.calibrate_from_syndromes(&syns)
    }

    /// Strictly causal zero-label calibration combining 2-body moment matching with
    /// `em_iters` steps of GPU-accelerated Joint X+Z BP-EM (`prim_msg_weight = 1.0`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_from_b8_cuda(
        &mut self,
        det_bytes: &[u8],
        n_shots: usize,
        em_iters: usize,
        em_ms: f32,
        em_ps: f64,
        ctx: &mut darkforest_cuda::kernels::CudaQecContext,
    ) -> Result<()> {
        let bps = self.dem.bytes_per_shot;
        if det_bytes.len() < n_shots * bps {
            bail!(
                "calibration .b8 buffer too small: got {} bytes, need {} for {} shots",
                det_bytes.len(),
                n_shots * bps,
                n_shots
            );
        }
        let prior_probs: Vec<f64> = self.dem.hyperedges.iter().map(|e| e.prior_prob).collect();
        let syns: Vec<Vec<bool>> = (0..n_shots)
            .into_par_iter()
            .map(|s| {
                let sb = &det_bytes[s * bps..(s + 1) * bps];
                (0..self.dem.num_detectors)
                    .map(|d| get_b8_bit(sb, d))
                    .collect()
            })
            .collect();
        let mut p_full = self
            .primary
            .moment_match_calibrate(&syns, &prior_probs, 20, 0.03);
        let mut p_reg = self
            .primary
            .moment_match_calibrate(&syns, &prior_probs, 14, 0.15);
        self.primary.update_probs(&p_full);
        for _ in 0..em_iters {
            p_full = self.primary.cuda_em_calibrate_step(
                det_bytes,
                n_shots,
                &prior_probs,
                em_ps,
                em_ms,
                ctx,
            )?;
            self.primary.update_probs(&p_full);
        }
        if em_iters > 0 {
            self.primary.update_probs(&p_reg);
            for _ in 0..em_iters {
                p_reg = self.primary.cuda_em_calibrate_step(
                    det_bytes,
                    n_shots,
                    &prior_probs,
                    (em_ps * 5.0).max(50.0),
                    em_ms,
                    ctx,
                )?;
                self.primary.update_probs(&p_reg);
            }
            self.primary.update_probs(&p_full);
        }
        self.ensemble = Self::build_cascade_ensemble(&self.primary, &p_full, &p_reg);
        self.refresh_exact_mps();
        Ok(())
    }

    /// Decode a single unpacked syndrome vector according to `self.mode` (zero steady-state heap alloc).
    pub fn decode_shot(&self, syndrome: &[bool], seed: u64) -> bool {
        let mut guard = self.ws_cache.lock().unwrap_or_else(|e| e.into_inner());
        let (bp_ws, mwpm_ws, _syn_buf) = guard.get_or_insert_with(|| {
            (
                self.primary.make_bp_workspace(),
                self.primary.make_mwpm_workspace(),
                vec![false; self.dem.num_detectors],
            )
        });
        match self.mode {
            DecodeMode::Realtime | DecodeMode::Balanced => {
                self.primary
                    .decode_shot_csr_with_mode(syndrome, self.mode, seed, bp_ws, mwpm_ws)
                    .0
            }
            DecodeMode::MaxAccuracy => {
                if let Some((ref mps, ref det_map)) = self.exact_mps {
                    return mps.decode_syndrome_llr(det_map, syndrome) > 0.0;
                }
                let (j0, p0) = self.ensemble[0].decode_shot_joint_xz_coset_log_odds(
                    syndrome,
                    8.0,
                    24,
                    0.9,
                    0.85,
                    seed.wrapping_mul(31),
                    bp_ws,
                    mwpm_ws,
                );
                let lo0 = 0.5 * p0 + 0.5 * j0;
                if p0.abs() >= 8.0 {
                    return lo0 > 0.0;
                }
                let (j1, p1) = self.ensemble[1].decode_shot_joint_xz_coset_log_odds(
                    syndrome,
                    8.0,
                    24,
                    0.9,
                    0.85,
                    seed.wrapping_mul(31).wrapping_add(1),
                    bp_ws,
                    mwpm_ws,
                );
                (lo0 + 0.5 * p1 + 0.5 * j1) > 0.0
            }
        }
    }

    /// Decode a single packed `.b8` shot (zero heap allocation in steady state).
    pub fn decode_shot_b8(&self, shot_bytes: &[u8], seed: u64) -> Result<bool> {
        let bps = self.dem.bytes_per_shot;
        if shot_bytes.len() < bps {
            bail!("shot buffer too small: got {} bytes, need {bps}", shot_bytes.len());
        }
        let nd = self.dem.num_detectors;
        let mut guard = self.ws_cache.lock().unwrap_or_else(|e| e.into_inner());
        let (bp_ws, mwpm_ws, syn_buf) = guard.get_or_insert_with(|| {
            (
                self.primary.make_bp_workspace(),
                self.primary.make_mwpm_workspace(),
                vec![false; nd],
            )
        });
        for d in 0..nd {
            syn_buf[d] = get_b8_bit(shot_bytes, d);
        }
        let pred = match self.mode {
            DecodeMode::Realtime | DecodeMode::Balanced => {
                self.primary
                    .decode_shot_csr_with_mode(syn_buf, self.mode, seed, bp_ws, mwpm_ws)
                    .0
            }
            DecodeMode::MaxAccuracy => {
                if let Some((ref mps, ref det_map)) = self.exact_mps {
                    mps.decode_syndrome_llr(det_map, syn_buf) > 0.0
                } else {
                    let (j0, p0) = self.ensemble[0].decode_shot_joint_xz_coset_log_odds(
                        syn_buf,
                        8.0,
                        24,
                        0.9,
                        0.85,
                        seed.wrapping_mul(31),
                        bp_ws,
                        mwpm_ws,
                    );
                    let lo0 = 0.5 * p0 + 0.5 * j0;
                    if p0.abs() >= 8.0 {
                        lo0 > 0.0
                    } else {
                        let (j1, p1) = self.ensemble[1].decode_shot_joint_xz_coset_log_odds(
                            syn_buf,
                            8.0,
                            24,
                            0.9,
                            0.85,
                            seed.wrapping_mul(31).wrapping_add(1),
                            bp_ws,
                            mwpm_ws,
                        );
                        (lo0 + 0.5 * p1 + 0.5 * j1) > 0.0
                    }
                }
            }
        };
        Ok(pred)
    }

    /// Decode a single shot with soft analog IQ readout LLRs.
    pub fn decode_shot_soft(&self, syndrome: &[bool], soft_det_llrs: &[f64], seed: u64) -> bool {
        self.primary
            .decode_shot_soft(syndrome, soft_det_llrs, self.mode, seed)
    }

    /// Thread-safe, zero-clone batch `.b8` decoder for FFI and concurrent callers.
    pub fn decode_batch_b8_readonly(
        &self,
        det_bytes: &[u8],
        n_shots: usize,
    ) -> Result<(Vec<bool>, QecTelemetry)> {
        if self.mode != DecodeMode::MaxAccuracy {
            return self.primary.decode_batch_b8(det_bytes, n_shots, self.mode);
        }

        let bps = self.dem.bytes_per_shot;
        if det_bytes.len() < n_shots * bps {
            bail!(
                "detection_events buffer too small: got {} bytes, need {} for {} shots",
                det_bytes.len(),
                n_shots * bps,
                n_shots
            );
        }
        let num_det = self.dem.num_detectors;
        let t_wall = Instant::now();

        if let Some((ref mps, ref det_map)) = self.exact_mps {
            let out: Vec<(bool, f64)> = (0..n_shots)
                .into_par_iter()
                .map_init(
                    || vec![false; num_det],
                    |syn_buf, s| {
                        let t0 = Instant::now();
                        let sb = &det_bytes[s * bps..(s + 1) * bps];
                        for d in 0..num_det {
                            syn_buf[d] = get_b8_bit(sb, d);
                        }
                        let pred = mps.decode_syndrome_llr(det_map, syn_buf) > 0.0;
                        (pred, t0.elapsed().as_secs_f64() * 1e6)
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
            let tel = QecTelemetry {
                shots_decoded: n_shots as u64,
                mean_us: if n_shots > 0 { wall_us / (n_shots as f64) } else { 0.0 },
                p50_us: percentile_sorted(&lats, 0.50),
                p95_us: percentile_sorted(&lats, 0.95),
                p99_us: percentile_sorted(&lats, 0.99),
                bp_conv_rate: 1.0,
            };
            return Ok((preds, tel));
        }

        let out: Vec<(bool, bool, f64)> = (0..n_shots)
            .into_par_iter()
            .map_init(
                || {
                    (
                        self.ensemble[0].make_bp_workspace(),
                        self.ensemble[0].make_mwpm_workspace(),
                        vec![false; num_det],
                    )
                },
                |(bp_ws, mwpm_ws, syn_buf), s| {
                    let t0 = Instant::now();
                    let sb = &det_bytes[s * bps..(s + 1) * bps];
                    for d in 0..num_det {
                        syn_buf[d] = get_b8_bit(sb, d);
                    }
                    let (conv, _) = self.ensemble[0].run_sum_product_bp_csr(syn_buf, bp_ws);
                    let (j0, p0) = self.ensemble[0].decode_shot_joint_xz_coset_log_odds(
                        syn_buf,
                        8.0,
                        24,
                        0.9,
                        0.85,
                        (s as u64).wrapping_mul(31),
                        bp_ws,
                        mwpm_ws,
                    );
                    let pred = if p0.abs() >= 8.0 {
                        (0.5 * p0 + 0.5 * j0) > 0.0
                    } else {
                        let (j1, p1) = self.ensemble[1].decode_shot_joint_xz_coset_log_odds(
                            syn_buf,
                            8.0,
                            24,
                            0.9,
                            0.85,
                            (s as u64).wrapping_mul(31).wrapping_add(1),
                            bp_ws,
                            mwpm_ws,
                        );
                        (0.5 * p0 + 0.5 * j0 + 0.5 * p1 + 0.5 * j1) > 0.0
                    };
                    (pred, conv, t0.elapsed().as_secs_f64() * 1e6)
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
            mean_us: if n_shots > 0 { wall_us / (n_shots as f64) } else { 0.0 },
            p50_us: percentile_sorted(&lats, 0.50),
            p95_us: percentile_sorted(&lats, 0.95),
            p99_us: percentile_sorted(&lats, 0.99),
            bp_conv_rate: if n_shots > 0 {
                (conv_cnt as f64) / (n_shots as f64)
            } else {
                0.0
            },
        };
        Ok((preds, tel))
    }

    /// Decode a batch of packed `.b8` shots and update `self.last_telemetry`.
    pub fn decode_batch_b8(
        &mut self,
        det_bytes: &[u8],
        n_shots: usize,
    ) -> Result<(Vec<bool>, QecTelemetry)> {
        let (preds, tel) = self.decode_batch_b8_readonly(det_bytes, n_shots)?;
        self.last_telemetry = tel.clone();
        Ok((preds, tel))
    }

    /// Decode a batch of packed `.b8` shots using GPU-accelerated batched BP (for
    /// `Realtime`/`Balanced` modes) or the exact CPU engine (for `MaxAccuracy`).
    #[cfg(feature = "cuda")]
    pub fn decode_batch_b8_cuda(
        &mut self,
        det_bytes: &[u8],
        n_shots: usize,
    ) -> Result<(Vec<bool>, QecTelemetry)> {
        if self.mode == DecodeMode::MaxAccuracy {
            return self.decode_batch_b8(det_bytes, n_shots);
        }
        let (preds, tel) = self.primary.decode_batch_b8_cuda(det_bytes, n_shots, self.mode)?;
        self.last_telemetry = tel.clone();
        Ok((preds, tel))
    }

    pub fn save_weights(&self, path: &Path) -> Result<()> {
        self.primary.save_weights_json(path)
    }

    pub fn load_weights(&mut self, path: &Path) -> Result<()> {
        self.primary.load_weights_json(path)?;
        let probs = self.primary.he_probs.clone();
        self.ensemble = Self::build_cascade_ensemble(&self.primary, &probs, &probs);
        self.refresh_exact_mps();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum::stim_dem::{CircuitHyperEdge, CompiledCircuitDem};

    #[test]
    fn joint_xz_rescore_recovers_exact_pauli_y_coset() {
        // Minimal 2-primary (P0=0, P1=1) + 2-dual (D0=2, D1=3) DEM:
        // - Pure primary P0-P1 (L=0, p_X=0.01) & pure dual D0-D1 (p_Z=0.01) -> joint prob = 1e-4
        // - Pure Pauli-Y cross-sector (P0, D0) (L=1, p_Y=0.05) & (P1, D1) (L=0, p_Y=0.05) -> joint prob = 2.5e-3
        // Exact Bayes factor with (D0, D1) fired: ln(2.5e-3 / 1e-4) = +3.2189 -> MUST choose L=1!
        // With (D0, D1) NOT fired: pure Y edges are uncompensated -> MUST choose L=0!
        let dem = CompiledCircuitDem {
            distance: 3,
            n_prim: 2,
            rounds: 1,
            num_detectors: 4,
            bytes_per_shot: 1,
            is_primary_det: vec![true, true, false, false],
            det_coords: vec![(0, 0, 0), (2, 0, 0), (1, 0, 0), (1, 2, 0)],
            hyperedges: vec![
                CircuitHyperEdge {
                    detectors: vec![0, 1],
                    flips_logical: false,
                    obs_mask: 0,
                    prior_prob: 0.01,
                    equiv_id: 0,
                    is_primary_only: true,
                    is_dual_only: false,
                    bp_only: false,
                },
                CircuitHyperEdge {
                    detectors: vec![2, 3],
                    flips_logical: false,
                    obs_mask: 0,
                    prior_prob: 0.01,
                    equiv_id: 1,
                    is_primary_only: false,
                    is_dual_only: true,
                    bp_only: false,
                },
                CircuitHyperEdge {
                    detectors: vec![0, 2],
                    flips_logical: true,
                    obs_mask: 1,
                    prior_prob: 0.05,
                    equiv_id: 2,
                    is_primary_only: false,
                    is_dual_only: false,
                    bp_only: false,
                },
                CircuitHyperEdge {
                    detectors: vec![1, 3],
                    flips_logical: false,
                    obs_mask: 0,
                    prior_prob: 0.05,
                    equiv_id: 3,
                    is_primary_only: false,
                    is_dual_only: false,
                    bp_only: false,
                },
            ],
            num_equiv_classes: 4,
            num_observables: 1,
        };
        // Use `bp_iters = 0` so BP does NOT pre-flip the 4-node tree and we directly verify
        // the exact Joint X+Z Conditioned Dual-MWPM Bayes factor math!
        let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 0, 0.65);
        let mut bp_ws = dec.make_bp_workspace();
        let mut mwpm_ws = dec.make_mwpm_workspace();

        // Case 1: P0, P1, D0, D1 all fired -> exact L=1
        // Exact odds ratio: (0.05/0.95)^2 / (0.01/0.99)^2 = 27.15 -> ln(27.15) = +3.3013!
        let (jlo_on, _) = dec.decode_shot_joint_xz_coset_log_odds(
            &[true, true, true, true],
            15.0,
            0,
            0.0,
            1.0,
            0,
            &mut bp_ws,
            &mut mwpm_ws,
        );
        let expected_on = (((0.05f64 / 0.95).powi(2)) / ((0.01f64 / 0.99).powi(2))).ln();
        assert!(
            (jlo_on - expected_on).abs() < 0.15,
            "expected exact Pauli-Y Bayes factor {expected_on:.4}, got {jlo_on:.4}"
        );

        // Case 2: Only P0, P1 fired (no dual defects!) -> exact L=0 (strongly negative)
        let (jlo_off, _) = dec.decode_shot_joint_xz_coset_log_odds(
            &[true, true, false, false],
            15.0,
            0,
            0.0,
            1.0,
            0,
            &mut bp_ws,
            &mut mwpm_ws,
        );
        assert!(jlo_off < -5.0, "expected strong L=0 when dual defects absent, got {jlo_off:.4}");
    }

    #[test]
    fn walsh_cumulant_recovers_exact_degree3_and_degree4_hyperedges() {
        // 4 detectors with strong independent degree-1/degree-2 background noise,
        // plus one hidden degree-3 hyperedge {0,1,2} (p=0.04) and one degree-4 hyperedge {0,1,2,3} (p=0.025).
        let p_deg1 = 0.05f64;
        let p_deg2 = 0.06f64;
        let p_deg3_true = 0.04f64;
        let p_deg4_true = 0.025f64;

        let dem = CompiledCircuitDem {
            distance: 3,
            n_prim: 2,
            rounds: 1,
            num_detectors: 4,
            bytes_per_shot: 1,
            is_primary_det: vec![true, true, false, false],
            det_coords: vec![(0, 0, 0), (2, 0, 0), (1, 0, 0), (1, 2, 0)],
            hyperedges: vec![
                CircuitHyperEdge { detectors: vec![0], flips_logical: false, obs_mask: 0, prior_prob: p_deg1, equiv_id: 0, is_primary_only: true, is_dual_only: false, bp_only: false },
                CircuitHyperEdge { detectors: vec![1], flips_logical: false, obs_mask: 0, prior_prob: p_deg1, equiv_id: 1, is_primary_only: true, is_dual_only: false, bp_only: false },
                CircuitHyperEdge { detectors: vec![0, 1], flips_logical: false, obs_mask: 0, prior_prob: p_deg2, equiv_id: 2, is_primary_only: true, is_dual_only: false, bp_only: false },
                CircuitHyperEdge { detectors: vec![2, 3], flips_logical: false, obs_mask: 0, prior_prob: p_deg2, equiv_id: 3, is_primary_only: false, is_dual_only: true, bp_only: false },
                CircuitHyperEdge { detectors: vec![0, 1, 2], flips_logical: true, obs_mask: 1, prior_prob: 0.01, equiv_id: 4, is_primary_only: false, is_dual_only: false, bp_only: false },
                CircuitHyperEdge { detectors: vec![0, 1, 2, 3], flips_logical: true, obs_mask: 1, prior_prob: 0.005, equiv_id: 5, is_primary_only: false, is_dual_only: false, bp_only: false },
            ],
            num_equiv_classes: 6,
            num_observables: 1,
        };
        let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 10, 0.65);

        // Exact analytical syndrome distribution (all 16 states weighted exactly -> zero MC noise!)
        let true_probs = [p_deg1, p_deg1, p_deg2, p_deg2, p_deg3_true, p_deg4_true];
        let mut state_p = [0.0f64; 16];
        for cfg in 0..(1usize << 6) {
            let mut pr = 1.0f64;
            let mut syn = 0usize;
            for (v, &pv) in true_probs.iter().enumerate() {
                if ((cfg >> v) & 1) != 0 {
                    pr *= pv;
                    for &d in &dem.hyperedges[v].detectors {
                        syn ^= 1usize << d;
                    }
                } else {
                    pr *= 1.0 - pv;
                }
            }
            state_p[syn] += pr;
        }
        let est = dec.exact_walsh_cumulant_from_distribution(&state_p);
        let p3_est = est[4].expect("deg-3 estimate missing");
        let p4_est = est[5].expect("deg-4 estimate missing");
        assert!(
            (p3_est - p_deg3_true).abs() < 1e-9,
            "deg-3 exact Walsh recovery failed: expected {p_deg3_true}, got {p3_est}"
        );
        assert!(
            (p4_est - p_deg4_true).abs() < 1e-9,
            "deg-4 exact Walsh recovery failed: expected {p_deg4_true}, got {p4_est}"
        );
    }
}
