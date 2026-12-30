//! **Streaming Overlapping Sliding-Window QEC Decoder (`StreamingQecDecoder`)**
//!
//! Enables bounded-memory, unbounded-round (`R -> ∞`) live QEC decoding with exact
//! commit-seam handoff (Skoric et al. 2023):
//! - Extracts the translation-invariant interior 1-round template `(primary + dual stabs,
//!   hyperedges, calibrated error probabilities)` from any `CompiledCircuitDem`.
//! - Buffers incoming round syndromes in a fixed-size `VecDeque` of length `W` (`window_rounds`).
//! - On every commit trigger (`buffer.len() >= W`), runs zero-allocation flat-CSR
//!   Forward-Backward Sum-Product BP + Free-Energy MWPM with explicit parent-edge
//!   backtracking, commits the earliest `F` (`commit_rounds`) rounds:
//!   - Accumulates `logical_flip_delta` from matched edges with `min(r_u, r_v) < F`
//!   - Injects artificial **seam defects** into the next window at `r_v - F` for every
//!     matched edge crossing the commit seam (`r_u < F <= r_v`)
//!   - Tracks per-commit and per-round latency telemetry (`mean`, `p95`, moving defect rate).

use crate::quantum::mwpm_sparse::solve_pruned_components_mwpm_ws;
use crate::quantum::hypergraph_decoder::{
    BpWorkspace, CircuitBeliefMatchingDecoder, HeapItem, MwpmWorkspace, ProductionQecDecoder,
};
use crate::quantum::stim_dem::{CircuitHyperEdge, CompiledCircuitDem};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::time::Instant;

/// Configuration for overlapping sliding-window streaming QEC decoding.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StreamingConfig {
    /// Total active rounds in each decode window (`W`).
    pub window_rounds: usize,
    /// Number of oldest rounds committed and retired per window step (`F <= W`).
    pub commit_rounds: usize,
    /// CSR Sum-Product BP iterations per window commit.
    pub bp_iters: usize,
    /// Check-to-variable message attenuation.
    pub msg_scale: f64,
    /// Extrinsic primary-message weight on projected BP LLRs.
    pub prim_msg_weight: f64,
    /// Inverse temperature for Free-Energy shortest paths.
    pub fe_beta: f64,
}

impl StreamingConfig {
    pub fn for_distance(distance: usize) -> Self {
        let w = (distance + 3).max(6);
        let f = (distance / 2).max(2).min(w - 1);
        Self {
            window_rounds: w,
            commit_rounds: f,
            bp_iters: 12,
            msg_scale: 0.75,
            prim_msg_weight: 0.20,
            fe_beta: 0.85,
        }
    }
}

/// Output emitted each time the streaming decoder commits `F` rounds.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CommitChunk {
    pub start_round: usize,
    pub committed_rounds: usize,
    pub logical_flip_delta: bool,
    pub latency_us: f64,
    pub defects_in_window: usize,
}

/// Cumulative live telemetry for `StreamingQecDecoder`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StreamingTelemetry {
    pub rounds_ingested: u64,
    pub rounds_committed: u64,
    pub commits: u64,
    pub total_logical_flips: u64,
    pub mean_commit_us: f64,
    pub mean_per_round_us: f64,
    pub p95_per_round_us: f64,
    pub moving_defect_rate: f64,
}

/// Bounded-memory overlapping sliding-window streaming QEC decoder.
pub struct StreamingQecDecoder {
    pub config: StreamingConfig,
    pub distance: usize,
    pub n_prim: usize,
    /// Number of detectors per interior round (`2 * n_prim` for rotated surface codes).
    pub dets_per_round: usize,
    /// Map `(spatial_slot, local_round) -> window_det_idx`.
    slot_round_to_det: Vec<usize>,
    /// Map `window_det_idx -> (spatial_slot, local_round)`.
    det_to_slot_round: Vec<(usize, usize)>,
    /// Map `prim_node -> (spatial_slot, local_round)`.
    prim_to_slot_round: Vec<(usize, usize)>,
    /// Underlying `W`-round window decoder + reusable zero-alloc workspaces.
    window_dec: CircuitBeliefMatchingDecoder,
    bp_ws: BpWorkspace,
    mwpm_ws: MwpmWorkspace,
    /// Buffered incoming round detector vectors (length `dets_per_round` each).
    buffer: VecDeque<Vec<bool>>,
    /// Buffered optional soft analog IQ LLRs (matching `buffer`).
    soft_buffer: VecDeque<Option<Vec<f64>>>,
    /// Pending artificial seam defects injected by edges crossing previous commit boundary.
    /// Indexed by `[local_round * n_prim + prim_spatial_idx]` for `local_round in 0..W`.
    seam_defects: Vec<bool>,
    /// Scratch syndrome vector for the active `W`-round window.
    win_syn: Vec<bool>,
    /// Scratch soft LLR vector for the active `W`-round window.
    win_soft: Vec<f64>,
    /// Round counter and telemetry state.
    next_commit_round: usize,
    rounds_ingested: u64,
    rounds_committed: u64,
    commits: u64,
    total_logical_flips: u64,
    commit_latencies_us: Vec<f64>,
    per_round_latencies_us: Vec<f64>,
    moving_defect_rate: f64,
}

impl StreamingQecDecoder {
    /// Construct a `StreamingQecDecoder` from any compiled circuit DEM by tiling its
    /// interior round template across a `W`-round window.
    pub fn from_dem(dem: &CompiledCircuitDem, config: StreamingConfig) -> Result<Self> {
        Self::from_dem_with_probs(dem, &[], config)
    }

    /// Construct a `StreamingQecDecoder` seeded from a calibrated `ProductionQecDecoder`.
    pub fn from_decoder(dec: &ProductionQecDecoder, config: StreamingConfig) -> Result<Self> {
        Self::from_dem_with_probs(&dec.dem, &dec.primary.he_probs, config)
    }

    /// Construct a `StreamingQecDecoder` from a compiled DEM plus calibrated per-hyperedge
    /// probabilities (`he_probs`, falling back to `he.prior_prob` when empty or mismatched).
    pub fn from_dem_with_probs(
        dem: &CompiledCircuitDem,
        he_probs: &[f64],
        config: StreamingConfig,
    ) -> Result<Self> {
        if config.window_rounds < 2 {
            bail!("window_rounds must be >= 2, got {}", config.window_rounds);
        }
        if config.commit_rounds == 0 || config.commit_rounds >= config.window_rounds {
            bail!(
                "commit_rounds ({}) must satisfy 1 <= commit_rounds < window_rounds ({})",
                config.commit_rounds,
                config.window_rounds
            );
        }

        // Extract canonical `(x, y)` spatial slots from an interior round
        let ref_round = if dem.rounds >= 2 { 1 } else { 0 };
        let mut slot_xy: Vec<(i32, i32)> = Vec::new();
        let mut slot_is_prim: Vec<bool> = Vec::new();
        let mut seen_xy: HashMap<(i32, i32), usize> = HashMap::new();
        for d in 0..dem.num_detectors {
            let (x, y, r) = dem.det_coords[d];
            if r == ref_round as i32 && !seen_xy.contains_key(&(x, y)) {
                let id = slot_xy.len();
                seen_xy.insert((x, y), id);
                slot_xy.push((x, y));
                slot_is_prim.push(dem.is_primary_det[d]);
            }
        }
        if slot_xy.is_empty() {
            bail!("DEM contains no detectors at reference round {ref_round}");
        }
        let dets_per_round = slot_xy.len();
        let w = config.window_rounds;
        let win_num_dets = dets_per_round * w;

        // Build window detector coordinates and maps
        let mut is_primary_det = vec![false; win_num_dets];
        let mut det_coords = vec![(0i32, 0i32, 0i32); win_num_dets];
        let mut slot_round_to_det = vec![0usize; dets_per_round * w];
        let mut det_to_slot_round = vec![(0usize, 0usize); win_num_dets];
        let mut prim_to_slot_round = Vec::new();
        let mut n_prim = 0usize;

        for r in 0..w {
            for s in 0..dets_per_round {
                let gd = r * dets_per_round + s;
                let (x, y) = slot_xy[s];
                is_primary_det[gd] = slot_is_prim[s];
                det_coords[gd] = (x, y, r as i32);
                slot_round_to_det[s * w + r] = gd;
                det_to_slot_round[gd] = (s, r);
                if slot_is_prim[s] {
                    prim_to_slot_round.push((s, r));
                    if r == 0 {
                        n_prim += 1;
                    }
                }
            }
        }

        let use_calibrated = he_probs.len() == dem.hyperedges.len();
        // Extract unique translation-invariant hyperedge templates from interior rounds
        let mut template_probs: HashMap<(Vec<(usize, i32)>, bool), (f64, usize)> = HashMap::new();
        for (he_idx, he) in dem.hyperedges.iter().enumerate() {
            let mut valid = true;
            let mut t_min = i32::MAX;
            let mut t_max = i32::MIN;
            let mut entries = Vec::with_capacity(he.detectors.len());
            for &d in &he.detectors {
                let (x, y, t) = dem.det_coords[d];
                if let Some(&s) = seen_xy.get(&(x, y)) {
                    entries.push((s, t));
                    t_min = t_min.min(t);
                    t_max = t_max.max(t);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || entries.is_empty() {
                continue;
            }
            // Prefer interior templates when available (skip extreme boundary rounds if R >= 4)
            if dem.rounds >= 4 && (t_min == 0 || t_max == dem.rounds as i32) {
                continue;
            }
            let span = t_max - t_min;
            if span >= w as i32 {
                continue;
            }
            let mut rel: Vec<(usize, i32)> = entries
                .into_iter()
                .map(|(s, t)| (s, t - t_min))
                .collect();
            rel.sort_unstable();
            let entry = template_probs
                .entry((rel, he.flips_logical))
                .or_insert((0.0, 0));
            let p_val = if use_calibrated {
                he_probs[he_idx]
            } else {
                he.prior_prob
            };
            entry.0 += p_val;
            entry.1 += 1;
        }

        // Tile templates across all valid local rounds `r0 in 0..W`
        let mut hyperedges: Vec<CircuitHyperEdge> = Vec::new();
        let mut equiv_id = 0usize;
        for ((rel, flips_logical), (psum, cnt)) in template_probs {
            let mean_p = (psum / (cnt.max(1) as f64)).clamp(1e-7, 0.45);
            let max_dt = rel.iter().map(|&(_, dt)| dt).max().unwrap_or(0) as usize;
            let eq = equiv_id;
            equiv_id += 1;
            for r0 in 0..(w - max_dt) {
                let mut dets: Vec<usize> = rel
                    .iter()
                    .map(|&(s, dt)| (r0 + dt as usize) * dets_per_round + s)
                    .collect();
                dets.sort_unstable();
                let is_primary_only = dets.iter().all(|&d| is_primary_det[d]);
                let is_dual_only = dets.iter().all(|&d| !is_primary_det[d]);
                hyperedges.push(CircuitHyperEdge {
                    detectors: dets,
                    flips_logical,
                    obs_mask: if flips_logical { 1 } else { 0 },
                    prior_prob: mean_p,
                    equiv_id: eq,
                    is_primary_only,
                    is_dual_only,
                    bp_only: false,
                });
            }
        }

        // Add small boundary time-cap edges at local round `W-1` so active chains near the
        // open leading edge can cleanly terminate without teleporting across the lattice.
        for s in 0..dets_per_round {
            let gd = (w - 1) * dets_per_round + s;
            hyperedges.push(CircuitHyperEdge {
                detectors: vec![gd],
                flips_logical: false,
                obs_mask: 0,
                prior_prob: 0.025,
                equiv_id,
                is_primary_only: slot_is_prim[s],
                is_dual_only: !slot_is_prim[s],
                bp_only: false,
            });
        }
        equiv_id += 1;

        let win_dem = CompiledCircuitDem {
            distance: dem.distance,
            n_prim: n_prim.max(1),
            rounds: w,
            num_detectors: win_num_dets,
            bytes_per_shot: (win_num_dets + 7) / 8,
            is_primary_det,
            det_coords,
            hyperedges,
            num_equiv_classes: equiv_id,
            num_observables: 1,
        };

        let mut window_dec = CircuitBeliefMatchingDecoder::from_dem(&win_dem, config.bp_iters, 0.65);
        window_dec.msg_scale = config.msg_scale;
        window_dec.prim_msg_weight = config.prim_msg_weight;
        window_dec.fe_beta = config.fe_beta;
        let bp_ws = window_dec.make_bp_workspace();
        let mwpm_ws = window_dec.make_mwpm_workspace();
        let win_num_prim = window_dec.num_prim;

        Ok(Self {
            config,
            distance: dem.distance,
            n_prim: n_prim.max(1),
            dets_per_round,
            slot_round_to_det,
            det_to_slot_round,
            prim_to_slot_round,
            window_dec,
            bp_ws,
            mwpm_ws,
            buffer: VecDeque::with_capacity(w + 2),
            soft_buffer: VecDeque::with_capacity(w + 2),
            seam_defects: vec![false; win_num_prim],
            win_syn: vec![false; win_num_dets],
            win_soft: vec![12.0; win_num_dets],
            next_commit_round: 0,
            rounds_ingested: 0,
            rounds_committed: 0,
            commits: 0,
            total_logical_flips: 0,
            commit_latencies_us: Vec::new(),
            per_round_latencies_us: Vec::new(),
            moving_defect_rate: 0.0,
        })
    }

    /// Push one round of detector bits (`len == dets_per_round`).
    /// Emits `Some(CommitChunk)` whenever the sliding window reaches `window_rounds`.
    pub fn push_round(&mut self, round_det_bits: &[bool]) -> Result<Option<CommitChunk>> {
        self.push_round_internal(round_det_bits, None)
    }

    /// Push one round of detector bits plus optional soft analog IQ readout LLRs.
    pub fn push_round_soft(
        &mut self,
        round_det_bits: &[bool],
        round_soft_llrs: &[f64],
    ) -> Result<Option<CommitChunk>> {
        if round_soft_llrs.len() != self.dets_per_round {
            bail!(
                "round_soft_llrs length {} does not match dets_per_round {}",
                round_soft_llrs.len(),
                self.dets_per_round
            );
        }
        self.push_round_internal(round_det_bits, Some(round_soft_llrs.to_vec()))
    }

    fn push_round_internal(
        &mut self,
        round_det_bits: &[bool],
        soft_llrs: Option<Vec<f64>>,
    ) -> Result<Option<CommitChunk>> {
        if round_det_bits.len() != self.dets_per_round {
            bail!(
                "round_det_bits length {} does not match dets_per_round {}",
                round_det_bits.len(),
                self.dets_per_round
            );
        }
        let ones = round_det_bits.iter().filter(|&&b| b).count() as f64;
        let rate = ones / (self.dets_per_round.max(1) as f64);
        self.moving_defect_rate = if self.rounds_ingested == 0 {
            rate
        } else {
            0.95 * self.moving_defect_rate + 0.05 * rate
        };

        self.buffer.push_back(round_det_bits.to_vec());
        self.soft_buffer.push_back(soft_llrs);
        self.rounds_ingested += 1;

        if self.buffer.len() >= self.config.window_rounds {
            Ok(Some(self.commit_step(self.config.commit_rounds)))
        } else {
            Ok(None)
        }
    }

    /// Decode and commit all remaining buffered rounds at end of experiment, then reset stream.
    pub fn flush(&mut self) -> CommitChunk {
        let rem = self.buffer.len();
        if rem == 0 {
            return CommitChunk {
                start_round: self.next_commit_round,
                committed_rounds: 0,
                logical_flip_delta: false,
                latency_us: 0.0,
                defects_in_window: 0,
            };
        }
        let chunk = self.commit_step(rem);
        self.buffer.clear();
        self.soft_buffer.clear();
        self.seam_defects.fill(false);
        chunk
    }

    /// Approximate resident heap memory footprint in bytes (bounded independent of total rounds).
    pub fn memory_bytes(&self) -> usize {
        self.window_dec.memory_bytes()
            + self.seam_defects.len()
            + self.win_syn.len()
            + self.win_soft.len() * std::mem::size_of::<f64>()
            + self.buffer.len() * self.dets_per_round
            + self.slot_round_to_det.len() * std::mem::size_of::<usize>()
    }

    /// Clear ring buffer and seam state for a fresh experiment while keeping calibrated weights.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.soft_buffer.clear();
        self.seam_defects.fill(false);
        self.next_commit_round = 0;
        self.rounds_ingested = 0;
        self.rounds_committed = 0;
        self.commits = 0;
        self.total_logical_flips = 0;
        self.commit_latencies_us.clear();
        self.per_round_latencies_us.clear();
        self.moving_defect_rate = 0.0;
    }

    /// Return current live streaming telemetry.
    pub fn telemetry(&self) -> StreamingTelemetry {
        let mean_commit_us = if self.commit_latencies_us.is_empty() {
            0.0
        } else {
            self.commit_latencies_us.iter().sum::<f64>() / (self.commit_latencies_us.len() as f64)
        };
        let mean_per_round_us = if self.per_round_latencies_us.is_empty() {
            0.0
        } else {
            self.per_round_latencies_us.iter().sum::<f64>()
                / (self.per_round_latencies_us.len() as f64)
        };
        let p95_per_round_us = if self.per_round_latencies_us.is_empty() {
            0.0
        } else {
            let mut s = self.per_round_latencies_us.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let idx = ((s.len() as f64 - 1.0) * 0.95).round() as usize;
            s[idx.min(s.len() - 1)]
        };
        StreamingTelemetry {
            rounds_ingested: self.rounds_ingested,
            rounds_committed: self.rounds_committed,
            commits: self.commits,
            total_logical_flips: self.total_logical_flips,
            mean_commit_us,
            mean_per_round_us,
            p95_per_round_us,
            moving_defect_rate: self.moving_defect_rate,
        }
    }

    fn commit_step(&mut self, commit_f: usize) -> CommitChunk {
        let t0 = Instant::now();
        let w = self.config.window_rounds;
        let dpr = self.dets_per_round;
        let avail = self.buffer.len().min(w);

        // Assemble active window syndrome (zero-padded for tail rounds on `flush()`)
        self.win_syn.fill(false);
        let mut has_soft = false;
        self.win_soft.fill(12.0);
        for r in 0..avail {
            let row = &self.buffer[r];
            let base = r * dpr;
            self.win_syn[base..base + dpr].copy_from_slice(row);
            if let Some(ref srow) = self.soft_buffer[r] {
                has_soft = true;
                self.win_soft[base..base + dpr].copy_from_slice(srow);
            }
        }

        // Inject pending seam defects from previous commit boundary into primary sector
        for pd in 0..self.window_dec.num_prim {
            if self.seam_defects[pd] {
                let (slot, r) = self.prim_to_slot_round[pd];
                let gd = self.slot_round_to_det[slot * w + r];
                self.win_syn[gd] ^= true;
            }
        }
        let defects_in_window = self.win_syn.iter().filter(|&&b| b).count();

        // Run fast CSR BP (with optional soft analog IQ readout weighting)
        if has_soft {
            let mut eff_priors = self.window_dec.he_prior_llr_f32.clone();
            for (d, &llr_mag) in self.win_soft.iter().enumerate() {
                let mag = llr_mag.max(0.0);
                if mag >= 10.0 {
                    continue;
                }
                let p_iq = 1.0 / (1.0 + mag.exp());
                for &he_idx in &self.window_dec.det_meas_hes[d] {
                    let p_base = self.window_dec.he_probs[he_idx];
                    let p_eff = (p_base * (1.0 - p_iq) + p_iq * (1.0 - p_base)).clamp(1e-6, 0.49);
                    let llr_eff = ((1.0 - p_eff) / p_eff).ln() as f32;
                    eff_priors[he_idx] = eff_priors[he_idx].min(llr_eff);
                }
            }
            self.window_dec.run_sum_product_bp_csr_with_priors(
                &self.win_syn,
                &eff_priors,
                &mut self.bp_ws,
            );
        } else {
            self.window_dec
                .run_sum_product_bp_csr(&self.win_syn, &mut self.bp_ws);
        }

        // Project BP LLRs onto primary graph weights & build residual defects
        let np = self.window_dec.num_prim;
        self.mwpm_ws.eff_syn.fill(0);
        for d in 0..self.window_dec.num_detectors {
            let pd = self.window_dec.det_to_prim[d];
            if pd != usize::MAX && self.win_syn[d] {
                self.mwpm_ws.eff_syn[pd] = 1;
            }
        }
        let mut commit_flip = false;
        let mut next_seam = vec![false; np];
        let is_final_flush = commit_f >= avail;

        for (ei, pe) in self.window_dec.prim_edges.iter().enumerate() {
            let mut prod_tanh = 1.0f32;
            for &he_idx in &pe.hyperedge_indices {
                let llr = self.bp_ws.avg_llr[he_idx].clamp(-10.0, 10.0);
                prod_tanh *= crate::quantum::hypergraph_decoder::fast_tanh_f32(0.5 * llr);
            }
            let llr_comb = 2.0 * crate::quantum::hypergraph_decoder::fast_atanh_f32(prod_tanh);
            if llr_comb < 0.0 {
                let ru = self.prim_to_slot_round[pe.u].1;
                let rv = if pe.v == usize::MAX {
                    ru
                } else {
                    self.prim_to_slot_round[pe.v].1
                };
                self.mwpm_ws.eff_syn[pe.u] ^= 1;
                if pe.v != usize::MAX {
                    self.mwpm_ws.eff_syn[pe.v] ^= 1;
                }
                if is_final_flush || ru.min(rv) < commit_f {
                    commit_flip ^= pe.flips_logical;
                    if !is_final_flush && pe.v != usize::MAX {
                        if ru < commit_f && rv >= commit_f {
                            let (s_v, _) = self.prim_to_slot_round[pe.v];
                            let new_r = rv - commit_f;
                            next_seam[new_r * self.n_prim + self.prim_slot_rank(s_v)] ^= true;
                        } else if rv < commit_f && ru >= commit_f {
                            let (s_u, _) = self.prim_to_slot_round[pe.u];
                            let new_r = ru - commit_f;
                            next_seam[new_r * self.n_prim + self.prim_slot_rank(s_u)] ^= true;
                        }
                    }
                }
                self.mwpm_ws.edge_w[ei] = (-llr_comb).max(1e-4);
            } else {
                self.mwpm_ws.edge_w[ei] = llr_comb.max(1e-4);
            }
        }

        let defects: Vec<usize> = (0..np)
            .filter(|&u| self.mwpm_ws.eff_syn[u] != 0)
            .collect();
        let m = defects.len();

        if m > 0 {
            let b_idx = np;
            let mut pair_d = vec![vec![1e9f32; m]; m];
            let mut pair_fl = vec![vec![false; m]; m];
            let mut bnd_d = vec![1e9f32; m];
            let mut bnd_fl = vec![false; m];
            let mut parents: Vec<Vec<(usize, usize)>> = Vec::with_capacity(m);
            let mut dist = vec![1e9f32; np + 1];
            let mut fl_arr = vec![false; np + 1];
            let mut heap = BinaryHeap::new();

            let mut is_target = vec![0u8; np + 1];

            for i in 0..m {
                let src = defects[i];
                is_target.fill(0);
                is_target[b_idx] = 1;
                let mut remaining = 1usize;
                for j in (i + 1)..m {
                    let d = defects[j];
                    if is_target[d] == 0 {
                        is_target[d] = 1;
                        remaining += 1;
                    }
                }
                dist.fill(1e9f32);
                fl_arr.fill(false);
                let mut par = vec![(usize::MAX, usize::MAX); np + 1];
                dist[src] = 0.0;
                heap.clear();
                heap.push(HeapItem {
                    cost: 0.0,
                    node: src,
                    flip: false,
                });
                while let Some(HeapItem { cost, node, flip }) = heap.pop() {
                    if cost > dist[node] {
                        continue;
                    }
                    if is_target[node] != 0 {
                        is_target[node] = 0;
                        remaining -= 1;
                        if remaining == 0 {
                            break;
                        }
                    }
                    if node == b_idx {
                        continue;
                    }
                    let s = self.window_dec.prim_adj_ptr[node] as usize;
                    let e = self.window_dec.prim_adj_ptr[node + 1] as usize;
                    for idx in s..e {
                        let ei = self.window_dec.prim_adj_edge[idx] as usize;
                        let nxt = self.window_dec.prim_adj_nbr[idx] as usize;
                        let nc = cost + self.mwpm_ws.edge_w[ei];
                        if nc < dist[nxt] {
                            dist[nxt] = nc;
                            fl_arr[nxt] = flip ^ (self.window_dec.prim_edge_flips[ei] != 0);
                            par[nxt] = (node, ei);
                            heap.push(HeapItem {
                                cost: nc,
                                node: nxt,
                                flip: fl_arr[nxt],
                            });
                        }
                    }
                }
                bnd_d[i] = dist[b_idx];
                bnd_fl[i] = fl_arr[b_idx];
                pair_d[i][i] = 0.0;
                for j in (i + 1)..m {
                    let dst = defects[j];
                    pair_d[i][j] = dist[dst];
                    pair_d[j][i] = dist[dst];
                    pair_fl[i][j] = fl_arr[dst];
                    pair_fl[j][i] = fl_arr[dst];
                }
                parents.push(par);
            }

            let mut partner = Vec::new();
            solve_pruned_components_mwpm_ws(&pair_d, &bnd_d, &mut self.mwpm_ws.blossom, &mut partner);
            for i in 0..m {
                let u = defects[i];
                let ru = self.prim_to_slot_round[u].1;
                match partner[i] {
                    None => {
                        if is_final_flush || ru < commit_f {
                            commit_flip ^= bnd_fl[i];
                        }
                    }
                    Some(j) if i < j => {
                        let v = defects[j];
                        let rv = self.prim_to_slot_round[v].1;
                        if is_final_flush {
                            commit_flip ^= pair_fl[i][j];
                        } else if ru < commit_f && rv < commit_f {
                            commit_flip ^= pair_fl[i][j];
                        } else if (ru < commit_f) ^ (rv < commit_f) {
                            // Cross-seam matching edge: walk shortest path and commit ONLY
                            // the flip parity of edges originating inside `[0, commit_f)`,
                            // handing off the seam crossing into `next_seam`!
                            let mut cur = v;
                            let par = &parents[i];
                            while cur != u && cur != usize::MAX {
                                let (prev, ei) = par[cur];
                                if ei == usize::MAX {
                                    break;
                                }
                                let r_cur = if cur == b_idx {
                                    usize::MAX
                                } else {
                                    self.prim_to_slot_round[cur].1
                                };
                                let r_prev = self.prim_to_slot_round[prev].1;
                                if r_prev < commit_f || r_cur < commit_f {
                                    if self.window_dec.prim_edge_flips[ei] != 0 {
                                        commit_flip ^= true;
                                    }
                                    if r_prev < commit_f && r_cur >= commit_f && cur != b_idx {
                                        let s_c = self.prim_to_slot_round[cur].0;
                                        let new_r = r_cur - commit_f;
                                        let rank = self.prim_slot_rank(s_c);
                                        if new_r * self.n_prim + rank < next_seam.len() {
                                            next_seam[new_r * self.n_prim + rank] ^= true;
                                        }
                                    } else if r_cur < commit_f && r_prev >= commit_f {
                                        let s_p = self.prim_to_slot_round[prev].0;
                                        let new_r = r_prev - commit_f;
                                        let rank = self.prim_slot_rank(s_p);
                                        if new_r * self.n_prim + rank < next_seam.len() {
                                            next_seam[new_r * self.n_prim + rank] ^= true;
                                        }
                                    }
                                }
                                cur = prev;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Advance ring buffer & update seam defects
        let retire = commit_f.min(self.buffer.len());
        for _ in 0..retire {
            self.buffer.pop_front();
            self.soft_buffer.pop_front();
        }
        self.seam_defects = next_seam;

        let latency_us = t0.elapsed().as_secs_f64() * 1e6;
        let per_round_us = latency_us / (retire.max(1) as f64);
        let start_round = self.next_commit_round;
        self.next_commit_round += retire;
        self.rounds_committed += retire as u64;
        self.commits += 1;
        if commit_flip {
            self.total_logical_flips += 1;
        }
        self.commit_latencies_us.push(latency_us);
        self.per_round_latencies_us.push(per_round_us);
        // Keep telemetry history bounded for unbounded-round live streams
        if self.commit_latencies_us.len() > 10_000 {
            self.commit_latencies_us.drain(0..5_000);
            self.per_round_latencies_us.drain(0..5_000);
        }

        // Silence unused field warning if inspected externally
        let _ = &self.det_to_slot_round;

        CommitChunk {
            start_round,
            committed_rounds: retire,
            logical_flip_delta: commit_flip,
            latency_us,
            defects_in_window,
        }
    }

    #[inline]
    fn prim_slot_rank(&self, slot: usize) -> usize {
        for r in 0..self.n_prim {
            if self.prim_to_slot_round[r].0 == slot {
                return r;
            }
        }
        0
    }
}
