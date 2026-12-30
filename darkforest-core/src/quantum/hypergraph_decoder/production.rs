//! High-level fallible production QEC decoder facade and unit tests.

use super::*;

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

    /// Internal helper: decode one shot using the 2-member adaptive cascade (zero duplicate BP).
    #[inline]
    fn decode_max_cascade(
        &self,
        syndrome: &[bool],
        seed: u64,
        bp_ws: &mut BpWorkspace,
        mwpm_ws: &mut MwpmWorkspace,
    ) -> (bool, bool) {
        let base_seed = seed.wrapping_mul(31);
        let (j0, p0) = self.ensemble[0].decode_shot_joint_xz_coset_log_odds(
            syndrome,
            8.0,
            24,
            0.9,
            0.85,
            base_seed,
            bp_ws,
            mwpm_ws,
        );
        let lo0 = 0.5 * p0 + 0.5 * j0;
        let conv = p0.abs() >= 14.5;
        if p0.abs() >= 8.0 {
            return (lo0 > 0.0, conv);
        }
        let (j1, p1) = self.ensemble[1].decode_shot_joint_xz_coset_log_odds(
            syndrome,
            8.0,
            24,
            0.9,
            0.85,
            base_seed.wrapping_add(1),
            bp_ws,
            mwpm_ws,
        );
        ((lo0 + 0.5 * p1 + 0.5 * j1) > 0.0, conv)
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
                self.decode_max_cascade(syndrome, seed, bp_ws, mwpm_ws).0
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
                    self.decode_max_cascade(syn_buf, seed, bp_ws, mwpm_ws).0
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
                    let (pred, conv) = self.decode_max_cascade(syn_buf, s as u64, bp_ws, mwpm_ws);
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
