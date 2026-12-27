//! **Production Circuit-Level Stim Detector Error Model (DEM) Compiler**
//!
//! Compiles arbitrary Clifford Stim circuits (`circuit_ideal.stim` or noisy Stim circuits
//! with embedded `DEPOLARIZE1/2`, `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `PAULI_CHANNEL_1`) into
//! their **exact circuit-level Joint X+Z Detector Error Model (DEM)** via backward Pauli
//! sensitivity propagation (zero external dependencies).
//!
//! Features:
//! - Recursive `REPEAT N { ... }` block unrolling (arbitrary nesting)
//! - Running `SHIFT_COORDS(...)` coordinate accumulation
//! - Full Clifford gate set: `I, X, Y, Z, H, H_XY, H_YZ, S, S_DAG, SQRT_X, SQRT_X_DAG,
//!   SQRT_Y, SQRT_Y_DAG, CZ, CX/CNOT, CY, SWAP, ISWAP, SQRT_XX, SQRT_ZZ`
//! - Full reset & measurement set: `R/RZ, RX, RY, M/MZ, MX, MY, MR/MRZ, MRX, MRY, MXX, MZZ, MPAD`
//! - Embedded Stim noise channels (`DEPOLARIZE1`, `DEPOLARIZE2`, `X_ERROR`, `Y_ERROR`,
//!   `Z_ERROR`, `PAULI_CHANNEL_1`) OR gate-timing models (`CircuitNoiseParams::si1000` /
//!   `willow_prior`)
//! - Fallible `anyhow::Result` APIs, safe geometry inference, and JSON serialization.

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// A compiled error mechanism (edge or hyperedge) in the circuit-level Joint X+Z DEM.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CircuitHyperEdge {
    /// Sorted detector indices (`0..num_detectors`) flipped by this mechanism.
    pub detectors: Vec<usize>,
    /// True iff this error mechanism flips `OBSERVABLE_INCLUDE(0)`.
    pub flips_logical: bool,
    /// Bitmask of logical observables (`0..64`) flipped by this mechanism.
    #[serde(default)]
    pub obs_mask: u64,
    /// Circuit-level prior probability `p in (0, 0.5)`.
    pub prior_prob: f64,
    /// Spatial-temporal equivalence class ID for pooling interior rounds `1..R-1`.
    pub equiv_id: usize,
    /// True if this mechanism is purely in the primary sector (all detectors are primary).
    pub is_primary_only: bool,
    /// True if this mechanism is purely in the dual sector (all detectors are dual).
    pub is_dual_only: bool,
    /// True if this mechanism participates in Joint X+Z BP / BP-EM calibration only
    /// (never projected as a 1-hop boundary edge in single-sector matching graphs).
    #[serde(default)]
    pub bp_only: bool,
}

/// Circuit-level gate-timing noise parameters for compiling a Stim DEM.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CircuitNoiseParams {
    pub p_cz: f64,
    pub p_1q: f64,
    pub p_meas: f64,
    pub p_reset: f64,
    pub p_res_idle: f64,
    pub p_gate_idle: f64,
    pub p_leak_skip2: f64,
    pub p_leak_extra: f64,
}

impl CircuitNoiseParams {
    /// Standard Google SI1000 noise model parameterized by `base_p`.
    pub fn si1000(base_p: f64) -> Self {
        Self {
            p_cz: base_p,
            p_1q: base_p * 0.1,
            p_meas: base_p * 5.0,
            p_reset: base_p * 2.0,
            p_res_idle: base_p * 2.0,
            p_gate_idle: base_p * 0.1,
            p_leak_skip2: 5e-4,
            p_leak_extra: 0.0,
        }
    }

    /// Willow superconducting hardware gate-timing prior (low readout/reset error,
    /// higher CZ + resonator-idle decoherence matching Willow Nature 2024 physics).
    pub fn willow_prior(base_p: f64) -> Self {
        Self {
            p_cz: base_p * 1.4,
            p_1q: base_p * 0.2,
            p_meas: base_p * 1.8,
            p_reset: base_p * 0.8,
            p_res_idle: base_p * 3.5,
            p_gate_idle: base_p * 0.2,
            p_leak_skip2: 8e-4,
            p_leak_extra: 0.0,
        }
    }
}

/// Complete compiled circuit-level DEM for any rotated surface code (`d = 3, 5, 7, ...`)
/// or general Clifford stabilizer circuit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledCircuitDem {
    pub distance: usize,
    pub n_prim: usize,
    pub rounds: usize,
    pub num_detectors: usize,
    pub bytes_per_shot: usize,
    /// True if detector `d` belongs to the primary sector (same `(x, y)` as Round 0).
    pub is_primary_det: Vec<bool>,
    /// Canonical `(x, y, r)` coordinate for every detector `0..num_detectors`.
    pub det_coords: Vec<(i32, i32, i32)>,
    /// All compiled circuit-level hyperedges (deduplicated & XOR-combined).
    pub hyperedges: Vec<CircuitHyperEdge>,
    /// Number of unique spatial-temporal equivalence classes.
    pub num_equiv_classes: usize,
    /// Number of logical observables tracked (`OBSERVABLE_INCLUDE(0..num_observables)`).
    #[serde(default = "default_num_observables")]
    pub num_observables: usize,
}

fn default_num_observables() -> usize {
    1
}

impl CompiledCircuitDem {
    /// Fast Rayon-parallel generative sampler directly from any calibrated DEM
    /// (zero real hardware labels required!).
    ///
    /// Returns `(syndromes, obs0_flips)` for `n_shots` independent shots drawn from `probs`.
    pub fn sample_synthetic_shots(
        &self,
        probs: &[f64],
        n_shots: usize,
        seed: u64,
    ) -> (Vec<Vec<bool>>, Vec<bool>) {
        let nd = self.num_detectors;
        let p_vec: Vec<f64> = if probs.len() == self.hyperedges.len() {
            probs.to_vec()
        } else {
            self.hyperedges.iter().map(|e| e.prior_prob).collect()
        };
        let thresholds: Vec<u64> = p_vec
            .iter()
            .map(|&p| (p.clamp(0.0, 0.499) * (u64::MAX as f64)) as u64)
            .collect();

        let pairs: Vec<(Vec<bool>, bool)> = (0..n_shots)
            .into_par_iter()
            .map(|s| {
                // Hash (seed, shot_index) with full SplitMix64 so every shot uses a completely
                // independent PRNG stream (no cross-shot diagonal correlation!).
                let mut h = seed
                    ^ (s as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                    ^ 0xBF58_476D_1CE4_E5B9;
                h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                h ^= h >> 31;
                let mut state = h;
                let mut syn = vec![false; nd];
                let mut obs = false;
                for (v, &thresh) in thresholds.iter().enumerate() {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    if z < thresh {
                        let he = &self.hyperedges[v];
                        obs ^= he.flips_logical;
                        for &d in &he.detectors {
                            syn[d] ^= true;
                        }
                    }
                }
                (syn, obs)
            })
            .collect();

        let mut syns = Vec::with_capacity(n_shots);
        let mut obs_vec = Vec::with_capacity(n_shots);
        for (syn, o) in pairs {
            syns.push(syn);
            obs_vec.push(o);
        }
        (syns, obs_vec)
    }

    /// Save this compiled DEM to a JSON file.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_string(self).context("failed to serialize CompiledCircuitDem")?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("failed to create directory {}", parent.display()))?;
            }
        }
        fs::write(path, json)
            .with_context(|| format!("failed to write DEM JSON to {}", path.display()))?;
        Ok(())
    }

    /// Load a compiled DEM from a JSON file.
    pub fn load_json(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read DEM JSON from {}", path.display()))?;
        let dem: Self =
            serde_json::from_str(&raw).context("failed to deserialize CompiledCircuitDem")?;
        Ok(dem)
    }
}

/// Sparse sensitivity set: sorted list of detector indices plus 64-bit observable mask.
#[derive(Clone, Debug, Default)]
struct SensSet {
    dets: Vec<usize>,
    obs_mask: u64,
}

impl SensSet {
    #[inline]
    fn is_empty(&self) -> bool {
        self.dets.is_empty() && self.obs_mask == 0
    }

    #[inline]
    fn clear(&mut self) {
        self.dets.clear();
        self.obs_mask = 0;
    }

    /// Symmetric difference `self ^= other` (both sorted).
    fn xor_assign(&mut self, other: &SensSet) {
        self.obs_mask ^= other.obs_mask;
        if other.dets.is_empty() {
            return;
        }
        if self.dets.is_empty() {
            self.dets.extend_from_slice(&other.dets);
            return;
        }
        let mut out = Vec::with_capacity(self.dets.len() + other.dets.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.dets.len() && j < other.dets.len() {
            let a = self.dets[i];
            let b = other.dets[j];
            if a < b {
                out.push(a);
                i += 1;
            } else if b < a {
                out.push(b);
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
        out.extend_from_slice(&self.dets[i..]);
        out.extend_from_slice(&other.dets[j..]);
        self.dets = out;
    }

    fn xor_new(&self, other: &SensSet) -> SensSet {
        let mut res = self.clone();
        res.xor_assign(other);
        res
    }
}

#[derive(Clone, Copy, Debug)]
enum ResetBasis {
    Z,
    X,
    Y,
}

#[derive(Clone, Copy, Debug)]
enum MeasBasis {
    Z,
    X,
    Y,
}

#[derive(Clone, Debug)]
enum StimOp {
    // 1-qubit Cliffords
    Pauli(Vec<usize>), // I, X, Y, Z
    H(Vec<usize>),
    Hxy(Vec<usize>),
    Hyz(Vec<usize>),
    S(Vec<usize>),
    SqrtX(Vec<usize>),
    SqrtY(Vec<usize>),
    // 2-qubit Cliffords
    CZ(Vec<(usize, usize)>),
    CX(Vec<(usize, usize)>),
    CY(Vec<(usize, usize)>),
    Swap(Vec<(usize, usize)>),
    ISwap(Vec<(usize, usize)>),
    SqrtXX(Vec<(usize, usize)>),
    SqrtZZ(Vec<(usize, usize)>),
    // Resets & measurements
    R(Vec<usize>, ResetBasis),
    M(Vec<usize>, usize, MeasBasis),
    Mxx(Vec<(usize, usize)>, usize),
    Mzz(Vec<(usize, usize)>, usize),
    /// Multi-qubit Pauli product measurements `MPP X0*Z1*...` (each inner Vec is one product).
    Mpp(Vec<Vec<(char, usize)>>, usize),
    // Embedded noise instructions (used when `params` is None)
    Depolarize1(f64, Vec<usize>),
    Depolarize2(f64, Vec<(usize, usize)>),
    XError(f64, Vec<usize>),
    YError(f64, Vec<usize>),
    ZError(f64, Vec<usize>),
    PauliChannel1(f64, f64, f64, Vec<usize>),
}

/// Unroll `REPEAT N { ... }` blocks recursively into flat Stim lines.
fn unroll_stim_lines(text: &str) -> Result<Vec<String>> {
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::with_capacity(raw_lines.len());
    let mut i = 0usize;
    unroll_slice(&raw_lines, &mut i, false, &mut out)?;
    Ok(out)
}

fn unroll_slice(
    lines: &[&str],
    idx: &mut usize,
    expect_close: bool,
    out: &mut Vec<String>,
) -> Result<()> {
    while *idx < lines.len() {
        let raw = lines[*idx];
        *idx += 1;
        // Strip inline comments
        let line = match raw.find('#') {
            Some(pos) => raw[..pos].trim(),
            None => raw.trim(),
        };
        if line.is_empty() {
            continue;
        }
        if line == "}" {
            if expect_close {
                return Ok(());
            }
            bail!("unexpected closing '}}' outside REPEAT block");
        }
        if let Some(rest) = line.strip_prefix("REPEAT") {
            let rest = rest.trim();
            // Accept `REPEAT N {` or `REPEAT N{`
            let (count_str, after) = match rest.find('{') {
                Some(pos) => (rest[..pos].trim(), rest[pos + 1..].trim()),
                None => bail!("expected '{{' after REPEAT count in line: '{line}'"),
            };
            let count: usize = count_str
                .parse()
                .with_context(|| format!("invalid REPEAT count '{count_str}'"))?;
            if count > 1_000_000 {
                bail!("REPEAT count {count} exceeds safety limit 1_000_000");
            }
            let mut body: Vec<String> = Vec::new();
            if !after.is_empty() {
                if let Some(inner) = after.strip_suffix('}') {
                    let inner_t = inner.trim();
                    if !inner_t.is_empty() {
                        body.push(inner_t.to_string());
                    }
                } else {
                    body.push(after.to_string());
                    unroll_slice(lines, idx, true, &mut body)?;
                }
            } else {
                unroll_slice(lines, idx, true, &mut body)?;
            }
            for _ in 0..count {
                out.extend(body.iter().cloned());
            }
            continue;
        }
        out.push(line.to_string());
    }
    if expect_close {
        bail!("unclosed REPEAT block: missing '}}'");
    }
    Ok(())
}

fn parse_paren_args(line: &str) -> Result<Vec<f64>> {
    let l = match line.find('(') {
        Some(v) => v,
        None => return Ok(Vec::new()),
    };
    let r = line
        .find(')')
        .ok_or_else(|| anyhow!("missing closing ')' in line: '{line}'"))?;
    if r < l {
        bail!("malformed parentheses in line: '{line}'");
    }
    let mut vals = Vec::new();
    let inner = line[l + 1..r].trim();
    if inner.is_empty() {
        return Ok(vals);
    }
    for tok in inner.split(',') {
        let t = tok.trim();
        let v: f64 = t
            .parse()
            .with_context(|| format!("invalid numeric argument '{t}' in '{line}'"))?;
        vals.push(v);
    }
    Ok(vals)
}

fn parse_rec_args(line: &str) -> Result<Vec<i32>> {
    let mut recs = Vec::new();
    for tok in line.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("rec[") {
            let num_str = rest
                .strip_suffix(']')
                .ok_or_else(|| anyhow!("malformed measurement record token '{tok}'"))?;
            let v: i32 = num_str
                .parse()
                .with_context(|| format!("invalid rec index '{num_str}' in '{line}'"))?;
            if v >= 0 {
                bail!("Stim rec index must be negative, got rec[{v}] in '{line}'");
            }
            recs.push(v);
        }
    }
    Ok(recs)
}

/// Extract token list after instruction header (skipping optional `(args)`).
fn tokens_after_header(line: &str) -> &str {
    if let Some(r_paren) = line.find(')') {
        let head = &line[..r_paren];
        if head.contains('(') {
            return line[r_paren + 1..].trim();
        }
    }
    match line.find(char::is_whitespace) {
        Some(pos) => line[pos..].trim(),
        None => "",
    }
}

/// Parse a quantum qubit token, stripping `!` inversion markers (on measurements)
/// and returning `None` for classical `sweep[k]` or `rec[-k]` controls.
fn parse_qubit_token(tok: &str) -> Result<Option<usize>> {
    if tok.starts_with("sweep[") || tok.starts_with("rec[") {
        return Ok(None);
    }
    let clean = tok.strip_prefix('!').unwrap_or(tok);
    let q: usize = clean
        .parse()
        .with_context(|| format!("invalid qubit index token '{tok}'"))?;
    Ok(Some(q))
}

fn parse_qubit_list(line: &str) -> Result<Vec<usize>> {
    let tail = tokens_after_header(line);
    let mut out = Vec::new();
    for tok in tail.split_whitespace() {
        if let Some(q) = parse_qubit_token(tok)? {
            out.push(q);
        }
    }
    Ok(out)
}

fn parse_qubit_pairs(line: &str) -> Result<Vec<(usize, usize)>> {
    let tail = tokens_after_header(line);
    let toks: Vec<&str> = tail.split_whitespace().collect();
    if toks.len() % 2 != 0 {
        bail!("two-qubit gate requires an even number of targets in '{line}'");
    }
    let mut pairs = Vec::with_capacity(toks.len() / 2);
    for chunk in toks.chunks_exact(2) {
        let a = parse_qubit_token(chunk[0])?;
        let b = parse_qubit_token(chunk[1])?;
        if let (Some(qa), Some(qb)) = (a, b) {
            pairs.push((qa, qb));
        }
    }
    Ok(pairs)
}

#[inline]
fn xor_prob(p1: f64, p2: f64) -> f64 {
    p1 * (1.0 - p2) + p2 * (1.0 - p1)
}

fn emit_dep1(
    x_flips: &[SensSet],
    z_flips: &[SensSet],
    q: usize,
    p: f64,
    add_mech: &mut impl FnMut(&SensSet, f64),
) {
    if p <= 0.0 || (x_flips[q].is_empty() && z_flips[q].is_empty()) {
        return;
    }
    let p3 = p / 3.0;
    let y_f = x_flips[q].xor_new(&z_flips[q]);
    add_mech(&x_flips[q], p3);
    add_mech(&z_flips[q], p3);
    add_mech(&y_f, p3);
}

fn emit_dep2(
    x_flips: &[SensSet],
    z_flips: &[SensSet],
    a: usize,
    b: usize,
    p: f64,
    add_mech: &mut impl FnMut(&SensSet, f64),
) {
    if p <= 0.0 {
        return;
    }
    let p15 = p / 15.0;
    let xa = &x_flips[a];
    let za = &z_flips[a];
    let ya = xa.xor_new(za);
    let xb = &x_flips[b];
    let zb = &z_flips[b];
    let yb = xb.xor_new(zb);

    let pa = [None, Some(xa), Some(&ya), Some(za)];
    let pb = [None, Some(xb), Some(&yb), Some(zb)];
    for ia in 0..4 {
        for ib in 0..4 {
            if ia == 0 && ib == 0 {
                continue;
            }
            match (pa[ia], pb[ib]) {
                (Some(sa), None) => add_mech(sa, p15),
                (None, Some(sb)) => add_mech(sb, p15),
                (Some(sa), Some(sb)) => {
                    let comb = sa.xor_new(sb);
                    add_mech(&comb, p15);
                }
                (None, None) => {}
            }
        }
    }
}

/// Fallibly compile any Stim circuit string into an exact circuit-level Joint X+Z DEM.
///
/// - If `params` is `Some(p)`, applies the circuit-level gate-timing noise model `p`
///   (ignoring embedded Stim noise channels).
/// - If `params` is `None`, compiles the embedded Stim noise channels (`DEPOLARIZE1`,
///   `DEPOLARIZE2`, `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `PAULI_CHANNEL_1`) directly.
pub fn try_compile_dem_from_stim_str(
    text: &str,
    params: Option<CircuitNoiseParams>,
) -> Result<CompiledCircuitDem> {
    let lines = unroll_stim_lines(text)?;
    if lines.is_empty() {
        bail!("Stim circuit is empty");
    }

    let mut max_qubit = 0usize;
    let mut ops: Vec<StimOp> = Vec::new();
    let mut total_meas = 0usize;
    let mut det_coords_raw: Vec<(Vec<f64>, usize)> = Vec::new();
    let mut rec_sens_dets: Vec<Vec<usize>> = Vec::new();
    let mut rec_sens_obs_mask: Vec<u64> = Vec::new();
    let mut max_obs_idx: Option<usize> = None;
    let mut coord_shift: Vec<f64> = Vec::new();
    let mut det_idx = 0usize;

    let touch_q = |q: usize, max_q: &mut usize| {
        if q > *max_q {
            *max_q = q;
        }
    };

    for line in &lines {
        let op_end = line
            .find(|c: char| c.is_whitespace() || c == '(')
            .unwrap_or(line.len());
        let op_name = &line[..op_end];

        match op_name {
            "TICK" | "BARRIER" | "E" | "CORRELATED_ERROR" | "ELSE_CORRELATED_ERROR" => continue,
            "QUBIT_COORDS" => {
                let tail = tokens_after_header(line);
                if let Some(tok) = tail.split_whitespace().next() {
                    if let Some(q) = parse_qubit_token(tok)? {
                        touch_q(q, &mut max_qubit);
                    }
                }
            }
            "SHIFT_COORDS" => {
                let args = parse_paren_args(line)?;
                if args.len() > coord_shift.len() {
                    coord_shift.resize(args.len(), 0.0);
                }
                for (k, v) in args.into_iter().enumerate() {
                    coord_shift[k] += v;
                }
            }
            "DETECTOR" => {
                let mut coords = parse_paren_args(line)?;
                for (k, v) in coords.iter_mut().enumerate() {
                    if let Some(&sh) = coord_shift.get(k) {
                        *v += sh;
                    }
                }
                let recs = parse_rec_args(tokens_after_header(line))?;
                let cur_det = det_idx;
                det_idx += 1;
                det_coords_raw.push((coords, recs.len()));
                for rel in recs {
                    let abs_i = total_meas as i64 + rel as i64;
                    if abs_i < 0 || (abs_i as usize) >= total_meas {
                        bail!(
                            "DETECTOR rec[{rel}] out of bounds (total measurements so far: {total_meas})"
                        );
                    }
                    rec_sens_dets[abs_i as usize].push(cur_det);
                }
            }
            "OBSERVABLE_INCLUDE" => {
                let args = parse_paren_args(line)?;
                let obs_id = args.first().copied().unwrap_or(0.0).round() as usize;
                if obs_id >= 64 {
                    bail!("OBSERVABLE_INCLUDE({obs_id}) exceeds supported 64-observable mask");
                }
                max_obs_idx = Some(max_obs_idx.map_or(obs_id, |m| m.max(obs_id)));
                let bit = 1u64 << obs_id;
                let recs = parse_rec_args(tokens_after_header(line))?;
                for rel in recs {
                    let abs_i = total_meas as i64 + rel as i64;
                    if abs_i < 0 || (abs_i as usize) >= total_meas {
                        bail!(
                            "OBSERVABLE_INCLUDE rec[{rel}] out of bounds (total measurements so far: {total_meas})"
                        );
                    }
                    rec_sens_obs_mask[abs_i as usize] ^= bit;
                }
            }
            "I" | "X" | "Y" | "Z" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::Pauli(targets));
            }
            "H" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::H(targets));
            }
            "H_XY" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::Hxy(targets));
            }
            "H_YZ" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::Hyz(targets));
            }
            "S" | "S_DAG" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::S(targets));
            }
            "SQRT_X" | "SQRT_X_DAG" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::SqrtX(targets));
            }
            "SQRT_Y" | "SQRT_Y_DAG" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::SqrtY(targets));
            }
            "CZ" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::CZ(pairs));
            }
            "CX" | "CNOT" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                if !pairs.is_empty() {
                    ops.push(StimOp::CX(pairs));
                }
            }
            "CY" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::CY(pairs));
            }
            "SWAP" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::Swap(pairs));
            }
            "ISWAP" | "ISWAP_DAG" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::ISwap(pairs));
            }
            "SQRT_XX" | "SQRT_XX_DAG" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::SqrtXX(pairs));
            }
            "SQRT_ZZ" | "SQRT_ZZ_DAG" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::SqrtZZ(pairs));
            }
            "R" | "RZ" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::R(targets, ResetBasis::Z));
            }
            "RX" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::R(targets, ResetBasis::X));
            }
            "RY" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::R(targets, ResetBasis::Y));
            }
            "M" | "MZ" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += targets.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::M(targets, start, MeasBasis::Z));
            }
            "MX" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += targets.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::M(targets, start, MeasBasis::X));
            }
            "MY" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += targets.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::M(targets, start, MeasBasis::Y));
            }
            "MR" | "MRZ" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += targets.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::M(targets.clone(), start, MeasBasis::Z));
                ops.push(StimOp::R(targets, ResetBasis::Z));
            }
            "MRX" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += targets.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::M(targets.clone(), start, MeasBasis::X));
                ops.push(StimOp::R(targets, ResetBasis::X));
            }
            "MRY" => {
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += targets.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::M(targets.clone(), start, MeasBasis::Y));
                ops.push(StimOp::R(targets, ResetBasis::Y));
            }
            "MXX" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += pairs.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::Mxx(pairs, start));
            }
            "MZZ" => {
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                let start = total_meas;
                total_meas += pairs.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::Mzz(pairs, start));
            }
            "MPP" => {
                let tail = tokens_after_header(line);
                let mut products: Vec<Vec<(char, usize)>> = Vec::new();
                for tok in tail.split_whitespace() {
                    let clean_tok = tok.strip_prefix('!').unwrap_or(tok);
                    let mut prod = Vec::new();
                    for factor in clean_tok.split('*') {
                        let f = factor.strip_prefix('!').unwrap_or(factor);
                        if f.len() < 2 {
                            bail!("invalid MPP Pauli term '{factor}' in '{line}'");
                        }
                        let p_char = f.chars().next().unwrap().to_ascii_uppercase();
                        if !matches!(p_char, 'X' | 'Y' | 'Z') {
                            bail!("invalid MPP Pauli basis '{p_char}' in '{line}'");
                        }
                        let q: usize = f[1..]
                            .parse()
                            .with_context(|| format!("invalid MPP qubit '{factor}' in '{line}'"))?;
                        touch_q(q, &mut max_qubit);
                        prod.push((p_char, q));
                    }
                    if !prod.is_empty() {
                        products.push(prod);
                    }
                }
                let start = total_meas;
                total_meas += products.len();
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
                ops.push(StimOp::Mpp(products, start));
            }
            "MPAD" => {
                let count = tokens_after_header(line).split_whitespace().count();
                total_meas += count;
                rec_sens_dets.resize(total_meas, Vec::new());
                rec_sens_obs_mask.resize(total_meas, 0u64);
            }
            "DEPOLARIZE1" => {
                let args = parse_paren_args(line)?;
                let p = *args.first().ok_or_else(|| anyhow!("missing probability for DEPOLARIZE1"))?;
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::Depolarize1(p, targets));
            }
            "DEPOLARIZE2" => {
                let args = parse_paren_args(line)?;
                let p = *args.first().ok_or_else(|| anyhow!("missing probability for DEPOLARIZE2"))?;
                let pairs = parse_qubit_pairs(line)?;
                for &(a, b) in &pairs {
                    touch_q(a, &mut max_qubit);
                    touch_q(b, &mut max_qubit);
                }
                ops.push(StimOp::Depolarize2(p, pairs));
            }
            "X_ERROR" => {
                let args = parse_paren_args(line)?;
                let p = *args.first().ok_or_else(|| anyhow!("missing probability for X_ERROR"))?;
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::XError(p, targets));
            }
            "Y_ERROR" => {
                let args = parse_paren_args(line)?;
                let p = *args.first().ok_or_else(|| anyhow!("missing probability for Y_ERROR"))?;
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::YError(p, targets));
            }
            "Z_ERROR" => {
                let args = parse_paren_args(line)?;
                let p = *args.first().ok_or_else(|| anyhow!("missing probability for Z_ERROR"))?;
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::ZError(p, targets));
            }
            "PAULI_CHANNEL_1" => {
                let args = parse_paren_args(line)?;
                if args.len() != 3 {
                    bail!("PAULI_CHANNEL_1 requires 3 probabilities (px, py, pz) in '{line}'");
                }
                let targets = parse_qubit_list(line)?;
                for &q in &targets {
                    touch_q(q, &mut max_qubit);
                }
                ops.push(StimOp::PauliChannel1(args[0], args[1], args[2], targets));
            }
            other => {
                bail!("unsupported Stim instruction '{other}' in line: '{line}'");
            }
        }
    }

    if det_idx == 0 {
        bail!("Stim circuit contains zero DETECTOR instructions");
    }

    let num_qubits = max_qubit + 1;
    let num_detectors = det_idx;
    let bytes_per_shot = (num_detectors + 7) / 8;

    // Safe geometry inference (works for rotated surface codes AND arbitrary Clifford circuits!)
    let n_prim_cand = det_coords_raw
        .iter()
        .take_while(|(_, n_recs)| *n_recs == 1)
        .count();
    let is_willow_layout = n_prim_cand > 0
        && num_detectors % (2 * n_prim_cand) == 0
        && {
            let n_data = 2 * n_prim_cand + 1;
            let d = (n_data as f64).sqrt().round() as usize;
            d * d == n_data
        }
        && det_coords_raw
            .first()
            .map(|(c, _)| c.len() >= 3)
            .unwrap_or(false)
        && det_coords_raw[num_detectors - n_prim_cand..]
            .iter()
            .all(|(c, _)| c.len() >= 3);

    let (distance, n_prim, rounds, is_primary_det, det_coords) = if is_willow_layout {
        let n_prim = n_prim_cand;
        let n_data = 2 * n_prim + 1;
        let distance = (n_data as f64).sqrt().round() as usize;
        let rounds = num_detectors / (2 * n_prim);
        let mut prim_xy: HashSet<(i32, i32)> = HashSet::new();
        for i in 0..n_prim {
            let c = &det_coords_raw[i].0;
            prim_xy.insert((c[0].round() as i32, c[1].round() as i32));
        }
        let mut is_prim = vec![false; num_detectors];
        let mut coords_out = vec![(0i32, 0i32, 0i32); num_detectors];
        for i in 0..num_detectors {
            let c = &det_coords_raw[i].0;
            let (x, y, r) = if i >= num_detectors - n_prim && c.len() >= 3 {
                (
                    c[c.len() - 3].round() as i32,
                    c[c.len() - 2].round() as i32,
                    rounds as i32,
                )
            } else {
                (
                    c.first().copied().unwrap_or(i as f64).round() as i32,
                    c.get(1).copied().unwrap_or(0.0).round() as i32,
                    c.get(2).copied().unwrap_or(0.0).round() as i32,
                )
            };
            coords_out[i] = (x, y, r);
            is_prim[i] = prim_xy.contains(&(x, y));
        }
        (distance, n_prim, rounds, is_prim, coords_out)
    } else {
        // General fallback: infer `(x, y, t)` directly from coordinates and classify all
        // detectors as primary unless their `(x, y)` matches a distinct dual sublattice.
        let mut coords_out = vec![(0i32, 0i32, 0i32); num_detectors];
        let mut min_t = i32::MAX;
        let mut max_t = i32::MIN;
        for (i, (c, _)) in det_coords_raw.iter().enumerate() {
            let x = c.first().copied().unwrap_or(i as f64).round() as i32;
            let y = c.get(1).copied().unwrap_or(0.0).round() as i32;
            let t = c.get(2).copied().unwrap_or(0.0).round() as i32;
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            coords_out[i] = (x, y, t);
        }
        let rounds = if min_t <= max_t {
            (max_t - min_t).max(1) as usize
        } else {
            1
        };
        let mut prim_xy: HashSet<(i32, i32)> = HashSet::new();
        for &(x, y, t) in &coords_out {
            if t == min_t {
                prim_xy.insert((x, y));
            }
        }
        let is_prim: Vec<bool> = coords_out
            .iter()
            .map(|&(x, y, _)| prim_xy.is_empty() || prim_xy.contains(&(x, y)))
            .collect();
        let n_prim = if n_prim_cand > 0 {
            n_prim_cand
        } else {
            prim_xy.len().max(1)
        };
        let est_d = ((2 * n_prim + 1) as f64).sqrt().round().max(1.0) as usize;
        (est_d, n_prim, rounds, is_prim, coords_out)
    };

    // Build SensSet for each measurement
    let rec_sens: Vec<SensSet> = (0..total_meas)
        .map(|m| {
            let mut dets = rec_sens_dets[m].clone();
            dets.sort_unstable();
            SensSet {
                dets,
                obs_mask: rec_sens_obs_mask[m],
            }
        })
        .collect();

    // Backward Pauli sensitivity propagation
    let mut x_flips: Vec<SensSet> = vec![SensSet::default(); num_qubits];
    let mut z_flips: Vec<SensSet> = vec![SensSet::default(); num_qubits];
    let mut mech_probs: HashMap<(Vec<usize>, u64), f64> = HashMap::new();

    let mut add_mech = |sens: &SensSet, prob: f64| {
        if prob <= 0.0 || sens.dets.is_empty() {
            return;
        }
        let key = (sens.dets.clone(), sens.obs_mask);
        let entry = mech_probs.entry(key).or_insert(0.0);
        *entry = xor_prob(*entry, prob);
    };

    let use_gate_timing = params.is_some();
    let p_cfg = params.unwrap_or(CircuitNoiseParams {
        p_cz: 0.0,
        p_1q: 0.0,
        p_meas: 0.0,
        p_reset: 0.0,
        p_res_idle: 0.0,
        p_gate_idle: 0.0,
        p_leak_skip2: 0.0,
        p_leak_extra: 0.0,
    });

    for op in ops.iter().rev() {
        match op {
            StimOp::M(targets, start, basis) => {
                let mut is_meas_q = vec![false; num_qubits];
                for (offset, &q) in targets.iter().enumerate() {
                    is_meas_q[q] = true;
                    let m_idx = start + offset;
                    if use_gate_timing {
                        add_mech(&rec_sens[m_idx], p_cfg.p_meas);
                    }
                    match basis {
                        MeasBasis::Z => x_flips[q].xor_assign(&rec_sens[m_idx]),
                        MeasBasis::X => z_flips[q].xor_assign(&rec_sens[m_idx]),
                        MeasBasis::Y => {
                            x_flips[q].xor_assign(&rec_sens[m_idx]);
                            z_flips[q].xor_assign(&rec_sens[m_idx]);
                        }
                    }
                }
                if use_gate_timing && *start + targets.len() < total_meas {
                    for q in 0..num_qubits {
                        if !is_meas_q[q] {
                            emit_dep1(&x_flips, &z_flips, q, p_cfg.p_res_idle, &mut add_mech);
                        }
                    }
                }
            }
            StimOp::Mxx(pairs, start) => {
                for (offset, &(a, b)) in pairs.iter().enumerate() {
                    let m_idx = start + offset;
                    if use_gate_timing {
                        add_mech(&rec_sens[m_idx], p_cfg.p_meas);
                    }
                    z_flips[a].xor_assign(&rec_sens[m_idx]);
                    z_flips[b].xor_assign(&rec_sens[m_idx]);
                }
            }
            StimOp::Mzz(pairs, start) => {
                for (offset, &(a, b)) in pairs.iter().enumerate() {
                    let m_idx = start + offset;
                    if use_gate_timing {
                        add_mech(&rec_sens[m_idx], p_cfg.p_meas);
                    }
                    x_flips[a].xor_assign(&rec_sens[m_idx]);
                    x_flips[b].xor_assign(&rec_sens[m_idx]);
                }
            }
            StimOp::Mpp(products, start) => {
                for (offset, prod) in products.iter().enumerate() {
                    let m_idx = start + offset;
                    if use_gate_timing {
                        add_mech(&rec_sens[m_idx], p_cfg.p_meas);
                    }
                    for &(basis, q) in prod {
                        match basis {
                            'X' => z_flips[q].xor_assign(&rec_sens[m_idx]),
                            'Z' => x_flips[q].xor_assign(&rec_sens[m_idx]),
                            'Y' => {
                                x_flips[q].xor_assign(&rec_sens[m_idx]);
                                z_flips[q].xor_assign(&rec_sens[m_idx]);
                            }
                            _ => {}
                        }
                    }
                }
            }
            StimOp::R(targets, basis) => {
                for &q in targets {
                    if use_gate_timing {
                        match basis {
                            ResetBasis::Z => {
                                if !x_flips[q].is_empty() {
                                    add_mech(&x_flips[q], p_cfg.p_reset);
                                }
                            }
                            ResetBasis::X => {
                                if !z_flips[q].is_empty() {
                                    add_mech(&z_flips[q], p_cfg.p_reset);
                                }
                            }
                            ResetBasis::Y => {
                                let y_f = x_flips[q].xor_new(&z_flips[q]);
                                if !y_f.is_empty() {
                                    add_mech(&y_f, p_cfg.p_reset);
                                }
                            }
                        }
                    }
                    x_flips[q].clear();
                    z_flips[q].clear();
                }
            }
            StimOp::Pauli(targets) => {
                if use_gate_timing {
                    for &q in targets {
                        emit_dep1(&x_flips, &z_flips, q, p_cfg.p_1q, &mut add_mech);
                    }
                }
            }
            StimOp::H(targets) | StimOp::SqrtY(targets) => {
                for &q in targets {
                    if use_gate_timing {
                        emit_dep1(&x_flips, &z_flips, q, p_cfg.p_1q, &mut add_mech);
                    }
                    std::mem::swap(&mut x_flips[q], &mut z_flips[q]);
                }
            }
            StimOp::Hxy(targets) | StimOp::S(targets) => {
                for &q in targets {
                    if use_gate_timing {
                        emit_dep1(&x_flips, &z_flips, q, p_cfg.p_1q, &mut add_mech);
                    }
                    let zq = z_flips[q].clone();
                    x_flips[q].xor_assign(&zq);
                }
            }
            StimOp::Hyz(targets) | StimOp::SqrtX(targets) => {
                for &q in targets {
                    if use_gate_timing {
                        emit_dep1(&x_flips, &z_flips, q, p_cfg.p_1q, &mut add_mech);
                    }
                    let xq = x_flips[q].clone();
                    z_flips[q].xor_assign(&xq);
                }
            }
            StimOp::CZ(pairs) => {
                let mut touched = vec![false; num_qubits];
                for &(a, b) in pairs {
                    touched[a] = true;
                    touched[b] = true;
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    let za = z_flips[a].clone();
                    let zb = z_flips[b].clone();
                    x_flips[a].xor_assign(&zb);
                    x_flips[b].xor_assign(&za);
                }
                if use_gate_timing {
                    for q in 0..num_qubits {
                        if !touched[q] {
                            emit_dep1(&x_flips, &z_flips, q, p_cfg.p_gate_idle, &mut add_mech);
                        }
                    }
                }
            }
            StimOp::CX(pairs) => {
                let mut touched = vec![false; num_qubits];
                for &(a, b) in pairs {
                    touched[a] = true;
                    touched[b] = true;
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    let xb = x_flips[b].clone();
                    let za = z_flips[a].clone();
                    x_flips[a].xor_assign(&xb);
                    z_flips[b].xor_assign(&za);
                }
                if use_gate_timing {
                    for q in 0..num_qubits {
                        if !touched[q] {
                            emit_dep1(&x_flips, &z_flips, q, p_cfg.p_gate_idle, &mut add_mech);
                        }
                    }
                }
            }
            StimOp::CY(pairs) => {
                let mut touched = vec![false; num_qubits];
                for &(a, b) in pairs {
                    touched[a] = true;
                    touched[b] = true;
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    let za = z_flips[a].clone();
                    let xb = x_flips[b].clone();
                    let zb = z_flips[b].clone();
                    x_flips[a].xor_assign(&xb);
                    x_flips[a].xor_assign(&zb);
                    x_flips[b].xor_assign(&za);
                    z_flips[b].xor_assign(&za);
                }
                if use_gate_timing {
                    for q in 0..num_qubits {
                        if !touched[q] {
                            emit_dep1(&x_flips, &z_flips, q, p_cfg.p_gate_idle, &mut add_mech);
                        }
                    }
                }
            }
            StimOp::Swap(pairs) => {
                for &(a, b) in pairs {
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    x_flips.swap(a, b);
                    z_flips.swap(a, b);
                }
            }
            StimOp::ISwap(pairs) => {
                for &(a, b) in pairs {
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    x_flips.swap(a, b);
                    z_flips.swap(a, b);
                    let za = z_flips[a].clone();
                    let zb = z_flips[b].clone();
                    x_flips[a].xor_assign(&za);
                    x_flips[a].xor_assign(&zb);
                    x_flips[b].xor_assign(&za);
                    x_flips[b].xor_assign(&zb);
                }
            }
            StimOp::SqrtXX(pairs) => {
                for &(a, b) in pairs {
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    let xa = x_flips[a].clone();
                    let xb = x_flips[b].clone();
                    z_flips[a].xor_assign(&xa);
                    z_flips[a].xor_assign(&xb);
                    z_flips[b].xor_assign(&xa);
                    z_flips[b].xor_assign(&xb);
                }
            }
            StimOp::SqrtZZ(pairs) => {
                for &(a, b) in pairs {
                    if use_gate_timing {
                        emit_dep2(&x_flips, &z_flips, a, b, p_cfg.p_cz, &mut add_mech);
                    }
                    let za = z_flips[a].clone();
                    let zb = z_flips[b].clone();
                    x_flips[a].xor_assign(&za);
                    x_flips[a].xor_assign(&zb);
                    x_flips[b].xor_assign(&za);
                    x_flips[b].xor_assign(&zb);
                }
            }
            StimOp::Depolarize1(p, targets) => {
                if !use_gate_timing {
                    for &q in targets {
                        emit_dep1(&x_flips, &z_flips, q, *p, &mut add_mech);
                    }
                }
            }
            StimOp::Depolarize2(p, pairs) => {
                if !use_gate_timing {
                    for &(a, b) in pairs {
                        emit_dep2(&x_flips, &z_flips, a, b, *p, &mut add_mech);
                    }
                }
            }
            StimOp::XError(p, targets) => {
                if !use_gate_timing {
                    for &q in targets {
                        add_mech(&x_flips[q], *p);
                    }
                }
            }
            StimOp::YError(p, targets) => {
                if !use_gate_timing {
                    for &q in targets {
                        let y_f = x_flips[q].xor_new(&z_flips[q]);
                        add_mech(&y_f, *p);
                    }
                }
            }
            StimOp::ZError(p, targets) => {
                if !use_gate_timing {
                    for &q in targets {
                        add_mech(&z_flips[q], *p);
                    }
                }
            }
            StimOp::PauliChannel1(px, py, pz, targets) => {
                if !use_gate_timing {
                    for &q in targets {
                        if *px > 0.0 {
                            add_mech(&x_flips[q], *px);
                        }
                        if *py > 0.0 {
                            let y_f = x_flips[q].xor_new(&z_flips[q]);
                            add_mech(&y_f, *py);
                        }
                        if *pz > 0.0 {
                            add_mech(&z_flips[q], *pz);
                        }
                    }
                }
            }
        }
    }

    // Initial state-prep reset error at t = 0
    if use_gate_timing {
        for q in 0..num_qubits {
            if !x_flips[q].is_empty() {
                add_mech(&x_flips[q], p_cfg.p_reset);
            }
        }
    }

    // Optional 2-round skip-time leakage edges `(s, r) <-> (s, r + 2)` and missing
    // real-hardware cross-sector / diagonal correlations (cross-sector flagged `bp_only`).
    let mut bp_only_keys: HashSet<Vec<usize>> = HashSet::new();
    if p_cfg.p_leak_skip2 > 0.0 || p_cfg.p_leak_extra > 0.0 {
        let mut by_xyr: HashMap<(i32, i32, i32), usize> = HashMap::new();
        for (d, &(x, y, r)) in det_coords.iter().enumerate() {
            by_xyr.insert((x, y, r), d);
        }
        for (d, &(x, y, r)) in det_coords.iter().enumerate() {
            if p_cfg.p_leak_skip2 > 0.0 {
                if let Some(&d2) = by_xyr.get(&(x, y, r + 2)) {
                    let pair = vec![d.min(d2), d.max(d2)];
                    mech_probs.entry((pair, 0u64)).or_insert(p_cfg.p_leak_skip2);
                }
            }
            if p_cfg.p_leak_extra > 0.0 {
                // Cross-sector `(+1, -1, ±1)` hardware leakage/crosstalk -> BP-ONLY!
                for &(dx, dy) in &[(-1, -1), (1, -1)] {
                    if let Some(&dn) = by_xyr.get(&(x + dx, y + dy, r + 1)) {
                        if is_primary_det[d] != is_primary_det[dn] {
                            let pair = vec![d.min(dn), d.max(dn)];
                            if !mech_probs.contains_key(&(pair.clone(), 0u64))
                                && !mech_probs.contains_key(&(pair.clone(), 1u64))
                            {
                                mech_probs.insert((pair.clone(), 0u64), p_cfg.p_leak_extra);
                                bp_only_keys.insert(pair);
                            }
                        }
                    }
                }
                // Same-sector `(+1, -2, 0)` and `(+1, 0, ±2)` diagonal leakage edges
                for &(dx, dy) in &[(0, -2), (2, 0), (-2, 0)] {
                    if let Some(&dn) = by_xyr.get(&(x + dx, y + dy, r + 1)) {
                        if is_primary_det[d] == is_primary_det[dn] {
                            let pair = vec![d.min(dn), d.max(dn)];
                            mech_probs
                                .entry((pair, 0u64))
                                .or_insert(p_cfg.p_leak_extra * 0.5);
                        }
                    }
                }
            }
        }
    }

    // Assign spatial-temporal equivalence classes (`equiv_id`) for interior pooling
    let mut equiv_map: HashMap<(u8, Vec<(i32, i32, i32)>), usize> = HashMap::new();
    let mut hyperedges: Vec<CircuitHyperEdge> = Vec::with_capacity(mech_probs.len());

    let mut sorted_mechs: Vec<((Vec<usize>, u64), f64)> = mech_probs.into_iter().collect();
    sorted_mechs.sort_by(|a, b| a.0.cmp(&b.0));

    let min_t = det_coords.iter().map(|c| c.2).min().unwrap_or(0);
    let max_t = det_coords.iter().map(|c| c.2).max().unwrap_or(0);

    for ((dets, obs_mask), prior_prob) in sorted_mechs {
        if prior_prob < 1e-9 {
            continue;
        }
        let mut t_min = i32::MAX;
        let mut t_max = i32::MIN;
        for &d in &dets {
            let t = det_coords[d].2;
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
        let boundary_tag: u8 = if t_min == min_t {
            1
        } else if t_max == max_t {
            2
        } else {
            0
        };
        let mut rel_coords: Vec<(i32, i32, i32)> = dets
            .iter()
            .map(|&d| {
                let (x, y, t) = det_coords[d];
                (x, y, t - t_min)
            })
            .collect();
        rel_coords.sort_unstable();
        let next_id = equiv_map.len();
        let equiv_id = *equiv_map
            .entry((boundary_tag, rel_coords))
            .or_insert(next_id);

        let is_primary_only = dets.iter().all(|&d| is_primary_det[d]);
        let is_dual_only = dets.iter().all(|&d| !is_primary_det[d]);
        let bp_only = bp_only_keys.contains(&dets);

        hyperedges.push(CircuitHyperEdge {
            detectors: dets,
            flips_logical: (obs_mask & 1) != 0,
            obs_mask,
            prior_prob: prior_prob.clamp(1e-7, 0.45),
            equiv_id,
            is_primary_only,
            is_dual_only,
            bp_only,
        });
    }

    let num_observables = max_obs_idx.map_or(1, |m| m + 1);
    Ok(CompiledCircuitDem {
        distance,
        n_prim,
        rounds,
        num_detectors,
        bytes_per_shot,
        is_primary_det,
        det_coords,
        hyperedges,
        num_equiv_classes: equiv_map.len(),
        num_observables,
    })
}

/// Generate a standard noiseless+MPP rotated surface code Stim circuit (`d = 3, 5, 7, 9, 11, ...`)
/// with embedded depolarizing & readout noise for arbitrary-distance scaling benchmarks.
pub fn generate_rotated_surface_code_stim(distance: usize, rounds: usize, base_p: f64) -> String {
    assert!(distance >= 3 && distance % 2 == 1, "distance must be odd >= 3");
    let d = distance as i32;
    let mut s = String::new();

    // Data qubits at odd (x, y) in {1, 3, ..., 2d-1}
    let mut data_q: HashMap<(i32, i32), usize> = HashMap::new();
    let mut q_id = 0usize;
    for r in 0..d {
        for c in 0..d {
            let x = 2 * c + 1;
            let y = 2 * r + 1;
            s.push_str(&format!("QUBIT_COORDS({x}, {y}) {q_id}\n"));
            data_q.insert((x, y), q_id);
            q_id += 1;
        }
    }
    let n_data = q_id;

    // Stabilizer plaquettes (X primary + Z dual) on even (x, y) lattice
    let mut z_stabs: Vec<(i32, i32, Vec<usize>)> = Vec::new();
    let mut x_stabs: Vec<(i32, i32, Vec<usize>)> = Vec::new();
    for ry in 0..=d {
        for cx in 0..=d {
            let sx = 2 * cx;
            let sy = 2 * ry;
            let is_z = ((rx_parity(cx, ry)) & 1) == 0;
            let mut qubits = Vec::new();
            for &(dx, dy) in &[(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                if let Some(&dq) = data_q.get(&(sx + dx, sy + dy)) {
                    qubits.push(dq);
                }
            }
            if qubits.len() < 2 {
                continue;
            }
            // Rotated surface code boundary pruning: weight-2 only on matching boundaries
            if qubits.len() == 2 {
                if is_z && (cx == 0 || cx == d) {
                    continue;
                }
                if !is_z && (ry == 0 || ry == d) {
                    continue;
                }
            }
            if is_z {
                z_stabs.push((sx, sy, qubits));
            } else {
                x_stabs.push((sx, sy, qubits));
            }
        }
    }

    // Reset all data qubits in |0> (Z-memory experiment)
    s.push_str("R");
    for q in 0..n_data {
        s.push_str(&format!(" {q}"));
    }
    s.push('\n');

    let emit_mpp_layer = |buf: &mut String, stabs: &[(i32, i32, Vec<usize>)], basis: char| {
        buf.push_str("MPP");
        for (_, _, qs) in stabs {
            buf.push(' ');
            for (k, &q) in qs.iter().enumerate() {
                if k > 0 {
                    buf.push('*');
                }
                buf.push(basis);
                buf.push_str(&q.to_string());
            }
        }
        buf.push('\n');
    };

    // Round 0: Z stabilizers only (deterministic in |0>^n)
    emit_mpp_layer(&mut s, &z_stabs, 'Z');
    emit_mpp_layer(&mut s, &x_stabs, 'X');
    let nz = z_stabs.len();
    let nx = x_stabs.len();
    let n_tot = nz + nx;
    for (i, &(sx, sy, _)) in z_stabs.iter().enumerate() {
        let rel = -(n_tot as i32) + i as i32;
        s.push_str(&format!("DETECTOR({sx}, {sy}, 0) rec[{rel}]\n"));
    }

    // Interior rounds 1..rounds
    for r in 1..rounds {
        s.push_str(&format!("DEPOLARIZE1({:.6})", base_p));
        for q in 0..n_data {
            s.push_str(&format!(" {q}"));
        }
        s.push('\n');
        emit_mpp_layer(&mut s, &z_stabs, 'Z');
        emit_mpp_layer(&mut s, &x_stabs, 'X');
        for (i, &(sx, sy, _)) in z_stabs.iter().enumerate() {
            let cur = -(n_tot as i32) + i as i32;
            let prev = cur - n_tot as i32;
            s.push_str(&format!("DETECTOR({sx}, {sy}, {r}) rec[{cur}] rec[{prev}]\n"));
        }
        for (i, &(sx, sy, _)) in x_stabs.iter().enumerate() {
            let cur = -(nx as i32) + i as i32;
            let prev = cur - n_tot as i32;
            s.push_str(&format!("DETECTOR({sx}, {sy}, {r}) rec[{cur}] rec[{prev}]\n"));
        }
    }

    // Final data measurement in Z basis
    s.push_str(&format!("DEPOLARIZE1({:.6})", base_p));
    for q in 0..n_data {
        s.push_str(&format!(" {q}"));
    }
    s.push('\n');
    s.push_str("M");
    for q in 0..n_data {
        s.push_str(&format!(" {q}"));
    }
    s.push('\n');
    for (i, &(sx, sy, ref qs)) in z_stabs.iter().enumerate() {
        s.push_str(&format!("DETECTOR({sx}, {sy}, {rounds})"));
        for &dq in qs {
            let rel = -(n_data as i32) + dq as i32;
            s.push_str(&format!(" rec[{rel}]"));
        }
        let prev = -(n_data as i32) - (n_tot as i32) + i as i32;
        s.push_str(&format!(" rec[{prev}]\n"));
    }
    // Logical Z observable = left column (c == 0)
    s.push_str("OBSERVABLE_INCLUDE(0)");
    for row in 0..d {
        let dq = data_q[&(1, 2 * row + 1)];
        let rel = -(n_data as i32) + dq as i32;
        s.push_str(&format!(" rec[{rel}]"));
    }
    s.push('\n');
    s
}

#[inline]
fn rx_parity(cx: i32, ry: i32) -> i32 {
    cx + ry
}

/// Fallibly compile a Stim circuit file into an exact circuit-level Joint X+Z DEM.
pub fn try_compile_dem_from_stim_file(
    stim_path: &Path,
    params: Option<CircuitNoiseParams>,
) -> Result<CompiledCircuitDem> {
    let text = fs::read_to_string(stim_path)
        .with_context(|| format!("failed to read Stim circuit {}", stim_path.display()))?;
    try_compile_dem_from_stim_str(&text, params)
}

/// Backwards-compatible wrapper compiling any `circuit_ideal.stim` with Google SI1000 timing.
pub fn compile_si1000_dem_from_stim(
    stim_path: &Path,
    base_p: f64,
    include_leakage_skip2: bool,
) -> CompiledCircuitDem {
    let mut params = CircuitNoiseParams::si1000(base_p);
    if !include_leakage_skip2 {
        params.p_leak_skip2 = 0.0;
    }
    compile_dem_from_stim_with_params(stim_path, params)
}

/// Backwards-compatible wrapper compiling any `circuit_ideal.stim` with explicit parameters.
pub fn compile_dem_from_stim_with_params(
    stim_path: &Path,
    params: CircuitNoiseParams,
) -> CompiledCircuitDem {
    try_compile_dem_from_stim_file(stim_path, Some(params))
        .expect("failed to compile Stim circuit DEM")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compile_willow_d3_dem() {
        let p = Path::new("../data/google_willow_d3/circuit_ideal.stim");
        if !p.exists() {
            return;
        }
        let dem = compile_si1000_dem_from_stim(p, 0.003, true);
        assert_eq!(dem.distance, 3);
        assert_eq!(dem.n_prim, 4);
        assert_eq!(dem.rounds, 30);
        assert_eq!(dem.num_detectors, 240);
        assert!(dem.hyperedges.len() > 500);
        assert!(dem.hyperedges.iter().any(|e| e.detectors.len() == 1));
        assert!(dem.hyperedges.iter().any(|e| e.detectors.len() == 2));
        assert!(dem.hyperedges.iter().any(|e| e.detectors.len() >= 3));
        assert!(dem.hyperedges.iter().any(|e| e.flips_logical));
    }

    #[test]
    fn test_compile_repeat_shift_cx_embedded_noise() {
        let stim = r#"
QUBIT_COORDS(0, 0) 0
QUBIT_COORDS(1, 0) 1
QUBIT_COORDS(2, 0) 2
R 0 1 2
REPEAT 3 {
    SHIFT_COORDS(0, 0, 1)
    CNOT 0 1
    CNOT 2 1
    DEPOLARIZE2(0.01) 0 1
    DEPOLARIZE2(0.01) 2 1
    X_ERROR(0.02) 1
    MR 1
    DETECTOR(1, 0, 0) rec[-1]
}
M 0 2
DETECTOR(1, 0, 1) rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
"#;
        let dem = try_compile_dem_from_stim_str(stim, None).expect("compile failed");
        assert_eq!(dem.num_detectors, 4);
        assert!(dem.hyperedges.len() >= 4);
        assert!(dem.hyperedges.iter().any(|e| e.flips_logical));
    }
}
