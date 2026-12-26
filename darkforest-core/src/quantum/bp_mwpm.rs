//! Joint X+Z Factor-Graph Damped Min-Sum Belief Propagation + MWPM (`BpMwpmDecoder`).
//!
//! Operates on an arbitrary parity-check hypergraph `H` (including degree-1/2
//! space-like & time-like edges AND degree-3/4 Pauli-Y cross-sector hyperedges):
//!
//! 1. **Damped Normalized Min-Sum BP**:
//!    Runs iterative message passing between detector check nodes (`0..num_detectors`)
//!    and error-mechanism variable nodes (`0..num_vars`), automatically resolving
//!    ambiguities between dual-sector measurement errors and Pauli-Y data-qubit
//!    hyperedges across all rounds simultaneously.
//! 2. **Fast Exact Convergence Check**:
//!    If the hard-decision vector `e_hat[v] = (posterior_llr[v] < 0)` satisfies
//!    every detector check (`H * e_hat == syndrome`), BP has found a valid
//!    hypergraph decoding directly — returning `xor_{v: e_hat[v]=1} flips_logical[v]`
//!    without even invoking MWPM!
//! 3. **BP-Guided Posterior MWPM Fallback**:
//!    When BP does not converge on a shot, its posterior marginal log-likelihoods
//!    `posterior_llr[v]` (combining pure-primary edges and their coupled Pauli-Y
//!    hyperedges) reweight the primary-sector 3D MWPM decoder!

/// A single error mechanism (variable node) in the joint X+Z factor graph.
#[derive(Debug, Clone)]
pub struct HyperEdge {
    /// Detector indices (`0..num_detectors`) flipped by this error mechanism.
    pub detectors: Vec<usize>,
    /// True if this error mechanism flips the primary logical observable.
    pub flips_logical: bool,
    /// Prior error probability `p in (0, 0.5)`.
    pub prob: f32,
    /// Optional primary-sector edge projection `(u_prim, v_prim)` (where
    /// `v_prim == usize::MAX` for boundary) used to project BP posteriors onto
    /// the primary MWPM graph when BP does not converge.
    pub prim_edge: Option<(usize, usize)>,
}

/// Reusable zero-churn **Joint Factor-Graph Damped Min-Sum Belief Propagation** engine.
pub struct JointHypergraphBp {
    pub num_detectors: usize,
    pub edges: Vec<HyperEdge>,
    /// For each detector `c`, list of `(var_idx, slot_in_var)` incident to `c`.
    check_adj: Vec<Vec<(usize, usize)>>,
    /// For each variable `v`, list of `(check_idx, slot_in_check)` incident to `v`.
    var_adj: Vec<Vec<(usize, usize)>>,
    /// Prior log-likelihood ratios `llr_prior[v] = ln((1 - p_v) / p_v)`.
    prior_llr: Vec<f32>,
    /// Damping factor `gamma in (0, 1]` and min-sum scaling `alpha in (0, 1]`.
    pub damping: f32,
    pub scale: f32,
    pub max_iters: usize,
    // Pre-allocated message buffers:
    // `v2c[v][slot]` = message from variable `v` to its `slot`-th check
    // `c2v[c][slot]` = message from check `c` to its `slot`-th variable
    v2c: Vec<Vec<f32>>,
    c2v: Vec<Vec<f32>>,
    post_llr: Vec<f32>,
}

impl JointHypergraphBp {
    pub fn new(
        num_detectors: usize,
        edges: Vec<HyperEdge>,
        damping: f32,
        scale: f32,
        max_iters: usize,
    ) -> Self {
        let num_vars = edges.len();
        let mut check_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_detectors];
        let mut var_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_vars];
        let mut prior_llr = Vec::with_capacity(num_vars);

        for (v, e) in edges.iter().enumerate() {
            let p = e.prob.clamp(1e-5, 0.49);
            prior_llr.push(((1.0 - p) / p).ln());
            for (v_slot, &c) in e.detectors.iter().enumerate() {
                let c_slot = check_adj[c].len();
                check_adj[c].push((v, v_slot));
                var_adj[v].push((c, c_slot));
            }
        }

        let v2c = var_adj.iter().map(|adj| vec![0.0f32; adj.len()]).collect();
        let c2v = check_adj.iter().map(|adj| vec![0.0f32; adj.len()]).collect();
        let post_llr = vec![0.0f32; num_vars];

        Self {
            num_detectors,
            edges,
            check_adj,
            var_adj,
            prior_llr,
            damping,
            scale,
            max_iters,
            v2c,
            c2v,
            post_llr,
        }
    }

    /// Update prior probabilities `probs[0..num_vars]` online without reallocating.
    pub fn update_priors(&mut self, probs: &[f32]) {
        for (v, &p_raw) in probs.iter().enumerate() {
            let p = p_raw.clamp(1e-5, 0.49);
            self.edges[v].prob = p;
            self.prior_llr[v] = ((1.0 - p) / p).ln();
        }
    }

    /// Run Damped Normalized Min-Sum BP on a syndrome vector `syndrome[0..num_detectors]`.
    ///
    /// Returns `(converged, logical_flip, &posterior_llrs)`:
    /// - If `converged == true`, `logical_flip` is the exact parity of a valid
    ///   syndrome-satisfying hypergraph solution `H * e_hat == syndrome`.
    /// - Otherwise, `posterior_llrs` holds the marginal log-likelihood ratio for
    ///   every variable node to guide posterior MWPM fallback.
    pub fn run_bp(&mut self, syndrome: &[bool]) -> (bool, bool, &[f32]) {
        let num_vars = self.edges.len();
        let num_checks = self.num_detectors;

        // Initialize v2c messages to prior LLRs and c2v to 0
        for v in 0..num_vars {
            let llr = self.prior_llr[v];
            for m in &mut self.v2c[v] {
                *m = llr;
            }
            self.post_llr[v] = llr;
        }
        for c in 0..num_checks {
            for m in &mut self.c2v[c] {
                *m = 0.0;
            }
        }

        let damp = self.damping;
        let one_m_damp = 1.0 - damp;
        let scale = self.scale;

        for _iter in 0..self.max_iters {
            // Serial (Gauss-Seidel / Layered) Damped Normalized Min-Sum BP:
            // Updating `post_llr` and `v2c` immediately after each check `c`
            // breaks the 4-cycle oscillations that plague parallel flooding BP
            // on surface codes!
            for c in 0..num_checks {
                let adj = &self.check_adj[c];
                let deg = adj.len();
                if deg == 0 {
                    continue;
                }
                let syn_sign: f32 = if syndrome[c] { -1.0 } else { 1.0 };

                let mut total_sign = syn_sign;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut argmin1 = 0usize;

                for (slot, &(v, v_slot)) in adj.iter().enumerate() {
                    let msg = self.v2c[v][v_slot];
                    if msg < 0.0 {
                        total_sign = -total_sign;
                    }
                    let am = msg.abs();
                    if am < min1 {
                        min2 = min1;
                        min1 = am;
                        argmin1 = slot;
                    } else if am < min2 {
                        min2 = am;
                    }
                }

                for (slot, &(v, v_slot)) in adj.iter().enumerate() {
                    let msg = self.v2c[v][v_slot];
                    let s = if msg < 0.0 { -total_sign } else { total_sign };
                    let mag = if slot == argmin1 { min2 } else { min1 };
                    let old_c2v = self.c2v[c][slot];
                    let raw_new = (s * scale * mag).clamp(-15.0, 15.0);
                    let new_c2v = damp * raw_new + one_m_damp * old_c2v;
                    self.c2v[c][slot] = new_c2v;

                    // Immediate serial update to variable `v`'s posterior & outgoing messages
                    let delta = new_c2v - old_c2v;
                    self.post_llr[v] = (self.post_llr[v] + delta).clamp(-20.0, 20.0);
                    let post_v = self.post_llr[v];
                    let v_adj = &self.var_adj[v];
                    for (oslot, &(oc, oc_slot)) in v_adj.iter().enumerate() {
                        if oslot != v_slot {
                            self.v2c[v][oslot] = (post_v - self.c2v[oc][oc_slot]).clamp(-15.0, 15.0);
                        }
                    }
                }
            }

            // Check if hard decisions satisfy ALL checks `H * e_hat == syndrome`
            let mut all_sat = true;
            for c in 0..num_checks {
                let mut parity = false;
                for &(v, _) in &self.check_adj[c] {
                    if self.post_llr[v] < 0.0 {
                        parity = !parity;
                    }
                }
                if parity != syndrome[c] {
                    all_sat = false;
                    break;
                }
            }

            if all_sat {
                let mut flip = false;
                for v in 0..num_vars {
                    if self.post_llr[v] < 0.0 && self.edges[v].flips_logical {
                        flip = !flip;
                    }
                }
                return (true, flip, &self.post_llr);
            }
        }

        (false, false, &self.post_llr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_bp_resolves_degree3_pauli_y_hyperedge() {
        // 3 detectors: P0 (0), D0 (1), D2 (2).
        // Pure-X edge {P0} (p=0.01, flips_L=true), pure-Z edge {D0, D2} (p=0.01),
        // and degree-3 Pauli-Y hyperedge {P0, D0, D2} (p=0.01, flips_L=true).
        // When syndrome = [true, true, true], BP must fire the single Y-hyperedge!
        let edges = vec![
            HyperEdge {
                detectors: vec![0],
                flips_logical: true,
                prob: 0.01,
                prim_edge: Some((0, usize::MAX)),
            },
            HyperEdge {
                detectors: vec![1, 2],
                flips_logical: false,
                prob: 0.01,
                prim_edge: None,
            },
            HyperEdge {
                detectors: vec![0, 1, 2],
                flips_logical: true,
                prob: 0.01,
                prim_edge: Some((0, usize::MAX)),
            },
        ];
        let mut bp = JointHypergraphBp::new(3, edges, 0.7, 0.85, 20);
        let (conv, flip, post) = bp.run_bp(&[true, true, true]);
        assert!(conv, "BP should converge on degree-3 Pauli-Y hyperedge");
        assert!(flip, "Pauli-Y hyperedge should flip logical observable");
        assert!(post[2] < 0.0, "variable 2 (Y-hyperedge) should be selected");
    }
}
