//! High-performance, O(1)-graph-size Adjoint Lindblad Solver.
//!
//! Instead of unrolling thousands of autograd nodes for long open-quantum-system
//! trajectories, `lindblad_evolve_adjoint` executes the forward RK4 integration
//! in a tight `f64` complex matrix kernel (storing only the small `d × d` density
//! matrix checkpoints `ρ_n`) and computes exact reverse-mode gradients in the
//! backward pass via the Heisenberg-picture adjoint Lindbladian `L†(Λ)`:
//!
//! `L†(Λ) = +i [H, Λ] + Σ_k γ_k (L_k† Λ L_k - 0.5 {L_k† L_k, Λ})`
//!
//! The result is exposed as a standard `ComplexValue` node in Dark Forest's
//! autograd graph, seamlessly composable with `softplus`, `SingleQubitReadoutModel`,
//! `shot_nll_loss`, `expectation_mse_loss`, and `AdamW`.

use crate::autograd::grad_fn::GradFn;
use crate::autograd::tape::is_grad_enabled;
use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};
use std::sync::Arc;

/// Compact `f64` complex square matrix `d × d` for fast, allocation-light
/// forward and adjoint Lindblad kernels.
#[derive(Clone)]
struct CMat {
    d: usize,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl CMat {
    fn zeros(d: usize) -> Self {
        Self {
            d,
            re: vec![0.0; d * d],
            im: vec![0.0; d * d],
        }
    }

    fn from_complex_value(cv: &ComplexValue) -> Result<Self> {
        let shape = cv.shape();
        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(anyhow!(
                "lindblad_evolve_adjoint requires square 2D matrices, got {:?}",
                shape
            ));
        }
        let d = shape[0];
        let re = cv.re_vec().into_iter().map(|x| x as f64).collect();
        let im = cv.im_vec().into_iter().map(|x| x as f64).collect();
        Ok(Self { d, re, im })
    }

    fn from_real_f32(data: &[f32], d: usize) -> Self {
        Self {
            d,
            re: data.iter().map(|&x| x as f64).collect(),
            im: vec![0.0; d * d],
        }
    }

    fn from_imag_f32(data: &[f32], d: usize) -> Self {
        Self {
            d,
            re: vec![0.0; d * d],
            im: data.iter().map(|&x| x as f64).collect(),
        }
    }

    fn to_re_f32(&self) -> Vec<f32> {
        self.re.iter().map(|&x| x as f32).collect()
    }

    fn to_im_f32(&self) -> Vec<f32> {
        self.im.iter().map(|&x| x as f32).collect()
    }

    fn dagger(&self) -> Self {
        let d = self.d;
        let mut out = Self::zeros(d);
        for i in 0..d {
            for j in 0..d {
                out.re[j * d + i] = self.re[i * d + j];
                out.im[j * d + i] = -self.im[i * d + j];
            }
        }
        out
    }

    fn matmul(&self, other: &Self) -> Self {
        let d = self.d;
        let mut out = Self::zeros(d);
        for i in 0..d {
            let row_i = i * d;
            for k in 0..d {
                let ar = self.re[row_i + k];
                let ai = self.im[row_i + k];
                if ar == 0.0 && ai == 0.0 {
                    continue;
                }
                let row_k = k * d;
                for j in 0..d {
                    let br = other.re[row_k + j];
                    let bi = other.im[row_k + j];
                    out.re[row_i + j] += ar * br - ai * bi;
                    out.im[row_i + j] += ar * bi + ai * br;
                }
            }
        }
        out
    }

    fn add_scaled(&self, other: &Self, scale: f64) -> Self {
        let mut out = self.clone();
        for idx in 0..out.re.len() {
            out.re[idx] += scale * other.re[idx];
            out.im[idx] += scale * other.im[idx];
        }
        out
    }

    fn add_inplace(&mut self, other: &Self) {
        for idx in 0..self.re.len() {
            self.re[idx] += other.re[idx];
            self.im[idx] += other.im[idx];
        }
    }

    fn scale(&self, s: f64) -> Self {
        Self {
            d: self.d,
            re: self.re.iter().map(|&v| v * s).collect(),
            im: self.im.iter().map(|&v| v * s).collect(),
        }
    }

    /// Real Frobenius / Hilbert-Schmidt inner product:
    /// `<A, B>_R = Re(Tr(A† B)) = Σ (A_re B_re + A_im B_im)`.
    fn real_inner(&self, other: &Self) -> f64 {
        let mut acc = 0.0;
        for idx in 0..self.re.len() {
            acc += self.re[idx] * other.re[idx] + self.im[idx] * other.im[idx];
        }
        acc
    }

    /// `-i [A, B] = -i (AB - BA)`.
    fn neg_i_commutator(a: &Self, b: &Self) -> Self {
        let ab = a.matmul(b);
        let ba = b.matmul(a);
        let d = a.d;
        let mut out = Self::zeros(d);
        for idx in 0..(d * d) {
            let cr = ab.re[idx] - ba.re[idx];
            let ci = ab.im[idx] - ba.im[idx];
            // -i * (cr + i ci) = ci - i cr
            out.re[idx] = ci;
            out.im[idx] = -cr;
        }
        out
    }

    /// `+i [A, B] = i (AB - BA)`.
    fn pos_i_commutator(a: &Self, b: &Self) -> Self {
        let ab = a.matmul(b);
        let ba = b.matmul(a);
        let d = a.d;
        let mut out = Self::zeros(d);
        for idx in 0..(d * d) {
            let cr = ab.re[idx] - ba.re[idx];
            let ci = ab.im[idx] - ba.im[idx];
            // +i * (cr + i ci) = -ci + i cr
            out.re[idx] = -ci;
            out.im[idx] = cr;
        }
        out
    }

    /// Dissipator `D_L(ρ) = L ρ L† - 0.5 {L† L, ρ}`.
    fn dissipator(l: &Self, l_dag: &Self, l_dag_l: &Self, rho: &Self) -> Self {
        let jump = l.matmul(rho).matmul(l_dag);
        let a1 = l_dag_l.matmul(rho);
        let a2 = rho.matmul(l_dag_l);
        let d = rho.d;
        let mut out = Self::zeros(d);
        for idx in 0..(d * d) {
            out.re[idx] = jump.re[idx] - 0.5 * (a1.re[idx] + a2.re[idx]);
            out.im[idx] = jump.im[idx] - 0.5 * (a1.im[idx] + a2.im[idx]);
        }
        out
    }

    /// Adjoint dissipator `D_L†(Λ) = L† Λ L - 0.5 {L† L, Λ}`.
    fn adjoint_dissipator(l: &Self, l_dag: &Self, l_dag_l: &Self, lambda: &Self) -> Self {
        let jump = l_dag.matmul(lambda).matmul(l);
        let a1 = l_dag_l.matmul(lambda);
        let a2 = lambda.matmul(l_dag_l);
        let d = lambda.d;
        let mut out = Self::zeros(d);
        for idx in 0..(d * d) {
            out.re[idx] = jump.re[idx] - 0.5 * (a1.re[idx] + a2.re[idx]);
            out.im[idx] = jump.im[idx] - 0.5 * (a1.im[idx] + a2.im[idx]);
        }
        out
    }
}

struct AdjointContext {
    d: usize,
    dt: f64,
    steps: usize,
    /// Full assembled Hamiltonian `H = Σ θ_m P_m`
    h_mat: CMat,
    /// Individual Hamiltonian basis operators `P_m`
    h_ops: Vec<CMat>,
    /// Precomputed jump operators `(γ_k, L_k, L_k†, L_k† L_k)`
    channels: Vec<(f64, CMat, CMat, CMat)>,
    /// Forward RK4 state checkpoints `[ρ_0, ρ_1, ..., ρ_{steps-1}]`
    checkpoints: Vec<CMat>,
}

impl AdjointContext {
    fn rhs(&self, rho: &CMat) -> CMat {
        let mut drho = CMat::neg_i_commutator(&self.h_mat, rho);
        for (gamma, l, l_dag, l_dag_l) in &self.channels {
            let diss = CMat::dissipator(l, l_dag, l_dag_l, rho);
            for idx in 0..drho.re.len() {
                drho.re[idx] += gamma * diss.re[idx];
                drho.im[idx] += gamma * diss.im[idx];
            }
        }
        drho
    }

    fn adjoint_rhs(&self, lambda: &CMat) -> CMat {
        let mut dlam = CMat::pos_i_commutator(&self.h_mat, lambda);
        for (gamma, l, l_dag, l_dag_l) in &self.channels {
            let diss = CMat::adjoint_dissipator(l, l_dag, l_dag_l, lambda);
            for idx in 0..dlam.re.len() {
                dlam.re[idx] += gamma * diss.re[idx];
                dlam.im[idx] += gamma * diss.im[idx];
            }
        }
        dlam
    }

    /// Accumulate parameter gradients `<g_stage, ∂L(x)/∂θ_m>` and `<g_stage, ∂L(x)/∂γ_k>`
    /// and return `L†(g_stage)` for a single RK4 stage.
    fn stage_pullback(
        &self,
        g_stage: &CMat,
        x_stage: &CMat,
        grad_thetas: &mut [f64],
        grad_gammas: &mut [f64],
    ) -> CMat {
        for (m, p_m) in self.h_ops.iter().enumerate() {
            let dp = CMat::neg_i_commutator(p_m, x_stage);
            grad_thetas[m] += g_stage.real_inner(&dp);
        }
        for (k, (_, l, l_dag, l_dag_l)) in self.channels.iter().enumerate() {
            let dd = CMat::dissipator(l, l_dag, l_dag_l, x_stage);
            grad_gammas[k] += g_stage.real_inner(&dd);
        }
        self.adjoint_rhs(g_stage)
    }

    /// Exact discrete-RK4 reverse-mode adjoint sweep from `t = T` back to `t = 0`.
    fn backward_sweep(&self, mut g_rho: CMat) -> Vec<Tensor> {
        let mut grad_thetas = vec![0.0f64; self.h_ops.len()];
        let mut grad_gammas = vec![0.0f64; self.channels.len()];
        let dt = self.dt;

        for step in (0..self.steps).rev() {
            let rho_n = &self.checkpoints[step];

            // Recompute the 4 RK4 stages from checkpoint ρ_n
            let k1 = self.rhs(rho_n);
            let x2 = rho_n.add_scaled(&k1, 0.5 * dt);
            let k2 = self.rhs(&x2);
            let x3 = rho_n.add_scaled(&k2, 0.5 * dt);
            let k3 = self.rhs(&x3);
            let x4 = rho_n.add_scaled(&k3, dt);

            // Reverse-mode pullback through ρ_{n+1} = ρ_n + (dt/6)(k1 + 2k2 + 2k3 + k4)
            let g_k4 = g_rho.scale(dt / 6.0);
            let g_x4 = self.stage_pullback(&g_k4, &x4, &mut grad_thetas, &mut grad_gammas);

            let g_k3 = g_rho.scale(dt / 3.0).add_scaled(&g_x4, dt);
            let g_x3 = self.stage_pullback(&g_k3, &x3, &mut grad_thetas, &mut grad_gammas);

            let g_k2 = g_rho.scale(dt / 3.0).add_scaled(&g_x3, 0.5 * dt);
            let g_x2 = self.stage_pullback(&g_k2, &x2, &mut grad_thetas, &mut grad_gammas);

            let g_k1 = g_rho.scale(dt / 6.0).add_scaled(&g_x2, 0.5 * dt);
            let g_x1 = self.stage_pullback(&g_k1, rho_n, &mut grad_thetas, &mut grad_gammas);

            g_rho.add_inplace(&g_x1);
            g_rho.add_inplace(&g_x2);
            g_rho.add_inplace(&g_x3);
            g_rho.add_inplace(&g_x4);
        }

        // Pack gradients in exact input order: [rho0.re, rho0.im, θ_0.., γ_0..]
        let mut out = Vec::with_capacity(2 + grad_thetas.len() + grad_gammas.len());
        out.push(Tensor::from_vec(g_rho.to_re_f32(), vec![self.d, self.d]).unwrap());
        out.push(Tensor::from_vec(g_rho.to_im_f32(), vec![self.d, self.d]).unwrap());
        for gt in grad_thetas {
            out.push(Tensor::from_vec(vec![gt as f32], vec![1]).unwrap());
        }
        for gg in grad_gammas {
            out.push(Tensor::from_vec(vec![gg as f32], vec![1]).unwrap());
        }
        out
    }
}

struct LindbladAdjointGradFn {
    ctx: Arc<AdjointContext>,
    is_imag_output: bool,
    n_inputs: usize,
}

impl GradFn for LindbladAdjointGradFn {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let g_data = grad_output.to_vec();
        let g_rho = if self.is_imag_output {
            CMat::from_imag_f32(&g_data, self.ctx.d)
        } else {
            CMat::from_real_f32(&g_data, self.ctx.d)
        };
        self.ctx.backward_sweep(g_rho)
    }

    fn required_inputs(&self) -> Vec<usize> {
        (0..self.n_inputs).collect()
    }
}

/// Evolve `rho0` for `steps` RK4 steps of size `dt` under:
///
/// - Hamiltonian `H = Σ_m θ_m P_m` (`hamiltonian_terms`)
/// - Lindblad dissipators `Σ_k γ_k (L_k ρ L_k† - 0.5 {L_k† L_k, ρ})` (`channels`)
///
/// Uses an O(1)-graph-size `f64` forward/adjoint kernel that attaches only 2 nodes
/// (`rho_T.re`, `rho_T.im`) to the autograd tape regardless of `steps`, while
/// computing exact discrete-RK4 gradients with respect to `rho0`, all `θ_m`,
/// and all `γ_k`.
pub fn lindblad_evolve_adjoint(
    rho0: &ComplexValue,
    hamiltonian_terms: &[(Value, ComplexValue)],
    channels: &[(Value, ComplexValue)],
    dt: f32,
    steps: usize,
) -> Result<ComplexValue> {
    let rho0_mat = CMat::from_complex_value(rho0)?;
    let d = rho0_mat.d;

    let mut h_mat = CMat::zeros(d);
    let mut h_ops = Vec::with_capacity(hamiltonian_terms.len());
    for (theta_val, op) in hamiltonian_terms {
        let theta = theta_val.tensor().get(0) as f64;
        let op_mat = CMat::from_complex_value(op)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "Hamiltonian operator dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        h_mat = h_mat.add_scaled(&op_mat, theta);
        h_ops.push(op_mat);
    }

    let mut chan_mats = Vec::with_capacity(channels.len());
    for (gamma_val, jump) in channels {
        let gamma = gamma_val.tensor().get(0) as f64;
        let l = CMat::from_complex_value(jump)?;
        if l.d != d {
            return Err(anyhow!(
                "Jump operator dim {} does not match rho0 dim {}",
                l.d,
                d
            ));
        }
        let l_dag = l.dagger();
        let l_dag_l = l_dag.matmul(&l);
        chan_mats.push((gamma, l, l_dag, l_dag_l));
    }

    let mut ctx = AdjointContext {
        d,
        dt: dt as f64,
        steps,
        h_mat,
        h_ops,
        channels: chan_mats,
        checkpoints: Vec::with_capacity(steps),
    };

    let mut rho = rho0_mat;
    let dt64 = dt as f64;
    for _ in 0..steps {
        ctx.checkpoints.push(rho.clone());
        let k1 = ctx.rhs(&rho);
        let k2 = ctx.rhs(&rho.add_scaled(&k1, 0.5 * dt64));
        let k3 = ctx.rhs(&rho.add_scaled(&k2, 0.5 * dt64));
        let k4 = ctx.rhs(&rho.add_scaled(&k3, dt64));

        for idx in 0..(d * d) {
            rho.re[idx] +=
                (dt64 / 6.0) * (k1.re[idx] + 2.0 * k2.re[idx] + 2.0 * k3.re[idx] + k4.re[idx]);
            rho.im[idx] +=
                (dt64 / 6.0) * (k1.im[idx] + 2.0 * k2.im[idx] + 2.0 * k3.im[idx] + k4.im[idx]);
        }
    }

    let out_re_t = Tensor::from_vec(rho.to_re_f32(), vec![d, d])?;
    let out_im_t = Tensor::from_vec(rho.to_im_f32(), vec![d, d])?;

    if !is_grad_enabled() {
        return ComplexValue::new(Value::leaf(out_re_t), Value::leaf(out_im_t));
    }

    let mut inputs = Vec::with_capacity(2 + hamiltonian_terms.len() + channels.len());
    inputs.push(rho0.re.clone());
    inputs.push(rho0.im.clone());
    for (theta_val, _) in hamiltonian_terms {
        inputs.push(theta_val.clone());
    }
    for (gamma_val, _) in channels {
        inputs.push(gamma_val.clone());
    }
    let n_inputs = inputs.len();

    let ctx_arc = Arc::new(ctx);
    let re_val = Value::from_op(
        out_re_t,
        Box::new(LindbladAdjointGradFn {
            ctx: Arc::clone(&ctx_arc),
            is_imag_output: false,
            n_inputs,
        }),
        inputs.clone(),
    );
    let im_val = Value::from_op(
        out_im_t,
        Box::new(LindbladAdjointGradFn {
            ctx: ctx_arc,
            is_imag_output: true,
            n_inputs,
        }),
        inputs,
    );

    ComplexValue::new(re_val, im_val)
}

// ---------------------------------------------------------------------------
// Time-Dependent Driven Adjoint Solver (for Noisy & Non-Markovian GRAPE)
// ---------------------------------------------------------------------------

use crate::quantum::pulse::ControlPulse;

struct DrivenAdjointContext {
    d: usize,
    sub_dt: f64,
    slices: usize,
    substeps: usize,
    /// Per-slice assembled Hamiltonian `H(slice) = H_drift + Σ_c u_c[slice] C_c`
    h_slices: Vec<CMat>,
    /// Static drift Hamiltonian basis operators `P_m`
    drift_ops: Vec<CMat>,
    /// Control Hamiltonian operators `C_c`
    ctrl_ops: Vec<CMat>,
    /// Precomputed jump operators `(γ_k, L_k, L_k†, L_k† L_k)`
    channels: Vec<(f64, CMat, CMat, CMat)>,
    /// Forward RK4 state checkpoints (length `slices * substeps`)
    checkpoints: Vec<CMat>,
}

impl DrivenAdjointContext {
    fn rhs_with_h(&self, h_mat: &CMat, rho: &CMat) -> CMat {
        let mut drho = CMat::neg_i_commutator(h_mat, rho);
        for (gamma, l, l_dag, l_dag_l) in &self.channels {
            let diss = CMat::dissipator(l, l_dag, l_dag_l, rho);
            for idx in 0..drho.re.len() {
                drho.re[idx] += gamma * diss.re[idx];
                drho.im[idx] += gamma * diss.im[idx];
            }
        }
        drho
    }

    fn adjoint_rhs_with_h(&self, h_mat: &CMat, lambda: &CMat) -> CMat {
        let mut dlam = CMat::pos_i_commutator(h_mat, lambda);
        for (gamma, l, l_dag, l_dag_l) in &self.channels {
            let diss = CMat::adjoint_dissipator(l, l_dag, l_dag_l, lambda);
            for idx in 0..dlam.re.len() {
                dlam.re[idx] += gamma * diss.re[idx];
                dlam.im[idx] += gamma * diss.im[idx];
            }
        }
        dlam
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_pullback(
        &self,
        h_mat: &CMat,
        slice: usize,
        g_stage: &CMat,
        x_stage: &CMat,
        grad_drift: &mut [f64],
        grad_ctrls: &mut [Vec<f64>],
        grad_gammas: &mut [f64],
    ) -> CMat {
        for (m, p_m) in self.drift_ops.iter().enumerate() {
            let dp = CMat::neg_i_commutator(p_m, x_stage);
            grad_drift[m] += g_stage.real_inner(&dp);
        }
        for (c, c_op) in self.ctrl_ops.iter().enumerate() {
            let dc = CMat::neg_i_commutator(c_op, x_stage);
            grad_ctrls[c][slice] += g_stage.real_inner(&dc);
        }
        for (k, (_, l, l_dag, l_dag_l)) in self.channels.iter().enumerate() {
            let dd = CMat::dissipator(l, l_dag, l_dag_l, x_stage);
            grad_gammas[k] += g_stage.real_inner(&dd);
        }
        self.adjoint_rhs_with_h(h_mat, g_stage)
    }

    fn backward_sweep(&self, mut g_rho: CMat) -> Vec<Tensor> {
        let mut grad_drift = vec![0.0f64; self.drift_ops.len()];
        let mut grad_ctrls: Vec<Vec<f64>> = self
            .ctrl_ops
            .iter()
            .map(|_| vec![0.0f64; self.slices])
            .collect();
        let mut grad_gammas = vec![0.0f64; self.channels.len()];
        let dt = self.sub_dt;

        for slice in (0..self.slices).rev() {
            let h_mat = &self.h_slices[slice];
            for sub in (0..self.substeps).rev() {
                let ckpt_idx = slice * self.substeps + sub;
                let rho_n = &self.checkpoints[ckpt_idx];

                let k1 = self.rhs_with_h(h_mat, rho_n);
                let x2 = rho_n.add_scaled(&k1, 0.5 * dt);
                let k2 = self.rhs_with_h(h_mat, &x2);
                let x3 = rho_n.add_scaled(&k2, 0.5 * dt);
                let k3 = self.rhs_with_h(h_mat, &x3);
                let x4 = rho_n.add_scaled(&k3, dt);

                let g_k4 = g_rho.scale(dt / 6.0);
                let g_x4 = self.stage_pullback(
                    h_mat,
                    slice,
                    &g_k4,
                    &x4,
                    &mut grad_drift,
                    &mut grad_ctrls,
                    &mut grad_gammas,
                );

                let g_k3 = g_rho.scale(dt / 3.0).add_scaled(&g_x4, dt);
                let g_x3 = self.stage_pullback(
                    h_mat,
                    slice,
                    &g_k3,
                    &x3,
                    &mut grad_drift,
                    &mut grad_ctrls,
                    &mut grad_gammas,
                );

                let g_k2 = g_rho.scale(dt / 3.0).add_scaled(&g_x3, 0.5 * dt);
                let g_x2 = self.stage_pullback(
                    h_mat,
                    slice,
                    &g_k2,
                    &x2,
                    &mut grad_drift,
                    &mut grad_ctrls,
                    &mut grad_gammas,
                );

                let g_k1 = g_rho.scale(dt / 6.0).add_scaled(&g_x2, 0.5 * dt);
                let g_x1 = self.stage_pullback(
                    h_mat,
                    slice,
                    &g_k1,
                    rho_n,
                    &mut grad_drift,
                    &mut grad_ctrls,
                    &mut grad_gammas,
                );

                g_rho.add_inplace(&g_x1);
                g_rho.add_inplace(&g_x2);
                g_rho.add_inplace(&g_x3);
                g_rho.add_inplace(&g_x4);
            }
        }

        // Pack gradients in exact input order:
        // [rho0.re, rho0.im, drift_0.., ctrl_0[0..slices].., ctrl_1[0..slices].., gamma_0..]
        let mut out = Vec::new();
        out.push(Tensor::from_vec(g_rho.to_re_f32(), vec![self.d, self.d]).unwrap());
        out.push(Tensor::from_vec(g_rho.to_im_f32(), vec![self.d, self.d]).unwrap());
        for gd in grad_drift {
            out.push(Tensor::from_vec(vec![gd as f32], vec![1]).unwrap());
        }
        for gc_vec in grad_ctrls {
            for gc in gc_vec {
                out.push(Tensor::from_vec(vec![gc as f32], vec![1]).unwrap());
            }
        }
        for gg in grad_gammas {
            out.push(Tensor::from_vec(vec![gg as f32], vec![1]).unwrap());
        }
        out
    }
}

struct DrivenAdjointGradFn {
    ctx: Arc<DrivenAdjointContext>,
    is_imag_output: bool,
    n_inputs: usize,
}

impl GradFn for DrivenAdjointGradFn {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let g_data = grad_output.to_vec();
        let g_rho = if self.is_imag_output {
            CMat::from_imag_f32(&g_data, self.ctx.d)
        } else {
            CMat::from_real_f32(&g_data, self.ctx.d)
        };
        self.ctx.backward_sweep(g_rho)
    }

    fn required_inputs(&self) -> Vec<usize> {
        (0..self.n_inputs).collect()
    }
}

/// O(1)-graph-size `f64` Adjoint Solver for time-dependent driven Lindblad
/// evolution:
///
/// `H(t_s) = Σ_m θ_m P_m + Σ_c u_c[s] C_c`
///
/// Enables fast, exact-gradient **Noisy & Non-Markovian GRAPE** pulse synthesis
/// directly inside enlarged System ⊗ Hidden-Bath Hilbert spaces.
pub fn lindblad_evolve_driven_adjoint(
    rho0: &ComplexValue,
    drift_terms: &[(Value, ComplexValue)],
    controls: &[ControlPulse],
    channels: &[(Value, ComplexValue)],
    dt: f32,
    slices: usize,
    substeps_per_slice: usize,
) -> Result<ComplexValue> {
    let rho0_mat = CMat::from_complex_value(rho0)?;
    let d = rho0_mat.d;
    let substeps = substeps_per_slice.max(1);
    let sub_dt = (dt as f64) / (substeps as f64);

    let mut h_drift = CMat::zeros(d);
    let mut drift_ops = Vec::with_capacity(drift_terms.len());
    for (theta_val, op) in drift_terms {
        let theta = theta_val.tensor().get(0) as f64;
        let op_mat = CMat::from_complex_value(op)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "drift operator dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        h_drift = h_drift.add_scaled(&op_mat, theta);
        drift_ops.push(op_mat);
    }

    let mut ctrl_ops = Vec::with_capacity(controls.len());
    let mut ctrl_vals: Vec<Vec<f64>> = Vec::with_capacity(controls.len());
    for ctrl in controls {
        if ctrl.amplitudes.len() < slices {
            return Err(anyhow!(
                "control pulse length {} < slices {}",
                ctrl.amplitudes.len(),
                slices
            ));
        }
        let op_mat = CMat::from_complex_value(&ctrl.operator)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "control operator dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        ctrl_ops.push(op_mat);
        ctrl_vals.push(
            ctrl.amplitudes[..slices]
                .iter()
                .map(|v| v.tensor().get(0) as f64)
                .collect(),
        );
    }

    let mut h_slices = Vec::with_capacity(slices);
    for s in 0..slices {
        let mut h_s = h_drift.clone();
        for (c, c_op) in ctrl_ops.iter().enumerate() {
            h_s = h_s.add_scaled(c_op, ctrl_vals[c][s]);
        }
        h_slices.push(h_s);
    }

    let mut chan_mats = Vec::with_capacity(channels.len());
    for (gamma_val, jump) in channels {
        let gamma = gamma_val.tensor().get(0) as f64;
        let l = CMat::from_complex_value(jump)?;
        if l.d != d {
            return Err(anyhow!(
                "jump operator dim {} does not match rho0 dim {}",
                l.d,
                d
            ));
        }
        let l_dag = l.dagger();
        let l_dag_l = l_dag.matmul(&l);
        chan_mats.push((gamma, l, l_dag, l_dag_l));
    }

    let mut ctx = DrivenAdjointContext {
        d,
        sub_dt,
        slices,
        substeps,
        h_slices,
        drift_ops,
        ctrl_ops,
        channels: chan_mats,
        checkpoints: Vec::with_capacity(slices * substeps),
    };

    let mut rho = rho0_mat;
    for slice in 0..slices {
        let h_mat = ctx.h_slices[slice].clone();
        for _ in 0..substeps {
            ctx.checkpoints.push(rho.clone());
            let k1 = ctx.rhs_with_h(&h_mat, &rho);
            let k2 = ctx.rhs_with_h(&h_mat, &rho.add_scaled(&k1, 0.5 * sub_dt));
            let k3 = ctx.rhs_with_h(&h_mat, &rho.add_scaled(&k2, 0.5 * sub_dt));
            let k4 = ctx.rhs_with_h(&h_mat, &rho.add_scaled(&k3, sub_dt));
            for idx in 0..(d * d) {
                rho.re[idx] += (sub_dt / 6.0)
                    * (k1.re[idx] + 2.0 * k2.re[idx] + 2.0 * k3.re[idx] + k4.re[idx]);
                rho.im[idx] += (sub_dt / 6.0)
                    * (k1.im[idx] + 2.0 * k2.im[idx] + 2.0 * k3.im[idx] + k4.im[idx]);
            }
        }
    }

    let out_re_t = Tensor::from_vec(rho.to_re_f32(), vec![d, d])?;
    let out_im_t = Tensor::from_vec(rho.to_im_f32(), vec![d, d])?;

    if !is_grad_enabled() {
        return ComplexValue::new(Value::leaf(out_re_t), Value::leaf(out_im_t));
    }

    let mut inputs = Vec::new();
    inputs.push(rho0.re.clone());
    inputs.push(rho0.im.clone());
    for (theta_val, _) in drift_terms {
        inputs.push(theta_val.clone());
    }
    for ctrl in controls {
        for u in &ctrl.amplitudes[..slices] {
            inputs.push(u.clone());
        }
    }
    for (gamma_val, _) in channels {
        inputs.push(gamma_val.clone());
    }
    let n_inputs = inputs.len();

    let ctx_arc = Arc::new(ctx);
    let re_val = Value::from_op(
        out_re_t,
        Box::new(DrivenAdjointGradFn {
            ctx: Arc::clone(&ctx_arc),
            is_imag_output: false,
            n_inputs,
        }),
        inputs.clone(),
    );
    let im_val = Value::from_op(
        out_im_t,
        Box::new(DrivenAdjointGradFn {
            ctx: ctx_arc,
            is_imag_output: true,
            n_inputs,
        }),
        inputs,
    );

    ComplexValue::new(re_val, im_val)
}

// ---------------------------------------------------------------------------
// Rayon-Parallel Batched Adjoint Solvers (Multi-State & Multi-TLS Scaling)
// ---------------------------------------------------------------------------

use rayon::prelude::*;

/// Rayon-parallel batched `f64` Adjoint Lindblad solver for evolving multiple
/// initial density matrices `[ρ_0^(0), ..., ρ_0^(B-1)]` concurrently under the
/// same Hamiltonian and dissipation channels.
///
/// Ideal for multi-probe tomography and multi-TLS (8×8, 16×16) Hilbert spaces.
pub fn lindblad_evolve_adjoint_batch(
    rho0s: &[ComplexValue],
    hamiltonian_terms: &[(Value, ComplexValue)],
    channels: &[(Value, ComplexValue)],
    dt: f32,
    steps: usize,
) -> Result<Vec<ComplexValue>> {
    if rho0s.is_empty() {
        return Ok(Vec::new());
    }
    let d = rho0s[0].shape()[0];

    let mut h_mat = CMat::zeros(d);
    let mut h_ops = Vec::with_capacity(hamiltonian_terms.len());
    for (theta_val, op) in hamiltonian_terms {
        let theta = theta_val.tensor().get(0) as f64;
        let op_mat = CMat::from_complex_value(op)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "Hamiltonian operator dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        h_mat = h_mat.add_scaled(&op_mat, theta);
        h_ops.push(op_mat);
    }

    let mut chan_mats = Vec::with_capacity(channels.len());
    for (gamma_val, jump) in channels {
        let gamma = gamma_val.tensor().get(0) as f64;
        let l = CMat::from_complex_value(jump)?;
        if l.d != d {
            return Err(anyhow!(
                "Jump operator dim {} does not match rho0 dim {}",
                l.d,
                d
            ));
        }
        let l_dag = l.dagger();
        let l_dag_l = l_dag.matmul(&l);
        chan_mats.push((gamma, l, l_dag, l_dag_l));
    }

    let rho0_mats: Vec<CMat> = rho0s
        .iter()
        .map(CMat::from_complex_value)
        .collect::<Result<Vec<_>>>()?;

    let dt64 = dt as f64;
    let results: Vec<(CMat, AdjointContext)> = rho0_mats
        .into_par_iter()
        .map(|mut rho| {
            let mut ctx = AdjointContext {
                d,
                dt: dt64,
                steps,
                h_mat: h_mat.clone(),
                h_ops: h_ops.clone(),
                channels: chan_mats.clone(),
                checkpoints: Vec::with_capacity(steps),
            };
            for _ in 0..steps {
                ctx.checkpoints.push(rho.clone());
                let k1 = ctx.rhs(&rho);
                let k2 = ctx.rhs(&rho.add_scaled(&k1, 0.5 * dt64));
                let k3 = ctx.rhs(&rho.add_scaled(&k2, 0.5 * dt64));
                let k4 = ctx.rhs(&rho.add_scaled(&k3, dt64));
                for idx in 0..(d * d) {
                    rho.re[idx] += (dt64 / 6.0)
                        * (k1.re[idx] + 2.0 * k2.re[idx] + 2.0 * k3.re[idx] + k4.re[idx]);
                    rho.im[idx] += (dt64 / 6.0)
                        * (k1.im[idx] + 2.0 * k2.im[idx] + 2.0 * k3.im[idx] + k4.im[idx]);
                }
            }
            (rho, ctx)
        })
        .collect();

    let grad_enabled = is_grad_enabled();
    let mut outputs = Vec::with_capacity(rho0s.len());
    for (idx, (rho_final, ctx)) in results.into_iter().enumerate() {
        let out_re_t = Tensor::from_vec(rho_final.to_re_f32(), vec![d, d])?;
        let out_im_t = Tensor::from_vec(rho_final.to_im_f32(), vec![d, d])?;
        if !grad_enabled {
            outputs.push(ComplexValue::new(
                Value::leaf(out_re_t),
                Value::leaf(out_im_t),
            )?);
            continue;
        }
        let mut inputs = Vec::with_capacity(2 + hamiltonian_terms.len() + channels.len());
        inputs.push(rho0s[idx].re.clone());
        inputs.push(rho0s[idx].im.clone());
        for (theta_val, _) in hamiltonian_terms {
            inputs.push(theta_val.clone());
        }
        for (gamma_val, _) in channels {
            inputs.push(gamma_val.clone());
        }
        let n_inputs = inputs.len();
        let ctx_arc = Arc::new(ctx);
        let re_val = Value::from_op(
            out_re_t,
            Box::new(LindbladAdjointGradFn {
                ctx: Arc::clone(&ctx_arc),
                is_imag_output: false,
                n_inputs,
            }),
            inputs.clone(),
        );
        let im_val = Value::from_op(
            out_im_t,
            Box::new(LindbladAdjointGradFn {
                ctx: ctx_arc,
                is_imag_output: true,
                n_inputs,
            }),
            inputs,
        );
        outputs.push(ComplexValue::new(re_val, im_val)?);
    }
    Ok(outputs)
}

/// Rayon-parallel batched time-dependent `f64` Driven Adjoint Lindblad solver.
/// Evolves all `B` initial states (e.g., all 6 cardinal states for exact
/// Bowdrey average gate fidelity) concurrently across CPU cores.
pub fn lindblad_evolve_driven_adjoint_batch(
    rho0s: &[ComplexValue],
    drift_terms: &[(Value, ComplexValue)],
    controls: &[ControlPulse],
    channels: &[(Value, ComplexValue)],
    dt: f32,
    slices: usize,
    substeps_per_slice: usize,
) -> Result<Vec<ComplexValue>> {
    if rho0s.is_empty() {
        return Ok(Vec::new());
    }
    let d = rho0s[0].shape()[0];
    let substeps = substeps_per_slice.max(1);
    let sub_dt = (dt as f64) / (substeps as f64);

    let mut h_drift = CMat::zeros(d);
    let mut drift_ops = Vec::with_capacity(drift_terms.len());
    for (theta_val, op) in drift_terms {
        let theta = theta_val.tensor().get(0) as f64;
        let op_mat = CMat::from_complex_value(op)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "drift operator dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        h_drift = h_drift.add_scaled(&op_mat, theta);
        drift_ops.push(op_mat);
    }

    let mut ctrl_ops = Vec::with_capacity(controls.len());
    let mut ctrl_vals: Vec<Vec<f64>> = Vec::with_capacity(controls.len());
    for ctrl in controls {
        if ctrl.amplitudes.len() < slices {
            return Err(anyhow!(
                "control pulse length {} < slices {}",
                ctrl.amplitudes.len(),
                slices
            ));
        }
        let op_mat = CMat::from_complex_value(&ctrl.operator)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "control operator dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        ctrl_ops.push(op_mat);
        ctrl_vals.push(
            ctrl.amplitudes[..slices]
                .iter()
                .map(|v| v.tensor().get(0) as f64)
                .collect(),
        );
    }

    let mut h_slices = Vec::with_capacity(slices);
    for s in 0..slices {
        let mut h_s = h_drift.clone();
        for (c, c_op) in ctrl_ops.iter().enumerate() {
            h_s = h_s.add_scaled(c_op, ctrl_vals[c][s]);
        }
        h_slices.push(h_s);
    }

    let mut chan_mats = Vec::with_capacity(channels.len());
    for (gamma_val, jump) in channels {
        let gamma = gamma_val.tensor().get(0) as f64;
        let l = CMat::from_complex_value(jump)?;
        if l.d != d {
            return Err(anyhow!(
                "jump operator dim {} does not match rho0 dim {}",
                l.d,
                d
            ));
        }
        let l_dag = l.dagger();
        let l_dag_l = l_dag.matmul(&l);
        chan_mats.push((gamma, l, l_dag, l_dag_l));
    }

    let rho0_mats: Vec<CMat> = rho0s
        .iter()
        .map(CMat::from_complex_value)
        .collect::<Result<Vec<_>>>()?;

    let results: Vec<(CMat, DrivenAdjointContext)> = rho0_mats
        .into_par_iter()
        .map(|mut rho| {
            let mut ctx = DrivenAdjointContext {
                d,
                sub_dt,
                slices,
                substeps,
                h_slices: h_slices.clone(),
                drift_ops: drift_ops.clone(),
                ctrl_ops: ctrl_ops.clone(),
                channels: chan_mats.clone(),
                checkpoints: Vec::with_capacity(slices * substeps),
            };
            for slice in 0..slices {
                let h_mat = ctx.h_slices[slice].clone();
                for _ in 0..substeps {
                    ctx.checkpoints.push(rho.clone());
                    let k1 = ctx.rhs_with_h(&h_mat, &rho);
                    let k2 = ctx.rhs_with_h(&h_mat, &rho.add_scaled(&k1, 0.5 * sub_dt));
                    let k3 = ctx.rhs_with_h(&h_mat, &rho.add_scaled(&k2, 0.5 * sub_dt));
                    let k4 = ctx.rhs_with_h(&h_mat, &rho.add_scaled(&k3, sub_dt));
                    for idx in 0..(d * d) {
                        rho.re[idx] += (sub_dt / 6.0)
                            * (k1.re[idx] + 2.0 * k2.re[idx] + 2.0 * k3.re[idx] + k4.re[idx]);
                        rho.im[idx] += (sub_dt / 6.0)
                            * (k1.im[idx] + 2.0 * k2.im[idx] + 2.0 * k3.im[idx] + k4.im[idx]);
                    }
                }
            }
            (rho, ctx)
        })
        .collect();

    let grad_enabled = is_grad_enabled();
    let mut outputs = Vec::with_capacity(rho0s.len());
    for (idx, (rho_final, ctx)) in results.into_iter().enumerate() {
        let out_re_t = Tensor::from_vec(rho_final.to_re_f32(), vec![d, d])?;
        let out_im_t = Tensor::from_vec(rho_final.to_im_f32(), vec![d, d])?;
        if !grad_enabled {
            outputs.push(ComplexValue::new(
                Value::leaf(out_re_t),
                Value::leaf(out_im_t),
            )?);
            continue;
        }
        let mut inputs = Vec::new();
        inputs.push(rho0s[idx].re.clone());
        inputs.push(rho0s[idx].im.clone());
        for (theta_val, _) in drift_terms {
            inputs.push(theta_val.clone());
        }
        for ctrl in controls {
            for u in &ctrl.amplitudes[..slices] {
                inputs.push(u.clone());
            }
        }
        for (gamma_val, _) in channels {
            inputs.push(gamma_val.clone());
        }
        let n_inputs = inputs.len();
        let ctx_arc = Arc::new(ctx);
        let re_val = Value::from_op(
            out_re_t,
            Box::new(DrivenAdjointGradFn {
                ctx: Arc::clone(&ctx_arc),
                is_imag_output: false,
                n_inputs,
            }),
            inputs.clone(),
        );
        let im_val = Value::from_op(
            out_im_t,
            Box::new(DrivenAdjointGradFn {
                ctx: ctx_arc,
                is_imag_output: true,
                n_inputs,
            }),
            inputs,
        );
        outputs.push(ComplexValue::new(re_val, im_val)?);
    }
    Ok(outputs)
}
