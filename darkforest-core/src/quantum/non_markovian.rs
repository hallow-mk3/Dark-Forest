//! Non-Markovian Open Quantum Systems: Differentiable Partial Trace,
//! Hidden-TLS / Pseudomode Discovery, and Breuer-Laine-Piilo (BLP)
//! Information Backflow Witness.
//!
//! Real superconducting qubits couple to unobserved microscopic Two-Level System
//! (TLS) defects in the Josephson junction oxide, causing coherent information
//! backflow that violates Markovian (CP-divisible) Lindblad dynamics.
//!
//! By embedding the visible system `S` into an enlarged Markovian super-system
//! `S ⊗ E` and tracing out `E` differentiably (`ρ_S(t) = Tr_E[ρ_{SE}(t)]`),
//! Dark Forest can infer the Hamiltonian and dissipation of *unobserved* bath
//! modes purely from visible-qubit measurements, then synthesize control pulses
//! that actively decouple from them.

use crate::autograd::grad_fn::GradFn;
use crate::autograd::tape::is_grad_enabled;
use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Real-valued differentiable partial trace over subsystem B (`dim_b`) of a
/// bipartite `[dim_a * dim_b, dim_a * dim_b]` matrix `M`:
///
/// `(Tr_B M)_{i, j} = Σ_{e=0..dim_b} M_{(i*dim_b + e), (j*dim_b + e)}`
///
/// Exact reverse-mode gradient: `∂L/∂M = G ⊗ I_{dim_b}`.
fn partial_trace_b_real(m: &Value, dim_a: usize, dim_b: usize) -> Result<Value> {
    let tm = m.tensor();
    let d = dim_a * dim_b;
    if tm.shape != vec![d, d] {
        return Err(anyhow!(
            "partial_trace_b expects shape [{d}, {d}] (dim_a={dim_a}, dim_b={dim_b}), got {:?}",
            tm.shape
        ));
    }
    let data = tm.to_vec();
    let mut out_data = vec![0.0f32; dim_a * dim_a];
    for i in 0..dim_a {
        for j in 0..dim_a {
            let mut acc = 0.0f32;
            for e in 0..dim_b {
                let row = i * dim_b + e;
                let col = j * dim_b + e;
                acc += data[row * d + col];
            }
            out_data[i * dim_a + j] = acc;
        }
    }
    let out = Tensor::from_vec_device(out_data, vec![dim_a, dim_a], tm.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct PartialTraceBGradFn {
        dim_a: usize,
        dim_b: usize,
    }
    impl GradFn for PartialTraceBGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let d = self.dim_a * self.dim_b;
            let mut grad_m = vec![0.0f32; d * d];
            // Exact VJP: grad_m = grad_output ⊗ I_{dim_b}
            for i in 0..self.dim_a {
                for j in 0..self.dim_a {
                    let gij = g[i * self.dim_a + j];
                    for e in 0..self.dim_b {
                        let row = i * self.dim_b + e;
                        let col = j * self.dim_b + e;
                        grad_m[row * d + col] = gij;
                    }
                }
            }
            vec![Tensor::from_vec(grad_m, vec![d, d]).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(PartialTraceBGradFn { dim_a, dim_b }),
        vec![m.clone()],
    ))
}

/// Real-valued differentiable partial trace over subsystem A (`dim_a`) of a
/// bipartite `[dim_a * dim_b, dim_a * dim_b]` matrix `M`:
///
/// `(Tr_A M)_{e, f} = Σ_{i=0..dim_a} M_{(i*dim_b + e), (i*dim_b + f)}`
///
/// Exact reverse-mode gradient: `∂L/∂M = I_{dim_a} ⊗ G`.
fn partial_trace_a_real(m: &Value, dim_a: usize, dim_b: usize) -> Result<Value> {
    let tm = m.tensor();
    let d = dim_a * dim_b;
    if tm.shape != vec![d, d] {
        return Err(anyhow!(
            "partial_trace_a expects shape [{d}, {d}] (dim_a={dim_a}, dim_b={dim_b}), got {:?}",
            tm.shape
        ));
    }
    let data = tm.to_vec();
    let mut out_data = vec![0.0f32; dim_b * dim_b];
    for e in 0..dim_b {
        for f in 0..dim_b {
            let mut acc = 0.0f32;
            for i in 0..dim_a {
                let row = i * dim_b + e;
                let col = i * dim_b + f;
                acc += data[row * d + col];
            }
            out_data[e * dim_b + f] = acc;
        }
    }
    let out = Tensor::from_vec_device(out_data, vec![dim_b, dim_b], tm.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct PartialTraceAGradFn {
        dim_a: usize,
        dim_b: usize,
    }
    impl GradFn for PartialTraceAGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let d = self.dim_a * self.dim_b;
            let mut grad_m = vec![0.0f32; d * d];
            // Exact VJP: grad_m = I_{dim_a} ⊗ grad_output
            for i in 0..self.dim_a {
                for e in 0..self.dim_b {
                    for f in 0..self.dim_b {
                        let row = i * self.dim_b + e;
                        let col = i * self.dim_b + f;
                        grad_m[row * d + col] = g[e * self.dim_b + f];
                    }
                }
            }
            vec![Tensor::from_vec(grad_m, vec![d, d]).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(PartialTraceAGradFn { dim_a, dim_b }),
        vec![m.clone()],
    ))
}

/// Differentiable partial trace over the environment `E` (`dim_env`) of a joint
/// system-environment density matrix `ρ_{SE}` (`[dim_sys * dim_env, dim_sys * dim_env]`),
/// returning the reduced system density matrix `ρ_S = Tr_E[ρ_{SE}]` (`[dim_sys, dim_sys]`).
pub fn partial_trace_env(
    rho_se: &ComplexValue,
    dim_sys: usize,
    dim_env: usize,
) -> Result<ComplexValue> {
    let re = partial_trace_b_real(&rho_se.re, dim_sys, dim_env)?;
    let im = partial_trace_b_real(&rho_se.im, dim_sys, dim_env)?;
    ComplexValue::new(re, im)
}

/// Differentiable partial trace over the system `S` (`dim_sys`) of a joint
/// system-environment density matrix `ρ_{SE}`, returning `ρ_E = Tr_S[ρ_{SE}]`.
pub fn partial_trace_sys(
    rho_se: &ComplexValue,
    dim_sys: usize,
    dim_env: usize,
) -> Result<ComplexValue> {
    let re = partial_trace_a_real(&rho_se.re, dim_sys, dim_env)?;
    let im = partial_trace_a_real(&rho_se.im, dim_sys, dim_env)?;
    ComplexValue::new(re, im)
}

/// Exact trace distance `D(ρ_1, ρ_2) = 0.5 * ||ρ_1 - ρ_2||_1` between two
/// single-qubit (`2 × 2`) Hermitian density matrices.
///
/// Since `Δ = ρ_1 - ρ_2` is traceless Hermitian (`Δ_11 = -Δ_00`), its eigenvalues
/// are `±sqrt(Δ_00^2 + |Δ_01|^2)`, giving the exact closed-form trace distance
/// `D(ρ_1, ρ_2) = sqrt(Δ_00^2 + Re(Δ_01)^2 + Im(Δ_01)^2)`.
pub fn trace_distance_qubit(rho1: &ComplexValue, rho2: &ComplexValue) -> Result<f32> {
    if rho1.shape() != vec![2, 2] || rho2.shape() != vec![2, 2] {
        return Err(anyhow!(
            "trace_distance_qubit requires [2, 2] density matrices, got {:?} and {:?}",
            rho1.shape(),
            rho2.shape()
        ));
    }
    let r1 = rho1.re_vec();
    let i1 = rho1.im_vec();
    let r2 = rho2.re_vec();
    let i2 = rho2.im_vec();
    let d00 = r1[0] - r2[0];
    let d01_re = r1[1] - r2[1];
    let d01_im = i1[1] - i2[1];
    Ok((d00 * d00 + d01_re * d01_re + d01_im * d01_im).sqrt())
}

/// Breuer-Laine-Piilo (BLP) Non-Markovianity Witness for a pair of single-qubit
/// state trajectories `[ρ_1(t_0), ..., ρ_1(t_N)]` and `[ρ_2(t_0), ..., ρ_2(t_N)]`:
///
/// `N_BLP = Σ_{n: D(t_{n+1}) > D(t_n)} (D(t_{n+1}) - D(t_n))`
///
/// Under any Markovian (CP-divisible Lindblad) channel, trace distance is
/// monotonically non-increasing (`N_BLP == 0`). A strictly positive `N_BLP > 0`
/// is an operational proof of **information backflow** from an unobserved
/// environment (e.g., a coherent TLS defect) back into the qubit.
pub fn blp_non_markovianity(traj1: &[ComplexValue], traj2: &[ComplexValue]) -> Result<f32> {
    if traj1.len() != traj2.len() || traj1.len() < 2 {
        return Err(anyhow!(
            "blp_non_markovianity requires equal-length trajectories of length >= 2"
        ));
    }
    let mut prev_d = trace_distance_qubit(&traj1[0], &traj2[0])?;
    let mut backflow = 0.0f32;
    for (r1, r2) in traj1[1..].iter().zip(&traj2[1..]) {
        let d = trace_distance_qubit(r1, r2)?;
        if d > prev_d {
            backflow += d - prev_d;
        }
        prev_d = d;
    }
    Ok(backflow)
}
