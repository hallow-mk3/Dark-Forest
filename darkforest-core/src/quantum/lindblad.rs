//! Differentiable Lindblad (GKSL) master equation solver for continuous-time
//! noisy open quantum systems:
//!
//! `dρ/dt = -i [H, ρ] + Σ_k γ_k (L_k ρ L_k† - 0.5 {L_k† L_k, ρ})`
//!
//! Both the Hamiltonian `H` and the decoherence channels `(γ_k, L_k)` are
//! differentiated end-to-end through the unrolled RK4 integrator.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::ops::softplus;
use anyhow::Result;

/// Continuous-time open quantum system model governed by the Lindblad equation.
#[derive(Clone)]
pub struct LindbladModel {
    /// System Hamiltonian `H` (Hermitian `[d, d]` complex matrix).
    pub hamiltonian: ComplexValue,
    /// Decoherence channels `(γ_k, L_k)` where `γ_k >= 0` is a scalar `Value`
    /// and `L_k` is a `[d, d]` jump operator.
    pub channels: Vec<(Value, ComplexValue)>,
}

impl LindbladModel {
    /// Construct a `LindbladModel` with explicit non-negative rates `γ_k`.
    pub fn from_rates(hamiltonian: ComplexValue, channels: Vec<(Value, ComplexValue)>) -> Self {
        Self {
            hamiltonian,
            channels,
        }
    }

    /// Construct a `LindbladModel` from unconstrained real parameters `α_k`,
    /// automatically mapping `γ_k = softplus(α_k) > 0` so physical positivity
    /// of decay rates is guaranteed throughout optimization.
    pub fn from_raw_rates(
        hamiltonian: ComplexValue,
        raw_channels: Vec<(Value, ComplexValue)>,
    ) -> Result<Self> {
        let mut channels = Vec::with_capacity(raw_channels.len());
        for (raw_rate, jump_op) in raw_channels {
            let gamma = softplus(&raw_rate)?;
            channels.push((gamma, jump_op));
        }
        Ok(Self {
            hamiltonian,
            channels,
        })
    }

    /// Evaluate the Lindbladian superoperator `L(ρ) = dρ/dt`.
    pub fn rhs(&self, rho: &ComplexValue) -> Result<ComplexValue> {
        // Coherent unitary part: -i [H, ρ]
        let comm = self.hamiltonian.commutator(rho)?;
        let mut drho = comm.mul_neg_i()?;

        // Dissipative Lindblad terms: Σ_k γ_k (L_k ρ L_k† - 0.5 {L_k† L_k, ρ})
        for (gamma, jump_op) in &self.channels {
            let l_dag = jump_op.dagger()?;
            let jump_term = jump_op.matmul(rho)?.matmul(&l_dag)?;
            let l_dag_l = l_dag.matmul(jump_op)?;
            let anticomm = l_dag_l.anticommutator(rho)?.scale_real(0.5)?;
            let dissipator = jump_term.sub(&anticomm)?.scale_real_val(gamma)?;
            drho = drho.add(&dissipator)?;
        }

        Ok(drho)
    }
}

/// Single differentiable 4th-order Runge-Kutta (RK4) step of size `dt`.
pub fn lindblad_step_rk4(
    model: &LindbladModel,
    rho: &ComplexValue,
    dt: f32,
) -> Result<ComplexValue> {
    let k1 = model.rhs(rho)?;
    let rho2 = rho.add(&k1.scale_real(0.5 * dt)?)?;
    let k2 = model.rhs(&rho2)?;
    let rho3 = rho.add(&k2.scale_real(0.5 * dt)?)?;
    let k3 = model.rhs(&rho3)?;
    let rho4 = rho.add(&k3.scale_real(dt)?)?;
    let k4 = model.rhs(&rho4)?;

    let weighted = k1
        .add(&k2.scale_real(2.0)?)?
        .add(&k3.scale_real(2.0)?)?
        .add(&k4)?
        .scale_real(dt / 6.0)?;

    rho.add(&weighted)
}

/// Evolve `rho0` for `steps` steps of size `dt`, returning the final density matrix `ρ(T)`.
pub fn lindblad_evolve_rk4(
    model: &LindbladModel,
    rho0: &ComplexValue,
    dt: f32,
    steps: usize,
) -> Result<ComplexValue> {
    let mut rho = rho0.clone();
    for _ in 0..steps {
        rho = lindblad_step_rk4(model, &rho, dt)?;
    }
    Ok(rho)
}

/// Evolve `rho0` for `steps` steps of size `dt`, returning the full trajectory
/// `[ρ(0), ρ(dt), ..., ρ(steps * dt)]` for time-series tomography.
pub fn lindblad_trajectory_rk4(
    model: &LindbladModel,
    rho0: &ComplexValue,
    dt: f32,
    steps: usize,
) -> Result<Vec<ComplexValue>> {
    let mut traj = Vec::with_capacity(steps + 1);
    let mut rho = rho0.clone();
    traj.push(rho.clone());
    for _ in 0..steps {
        rho = lindblad_step_rk4(model, &rho, dt)?;
        traj.push(rho.clone());
    }
    Ok(traj)
}
