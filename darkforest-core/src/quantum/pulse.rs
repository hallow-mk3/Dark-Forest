//! Time-dependent control Hamiltonians and pulse-level open-system evolution
//! for noisy quantum hardware:
//!
//! `H(t) = H_drift + Σ_k u_k(t) H_k`
//!
//! Supports piecewise-constant control envelopes `u_k[step]` (differentiable
//! `Value` scalars), enabling both:
//! - **Pulse-driven hardware characterization** (Rabi / Ramsey / DRAG experiments)
//! - **Noisy Quantum Optimal Control (Open-System GRAPE)**: synthesizing high-fidelity
//!   quantum gates directly under learned T1, T2, and detuning noise.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::lindblad::{lindblad_step_rk4, LindbladModel};
use crate::quantum::ops::pow2;
use anyhow::{anyhow, Result};

/// A piecewise-constant time-dependent control channel:
/// drive operator `H_k` modulated by a sequence of differentiable amplitudes `u_k[0..steps]`.
#[derive(Clone)]
pub struct ControlPulse {
    /// Control Hamiltonian operator `H_k` (Hermitian `[d, d]` complex matrix).
    pub operator: ComplexValue,
    /// Per-step control amplitudes `u_k(t_n)` (each a `[1]` scalar `Value`).
    pub amplitudes: Vec<Value>,
}

impl ControlPulse {
    pub fn new(operator: ComplexValue, amplitudes: Vec<Value>) -> Self {
        Self {
            operator,
            amplitudes,
        }
    }

    /// Number of discrete time slices in this pulse.
    pub fn len(&self) -> usize {
        self.amplitudes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.amplitudes.is_empty()
    }

    /// L2 amplitude regularization penalty `Σ_n u_k[n]^2` to keep control pulses
    /// within hardware DAC power limits.
    pub fn power_penalty(&self) -> Result<Value> {
        if self.amplitudes.is_empty() {
            return Err(anyhow!("power_penalty requires a non-empty pulse"));
        }
        let mut acc = pow2(&self.amplitudes[0])?.sum()?;
        for u in &self.amplitudes[1..] {
            acc = acc.add(&pow2(u)?.sum()?)?;
        }
        acc.scale(1.0 / (self.amplitudes.len() as f32))
    }

    /// Smoothness (slew-rate) regularization `Σ_n (u_k[n+1] - u_k[n])^2` to respect
    /// cryogenic control line bandwidth limits.
    pub fn smoothness_penalty(&self) -> Result<Value> {
        if self.amplitudes.len() < 2 {
            return Err(anyhow!("smoothness_penalty requires at least 2 time slices"));
        }
        let mut acc = pow2(&self.amplitudes[1].sub(&self.amplitudes[0])?)?.sum()?;
        for n in 1..(self.amplitudes.len() - 1) {
            let diff = self.amplitudes[n + 1].sub(&self.amplitudes[n])?;
            acc = acc.add(&pow2(&diff)?.sum()?)?;
        }
        acc.scale(1.0 / ((self.amplitudes.len() - 1) as f32))
    }
}

/// Time-dependent open quantum system with static drift Hamiltonian `H_drift`,
/// time-dependent control pulses `u_k(t) H_k`, and Lindblad decoherence channels.
#[derive(Clone)]
pub struct DrivenLindbladModel {
    pub drift_hamiltonian: ComplexValue,
    pub controls: Vec<ControlPulse>,
    /// Effective non-negative decoherence channels `(γ_k, L_k)`.
    pub channels: Vec<(Value, ComplexValue)>,
}

impl DrivenLindbladModel {
    pub fn new(
        drift_hamiltonian: ComplexValue,
        controls: Vec<ControlPulse>,
        channels: Vec<(Value, ComplexValue)>,
    ) -> Self {
        Self {
            drift_hamiltonian,
            controls,
            channels,
        }
    }

    /// Assemble the instantaneous `LindbladModel` at discrete slice `step`.
    pub fn model_at_step(&self, step: usize) -> Result<LindbladModel> {
        let mut h = self.drift_hamiltonian.clone();
        for ctrl in &self.controls {
            let u = ctrl.amplitudes.get(step).ok_or_else(|| {
                anyhow!(
                    "control pulse length {} too short for step {}",
                    ctrl.amplitudes.len(),
                    step
                )
            })?;
            let term = ctrl.operator.scale_real_val(u)?;
            h = h.add(&term)?;
        }
        Ok(LindbladModel::from_rates(h, self.channels.clone()))
    }
}

/// Differentiably evolve `rho0` under a piecewise-constant time-dependent
/// `DrivenLindbladModel` for `steps` slices of duration `dt` (each slice integrated
/// with `substeps_per_slice` RK4 steps).
pub fn driven_lindblad_evolve_rk4(
    model: &DrivenLindbladModel,
    rho0: &ComplexValue,
    dt: f32,
    steps: usize,
    substeps_per_slice: usize,
) -> Result<ComplexValue> {
    let substeps = substeps_per_slice.max(1);
    let sub_dt = dt / (substeps as f32);
    let mut rho = rho0.clone();
    for step in 0..steps {
        let inst = model.model_at_step(step)?;
        for _ in 0..substeps {
            rho = lindblad_step_rk4(&inst, &rho, sub_dt)?;
        }
    }
    Ok(rho)
}

/// State-transfer infidelity loss `1 - Re(Tr(ρ_target ρ_pred))` for pure target states,
/// combined cleanly with Hilbert-Schmidt distance when target may be mixed.
/// For a pure target `ρ_target = |ψ><ψ|`, `Tr(ρ_target ρ_pred) = <ψ|ρ_pred|ψ>` is
/// the exact quantum state fidelity in `[0, 1]`.
pub fn pure_state_infidelity(rho_pred: &ComplexValue, rho_target_pure: &ComplexValue) -> Result<Value> {
    let fidelity = rho_pred.expectation(rho_target_pure)?;
    crate::quantum::ops::one_minus(&fidelity)
}
