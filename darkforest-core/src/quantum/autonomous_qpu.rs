//! End-to-End Autonomous QPU Stabilizer: Raw Visible-Qubit Measurements ->
//! Hidden-TLS Latent Inference -> Decoupled 3-Axis Control Pulse in Microseconds.
//!
//! Combines:
//! - **`observer: QuantumMLP`** — maps a raw visible-qubit measurement fingerprint
//!   `y = [<X(t_1)>, <Y(t_1)>, <Z(t_1)>, ...]` (even under finite-shot noise) into
//!   the inferred unobserved TLS defect parameters `(ω_E_hat, g_swap_hat)`.
//! - **`controller: NeuralQuantumController`** — maps `(ω_S, ω_E_hat, g_swap_hat)`
//!   directly into a full 3-axis `(u_x(t), u_y(t), u_z(t))` gate pulse.
//!
//! Because both networks live on Dark Forest's `Value` autograd graph, the entire
//! `Measurements -> Observer -> Controller -> f64 Adjoint Quantum Physics -> F_avg`
//! pipeline is **differentiable end-to-end**, and serializes to a compact JSON
//! checkpoint for single-binary cryostat deployment.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::neural_quantum::{
    select_scalar, tanh_val, NeuralQuantumController, QuantumMLP, QuantumMLPSnapshot,
};
use crate::quantum::pulse::ControlPulse;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

/// Serializable checkpoint for deploying a trained `AutonomousQPUStabilizer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilizerCheckpoint {
    pub obs_dim: usize,
    pub slices: usize,
    pub max_amp: f32,
    pub observer: QuantumMLPSnapshot,
    pub controller: QuantumMLPSnapshot,
}

/// End-to-end neural observer + neural quantum pulse compiler.
#[derive(Clone)]
pub struct AutonomousQPUStabilizer {
    pub observer: QuantumMLP,
    pub controller: NeuralQuantumController,
}

impl AutonomousQPUStabilizer {
    /// Create a new stabilizer:
    /// - `obs_dim`: length of the visible-qubit measurement fingerprint `y`
    /// - `obs_hidden`: hidden width of the TLS observer MLP
    /// - `ctrl_hidden`: hidden width of the pulse compiler MLP
    /// - `slices`: number of control pulse time slices
    /// - `max_amp`: DAC amplitude bound `±max_amp`
    pub fn new(
        obs_dim: usize,
        obs_hidden: usize,
        ctrl_hidden: usize,
        slices: usize,
        max_amp: f32,
        seed: u64,
    ) -> Result<Self> {
        // Observer predicts 2 latent TLS parameters: [ω_E, g_swap]
        let observer = QuantumMLP::new(obs_dim, obs_hidden, 2, seed)?;
        // Controller takes [ω_S, ω_E_hat, g_swap_hat] -> 3 * slices pulse amplitudes
        let controller =
            NeuralQuantumController::new(3, ctrl_hidden, slices, max_amp, seed.wrapping_add(777))?;
        Ok(Self {
            observer,
            controller,
        })
    }

    pub fn observer_parameters(&self) -> Vec<Value> {
        self.observer.parameters()
    }

    pub fn controller_parameters(&self) -> Vec<Value> {
        self.controller.parameters()
    }

    /// All trainable parameters across both Observer and Controller for end-to-end
    /// physics-in-the-loop fine-tuning.
    pub fn all_parameters(&self) -> Vec<Value> {
        let mut p = self.observer.parameters();
        p.extend(self.controller.parameters());
        p
    }

    /// Infer hidden TLS parameters `[ω_E_hat, g_swap_hat]` (shape `[1, 2]`) from
    /// a visible-qubit measurement vector `obs_fingerprint` (length `obs_dim`).
    pub fn infer_hidden_tls(&self, obs_fingerprint: &[f32]) -> Result<Value> {
        if obs_fingerprint.len() != self.observer.in_dim {
            return Err(anyhow!(
                "expected {} observation features, got {}",
                self.observer.in_dim,
                obs_fingerprint.len()
            ));
        }
        let y = Value::leaf(Tensor::from_vec(
            obs_fingerprint.to_vec(),
            vec![1, self.observer.in_dim],
        )?);
        self.observer.forward(&y)
    }

    /// End-to-end differentiable forward pass:
    /// `obs_fingerprint -> Observer -> [ω_S, ω_E_hat, g_swap_hat] -> Controller -> (px, py, pz)`.
    ///
    /// Returns `(inferred_tls_val, (px, py, pz))` with full autograd connectivity
    /// from the pulse amplitudes all the way back through the observer weights!
    pub fn stabilize_from_measurements(
        &self,
        known_ws: f32,
        obs_fingerprint: &[f32],
        op_x: ComplexValue,
        op_y: ComplexValue,
        op_z: ComplexValue,
    ) -> Result<(Value, (ControlPulse, ControlPulse, ControlPulse))> {
        let tls_hat = self.infer_hidden_tls(obs_fingerprint)?; // [1, 2]

        // Differentiably assemble controller input [known_ws, tls_hat[0], tls_hat[1]]
        // via linear basis projection: x_ctrl = [ws, 0, 0] + tls_hat @ [[0,1,0],[0,0,1]]
        let ws_base = Value::leaf(Tensor::from_vec(vec![known_ws, 0.0, 0.0], vec![1, 3])?);
        let proj = Value::leaf(Tensor::from_vec(
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![2, 3],
        )?);
        let ctrl_in = tls_hat.matmul(&proj)?.add(&ws_base)?; // [1, 3]

        let raw = self.controller.net.forward(&ctrl_in)?;
        let bounded = tanh_val(&raw)?.scale(self.controller.max_amp)?;

        let slices = self.controller.slices;
        let mut ux = Vec::with_capacity(slices);
        let mut uy = Vec::with_capacity(slices);
        let mut uz = Vec::with_capacity(slices);
        for s in 0..slices {
            ux.push(select_scalar(&bounded, s)?);
            uy.push(select_scalar(&bounded, slices + s)?);
            uz.push(select_scalar(&bounded, 2 * slices + s)?);
        }

        Ok((
            tls_hat,
            (
                ControlPulse::new(op_x, ux),
                ControlPulse::new(op_y, uy),
                ControlPulse::new(op_z, uz),
            ),
        ))
    }

    /// Serialize trained Observer + Controller weights to JSON.
    pub fn to_json(&self) -> Result<String> {
        let ckpt = StabilizerCheckpoint {
            obs_dim: self.observer.in_dim,
            slices: self.controller.slices,
            max_amp: self.controller.max_amp,
            observer: self.observer.snapshot(),
            controller: self.controller.net.snapshot(),
        };
        Ok(serde_json::to_string_pretty(&ckpt)?)
    }

    /// Restore a trained `AutonomousQPUStabilizer` from JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        let ckpt: StabilizerCheckpoint = serde_json::from_str(json)?;
        let observer = QuantumMLP::from_snapshot(&ckpt.observer)?;
        let ctrl_net = QuantumMLP::from_snapshot(&ckpt.controller)?;
        Ok(Self {
            observer,
            controller: NeuralQuantumController {
                net: ctrl_net,
                slices: ckpt.slices,
                max_amp: ckpt.max_amp,
            },
        })
    }
}
