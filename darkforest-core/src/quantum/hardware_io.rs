//! Hardware Shot-Dataset JSON Schema & High-Level Workflows for IBM Quantum /
//! Qiskit / Cirq / Lab Interop.
//!
//! Accepts standard bitstring count dictionaries (`{"0": 1820, "1": 2180}`),
//! runs Dark Forest's adjoint open-quantum-system + SPAM readout inference,
//! and exports serializable calibration reports and pre-distorted decoupling
//! pulse waveforms.

use crate::autograd::Value;
use crate::optimizer::AdamW;
use crate::quantum::adjoint::{lindblad_evolve_adjoint, lindblad_evolve_driven_adjoint_batch};
use crate::quantum::complex::ComplexValue;
use crate::quantum::distortion::{exponential_distortion_kernel, fir_filter_pulse};
use crate::quantum::measurement::{
    measure_basis_probabilities, shot_nll_loss, MeasurementBasis, SingleQubitReadoutModel,
};
use crate::quantum::non_markovian::partial_trace_env;
use crate::quantum::ops::softplus;
use crate::quantum::operators::{
    pauli_string, pauli_z, sigma_minus, state_minus, state_minus_i, state_one, state_plus,
    state_plus_i, state_zero,
};
use crate::quantum::process::{
    cardinal_states_1q, gate_h, gate_sx, gate_x, gate_y, gate_z, gate_process_infidelity_1q,
};
use crate::quantum::pulse::ControlPulse;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

/// A single experimental tomography circuit record with raw bitstring shot counts
/// (directly compatible with Qiskit `result.get_counts()` dictionaries).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShotRecord {
    /// Initial prepared state: `"0"`, `"1"`, `"+"`, `"-"`, `"+i"`, or `"-i"`.
    pub initial_state: String,
    /// Measurement basis: `"X"`, `"Y"`, or `"Z"`.
    pub basis: String,
    /// Number of discrete evolution steps of size `dt` (0 for SPAM calibration).
    pub time_steps: usize,
    /// Observed bitstring counts, e.g. `{"0": 3120, "1": 880}`.
    pub counts: HashMap<String, u32>,
}

/// Collection of experimental shot records from a quantum backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareDataset {
    pub backend_name: String,
    pub dt: f32,
    pub records: Vec<ShotRecord>,
}

/// Serializable calibration report produced by Dark Forest's physics learner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredPhysicsReport {
    pub backend_name: String,
    pub omega_z: f32,
    pub gamma_1: f32,
    pub readout_p10: f32,
    pub readout_p01: f32,
    pub final_nll: f32,
    pub epochs: usize,
}

/// Serializable synthesized decoupling gate pulse (ready for AWG / Qiskit Pulse).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesizedGatePulse {
    pub gate_name: String,
    pub dt: f32,
    pub slices: usize,
    pub ux: Vec<f32>,
    pub uy: Vec<f32>,
    pub uz: Vec<f32>,
    pub average_gate_fidelity: f32,
    pub distortion_decay_r: f32,
}

fn parse_state(name: &str) -> Result<ComplexValue> {
    match name {
        "0" | "|0>" => Ok(state_zero()),
        "1" | "|1>" => Ok(state_one()),
        "+" | "|+>" => Ok(state_plus()),
        "-" | "|->" => Ok(state_minus()),
        "+i" | "|+i>" => Ok(state_plus_i()),
        "-i" | "|-i>" => Ok(state_minus_i()),
        _ => Err(anyhow!("unsupported initial_state '{}'", name)),
    }
}

fn parse_basis(name: &str) -> Result<MeasurementBasis> {
    match name {
        "X" | "x" => Ok(MeasurementBasis::X),
        "Y" | "y" => Ok(MeasurementBasis::Y),
        "Z" | "z" => Ok(MeasurementBasis::Z),
        _ => Err(anyhow!("unsupported measurement basis '{}'", name)),
    }
}

fn parse_gate(name: &str) -> Result<ComplexValue> {
    match name.to_uppercase().as_str() {
        "X" => Ok(gate_x()),
        "Y" => Ok(gate_y()),
        "Z" => Ok(gate_z()),
        "H" => Ok(gate_h()),
        "SX" | "SQRT_X" => Ok(gate_sx()),
        _ => Err(anyhow!("unsupported gate_name '{}'", name)),
    }
}

/// Learn qubit detuning `ω_z`, relaxation rate `γ_1`, and asymmetric readout
/// error `(p(1|0), p(0|1))` directly from a JSON-compatible `HardwareDataset`
/// of raw bitstring shot counts using Dark Forest's `f64` adjoint solver.
pub fn learn_hardware_physics_from_dataset(
    dataset: &HardwareDataset,
    epochs: usize,
) -> Result<DiscoveredPhysicsReport> {
    if dataset.records.is_empty() {
        return Err(anyhow!("HardwareDataset has no records"));
    }

    let mut parsed = Vec::with_capacity(dataset.records.len());
    for rec in &dataset.records {
        let rho0 = parse_state(&rec.initial_state)?;
        let basis = parse_basis(&rec.basis)?;
        let c0 = *rec.counts.get("0").unwrap_or(&0);
        let c1 = *rec.counts.get("1").unwrap_or(&0);
        if c0 + c1 == 0 {
            return Err(anyhow!("ShotRecord has zero total counts"));
        }
        parsed.push((rho0, basis, rec.time_steps, vec![c0, c1]));
    }

    let wz = scalar(0.1);
    let raw_g1 = scalar(-1.5);
    let rm = SingleQubitReadoutModel::from_probs(0.12, 0.18)?;
    let mut params = vec![wz.clone(), raw_g1.clone()];
    params.extend(rm.parameters());
    let mut opt = AdamW::new(0.10, 0.9, 0.999, 1e-8, 0.0);

    let mut final_nll = 0.0f32;
    let n_records = parsed.len() as f32;
    for _ in 0..epochs.max(1) {
        opt.zero_grad(&params);
        let g1 = softplus(&raw_g1)?;
        let mut total_loss: Option<Value> = None;
        for (rho0, basis, steps, counts) in &parsed {
            let rho_t = if *steps == 0 {
                rho0.clone()
            } else {
                lindblad_evolve_adjoint(
                    rho0,
                    &[(wz.clone(), pauli_z())],
                    &[(g1.clone(), sigma_minus())],
                    dataset.dt,
                    *steps,
                )?
            };
            let ideal = measure_basis_probabilities(&rho_t, *basis)?;
            let noisy = rm.apply(&ideal)?;
            let nll = shot_nll_loss(&noisy, counts)?;
            total_loss = Some(match total_loss {
                None => nll,
                Some(acc) => acc.add(&nll)?,
            });
        }
        let loss = total_loss.unwrap().scale(1.0 / n_records)?;
        final_nll = loss.tensor().get(0);
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    let learned_g1 = softplus(&raw_g1)?.tensor().get(0);
    let (p10, p01) = rm.error_rates()?;
    Ok(DiscoveredPhysicsReport {
        backend_name: dataset.backend_name.clone(),
        omega_z: wz.tensor().get(0),
        gamma_1: learned_g1,
        readout_p10: p10,
        readout_p01: p01,
        final_nll,
        epochs,
    })
}

/// Synthesize a full-process 1-qubit gate (`X`, `Y`, `Z`, `H`, `SX`) that
/// maximizes **exact Haar-averaged gate fidelity** (Bowdrey 6-state theorem)
/// under a discovered hidden-TLS defect AND optional cryogenic line distortion
/// (`distortion_decay_r ∈ [0, 0.95)`), using Rayon-parallel `f64` driven adjoints.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_non_markovian_gate(
    ws: f32,
    we: f32,
    g_swap: f32,
    gs: f32,
    ge: f32,
    gate_name: &str,
    slices: usize,
    dt: f32,
    distortion_decay_r: f32,
    epochs: usize,
) -> Result<SynthesizedGatePulse> {
    let target_u = parse_gate(gate_name)?;
    let zi = pauli_string("ZI")?;
    let iz = pauli_string("IZ")?;
    let swap_op = pauli_string("XX")?
        .add(&pauli_string("YY")?)?
        .scale_real(0.5)?;
    let sm_i = pauli_string("-I")?;
    let i_sm = pauli_string("I-")?;
    let xi = pauli_string("XI")?;
    let yi = pauli_string("YI")?;

    let cardinal_se: Vec<ComplexValue> = cardinal_states_1q()
        .into_iter()
        .map(|rho_s| rho_s.kron(&state_zero()).unwrap())
        .collect();

    let total_t = (slices as f32) * dt;
    let init_amp = std::f32::consts::FRAC_PI_2 / total_t.max(1e-3);
    // 3-axis (I/Q microwave + flux detuning Z) control with smooth initialization
    let ux: Vec<Value> = (0..slices).map(|_| scalar(init_amp)).collect();
    let uy: Vec<Value> = (0..slices)
        .map(|s| {
            let phase = 2.0 * std::f32::consts::PI * (s as f32 + 0.5) / (slices as f32);
            scalar(0.15 * phase.sin())
        })
        .collect();
    let uz: Vec<Value> = (0..slices).map(|_| scalar(0.0)).collect();
    let mut params = Vec::with_capacity(3 * slices);
    params.extend(ux.clone());
    params.extend(uy.clone());
    params.extend(uz.clone());
    let mut opt = AdamW::new(0.15, 0.9, 0.999, 1e-8, 0.0);

    let use_distortion = distortion_decay_r > 1e-4;
    let r_clamped = distortion_decay_r.clamp(1e-4, 0.95);
    let raw_decay = scalar((r_clamped / (1.0 - r_clamped)).ln());

    let mut final_fid = 0.0f32;
    for _ in 0..epochs.max(1) {
        opt.zero_grad(&params);
        let px_awg = ControlPulse::new(xi.clone(), ux.clone());
        let py_awg = ControlPulse::new(yi.clone(), uy.clone());
        let pz_awg = ControlPulse::new(zi.clone(), uz.clone());

        let (px_qubit, py_qubit, pz_qubit) = if use_distortion {
            let kernel = exponential_distortion_kernel(&raw_decay, 4)?;
            (
                fir_filter_pulse(&px_awg, &kernel)?,
                fir_filter_pulse(&py_awg, &kernel)?,
                fir_filter_pulse(&pz_awg, &kernel)?,
            )
        } else {
            (px_awg.clone(), py_awg.clone(), pz_awg.clone())
        };

        let evolved_se = lindblad_evolve_driven_adjoint_batch(
            &cardinal_se,
            &[
                (scalar(ws), zi.clone()),
                (scalar(we), iz.clone()),
                (scalar(g_swap), swap_op.clone()),
            ],
            &[px_qubit, py_qubit, pz_qubit],
            &[(scalar(gs), sm_i.clone()), (scalar(ge), i_sm.clone())],
            dt,
            slices,
            2,
        )?;

        let evolved_s: Vec<ComplexValue> = evolved_se
            .iter()
            .map(|r| partial_trace_env(r, 2, 2))
            .collect::<Result<Vec<_>>>()?;

        let infid = gate_process_infidelity_1q(&evolved_s, &target_u)?;
        final_fid = 1.0 - infid.tensor().get(0);

        let reg = px_awg
            .smoothness_penalty()?
            .add(&py_awg.smoothness_penalty()?)?
            .add(&pz_awg.smoothness_penalty()?)?
            .scale(0.001)?;
        let loss = infid.add(&reg)?;
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    Ok(SynthesizedGatePulse {
        gate_name: gate_name.to_uppercase(),
        dt,
        slices,
        ux: ux.iter().map(|v| v.tensor().get(0)).collect(),
        uy: uy.iter().map(|v| v.tensor().get(0)).collect(),
        uz: uz.iter().map(|v| v.tensor().get(0)).collect(),
        average_gate_fidelity: final_fid,
        distortion_decay_r: if use_distortion { r_clamped } else { 0.0 },
    })
}
