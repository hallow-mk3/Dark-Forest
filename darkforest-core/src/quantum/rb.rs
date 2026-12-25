//! Universal Multi-Gate Neural Quantum Compiler & Non-Markovian Randomized
//! Benchmarking (RB) under Persistent Hidden-TLS Defects.
//!
//! Real quantum circuits execute deep sequences of gates `G_1 -> G_2 -> ... -> G_L`
//! without resetting unobserved environmental TLS defects between gates. Any pulse
//! that leaves residual excitation entangled with the hidden TLS causes coherent
//! non-Markovian error buildup across circuit depth.
//!
//! `UniversalGateCompiler` is a single gate-conditioned Rust MLP that compiles
//! the universal 1-qubit gate set `{X, Y, H, SX}` on-the-fly in ~30 µs for any
//! drifting TLS defect `(ω_S, ω_E, g_swap)`. `evaluate_non_markovian_sequence`
//! evolves the **continuous joint 4×4 Qubit ⊗ TLS state `ρ_{SE}`** across the
//! entire deep circuit without resetting the TLS, measuring true depth-`L`
//! Randomized Benchmarking survival fidelity and Error Per Gate (EPG).

use crate::autograd::{no_grad, Value};
use crate::quantum::adjoint::lindblad_evolve_driven_adjoint;
use crate::quantum::complex::ComplexValue;
use crate::quantum::neural_quantum::{select_scalar, tanh_val, QuantumMLP, QuantumMLPSnapshot};
use crate::quantum::non_markovian::partial_trace_env;
use crate::quantum::operators::{pauli_string, state_zero};
use crate::quantum::process::{gate_h, gate_sx, gate_x, gate_y};
use crate::quantum::pulse::ControlPulse;
use crate::tensor::Tensor;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Supported 1-qubit gates in the universal gate-conditioned compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeGate {
    X = 0,
    Y = 1,
    H = 2,
    SX = 3,
}

impl NativeGate {
    pub const ALL: [NativeGate; 4] = [NativeGate::X, NativeGate::Y, NativeGate::H, NativeGate::SX];

    pub fn name(&self) -> &'static str {
        match self {
            NativeGate::X => "X",
            NativeGate::Y => "Y",
            NativeGate::H => "H",
            NativeGate::SX => "SX",
        }
    }

    pub fn unitary(&self) -> ComplexValue {
        match self {
            NativeGate::X => gate_x(),
            NativeGate::Y => gate_y(),
            NativeGate::H => gate_h(),
            NativeGate::SX => gate_sx(),
        }
    }

    pub fn one_hot(&self) -> [f32; 4] {
        let mut v = [0.0f32; 4];
        v[*self as usize] = 1.0;
        v
    }
}

/// Serializable checkpoint for `UniversalGateCompiler`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalCompilerCheckpoint {
    pub slices: usize,
    pub max_amp: f32,
    pub net: QuantumMLPSnapshot,
}

/// Single gate-conditioned neural compiler mapping
/// `[gate_one_hot(4), ω_S, ω_E, g_swap]` (7 inputs) -> `3 * slices` control
/// amplitudes `(u_x, u_y, u_z)` for any gate in `{X, Y, H, SX}`.
#[derive(Clone)]
pub struct UniversalGateCompiler {
    pub net: QuantumMLP,
    pub slices: usize,
    pub max_amp: f32,
}

impl UniversalGateCompiler {
    pub fn new(hidden_dim: usize, slices: usize, max_amp: f32, seed: u64) -> Result<Self> {
        let net = QuantumMLP::new(7, hidden_dim, 3 * slices, seed)?;
        Ok(Self {
            net,
            slices,
            max_amp,
        })
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.net.parameters()
    }

    /// Compile a 3-axis `(ux, uy, uz)` pulse for `gate` on a qubit coupled to a
    /// hidden TLS defect `(ws, we, g_swap)`.
    pub fn compile_gate(
        &self,
        gate: NativeGate,
        ws: f32,
        we: f32,
        g_swap: f32,
        op_x: ComplexValue,
        op_y: ComplexValue,
        op_z: ComplexValue,
    ) -> Result<(ControlPulse, ControlPulse, ControlPulse)> {
        let oh = gate.one_hot();
        let feat = vec![oh[0], oh[1], oh[2], oh[3], ws, we, g_swap];
        let x = Value::leaf(Tensor::from_vec(feat, vec![1, 7])?);
        let raw = self.net.forward(&x)?;
        let bounded = tanh_val(&raw)?.scale(self.max_amp)?;

        let mut ux = Vec::with_capacity(self.slices);
        let mut uy = Vec::with_capacity(self.slices);
        let mut uz = Vec::with_capacity(self.slices);
        for s in 0..self.slices {
            ux.push(select_scalar(&bounded, s)?);
            uy.push(select_scalar(&bounded, self.slices + s)?);
            uz.push(select_scalar(&bounded, 2 * self.slices + s)?);
        }

        Ok((
            ControlPulse::new(op_x, ux),
            ControlPulse::new(op_y, uy),
            ControlPulse::new(op_z, uz),
        ))
    }

    pub fn to_json(&self) -> Result<String> {
        let ckpt = UniversalCompilerCheckpoint {
            slices: self.slices,
            max_amp: self.max_amp,
            net: self.net.snapshot(),
        };
        Ok(serde_json::to_string_pretty(&ckpt)?)
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let ckpt: UniversalCompilerCheckpoint = serde_json::from_str(json)?;
        Ok(Self {
            net: QuantumMLP::from_snapshot(&ckpt.net)?,
            slices: ckpt.slices,
            max_amp: ckpt.max_amp,
        })
    }
}

/// Generate a deterministic random sequence of `depth` gates from `{X, Y, H, SX}`.
pub fn sample_rb_sequence(depth: usize, seed: u64) -> Vec<NativeGate> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut seq = Vec::with_capacity(depth);
    for _ in 0..depth {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let idx = (z as usize) % NativeGate::ALL.len();
        seq.push(NativeGate::ALL[idx]);
    }
    seq
}

/// Naive textbook constant-amplitude resonant pulse for each native gate
/// (ignores both detuning drift and hidden-TLS backflow).
pub fn naive_gate_pulses(
    gate: NativeGate,
    slices: usize,
    dt: f32,
    op_x: ComplexValue,
    op_y: ComplexValue,
    op_z: ComplexValue,
) -> (ControlPulse, ControlPulse, ControlPulse) {
    let total_t = (slices as f32) * dt;
    let scalar = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());
    let (ax, ay, az) = match gate {
        NativeGate::X => (std::f32::consts::FRAC_PI_2 / total_t, 0.0, 0.0),
        NativeGate::Y => (0.0, std::f32::consts::FRAC_PI_2 / total_t, 0.0),
        NativeGate::SX => (std::f32::consts::FRAC_PI_4 / total_t, 0.0, 0.0),
        NativeGate::H => {
            // H = exp(-i π/2 (X + Z)/√2) up to global phase
            let amp = std::f32::consts::FRAC_PI_2 / (total_t * std::f32::consts::SQRT_2);
            (amp, 0.0, amp)
        }
    };
    (
        ControlPulse::new(op_x, (0..slices).map(|_| scalar(ax)).collect()),
        ControlPulse::new(op_y, (0..slices).map(|_| scalar(ay)).collect()),
        ControlPulse::new(op_z, (0..slices).map(|_| scalar(az)).collect()),
    )
}

/// Evolve a deep sequence of gates `seq` continuously on the **persistent 4×4
/// Qubit ⊗ Hidden-TLS hardware** (WITHOUT resetting the TLS between gates!),
/// returning the final state fidelity `<ψ_ideal| Tr_E[ρ_{SE}(L)] |ψ_ideal>`
/// starting from `|0>_S ⊗ |0>_E`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_non_markovian_sequence<F>(
    seq: &[NativeGate],
    ws: f32,
    we: f32,
    g_swap: f32,
    gs: f32,
    ge: f32,
    slices: usize,
    dt: f32,
    mut pulse_provider: F,
) -> Result<f32>
where
    F: FnMut(NativeGate) -> (ControlPulse, ControlPulse, ControlPulse),
{
    let zi = pauli_string("ZI")?;
    let iz = pauli_string("IZ")?;
    let swap_op = pauli_string("XX")?
        .add(&pauli_string("YY")?)?
        .scale_real(0.5)?;
    let sm_i = pauli_string("-I")?;
    let i_sm = pauli_string("I-")?;
    let scalar = |v: f32| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap());

    let fid = no_grad(|| {
        // Track ideal target pure state ρ_ideal = U_seq |0><0| U_seq†
        let mut rho_ideal = state_zero();
        // Track continuous noisy joint state ρ_{SE} (TLS is NEVER reset between gates!)
        let mut rho_se = state_zero().kron(&state_zero()).unwrap();

        for &gate in seq {
            let u = gate.unitary();
            rho_ideal = u.matmul(&rho_ideal).unwrap().matmul(&u.dagger().unwrap()).unwrap();

            let (px, py, pz) = pulse_provider(gate);
            rho_se = lindblad_evolve_driven_adjoint(
                &rho_se,
                &[
                    (scalar(ws), zi.clone()),
                    (scalar(we), iz.clone()),
                    (scalar(g_swap), swap_op.clone()),
                ],
                &[px, py, pz],
                &[(scalar(gs), sm_i.clone()), (scalar(ge), i_sm.clone())],
                dt,
                slices,
                2,
            )
            .unwrap();
        }

        let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
        rho_s.expectation(&rho_ideal).unwrap().tensor().get(0)
    });

    Ok(fid)
}

/// Estimate Effective Error Per Gate (EPG) from a depth-`L` RB survival fidelity
/// `F(L)` using the standard depolarizing RB relation `F(L) = 0.5 + 0.5 * p^L`,
/// giving `EPG = (1 - p) / 2`.
pub fn estimate_epg_from_survival(fidelity_at_depth: f32, depth: usize) -> f32 {
    if depth == 0 {
        return 0.0;
    }
    let depolar_signal = ((fidelity_at_depth - 0.5) * 2.0).clamp(1e-6, 1.0);
    let p = depolar_signal.powf(1.0 / (depth as f32));
    0.5 * (1.0 - p)
}
