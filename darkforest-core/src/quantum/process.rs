//! Full Quantum Process / Exact Haar-Averaged Gate Fidelity for 1-Qubit Gates.
//!
//! Uses the exact 6-state Bowdrey theorem (Bowdrey et al., Phys. Lett. A 294, 258):
//! for any CPTP quantum channel `E` and target 1-qubit unitary `U`, the exact
//! Haar-averaged gate fidelity over all pure states on the Bloch sphere equals
//! the average fidelity over the 6 axial Pauli eigenstates:
//!
//! `F_avg(E, U) = (1 / 6) Σ_{k=1..6} Re(Tr(U ρ_k U† · E(ρ_k)))`
//!
//! Optimizing `1 - F_avg` synthesizes a **true quantum gate** (valid for arbitrary
//! unknown input states, not just a single `|0> -> |1>` state transfer) even in
//! the presence of hidden TLS defects and cryogenic line distortion.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::ops::one_minus;
use crate::quantum::operators::{
    hadamard, pauli_x, pauli_y, pauli_z, state_minus, state_minus_i, state_one, state_plus,
    state_plus_i, state_zero,
};
use anyhow::{anyhow, Result};

/// The 6 axial Pauli eigenstates `{|0>, |1>, |+>, |->, |+i>, |-i>}` forming a
/// 1-qubit spherical 2-design for exact Haar-averaged gate fidelity.
pub fn cardinal_states_1q() -> Vec<ComplexValue> {
    vec![
        state_zero(),
        state_one(),
        state_plus(),
        state_minus(),
        state_plus_i(),
        state_minus_i(),
    ]
}

/// Target 1-qubit `X` gate unitary.
pub fn gate_x() -> ComplexValue {
    pauli_x()
}

/// Target 1-qubit `Y` gate unitary.
pub fn gate_y() -> ComplexValue {
    pauli_y()
}

/// Target 1-qubit `Z` gate unitary.
pub fn gate_z() -> ComplexValue {
    pauli_z()
}

/// Target 1-qubit Hadamard `H` gate unitary.
pub fn gate_h() -> ComplexValue {
    hadamard()
}

/// Target 1-qubit `SX = √X` gate unitary: `0.5 * ((1+i)I + (1-i)X)`.
pub fn gate_sx() -> ComplexValue {
    ComplexValue::from_slices(
        vec![0.5, 0.5, 0.5, 0.5],
        vec![0.5, -0.5, -0.5, 0.5],
        vec![2, 2],
    )
    .unwrap()
}

/// Target 1-qubit `RX(θ) = exp(-i θ X / 2)` gate unitary.
pub fn gate_rx(theta: f32) -> ComplexValue {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    ComplexValue::from_slices(vec![c, 0.0, 0.0, c], vec![0.0, -s, -s, 0.0], vec![2, 2]).unwrap()
}

/// Target 1-qubit `RY(θ) = exp(-i θ Y / 2)` gate unitary.
pub fn gate_ry(theta: f32) -> ComplexValue {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    ComplexValue::from_slices(vec![c, -s, s, c], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Target 1-qubit `RZ(θ) = exp(-i θ Z / 2)` gate unitary.
pub fn gate_rz(theta: f32) -> ComplexValue {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    ComplexValue::from_slices(vec![c, 0.0, 0.0, c], vec![-s, 0.0, 0.0, s], vec![2, 2]).unwrap()
}

/// Precompute the 6 ideal target density matrices `U ρ_k U†` for `cardinal_states_1q()`.
pub fn target_cardinal_states_1q(target_unitary: &ComplexValue) -> Result<Vec<ComplexValue>> {
    let u_dag = target_unitary.dagger()?;
    let mut out = Vec::with_capacity(6);
    for rho in cardinal_states_1q() {
        out.push(target_unitary.matmul(&rho)?.matmul(&u_dag)?);
    }
    Ok(out)
}

/// Exact differentiable Haar-averaged 1-qubit gate fidelity `F_avg(E, U) ∈ [0, 1]`
/// given the 6 evolved output states `[E(|0>), E(|1>), E(|+>), E(|->), E(|+i>), E(|-i>)]`
/// and the target unitary `U`.
pub fn average_gate_fidelity_1q(
    evolved_states: &[ComplexValue],
    target_unitary: &ComplexValue,
) -> Result<Value> {
    if evolved_states.len() != 6 {
        return Err(anyhow!(
            "average_gate_fidelity_1q expects 6 evolved cardinal states, got {}",
            evolved_states.len()
        ));
    }
    let targets = target_cardinal_states_1q(target_unitary)?;
    let mut acc = evolved_states[0].expectation(&targets[0])?;
    for (pred, tgt) in evolved_states[1..].iter().zip(&targets[1..]) {
        acc = acc.add(&pred.expectation(tgt)?)?;
    }
    acc.scale(1.0 / 6.0)
}

/// Exact differentiable 1-qubit gate process infidelity `1 - F_avg(E, U)`.
pub fn gate_process_infidelity_1q(
    evolved_states: &[ComplexValue],
    target_unitary: &ComplexValue,
) -> Result<Value> {
    let fid = average_gate_fidelity_1q(evolved_states, target_unitary)?;
    one_minus(&fid)
}
