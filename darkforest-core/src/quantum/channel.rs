//! Differentiable discrete-time quantum channels in Kraus representation:
//!
//! `E(ρ) = Σ_k K_k ρ K_k†`
//!
//! Includes standard single-qubit noise models (amplitude damping / T1,
//! phase damping / T_phi, depolarizing) and trace-preservation penalties
//! for learning unconstrained CPTP noise channels from hardware data.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::ops::{one_minus, sqrt_safe};
use crate::quantum::operators::{pauli_i, pauli_x, pauli_y, pauli_z, sigma_minus};
use anyhow::{anyhow, Result};

/// Apply a Kraus channel `E(ρ) = Σ_k K_k ρ K_k†`.
pub fn apply_kraus(rho: &ComplexValue, kraus_ops: &[ComplexValue]) -> Result<ComplexValue> {
    if kraus_ops.is_empty() {
        return Err(anyhow!("apply_kraus requires at least one Kraus operator"));
    }
    let mut iter = kraus_ops.iter();
    let k0 = iter.next().unwrap();
    let mut acc = k0.matmul(rho)?.matmul(&k0.dagger()?)?;
    for k in iter {
        let term = k.matmul(rho)?.matmul(&k.dagger()?)?;
        acc = acc.add(&term)?;
    }
    Ok(acc)
}

/// Trace-preservation (completeness) violation penalty:
/// `|| Σ_k K_k† K_k - I ||_F^2`.
/// Equals zero iff the Kraus map is trace-preserving (CPTP).
pub fn cptp_penalty(kraus_ops: &[ComplexValue]) -> Result<Value> {
    if kraus_ops.is_empty() {
        return Err(anyhow!("cptp_penalty requires at least one Kraus operator"));
    }
    let dim = kraus_ops[0].shape()[0];
    let mut iter = kraus_ops.iter();
    let k0 = iter.next().unwrap();
    let mut sum = k0.dagger()?.matmul(k0)?;
    for k in iter {
        let term = k.dagger()?.matmul(k)?;
        sum = sum.add(&term)?;
    }
    let eye = ComplexValue::eye(dim);
    sum.sub(&eye)?.frobenius_norm_sq()
}

/// Differentiable single-qubit amplitude damping (T1 relaxation) Kraus operators
/// for damping probability `gamma` in `(0, 1)`:
/// - `K_0 = |0><0| + sqrt(1 - γ) |1><1|`
/// - `K_1 = sqrt(γ) |0><1|`
pub fn amplitude_damping_kraus(gamma: &Value) -> Result<Vec<ComplexValue>> {
    let sqrt_g = sqrt_safe(gamma)?;
    let sqrt_1mg = sqrt_safe(&one_minus(gamma)?)?;

    let p0 = ComplexValue::from_slices(vec![1.0, 0.0, 0.0, 0.0], vec![0.0; 4], vec![2, 2])?;
    let p1 = ComplexValue::from_slices(vec![0.0, 0.0, 0.0, 1.0], vec![0.0; 4], vec![2, 2])?;

    let k0 = p0.add(&p1.scale_real_val(&sqrt_1mg)?)?;
    let k1 = sigma_minus().scale_real_val(&sqrt_g)?;
    Ok(vec![k0, k1])
}

/// Differentiable single-qubit phase damping (pure dephasing) Kraus operators
/// for dephasing probability `lambda` in `(0, 1)`:
/// - `K_0 = |0><0| + sqrt(1 - λ) |1><1|`
/// - `K_1 = sqrt(λ) |1><1|`
pub fn phase_damping_kraus(lambda: &Value) -> Result<Vec<ComplexValue>> {
    let sqrt_l = sqrt_safe(lambda)?;
    let sqrt_1ml = sqrt_safe(&one_minus(lambda)?)?;

    let p0 = ComplexValue::from_slices(vec![1.0, 0.0, 0.0, 0.0], vec![0.0; 4], vec![2, 2])?;
    let p1 = ComplexValue::from_slices(vec![0.0, 0.0, 0.0, 1.0], vec![0.0; 4], vec![2, 2])?;

    let k0 = p0.add(&p1.scale_real_val(&sqrt_1ml)?)?;
    let k1 = p1.scale_real_val(&sqrt_l)?;
    Ok(vec![k0, k1])
}

/// Differentiable single-qubit depolarizing channel Kraus operators for error
/// probability `p` in `(0, 1)`:
/// `E(ρ) = (1 - p) ρ + (p / 3)(X ρ X + Y ρ Y + Z ρ Z)`.
pub fn depolarizing_kraus(p: &Value) -> Result<Vec<ComplexValue>> {
    let w_i = sqrt_safe(&one_minus(p)?)?;
    let w_xyz = sqrt_safe(&p.scale(1.0 / 3.0)?)?;
    Ok(vec![
        pauli_i().scale_real_val(&w_i)?,
        pauli_x().scale_real_val(&w_xyz)?,
        pauli_y().scale_real_val(&w_xyz)?,
        pauli_z().scale_real_val(&w_xyz)?,
    ])
}
