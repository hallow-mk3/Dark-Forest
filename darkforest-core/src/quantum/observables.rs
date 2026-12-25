//! Quantum observables, fidelity/distance metrics, and tomographic loss functions.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::quantum::ops::pow2;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Hilbert-Schmidt (Frobenius) squared distance between two density matrices:
/// `L = ||ρ_pred - ρ_target||_F^2`.
pub fn hilbert_schmidt_loss(pred: &ComplexValue, target: &ComplexValue) -> Result<Value> {
    pred.sub(target)?.frobenius_norm_sq()
}

/// Squared error between a predicted scalar observable `Value` and a measured float target.
pub fn scalar_mse(pred: &Value, target: f32) -> Result<Value> {
    let target_val = Value::leaf(Tensor::from_vec_device(
        vec![target],
        pred.shape(),
        pred.tensor().device.clone(),
    )?);
    let diff = pred.sub(&target_val)?;
    pow2(&diff)?.sum()
}

/// Mean squared error over a slice of predicted scalar expectation `Value`s
/// and experimental target floats.
pub fn expectation_mse_loss(preds: &[Value], targets: &[f32]) -> Result<Value> {
    if preds.len() != targets.len() || preds.is_empty() {
        return Err(anyhow!(
            "expectation_mse_loss requires non-empty equal-length slices, got {} vs {}",
            preds.len(),
            targets.len()
        ));
    }
    let mut acc = scalar_mse(&preds[0], targets[0])?;
    for (p, &t) in preds[1..].iter().zip(&targets[1..]) {
        acc = acc.add(&scalar_mse(p, t)?)?;
    }
    acc.scale(1.0 / (preds.len() as f32))
}
