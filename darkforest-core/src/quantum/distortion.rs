//! Differentiable cryogenic control-line distortion (FIR & exponential IIR-truncated
//! transfer functions) for superconducting/trapped-ion AWG pulse shaping.
//!
//! Real dilution-refrigerator coax lines and bias-tees low-pass and ring control
//! pulses before they reach the qubit:
//!
//! `u_qubit[n] = Σ_{k=0}^{min(n, L-1)} h[k] · u_awg[n - k]`
//!
//! Because both the AWG waveform `u_awg` and the transfer kernel `h` are `Value`
//! nodes, Dark Forest can:
//! 1. **Learn unknown cryogenic line distortion** jointly with qubit/TLS physics, and
//! 2. **Automatically pre-distort** optimal control pulses so `u_qubit(t)` cancels
//!    both the line filter and hidden TLS defects simultaneously.

use crate::autograd::Value;
use crate::quantum::ops::{div_scalar_val, sigmoid};
use crate::quantum::pulse::ControlPulse;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Apply a differentiable causal FIR filter `kernel[0..L]` to a `ControlPulse`:
///
/// `u_out[n] = Σ_{k=0}^{min(n, L-1)} kernel[k] * u_in[n - k]`
pub fn fir_filter_pulse(pulse: &ControlPulse, kernel: &[Value]) -> Result<ControlPulse> {
    if kernel.is_empty() {
        return Err(anyhow!("fir_filter_pulse requires a non-empty kernel"));
    }
    let n_slices = pulse.amplitudes.len();
    let mut filtered = Vec::with_capacity(n_slices);
    for n in 0..n_slices {
        let max_k = kernel.len().min(n + 1);
        let mut acc = pulse.amplitudes[n].mul(&kernel[0])?;
        for k in 1..max_k {
            let term = pulse.amplitudes[n - k].mul(&kernel[k])?;
            acc = acc.add(&term)?;
        }
        filtered.push(acc);
    }
    Ok(ControlPulse::new(pulse.operator.clone(), filtered))
}

/// Build a unit-DC-gain differentiable 1-pole exponential cryogenic line filter
/// kernel of length `len` from an unconstrained scalar parameter `raw_decay`:
///
/// `r = sigmoid(raw_decay) ∈ (0, 1)`, `h[k] = r^k / Σ_{j=0}^{len-1} r^j`.
///
/// Smaller `r` approaches an ideal distortionless line (`h ≈ [1, 0, ...]`);
/// larger `r` models stronger low-pass / exponential tail distortion.
pub fn exponential_distortion_kernel(raw_decay: &Value, len: usize) -> Result<Vec<Value>> {
    if len == 0 {
        return Err(anyhow!("exponential_distortion_kernel requires len >= 1"));
    }
    let r = sigmoid(raw_decay)?;
    let one = Value::leaf(Tensor::from_vec(vec![1.0], vec![1])?);

    let mut raw_weights = Vec::with_capacity(len);
    raw_weights.push(one.clone());
    let mut cur = one;
    for _ in 1..len {
        cur = cur.mul(&r)?;
        raw_weights.push(cur.clone());
    }

    let mut norm = raw_weights[0].clone();
    for w in &raw_weights[1..] {
        norm = norm.add(w)?;
    }

    let mut kernel = Vec::with_capacity(len);
    for w in &raw_weights {
        kernel.push(div_scalar_val(w, &norm)?);
    }
    Ok(kernel)
}
