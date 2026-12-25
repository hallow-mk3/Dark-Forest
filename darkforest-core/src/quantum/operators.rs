//! Standard quantum operators, multi-qubit Pauli strings, basis density matrices,
//! and parameterized Pauli-basis Hamiltonians.

use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use anyhow::{anyhow, Result};

/// Single-qubit identity `I`.
pub fn pauli_i() -> ComplexValue {
    ComplexValue::from_slices(vec![1.0, 0.0, 0.0, 1.0], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Single-qubit Pauli `X`.
pub fn pauli_x() -> ComplexValue {
    ComplexValue::from_slices(vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Single-qubit Pauli `Y`.
pub fn pauli_y() -> ComplexValue {
    ComplexValue::from_slices(vec![0.0; 4], vec![0.0, -1.0, 1.0, 0.0], vec![2, 2]).unwrap()
}

/// Single-qubit Pauli `Z`.
pub fn pauli_z() -> ComplexValue {
    ComplexValue::from_slices(vec![1.0, 0.0, 0.0, -1.0], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Lowering (relaxation) operator `σ- = |0><1|` used for T1 amplitude damping.
pub fn sigma_minus() -> ComplexValue {
    ComplexValue::from_slices(vec![0.0, 1.0, 0.0, 0.0], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Raising (thermal excitation) operator `σ+ = |1><0|`.
pub fn sigma_plus() -> ComplexValue {
    ComplexValue::from_slices(vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Single-qubit Hadamard gate `H`.
pub fn hadamard() -> ComplexValue {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    ComplexValue::from_slices(vec![s, s, s, -s], vec![0.0; 4], vec![2, 2]).unwrap()
}

/// Build a multi-qubit operator via Kronecker product from a string of symbols:
/// `'I'`, `'X'`, `'Y'`, `'Z'`, `'-'` (`σ-`), `'+'` (`σ+`).
///
/// Example: `pauli_string("ZZ")` constructs `Z ⊗ Z` (4×4 matrix).
pub fn pauli_string(spec: &str) -> Result<ComplexValue> {
    if spec.is_empty() {
        return Err(anyhow!("pauli_string requires a non-empty operator string"));
    }
    let mut ops = Vec::with_capacity(spec.len());
    for ch in spec.chars() {
        let op = match ch {
            'I' | 'i' => pauli_i(),
            'X' | 'x' => pauli_x(),
            'Y' | 'y' => pauli_y(),
            'Z' | 'z' => pauli_z(),
            '-' => sigma_minus(),
            '+' => sigma_plus(),
            _ => return Err(anyhow!("unknown operator symbol '{}' in pauli_string", ch)),
        };
        ops.push(op);
    }
    let mut acc = ops[0].clone();
    for op in &ops[1..] {
        acc = acc.kron(op)?;
    }
    Ok(acc)
}

/// Construct a pure-state density matrix `ρ = |ψ><ψ|` from normalized ket amplitudes.
pub fn density_from_ket(re: &[f32], im: &[f32]) -> Result<ComplexValue> {
    if re.len() != im.len() || re.is_empty() {
        return Err(anyhow!("ket real and imag slices must have equal non-empty length"));
    }
    let d = re.len();
    let norm_sq: f32 = re.iter().zip(im.iter()).map(|(&a, &b)| a * a + b * b).sum();
    if norm_sq <= 1e-12 {
        return Err(anyhow!("cannot form density matrix from zero-norm ket"));
    }
    let inv_norm = 1.0 / norm_sq;
    let mut rho_re = vec![0.0f32; d * d];
    let mut rho_im = vec![0.0f32; d * d];
    for i in 0..d {
        for j in 0..d {
            // (re_i + i im_i) * (re_j - i im_j)
            rho_re[i * d + j] = (re[i] * re[j] + im[i] * im[j]) * inv_norm;
            rho_im[i * d + j] = (im[i] * re[j] - re[i] * im[j]) * inv_norm;
        }
    }
    ComplexValue::from_slices(rho_re, rho_im, vec![d, d])
}

/// Density matrix `|0><0|`.
pub fn state_zero() -> ComplexValue {
    density_from_ket(&[1.0, 0.0], &[0.0, 0.0]).unwrap()
}

/// Density matrix `|1><1|`.
pub fn state_one() -> ComplexValue {
    density_from_ket(&[0.0, 1.0], &[0.0, 0.0]).unwrap()
}

/// Density matrix `|+><+|` where `|+> = (|0> + |1>) / sqrt(2)`.
pub fn state_plus() -> ComplexValue {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    density_from_ket(&[s, s], &[0.0, 0.0]).unwrap()
}

/// Density matrix `|-><-|` where `|-> = (|0> - |1>) / sqrt(2)`.
pub fn state_minus() -> ComplexValue {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    density_from_ket(&[s, -s], &[0.0, 0.0]).unwrap()
}

/// Density matrix `|+i><+i|` where `|+i> = (|0> + i|1>) / sqrt(2)`.
pub fn state_plus_i() -> ComplexValue {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    density_from_ket(&[s, 0.0], &[0.0, s]).unwrap()
}

/// Density matrix `|-i><-i|` where `|-i> = (|0> - i|1>) / sqrt(2)`.
pub fn state_minus_i() -> ComplexValue {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    density_from_ket(&[s, 0.0], &[0.0, -s]).unwrap()
}

/// Maximally mixed density matrix `I_d / d`.
pub fn maximally_mixed(dim: usize) -> ComplexValue {
    let mut re = vec![0.0f32; dim * dim];
    let val = 1.0 / (dim as f32);
    for i in 0..dim {
        re[i * dim + i] = val;
    }
    ComplexValue::from_slices(re, vec![0.0; dim * dim], vec![dim, dim]).unwrap()
}

/// Parameterized Hamiltonian in a Hermitian operator basis:
/// `H(θ) = Σ_k θ_k P_k`, where each `θ_k` is a learnable scalar `Value`.
pub struct PauliHamiltonian {
    pub terms: Vec<(Value, ComplexValue)>,
}

impl PauliHamiltonian {
    pub fn new(terms: Vec<(Value, ComplexValue)>) -> Self {
        Self { terms }
    }

    /// Assemble the differentiable Hamiltonian matrix `H = Σ_k θ_k P_k`.
    pub fn build(&self) -> Result<ComplexValue> {
        if self.terms.is_empty() {
            return Err(anyhow!("PauliHamiltonian requires at least one term"));
        }
        let mut iter = self.terms.iter();
        let (first_coeff, first_op) = iter.next().unwrap();
        let mut acc = first_op.scale_real_val(first_coeff)?;
        for (coeff, op) in iter {
            let term = op.scale_real_val(coeff)?;
            acc = acc.add(&term)?;
        }
        Ok(acc)
    }
}
