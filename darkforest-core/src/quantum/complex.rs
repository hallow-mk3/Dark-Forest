//! Complex-valued differentiable tensors (`ComplexValue`) and Wirtinger autograd.
//!
//! A `ComplexValue` represents `Z = A + iB` using two real-valued autograd `Value`
//! nodes `(re, im)`. For any real-valued scalar loss `L(Z, Z*)`, reverse-mode
//! backpropagation accumulates Euclidean gradients `(dL/dA, dL/dB)` on `re` and `im`,
//! from which the exact Wirtinger derivatives are directly available:
//!
//! - `dL/dZ  = 0.5 * (dL/dA - i * dL/dB)`
//! - `dL/dZ* = 0.5 * (dL/dA + i * dL/dB)` (steepest descent direction is `-2 * dL/dZ*`)

use crate::autograd::Value;
use crate::quantum::ops::{div_scalar_val, kron_2d, mul_scalar_val, pow2, trace_2d};
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Wirtinger derivatives of a real-valued scalar loss `L` with respect to a
/// complex tensor `Z = A + iB` and its complex conjugate `Z* = A - iB`.
#[derive(Debug, Clone)]
pub struct WirtingerGrad {
    /// Real part of `dL/dZ = 0.5 * (dL/dA - i * dL/dB)`
    pub dz_re: Vec<f32>,
    /// Imaginary part of `dL/dZ = 0.5 * (dL/dA - i * dL/dB)`
    pub dz_im: Vec<f32>,
    /// Real part of `dL/dZ* = 0.5 * (dL/dA + i * dL/dB)`
    pub dz_conj_re: Vec<f32>,
    /// Imaginary part of `dL/dZ* = 0.5 * (dL/dA + i * dL/dB)`
    pub dz_conj_im: Vec<f32>,
}

/// Complex-valued differentiable tensor `Z = re + i * im`.
#[derive(Clone)]
pub struct ComplexValue {
    pub re: Value,
    pub im: Value,
}

impl ComplexValue {
    /// Wrap two existing `Value` nodes (must have matching shapes).
    pub fn new(re: Value, im: Value) -> Result<Self> {
        if re.shape() != im.shape() {
            return Err(anyhow!(
                "ComplexValue real and imag shapes must match: {:?} vs {:?}",
                re.shape(),
                im.shape()
            ));
        }
        Ok(Self { re, im })
    }

    /// Create a leaf `ComplexValue` from real and imaginary `Vec<f32>` buffers.
    pub fn from_slices(re: Vec<f32>, im: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        let re_val = Value::leaf(Tensor::from_vec(re, shape.clone())?);
        let im_val = Value::leaf(Tensor::from_vec(im, shape)?);
        Self::new(re_val, im_val)
    }

    /// Create a purely real `ComplexValue` (`im = 0`).
    pub fn from_real(re: Value) -> Self {
        let shape = re.shape();
        let dev = re.tensor().device.clone();
        let im = Value::leaf(Tensor::zeros_device(shape, dev));
        Self { re, im }
    }

    /// Create a zero-initialized complex tensor of the given shape.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let re = Value::leaf(Tensor::zeros(shape.clone()));
        let im = Value::leaf(Tensor::zeros(shape));
        Self { re, im }
    }

    /// Create the `n x n` complex identity matrix `I_n`.
    pub fn eye(n: usize) -> Self {
        let mut re = vec![0.0f32; n * n];
        for i in 0..n {
            re[i * n + i] = 1.0;
        }
        let im = vec![0.0f32; n * n];
        Self::from_slices(re, im, vec![n, n]).unwrap()
    }

    pub fn shape(&self) -> Vec<usize> {
        self.re.shape()
    }

    pub fn numel(&self) -> usize {
        self.re.numel()
    }

    pub fn re_vec(&self) -> Vec<f32> {
        self.re.tensor().to_vec()
    }

    pub fn im_vec(&self) -> Vec<f32> {
        self.im.tensor().to_vec()
    }

    /// Return both underlying real `Value` leaves for use with `AdamW` / `SGD`.
    pub fn parameters(&self) -> Vec<Value> {
        vec![self.re.clone(), self.im.clone()]
    }

    pub fn zero_grad(&self) {
        self.re.zero_grad();
        self.im.zero_grad();
    }

    /// Compute exact Wirtinger gradients `dL/dZ` and `dL/dZ*` after `.backward()`.
    pub fn wirtinger_grad(&self) -> WirtingerGrad {
        let ga = self.re.grad();
        let gb = self.im.grad();
        let dz_re: Vec<f32> = ga.iter().map(|&a| 0.5 * a).collect();
        let dz_im: Vec<f32> = gb.iter().map(|&b| -0.5 * b).collect();
        let dz_conj_re = dz_re.clone();
        let dz_conj_im: Vec<f32> = gb.iter().map(|&b| 0.5 * b).collect();
        WirtingerGrad {
            dz_re,
            dz_im,
            dz_conj_re,
            dz_conj_im,
        }
    }

    // -----------------------------------------------------------------------
    // Complex linear algebra (differentiable)
    // -----------------------------------------------------------------------

    /// Complex addition: `(A + iB) + (C + iD)`.
    pub fn add(&self, other: &ComplexValue) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.re.add(&other.re)?,
            im: self.im.add(&other.im)?,
        })
    }

    /// Complex subtraction: `(A + iB) - (C + iD)`.
    pub fn sub(&self, other: &ComplexValue) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.re.sub(&other.re)?,
            im: self.im.sub(&other.im)?,
        })
    }

    /// Negation: `-Z`.
    pub fn neg(&self) -> Result<ComplexValue> {
        self.scale_real(-1.0)
    }

    /// Multiply by a constant real scalar `alpha`.
    pub fn scale_real(&self, alpha: f32) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.re.scale(alpha)?,
            im: self.im.scale(alpha)?,
        })
    }

    /// Multiply by a differentiable real scalar `Value` (`numel == 1`).
    pub fn scale_real_val(&self, alpha: &Value) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: mul_scalar_val(&self.re, alpha)?,
            im: mul_scalar_val(&self.im, alpha)?,
        })
    }

    /// Divide by a differentiable real scalar `Value` (`numel == 1`).
    pub fn div_real_val(&self, denom: &Value) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: div_scalar_val(&self.re, denom)?,
            im: div_scalar_val(&self.im, denom)?,
        })
    }

    /// Multiply by the imaginary unit `i`: `i(A + iB) = -B + iA`.
    pub fn mul_i(&self) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.im.scale(-1.0)?,
            im: self.re.clone(),
        })
    }

    /// Multiply by `-i`: `-i(A + iB) = B - iA`.
    pub fn mul_neg_i(&self) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.im.clone(),
            im: self.re.scale(-1.0)?,
        })
    }

    /// Complex conjugate: `Z* = A - iB`.
    pub fn conj(&self) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.re.clone(),
            im: self.im.scale(-1.0)?,
        })
    }

    /// Transpose of last two dimensions: `Z^T = A^T + i B^T`.
    pub fn transpose(&self) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.re.transpose_last_two()?,
            im: self.im.transpose_last_two()?,
        })
    }

    /// Hermitian adjoint (conjugate transpose): `Z† = A^T - i B^T`.
    pub fn dagger(&self) -> Result<ComplexValue> {
        Ok(ComplexValue {
            re: self.re.transpose_last_two()?,
            im: self.im.transpose_last_two()?.scale(-1.0)?,
        })
    }

    /// Elementwise complex multiplication: `(A + iB) ⊙ (C + iD)`.
    pub fn mul(&self, other: &ComplexValue) -> Result<ComplexValue> {
        let ac = self.re.mul(&other.re)?;
        let bd = self.im.mul(&other.im)?;
        let ad = self.re.mul(&other.im)?;
        let bc = self.im.mul(&other.re)?;
        Ok(ComplexValue {
            re: ac.sub(&bd)?,
            im: ad.add(&bc)?,
        })
    }

    /// Complex matrix multiplication: `(A + iB)(C + iD) = (AC - BD) + i(AD + BC)`.
    pub fn matmul(&self, other: &ComplexValue) -> Result<ComplexValue> {
        let ac = self.re.matmul(&other.re)?;
        let bd = self.im.matmul(&other.im)?;
        let ad = self.re.matmul(&other.im)?;
        let bc = self.im.matmul(&other.re)?;
        Ok(ComplexValue {
            re: ac.sub(&bd)?,
            im: ad.add(&bc)?,
        })
    }

    /// Commutator `[A, B] = AB - BA`.
    pub fn commutator(&self, other: &ComplexValue) -> Result<ComplexValue> {
        let ab = self.matmul(other)?;
        let ba = other.matmul(self)?;
        ab.sub(&ba)
    }

    /// Anticommutator `{A, B} = AB + BA`.
    pub fn anticommutator(&self, other: &ComplexValue) -> Result<ComplexValue> {
        let ab = self.matmul(other)?;
        let ba = other.matmul(self)?;
        ab.add(&ba)
    }

    /// Complex Kronecker product `A ⊗ B` for 2D complex matrices.
    /// `(A_re + i A_im) ⊗ (B_re + i B_im) = (A_re⊗B_re - A_im⊗B_im) + i(A_re⊗B_im + A_im⊗B_re)`.
    pub fn kron(&self, other: &ComplexValue) -> Result<ComplexValue> {
        let ar_br = kron_2d(&self.re, &other.re)?;
        let ai_bi = kron_2d(&self.im, &other.im)?;
        let ar_bi = kron_2d(&self.re, &other.im)?;
        let ai_br = kron_2d(&self.im, &other.re)?;
        Ok(ComplexValue {
            re: ar_br.sub(&ai_bi)?,
            im: ar_bi.add(&ai_br)?,
        })
    }

    /// Complex matrix trace `Tr(Z)`, returning `(Re Tr(Z), Im Tr(Z))` as `[1]` `Value`s.
    pub fn trace(&self) -> Result<(Value, Value)> {
        Ok((trace_2d(&self.re)?, trace_2d(&self.im)?))
    }

    /// Real part of the matrix trace `Re(Tr(Z))` as a `[1]` `Value`.
    pub fn trace_real(&self) -> Result<Value> {
        trace_2d(&self.re)
    }

    /// Squared Frobenius (Hilbert-Schmidt) norm `||Z||_F^2 = sum(|Z_ij|^2)`.
    pub fn frobenius_norm_sq(&self) -> Result<Value> {
        let re_sq = pow2(&self.re)?.sum()?;
        let im_sq = pow2(&self.im)?.sum()?;
        re_sq.add(&im_sq)
    }

    // -----------------------------------------------------------------------
    // Physics-constrained parameterizations
    // -----------------------------------------------------------------------

    /// Project any square complex matrix `M` onto a strictly Hermitian matrix:
    /// `H = 0.5 * (M + M†)`.
    pub fn hermitian_from(m: &ComplexValue) -> Result<ComplexValue> {
        let m_dag = m.dagger()?;
        m.add(&m_dag)?.scale_real(0.5)
    }

    /// Construct a valid physical density matrix (`ρ = ρ†`, `ρ ≽ 0`, `Tr(ρ) = 1`)
    /// from an unconstrained complex matrix `T` via Cholesky-like normalization:
    /// `ρ = (T† T) / Tr(T† T)`.
    pub fn density_matrix_from(t: &ComplexValue) -> Result<ComplexValue> {
        let t_dag = t.dagger()?;
        let unnorm = t_dag.matmul(t)?;
        let tr = unnorm.trace_real()?;
        unnorm.div_real_val(&tr)
    }

    /// Expectation value `<O> = Re(Tr(O ρ))` where `self` is a density matrix `ρ`.
    pub fn expectation(&self, observable: &ComplexValue) -> Result<Value> {
        observable.matmul(self)?.trace_real()
    }

    /// Purity `Tr(ρ^2)` of a density matrix `ρ` (`1.0` for pure states, `1/d` for maximally mixed).
    pub fn purity(&self) -> Result<Value> {
        self.matmul(self)?.trace_real()
    }
}
