//! Scaling-and-Squaring Padé(6,6) Complex Matrix Exponential (`expm`) &
//! Exact Fréchet-Derivative Adjoint Unitary Propagator.
//!
//! Unlike explicit RK4, the matrix exponential `U = exp(-i H dt)` is
//! **unconditionally unitary** (`U† U = I` to ~1e-14 in `f64`) for arbitrarily
//! stiff Hamiltonians (e.g. transmon anharmonicity, strong flux excursions, or
//! large TLS detunings).
//!
//! Reverse-mode gradients `∂L/∂θ_m` are computed via the exact Fréchet
//! derivative of the matrix exponential using the 2d × 2d block-triangular
//! matrix identity:
//!
//! `exp([[A, E], [0, A]]) = [[exp(A), D_exp(A)[E]], [0, exp(A)]]`
//!
//! guaranteeing machine-precision gradients for any step size `dt`.

use crate::autograd::grad_fn::GradFn;
use crate::autograd::tape::is_grad_enabled;
use crate::autograd::Value;
use crate::quantum::complex::ComplexValue;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};
use std::sync::Arc;

/// Dense `f64` square complex matrix for Padé(6,6) `expm` and Fréchet adjoints.
#[derive(Clone)]
struct CMat64 {
    d: usize,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl CMat64 {
    fn zeros(d: usize) -> Self {
        Self {
            d,
            re: vec![0.0; d * d],
            im: vec![0.0; d * d],
        }
    }

    fn eye(d: usize) -> Self {
        let mut m = Self::zeros(d);
        for i in 0..d {
            m.re[i * d + i] = 1.0;
        }
        m
    }

    fn from_complex_value(cv: &ComplexValue) -> Result<Self> {
        let s = cv.shape();
        if s.len() != 2 || s[0] != s[1] {
            return Err(anyhow!("expm requires square 2D matrix, got {:?}", s));
        }
        Ok(Self {
            d: s[0],
            re: cv.re_vec().into_iter().map(|x| x as f64).collect(),
            im: cv.im_vec().into_iter().map(|x| x as f64).collect(),
        })
    }

    fn to_re_f32(&self) -> Vec<f32> {
        self.re.iter().map(|&x| x as f32).collect()
    }

    fn to_im_f32(&self) -> Vec<f32> {
        self.im.iter().map(|&x| x as f32).collect()
    }

    fn inf_norm(&self) -> f64 {
        let d = self.d;
        let mut max_row = 0.0f64;
        for i in 0..d {
            let mut row_sum = 0.0f64;
            for j in 0..d {
                let r = self.re[i * d + j];
                let im = self.im[i * d + j];
                row_sum += (r * r + im * im).sqrt();
            }
            if row_sum > max_row {
                max_row = row_sum;
            }
        }
        max_row
    }

    fn dagger(&self) -> Self {
        let d = self.d;
        let mut out = Self::zeros(d);
        for i in 0..d {
            for j in 0..d {
                out.re[j * d + i] = self.re[i * d + j];
                out.im[j * d + i] = -self.im[i * d + j];
            }
        }
        out
    }

    fn scale(&self, s: f64) -> Self {
        Self {
            d: self.d,
            re: self.re.iter().map(|&v| v * s).collect(),
            im: self.im.iter().map(|&v| v * s).collect(),
        }
    }

    fn mul_neg_i(&self) -> Self {
        Self {
            d: self.d,
            re: self.im.clone(),
            im: self.re.iter().map(|&v| -v).collect(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            d: self.d,
            re: self.re.iter().zip(&other.re).map(|(a, b)| a + b).collect(),
            im: self.im.iter().zip(&other.im).map(|(a, b)| a + b).collect(),
        }
    }

    fn sub(&self, other: &Self) -> Self {
        Self {
            d: self.d,
            re: self.re.iter().zip(&other.re).map(|(a, b)| a - b).collect(),
            im: self.im.iter().zip(&other.im).map(|(a, b)| a - b).collect(),
        }
    }

    fn add_scaled(&self, other: &Self, s: f64) -> Self {
        Self {
            d: self.d,
            re: self.re.iter().zip(&other.re).map(|(a, b)| a + s * b).collect(),
            im: self.im.iter().zip(&other.im).map(|(a, b)| a + s * b).collect(),
        }
    }

    fn matmul(&self, other: &Self) -> Self {
        let d = self.d;
        let mut out = Self::zeros(d);
        for i in 0..d {
            let ri = i * d;
            for k in 0..d {
                let ar = self.re[ri + k];
                let ai = self.im[ri + k];
                if ar == 0.0 && ai == 0.0 {
                    continue;
                }
                let rk = k * d;
                for j in 0..d {
                    let br = other.re[rk + j];
                    let bi = other.im[rk + j];
                    out.re[ri + j] += ar * br - ai * bi;
                    out.im[ri + j] += ar * bi + ai * br;
                }
            }
        }
        out
    }

    fn real_inner(&self, other: &Self) -> f64 {
        self.re
            .iter()
            .zip(&other.re)
            .map(|(a, b)| a * b)
            .sum::<f64>()
            + self
                .im
                .iter()
                .zip(&other.im)
                .map(|(a, b)| a * b)
                .sum::<f64>()
    }

    /// Solve `A X = B` for complex `d × d` matrices via Gaussian elimination with
    /// partial pivoting in `f64`.
    fn solve(&self, rhs: &Self) -> Result<Self> {
        let d = self.d;
        let mut a_re = self.re.clone();
        let mut a_im = self.im.clone();
        let mut b_re = rhs.re.clone();
        let mut b_im = rhs.im.clone();

        for col in 0..d {
            // Partial pivoting
            let mut pivot = col;
            let mut max_norm = 0.0f64;
            for row in col..d {
                let r = a_re[row * d + col];
                let im = a_im[row * d + col];
                let n2 = r * r + im * im;
                if n2 > max_norm {
                    max_norm = n2;
                    pivot = row;
                }
            }
            if max_norm < 1e-30 {
                return Err(anyhow!("singular matrix in Padé expm linear solve"));
            }
            if pivot != col {
                for j in 0..d {
                    a_re.swap(col * d + j, pivot * d + j);
                    a_im.swap(col * d + j, pivot * d + j);
                    b_re.swap(col * d + j, pivot * d + j);
                    b_im.swap(col * d + j, pivot * d + j);
                }
            }

            let pr = a_re[col * d + col];
            let pi = a_im[col * d + col];
            let p_inv = 1.0 / (pr * pr + pi * pi);

            for row in (col + 1)..d {
                let fr = a_re[row * d + col];
                let fi = a_im[row * d + col];
                // factor = (fr + i fi) / (pr + i pi)
                let fac_r = (fr * pr + fi * pi) * p_inv;
                let fac_i = (fi * pr - fr * pi) * p_inv;
                for j in col..d {
                    let ar = a_re[col * d + j];
                    let ai = a_im[col * d + j];
                    a_re[row * d + j] -= fac_r * ar - fac_i * ai;
                    a_im[row * d + j] -= fac_r * ai + fac_i * ar;
                }
                for j in 0..d {
                    let br = b_re[col * d + j];
                    let bi = b_im[col * d + j];
                    b_re[row * d + j] -= fac_r * br - fac_i * bi;
                    b_im[row * d + j] -= fac_r * bi + fac_i * br;
                }
            }
        }

        // Back substitution
        let mut x_re = vec![0.0f64; d * d];
        let mut x_im = vec![0.0f64; d * d];
        for row in (0..d).rev() {
            let pr = a_re[row * d + row];
            let pi = a_im[row * d + row];
            let p_inv = 1.0 / (pr * pr + pi * pi);
            for j in 0..d {
                let mut sr = b_re[row * d + j];
                let mut si = b_im[row * d + j];
                for k in (row + 1)..d {
                    let ar = a_re[row * d + k];
                    let ai = a_im[row * d + k];
                    let xr = x_re[k * d + j];
                    let xi = x_im[k * d + j];
                    sr -= ar * xr - ai * xi;
                    si -= ar * xi + ai * xr;
                }
                x_re[row * d + j] = (sr * pr + si * pi) * p_inv;
                x_im[row * d + j] = (si * pr - sr * pi) * p_inv;
            }
        }
        Ok(Self {
            d,
            re: x_re,
            im: x_im,
        })
    }

    /// Scaling-and-squaring Padé(6,6) matrix exponential `exp(A)` in `f64`.
    fn expm(&self) -> Result<Self> {
        let norm = self.inf_norm();
        let s = if norm > 0.25 {
            (norm / 0.25).log2().ceil().max(0.0) as u32
        } else {
            0
        };
        let scale = 0.5f64.powi(s as i32);
        let a = self.scale(scale);

        // Padé(6,6) diagonal approximant coefficients:
        // c_k = (12 - k)! 6! / (12! k! (6 - k)!)
        const C: [f64; 7] = [
            1.0,
            0.5,
            5.0 / 44.0,
            1.0 / 66.0,
            1.0 / 792.0,
            1.0 / 15840.0,
            1.0 / 665280.0,
        ];

        let eye = Self::eye(self.d);
        let a2 = a.matmul(&a);
        let a4 = a2.matmul(&a2);
        let a6 = a4.matmul(&a2);

        let u_inner = eye
            .scale(C[1])
            .add(&a2.scale(C[3]))
            .add(&a4.scale(C[5]));
        let u = a.matmul(&u_inner);
        let v = eye
            .scale(C[0])
            .add(&a2.scale(C[2]))
            .add(&a4.scale(C[4]))
            .add(&a6.scale(C[6]));

        let num = v.add(&u);
        let den = v.sub(&u);
        let mut r = den.solve(&num)?;

        for _ in 0..s {
            r = r.matmul(&r);
        }
        Ok(r)
    }

    /// Exact Fréchet derivative `D_exp(A)[E]` via block-triangular `2d × 2d` `expm`:
    /// `exp([[A, E], [0, A]]) = [[exp(A), D_exp(A)[E]], [0, exp(A)]]`.
    fn frechet_expm(&self, direction: &Self) -> Result<Self> {
        let d = self.d;
        let mut block = Self::zeros(2 * d);
        for i in 0..d {
            for j in 0..d {
                // Top-left: A
                block.re[i * (2 * d) + j] = self.re[i * d + j];
                block.im[i * (2 * d) + j] = self.im[i * d + j];
                // Top-right: E
                block.re[i * (2 * d) + (d + j)] = direction.re[i * d + j];
                block.im[i * (2 * d) + (d + j)] = direction.im[i * d + j];
                // Bottom-right: A
                block.re[(d + i) * (2 * d) + (d + j)] = self.re[i * d + j];
                block.im[(d + i) * (2 * d) + (d + j)] = self.im[i * d + j];
            }
        }
        let exp_block = block.expm()?;
        let mut deriv = Self::zeros(d);
        for i in 0..d {
            for j in 0..d {
                deriv.re[i * d + j] = exp_block.re[i * (2 * d) + (d + j)];
                deriv.im[i * d + j] = exp_block.im[i * (2 * d) + (d + j)];
            }
        }
        Ok(deriv)
    }
}

struct ExpmUnitaryContext {
    d: usize,
    dt: f64,
    a_mat: CMat64,      // -i * H * dt
    u_mat: CMat64,      // exp(-i * H * dt)
    u_dag: CMat64,      // U†
    rho0: CMat64,
    h_ops: Vec<CMat64>, // Basis operators P_m
}

impl ExpmUnitaryContext {
    fn backward_sweep(&self, g_rho: CMat64) -> Vec<Tensor> {
        // Forward: ρ_out = U ρ_0 U†
        // VJP w.r.t. ρ_0:  g_rho0 = U† G U
        let g_rho0 = self.u_dag.matmul(&g_rho).matmul(&self.u_mat);

        // VJP w.r.t. U:
        // <G, dU ρ_0 U† + U ρ_0 dU†>_R = Re Tr(G† dU ρ_0 U† + G† U ρ_0 dU†)
        //   = Re Tr((G U ρ_0† + G† U ρ_0)† dU)  (for general G)
        let g_u = g_rho
            .matmul(&self.u_mat)
            .matmul(&self.rho0.dagger())
            .add(&g_rho.dagger().matmul(&self.u_mat).matmul(&self.rho0));

        // Exact Fréchet adjoint:
        // ∂L/∂θ_m = <g_u, D_exp(A)[-i P_m dt]>_R = <D_exp(A†)[g_u], -i P_m dt>_R
        // Notice: (D_exp(A))†[g_u] = D_exp(A†)[g_u] — ONLY ONE 2d×2d expm for ALL θ_m!
        let a_dag = self.a_mat.dagger();
        let g_a = a_dag.frechet_expm(&g_u).expect("Fréchet expm adjoint failed");

        let mut out = Vec::with_capacity(2 + self.h_ops.len());
        out.push(Tensor::from_vec(g_rho0.to_re_f32(), vec![self.d, self.d]).unwrap());
        out.push(Tensor::from_vec(g_rho0.to_im_f32(), vec![self.d, self.d]).unwrap());
        for p_m in &self.h_ops {
            let da_m = p_m.mul_neg_i().scale(self.dt);
            let grad_m = g_a.real_inner(&da_m);
            out.push(Tensor::from_vec(vec![grad_m as f32], vec![1]).unwrap());
        }
        out
    }
}

struct ExpmUnitaryGradFn {
    ctx: Arc<ExpmUnitaryContext>,
    is_imag_output: bool,
    n_inputs: usize,
}

impl GradFn for ExpmUnitaryGradFn {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let g_data = grad_output.to_vec();
        let g_rho = if self.is_imag_output {
            CMat64 {
                d: self.ctx.d,
                re: vec![0.0; self.ctx.d * self.ctx.d],
                im: g_data.into_iter().map(|x| x as f64).collect(),
            }
        } else {
            CMat64 {
                d: self.ctx.d,
                re: g_data.into_iter().map(|x| x as f64).collect(),
                im: vec![0.0; self.ctx.d * self.ctx.d],
            }
        };
        self.ctx.backward_sweep(g_rho)
    }

    fn required_inputs(&self) -> Vec<usize> {
        (0..self.n_inputs).collect()
    }
}

/// Compute exact matrix exponential `U = exp(-i H dt)` as a `ComplexValue`
/// (unconditionally unitary to `~1e-14` in `f64`).
pub fn unitary_from_hamiltonian(h: &ComplexValue, dt: f32) -> Result<ComplexValue> {
    let h_mat = CMat64::from_complex_value(h)?;
    let a = h_mat.mul_neg_i().scale(dt as f64);
    let u = a.expm()?;
    ComplexValue::from_slices(u.to_re_f32(), u.to_im_f32(), vec![u.d, u.d])
}

/// Unconditionally unitary, exact-gradient density-matrix propagator:
///
/// `ρ(dt) = U ρ(0) U†`, where `U = exp(-i (Σ_m θ_m P_m) dt)`
///
/// Uses `f64` Scaling-and-Squaring Padé(6,6) `expm` in the forward pass and
/// exact `D_exp(A†)[G_U]` Fréchet adjoint in the backward pass (a single `2d × 2d`
/// `expm` computes exact gradients for ALL Hamiltonian parameters `θ_m` at once!).
pub fn unitary_evolve_expm_adjoint(
    rho0: &ComplexValue,
    hamiltonian_terms: &[(Value, ComplexValue)],
    dt: f32,
) -> Result<ComplexValue> {
    let rho0_mat = CMat64::from_complex_value(rho0)?;
    let d = rho0_mat.d;
    let dt64 = dt as f64;

    let mut h_mat = CMat64::zeros(d);
    let mut h_ops = Vec::with_capacity(hamiltonian_terms.len());
    for (theta_val, op) in hamiltonian_terms {
        let theta = theta_val.tensor().get(0) as f64;
        let op_mat = CMat64::from_complex_value(op)?;
        if op_mat.d != d {
            return Err(anyhow!(
                "Hamiltonian op dim {} does not match rho0 dim {}",
                op_mat.d,
                d
            ));
        }
        h_mat = h_mat.add_scaled(&op_mat, theta);
        h_ops.push(op_mat);
    }

    let a_mat = h_mat.mul_neg_i().scale(dt64);
    let u_mat = a_mat.expm()?;
    let u_dag = u_mat.dagger();
    let rho_out = u_mat.matmul(&rho0_mat).matmul(&u_dag);

    let out_re_t = Tensor::from_vec(rho_out.to_re_f32(), vec![d, d])?;
    let out_im_t = Tensor::from_vec(rho_out.to_im_f32(), vec![d, d])?;

    if !is_grad_enabled() {
        return ComplexValue::new(Value::leaf(out_re_t), Value::leaf(out_im_t));
    }

    let mut inputs = Vec::with_capacity(2 + hamiltonian_terms.len());
    inputs.push(rho0.re.clone());
    inputs.push(rho0.im.clone());
    for (theta_val, _) in hamiltonian_terms {
        inputs.push(theta_val.clone());
    }
    let n_inputs = inputs.len();

    let ctx = Arc::new(ExpmUnitaryContext {
        d,
        dt: dt64,
        a_mat,
        u_mat,
        u_dag,
        rho0: rho0_mat,
        h_ops,
    });

    let re_val = Value::from_op(
        out_re_t,
        Box::new(ExpmUnitaryGradFn {
            ctx: Arc::clone(&ctx),
            is_imag_output: false,
            n_inputs,
        }),
        inputs.clone(),
    );
    let im_val = Value::from_op(
        out_im_t,
        Box::new(ExpmUnitaryGradFn {
            ctx,
            is_imag_output: true,
            n_inputs,
        }),
        inputs,
    );
    ComplexValue::new(re_val, im_val)
}
