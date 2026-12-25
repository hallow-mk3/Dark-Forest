//! Real-valued differentiable tensor primitives tailored for quantum physics
//! autograd (scalar-broadcast multiply/divide, trace, Kronecker product,
//! positivity-preserving parameterizations).

use crate::autograd::grad_fn::GradFn;
use crate::autograd::tape::is_grad_enabled;
use crate::autograd::Value;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Multiply an N-D `Value` by a scalar (`numel == 1`) `Value`.
pub fn mul_scalar_val(a: &Value, scalar: &Value) -> Result<Value> {
    let ta = a.tensor();
    let ts = scalar.tensor();
    if ts.numel() != 1 {
        return Err(anyhow!(
            "mul_scalar_val expects scalar with numel=1, got {}",
            ts.numel()
        ));
    }
    let s = ts.get(0);
    let a_data = ta.to_vec();
    let out_data: Vec<f32> = a_data.iter().map(|&v| v * s).collect();
    let out = Tensor::from_vec_device(out_data, ta.shape.clone(), ta.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct MulScalarGradFn {
        a_data: Vec<f32>,
        a_shape: Vec<usize>,
        s_shape: Vec<usize>,
        s: f32,
    }
    impl GradFn for MulScalarGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let grad_a: Vec<f32> = g.iter().map(|&gi| gi * self.s).collect();
            let grad_s: f32 = g.iter().zip(self.a_data.iter()).map(|(&gi, &ai)| gi * ai).sum();
            vec![
                Tensor::from_vec(grad_a, self.a_shape.clone()).unwrap(),
                Tensor::from_vec(vec![grad_s], self.s_shape.clone()).unwrap(),
            ]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0, 1]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(MulScalarGradFn {
            a_data,
            a_shape: ta.shape.clone(),
            s_shape: ts.shape.clone(),
            s,
        }),
        vec![a.clone(), scalar.clone()],
    ))
}

/// Divide an N-D `Value` by a scalar (`numel == 1`) `Value`.
pub fn div_scalar_val(a: &Value, scalar: &Value) -> Result<Value> {
    let ta = a.tensor();
    let ts = scalar.tensor();
    if ts.numel() != 1 {
        return Err(anyhow!(
            "div_scalar_val expects scalar with numel=1, got {}",
            ts.numel()
        ));
    }
    let s = ts.get(0);
    let a_data = ta.to_vec();
    let inv_s = 1.0 / s;
    let out_data: Vec<f32> = a_data.iter().map(|&v| v * inv_s).collect();
    let out = Tensor::from_vec_device(out_data, ta.shape.clone(), ta.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct DivScalarGradFn {
        a_data: Vec<f32>,
        a_shape: Vec<usize>,
        s_shape: Vec<usize>,
        s: f32,
    }
    impl GradFn for DivScalarGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let inv_s = 1.0 / self.s;
            let grad_a: Vec<f32> = g.iter().map(|&gi| gi * inv_s).collect();
            let dot: f32 = g.iter().zip(self.a_data.iter()).map(|(&gi, &ai)| gi * ai).sum();
            let grad_s = -dot / (self.s * self.s);
            vec![
                Tensor::from_vec(grad_a, self.a_shape.clone()).unwrap(),
                Tensor::from_vec(vec![grad_s], self.s_shape.clone()).unwrap(),
            ]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0, 1]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(DivScalarGradFn {
            a_data,
            a_shape: ta.shape.clone(),
            s_shape: ts.shape.clone(),
            s,
        }),
        vec![a.clone(), scalar.clone()],
    ))
}

/// Elementwise softplus: `ln(1 + exp(x))`, strictly positive and smooth.
/// Used to parameterize physical decay rates `gamma_k >= 0`.
pub fn softplus(x: &Value) -> Result<Value> {
    let tx = x.tensor();
    let x_data = tx.to_vec();
    let out_data: Vec<f32> = x_data
        .iter()
        .map(|&v| if v > 20.0 { v } else { (1.0 + v.exp()).ln() })
        .collect();
    let out = Tensor::from_vec_device(out_data, tx.shape.clone(), tx.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct SoftplusGradFn {
        x_data: Vec<f32>,
        shape: Vec<usize>,
    }
    impl GradFn for SoftplusGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let grad_x: Vec<f32> = g
                .iter()
                .zip(self.x_data.iter())
                .map(|(&gi, &xi)| {
                    let sig = if xi >= 0.0 {
                        1.0 / (1.0 + (-xi).exp())
                    } else {
                        let e = xi.exp();
                        e / (1.0 + e)
                    };
                    gi * sig
                })
                .collect();
            vec![Tensor::from_vec(grad_x, self.shape.clone()).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(SoftplusGradFn {
            x_data,
            shape: tx.shape.clone(),
        }),
        vec![x.clone()],
    ))
}

/// Elementwise sigmoid: `1 / (1 + exp(-x))` in `(0, 1)`.
/// Used to parameterize discrete quantum channel error probabilities.
pub fn sigmoid(x: &Value) -> Result<Value> {
    let tx = x.tensor();
    let x_data = tx.to_vec();
    let out_data: Vec<f32> = x_data
        .iter()
        .map(|&v| {
            if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let e = v.exp();
                e / (1.0 + e)
            }
        })
        .collect();
    let out = Tensor::from_vec_device(out_data.clone(), tx.shape.clone(), tx.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct SigmoidGradFn {
        y_data: Vec<f32>,
        shape: Vec<usize>,
    }
    impl GradFn for SigmoidGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let grad_x: Vec<f32> = g
                .iter()
                .zip(self.y_data.iter())
                .map(|(&gi, &yi)| gi * yi * (1.0 - yi))
                .collect();
            vec![Tensor::from_vec(grad_x, self.shape.clone()).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(SigmoidGradFn {
            y_data: out_data,
            shape: tx.shape.clone(),
        }),
        vec![x.clone()],
    ))
}

/// Elementwise square root `sqrt(max(x, 1e-12))`.
pub fn sqrt_safe(x: &Value) -> Result<Value> {
    let tx = x.tensor();
    let x_data = tx.to_vec();
    let out_data: Vec<f32> = x_data.iter().map(|&v| v.max(1e-12).sqrt()).collect();
    let out = Tensor::from_vec_device(out_data.clone(), tx.shape.clone(), tx.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct SqrtGradFn {
        y_data: Vec<f32>,
        shape: Vec<usize>,
    }
    impl GradFn for SqrtGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let grad_x: Vec<f32> = g
                .iter()
                .zip(self.y_data.iter())
                .map(|(&gi, &yi)| gi / (2.0 * yi))
                .collect();
            vec![Tensor::from_vec(grad_x, self.shape.clone()).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(SqrtGradFn {
            y_data: out_data,
            shape: tx.shape.clone(),
        }),
        vec![x.clone()],
    ))
}

/// Elementwise square `x^2`.
pub fn pow2(x: &Value) -> Result<Value> {
    x.mul(x)
}

/// Scalar `1.0 - x` for a `Value`.
pub fn one_minus(x: &Value) -> Result<Value> {
    let tx = x.tensor();
    let ones = Value::leaf(Tensor::ones_device(tx.shape.clone(), tx.device.clone()));
    ones.sub(x)
}

/// Matrix trace of a 2D `[n, n]` `Value`, returning a `[1]` scalar `Value`.
pub fn trace_2d(a: &Value) -> Result<Value> {
    let ta = a.tensor();
    if ta.shape.len() != 2 || ta.shape[0] != ta.shape[1] {
        return Err(anyhow!(
            "trace_2d requires square 2D tensor, got {:?}",
            ta.shape
        ));
    }
    let n = ta.shape[0];
    let data = ta.to_vec();
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += data[i * n + i];
    }
    let out = Tensor::from_vec_device(vec![sum], vec![1], ta.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct TraceGradFn {
        n: usize,
    }
    impl GradFn for TraceGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.get(0);
            let mut grad_a = vec![0.0f32; self.n * self.n];
            for i in 0..self.n {
                grad_a[i * self.n + i] = g;
            }
            vec![Tensor::from_vec(grad_a, vec![self.n, self.n]).unwrap()]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(TraceGradFn { n }),
        vec![a.clone()],
    ))
}

/// Differentiable Kronecker product `A ⊗ B` for 2D matrices `A: [m, n]` and `B: [p, q]`.
/// Output shape is `[m * p, n * q]`.
pub fn kron_2d(a: &Value, b: &Value) -> Result<Value> {
    let ta = a.tensor();
    let tb = b.tensor();
    if ta.shape.len() != 2 || tb.shape.len() != 2 {
        return Err(anyhow!(
            "kron_2d requires 2D tensors, got {:?} and {:?}",
            ta.shape,
            tb.shape
        ));
    }
    let (m, n) = (ta.shape[0], ta.shape[1]);
    let (p, q) = (tb.shape[0], tb.shape[1]);
    let a_data = ta.to_vec();
    let b_data = tb.to_vec();

    let out_rows = m * p;
    let out_cols = n * q;
    let mut out_data = vec![0.0f32; out_rows * out_cols];
    for i in 0..m {
        for j in 0..n {
            let aij = a_data[i * n + j];
            for r in 0..p {
                let row_off = (i * p + r) * out_cols + j * q;
                let b_off = r * q;
                for s in 0..q {
                    out_data[row_off + s] = aij * b_data[b_off + s];
                }
            }
        }
    }

    let out = Tensor::from_vec_device(out_data, vec![out_rows, out_cols], ta.device.clone())?;

    if !is_grad_enabled() {
        return Ok(Value::leaf(out));
    }

    struct KronGradFn {
        a_data: Vec<f32>,
        b_data: Vec<f32>,
        m: usize,
        n: usize,
        p: usize,
        q: usize,
    }
    impl GradFn for KronGradFn {
        fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
            let g = grad_output.to_vec();
            let out_cols = self.n * self.q;
            let mut grad_a = vec![0.0f32; self.m * self.n];
            let mut grad_b = vec![0.0f32; self.p * self.q];

            for i in 0..self.m {
                for j in 0..self.n {
                    let aij = self.a_data[i * self.n + j];
                    let mut acc_a = 0.0f32;
                    for r in 0..self.p {
                        let row_off = (i * self.p + r) * out_cols + j * self.q;
                        let b_off = r * self.q;
                        for s in 0..self.q {
                            let go = g[row_off + s];
                            acc_a += go * self.b_data[b_off + s];
                            grad_b[b_off + s] += go * aij;
                        }
                    }
                    grad_a[i * self.n + j] = acc_a;
                }
            }

            vec![
                Tensor::from_vec(grad_a, vec![self.m, self.n]).unwrap(),
                Tensor::from_vec(grad_b, vec![self.p, self.q]).unwrap(),
            ]
        }
        fn required_inputs(&self) -> Vec<usize> {
            vec![0, 1]
        }
    }

    Ok(Value::from_op(
        out,
        Box::new(KronGradFn {
            a_data,
            b_data,
            m,
            n,
            p,
            q,
        }),
        vec![a.clone(), b.clone()],
    ))
}
