//! Real-valued differentiable tensor primitives tailored for quantum physics
//! autograd (scalar-broadcast multiply/divide, trace, Kronecker product,
//! positivity-preserving parameterizations).

use crate::autograd::grad_fn::GradFn;
use crate::autograd::tape::is_grad_enabled;
use crate::autograd::Value;
use crate::tensor::Tensor;
use anyhow::{anyhow, Result};

pub use crate::ops::scalar::{
    div_scalar_val, mul_scalar_val, one_minus, pow2, sigmoid, softplus, sqrt_safe,
};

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
