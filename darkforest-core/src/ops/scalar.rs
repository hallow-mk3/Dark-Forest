//! Differentiable scalar-broadcast and elementwise `Value` autograd helpers.
//!
//! Shared foundation primitives used by both the AI (`engine`) and Quantum (`quantum`)
//! subsystems without coupling them to each other.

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
