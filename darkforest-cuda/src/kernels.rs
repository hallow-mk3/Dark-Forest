//! Rust wrappers for CUDA kernels.
//! Stubs return Err when CUDA toolkit not compiled in.

use anyhow::Result;

/// Synchronize the CUDA default stream.
/// Call this ONCE per training step at the step boundary — not after each kernel.
/// This is the single synchronization point that lets all kernels pipeline freely.
pub fn cuda_sync() -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn darkforest_sync();
        }
        darkforest_sync();
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Ok(()) // no-op when CUDA not available
}

/// Launch batched GPU Damped Fractional Sum-Product BP (`kernels/qec_bp.cu`)
/// across `batch_size` QEC shots simultaneously (1 CUDA block / 256 threads per shot).
#[allow(clippy::too_many_arguments)]
pub fn cuda_qec_bp_batch(
    check_ptr: &[u32],
    check_vars: &[u32],
    var_ptr: &[u32],
    var_checks: &[u32],
    var_c2v_slots: &[u32],
    prior_llr: &[f32],
    det_is_prim: &[u8],
    syndromes: &[u8],
    batch_size: usize,
    num_checks: usize,
    num_vars: usize,
    bp_iters: usize,
    gamma: f32,
    msg_scale: f32,
    prim_msg_weight: f32,
) -> Result<Vec<f32>> {
    #[cfg(darkforest_cuda_kernels)]
    {
        extern "C" {
            fn launch_qec_bp_batch(
                h_check_ptr: *const u32,
                h_check_vars: *const u32,
                h_var_ptr: *const u32,
                h_var_checks: *const u32,
                h_var_c2v_slots: *const u32,
                h_prior_llr: *const f32,
                h_det_is_prim: *const u8,
                h_syndromes: *const u8,
                h_out_llrs: *mut f32,
                batch_size: i32,
                num_checks: i32,
                num_vars: i32,
                total_incidences: i32,
                bp_iters: i32,
                gamma: f32,
                msg_scale: f32,
                prim_msg_weight: f32,
            ) -> i32;
        }
        let mut out = vec![0.0f32; batch_size * num_vars];
        let rc = unsafe {
            launch_qec_bp_batch(
                check_ptr.as_ptr(),
                check_vars.as_ptr(),
                var_ptr.as_ptr(),
                var_checks.as_ptr(),
                var_c2v_slots.as_ptr(),
                prior_llr.as_ptr(),
                det_is_prim.as_ptr(),
                syndromes.as_ptr(),
                out.as_mut_ptr(),
                batch_size as i32,
                num_checks as i32,
                num_vars as i32,
                check_vars.len() as i32,
                bp_iters as i32,
                gamma,
                msg_scale,
                prim_msg_weight,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "CUDA launch_qec_bp_batch failed with cudaError_t={rc}"
            ));
        }
        return Ok(out);
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (
            check_ptr,
            check_vars,
            var_ptr,
            var_checks,
            var_c2v_slots,
            prior_llr,
            det_is_prim,
            syndromes,
            batch_size,
            num_checks,
            num_vars,
            bp_iters,
            gamma,
            msg_scale,
            prim_msg_weight,
        );
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Persistent GPU-resident QEC Belief Propagation context (zero per-batch `cudaMalloc`/`cudaFree`).
pub struct CudaQecContext {
    #[cfg(darkforest_cuda_kernels)]
    handle: *mut std::ffi::c_void,
    pub max_batch: usize,
    pub num_checks: usize,
    pub num_vars: usize,
}

unsafe impl Send for CudaQecContext {}

impl CudaQecContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        check_ptr: &[u32],
        check_vars: &[u32],
        var_ptr: &[u32],
        var_checks: &[u32],
        var_c2v_slots: &[u32],
        prior_llr: &[f32],
        det_is_prim: &[u8],
        max_batch: usize,
        num_checks: usize,
        num_vars: usize,
    ) -> Result<Self> {
        #[cfg(darkforest_cuda_kernels)]
        {
            extern "C" {
                fn qec_bp_ctx_create(
                    h_check_ptr: *const u32,
                    h_check_vars: *const u32,
                    h_var_ptr: *const u32,
                    h_var_checks: *const u32,
                    h_var_c2v_slots: *const u32,
                    h_prior_llr: *const f32,
                    h_det_is_prim: *const u8,
                    max_batch: i32,
                    num_checks: i32,
                    num_vars: i32,
                    total_incidences: i32,
                ) -> *mut std::ffi::c_void;
            }
            let handle = unsafe {
                qec_bp_ctx_create(
                    check_ptr.as_ptr(),
                    check_vars.as_ptr(),
                    var_ptr.as_ptr(),
                    var_checks.as_ptr(),
                    var_c2v_slots.as_ptr(),
                    prior_llr.as_ptr(),
                    det_is_prim.as_ptr(),
                    max_batch as i32,
                    num_checks as i32,
                    num_vars as i32,
                    check_vars.len() as i32,
                )
            };
            if handle.is_null() {
                return Err(anyhow::anyhow!("qec_bp_ctx_create failed on GPU"));
            }
            return Ok(Self {
                handle,
                max_batch,
                num_checks,
                num_vars,
            });
        }
        #[cfg(not(darkforest_cuda_kernels))]
        {
            let _ = (
                check_ptr,
                check_vars,
                var_ptr,
                var_checks,
                var_c2v_slots,
                prior_llr,
                det_is_prim,
                max_batch,
                num_checks,
                num_vars,
            );
            Err(anyhow::Error::msg("CUDA kernels not compiled"))
        }
    }

    pub fn update_priors(&mut self, prior_llr: &[f32]) -> Result<()> {
        if prior_llr.len() != self.num_vars {
            return Err(anyhow::anyhow!("prior_llr length mismatch"));
        }
        #[cfg(darkforest_cuda_kernels)]
        {
            extern "C" {
                fn qec_bp_ctx_update_priors(raw_ctx: *mut std::ffi::c_void, h_prior_llr: *const f32) -> i32;
            }
            let rc = unsafe { qec_bp_ctx_update_priors(self.handle, prior_llr.as_ptr()) };
            if rc != 0 {
                return Err(anyhow::anyhow!("qec_bp_ctx_update_priors failed: {rc}"));
            }
            return Ok(());
        }
        #[cfg(not(darkforest_cuda_kernels))]
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }

    pub fn run_batch(
        &mut self,
        syndromes: &[u8],
        out_llrs: &mut [f32],
        batch_size: usize,
        bp_iters: usize,
        gamma: f32,
        msg_scale: f32,
        prim_msg_weight: f32,
    ) -> Result<()> {
        if batch_size > self.max_batch {
            return Err(anyhow::anyhow!(
                "batch_size {batch_size} exceeds CudaQecContext max_batch {}",
                self.max_batch
            ));
        }
        if syndromes.len() < batch_size * self.num_checks
            || out_llrs.len() < batch_size * self.num_vars
        {
            return Err(anyhow::anyhow!("buffer size mismatch in CudaQecContext::run_batch"));
        }
        #[cfg(darkforest_cuda_kernels)]
        {
            extern "C" {
                fn qec_bp_ctx_run_batch(
                    raw_ctx: *mut std::ffi::c_void,
                    h_syndromes: *const u8,
                    h_out_llrs: *mut f32,
                    batch_size: i32,
                    bp_iters: i32,
                    gamma: f32,
                    msg_scale: f32,
                    prim_msg_weight: f32,
                ) -> i32;
            }
            let rc = unsafe {
                qec_bp_ctx_run_batch(
                    self.handle,
                    syndromes.as_ptr(),
                    out_llrs.as_mut_ptr(),
                    batch_size as i32,
                    bp_iters as i32,
                    gamma,
                    msg_scale,
                    prim_msg_weight,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("qec_bp_ctx_run_batch failed: {rc}"));
            }
            return Ok(());
        }
        #[cfg(not(darkforest_cuda_kernels))]
        {
            let _ = (bp_iters, gamma, msg_scale, prim_msg_weight);
            Err(anyhow::Error::msg("CUDA kernels not compiled"))
        }
    }
}

impl Drop for CudaQecContext {
    fn drop(&mut self) {
        #[cfg(darkforest_cuda_kernels)]
        unsafe {
            extern "C" {
                fn qec_bp_ctx_destroy(raw_ctx: *mut std::ffi::c_void);
            }
            if !self.handle.is_null() {
                qec_bp_ctx_destroy(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

pub fn cuda_reduce_sum(in_ptr: *const f32, out_ptr: *mut f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_reduce_sum(in_ptr: *const f32, out_ptr: *mut f32, n: u32);
        }
        launch_reduce_sum(in_ptr, out_ptr, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_fill(out: *mut f32, val: f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fill(c: *mut f32, val: f32, n: u32);
        }
        launch_fill(out, val, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Elementwise add: c[i] = a[i] + b[i] on device pointers.
pub fn cuda_add(a: *const f32, b: *const f32, c: *mut f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_add(a: *const f32, b: *const f32, c: *mut f32, n: u32);
        }
        launch_add(a, b, c, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// In-place elementwise add: a[i] += b[i] on device pointers (zero temp alloc).
pub fn cuda_add_inplace(a: *mut f32, b: *const f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_add_inplace(a: *mut f32, b: *const f32, n: u32);
        }
        launch_add_inplace(a, b, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Accumulate sum of squares *out_sq += sum(x[i]^2) on device.
pub fn cuda_l2_norm_sq_acc(x: *const f32, out_sq: *mut f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_l2_norm_sq_acc(x: *const f32, out_sq: *mut f32, n: u32);
        }
        launch_l2_norm_sq_acc(x, out_sq, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Scale gradient in-place on device if sqrt(*norm_sq_ptr) > max_norm.
pub fn cuda_clip_grad_by_norm_sq(
    grad: *mut f32,
    norm_sq_ptr: *const f32,
    max_norm: f32,
    n: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_clip_grad_by_norm_sq(
                grad: *mut f32,
                norm_sq_ptr: *const f32,
                max_norm: f32,
                n: u32,
            );
        }
        launch_clip_grad_by_norm_sq(grad, norm_sq_ptr, max_norm, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_scale(x: *const f32, out: *mut f32, alpha: f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_scale(x: *const f32, alpha: f32, out: *mut f32, n: u32);
        }
        launch_scale(x, alpha, out, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_mul(a: *const f32, b: *const f32, c: *mut f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_mul(a: *const f32, b: *const f32, c: *mut f32, n: u32);
        }
        launch_mul(a, b, c, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_mul_backward(
    grad_out: *const f32,
    a: *const f32,
    b: *const f32,
    grad_a: *mut f32,
    grad_b: *mut f32,
    n: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_mul_backward(
                grad_out: *const f32,
                a: *const f32,
                b: *const f32,
                grad_a: *mut f32,
                grad_b: *mut f32,
                n: u32,
            );
        }
        launch_mul_backward(grad_out, a, b, grad_a, grad_b, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_gelu(x: *const f32, out: *mut f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_gelu(x: *const f32, out: *mut f32, n: u32);
        }
        launch_gelu(x, out, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_gelu_backward(
    grad_out: *const f32,
    x: *const f32,
    grad_x: *mut f32,
    n: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_gelu_backward(grad_out: *const f32, x: *const f32, grad_x: *mut f32, n: u32);
        }
        launch_gelu_backward(grad_out, x, grad_x, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_add_bias(
    input: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    features: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_add_bias(
                input: *const f32,
                bias: *const f32,
                out: *mut f32,
                batch: u32,
                features: u32,
            );
        }
        launch_add_bias(input, bias, out, batch as u32, features as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_embedding_forward(
    indices: *const u32,
    weight: *const f32,
    out: *mut f32,
    seq_len: usize,
    embed_dim: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_embedding_forward(
                indices: *const u32,
                weight: *const f32,
                out: *mut f32,
                seq_len: u32,
                embed_dim: u32,
            );
        }
        launch_embedding_forward(indices, weight, out, seq_len as u32, embed_dim as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_embedding_backward(
    indices: *const u32,
    grad_out: *const f32,
    grad_weight: *mut f32,
    seq_len: usize,
    embed_dim: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_embedding_backward(
                indices: *const u32,
                grad_out: *const f32,
                grad_weight: *mut f32,
                seq_len: u32,
                embed_dim: u32,
            );
        }
        launch_embedding_backward(
            indices,
            grad_out,
            grad_weight,
            seq_len as u32,
            embed_dim as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_matmul(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_matmul(a: *const f32, b: *const f32, c: *mut f32, m: u32, k: u32, n: u32);
        }
        launch_matmul(a, b, c, m as u32, k as u32, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_transpose(input: *const f32, output: *mut f32, rows: usize, cols: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_transpose(input: *const f32, output: *mut f32, rows: u32, cols: u32);
        }
        launch_transpose(input, output, rows as u32, cols as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_linear_forward(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_linear_forward(
                x: *const f32,
                weight: *const f32,
                bias: *const f32,
                out: *mut f32,
                batch: u32,
                in_features: u32,
                out_features: u32,
                has_bias: u32,
            );
        }
        launch_linear_forward(
            x,
            weight,
            bias,
            out,
            batch as u32,
            in_features as u32,
            out_features as u32,
            has_bias as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_linear_backward(
    x: *const f32,
    weight: *const f32,
    grad_out: *const f32,
    grad_x: *mut f32,
    grad_weight: *mut f32,
    grad_bias: *mut f32,
    batch: usize,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_linear_backward(
                x: *const f32,
                weight: *const f32,
                grad_out: *const f32,
                grad_x: *mut f32,
                grad_weight: *mut f32,
                grad_bias: *mut f32,
                batch: u32,
                in_features: u32,
                out_features: u32,
                has_bias: u32,
            );
        }
        launch_linear_backward(
            x,
            weight,
            grad_out,
            grad_x,
            grad_weight,
            grad_bias,
            batch as u32,
            in_features as u32,
            out_features as u32,
            has_bias as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_adamw_update(
    parameter: *mut f32,
    first_moment: *mut f32,
    second_moment: *mut f32,
    gradient: *const f32,
    n: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bias_correction1: f32,
    bias_correction2: f32,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_adamw_update(
                parameter: *mut f32,
                first_moment: *mut f32,
                second_moment: *mut f32,
                gradient: *const f32,
                n: u32,
                lr: f32,
                beta1: f32,
                beta2: f32,
                eps: f32,
                weight_decay: f32,
                bias_correction1: f32,
                bias_correction2: f32,
            );
        }
        launch_adamw_update(
            parameter,
            first_moment,
            second_moment,
            gradient,
            n as u32,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bias_correction1,
            bias_correction2,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Fused AdamW parameter update + persistent BF16 weight shadow update.
#[allow(clippy::too_many_arguments)]
pub fn cuda_adamw_update_bf16_shadow(
    parameter: *mut f32,
    first_moment: *mut f32,
    second_moment: *mut f32,
    gradient: *const f32,
    param_bf16: *mut u16,
    n: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bias_correction1: f32,
    bias_correction2: f32,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_adamw_update_bf16_shadow(
                parameter: *mut f32,
                first_moment: *mut f32,
                second_moment: *mut f32,
                gradient: *const f32,
                param_bf16: *mut u16,
                n: u32,
                lr: f32,
                beta1: f32,
                beta2: f32,
                eps: f32,
                weight_decay: f32,
                bias_correction1: f32,
                bias_correction2: f32,
            );
        }
        launch_adamw_update_bf16_shadow(
            parameter,
            first_moment,
            second_moment,
            gradient,
            param_bf16,
            n as u32,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bias_correction1,
            bias_correction2,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Row-wise softmax on device.
pub fn cuda_softmax(x: *mut f32, rows: usize, cols: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_softmax(x: *mut f32, rows: u32, cols: u32);
        }
        launch_softmax(x, rows as u32, cols as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_softmax_backward(
    probabilities: *const f32,
    grad_output: *const f32,
    grad_input: *mut f32,
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_softmax_backward(
                probabilities: *const f32,
                grad_output: *const f32,
                grad_input: *mut f32,
                rows: u32,
                cols: u32,
            );
        }
        launch_softmax_backward(
            probabilities,
            grad_output,
            grad_input,
            rows as u32,
            cols as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_cross_entropy_forward(
    probabilities: *const f32,
    targets: *const u32,
    loss: *mut f32,
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_cross_entropy_forward(
                probabilities: *const f32,
                targets: *const u32,
                loss: *mut f32,
                rows: u32,
                cols: u32,
            );
        }
        launch_cross_entropy_forward(probabilities, targets, loss, rows as u32, cols as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_cross_entropy_backward(
    probabilities: *const f32,
    targets: *const u32,
    grad_output: *const f32,
    grad_logits: *mut f32,
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_cross_entropy_backward(
                probabilities: *const f32,
                targets: *const u32,
                grad_output: *const f32,
                grad_logits: *mut f32,
                rows: u32,
                cols: u32,
            );
        }
        launch_cross_entropy_backward(
            probabilities,
            targets,
            grad_output,
            grad_logits,
            rows as u32,
            cols as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Fused: logits → softmax probs (in-place) + CE loss + (prob - one_hot)/N gradient.
/// Replaces 3 separate kernel launches (softmax, ce_fwd, ce_bwd) with 1.
pub fn cuda_fused_logit_ce(
    logits: *mut f32,
    targets: *const u32,
    grad_logits: *mut f32,
    loss: *mut f32,
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fused_logit_ce(
                logits: *mut f32,
                targets: *const u32,
                grad_logits: *mut f32,
                loss: *mut f32,
                rows: u32,
                cols: u32,
            );
        }
        launch_fused_logit_ce(logits, targets, grad_logits, loss, rows as u32, cols as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_fused_chunked_logit_ce(
    logits: *mut f32,
    targets: *const u32,
    grad_logits: *mut f32,
    loss: *mut f32,
    chunk_rows: usize,
    cols: usize,
    total_rows: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fused_chunked_logit_ce(
                logits: *mut f32,
                targets: *const u32,
                grad_logits: *mut f32,
                loss: *mut f32,
                chunk_rows: u32,
                cols: u32,
                total_rows: u32,
            );
        }
        launch_fused_chunked_logit_ce(
            logits,
            targets,
            grad_logits,
            loss,
            chunk_rows as u32,
            cols as u32,
            total_rows as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_chunked_ce_eval(
    logits: *mut f32,
    targets: *const u32,
    loss: *mut f32,
    chunk_rows: usize,
    cols: usize,
    total_rows: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_chunked_ce_eval(
                logits: *mut f32,
                targets: *const u32,
                loss: *mut f32,
                chunk_rows: u32,
                cols: u32,
                total_rows: u32,
            );
        }
        launch_chunked_ce_eval(
            logits,
            targets,
            loss,
            chunk_rows as u32,
            cols as u32,
            total_rows as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// LayerNorm on device.
pub fn cuda_layernorm(
    x: *const f32,
    gamma: *const f32,
    beta: *const f32,
    out: *mut f32,
    means: *mut f32,
    rstds: *mut f32,
    batch: usize,
    features: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_layernorm(
                x: *const f32,
                gamma: *const f32,
                beta: *const f32,
                out: *mut f32,
                means: *mut f32,
                rstds: *mut f32,
                batch: u32,
                features: u32,
            );
        }
        launch_layernorm(
            x,
            gamma,
            beta,
            out,
            means,
            rstds,
            batch as u32,
            features as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_layernorm_backward(
    grad_out: *const f32,
    x: *const f32,
    gamma: *const f32,
    means: *const f32,
    rstds: *const f32,
    grad_x: *mut f32,
    grad_gamma: *mut f32,
    grad_beta: *mut f32,
    batch: usize,
    features: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_layernorm_backward(
                grad_out: *const f32,
                x: *const f32,
                gamma: *const f32,
                means: *const f32,
                rstds: *const f32,
                grad_x: *mut f32,
                grad_gamma: *mut f32,
                grad_beta: *mut f32,
                batch: u32,
                features: u32,
            );
        }
        launch_layernorm_backward(
            grad_out,
            x,
            gamma,
            means,
            rstds,
            grad_x,
            grad_gamma,
            grad_beta,
            batch as u32,
            features as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Fused streaming online-softmax causal attention kernel forward pass.
///
/// q, k, v: device pointers [seq_len, d_head]
/// out:     device pointer  [seq_len, d_head]
/// scale:   1/sqrt(d_head)
pub fn cuda_fused_attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    seq_len: usize,
    d_head: usize,
    scale: f32,
    causal: bool,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fused_attention(
                q: *const f32,
                k: *const f32,
                v: *const f32,
                out: *mut f32,
                seq_len: u32,
                d_head: u32,
                scale: f32,
                causal: u32,
            );
        }
        launch_fused_attention(
            q,
            k,
            v,
            out,
            seq_len as u32,
            d_head as u32,
            scale,
            causal as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Fused multi-head attention forward pass (Tensor-Core FlashAttention-2 for d_head=64).
pub fn cuda_flash_mha_forward(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    lse: *mut f32,
    n_heads: usize,
    seq_len: usize,
    d_head: usize,
    scale: f32,
    causal: bool,
    use_bf16: bool,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_flash_mha_forward(
                q: *const f32,
                k: *const f32,
                v: *const f32,
                out: *mut f32,
                lse: *mut f32,
                n_heads: u32,
                seq_len: u32,
                d_head: u32,
                scale: f32,
                causal: u32,
                use_bf16: u32,
            );
        }
        launch_flash_mha_forward(
            q,
            k,
            v,
            out,
            lse,
            n_heads as u32,
            seq_len as u32,
            d_head as u32,
            scale,
            causal as u32,
            use_bf16 as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// O(S)-memory zero-atomic FlashAttention-2 backward pass.
pub fn cuda_flash_mha_backward(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *const f32,
    d_out: *const f32,
    lse: *const f32,
    d_buf: *mut f32,
    d_q: *mut f32,
    d_k: *mut f32,
    d_v: *mut f32,
    n_heads: usize,
    seq_len: usize,
    d_head: usize,
    scale: f32,
    causal: bool,
    use_bf16: bool,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_flash_mha_backward(
                q: *const f32,
                k: *const f32,
                v: *const f32,
                out: *const f32,
                d_out: *const f32,
                lse: *const f32,
                d_buf: *mut f32,
                d_q: *mut f32,
                d_k: *mut f32,
                d_v: *mut f32,
                n_heads: u32,
                seq_len: u32,
                d_head: u32,
                scale: f32,
                causal: u32,
                use_bf16: u32,
            );
        }
        launch_flash_mha_backward(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_buf,
            d_q,
            d_k,
            d_v,
            n_heads as u32,
            seq_len as u32,
            d_head as u32,
            scale,
            causal as u32,
            use_bf16 as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Fused multi-head attention forward pass.
pub fn cuda_fused_mha_forward(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_heads: usize,
    seq_len: usize,
    d_head: usize,
    scale: f32,
    causal: bool,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fused_mha_forward(
                q: *const f32,
                k: *const f32,
                v: *const f32,
                out: *mut f32,
                n_heads: u32,
                seq_len: u32,
                d_head: u32,
                scale: f32,
                causal: u32,
            );
        }
        launch_fused_mha_forward(
            q,
            k,
            v,
            out,
            n_heads as u32,
            seq_len as u32,
            d_head as u32,
            scale,
            causal as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_f32_to_bf16(src: *const f32, dst: *mut u16, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_f32_to_bf16(src: *const f32, dst: *mut u16, n: u32);
        }
        launch_f32_to_bf16(src, dst, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_bf16_to_f32(src: *const u16, dst: *mut f32, n: usize) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_bf16_to_f32(src: *const u16, dst: *mut f32, n: u32);
        }
        launch_bf16_to_f32(src, dst, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_dequantize_nf4_to_f32(
    packed_indices: *const u8,
    scales: *const f32,
    out_weights: *mut f32,
    total_weights: usize,
    block_size: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_dequantize_nf4_to_f32(
                packed_indices: *const u8,
                scales: *const f32,
                out_weights: *mut f32,
                total_weights: u32,
                block_size: u32,
            );
        }
        launch_dequantize_nf4_to_f32(
            packed_indices,
            scales,
            out_weights,
            total_weights as u32,
            block_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_dequantize_nf4_to_bf16(
    packed_indices: *const u8,
    scales: *const f32,
    out_weights: *mut u16,
    total_weights: usize,
    block_size: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_dequantize_nf4_to_bf16(
                packed_indices: *const u8,
                scales: *const f32,
                out_weights: *mut u16,
                total_weights: u32,
                block_size: u32,
            );
        }
        launch_dequantize_nf4_to_bf16(
            packed_indices,
            scales,
            out_weights,
            total_weights as u32,
            block_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_matmul_nf4_fused(
    a: *const f32,
    w_packed: *const u8,
    scales: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_matmul_nf4_fused(
                a: *const f32,
                w_packed: *const u8,
                scales: *const f32,
                c: *mut f32,
                m: u32,
                k: u32,
                n: u32,
                block_size: u32,
            );
        }
        launch_matmul_nf4_fused(
            a,
            w_packed,
            scales,
            c,
            m as u32,
            k as u32,
            n as u32,
            block_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

pub fn cuda_rmsnorm(
    x: *const f32,
    gamma: *const f32,
    out: *mut f32,
    rstds: *mut f32,
    batch: usize,
    features: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_rmsnorm(
                x: *const f32,
                gamma: *const f32,
                out: *mut f32,
                rstds: *mut f32,
                batch: u32,
                features: u32,
            );
        }
        launch_rmsnorm(x, gamma, out, rstds, batch as u32, features as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// RMSNorm backward pass — gradient w.r.t. x and gamma.
/// Completes the differentiable RMSNorm module for end-to-end backpropagation.
///
/// The closed-form gradient avoids re-materializing normalized activations:
///   dL/dx_i = rstd * (dy_i*gamma_i - (rstd²/N) * dot(dy*gamma, x) * x_i)
pub fn cuda_rmsnorm_backward(
    grad_out: *const f32,
    x: *const f32,
    gamma: *const f32,
    rstds: *const f32,
    grad_x: *mut f32,
    grad_gamma: *mut f32,
    batch: usize,
    features: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_rmsnorm_backward(
                grad_out: *const f32,
                x: *const f32,
                gamma: *const f32,
                rstds: *const f32,
                grad_x: *mut f32,
                grad_gamma: *mut f32,
                batch: u32,
                features: u32,
            );
        }
        launch_rmsnorm_backward(
            grad_out,
            x,
            gamma,
            rstds,
            grad_x,
            grad_gamma,
            batch as u32,
            features as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Speculative Decoding: verify K draft tokens against target distribution in a single GPU pass.
///
/// Based on: Leviathan et al., "Fast Inference from Transformers via Speculative Decoding", 2023.
/// Replaces K sequential target-model forward passes with 1 batched verification pass.
/// Returns per-token acceptance mask and the total count of accepted draft tokens.
pub fn cuda_speculative_verify(
    target_probs: *const f32,
    draft_probs: *const f32,
    draft_tokens: *const u32,
    accept_mask: *mut f32,
    n_accepted: *mut u32,
    threshold: f32,
    k: usize,
    vocab_size: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_speculative_verify(
                target_probs: *const f32,
                draft_probs: *const f32,
                draft_tokens: *const u32,
                accept_mask: *mut f32,
                n_accepted: *mut u32,
                threshold: f32,
                k: u32,
                vocab_size: u32,
            );
        }
        launch_speculative_verify(
            target_probs,
            draft_probs,
            draft_tokens,
            accept_mask,
            n_accepted,
            threshold,
            k as u32,
            vocab_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Gradient Checkpointing: elementwise scale for recomputed activations.
///
/// Based on: Chen et al., "Training Deep Nets with Sublinear Memory Cost", 2016.
/// Enables O(sqrt(L)) activation memory by recomputing forward activations on demand
/// during the backward pass. This kernel applies the necessary scale correction factor.
/// float4 vectorized for maximum HBM bandwidth utilization on sm_120.
pub fn cuda_gradient_checkpoint_scale(
    x: *const f32,
    out: *mut f32,
    scale: f32,
    n: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_gradient_checkpoint_scale(x: *const f32, out: *mut f32, scale: f32, n: u32);
        }
        launch_gradient_checkpoint_scale(x, out, scale, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Single-token autoregressive KV-cache multi-head attention decode forward pass.
pub fn cuda_fused_mha_decode_kv(
    q: *const f32,
    k_cache: *const f32,
    v_cache: *const f32,
    out: *mut f32,
    n_heads: usize,
    cur_seq_len: usize,
    d_head: usize,
    scale: f32,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fused_mha_decode_kv(
                q: *const f32,
                k_cache: *const f32,
                v_cache: *const f32,
                out: *mut f32,
                n_heads: u32,
                cur_seq_len: u32,
                d_head: u32,
                scale: f32,
            );
        }
        launch_fused_mha_decode_kv(
            q,
            k_cache,
            v_cache,
            out,
            n_heads as u32,
            cur_seq_len as u32,
            d_head as u32,
            scale,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// High-throughput matrix-vector multiplication (GEMV) forward: out = weight * x + bias.
pub fn cuda_gemv_forward(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_gemv_forward(
                x: *const f32,
                weight: *const f32,
                bias: *const f32,
                out: *mut f32,
                in_features: u32,
                out_features: u32,
                has_bias: u32,
            );
        }
        launch_gemv_forward(
            x,
            weight,
            bias,
            out,
            in_features as u32,
            out_features as u32,
            has_bias as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// 1D argmax reduction on device. Writes result token index into `out_idx` on device.
pub fn cuda_argmax_1d(
    x: *const f32,
    out_idx: *mut u32,
    n: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_argmax_1d(x: *const f32, out_idx: *mut u32, n: u32);
        }
        launch_argmax_1d(x, out_idx, n as u32);
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Split-K parallel autoregressive decode attention across long contexts.
pub fn cuda_fused_mha_decode_kv_splitk(
    q: *const f32,
    k_cache: *const f32,
    v_cache: *const f32,
    partial_m: *mut f32,
    partial_l: *mut f32,
    partial_o: *mut f32,
    out: *mut f32,
    n_heads: usize,
    cur_seq_len: usize,
    d_head: usize,
    scale: f32,
    chunk_size: usize,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_fused_mha_decode_kv_splitk(
                q: *const f32,
                k_cache: *const f32,
                v_cache: *const f32,
                partial_m: *mut f32,
                partial_l: *mut f32,
                partial_o: *mut f32,
                out: *mut f32,
                n_heads: u32,
                cur_seq_len: u32,
                d_head: u32,
                scale: f32,
                chunk_size: u32,
            );
        }
        launch_fused_mha_decode_kv_splitk(
            q,
            k_cache,
            v_cache,
            partial_m,
            partial_l,
            partial_o,
            out,
            n_heads as u32,
            cur_seq_len as u32,
            d_head as u32,
            scale,
            chunk_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Paged Attention decode: maps non-contiguous physical pages via block_table.
pub fn cuda_paged_mha_decode_kv(
    q: *const f32,
    k_pool: *const f32,
    v_pool: *const f32,
    block_table: *const i32,
    out: *mut f32,
    n_heads: usize,
    cur_seq_len: usize,
    d_head: usize,
    scale: f32,
    page_size: usize,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_paged_mha_decode_kv(
                q: *const f32,
                k_pool: *const f32,
                v_pool: *const f32,
                block_table: *const i32,
                out: *mut f32,
                n_heads: u32,
                cur_seq_len: u32,
                d_head: u32,
                scale: f32,
                page_size: u32,
            );
        }
        launch_paged_mha_decode_kv(
            q,
            k_pool,
            v_pool,
            block_table,
            out,
            n_heads as u32,
            cur_seq_len as u32,
            d_head as u32,
            scale,
            page_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Split-K Paged Attention decode for extreme sequence lengths.
pub fn cuda_paged_mha_decode_kv_splitk(
    q: *const f32,
    k_pool: *const f32,
    v_pool: *const f32,
    block_table: *const i32,
    partial_m: *mut f32,
    partial_l: *mut f32,
    partial_o: *mut f32,
    out: *mut f32,
    n_heads: usize,
    cur_seq_len: usize,
    d_head: usize,
    scale: f32,
    page_size: usize,
    chunk_size: usize,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_paged_mha_decode_kv_splitk(
                q: *const f32,
                k_pool: *const f32,
                v_pool: *const f32,
                block_table: *const i32,
                partial_m: *mut f32,
                partial_l: *mut f32,
                partial_o: *mut f32,
                out: *mut f32,
                n_heads: u32,
                cur_seq_len: u32,
                d_head: u32,
                scale: f32,
                page_size: u32,
                chunk_size: u32,
            );
        }
        launch_paged_mha_decode_kv_splitk(
            q,
            k_pool,
            v_pool,
            block_table,
            partial_m,
            partial_l,
            partial_o,
            out,
            n_heads as u32,
            cur_seq_len as u32,
            d_head as u32,
            scale,
            page_size as u32,
            chunk_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// BF16 Paged Attention decode (2x memory compaction).
pub fn cuda_paged_mha_decode_kv_bf16(
    q: *const f32,
    k_pool: *const u16,
    v_pool: *const u16,
    block_table: *const i32,
    out: *mut f32,
    n_heads: usize,
    cur_seq_len: usize,
    d_head: usize,
    scale: f32,
    page_size: usize,
) -> Result<()> {
    if d_head == 0 || d_head > 128 {
        anyhow::bail!("CUDA attention d_head ({d_head}) must be in 1..=128");
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_paged_mha_decode_kv_bf16(
                q: *const f32,
                k_pool: *const u16,
                v_pool: *const u16,
                block_table: *const i32,
                out: *mut f32,
                n_heads: u32,
                cur_seq_len: u32,
                d_head: u32,
                scale: f32,
                page_size: u32,
            );
        }
        launch_paged_mha_decode_kv_bf16(
            q,
            k_pool,
            v_pool,
            block_table,
            out,
            n_heads as u32,
            cur_seq_len as u32,
            d_head as u32,
            scale,
            page_size as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Linear Position Interpolation for context extrapolation.
pub fn cuda_pos_embed_interpolate(
    pos_table: *const f32,
    out: *mut f32,
    pos: usize,
    trained_ctx_len: usize,
    max_ctx_len: usize,
    d_model: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_pos_embed_interpolate(
                pos_table: *const f32,
                out: *mut f32,
                pos: u32,
                trained_ctx_len: u32,
                max_ctx_len: u32,
                d_model: u32,
            );
        }
        launch_pos_embed_interpolate(
            pos_table,
            out,
            pos as u32,
            trained_ctx_len as u32,
            max_ctx_len as u32,
            d_model as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Rotary Position Embeddings (RoPE) applied to query or key vectors.
pub fn cuda_apply_rope(
    qk: *mut f32,
    pos: usize,
    n_heads: usize,
    d_head: usize,
    base_freq: f32,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_apply_rope(
                qk: *mut f32,
                pos: u32,
                n_heads: u32,
                d_head: u32,
                base_freq: f32,
            );
        }
        launch_apply_rope(
            qk,
            pos as u32,
            n_heads as u32,
            d_head as u32,
            base_freq,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Copy a 1D token vector into a paged physical pool block.
pub fn cuda_paged_copy_row(
    src: *const f32,
    pool: *mut f32,
    phys_block: i32,
    page_offset: usize,
    page_size: usize,
    d_model: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_paged_copy_row(
                src: *const f32,
                pool: *mut f32,
                phys_block: i32,
                page_offset: u32,
                page_size: u32,
                d_model: u32,
            );
        }
        launch_paged_copy_row(
            src,
            pool,
            phys_block,
            page_offset as u32,
            page_size as u32,
            d_model as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Copy a 1D float token vector cast directly to BF16 in a paged physical pool block.
pub fn cuda_paged_copy_row_f32_to_bf16(
    src: *const f32,
    pool: *mut u16,
    phys_block: i32,
    page_offset: usize,
    page_size: usize,
    d_model: usize,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_paged_copy_row_f32_to_bf16(
                src: *const f32,
                pool: *mut u16,
                phys_block: i32,
                page_offset: u32,
                page_size: u32,
                d_model: u32,
            );
        }
        launch_paged_copy_row_f32_to_bf16(
            src,
            pool,
            phys_block,
            page_offset as u32,
            page_size as u32,
            d_model as u32,
        );
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    Err(anyhow::Error::msg("CUDA kernels not compiled"))
}

/// Batched f64 (complex128) Lindblad RK4 forward or Heisenberg-adjoint evolution on GPU.
#[allow(clippy::too_many_arguments)]
pub fn cuda_lindblad_batch_rk4_f64(
    rho_re: &[f64],
    rho_im: &[f64],
    h_re: &[f64],
    h_im: &[f64],
    l_re: &[f64],
    l_im: &[f64],
    gammas: &[f64],
    batch: usize,
    d: usize,
    dt: f64,
    steps: usize,
    is_adjoint: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let dd = d * d;
    let total = batch * dd;
    if rho_re.len() != total || rho_im.len() != total {
        return Err(anyhow::anyhow!(
            "rho_re/im len must equal batch*d*d ({total})"
        ));
    }
    if h_re.len() != dd || h_im.len() != dd {
        return Err(anyhow::anyhow!("h_re/im len must equal d*d ({dd})"));
    }
    let n_jump = gammas.len();
    if l_re.len() != n_jump * dd || l_im.len() != n_jump * dd {
        return Err(anyhow::anyhow!(
            "l_re/im len must equal n_jump*d*d ({})",
            n_jump * dd
        ));
    }

    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn launch_lindblad_batch_rk4_f64(
                host_rho_re: *const f64,
                host_rho_im: *const f64,
                host_h_re: *const f64,
                host_h_im: *const f64,
                host_l_re: *const f64,
                host_l_im: *const f64,
                host_gammas: *const f64,
                n_jump: i32,
                batch: i32,
                d: i32,
                dt: f64,
                steps: i32,
                is_adjoint: i32,
                host_out_re: *mut f64,
                host_out_im: *mut f64,
            ) -> i32;
        }
        let mut out_re = vec![0.0f64; total];
        let mut out_im = vec![0.0f64; total];
        let rc = launch_lindblad_batch_rk4_f64(
            rho_re.as_ptr(),
            rho_im.as_ptr(),
            h_re.as_ptr(),
            h_im.as_ptr(),
            if n_jump > 0 { l_re.as_ptr() } else { std::ptr::null() },
            if n_jump > 0 { l_im.as_ptr() } else { std::ptr::null() },
            if n_jump > 0 { gammas.as_ptr() } else { std::ptr::null() },
            n_jump as i32,
            batch as i32,
            d as i32,
            dt,
            steps as i32,
            if is_adjoint { 1 } else { 0 },
            out_re.as_mut_ptr(),
            out_im.as_mut_ptr(),
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("launch_lindblad_batch_rk4_f64 failed ({rc})"));
        }
        return Ok((out_re, out_im));
    }

    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (dt, steps, is_adjoint);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}
/// Fused Shared-Memory Multi-Head Delta-Rule Fast-Weight Scan on GPU (`sm_120`).
///
/// Each CUDA block owns one `(batch, head)` and keeps the entire `D x D` fast-weight
/// associative matrix `M_h` in on-chip shared memory across all `T` tokens (`O(1)` VRAM).
/// Returns `(out_flat [BH * T * D], kernel_time_us)`.
pub fn cuda_delta_scan_fwd_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    bh: usize,
    seq_len: usize,
    d_head: usize,
) -> Result<(Vec<f32>, f32)> {
    let total = bh * seq_len * d_head;
    if q.len() != total || k.len() != total || v.len() != total {
        return Err(anyhow::anyhow!(
            "q/k/v len must equal BH*T*D ({total})"
        ));
    }
    if alphas.len() != bh || betas.len() != bh {
        return Err(anyhow::anyhow!(
            "alphas/betas len must equal BH ({bh})"
        ));
    }
    if d_head == 0 || d_head > 128 {
        return Err(anyhow::anyhow!("d_head ({d_head}) must be in 1..=128"));
    }

    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_delta_scan_fwd_host(
                h_q: *const f32,
                h_k: *const f32,
                h_v: *const f32,
                h_alphas: *const f32,
                h_betas: *const f32,
                h_out: *mut f32,
                bh: i32,
                t: i32,
                d: i32,
                out_kernel_us: *mut f32,
            ) -> i32;
        }
        let mut out = vec![0.0f32; total];
        let mut kernel_us = 0.0f32;
        let rc = run_delta_scan_fwd_host(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alphas.as_ptr(),
            betas.as_ptr(),
            out.as_mut_ptr(),
            bh as i32,
            seq_len as i32,
            d_head as i32,
            &mut kernel_us,
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_delta_scan_fwd_host failed ({rc})"));
        }
        return Ok((out, kernel_us));
    }

    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (q, k, v, alphas, betas);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Result of fused SMEM forward + chunk-checkpointed exact adjoint backward
/// for Signed Householder-Gated DeltaNet (`gated_delta_scan.cu`).
#[derive(Clone, Debug)]
pub struct GatedDeltaCudaResult {
    pub out: Vec<f32>,
    pub dq: Vec<f32>,
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
    pub dalphas: Vec<f32>,
    pub dbetas: Vec<f32>,
    pub fwd_us: f32,
    pub bwd_us: f32,
    pub vram_bytes: usize,
}

/// Execute Signed Householder-Gated DeltaNet forward + exact chunk-checkpointed
/// reverse-mode adjoint backward on GPU (`sm_120`).
#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_delta_fwd_bwd_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    dout: &[f32],
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
) -> Result<GatedDeltaCudaResult> {
    let total_qkv = bh * seq_len * d_head;
    let total_ab = bh * seq_len;
    if q.len() != total_qkv || k.len() != total_qkv || v.len() != total_qkv || dout.len() != total_qkv {
        return Err(anyhow::anyhow!("q/k/v/dout len must equal BH*T*D ({total_qkv})"));
    }
    if alphas.len() != total_ab || betas.len() != total_ab {
        return Err(anyhow::anyhow!("alphas/betas len must equal BH*T ({total_ab})"));
    }
    if d_head == 0 || d_head > 64 {
        return Err(anyhow::anyhow!("d_head ({d_head}) must be in 1..=64"));
    }
    if chunk_size == 0 || chunk_size > 64 {
        return Err(anyhow::anyhow!("chunk_size ({chunk_size}) must be in 1..=64"));
    }

    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_gated_delta_fwd_bwd_host(
                h_q: *const f32,
                h_k: *const f32,
                h_v: *const f32,
                h_alphas: *const f32,
                h_betas: *const f32,
                h_dout: *const f32,
                h_out: *mut f32,
                h_dq: *mut f32,
                h_dk: *mut f32,
                h_dv: *mut f32,
                h_dalphas: *mut f32,
                h_dbetas: *mut f32,
                bh: i32,
                t: i32,
                d: i32,
                chunk_size: i32,
                out_fwd_us: *mut f32,
                out_bwd_us: *mut f32,
                out_vram_bytes: *mut usize,
            ) -> i32;
        }
        let mut out = vec![0.0f32; total_qkv];
        let mut dq = vec![0.0f32; total_qkv];
        let mut dk = vec![0.0f32; total_qkv];
        let mut dv = vec![0.0f32; total_qkv];
        let mut dalphas = vec![0.0f32; total_ab];
        let mut dbetas = vec![0.0f32; total_ab];
        let mut fwd_us = 0.0f32;
        let mut bwd_us = 0.0f32;
        let mut vram_bytes = 0usize;
        let rc = run_gated_delta_fwd_bwd_host(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alphas.as_ptr(),
            betas.as_ptr(),
            dout.as_ptr(),
            out.as_mut_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dalphas.as_mut_ptr(),
            dbetas.as_mut_ptr(),
            bh as i32,
            seq_len as i32,
            d_head as i32,
            chunk_size as i32,
            &mut fwd_us,
            &mut bwd_us,
            &mut vram_bytes,
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_gated_delta_fwd_bwd_host failed ({rc})"));
        }
        return Ok(GatedDeltaCudaResult {
            out,
            dq,
            dk,
            dv,
            dalphas,
            dbetas,
            fwd_us,
            bwd_us,
            vram_bytes,
        });
    }

    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (q, k, v, alphas, betas, dout, chunk_size);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Zero-copy Chunkwise WY + cuBLAS Tensor-Core Signed Householder-Gated DeltaNet forward (device pointers).
/// Returns reusable workspace size in bytes.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_delta_wy_fwd_dev(
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    alphas_ptr: u64,
    betas_ptr: u64,
    out_ptr: u64,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> Result<usize> {
    if d_head == 0 || d_head > 64 {
        return Err(anyhow::anyhow!("d_head ({d_head}) must be in 1..=64"));
    }
    if chunk_size == 0 || chunk_size > 64 {
        return Err(anyhow::anyhow!("chunk_size ({chunk_size}) must be in 1..=64"));
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_gated_delta_wy_fwd_dev(
                q_ptr: u64,
                k_ptr: u64,
                v_ptr: u64,
                alphas_ptr: u64,
                betas_ptr: u64,
                out_ptr: u64,
                bh: i32,
                t: i32,
                d: i32,
                chunk_size: i32,
                use_tf32: i32,
                out_workspace_bytes: *mut usize,
            ) -> i32;
        }
        let mut ws_bytes = 0usize;
        let rc = run_gated_delta_wy_fwd_dev(
            q_ptr,
            k_ptr,
            v_ptr,
            alphas_ptr,
            betas_ptr,
            out_ptr,
            bh as i32,
            seq_len as i32,
            d_head as i32,
            chunk_size as i32,
            if use_tf32 { 1 } else { 0 },
            &mut ws_bytes,
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_gated_delta_wy_fwd_dev failed ({rc})"));
        }
        return Ok(ws_bytes);
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (q_ptr, k_ptr, v_ptr, alphas_ptr, betas_ptr, out_ptr, bh, seq_len, use_tf32);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Zero-copy Chunkwise WY + cuBLAS Tensor-Core Signed Householder-Gated DeltaNet backward (device pointers).
/// Must follow a matching `cuda_gated_delta_wy_fwd_dev` call with the same `(bh, seq_len, d_head, chunk_size)`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_delta_wy_bwd_dev(
    dout_ptr: u64,
    dq_ptr: u64,
    dk_ptr: u64,
    dv_ptr: u64,
    dalphas_ptr: u64,
    dbetas_ptr: u64,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_gated_delta_wy_bwd_dev(
                dout_ptr: u64,
                dq_ptr: u64,
                dk_ptr: u64,
                dv_ptr: u64,
                dalphas_ptr: u64,
                dbetas_ptr: u64,
                bh: i32,
                t: i32,
                d: i32,
                chunk_size: i32,
                use_tf32: i32,
            ) -> i32;
        }
        let rc = run_gated_delta_wy_bwd_dev(
            dout_ptr,
            dq_ptr,
            dk_ptr,
            dv_ptr,
            dalphas_ptr,
            dbetas_ptr,
            bh as i32,
            seq_len as i32,
            d_head as i32,
            chunk_size as i32,
            if use_tf32 { 1 } else { 0 },
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_gated_delta_wy_bwd_dev failed ({rc})"));
        }
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (dout_ptr, dq_ptr, dk_ptr, dv_ptr, dalphas_ptr, dbetas_ptr, bh, seq_len, d_head, chunk_size, use_tf32);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Host-pointer runner for Chunkwise WY + cuBLAS Tensor-Core Signed Householder-Gated DeltaNet.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_delta_wy_fwd_bwd_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    dout: &[f32],
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> Result<GatedDeltaCudaResult> {
    let total_qkv = bh * seq_len * d_head;
    let total_ab = bh * seq_len;
    if q.len() != total_qkv || k.len() != total_qkv || v.len() != total_qkv || dout.len() != total_qkv {
        return Err(anyhow::anyhow!("q/k/v/dout len must equal BH*T*D ({total_qkv})"));
    }
    if alphas.len() != total_ab || betas.len() != total_ab {
        return Err(anyhow::anyhow!("alphas/betas len must equal BH*T ({total_ab})"));
    }
    if d_head == 0 || d_head > 64 {
        return Err(anyhow::anyhow!("d_head ({d_head}) must be in 1..=64"));
    }
    if chunk_size == 0 || chunk_size > 64 {
        return Err(anyhow::anyhow!("chunk_size ({chunk_size}) must be in 1..=64"));
    }

    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_gated_delta_wy_fwd_bwd_host(
                h_q: *const f32,
                h_k: *const f32,
                h_v: *const f32,
                h_alphas: *const f32,
                h_betas: *const f32,
                h_dout: *const f32,
                h_out: *mut f32,
                h_dq: *mut f32,
                h_dk: *mut f32,
                h_dv: *mut f32,
                h_dalphas: *mut f32,
                h_dbetas: *mut f32,
                bh: i32,
                t: i32,
                d: i32,
                chunk_size: i32,
                use_tf32: i32,
                out_fwd_us: *mut f32,
                out_bwd_us: *mut f32,
                out_vram_bytes: *mut usize,
            ) -> i32;
        }
        let mut out = vec![0.0f32; total_qkv];
        let mut dq = vec![0.0f32; total_qkv];
        let mut dk = vec![0.0f32; total_qkv];
        let mut dv = vec![0.0f32; total_qkv];
        let mut dalphas = vec![0.0f32; total_ab];
        let mut dbetas = vec![0.0f32; total_ab];
        let mut fwd_us = 0.0f32;
        let mut bwd_us = 0.0f32;
        let mut vram_bytes = 0usize;
        let rc = run_gated_delta_wy_fwd_bwd_host(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alphas.as_ptr(),
            betas.as_ptr(),
            dout.as_ptr(),
            out.as_mut_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dalphas.as_mut_ptr(),
            dbetas.as_mut_ptr(),
            bh as i32,
            seq_len as i32,
            d_head as i32,
            chunk_size as i32,
            if use_tf32 { 1 } else { 0 },
            &mut fwd_us,
            &mut bwd_us,
            &mut vram_bytes,
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_gated_delta_wy_fwd_bwd_host failed ({rc})"));
        }
        return Ok(GatedDeltaCudaResult {
            out,
            dq,
            dk,
            dv,
            dalphas,
            dbetas,
            fwd_us,
            bwd_us,
            vram_bytes,
        });
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (q, k, v, alphas, betas, dout, chunk_size, use_tf32);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Pooled zero-copy Chunkwise WY forward (safe for multi-layer PyTorch autograd).
/// Returns `(slot_id, workspace_bytes)`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_delta_wy_fwd_pooled(
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    alphas_ptr: u64,
    betas_ptr: u64,
    out_ptr: u64,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> Result<(i32, usize)> {
    if d_head == 0 || d_head > 64 {
        return Err(anyhow::anyhow!("d_head ({d_head}) must be in 1..=64"));
    }
    if chunk_size == 0 || chunk_size > 64 {
        return Err(anyhow::anyhow!("chunk_size ({chunk_size}) must be in 1..=64"));
    }
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_gated_delta_wy_fwd_pooled(
                q_ptr: u64,
                k_ptr: u64,
                v_ptr: u64,
                alphas_ptr: u64,
                betas_ptr: u64,
                out_ptr: u64,
                bh: i32,
                t: i32,
                d: i32,
                chunk_size: i32,
                use_tf32: i32,
                out_slot: *mut i32,
                out_workspace_bytes: *mut usize,
            ) -> i32;
        }
        let mut slot = -1i32;
        let mut ws_bytes = 0usize;
        let rc = run_gated_delta_wy_fwd_pooled(
            q_ptr, k_ptr, v_ptr, alphas_ptr, betas_ptr, out_ptr,
            bh as i32, seq_len as i32, d_head as i32, chunk_size as i32,
            if use_tf32 { 1 } else { 0 },
            &mut slot, &mut ws_bytes,
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_gated_delta_wy_fwd_pooled failed ({rc})"));
        }
        return Ok((slot, ws_bytes));
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (q_ptr, k_ptr, v_ptr, alphas_ptr, betas_ptr, out_ptr, bh, seq_len, use_tf32);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Pooled zero-copy Chunkwise WY backward; releases `slot` back to the pool.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_delta_wy_bwd_pooled(
    slot: i32,
    dout_ptr: u64,
    dq_ptr: u64,
    dk_ptr: u64,
    dv_ptr: u64,
    dalphas_ptr: u64,
    dbetas_ptr: u64,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> Result<()> {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn run_gated_delta_wy_bwd_pooled(
                slot: i32,
                dout_ptr: u64,
                dq_ptr: u64,
                dk_ptr: u64,
                dv_ptr: u64,
                dalphas_ptr: u64,
                dbetas_ptr: u64,
                bh: i32,
                t: i32,
                d: i32,
                chunk_size: i32,
                use_tf32: i32,
            ) -> i32;
        }
        let rc = run_gated_delta_wy_bwd_pooled(
            slot, dout_ptr, dq_ptr, dk_ptr, dv_ptr, dalphas_ptr, dbetas_ptr,
            bh as i32, seq_len as i32, d_head as i32, chunk_size as i32,
            if use_tf32 { 1 } else { 0 },
        );
        if rc != 0 {
            return Err(anyhow::anyhow!("run_gated_delta_wy_bwd_pooled failed ({rc})"));
        }
        return Ok(());
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = (slot, dout_ptr, dq_ptr, dk_ptr, dv_ptr, dalphas_ptr, dbetas_ptr, bh, seq_len, d_head, chunk_size, use_tf32);
        Err(anyhow::Error::msg("CUDA kernels not compiled"))
    }
}

/// Return a single pooled Chunkwise WY workspace slot without running backward (for eval/no_grad).
pub fn cuda_gated_delta_wy_release_slot(slot: i32) {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn release_gated_delta_wy_slot(slot: i32);
        }
        release_gated_delta_wy_slot(slot);
    }
    #[cfg(not(darkforest_cuda_kernels))]
    {
        let _ = slot;
    }
}

/// Free all pooled Chunkwise WY device workspaces.
pub fn cuda_gated_delta_wy_release_pool() {
    #[cfg(darkforest_cuda_kernels)]
    unsafe {
        extern "C" {
            fn release_gated_delta_wy_pool();
        }
        release_gated_delta_wy_pool();
    }
}
