// Fused Shared-Memory Multi-Head Delta-Rule Fast-Weight Scan Kernel (sm_120).
//
// Each CUDA block owns one (batch, head) slice and keeps the entire D x D
// fast-weight associative state M_h directly in on-chip shared memory:
//   - Zero global memory traffic for M_h across all T tokens (O(1) VRAM state)
//   - L2-normalizes q_t and k_t on-chip inside the kernel
//   - Computes causal read out_t = q_t^T M_{t-1}, predictive error
//     e_t = v_t - alpha * (k_t^T M_{t-1}), and rank-1 error-correcting update
//     M_t = alpha * M_{t-1} + beta * k_t e_t^T in a single fused kernel launch.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void delta_scan_fwd_kernel(
    const float* __restrict__ Q,       // [BH, T, D]
    const float* __restrict__ K,       // [BH, T, D]
    const float* __restrict__ V,       // [BH, T, D]
    const float* __restrict__ alphas,  // [BH]
    const float* __restrict__ betas,   // [BH]
    float* __restrict__ Out,           // [BH, T, D]
    float* __restrict__ M_state,       // [BH, D, D] (in/out for chunkwise continuation; optional)
    int T,
    int D
) {
    int bh = blockIdx.x;
    int j = threadIdx.x;
    if (j >= D) return;

    // Dynamic shared memory layout:
    //   s_M  : D * D floats (fast-weight state matrix, row-major)
    //   s_q  : D floats
    //   s_k  : D floats
    //   s_v  : D floats
    //   s_red: 2 * D floats (for L2-norm reduction of q and k)
    extern __shared__ float smem[];
    float* s_M   = smem;
    float* s_q   = s_M + D * D;
    float* s_k   = s_q + D;
    float* s_v   = s_k + D;
    float* s_rq  = s_v + D;
    float* s_rk  = s_rq + D;

    float alpha = alphas[bh];
    float beta  = betas[bh];

    // Load initial fast-weight state M_0 (or zero-initialize)
    if (M_state != nullptr) {
        const float* m_ptr = M_state + (size_t)bh * D * D;
        for (int i = 0; i < D; ++i) {
            s_M[i * D + j] = m_ptr[i * D + j];
        }
    } else {
        for (int i = 0; i < D; ++i) {
            s_M[i * D + j] = 0.0f;
        }
    }
    __syncthreads();

    size_t bh_off = (size_t)bh * T * D;

    for (int t = 0; t < T; ++t) {
        size_t tok_off = bh_off + (size_t)t * D + j;
        float qj = Q[tok_off];
        float kj = K[tok_off];
        float vj = V[tok_off];

        s_q[j]  = qj;
        s_k[j]  = kj;
        s_v[j]  = vj;
        s_rq[j] = qj * qj;
        s_rk[j] = kj * kj;
        __syncthreads();

        // Parallel reduction for L2 norms of q_t and k_t
        if (j == 0) {
            float sum_q = 1e-5f;
            float sum_k = 1e-5f;
            for (int i = 0; i < D; ++i) {
                sum_q += s_rq[i];
                sum_k += s_rk[i];
            }
            s_rq[0] = rsqrtf(sum_q);
            s_rk[0] = rsqrtf(sum_k);
        }
        __syncthreads();

        float inv_q = s_rq[0];
        float inv_k = s_rk[0];
        s_q[j] = qj * inv_q;
        s_k[j] = kj * inv_k;
        __syncthreads();

        // Thread j computes column j of both:
        //   out_j  = sum_i s_q[i] * M[i, j]
        //   pred_j = sum_i s_k[i] * M[i, j]
        float out_j  = 0.0f;
        float pred_j = 0.0f;
        for (int i = 0; i < D; ++i) {
            float mij = s_M[i * D + j];
            out_j  = fmaf(s_q[i], mij, out_j);
            pred_j = fmaf(s_k[i], mij, pred_j);
        }

        Out[tok_off] = out_j;

        // Rank-1 error-correcting Delta-Rule update on column j in SMEM
        float err_j = s_v[j] - alpha * pred_j;
        float b_err = beta * err_j;
        for (int i = 0; i < D; ++i) {
            int idx = i * D + j;
            s_M[idx] = fmaf(alpha, s_M[idx], s_k[i] * b_err);
        }
        __syncthreads();
    }

    // Write back final M_T state if requested (for chunkwise / streaming continuation)
    if (M_state != nullptr) {
        float* m_ptr = M_state + (size_t)bh * D * D;
        for (int i = 0; i < D; ++i) {
            m_ptr[i * D + j] = s_M[i * D + j];
        }
    }
}

extern "C" {

int launch_delta_scan_fwd(
    const float* d_Q,
    const float* d_K,
    const float* d_V,
    const float* d_alphas,
    const float* d_betas,
    float* d_Out,
    float* d_M_state,
    int BH,
    int T,
    int D
) {
    if (BH <= 0 || T <= 0 || D <= 0 || D > 128) return -1;
    size_t smem_bytes = (size_t)(D * D + 5 * D) * sizeof(float);
    delta_scan_fwd_kernel<<<BH, D, smem_bytes>>>(
        d_Q, d_K, d_V, d_alphas, d_betas, d_Out, d_M_state, T, D
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

/// Host-convenience launcher for benchmarking & CPU-parity verification:
/// uploads Q, K, V, alphas, betas -> runs fused SMEM Delta-Rule scan -> downloads Out
/// and reports pure GPU kernel execution time in microseconds.
int run_delta_scan_fwd_host(
    const float* h_Q,
    const float* h_K,
    const float* h_V,
    const float* h_alphas,
    const float* h_betas,
    float* h_Out,
    int BH,
    int T,
    int D,
    float* out_kernel_us
) {
    if (BH <= 0 || T <= 0 || D <= 0 || D > 128) return -1;
    size_t n_elem = (size_t)BH * T * D;
    size_t bytes_qkv = n_elem * sizeof(float);
    size_t bytes_bh  = (size_t)BH * sizeof(float);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Out = nullptr;
    float *d_a = nullptr, *d_b = nullptr;

    if (cudaMalloc(&d_Q, bytes_qkv) != cudaSuccess) return -2;
    if (cudaMalloc(&d_K, bytes_qkv) != cudaSuccess) { cudaFree(d_Q); return -2; }
    if (cudaMalloc(&d_V, bytes_qkv) != cudaSuccess) { cudaFree(d_Q); cudaFree(d_K); return -2; }
    if (cudaMalloc(&d_Out, bytes_qkv) != cudaSuccess) { cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); return -2; }
    if (cudaMalloc(&d_a, bytes_bh) != cudaSuccess) { cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Out); return -2; }
    if (cudaMalloc(&d_b, bytes_bh) != cudaSuccess) { cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Out); cudaFree(d_a); return -2; }

    cudaMemcpy(d_Q, h_Q, bytes_qkv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes_qkv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes_qkv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_alphas, bytes_bh, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_betas, bytes_bh, cudaMemcpyHostToDevice);

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    size_t smem_bytes = (size_t)(D * D + 5 * D) * sizeof(float);
    cudaEventRecord(ev_start);
    delta_scan_fwd_kernel<<<BH, D, smem_bytes>>>(d_Q, d_K, d_V, d_a, d_b, d_Out, nullptr, T, D);
    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    if (out_kernel_us != nullptr) {
        *out_kernel_us = ms * 1000.0f;
    }

    cudaError_t err = cudaGetLastError();
    cudaMemcpy(h_Out, d_Out, bytes_qkv, cudaMemcpyDeviceToHost);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_Out);
    cudaFree(d_a);
    cudaFree(d_b);

    return (err == cudaSuccess) ? 0 : (int)err;
}

} // extern "C"
