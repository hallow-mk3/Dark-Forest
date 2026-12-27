// Fused Shared-Memory Signed Householder-Gated DeltaNet Forward &
// Chunk-Checkpointed Exact Reverse-Mode Adjoint Backward Kernel (sm_120).
//
// Per-token update (BH independent (batch, head) blocks):
//   q_tilde = q_t / sqrt(||q_t||^2 + eps)
//   k_tilde = k_t / sqrt(||k_t||^2 + eps)
//   out_t   = q_tilde^T M_{t-1}
//   v_hat   = k_tilde^T M_{t-1}
//   e_t     = v_t - alpha_t * v_hat
//   M_t     = alpha_t * M_{t-1} + beta_t * k_tilde * e_t^T
//
// Supporting per-token alpha_t in (0, 1) and signed Householder beta_t in (0, 2)
// gives transition eigenvalue (1 - beta_t) in (-1, 1) with exact spectral norm <= 1.
//
// Memory scaling:
//   - Forward keeps M in on-chip SMEM (~17.3 KB at D=64), saving 1 checkpoint per C tokens.
//   - Backward keeps M_replay and dM in on-chip SMEM (~34.8 KB at D=64) and uses ONE
//     fixed-size global chunk buffer [BH, C, D, D] independent of sequence length T.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define GD_EPS 1e-5f

__global__ void gated_delta_scan_fwd_kernel(
    const float* __restrict__ Q,       // [BH, T, D]
    const float* __restrict__ K,       // [BH, T, D]
    const float* __restrict__ V,       // [BH, T, D]
    const float* __restrict__ Alphas,  // [BH, T]
    const float* __restrict__ Betas,   // [BH, T]
    float* __restrict__ Out,           // [BH, T, D]
    float* __restrict__ M_ckpts,       // [BH, num_chunks, D, D] (optional)
    float* __restrict__ M_final,       // [BH, D, D] (optional)
    int T,
    int D,
    int chunk_size,
    int num_chunks
) {
    int bh = blockIdx.x;
    int j  = threadIdx.x;
    if (j >= D) return;

    extern __shared__ float smem[];
    float* s_M  = smem;              // D * D
    float* s_q  = s_M + D * D;       // D
    float* s_k  = s_q + D;           // D
    float* s_v  = s_k + D;           // D
    float* s_rq = s_v + D;           // D
    float* s_rk = s_rq + D;          // D

    for (int i = 0; i < D; ++i) {
        s_M[i * D + j] = 0.0f;
    }
    __syncthreads();

    size_t bh_td = (size_t)bh * (size_t)T * (size_t)D;
    size_t bh_t  = (size_t)bh * (size_t)T;
    size_t dd    = (size_t)D * (size_t)D;

    for (int t = 0; t < T; ++t) {
        if (M_ckpts != nullptr && (t % chunk_size) == 0) {
            int c = t / chunk_size;
            float* ck = M_ckpts + ((size_t)bh * (size_t)num_chunks + (size_t)c) * dd;
            for (int i = 0; i < D; ++i) {
                ck[i * D + j] = s_M[i * D + j];
            }
        }

        size_t tok_off = bh_td + (size_t)t * (size_t)D + (size_t)j;
        float qj = Q[tok_off];
        float kj = K[tok_off];
        float vj = V[tok_off];
        float alpha = Alphas[bh_t + (size_t)t];
        float beta  = Betas[bh_t + (size_t)t];

        s_v[j]  = vj;
        s_rq[j] = qj * qj;
        s_rk[j] = kj * kj;
        __syncthreads();

        if (j == 0) {
            float sq = GD_EPS;
            float sk = GD_EPS;
            for (int i = 0; i < D; ++i) {
                sq += s_rq[i];
                sk += s_rk[i];
            }
            s_rq[0] = rsqrtf(sq);
            s_rk[0] = rsqrtf(sk);
        }
        __syncthreads();

        s_q[j] = qj * s_rq[0];
        s_k[j] = kj * s_rk[0];
        __syncthreads();

        float out_j  = 0.0f;
        float pred_j = 0.0f;
        for (int i = 0; i < D; ++i) {
            float mij = s_M[i * D + j];
            out_j  = fmaf(s_q[i], mij, out_j);
            pred_j = fmaf(s_k[i], mij, pred_j);
        }
        Out[tok_off] = out_j;

        float err_j = s_v[j] - alpha * pred_j;
        float b_err = beta * err_j;
        for (int i = 0; i < D; ++i) {
            int idx = i * D + j;
            s_M[idx] = fmaf(alpha, s_M[idx], s_k[i] * b_err);
        }
        __syncthreads();
    }

    if (M_final != nullptr) {
        float* mp = M_final + (size_t)bh * dd;
        for (int i = 0; i < D; ++i) {
            mp[i * D + j] = s_M[i * D + j];
        }
    }
}

__global__ void gated_delta_scan_bwd_kernel(
    const float* __restrict__ Q,           // [BH, T, D]
    const float* __restrict__ K,           // [BH, T, D]
    const float* __restrict__ V,           // [BH, T, D]
    const float* __restrict__ Alphas,      // [BH, T]
    const float* __restrict__ Betas,       // [BH, T]
    const float* __restrict__ dOut,        // [BH, T, D]
    const float* __restrict__ M_ckpts,     // [BH, num_chunks, D, D]
    float* __restrict__ M_chunk_buf,       // [BH, chunk_size, D, D]
    float* __restrict__ dQ,                // [BH, T, D]
    float* __restrict__ dK,                // [BH, T, D]
    float* __restrict__ dV,                // [BH, T, D]
    float* __restrict__ dAlphas,           // [BH, T]
    float* __restrict__ dBetas,            // [BH, T]
    int T,
    int D,
    int chunk_size,
    int num_chunks
) {
    int bh = blockIdx.x;
    int j  = threadIdx.x;
    if (j >= D) return;

    // Total dynamic SMEM = (2 * D * D + 11 * D) * 4 bytes (35,584 B at D=64)
    extern __shared__ float smem[];
    float* s_M     = smem;              // D * D (used for replay, then staging)
    float* s_dM    = s_M + D * D;       // D * D (reverse-mode adjoint state)
    float* s_q     = s_dM + D * D;      // D (normalized q)
    float* s_k     = s_q + D;           // D (normalized k)
    float* s_v     = s_k + D;           // D
    float* s_do    = s_v + D;           // D
    float* s_e     = s_do + D;          // D
    float* s_dvhat = s_e + D;           // D
    float* s_dq    = s_dvhat + D;       // D
    float* s_dk    = s_dq + D;          // D
    float* s_t1    = s_dk + D;          // D (also used for rq reduction)
    float* s_t2    = s_t1 + D;          // D (also used for rk reduction)
    float* s_t3    = s_t2 + D;          // D (dot_q reduction)

    for (int i = 0; i < D; ++i) {
        s_dM[i * D + j] = 0.0f;
    }
    __syncthreads();

    size_t bh_td = (size_t)bh * (size_t)T * (size_t)D;
    size_t bh_t  = (size_t)bh * (size_t)T;
    size_t dd    = (size_t)D * (size_t)D;
    float* chunk_base = M_chunk_buf + (size_t)bh * (size_t)chunk_size * dd;

    for (int c = num_chunks - 1; c >= 0; --c) {
        int t_start = c * chunk_size;
        int chunk_len = T - t_start;
        if (chunk_len > chunk_size) chunk_len = chunk_size;

        // 1. Load checkpoint M_{t_start - 1} into s_M
        const float* ck = M_ckpts + ((size_t)bh * (size_t)num_chunks + (size_t)c) * dd;
        for (int i = 0; i < D; ++i) {
            s_M[i * D + j] = ck[i * D + j];
        }
        __syncthreads();

        // 2. Forward micro-replay saving M_{t-1} for each token in this chunk
        for (int lt = 0; lt < chunk_len; ++lt) {
            int t = t_start + lt;
            float* slot = chunk_base + (size_t)lt * dd;
            for (int i = 0; i < D; ++i) {
                slot[i * D + j] = s_M[i * D + j];
            }

            size_t tok_off = bh_td + (size_t)t * (size_t)D + (size_t)j;
            float kj = K[tok_off];
            float vj = V[tok_off];
            float alpha = Alphas[bh_t + (size_t)t];
            float beta  = Betas[bh_t + (size_t)t];

            s_v[j]  = vj;
            s_t1[j] = kj * kj;
            __syncthreads();

            if (j == 0) {
                float sk = GD_EPS;
                for (int i = 0; i < D; ++i) sk += s_t1[i];
                s_t1[0] = rsqrtf(sk);
            }
            __syncthreads();

            s_k[j] = kj * s_t1[0];
            __syncthreads();

            float pred_j = 0.0f;
            for (int i = 0; i < D; ++i) {
                pred_j = fmaf(s_k[i], s_M[i * D + j], pred_j);
            }
            float b_err = beta * (s_v[j] - alpha * pred_j);
            for (int i = 0; i < D; ++i) {
                int idx = i * D + j;
                s_M[idx] = fmaf(alpha, s_M[idx], s_k[i] * b_err);
            }
            __syncthreads();
        }

        // 3. Exact reverse-mode adjoint sweep over this chunk
        for (int lt = chunk_len - 1; lt >= 0; --lt) {
            int t = t_start + lt;
            const float* M_prev = chunk_base + (size_t)lt * dd;
            size_t tok_off = bh_td + (size_t)t * (size_t)D + (size_t)j;

            float qj    = Q[tok_off];
            float kj    = K[tok_off];
            float vj    = V[tok_off];
            float doj   = dOut[tok_off];
            float alpha = Alphas[bh_t + (size_t)t];
            float beta  = Betas[bh_t + (size_t)t];

            s_v[j]  = vj;
            s_do[j] = doj;
            s_t1[j] = qj * qj;
            s_t2[j] = kj * kj;
            __syncthreads();

            if (j == 0) {
                float sq = GD_EPS;
                float sk = GD_EPS;
                for (int i = 0; i < D; ++i) {
                    sq += s_t1[i];
                    sk += s_t2[i];
                }
                s_t1[0] = rsqrtf(sq);
                s_t2[0] = rsqrtf(sk);
            }
            __syncthreads();

            float inv_q = s_t1[0];
            float inv_k = s_t2[0];
            s_q[j] = qj * inv_q;
            s_k[j] = kj * inv_k;
            __syncthreads();

            // Phase A: column-j reductions over M_prev and s_dM
            float ge_j      = 0.0f;
            float pred_j    = 0.0f;
            float col_dot_j = 0.0f;
            for (int i = 0; i < D; ++i) {
                float mp_ij = M_prev[i * D + j];
                float dm_ij = s_dM[i * D + j];
                ge_j      = fmaf(s_k[i], dm_ij, ge_j);
                pred_j    = fmaf(s_k[i], mp_ij, pred_j);
                col_dot_j = fmaf(dm_ij, mp_ij, col_dot_j);
            }
            float e_j     = s_v[j] - alpha * pred_j;
            float de_j    = beta * ge_j;
            float dvhat_j = -alpha * de_j;

            dV[tok_off] = de_j;
            s_e[j]      = e_j;
            s_dvhat[j]  = dvhat_j;
            s_t1[j]     = ge_j * e_j;                    // dBeta contrib
            s_t2[j]     = col_dot_j - de_j * pred_j;     // dAlpha contrib
            __syncthreads();

            // Phase B: row-i reductions (load M_prev row into s_M for coalesced reuse? Direct read is L1-cached)
            float dq_t = 0.0f;
            float dk_t = 0.0f;
            int row_off = j * D;
            for (int col = 0; col < D; ++col) {
                float mp_jc = M_prev[row_off + col];
                float dm_jc = s_dM[row_off + col];
                dq_t = fmaf(mp_jc, s_do[col], dq_t);
                dk_t = fmaf(beta * dm_jc, s_e[col], dk_t);
                dk_t = fmaf(mp_jc, s_dvhat[col], dk_t);
            }
            s_dq[j] = dq_t;
            s_dk[j] = dk_t;
            s_t3[j] = dq_t * s_q[j];
            __syncthreads();

            // Reduce dBeta, dAlpha, dot_q (dot_k computed cleanly using s_v as scratch after dV saved!)
            s_v[j] = dk_t * s_k[j];
            __syncthreads();

            if (j == 0) {
                float sb = 0.0f, sa = 0.0f, dot_q = 0.0f, dot_k = 0.0f;
                for (int i = 0; i < D; ++i) {
                    sb    += s_t1[i];
                    sa    += s_t2[i];
                    dot_q += s_t3[i];
                    dot_k += s_v[i];
                }
                dBetas[bh_t + (size_t)t]  = sb;
                dAlphas[bh_t + (size_t)t] = sa;
                s_t3[0] = dot_q;
                s_v[0]  = dot_k;
            }
            __syncthreads();

            float dot_q = s_t3[0];
            float dot_k = s_v[0];
            dQ[tok_off] = inv_q * (s_dq[j] - dot_q * s_q[j]);
            dK[tok_off] = inv_k * (s_dk[j] - dot_k * s_k[j]);

            // Phase C: exact adjoint state recurrence s_dM_{t-1}
            float do_j    = s_do[j];
            float dvhat_c = s_dvhat[j];
            for (int i = 0; i < D; ++i) {
                int idx = i * D + j;
                s_dM[idx] = alpha * s_dM[idx] + s_q[i] * do_j + s_k[i] * dvhat_c;
            }
            __syncthreads();
        }
    }
}

extern "C" {

int run_gated_delta_fwd_bwd_host(
    const float* h_Q,
    const float* h_K,
    const float* h_V,
    const float* h_Alphas,
    const float* h_Betas,
    const float* h_dOut,
    float* h_Out,
    float* h_dQ,
    float* h_dK,
    float* h_dV,
    float* h_dAlphas,
    float* h_dBetas,
    int BH,
    int T,
    int D,
    int chunk_size,
    float* out_fwd_us,
    float* out_bwd_us,
    size_t* out_vram_bytes
) {
    if (BH <= 0 || T <= 0 || D <= 0 || D > 64 || chunk_size <= 0 || chunk_size > 64) {
        return -1;
    }
    int num_chunks = (T + chunk_size - 1) / chunk_size;

    size_t n_qkv  = (size_t)BH * (size_t)T * (size_t)D;
    size_t n_ab   = (size_t)BH * (size_t)T;
    size_t dd     = (size_t)D * (size_t)D;
    size_t n_ckpt = (size_t)BH * (size_t)num_chunks * dd;
    size_t n_cbuf = (size_t)BH * (size_t)chunk_size * dd;

    size_t b_qkv  = n_qkv * sizeof(float);
    size_t b_ab   = n_ab * sizeof(float);
    size_t b_ckpt = n_ckpt * sizeof(float);
    size_t b_cbuf = n_cbuf * sizeof(float);

    if (out_vram_bytes != nullptr) {
        // 8 * [BH, T, D] (Q,K,V,Out,dOut,dQ,dK,dV) + 4 * [BH, T] + M_ckpts + M_chunk_buf
        *out_vram_bytes = 8 * b_qkv + 4 * b_ab + b_ckpt + b_cbuf;
    }

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Out = nullptr;
    float *d_dOut = nullptr, *d_dQ = nullptr, *d_dK = nullptr, *d_dV = nullptr;
    float *d_a = nullptr, *d_b = nullptr, *d_da = nullptr, *d_db = nullptr;
    float *d_ckpts = nullptr, *d_cbuf = nullptr;

    cudaError_t err = cudaSuccess;
    #define GD_ALLOC(ptr, bytes) do { err = cudaMalloc(&(ptr), (bytes)); if (err != cudaSuccess) goto cleanup; } while (0)
    GD_ALLOC(d_Q, b_qkv);
    GD_ALLOC(d_K, b_qkv);
    GD_ALLOC(d_V, b_qkv);
    GD_ALLOC(d_Out, b_qkv);
    GD_ALLOC(d_dOut, b_qkv);
    GD_ALLOC(d_dQ, b_qkv);
    GD_ALLOC(d_dK, b_qkv);
    GD_ALLOC(d_dV, b_qkv);
    GD_ALLOC(d_a, b_ab);
    GD_ALLOC(d_b, b_ab);
    GD_ALLOC(d_da, b_ab);
    GD_ALLOC(d_db, b_ab);
    GD_ALLOC(d_ckpts, b_ckpt);
    GD_ALLOC(d_cbuf, b_cbuf);
    #undef GD_ALLOC

    cudaMemcpy(d_Q, h_Q, b_qkv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, b_qkv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, b_qkv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_Alphas, b_ab, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_Betas, b_ab, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dOut, h_dOut, b_qkv, cudaMemcpyHostToDevice);

    {
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);

        size_t smem_fwd = (size_t)(D * D + 5 * D) * sizeof(float);
        size_t smem_bwd = (size_t)(2 * D * D + 11 * D) * sizeof(float);

        cudaEventRecord(e0);
        gated_delta_scan_fwd_kernel<<<BH, D, smem_fwd>>>(
            d_Q, d_K, d_V, d_a, d_b, d_Out, d_ckpts, nullptr, T, D, chunk_size, num_chunks
        );
        cudaEventRecord(e1);
        gated_delta_scan_bwd_kernel<<<BH, D, smem_bwd>>>(
            d_Q, d_K, d_V, d_a, d_b, d_dOut, d_ckpts, d_cbuf,
            d_dQ, d_dK, d_dV, d_da, d_db, T, D, chunk_size, num_chunks
        );
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);

        float fwd_ms = 0.0f, bwd_ms = 0.0f;
        cudaEventElapsedTime(&fwd_ms, e0, e1);
        cudaEventElapsedTime(&bwd_ms, e1, e2);
        if (out_fwd_us != nullptr) *out_fwd_us = fwd_ms * 1000.0f;
        if (out_bwd_us != nullptr) *out_bwd_us = bwd_ms * 1000.0f;

        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaEventDestroy(e2);
    }

    err = cudaGetLastError();
    if (err == cudaSuccess) {
        cudaMemcpy(h_Out, d_Out, b_qkv, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dQ, d_dQ, b_qkv, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dK, d_dK, b_qkv, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dV, d_dV, b_qkv, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dAlphas, d_da, b_ab, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dBetas, d_db, b_ab, cudaMemcpyDeviceToHost);
    }

cleanup:
    if (d_Q) cudaFree(d_Q);
    if (d_K) cudaFree(d_K);
    if (d_V) cudaFree(d_V);
    if (d_Out) cudaFree(d_Out);
    if (d_dOut) cudaFree(d_dOut);
    if (d_dQ) cudaFree(d_dQ);
    if (d_dK) cudaFree(d_dK);
    if (d_dV) cudaFree(d_dV);
    if (d_a) cudaFree(d_a);
    if (d_b) cudaFree(d_b);
    if (d_da) cudaFree(d_da);
    if (d_db) cudaFree(d_db);
    if (d_ckpts) cudaFree(d_ckpts);
    if (d_cbuf) cudaFree(d_cbuf);

    return (err == cudaSuccess) ? 0 : (int)err;
}

} // extern "C"
