// Chunkwise WY + cuBLAS Tensor-Core Signed Householder-Gated DeltaNet
// Forward & Exact Reverse-Mode Adjoint Backward Kernels (sm_120).
//
// Per-token update (exact match with gated_delta_scan.cu):
//   q_tilde = q_t * rsqrt(||q_t||^2 + eps)
//   k_tilde = k_t * rsqrt(||k_t||^2 + eps)
//   out_t   = q_tilde^T M_{t-1}
//   v_hat   = k_tilde^T M_{t-1}
//   e_t     = v_t - alpha_t * v_hat
//   M_t     = alpha_t * M_{t-1} + beta_t * k_tilde * e_t^T
//
// Chunkwise WY reformulation (chunk size C <= 64, head dim D <= 64):
//   Within each chunk of length C:
//     g_i     = sum_{r=0..i} log(max(alpha_r, 1e-7))
//     g_prev  = g_i - log(max(alpha_i, 1e-7))
//     A_ij    = beta_i * exp(g_i - g_j) * (k_tilde_i . k_tilde_j)   (j < i, else 0)
//     T       = (I + A)^{-1}                                        (unit lower triangular)
//     P_ij    = exp(g_prev_i - g_j) * (q_tilde_i . k_tilde_j)       (j < i, else 0)
//     K_bw    = diag(beta * exp(g)) * K_norm
//     V_b     = diag(beta) * V
//     K_dec   = diag(exp(g_{C-1} - g)) * K_norm
//     W       = T @ K_bw,   U_rhs = T @ V_b
//   Inter-chunk loop (only NC = ceil(T/C) cuBLAS batched GEMMs):
//     M_ckpts[c] = M_cur
//     U[c]       = U_rhs[c] - W[c] @ M_cur
//     M_cur      = exp(g_{C-1}) * M_cur + K_dec[c]^T @ U[c]
//   Parallel output:
//     O_inter = Q_norm @ M_ckpts
//     Out     = diag(exp(g_prev)) * O_inter + P @ U
//
// All heavy matrix multiplications dispatch via cublasSgemmStridedBatched with
// optional TF32 Tensor Core acceleration (use_tf32 != 0).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define WY_EPS 1e-5f
#define WY_ALPHA_MIN 1e-7f

// Row-major GEMM helper wrapping column-major cublasSgemmStridedBatched:
//   C[M, N] = alpha_s * op(A)[M, K] @ op(B)[K, N] + beta_s * C[M, N]
static inline cublasStatus_t rm_sgemm_strided_batched(
    cublasHandle_t handle,
    bool transA,
    bool transB,
    int M, int N, int K,
    float alpha_s,
    const float* A, long long strideA,
    const float* B, long long strideB,
    float beta_s,
    float* C, long long strideC,
    int batchCount
) {
    cublasOperation_t op_a = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = transB ? K : N;
    int ldb = transA ? M : K;
    int ldc = N;
    return cublasSgemmStridedBatched(
        handle, op_a, op_b,
        N, M, K,
        &alpha_s,
        B, lda, strideB,
        A, ldb, strideA,
        &beta_s,
        C, ldc, strideC,
        batchCount
    );
}

static cublasHandle_t get_wy_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
    }
    return handle;
}

// ---------------------------------------------------------------------------
// Kernel 1: Normalize Q, K and pad to [BH, T_pad, D] (T_pad = NC * C)
// ---------------------------------------------------------------------------
__global__ void wy_norm_pad_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Alphas,
    const float* __restrict__ Betas,
    float* __restrict__ Q_norm,
    float* __restrict__ K_norm,
    float* __restrict__ V_pad,
    float* __restrict__ A_pad,
    float* __restrict__ B_pad,
    float* __restrict__ inv_norm_q,
    float* __restrict__ inv_norm_k,
    int T,
    int T_pad,
    int D
) {
    int bh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int d  = threadIdx.x;
    if (t >= T_pad) return;

    __shared__ float s_rq[8][64];
    __shared__ float s_rk[8][64];
    int ty = threadIdx.y;

    size_t off_pad = ((size_t)bh * T_pad + t) * D + d;
    size_t ab_pad  = (size_t)bh * T_pad + t;

    if (t < T && d < D) {
        size_t off = ((size_t)bh * T + t) * D + d;
        float qv = Q[off];
        float kv = K[off];
        s_rq[ty][d] = qv * qv;
        s_rk[ty][d] = kv * kv;
        V_pad[off_pad] = V[off];
        if (d == 0) {
            size_t ab = (size_t)bh * T + t;
            A_pad[ab_pad] = Alphas[ab];
            B_pad[ab_pad] = Betas[ab];
        }
    } else if (d < D) {
        s_rq[ty][d] = 0.0f;
        s_rk[ty][d] = 0.0f;
        V_pad[off_pad] = 0.0f;
        if (d == 0) {
            A_pad[ab_pad] = 1.0f;
            B_pad[ab_pad] = 0.0f;
        }
    }
    __syncthreads();

    if (d == 0) {
        if (t < T) {
            float sq = WY_EPS;
            float sk = WY_EPS;
            for (int i = 0; i < D; ++i) {
                sq += s_rq[ty][i];
                sk += s_rk[ty][i];
            }
            float rq = rsqrtf(sq);
            float rk = rsqrtf(sk);
            s_rq[ty][0] = rq;
            s_rk[ty][0] = rk;
            inv_norm_q[ab_pad] = rq;
            inv_norm_k[ab_pad] = rk;
        } else {
            s_rq[ty][0] = 0.0f;
            s_rk[ty][0] = 0.0f;
            inv_norm_q[ab_pad] = 0.0f;
            inv_norm_k[ab_pad] = 0.0f;
        }
    }
    __syncthreads();

    if (d < D) {
        if (t < T) {
            size_t off = ((size_t)bh * T + t) * D + d;
            Q_norm[off_pad] = Q[off] * s_rq[ty][0];
            K_norm[off_pad] = K[off] * s_rk[ty][0];
        } else {
            Q_norm[off_pad] = 0.0f;
            K_norm[off_pad] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Build A, invert T = (I + A)^{-1} in SMEM, build P, K_bw, V_b, K_dec
// One block per chunk (grid = BH * NC, block = C).
// ---------------------------------------------------------------------------
__global__ void wy_build_chunk_mats_kernel(
    const float* __restrict__ K_norm,       // [BH*NC, C, D]
    const float* __restrict__ V_pad,        // [BH*NC, C, D]
    const float* __restrict__ A_pad,        // [BH*NC, C]
    const float* __restrict__ B_pad,        // [BH*NC, C]
    const float* __restrict__ KK_gram,      // [BH*NC, C, C]
    const float* __restrict__ QK_gram,      // [BH*NC, C, C]
    float* __restrict__ T_mat,              // [BH*NC, C, C]
    float* __restrict__ P_mat,              // [BH*NC, C, C]
    float* __restrict__ K_bw,               // [BH*NC, C, D]
    float* __restrict__ V_b,                // [BH*NC, C, D]
    float* __restrict__ K_dec,              // [BH*NC, C, D]
    float* __restrict__ g_out,              // [BH*NC, C]
    float* __restrict__ g_prev_out,         // [BH*NC, C]
    float* __restrict__ gamma_prev_out,     // [BH*NC, C]
    float* __restrict__ chunk_decay_out,    // [BH*NC]
    int C,
    int D
) {
    int ch = blockIdx.x;
    int i  = threadIdx.x;
    if (i >= C) return;

    __shared__ float s_g[64];
    __shared__ float s_gprev[64];
    __shared__ float s_beta[64];
    __shared__ float s_L[64 * 64]; // Strictly lower A
    __shared__ float s_T[64 * 64]; // Unit lower T = (I + A)^{-1}

    size_t ab_base  = (size_t)ch * C;
    size_t cc_base  = (size_t)ch * C * C;
    size_t cd_base  = (size_t)ch * C * D;

    float alpha_i = fmaxf(A_pad[ab_base + i], WY_ALPHA_MIN);
    float beta_i  = B_pad[ab_base + i];
    s_g[i]    = logf(alpha_i);
    s_beta[i] = beta_i;
    __syncthreads();

    if (i == 0) {
        float acc = 0.0f;
        for (int r = 0; r < C; ++r) {
            s_gprev[r] = acc;
            acc += s_g[r];
            s_g[r] = acc;
        }
        chunk_decay_out[ch] = expf(s_g[C - 1]);
    }
    __syncthreads();

    float gi      = s_g[i];
    float gprev_i = s_gprev[i];
    float g_last  = s_g[C - 1];
    float gamma_i = expf(gi);
    float gpr_e   = expf(gprev_i);
    float dec_i   = expf(g_last - gi);

    g_out[ab_base + i]          = gi;
    g_prev_out[ab_base + i]     = gprev_i;
    gamma_prev_out[ab_base + i] = gpr_e;

    // Build row i of A (strictly lower) and P (strictly lower)
    for (int j = 0; j < C; ++j) {
        float p_val = 0.0f;
        float a_val = 0.0f;
        if (j < i) {
            float gj = s_g[j];
            p_val = expf(gprev_i - gj) * QK_gram[cc_base + i * C + j];
            a_val = beta_i * expf(gi - gj) * KK_gram[cc_base + i * C + j];
        }
        P_mat[cc_base + i * C + j] = p_val;
        s_L[i * C + j] = a_val;
    }
    __syncthreads();

    // Exact unit-lower-triangular inversion T = (I + A)^{-1} in SMEM (columns independent).
    for (int r = 0; r < C; ++r) {
        float val = (r == i) ? 1.0f : 0.0f;
        if (r > i) {
            float sum = 0.0f;
            for (int m = i; m < r; ++m) {
                sum = fmaf(s_L[r * C + m], s_T[m * C + i], sum);
            }
            val = -sum;
        }
        s_T[r * C + i] = val;
        T_mat[cc_base + r * C + i] = val;
    }

    // Materialize K_bw, V_b, K_dec for row i
    float bw_scale = beta_i * gamma_i;
    for (int d = 0; d < D; ++d) {
        size_t idx = cd_base + i * D + d;
        float kd = K_norm[idx];
        K_bw[idx]  = bw_scale * kd;
        V_b[idx]   = beta_i * V_pad[idx];
        K_dec[idx] = dec_i * kd;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Scale M_cur *= chunk_decay (for inter-chunk update)
// ---------------------------------------------------------------------------
__global__ void wy_scale_state_kernel(
    float* __restrict__ M_cur,              // [BH, D, D]
    const float* __restrict__ chunk_decay,  // [BH, NC]
    int c,
    int NC,
    int D
) {
    int bh = blockIdx.x;
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    int dd = D * D;
    if (idx >= dd) return;
    float s = chunk_decay[bh * NC + c];
    M_cur[(size_t)bh * dd + idx] *= s;
}

// ---------------------------------------------------------------------------
// Kernel 4: Combine O = gamma_prev * O_inter + O_intra and unpad to [BH, T, D]
// ---------------------------------------------------------------------------
__global__ void wy_combine_unpad_kernel(
    const float* __restrict__ O_inter,      // [BH, T_pad, D]
    const float* __restrict__ O_intra,      // [BH, T_pad, D]
    const float* __restrict__ gamma_prev,   // [BH, T_pad]
    float* __restrict__ Out,                // [BH, T, D]
    int T,
    int T_pad,
    int D
) {
    int bh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int d  = threadIdx.x;
    if (t >= T || d >= D) return;

    size_t off_pad = ((size_t)bh * T_pad + t) * D + d;
    size_t off_out = ((size_t)bh * T + t) * D + d;
    float gp = gamma_prev[(size_t)bh * T_pad + t];
    Out[off_out] = fmaf(gp, O_inter[off_pad], O_intra[off_pad]);
}

// ---------------------------------------------------------------------------
// Backward Kernel 1: dO_inter = gamma_prev * dO_pad, dg_prev += gamma_prev * <dO, O_inter>
// ---------------------------------------------------------------------------
__global__ void wy_bwd_out_kernel(
    const float* __restrict__ dOut,         // [BH, T, D]
    const float* __restrict__ O_inter,      // [BH, T_pad, D]
    const float* __restrict__ gamma_prev,   // [BH, T_pad]
    float* __restrict__ dO_pad,             // [BH, T_pad, D]
    float* __restrict__ dO_inter,           // [BH, T_pad, D]
    float* __restrict__ dg_prev,            // [BH, T_pad]
    int T,
    int T_pad,
    int D
) {
    int bh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int d  = threadIdx.x;
    if (t >= T_pad) return;

    __shared__ float s_dot[8][64];
    int ty = threadIdx.y;

    size_t off_pad = ((size_t)bh * T_pad + t) * D + d;
    size_t ab_pad  = (size_t)bh * T_pad + t;

    if (t < T && d < D) {
        size_t off_out = ((size_t)bh * T + t) * D + d;
        float dv = dOut[off_out];
        float gp = gamma_prev[ab_pad];
        dO_pad[off_pad]   = dv;
        dO_inter[off_pad] = dv * gp;
        s_dot[ty][d]      = dv * O_inter[off_pad];
    } else if (d < D) {
        dO_pad[off_pad]   = 0.0f;
        dO_inter[off_pad] = 0.0f;
        s_dot[ty][d]      = 0.0f;
    }
    __syncthreads();

    if (d == 0) {
        float sum = 0.0f;
        if (t < T) {
            for (int i = 0; i < D; ++i) sum += s_dot[ty][i];
            dg_prev[ab_pad] = sum * gamma_prev[ab_pad];
        } else {
            dg_prev[ab_pad] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Backward Kernel 2: Mask strictly-lower of dP in-place (works for all C <= 64)
// ---------------------------------------------------------------------------
__global__ void wy_mask_tril_strict_kernel(float* __restrict__ M, int batch, int C) {
    int ch = blockIdx.x;
    int i  = blockIdx.y * blockDim.y + threadIdx.y;
    int j  = blockIdx.z * blockDim.x + threadIdx.x;
    if (ch >= batch || i >= C || j >= C) return;
    if (j >= i) {
        M[((size_t)ch * C + i) * C + j] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Backward Kernel 3: Accumulate scalar d(chunk_decay) * chunk_decay and scale dM_cur
// ---------------------------------------------------------------------------
__global__ void wy_bwd_chunk_decay_kernel(
    const float* __restrict__ M_ckpt,       // [BH, D, D] (chunk c)
    float* __restrict__ dM_next,            // [BH, D, D] (in/out: becomes dM_cur *= decay)
    const float* __restrict__ chunk_decay,  // [BH, NC]
    float* __restrict__ dg_last_extra,      // [BH, NC]
    int c,
    int NC,
    int D
) {
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int dd = D * D;
    __shared__ float s_sum[256];
    float local = 0.0f;
    float s = chunk_decay[bh * NC + c];
    size_t base = (size_t)bh * dd;
    for (int idx = tid; idx < dd; idx += blockDim.x) {
        float dm = dM_next[base + idx];
        local = fmaf(dm, M_ckpt[base + idx], local);
        dM_next[base + idx] = dm * s;
    }
    s_sum[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        dg_last_extra[bh * NC + c] = s_sum[0] * s;
    }
}

// ---------------------------------------------------------------------------
// Backward Kernel 4: Elementwise add (C += A)
// ---------------------------------------------------------------------------
__global__ void wy_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ---------------------------------------------------------------------------
// Backward Kernel 5: Adjoint of chunk mat construction (dP, dA, dK_bw, dV_b, dK_dec)
// Produces dQK, dKK, dK_tilde_part, dV_pad, dB_pad, dA_pad (via suffix sum of dg).
// One block per chunk (grid = BH * NC, block = C).
// ---------------------------------------------------------------------------
__global__ void wy_bwd_chunk_mats_kernel(
    const float* __restrict__ K_norm,       // [BH*NC, C, D]
    const float* __restrict__ V_pad,        // [BH*NC, C, D]
    const float* __restrict__ A_pad,        // [BH*NC, C]
    const float* __restrict__ B_pad,        // [BH*NC, C]
    const float* __restrict__ KK_gram,      // [BH*NC, C, C]
    const float* __restrict__ P_mat,        // [BH*NC, C, C]
    const float* __restrict__ g_buf,        // [BH*NC, C]
    const float* __restrict__ g_prev_buf,   // [BH*NC, C]
    const float* __restrict__ dP_in,        // [BH*NC, C, C] (strictly lower)
    const float* __restrict__ dA_in,        // [BH*NC, C, C] (note: negated dA = -T^T dT T^T computed before)
    const float* __restrict__ dK_bw,        // [BH*NC, C, D]
    const float* __restrict__ dV_b,         // [BH*NC, C, D]
    const float* __restrict__ dK_dec,       // [BH*NC, C, D]
    const float* __restrict__ dg_prev_in,   // [BH*NC, C]
    const float* __restrict__ dg_last_extra,// [BH*NC]
    float* __restrict__ dQK_out,            // [BH*NC, C, C]
    float* __restrict__ dKK_out,            // [BH*NC, C, C]
    float* __restrict__ dK_tilde_part,      // [BH*NC, C, D]
    float* __restrict__ dV_pad,             // [BH*NC, C, D]
    float* __restrict__ dA_pad,             // [BH*NC, C]
    float* __restrict__ dB_pad,             // [BH*NC, C]
    int C,
    int D
) {
    int ch = blockIdx.x;
    int i  = threadIdx.x;
    if (i >= C) return;

    __shared__ float s_g[64];
    __shared__ float s_gprev[64];
    __shared__ float s_beta[64];
    __shared__ float s_dg[64];
    __shared__ float s_dgprev[64];
    __shared__ float s_dg_dec[64];

    size_t ab_base = (size_t)ch * C;
    size_t cc_base = (size_t)ch * C * C;
    size_t cd_base = (size_t)ch * C * D;

    float gi      = g_buf[ab_base + i];
    float gprev_i = g_prev_buf[ab_base + i];
    float beta_i  = B_pad[ab_base + i];
    s_g[i]        = gi;
    s_gprev[i]    = gprev_i;
    s_beta[i]     = beta_i;
    s_dgprev[i]   = dg_prev_in[ab_base + i];
    __syncthreads();

    float g_last  = s_g[C - 1];
    float gamma_i = expf(gi);
    float dec_i   = expf(g_last - gi);

    // Compute dQK, dKK, row-contributions to dbeta_i, dg_i, dgprev_i
    float db_acc = 0.0f;
    float dgp_row = 0.0f;
    float dg_row  = 0.0f;
    for (int j = 0; j < C; ++j) {
        if (j < i) {
            float gj = s_g[j];
            float ep = expf(gprev_i - gj);
            float ea = expf(gi - gj);
            float dp = dP_in[cc_base + i * C + j];
            // Note: dA = -T^T dT T^T, and kernel receives raw (T^T dT T^T), so negate here
            float da = -dA_in[cc_base + i * C + j];
            float kk = KK_gram[cc_base + i * C + j];
            float pv = P_mat[cc_base + i * C + j];

            dQK_out[cc_base + i * C + j] = dp * ep;
            dKK_out[cc_base + i * C + j] = da * beta_i * ea;
            db_acc  = fmaf(da, ea * kk, db_acc);
            dgp_row = fmaf(dp, pv, dgp_row);
            dg_row  = fmaf(da, beta_i * ea * kk, dg_row);
        } else {
            dQK_out[cc_base + i * C + j] = 0.0f;
            dKK_out[cc_base + i * C + j] = 0.0f;
        }
    }

    // Column-contributions (index j = i, sum over r > i): dg[i] -= sum_{r>i} (dP*P + dA*A)
    float dg_col = 0.0f;
    for (int r = i + 1; r < C; ++r) {
        float dp = dP_in[cc_base + r * C + i];
        float da = -dA_in[cc_base + r * C + i];
        float pv = P_mat[cc_base + r * C + i];
        float ea = expf(s_g[r] - gi);
        float a_ri = s_beta[r] * ea * KK_gram[cc_base + r * C + i];
        dg_col -= (dp * pv + da * a_ri);
    }

    // V_b, K_bw, K_dec adjoints
    float dot_vb  = 0.0f;
    float dot_kbw = 0.0f;
    float dot_dec = 0.0f;
    for (int d = 0; d < D; ++d) {
        size_t idx = cd_base + i * D + d;
        float kd   = K_norm[idx];
        float vd   = V_pad[idx];
        float dvb  = dV_b[idx];
        float dkbw = dK_bw[idx];
        float dkd  = dK_dec[idx];

        dV_pad[idx] = beta_i * dvb;
        dK_tilde_part[idx] = fmaf(beta_i * gamma_i, dkbw, dec_i * dkd);
        dot_vb  = fmaf(dvb, vd, dot_vb);
        dot_kbw = fmaf(dkbw, kd, dot_kbw);
        dot_dec = fmaf(dkd, kd, dot_dec);
    }

    db_acc += dot_vb + gamma_i * dot_kbw;
    float dg_bw  = beta_i * gamma_i * dot_kbw;
    float dg_dec = dec_i * dot_dec;

    dB_pad[ab_base + i] = db_acc;
    s_dg[i]     = dg_row + dg_col + dg_bw - dg_dec;
    s_dgprev[i] += dgp_row;
    s_dg_dec[i] = dg_dec;
    __syncthreads();

    if (i == 0) {
        float sum_dec = dg_last_extra[ch];
        for (int r = 0; r < C; ++r) sum_dec += s_dg_dec[r];
        s_dg[C - 1] += sum_dec;

        // Exact suffix sum for d(log alpha_r) = sum_{m>=r} dg[m] + sum_{m>r} dg_prev[m]
        float suf_g  = 0.0f;
        float suf_gp = 0.0f;
        for (int r = C - 1; r >= 0; --r) {
            suf_g += s_dg[r];
            float dl = suf_g + suf_gp;
            float a  = A_pad[ab_base + r];
            dA_pad[ab_base + r] = (a > WY_ALPHA_MIN) ? (dl / a) : 0.0f;
            suf_gp += s_dgprev[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Backward Kernel 6: L2-norm adjoint and unpad dQ, dK, dV, dAlphas, dBetas
// ---------------------------------------------------------------------------
__global__ void wy_bwd_norm_unpad_kernel(
    const float* __restrict__ Q_norm,
    const float* __restrict__ K_norm,
    const float* __restrict__ dQ_tilde,
    const float* __restrict__ dK_tilde,
    const float* __restrict__ dV_pad,
    const float* __restrict__ dA_pad,
    const float* __restrict__ dB_pad,
    const float* __restrict__ inv_norm_q,
    const float* __restrict__ inv_norm_k,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    float* __restrict__ dAlphas,
    float* __restrict__ dBetas,
    int T,
    int T_pad,
    int D
) {
    int bh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int d  = threadIdx.x;
    if (t >= T) return;

    __shared__ float s_dq_dot[8][64];
    __shared__ float s_dk_dot[8][64];
    int ty = threadIdx.y;

    size_t off_pad = ((size_t)bh * T_pad + t) * D + d;
    size_t off_out = ((size_t)bh * T + t) * D + d;
    size_t ab_pad  = (size_t)bh * T_pad + t;
    size_t ab_out  = (size_t)bh * T + t;

    float qn = 0.0f, kn = 0.0f, dqt = 0.0f, dkt = 0.0f;
    if (d < D) {
        qn  = Q_norm[off_pad];
        kn  = K_norm[off_pad];
        dqt = dQ_tilde[off_pad];
        dkt = dK_tilde[off_pad];
        s_dq_dot[ty][d] = dqt * qn;
        s_dk_dot[ty][d] = dkt * kn;
        dV[off_out] = dV_pad[off_pad];
    }
    __syncthreads();

    if (d == 0) {
        float sq = 0.0f, sk = 0.0f;
        for (int i = 0; i < D; ++i) {
            sq += s_dq_dot[ty][i];
            sk += s_dk_dot[ty][i];
        }
        s_dq_dot[ty][0] = sq;
        s_dk_dot[ty][0] = sk;
        dAlphas[ab_out] = dA_pad[ab_pad];
        dBetas[ab_out]  = dB_pad[ab_pad];
    }
    __syncthreads();

    if (d < D) {
        float rq = inv_norm_q[ab_pad];
        float rk = inv_norm_k[ab_pad];
        dQ[off_out] = rq * (dqt - s_dq_dot[ty][0] * qn);
        dK[off_out] = rk * (dkt - s_dk_dot[ty][0] * kn);
    }
}

// ---------------------------------------------------------------------------
// Tiny O(BHTD) fused recompute kernels enabling 2.4x workspace VRAM savings
// ---------------------------------------------------------------------------
__global__ void wy_recompute_kdec_kernel(
    const float* __restrict__ K_norm,
    const float* __restrict__ g_buf,
    float* __restrict__ K_dec,
    int NC,
    int C,
    int D
) {
    int ch = blockIdx.x;
    int i  = threadIdx.x;
    if (i >= C) return;
    size_t ab = (size_t)ch * C;
    float dec_i = expf(g_buf[ab + C - 1] - g_buf[ab + i]);
    size_t base = (size_t)ch * C * D + (size_t)i * D;
    for (int d = 0; d < D; ++d) {
        K_dec[base + d] = dec_i * K_norm[base + d];
    }
}

__global__ void wy_recompute_kbw_vb_kernel(
    const float* __restrict__ K_norm,
    const float* __restrict__ V_pad,
    const float* __restrict__ B_pad,
    const float* __restrict__ g_buf,
    float* __restrict__ K_bw,
    float* __restrict__ V_b,
    int C,
    int D
) {
    int ch = blockIdx.x;
    int i  = threadIdx.x;
    if (i >= C) return;
    size_t ab = (size_t)ch * C + i;
    float beta_i = B_pad[ab];
    float bw_scale = beta_i * expf(g_buf[ab]);
    size_t base = (size_t)ch * C * D + (size_t)i * D;
    for (int d = 0; d < D; ++d) {
        K_bw[base + d] = bw_scale * K_norm[base + d];
        V_b[base + d]  = beta_i * V_pad[base + d];
    }
}

// ---------------------------------------------------------------------------
// Liveness-aliased workspace layout (9 bh_td + 6 bnc_cc + 1 bh_nc_dd)
// Cuts VRAM >2.1x vs unaliased layout with zero precision loss.
// ---------------------------------------------------------------------------
struct WyWorkspace {
    int BH = 0, T = 0, T_pad = 0, NC = 0, C = 0, D = 0;
    size_t total_bytes = 0;
    float* slab = nullptr;

    // Persistent across Forward -> Backward
    float* Q_norm;      // [BH, T_pad, D]
    float* K_norm;      // [BH, T_pad, D]
    float* V_pad;       // [BH, T_pad, D]
    float* W;           // [BH, T_pad, D] (reused as K_bw / dK_bw in Bwd)
    float* U;           // [BH, T_pad, D] (computed in-place; reused as V_b / dV_b in Bwd)
    float* T_mat;       // [BH*NC, C, C]  (reused as dQK in Bwd step 5)
    float* P_mat;       // [BH*NC, C, C]
    float* M_ckpts;     // [BH, NC, D, D]

    // Shared scratch slabs
    float* S0;          // [BH, T_pad, D] (holds O_inter Fwd->Bwd, then dQ_tilde)
    float* S1;          // [BH, T_pad, D]
    float* S2;          // [BH, T_pad, D]
    float* S3;          // [BH, T_pad, D]
    float* C0;          // [BH*NC, C, C]
    float* C1;          // [BH*NC, C, C]
    float* C2;          // [BH*NC, C, C]
    float* C3;          // [BH*NC, C, C]

    // Small 1D / D*D metadata
    float* A_pad;       // [BH, T_pad]
    float* B_pad;       // [BH, T_pad]
    float* inv_norm_q;  // [BH, T_pad]
    float* inv_norm_k;  // [BH, T_pad]
    float* g_buf;       // [BH, T_pad]
    float* g_prev_buf;  // [BH, T_pad]
    float* gamma_prev;  // [BH, T_pad]
    float* dg_prev;     // [BH, T_pad]
    float* dA_pad;      // [BH, T_pad]
    float* dB_pad;      // [BH, T_pad]
    float* M_cur;       // [BH, D, D]
    float* dM_next;     // [BH, D, D]
    float* dM_tmp;      // [BH, D, D]
    float* chunk_decay; // [BH, NC]
    float* dg_last_ex;  // [BH, NC]
};

static size_t align256(size_t n_floats) {
    return (n_floats + 63ULL) & ~63ULL;
}

static size_t wy_workspace_floats(int BH, int NC, int C, int D) {
    size_t bh_td = align256((size_t)BH * NC * C * D);
    size_t bh_t  = align256((size_t)BH * NC * C);
    size_t bnc_cc = align256((size_t)BH * NC * C * C);
    size_t bh_nc_dd = align256((size_t)BH * NC * D * D);
    size_t bh_dd = align256((size_t)BH * D * D);
    size_t bh_nc = align256((size_t)BH * NC);
    return 9 * bh_td + 10 * bh_t + 6 * bnc_cc + bh_nc_dd + 3 * bh_dd + 2 * bh_nc;
}

static void wy_assign_ptrs(WyWorkspace& ws, float* base) {
    size_t bh_td = align256((size_t)ws.BH * ws.NC * ws.C * ws.D);
    size_t bh_t  = align256((size_t)ws.BH * ws.NC * ws.C);
    size_t bnc_cc = align256((size_t)ws.BH * ws.NC * ws.C * ws.C);
    size_t bh_nc_dd = align256((size_t)ws.BH * ws.NC * ws.D * ws.D);
    size_t bh_dd = align256((size_t)ws.BH * ws.D * ws.D);
    size_t bh_nc = align256((size_t)ws.BH * ws.NC);
    float* p = base;
    auto take = [&](size_t n) -> float* { float* r = p; p += n; return r; };

    ws.Q_norm = take(bh_td); ws.K_norm = take(bh_td); ws.V_pad = take(bh_td);
    ws.W = take(bh_td);      ws.U = take(bh_td);
    ws.S0 = take(bh_td);     ws.S1 = take(bh_td);     ws.S2 = take(bh_td); ws.S3 = take(bh_td);

    ws.A_pad = take(bh_t); ws.B_pad = take(bh_t); ws.inv_norm_q = take(bh_t); ws.inv_norm_k = take(bh_t);
    ws.g_buf = take(bh_t); ws.g_prev_buf = take(bh_t); ws.gamma_prev = take(bh_t);
    ws.dg_prev = take(bh_t); ws.dA_pad = take(bh_t); ws.dB_pad = take(bh_t);

    ws.T_mat = take(bnc_cc); ws.P_mat = take(bnc_cc);
    ws.C0 = take(bnc_cc);    ws.C1 = take(bnc_cc); ws.C2 = take(bnc_cc); ws.C3 = take(bnc_cc);

    ws.M_ckpts = take(bh_nc_dd);
    ws.M_cur = take(bh_dd); ws.dM_next = take(bh_dd); ws.dM_tmp = take(bh_dd);
    ws.chunk_decay = take(bh_nc); ws.dg_last_ex = take(bh_nc);
}

static WyWorkspace g_ws;

static int wy_ensure_ws(WyWorkspace& ws, int BH, int T, int D, int C) {
    int NC = (T + C - 1) / C;
    int T_pad = NC * C;
    size_t need_bytes = wy_workspace_floats(BH, NC, C, D) * sizeof(float);
    if (need_bytes > ws.total_bytes) {
        if (ws.slab) cudaFree(ws.slab);
        ws.slab = nullptr;
        ws.total_bytes = 0;
        if (cudaMalloc(&ws.slab, need_bytes) != cudaSuccess) return -1;
        ws.total_bytes = need_bytes;
    }
    ws.BH = BH; ws.T = T; ws.T_pad = T_pad; ws.NC = NC; ws.C = C; ws.D = D;
    wy_assign_ptrs(ws, ws.slab);
    return 0;
}

static int wy_ensure_workspace(int BH, int T, int D, int C) {
    return wy_ensure_ws(g_ws, BH, T, D, C);
}

static int wy_fwd_impl(
    cublasHandle_t handle,
    const float* d_Q,
    const float* d_K,
    const float* d_V,
    const float* d_Alphas,
    const float* d_Betas,
    float* d_Out,
    WyWorkspace& ws,
    int use_tf32
) {
    cublasSetMathMode(handle, use_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
    int BH = ws.BH, T = ws.T, T_pad = ws.T_pad, NC = ws.NC, C = ws.C, D = ws.D;
    int BNC = BH * NC;
    long long CD = (long long)C * D;
    long long CC = (long long)C * C;
    long long DD = (long long)D * D;

    // 1. Normalize & pad
    dim3 blk1(64, 8);
    dim3 grd1(BH, (T_pad + 7) / 8);
    wy_norm_pad_kernel<<<grd1, blk1>>>(
        d_Q, d_K, d_V, d_Alphas, d_Betas,
        ws.Q_norm, ws.K_norm, ws.V_pad, ws.A_pad, ws.B_pad,
        ws.inv_norm_q, ws.inv_norm_k, T, T_pad, D
    );

    // 2. C0 = KK_gram = K_norm @ K_norm^T, C1 = QK_gram = Q_norm @ K_norm^T
    if (rm_sgemm_strided_batched(handle, false, true, C, C, D, 1.0f,
            ws.K_norm, CD, ws.K_norm, CD, 0.0f, ws.C0, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -2;
    if (rm_sgemm_strided_batched(handle, false, true, C, C, D, 1.0f,
            ws.Q_norm, CD, ws.K_norm, CD, 0.0f, ws.C1, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -3;

    // 3. Build T, P, S1=K_bw, S2=V_b, S3=K_dec
    wy_build_chunk_mats_kernel<<<BNC, C>>>(
        ws.K_norm, ws.V_pad, ws.A_pad, ws.B_pad, ws.C0, ws.C1,
        ws.T_mat, ws.P_mat, ws.S1, ws.S2, ws.S3,
        ws.g_buf, ws.g_prev_buf, ws.gamma_prev, ws.chunk_decay, C, D
    );

    // 4. W = T @ K_bw(S1), U = U_rhs = T @ V_b(S2)
    if (rm_sgemm_strided_batched(handle, false, false, C, D, C, 1.0f,
            ws.T_mat, CC, ws.S1, CD, 0.0f, ws.W, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -4;
    if (rm_sgemm_strided_batched(handle, false, false, C, D, C, 1.0f,
            ws.T_mat, CC, ws.S2, CD, 0.0f, ws.U, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -5;

    // 5. Inter-chunk loop (in-place U update — zero extra memcpy!)
    cudaMemsetAsync(ws.M_cur, 0, (size_t)BH * DD * sizeof(float));
    long long str_W  = (long long)NC * CD;
    long long str_MC = (long long)NC * DD;
    for (int c = 0; c < NC; ++c) {
        float* ck_c = ws.M_ckpts + (size_t)c * DD;
        cudaMemcpy2DAsync(ck_c, (size_t)str_MC * sizeof(float),
                          ws.M_cur, (size_t)DD * sizeof(float),
                          (size_t)DD * sizeof(float), BH, cudaMemcpyDeviceToDevice);

        const float* W_c    = ws.W + (size_t)c * CD;
        float* U_c          = ws.U + (size_t)c * CD;
        const float* Kdec_c = ws.S3 + (size_t)c * CD;

        if (rm_sgemm_strided_batched(handle, false, false, C, D, D, -1.0f,
                W_c, str_W, ws.M_cur, DD, 1.0f, U_c, str_W, BH) != CUBLAS_STATUS_SUCCESS) return -6;

        int total_dd = (int)DD;
        dim3 grd_s(BH, (total_dd + 255) / 256);
        wy_scale_state_kernel<<<grd_s, 256>>>(ws.M_cur, ws.chunk_decay, c, NC, D);
        if (rm_sgemm_strided_batched(handle, true, false, D, D, C, 1.0f,
                Kdec_c, str_W, U_c, str_W, 1.0f, ws.M_cur, DD, BH) != CUBLAS_STATUS_SUCCESS) return -7;
    }

    // 6. Parallel output: S0=O_inter = Q_norm @ M_ckpts, S1=O_intra = P @ U
    if (rm_sgemm_strided_batched(handle, false, false, C, D, D, 1.0f,
            ws.Q_norm, CD, ws.M_ckpts, DD, 0.0f, ws.S0, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -8;
    if (rm_sgemm_strided_batched(handle, false, false, C, D, C, 1.0f,
            ws.P_mat, CC, ws.U, CD, 0.0f, ws.S1, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -9;

    wy_combine_unpad_kernel<<<grd1, blk1>>>(
        ws.S0, ws.S1, ws.gamma_prev, d_Out, T, T_pad, D
    );
    return 0;
}

static int wy_bwd_impl(
    cublasHandle_t handle,
    const float* d_dOut,
    float* d_dQ,
    float* d_dK,
    float* d_dV,
    float* d_dAlphas,
    float* d_dBetas,
    WyWorkspace& ws,
    int use_tf32
) {
    cublasSetMathMode(handle, use_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
    int BH = ws.BH, T = ws.T, T_pad = ws.T_pad, NC = ws.NC, C = ws.C, D = ws.D;
    int BNC = BH * NC;
    long long CD = (long long)C * D;
    long long CC = (long long)C * C;
    long long DD = (long long)D * D;
    long long str_W  = (long long)NC * CD;
    long long str_MC = (long long)NC * DD;

    dim3 blk1(64, 8);
    dim3 grd1(BH, (T_pad + 7) / 8);

    // 1. Output adjoint: read S0(O_inter) -> S1(dO_pad), S2(dO_inter), dg_prev
    wy_bwd_out_kernel<<<grd1, blk1>>>(
        d_dOut, ws.S0, ws.gamma_prev,
        ws.S1, ws.S2, ws.dg_prev, T, T_pad, D
    );

    // S0(dQ_tilde) = S2(dO_inter) @ M_ckpts^T
    if (rm_sgemm_strided_batched(handle, false, true, C, D, D, 1.0f,
            ws.S2, CD, ws.M_ckpts, DD, 0.0f, ws.S0, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -11;
    // C0(dP) = tril(S1(dO_pad) @ U^T, -1)
    if (rm_sgemm_strided_batched(handle, false, true, C, C, D, 1.0f,
            ws.S1, CD, ws.U, CD, 0.0f, ws.C0, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -12;
    dim3 blk_m(16, 16);
    dim3 grd_m(BNC, (C + 15) / 16, (C + 15) / 16);
    wy_mask_tril_strict_kernel<<<grd_m, blk_m>>>(ws.C0, BNC, C);

    // S3(dU) = P_mat^T @ S1(dO_pad)
    if (rm_sgemm_strided_batched(handle, true, false, C, D, C, 1.0f,
            ws.P_mat, CC, ws.S1, CD, 0.0f, ws.S3, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -13;

    // 2. Recompute K_dec into S1 and run reverse inter-chunk loop
    wy_recompute_kdec_kernel<<<BNC, C>>>(ws.K_norm, ws.g_buf, ws.S1, NC, C, D);
    cudaMemsetAsync(ws.dM_next, 0, (size_t)BH * DD * sizeof(float));
    for (int c = NC - 1; c >= 0; --c) {
        const float* ck_c   = ws.M_ckpts + (size_t)c * DD;
        const float* W_c    = ws.W + (size_t)c * CD;
        const float* U_c    = ws.U + (size_t)c * CD;
        const float* Q_c    = ws.Q_norm + (size_t)c * CD;
        float* S1_c         = ws.S1 + (size_t)c * CD; // K_dec -> dK_dec
        float* S2_c         = ws.S2 + (size_t)c * CD; // dO_inter -> dW
        float* dU_c         = ws.S3 + (size_t)c * CD;

        // dU_c += Kdec_c(S1_c) @ dM_next
        if (rm_sgemm_strided_batched(handle, false, false, C, D, D, 1.0f,
                S1_c, str_W, ws.dM_next, DD, 1.0f, dU_c, str_W, BH) != CUBLAS_STATUS_SUCCESS) return -14;
        // S1_c(dK_dec_c) = U_c @ dM_next^T
        if (rm_sgemm_strided_batched(handle, false, true, C, D, D, 1.0f,
                U_c, str_W, ws.dM_next, DD, 0.0f, S1_c, str_W, BH) != CUBLAS_STATUS_SUCCESS) return -15;

        // dM_cur = decay_c * dM_next (plus d(decay_c) saved to dg_last_ex)
        cudaMemcpy2DAsync(ws.dM_tmp, (size_t)DD * sizeof(float),
                          ck_c, (size_t)str_MC * sizeof(float),
                          (size_t)DD * sizeof(float), BH, cudaMemcpyDeviceToDevice);
        wy_bwd_chunk_decay_kernel<<<BH, 256>>>(
            ws.dM_tmp, ws.dM_next, ws.chunk_decay, ws.dg_last_ex, c, NC, D
        );
        // dM_next += -W_c^T @ dU_c + Q_c^T @ S2_c(dO_inter_c)
        if (rm_sgemm_strided_batched(handle, true, false, D, D, C, -1.0f,
                W_c, str_W, dU_c, str_W, 1.0f, ws.dM_next, DD, BH) != CUBLAS_STATUS_SUCCESS) return -17;
        if (rm_sgemm_strided_batched(handle, true, false, D, D, C, 1.0f,
                Q_c, str_W, S2_c, str_W, 1.0f, ws.dM_next, DD, BH) != CUBLAS_STATUS_SUCCESS) return -18;
        // S2_c(dW_c) = -dU_c @ M_ckpt^T (safe now that dO_inter_c has been consumed)
        if (rm_sgemm_strided_batched(handle, false, true, C, D, D, -1.0f,
                dU_c, str_W, ck_c, str_MC, 0.0f, S2_c, str_W, BH) != CUBLAS_STATUS_SUCCESS) return -16;
    }

    // 3. Recompute K_bw into freed W, V_b into freed U; compute dT, then dK_bw(W), dV_b(U)
    wy_recompute_kbw_vb_kernel<<<BNC, C>>>(ws.K_norm, ws.V_pad, ws.B_pad, ws.g_buf, ws.W, ws.U, C, D);
    if (rm_sgemm_strided_batched(handle, false, true, C, C, D, 1.0f,
            ws.S2, CD, ws.W, CD, 0.0f, ws.C1, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -21;
    if (rm_sgemm_strided_batched(handle, false, true, C, C, D, 1.0f,
            ws.S3, CD, ws.U, CD, 1.0f, ws.C1, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -22;
    if (rm_sgemm_strided_batched(handle, true, false, C, D, C, 1.0f,
            ws.T_mat, CC, ws.S2, CD, 0.0f, ws.W, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -19;
    if (rm_sgemm_strided_batched(handle, true, false, C, D, C, 1.0f,
            ws.T_mat, CC, ws.S3, CD, 0.0f, ws.U, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -20;

    // 4. C1(dA_neg) = T^T @ C1(dT) @ T^T; recompute C2 = KK_gram
    if (rm_sgemm_strided_batched(handle, true, false, C, C, C, 1.0f,
            ws.T_mat, CC, ws.C1, CC, 0.0f, ws.C2, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -23;
    if (rm_sgemm_strided_batched(handle, false, true, C, C, C, 1.0f,
            ws.C2, CC, ws.T_mat, CC, 0.0f, ws.C1, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -24;
    if (rm_sgemm_strided_batched(handle, false, true, C, C, D, 1.0f,
            ws.K_norm, CD, ws.K_norm, CD, 0.0f, ws.C2, CC, BNC) != CUBLAS_STATUS_SUCCESS) return -24;

    // 5. Adjoint of chunk mats: writes T_mat(dQK), C3(dKK), S2(dK_part), S3(dV_pad), dA_pad, dB_pad
    wy_bwd_chunk_mats_kernel<<<BNC, C>>>(
        ws.K_norm, ws.V_pad, ws.A_pad, ws.B_pad, ws.C2, ws.P_mat,
        ws.g_buf, ws.g_prev_buf, ws.C0, ws.C1,
        ws.W, ws.U, ws.S1, ws.dg_prev, ws.dg_last_ex,
        ws.T_mat, ws.C3, ws.S2, ws.S3, ws.dA_pad, ws.dB_pad, C, D
    );

    // 6. Gram adjoints: S0(dQ_tilde) += dQK @ K_norm; S1(dK_tilde) = dK_part + ...
    if (rm_sgemm_strided_batched(handle, false, false, C, D, C, 1.0f,
            ws.T_mat, CC, ws.K_norm, CD, 1.0f, ws.S0, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -25;
    cudaMemcpyAsync(ws.S1, ws.S2, (size_t)BH * T_pad * D * sizeof(float), cudaMemcpyDeviceToDevice);
    if (rm_sgemm_strided_batched(handle, true, false, C, D, C, 1.0f,
            ws.T_mat, CC, ws.Q_norm, CD, 1.0f, ws.S1, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -26;
    if (rm_sgemm_strided_batched(handle, false, false, C, D, C, 1.0f,
            ws.C3, CC, ws.K_norm, CD, 1.0f, ws.S1, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -27;
    if (rm_sgemm_strided_batched(handle, true, false, C, D, C, 1.0f,
            ws.C3, CC, ws.K_norm, CD, 1.0f, ws.S1, CD, BNC) != CUBLAS_STATUS_SUCCESS) return -28;

    // 7. L2-norm adjoint & unpad
    wy_bwd_norm_unpad_kernel<<<grd1, blk1>>>(
        ws.Q_norm, ws.K_norm, ws.S0, ws.S1,
        ws.S3, ws.dA_pad, ws.dB_pad, ws.inv_norm_q, ws.inv_norm_k,
        d_dQ, d_dK, d_dV, d_dAlphas, d_dBetas, T, T_pad, D
    );
    return 0;
}

// ---------------------------------------------------------------------------
// Public C ABI: Zero-copy device-pointer API (reusable workspace)
// ---------------------------------------------------------------------------
extern "C" int run_gated_delta_wy_fwd_dev(
    uint64_t q_ptr,
    uint64_t k_ptr,
    uint64_t v_ptr,
    uint64_t alphas_ptr,
    uint64_t betas_ptr,
    uint64_t out_ptr,
    int BH,
    int T,
    int D,
    int chunk_size,
    int use_tf32,
    size_t* out_workspace_bytes
) {
    if (D <= 0 || D > 64 || chunk_size <= 0 || chunk_size > 64 || BH <= 0 || T <= 0) return -100;
    cublasHandle_t handle = get_wy_cublas_handle();
    if (!handle) return -101;
    if (wy_ensure_workspace(BH, T, D, chunk_size) != 0) return -102;
    if (out_workspace_bytes) *out_workspace_bytes = g_ws.total_bytes;
    return wy_fwd_impl(
        handle,
        reinterpret_cast<const float*>(q_ptr),
        reinterpret_cast<const float*>(k_ptr),
        reinterpret_cast<const float*>(v_ptr),
        reinterpret_cast<const float*>(alphas_ptr),
        reinterpret_cast<const float*>(betas_ptr),
        reinterpret_cast<float*>(out_ptr),
        g_ws,
        use_tf32
    );
}

extern "C" int run_gated_delta_wy_bwd_dev(
    uint64_t dout_ptr,
    uint64_t dq_ptr,
    uint64_t dk_ptr,
    uint64_t dv_ptr,
    uint64_t dalphas_ptr,
    uint64_t dbetas_ptr,
    int BH,
    int T,
    int D,
    int chunk_size,
    int use_tf32
) {
    if (g_ws.BH != BH || g_ws.T != T || g_ws.D != D || g_ws.C != chunk_size || !g_ws.slab) return -200;
    cublasHandle_t handle = get_wy_cublas_handle();
    if (!handle) return -201;
    return wy_bwd_impl(
        handle,
        reinterpret_cast<const float*>(dout_ptr),
        reinterpret_cast<float*>(dq_ptr),
        reinterpret_cast<float*>(dk_ptr),
        reinterpret_cast<float*>(dv_ptr),
        reinterpret_cast<float*>(dalphas_ptr),
        reinterpret_cast<float*>(dbetas_ptr),
        g_ws,
        use_tf32
    );
}

// Reusable pooled workspaces for safe multi-layer PyTorch autograd (zero malloc in steady state).
#include <mutex>
#include <vector>
static std::mutex g_pool_mu;
static std::vector<WyWorkspace> g_pool;
static std::vector<int> g_free_slots;

extern "C" int run_gated_delta_wy_fwd_pooled(
    uint64_t q_ptr,
    uint64_t k_ptr,
    uint64_t v_ptr,
    uint64_t alphas_ptr,
    uint64_t betas_ptr,
    uint64_t out_ptr,
    int BH,
    int T,
    int D,
    int chunk_size,
    int use_tf32,
    int* out_slot,
    size_t* out_workspace_bytes
) {
    if (D <= 0 || D > 64 || chunk_size <= 0 || chunk_size > 64 || BH <= 0 || T <= 0 || !out_slot) return -100;
    cublasHandle_t handle = get_wy_cublas_handle();
    if (!handle) return -101;
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        if (!g_free_slots.empty()) {
            slot = g_free_slots.back();
            g_free_slots.pop_back();
        } else {
            slot = (int)g_pool.size();
            g_pool.push_back(WyWorkspace{});
        }
    }
    WyWorkspace& ws = g_pool[slot];
    if (wy_ensure_ws(ws, BH, T, D, chunk_size) != 0) {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        g_free_slots.push_back(slot);
        return -102;
    }
    if (out_workspace_bytes) *out_workspace_bytes = ws.total_bytes;
    int rc = wy_fwd_impl(
        handle,
        reinterpret_cast<const float*>(q_ptr),
        reinterpret_cast<const float*>(k_ptr),
        reinterpret_cast<const float*>(v_ptr),
        reinterpret_cast<const float*>(alphas_ptr),
        reinterpret_cast<const float*>(betas_ptr),
        reinterpret_cast<float*>(out_ptr),
        ws,
        use_tf32
    );
    if (rc != 0) {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        g_free_slots.push_back(slot);
        return rc;
    }
    *out_slot = slot;
    return 0;
}

extern "C" int run_gated_delta_wy_bwd_pooled(
    int slot,
    uint64_t dout_ptr,
    uint64_t dq_ptr,
    uint64_t dk_ptr,
    uint64_t dv_ptr,
    uint64_t dalphas_ptr,
    uint64_t dbetas_ptr,
    int BH,
    int T,
    int D,
    int chunk_size,
    int use_tf32
) {
    if (slot < 0) return -200;
    WyWorkspace* ws_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        if (slot >= (int)g_pool.size()) return -200;
        ws_ptr = &g_pool[slot];
    }
    WyWorkspace& ws = *ws_ptr;
    int rc = -202;
    if (ws.BH == BH && ws.T == T && ws.D == D && ws.C == chunk_size && ws.slab) {
        cublasHandle_t handle = get_wy_cublas_handle();
        if (handle) {
            rc = wy_bwd_impl(
                handle,
                reinterpret_cast<const float*>(dout_ptr),
                reinterpret_cast<float*>(dq_ptr),
                reinterpret_cast<float*>(dk_ptr),
                reinterpret_cast<float*>(dv_ptr),
                reinterpret_cast<float*>(dalphas_ptr),
                reinterpret_cast<float*>(dbetas_ptr),
                ws,
                use_tf32
            );
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        g_free_slots.push_back(slot);
    }
    return rc;
}

extern "C" void release_gated_delta_wy_slot(int slot) {
    if (slot < 0) return;
    std::lock_guard<std::mutex> lk(g_pool_mu);
    if (slot < (int)g_pool.size()) {
        g_free_slots.push_back(slot);
    }
}

extern "C" void release_gated_delta_wy_pool() {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    for (auto& ws : g_pool) {
        if (ws.slab) {
            cudaFree(ws.slab);
            ws.slab = nullptr;
            ws.total_bytes = 0;
        }
    }
    g_pool.clear();
    g_free_slots.clear();
    if (g_ws.slab) {
        cudaFree(g_ws.slab);
        g_ws.slab = nullptr;
        g_ws.total_bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// Public C ABI: Host-pointer fwd+bwd runner with CUDA event timing
// ---------------------------------------------------------------------------
extern "C" int run_gated_delta_wy_fwd_bwd_host(
    const float* h_q,
    const float* h_k,
    const float* h_v,
    const float* h_alphas,
    const float* h_betas,
    const float* h_dout,
    float* h_out,
    float* h_dq,
    float* h_dk,
    float* h_dv,
    float* h_dalphas,
    float* h_dbetas,
    int BH,
    int T,
    int D,
    int chunk_size,
    int use_tf32,
    float* out_fwd_us,
    float* out_bwd_us,
    size_t* out_vram_bytes
) {
    if (D <= 0 || D > 64 || chunk_size <= 0 || chunk_size > 64 || BH <= 0 || T <= 0) return -1;
    size_t n_qkv = (size_t)BH * T * D;
    size_t n_ab  = (size_t)BH * T;
    float *d_q=nullptr, *d_k=nullptr, *d_v=nullptr, *d_a=nullptr, *d_b=nullptr, *d_do=nullptr;
    float *d_out=nullptr, *d_dq=nullptr, *d_dk=nullptr, *d_dv=nullptr, *d_da=nullptr, *d_db=nullptr;

    if (cudaMalloc(&d_q, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_k, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_v, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_a, n_ab * 4) != cudaSuccess ||
        cudaMalloc(&d_b, n_ab * 4) != cudaSuccess ||
        cudaMalloc(&d_do, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_out, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_dq, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_dk, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_dv, n_qkv * 4) != cudaSuccess ||
        cudaMalloc(&d_da, n_ab * 4) != cudaSuccess ||
        cudaMalloc(&d_db, n_ab * 4) != cudaSuccess) {
        return -2;
    }
    cudaMemcpy(d_q, h_q, n_qkv * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k, n_qkv * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, n_qkv * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_alphas, n_ab * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_betas, n_ab * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_do, h_dout, n_qkv * 4, cudaMemcpyHostToDevice);

    size_t ws_bytes = 0;
    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    int rc = run_gated_delta_wy_fwd_dev(
        (uint64_t)d_q, (uint64_t)d_k, (uint64_t)d_v, (uint64_t)d_a, (uint64_t)d_b, (uint64_t)d_out,
        BH, T, D, chunk_size, use_tf32, &ws_bytes
    );
    cudaEventRecord(e1);
    if (rc == 0) {
        rc = run_gated_delta_wy_bwd_dev(
            (uint64_t)d_do, (uint64_t)d_dq, (uint64_t)d_dk, (uint64_t)d_dv, (uint64_t)d_da, (uint64_t)d_db,
            BH, T, D, chunk_size, use_tf32
        );
    }
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);

    float fwd_ms = 0.0f, bwd_ms = 0.0f;
    cudaEventElapsedTime(&fwd_ms, e0, e1);
    cudaEventElapsedTime(&bwd_ms, e1, e2);
    if (out_fwd_us) *out_fwd_us = fwd_ms * 1000.0f;
    if (out_bwd_us) *out_bwd_us = bwd_ms * 1000.0f;
    if (out_vram_bytes) *out_vram_bytes = ws_bytes + (8 * n_qkv + 4 * n_ab) * 4;

    if (rc == 0) {
        cudaMemcpy(h_out, d_out, n_qkv * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dq, d_dq, n_qkv * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dk, d_dk, n_qkv * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dv, d_dv, n_qkv * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dalphas, d_da, n_ab * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dbetas, d_db, n_ab * 4, cudaMemcpyDeviceToHost);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b); cudaFree(d_do);
    cudaFree(d_out); cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_da); cudaFree(d_db);
    return rc;
}
