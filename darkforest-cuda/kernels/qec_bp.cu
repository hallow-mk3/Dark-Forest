// Batched GPU Damped Fractional Sum-Product Belief Propagation kernel for
// circuit-level Joint X+Z Quantum Error Correction hypergraphs.
//
// Grid:  batch_size blocks (1 block per QEC shot)
// Block: 256 threads cooperating over check nodes and variable nodes via flooding.
//
// Produces extrinsic-adjusted time-averaged posterior LLRs for every variable node
// in every shot so downstream CPU workers can run target-bounded Free-Energy MWPM.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float qec_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float qec_fast_tanh(float x) {
    if (x >= 4.97f) return 0.99990f;
    if (x <= -4.97f) return -0.99990f;
    float x2 = x * x;
    float a = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    float b = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return a / b;
}

__device__ __forceinline__ float qec_fast_atanh(float x) {
    float xc = qec_clamp(x, -0.99999f, 0.99999f);
    return 0.5f * logf((1.0f + xc) / (1.0f - xc));
}

__global__ void qec_bp_batch_kernel(
    const uint32_t* __restrict__ check_ptr,
    const uint32_t* __restrict__ check_vars,
    const uint32_t* __restrict__ var_ptr,
    const uint32_t* __restrict__ var_checks,
    const uint32_t* __restrict__ var_c2v_slots,
    const float* __restrict__ prior_llr,
    const uint8_t* __restrict__ det_is_prim,
    const uint8_t* __restrict__ syndromes,
    float* __restrict__ c2v_all,
    float* __restrict__ post_all,
    float* __restrict__ avg_all,
    float* __restrict__ out_llrs,
    int num_checks,
    int num_vars,
    int total_incidences,
    int bp_iters,
    float gamma,
    float msg_scale,
    float prim_msg_weight
) {
    int shot = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    const uint8_t* syn = syndromes + (size_t)shot * (size_t)num_checks;
    float* c2v = c2v_all + (size_t)shot * (size_t)total_incidences;
    float* post_llr = post_all + (size_t)shot * (size_t)num_vars;
    float* avg_llr = avg_all + (size_t)shot * (size_t)num_vars;
    float* out_llr = out_llrs + (size_t)shot * (size_t)num_vars;

    // Initialize buffers
    for (int i = tid; i < total_incidences; i += bdim) {
        c2v[i] = 0.0f;
    }
    for (int v = tid; v < num_vars; v += bdim) {
        post_llr[v] = prior_llr[v];
        avg_llr[v] = 0.0f;
    }
    __syncthreads();

    float one_minus_gamma = 1.0f - gamma;
    int avg_start = bp_iters / 2;
    int avg_cnt = 0;

    for (int iter = 0; iter < bp_iters; ++iter) {
        // 1. Check-node flooding update (handles arbitrarily high degree safely in O(deg)
        //    using zero-count tracking to avoid per-thread scratch arrays!)
        for (int c = tid; c < num_checks; c += bdim) {
            uint32_t s = check_ptr[c];
            uint32_t e = check_ptr[c + 1];
            if (e <= s) continue;

            float syn_sign = syn[c] ? -1.0f : 1.0f;
            float prod_all = syn_sign;
            int zero_cnt = 0;
            uint32_t zero_idx = s;

            for (uint32_t idx = s; idx < e; ++idx) {
                uint32_t v = check_vars[idx];
                float v2c = qec_clamp(post_llr[v] - c2v[idx], -10.0f, 10.0f);
                float th = qec_fast_tanh(0.5f * v2c);
                if (fabsf(th) < 1e-6f) {
                    zero_cnt++;
                    zero_idx = idx;
                } else {
                    prod_all *= th;
                }
            }

            for (uint32_t idx = s; idx < e; ++idx) {
                float prod_ex;
                if (zero_cnt >= 2) {
                    prod_ex = 0.0f;
                } else if (zero_cnt == 1) {
                    prod_ex = (idx == zero_idx) ? prod_all : 0.0f;
                } else {
                    uint32_t v = check_vars[idx];
                    float v2c = qec_clamp(post_llr[v] - c2v[idx], -10.0f, 10.0f);
                    float th = qec_fast_tanh(0.5f * v2c);
                    prod_ex = prod_all / th;
                }
                float new_msg = qec_clamp(msg_scale * 2.0f * qec_fast_atanh(prod_ex), -16.0f, 16.0f);
                float old_msg = c2v[idx];
                c2v[idx] = one_minus_gamma * old_msg + gamma * new_msg;
            }
        }
        __syncthreads();

        // 2. Variable-node flooding update & time-averaging
        for (int v = tid; v < num_vars; v += bdim) {
            uint32_t vs = var_ptr[v];
            uint32_t ve = var_ptr[v + 1];
            float acc = prior_llr[v];
            for (uint32_t vi = vs; vi < ve; ++vi) {
                acc += c2v[var_c2v_slots[vi]];
            }
            post_llr[v] = acc;
            if (iter >= avg_start) {
                avg_llr[v] += acc;
            }
        }
        if (iter >= avg_start) {
            avg_cnt++;
        }
        __syncthreads();
    }

    float inv_avg = (avg_cnt > 0) ? (1.0f / (float)avg_cnt) : 1.0f;
    float scale_p = 1.0f - prim_msg_weight;
    for (int v = tid; v < num_vars; v += bdim) {
        float val = (avg_cnt > 0) ? (avg_llr[v] * inv_avg) : post_llr[v];
        if (fabsf(scale_p) > 1e-5f) {
            uint32_t vs = var_ptr[v];
            uint32_t ve = var_ptr[v + 1];
            float p_msg = 0.0f;
            for (uint32_t vi = vs; vi < ve; ++vi) {
                uint32_t c = var_checks[vi];
                if (det_is_prim[c]) {
                    p_msg += c2v[var_c2v_slots[vi]];
                }
            }
            val -= scale_p * p_msg;
        }
        out_llr[v] = val;
    }
}

extern "C" int launch_qec_bp_batch(
    const uint32_t* h_check_ptr,
    const uint32_t* h_check_vars,
    const uint32_t* h_var_ptr,
    const uint32_t* h_var_checks,
    const uint32_t* h_var_c2v_slots,
    const float* h_prior_llr,
    const uint8_t* h_det_is_prim,
    const uint8_t* h_syndromes,
    float* h_out_llrs,
    int batch_size,
    int num_checks,
    int num_vars,
    int total_incidences,
    int bp_iters,
    float gamma,
    float msg_scale,
    float prim_msg_weight
) {
    if (batch_size <= 0 || num_checks <= 0 || num_vars <= 0) {
        return 0;
    }

    uint32_t *d_check_ptr = nullptr, *d_check_vars = nullptr;
    uint32_t *d_var_ptr = nullptr, *d_var_checks = nullptr, *d_var_c2v_slots = nullptr;
    float *d_prior_llr = nullptr, *d_c2v_all = nullptr, *d_post_all = nullptr, *d_avg_all = nullptr, *d_out_llrs = nullptr;
    uint8_t *d_det_is_prim = nullptr, *d_syndromes = nullptr;

    size_t sz_cptr = (size_t)(num_checks + 1) * sizeof(uint32_t);
    size_t sz_cvars = (size_t)total_incidences * sizeof(uint32_t);
    size_t sz_vptr = (size_t)(num_vars + 1) * sizeof(uint32_t);
    size_t sz_prior = (size_t)num_vars * sizeof(float);
    size_t sz_prim = (size_t)num_checks * sizeof(uint8_t);
    size_t sz_syn = (size_t)batch_size * (size_t)num_checks * sizeof(uint8_t);
    size_t sz_c2v_all = (size_t)batch_size * (size_t)total_incidences * sizeof(float);
    size_t sz_vars_all = (size_t)batch_size * (size_t)num_vars * sizeof(float);

    cudaError_t err = cudaSuccess;
    auto cleanup = [&]() {
        if (d_check_ptr) cudaFree(d_check_ptr);
        if (d_check_vars) cudaFree(d_check_vars);
        if (d_var_ptr) cudaFree(d_var_ptr);
        if (d_var_checks) cudaFree(d_var_checks);
        if (d_var_c2v_slots) cudaFree(d_var_c2v_slots);
        if (d_prior_llr) cudaFree(d_prior_llr);
        if (d_det_is_prim) cudaFree(d_det_is_prim);
        if (d_syndromes) cudaFree(d_syndromes);
        if (d_c2v_all) cudaFree(d_c2v_all);
        if (d_post_all) cudaFree(d_post_all);
        if (d_avg_all) cudaFree(d_avg_all);
        if (d_out_llrs) cudaFree(d_out_llrs);
    };

    #define QEC_CHECK(call) do { err = (call); if (err != cudaSuccess) { cleanup(); return (int)err; } } while (0)

    QEC_CHECK(cudaMalloc(&d_check_ptr, sz_cptr));
    QEC_CHECK(cudaMalloc(&d_check_vars, sz_cvars));
    QEC_CHECK(cudaMalloc(&d_var_ptr, sz_vptr));
    QEC_CHECK(cudaMalloc(&d_var_checks, sz_cvars));
    QEC_CHECK(cudaMalloc(&d_var_c2v_slots, sz_cvars));
    QEC_CHECK(cudaMalloc(&d_prior_llr, sz_prior));
    QEC_CHECK(cudaMalloc(&d_det_is_prim, sz_prim));
    QEC_CHECK(cudaMalloc(&d_syndromes, sz_syn));
    QEC_CHECK(cudaMalloc(&d_c2v_all, sz_c2v_all));
    QEC_CHECK(cudaMalloc(&d_post_all, sz_vars_all));
    QEC_CHECK(cudaMalloc(&d_avg_all, sz_vars_all));
    QEC_CHECK(cudaMalloc(&d_out_llrs, sz_vars_all));

    QEC_CHECK(cudaMemcpy(d_check_ptr, h_check_ptr, sz_cptr, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_check_vars, h_check_vars, sz_cvars, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_var_ptr, h_var_ptr, sz_vptr, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_var_checks, h_var_checks, sz_cvars, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_var_c2v_slots, h_var_c2v_slots, sz_cvars, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_prior_llr, h_prior_llr, sz_prior, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_det_is_prim, h_det_is_prim, sz_prim, cudaMemcpyHostToDevice));
    QEC_CHECK(cudaMemcpy(d_syndromes, h_syndromes, sz_syn, cudaMemcpyHostToDevice));

    qec_bp_batch_kernel<<<batch_size, 256>>>(
        d_check_ptr, d_check_vars, d_var_ptr, d_var_checks, d_var_c2v_slots,
        d_prior_llr, d_det_is_prim, d_syndromes,
        d_c2v_all, d_post_all, d_avg_all, d_out_llrs,
        num_checks, num_vars, total_incidences,
        bp_iters, gamma, msg_scale, prim_msg_weight
    );
    QEC_CHECK(cudaGetLastError());
    QEC_CHECK(cudaDeviceSynchronize());
    QEC_CHECK(cudaMemcpy(h_out_llrs, d_out_llrs, sz_vars_all, cudaMemcpyDeviceToHost));

    #undef QEC_CHECK
    cleanup();
    return 0;
}

// ---------------------------------------------------------------------------
// Persistent GPU QEC Context (zero per-batch cudaMalloc / cudaFree!)
// ---------------------------------------------------------------------------
struct CudaQecHandle {
    uint32_t *d_check_ptr;
    uint32_t *d_check_vars;
    uint32_t *d_var_ptr;
    uint32_t *d_var_checks;
    uint32_t *d_var_c2v_slots;
    float *d_prior_llr;
    uint8_t *d_det_is_prim;
    uint8_t *d_syndromes;
    float *d_c2v_all;
    float *d_post_all;
    float *d_avg_all;
    float *d_out_llrs;
    int max_batch;
    int num_checks;
    int num_vars;
    int total_incidences;
};

extern "C" void qec_bp_ctx_destroy(void* raw_ctx) {
    if (!raw_ctx) return;
    CudaQecHandle* h = (CudaQecHandle*)raw_ctx;
    if (h->d_check_ptr) cudaFree(h->d_check_ptr);
    if (h->d_check_vars) cudaFree(h->d_check_vars);
    if (h->d_var_ptr) cudaFree(h->d_var_ptr);
    if (h->d_var_checks) cudaFree(h->d_var_checks);
    if (h->d_var_c2v_slots) cudaFree(h->d_var_c2v_slots);
    if (h->d_prior_llr) cudaFree(h->d_prior_llr);
    if (h->d_det_is_prim) cudaFree(h->d_det_is_prim);
    if (h->d_syndromes) cudaFree(h->d_syndromes);
    if (h->d_c2v_all) cudaFree(h->d_c2v_all);
    if (h->d_post_all) cudaFree(h->d_post_all);
    if (h->d_avg_all) cudaFree(h->d_avg_all);
    if (h->d_out_llrs) cudaFree(h->d_out_llrs);
    delete h;
}

extern "C" void* qec_bp_ctx_create(
    const uint32_t* h_check_ptr,
    const uint32_t* h_check_vars,
    const uint32_t* h_var_ptr,
    const uint32_t* h_var_checks,
    const uint32_t* h_var_c2v_slots,
    const float* h_prior_llr,
    const uint8_t* h_det_is_prim,
    int max_batch,
    int num_checks,
    int num_vars,
    int total_incidences
) {
    if (max_batch <= 0 || num_checks <= 0 || num_vars <= 0) return nullptr;
    CudaQecHandle* h = new CudaQecHandle{};
    h->max_batch = max_batch;
    h->num_checks = num_checks;
    h->num_vars = num_vars;
    h->total_incidences = total_incidences;

    size_t sz_cptr = (size_t)(num_checks + 1) * sizeof(uint32_t);
    size_t sz_cvars = (size_t)total_incidences * sizeof(uint32_t);
    size_t sz_vptr = (size_t)(num_vars + 1) * sizeof(uint32_t);
    size_t sz_prior = (size_t)num_vars * sizeof(float);
    size_t sz_prim = (size_t)num_checks * sizeof(uint8_t);
    size_t sz_syn = (size_t)max_batch * (size_t)num_checks * sizeof(uint8_t);
    size_t sz_c2v_all = (size_t)max_batch * (size_t)total_incidences * sizeof(float);
    size_t sz_vars_all = (size_t)max_batch * (size_t)num_vars * sizeof(float);

    #define CTX_CHECK(call) if ((call) != cudaSuccess) { qec_bp_ctx_destroy(h); return nullptr; }
    CTX_CHECK(cudaMalloc(&h->d_check_ptr, sz_cptr));
    CTX_CHECK(cudaMalloc(&h->d_check_vars, sz_cvars));
    CTX_CHECK(cudaMalloc(&h->d_var_ptr, sz_vptr));
    CTX_CHECK(cudaMalloc(&h->d_var_checks, sz_cvars));
    CTX_CHECK(cudaMalloc(&h->d_var_c2v_slots, sz_cvars));
    CTX_CHECK(cudaMalloc(&h->d_prior_llr, sz_prior));
    CTX_CHECK(cudaMalloc(&h->d_det_is_prim, sz_prim));
    CTX_CHECK(cudaMalloc(&h->d_syndromes, sz_syn));
    CTX_CHECK(cudaMalloc(&h->d_c2v_all, sz_c2v_all));
    CTX_CHECK(cudaMalloc(&h->d_post_all, sz_vars_all));
    CTX_CHECK(cudaMalloc(&h->d_avg_all, sz_vars_all));
    CTX_CHECK(cudaMalloc(&h->d_out_llrs, sz_vars_all));

    CTX_CHECK(cudaMemcpy(h->d_check_ptr, h_check_ptr, sz_cptr, cudaMemcpyHostToDevice));
    CTX_CHECK(cudaMemcpy(h->d_check_vars, h_check_vars, sz_cvars, cudaMemcpyHostToDevice));
    CTX_CHECK(cudaMemcpy(h->d_var_ptr, h_var_ptr, sz_vptr, cudaMemcpyHostToDevice));
    CTX_CHECK(cudaMemcpy(h->d_var_checks, h_var_checks, sz_cvars, cudaMemcpyHostToDevice));
    CTX_CHECK(cudaMemcpy(h->d_var_c2v_slots, h_var_c2v_slots, sz_cvars, cudaMemcpyHostToDevice));
    CTX_CHECK(cudaMemcpy(h->d_prior_llr, h_prior_llr, sz_prior, cudaMemcpyHostToDevice));
    CTX_CHECK(cudaMemcpy(h->d_det_is_prim, h_det_is_prim, sz_prim, cudaMemcpyHostToDevice));
    #undef CTX_CHECK
    return (void*)h;
}

extern "C" int qec_bp_ctx_update_priors(void* raw_ctx, const float* h_prior_llr) {
    if (!raw_ctx || !h_prior_llr) return -1;
    CudaQecHandle* h = (CudaQecHandle*)raw_ctx;
    size_t sz_prior = (size_t)h->num_vars * sizeof(float);
    return (int)cudaMemcpy(h->d_prior_llr, h_prior_llr, sz_prior, cudaMemcpyHostToDevice);
}

extern "C" int qec_bp_ctx_run_batch(
    void* raw_ctx,
    const uint8_t* h_syndromes,
    float* h_out_llrs,
    int batch_size,
    int bp_iters,
    float gamma,
    float msg_scale,
    float prim_msg_weight
) {
    if (!raw_ctx || !h_syndromes || !h_out_llrs) return -1;
    CudaQecHandle* h = (CudaQecHandle*)raw_ctx;
    if (batch_size <= 0) return 0;
    if (batch_size > h->max_batch) return -2;

    size_t sz_syn = (size_t)batch_size * (size_t)h->num_checks * sizeof(uint8_t);
    size_t sz_out = (size_t)batch_size * (size_t)h->num_vars * sizeof(float);
    cudaError_t err;
    err = cudaMemcpy(h->d_syndromes, h_syndromes, sz_syn, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return (int)err;

    qec_bp_batch_kernel<<<batch_size, 256>>>(
        h->d_check_ptr, h->d_check_vars, h->d_var_ptr, h->d_var_checks, h->d_var_c2v_slots,
        h->d_prior_llr, h->d_det_is_prim, h->d_syndromes,
        h->d_c2v_all, h->d_post_all, h->d_avg_all, h->d_out_llrs,
        h->num_checks, h->num_vars, h->total_incidences,
        bp_iters, gamma, msg_scale, prim_msg_weight
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpy(h_out_llrs, h->d_out_llrs, sz_out, cudaMemcpyDeviceToHost);
    return (int)err;
}
