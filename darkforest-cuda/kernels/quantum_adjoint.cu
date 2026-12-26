// Batched f64 (complex128) Open-Quantum-System Lindblad RHS & Adjoint CUDA Kernels
// for Dark Forest (2-body through 7-body: 4x4 up to 128x128 density matrices).
//
// Split (re, im) layout: each batch item b in [0, B) occupies d*d doubles in `re`
// and d*d doubles in `im`, matching Dark Forest's `ComplexValue` representation.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Complex multiply-add helper: (ar + i ai) * (br + i bi)
__device__ __forceinline__ void cmul_add(
    double ar, double ai, double br, double bi, double& out_r, double& out_i
) {
    out_r += ar * br - ai * bi;
    out_i += ar * bi + ai * br;
}

// Batched complex matrix multiply: C[b] = alpha_mode * A[shared] * B[b]
// op_a: 0 = N, 1 = ConjTrans (A^dagger)
// op_b: 0 = N, 1 = ConjTrans (B^dagger)
__global__ void batched_cgemm_f64_kernel(
    const double* __restrict__ a_re,
    const double* __restrict__ a_im,
    const double* __restrict__ b_re,
    const double* __restrict__ b_im,
    double* __restrict__ c_re,
    double* __restrict__ c_im,
    int batch,
    int d,
    int a_batched,
    int b_batched,
    int op_a,
    int op_b
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int dd = d * d;
    int total = batch * dd;
    if (idx >= total) return;

    int b = idx / dd;
    int rem = idx - b * dd;
    int r = rem / d;
    int c = rem - r * d;

    const double* ar_base = a_batched ? (a_re + b * dd) : a_re;
    const double* ai_base = a_batched ? (a_im + b * dd) : a_im;
    const double* br_base = b_batched ? (b_re + b * dd) : b_re;
    const double* bi_base = b_batched ? (b_im + b * dd) : b_im;

    double sum_r = 0.0;
    double sum_i = 0.0;

    for (int k = 0; k < d; ++k) {
        double ar, ai, br, bi;
        if (op_a == 0) {
            ar = ar_base[r * d + k];
            ai = ai_base[r * d + k];
        } else {
            ar = ar_base[k * d + r];
            ai = -ai_base[k * d + r];
        }
        if (op_b == 0) {
            br = br_base[k * d + c];
            bi = bi_base[k * d + c];
        } else {
            br = br_base[c * d + k];
            bi = -bi_base[c * d + k];
        }
        cmul_add(ar, ai, br, bi, sum_r, sum_i);
    }

    c_re[idx] = sum_r;
    c_im[idx] = sum_i;
}

// Accumulate commutator term into out:
//   forward (sign = -1.0): out += -i * (H * X - X * H) = (Im(HX - XH), -Re(HX - XH))
//   adjoint (sign = +1.0): out += +i * (H * X - X * H) = (-Im(HX - XH), Re(HX - XH))
__global__ void lindblad_commutator_acc_f64_kernel(
    const double* __restrict__ hx_re,
    const double* __restrict__ hx_im,
    const double* __restrict__ xh_re,
    const double* __restrict__ xh_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int total,
    double sign
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    double dr = hx_re[idx] - xh_re[idx];
    double di = hx_im[idx] - xh_im[idx];
    // (sign * i) * (dr + i*di) = -sign * di + i * (sign * dr)
    out_re[idx] += -sign * di;
    out_im[idx] += sign * dr;
}

// Accumulate one Lindblad dissipator channel:
//   out += gamma * (jump - 0.5 * (ldlx + xldl))
__global__ void lindblad_dissipator_acc_f64_kernel(
    const double* __restrict__ jump_re,
    const double* __restrict__ jump_im,
    const double* __restrict__ ldlx_re,
    const double* __restrict__ ldlx_im,
    const double* __restrict__ xldl_re,
    const double* __restrict__ xldl_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int total,
    double gamma
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out_re[idx] += gamma * (jump_re[idx] - 0.5 * (ldlx_re[idx] + xldl_re[idx]));
    out_im[idx] += gamma * (jump_im[idx] - 0.5 * (ldlx_im[idx] + xldl_im[idx]));
}

// Linear combination: dst[i] = a[i] + alpha * b[i]
__global__ void axpy_complex_f64_kernel(
    const double* __restrict__ a_re,
    const double* __restrict__ a_im,
    const double* __restrict__ b_re,
    const double* __restrict__ b_im,
    double* __restrict__ dst_re,
    double* __restrict__ dst_im,
    int total,
    double alpha
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    dst_re[idx] = a_re[idx] + alpha * b_re[idx];
    dst_im[idx] = a_im[idx] + alpha * b_im[idx];
}

// RK4 final combination:
//   rho[i] += (dt / 6.0) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i])
__global__ void rk4_combine_f64_kernel(
    double* __restrict__ rho_re,
    double* __restrict__ rho_im,
    const double* __restrict__ k1_re,
    const double* __restrict__ k1_im,
    const double* __restrict__ k2_re,
    const double* __restrict__ k2_im,
    const double* __restrict__ k3_re,
    const double* __restrict__ k3_im,
    const double* __restrict__ k4_re,
    const double* __restrict__ k4_im,
    int total,
    double dt6
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    rho_re[idx] += dt6 * (k1_re[idx] + 2.0 * k2_re[idx] + 2.0 * k3_re[idx] + k4_re[idx]);
    rho_im[idx] += dt6 * (k1_im[idx] + 2.0 * k2_im[idx] + 2.0 * k3_im[idx] + k4_im[idx]);
}

static void eval_lindblad_rhs_gpu(
    const double* x_re,
    const double* x_im,
    const double* h_re,
    const double* h_im,
    const double* l_re,      // [n_jump * d * d]
    const double* l_im,
    const double* ldl_re,    // [n_jump * d * d] precomputed L_k^dagger L_k
    const double* ldl_im,
    const double* gammas,    // host array of length n_jump
    int n_jump,
    int batch,
    int d,
    double comm_sign,        // -1.0 for forward Lindblad, +1.0 for Heisenberg adjoint
    int is_adjoint,
    double* out_re,
    double* out_im,
    double* tmp1_re,
    double* tmp1_im,
    double* tmp2_re,
    double* tmp2_im,
    double* tmp3_re,
    double* tmp3_im
) {
    int dd = d * d;
    int total = batch * dd;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    cudaMemset(out_re, 0, total * sizeof(double));
    cudaMemset(out_im, 0, total * sizeof(double));

    // 1. Commutator: H*X and X*H
    batched_cgemm_f64_kernel<<<blocks, threads>>>(
        h_re, h_im, x_re, x_im, tmp1_re, tmp1_im, batch, d, 0, 1, 0, 0
    );
    batched_cgemm_f64_kernel<<<blocks, threads>>>(
        x_re, x_im, h_re, h_im, tmp2_re, tmp2_im, batch, d, 1, 0, 0, 0
    );
    lindblad_commutator_acc_f64_kernel<<<blocks, threads>>>(
        tmp1_re, tmp1_im, tmp2_re, tmp2_im, out_re, out_im, total, comm_sign
    );

    // 2. Dissipators
    for (int k = 0; k < n_jump; ++k) {
        double gamma = gammas[k];
        if (gamma == 0.0) continue;
        const double* lk_re = l_re + k * dd;
        const double* lk_im = l_im + k * dd;
        const double* ldlk_re = ldl_re + k * dd;
        const double* ldlk_im = ldl_im + k * dd;

        if (!is_adjoint) {
            // Forward jump: L_k * X * L_k^dagger
            batched_cgemm_f64_kernel<<<blocks, threads>>>(
                lk_re, lk_im, x_re, x_im, tmp1_re, tmp1_im, batch, d, 0, 1, 0, 0
            );
            batched_cgemm_f64_kernel<<<blocks, threads>>>(
                tmp1_re, tmp1_im, lk_re, lk_im, tmp3_re, tmp3_im, batch, d, 1, 0, 0, 1
            );
        } else {
            // Adjoint jump: L_k^dagger * X * L_k
            batched_cgemm_f64_kernel<<<blocks, threads>>>(
                lk_re, lk_im, x_re, x_im, tmp1_re, tmp1_im, batch, d, 0, 1, 1, 0
            );
            batched_cgemm_f64_kernel<<<blocks, threads>>>(
                tmp1_re, tmp1_im, lk_re, lk_im, tmp3_re, tmp3_im, batch, d, 1, 0, 0, 0
            );
        }

        // Anticommutator: (L^dag L) * X and X * (L^dag L)
        batched_cgemm_f64_kernel<<<blocks, threads>>>(
            ldlk_re, ldlk_im, x_re, x_im, tmp1_re, tmp1_im, batch, d, 0, 1, 0, 0
        );
        batched_cgemm_f64_kernel<<<blocks, threads>>>(
            x_re, x_im, ldlk_re, ldlk_im, tmp2_re, tmp2_im, batch, d, 1, 0, 0, 0
        );
        lindblad_dissipator_acc_f64_kernel<<<blocks, threads>>>(
            tmp3_re, tmp3_im, tmp1_re, tmp1_im, tmp2_re, tmp2_im, out_re, out_im, total, gamma
        );
    }
}

} // namespace

extern "C" {

/// Batched f64 (complex128) Lindblad RK4 evolution on GPU (forward or Heisenberg adjoint).
///
/// All arrays are host pointers; this helper performs one-shot device upload,
/// executes all `steps` RK4 iterations entirely on-GPU with zero host syncs
/// inside the ODE loop, and downloads the final `[batch, d, d]` complex matrices.
///
/// `is_adjoint = 0`: forward Lindblad `d rho / dt = L(rho)`
/// `is_adjoint = 1`: Heisenberg adjoint `d lambda / dt = L^dagger(lambda)`
int launch_lindblad_batch_rk4_f64(
    const double* host_rho_re,
    const double* host_rho_im,
    const double* host_h_re,
    const double* host_h_im,
    const double* host_l_re,
    const double* host_l_im,
    const double* host_gammas,
    int n_jump,
    int batch,
    int d,
    double dt,
    int steps,
    int is_adjoint,
    double* host_out_re,
    double* host_out_im
) {
    int dd = d * d;
    int total = batch * dd;
    size_t state_bytes = static_cast<size_t>(total) * sizeof(double);
    size_t op_bytes = static_cast<size_t>(dd) * sizeof(double);
    size_t jump_bytes = static_cast<size_t>(n_jump > 0 ? n_jump : 1) * op_bytes;

    double *d_rho_re = nullptr, *d_rho_im = nullptr;
    double *d_h_re = nullptr, *d_h_im = nullptr;
    double *d_l_re = nullptr, *d_l_im = nullptr;
    double *d_ldl_re = nullptr, *d_ldl_im = nullptr;
    double *d_k1_re = nullptr, *d_k1_im = nullptr;
    double *d_k2_re = nullptr, *d_k2_im = nullptr;
    double *d_k3_re = nullptr, *d_k3_im = nullptr;
    double *d_k4_re = nullptr, *d_k4_im = nullptr;
    double *d_stage_re = nullptr, *d_stage_im = nullptr;
    double *d_tmp1_re = nullptr, *d_tmp1_im = nullptr;
    double *d_tmp2_re = nullptr, *d_tmp2_im = nullptr;
    double *d_tmp3_re = nullptr, *d_tmp3_im = nullptr;

    auto alloc = [](double** ptr, size_t bytes) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(ptr), bytes) == cudaSuccess;
    };

    bool ok = alloc(&d_rho_re, state_bytes) && alloc(&d_rho_im, state_bytes) &&
              alloc(&d_h_re, op_bytes) && alloc(&d_h_im, op_bytes) &&
              alloc(&d_l_re, jump_bytes) && alloc(&d_l_im, jump_bytes) &&
              alloc(&d_ldl_re, jump_bytes) && alloc(&d_ldl_im, jump_bytes) &&
              alloc(&d_k1_re, state_bytes) && alloc(&d_k1_im, state_bytes) &&
              alloc(&d_k2_re, state_bytes) && alloc(&d_k2_im, state_bytes) &&
              alloc(&d_k3_re, state_bytes) && alloc(&d_k3_im, state_bytes) &&
              alloc(&d_k4_re, state_bytes) && alloc(&d_k4_im, state_bytes) &&
              alloc(&d_stage_re, state_bytes) && alloc(&d_stage_im, state_bytes) &&
              alloc(&d_tmp1_re, state_bytes) && alloc(&d_tmp1_im, state_bytes) &&
              alloc(&d_tmp2_re, state_bytes) && alloc(&d_tmp2_im, state_bytes) &&
              alloc(&d_tmp3_re, state_bytes) && alloc(&d_tmp3_im, state_bytes);

    if (ok) {
        cudaMemcpy(d_rho_re, host_rho_re, state_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rho_im, host_rho_im, state_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_h_re, host_h_re, op_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_h_im, host_h_im, op_bytes, cudaMemcpyHostToDevice);
        if (n_jump > 0) {
            cudaMemcpy(d_l_re, host_l_re, jump_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_l_im, host_l_im, jump_bytes, cudaMemcpyHostToDevice);
            // Precompute L_k^dagger * L_k on GPU
            int threads = 256;
            int op_blocks = (dd + threads - 1) / threads;
            for (int k = 0; k < n_jump; ++k) {
                batched_cgemm_f64_kernel<<<op_blocks, threads>>>(
                    d_l_re + k * dd, d_l_im + k * dd,
                    d_l_re + k * dd, d_l_im + k * dd,
                    d_ldl_re + k * dd, d_ldl_im + k * dd,
                    1, d, 0, 0, 1, 0
                );
            }
        }

        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        double comm_sign = is_adjoint ? 1.0 : -1.0;

        for (int s = 0; s < steps; ++s) {
            eval_lindblad_rhs_gpu(
                d_rho_re, d_rho_im, d_h_re, d_h_im, d_l_re, d_l_im, d_ldl_re, d_ldl_im,
                host_gammas, n_jump, batch, d, comm_sign, is_adjoint,
                d_k1_re, d_k1_im, d_tmp1_re, d_tmp1_im, d_tmp2_re, d_tmp2_im, d_tmp3_re, d_tmp3_im
            );
            axpy_complex_f64_kernel<<<blocks, threads>>>(
                d_rho_re, d_rho_im, d_k1_re, d_k1_im, d_stage_re, d_stage_im, total, 0.5 * dt
            );

            eval_lindblad_rhs_gpu(
                d_stage_re, d_stage_im, d_h_re, d_h_im, d_l_re, d_l_im, d_ldl_re, d_ldl_im,
                host_gammas, n_jump, batch, d, comm_sign, is_adjoint,
                d_k2_re, d_k2_im, d_tmp1_re, d_tmp1_im, d_tmp2_re, d_tmp2_im, d_tmp3_re, d_tmp3_im
            );
            axpy_complex_f64_kernel<<<blocks, threads>>>(
                d_rho_re, d_rho_im, d_k2_re, d_k2_im, d_stage_re, d_stage_im, total, 0.5 * dt
            );

            eval_lindblad_rhs_gpu(
                d_stage_re, d_stage_im, d_h_re, d_h_im, d_l_re, d_l_im, d_ldl_re, d_ldl_im,
                host_gammas, n_jump, batch, d, comm_sign, is_adjoint,
                d_k3_re, d_k3_im, d_tmp1_re, d_tmp1_im, d_tmp2_re, d_tmp2_im, d_tmp3_re, d_tmp3_im
            );
            axpy_complex_f64_kernel<<<blocks, threads>>>(
                d_rho_re, d_rho_im, d_k3_re, d_k3_im, d_stage_re, d_stage_im, total, dt
            );

            eval_lindblad_rhs_gpu(
                d_stage_re, d_stage_im, d_h_re, d_h_im, d_l_re, d_l_im, d_ldl_re, d_ldl_im,
                host_gammas, n_jump, batch, d, comm_sign, is_adjoint,
                d_k4_re, d_k4_im, d_tmp1_re, d_tmp1_im, d_tmp2_re, d_tmp2_im, d_tmp3_re, d_tmp3_im
            );

            rk4_combine_f64_kernel<<<blocks, threads>>>(
                d_rho_re, d_rho_im,
                d_k1_re, d_k1_im, d_k2_re, d_k2_im, d_k3_re, d_k3_im, d_k4_re, d_k4_im,
                total, dt / 6.0
            );
        }

        cudaMemcpy(host_out_re, d_rho_re, state_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(host_out_im, d_rho_im, state_bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_rho_re); cudaFree(d_rho_im);
    cudaFree(d_h_re); cudaFree(d_h_im);
    cudaFree(d_l_re); cudaFree(d_l_im);
    cudaFree(d_ldl_re); cudaFree(d_ldl_im);
    cudaFree(d_k1_re); cudaFree(d_k1_im);
    cudaFree(d_k2_re); cudaFree(d_k2_im);
    cudaFree(d_k3_re); cudaFree(d_k3_im);
    cudaFree(d_k4_re); cudaFree(d_k4_im);
    cudaFree(d_stage_re); cudaFree(d_stage_im);
    cudaFree(d_tmp1_re); cudaFree(d_tmp1_im);
    cudaFree(d_tmp2_re); cudaFree(d_tmp2_im);
    cudaFree(d_tmp3_re); cudaFree(d_tmp3_im);

    return ok ? 0 : -1;
}

} // extern "C"
