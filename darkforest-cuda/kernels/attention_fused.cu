// attention_fused.cu — Dark Forest: Hand-fused Scaled Dot-Product Attention
// (Fused Online-Softmax Causal Attention) Target: sm_120 (Blackwell architecture, RTX 5070)
//
// Fuses Q*K^T, scaling, online causal softmax, and V-reduction into a single
// tiled kernel avoiding materialization of the full (seq_len x seq_len)
// attention matrix in HBM. Supports both single-head and multi-head attention
// (MHA).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <float.h>
#include <stdint.h>
#include <string.h>

using namespace nvcuda;

#define TILE_M 32
#define TILE_N 32
#define MAX_DHEAD 128

// Cooperative reduction across a 32-thread warp
__inline__ __device__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__inline__ __device__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return val;
}

__inline__ __device__ float warp_allreduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

__inline__ __device__ float warp_allreduce_max(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
  }
  return val;
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Forward (d_head == 64, TF32 Tensor Cores)
// Block: 128 threads (4 warps), Br=32, Bc=32, D=64
// Static shared memory: 31,104 bytes (< 48 KiB)
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_fwd_tf32_d64(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    float *__restrict__ Out,
    float *__restrict__ lse,
    uint32_t n_heads,
    uint32_t seq_len,
    float scale,
    uint32_t is_causal) {
  const uint32_t q_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t q_start = q_tile * 32;
  if (h >= n_heads || q_start >= seq_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t d_model = n_heads * 64;
  const uint32_t head_offset = h * 64;

  __shared__ float sQ[32][68];
  __shared__ float sKV[32][68];
  __shared__ float sO[32][68];
  __shared__ float sS[32][36];
  __shared__ float s_m[32];
  __shared__ float s_l[32];
  __shared__ float s_alpha[32];

  // Load Q tile [32, 64] and zero sO [32, 64]
  for (int idx = tid; idx < 32 * 64; idx += 128) {
    int r = idx >> 6;
    int d = idx & 63;
    uint32_t q_row = q_start + r;
    sQ[r][d] = (q_row < seq_len) ? __ldg(&Q[(size_t)q_row * d_model + head_offset + d]) : 0.0f;
    sO[r][d] = 0.0f;
  }
  if (tid < 32) {
    s_m[tid] = -FLT_MAX;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  uint32_t max_k_end = is_causal ? min(seq_len, q_start + 32) : seq_len;

  for (uint32_t k_start = 0; k_start < max_k_end; k_start += 32) {
    // 1. Load K tile [32, 64] into sKV
    for (int idx = tid; idx < 32 * 64; idx += 128) {
      int c = idx >> 6;
      int d = idx & 63;
      uint32_t k_row = k_start + c;
      sKV[c][d] = (k_row < seq_len) ? __ldg(&K[(size_t)k_row * d_model + head_offset + d]) : 0.0f;
    }
    __syncthreads();

    // 2. S[32, 32] = Q[32, 64] @ K^T[64, 32] via 4 warps (2x2 tiles of 16x16)
    {
      int wm = warp_id >> 1;
      int wn = warp_id & 1;
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
      wmma::fill_fragment(acc, 0.0f);
      #pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &sQ[wm * 16][kt * 8], 68);
        wmma::load_matrix_sync(b_frag, &sKV[wn * 16][kt * 8], 68);
        #pragma unroll
        for (int t = 0; t < a_frag.num_elements; ++t) {
          a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
        }
        #pragma unroll
        for (int t = 0; t < b_frag.num_elements; ++t) {
          b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
        }
        wmma::mma_sync(acc, a_frag, b_frag, acc);
      }
      wmma::store_matrix_sync(&sS[wm * 16][wn * 16], acc, 36, wmma::mem_row_major);
    }
    __syncthreads();

    // 3. Online softmax (each warp handles 8 rows across 32 key columns)
    #pragma unroll
    for (int rl = 0; rl < 8; ++rl) {
      int r = warp_id * 8 + rl;
      uint32_t q_row = q_start + r;
      uint32_t k_col = k_start + lane;
      bool masked = (q_row >= seq_len) || (k_col >= seq_len) || (is_causal && k_col > q_row);
      float val = masked ? -FLT_MAX : sS[r][lane] * scale;
      float row_max = warp_allreduce_max(val);
      if (row_max == -FLT_MAX) {
        if (lane == 0) s_alpha[r] = 1.0f;
        sS[r][lane] = 0.0f;
      } else {
        float m_old = s_m[r];
        float m_new = fmaxf(m_old, row_max);
        float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
        float p = masked ? 0.0f : __expf(val - m_new);
        float row_sum = warp_allreduce_sum(p);
        if (lane == 0) {
          s_m[r] = m_new;
          s_l[r] = s_l[r] * alpha + row_sum;
          s_alpha[r] = alpha;
        }
        sS[r][lane] = p;
      }
    }
    __syncthreads();

    // 4. Rescale sO and load V tile [32, 64] into sKV
    for (int idx = tid; idx < 32 * 64; idx += 128) {
      int r = idx >> 6;
      int d = idx & 63;
      sO[r][d] *= s_alpha[r];
      uint32_t v_row = k_start + r;
      sKV[r][d] = (v_row < seq_len) ? __ldg(&V[(size_t)v_row * d_model + head_offset + d]) : 0.0f;
    }
    __syncthreads();

    // 5. sO[32, 64] += P[32, 32] @ V[32, 64] via 4 warps (2 tiles of 16x16 per warp)
    {
      int wm = warp_id >> 1;
      int wn_base = (warp_id & 1) * 2;
      #pragma unroll
      for (int wni = 0; wni < 2; ++wni) {
        int wn = wn_base + wni;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::load_matrix_sync(acc, &sO[wm * 16][wn * 16], 68, wmma::mem_row_major);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
          wmma::load_matrix_sync(a_frag, &sS[wm * 16][kt * 8], 36);
          wmma::load_matrix_sync(b_frag, &sKV[kt * 8][wn * 16], 68);
          #pragma unroll
          for (int t = 0; t < a_frag.num_elements; ++t) {
            a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
          }
          #pragma unroll
          for (int t = 0; t < b_frag.num_elements; ++t) {
            b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
          }
          wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(&sO[wm * 16][wn * 16], acc, 68, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize sO and write Out + optional lse
  for (int idx = tid; idx < 32 * 64; idx += 128) {
    int r = idx >> 6;
    int d = idx & 63;
    uint32_t q_row = q_start + r;
    if (q_row < seq_len) {
      float l_val = s_l[r];
      float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      Out[(size_t)q_row * d_model + head_offset + d] = sO[r][d] * inv_l;
    }
  }
  if (lse != nullptr && tid < 32) {
    uint32_t q_row = q_start + tid;
    if (q_row < seq_len) {
      float l_val = s_l[tid];
      lse[(size_t)h * seq_len + q_row] = (l_val > 0.0f) ? (s_m[tid] + logf(l_val)) : -FLT_MAX;
    }
  }
}

// ---------------------------------------------------------------------------
// PTX mma.sync.aligned.m16n8k16 BF16 helpers (register-resident)
// ---------------------------------------------------------------------------
__inline__ __device__ uint32_t pack_bf16_pair(float a, float b) {
  __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  uint32_t out;
  memcpy(&out, &p, sizeof(out));
  return out;
}

__inline__ __device__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Forward (d_head == 64, BF16 PTX m16n8k16 register-resident)
// Br=64, Bc=64, D=64, 128 threads (4 warps x 16 rows).
// Static shared memory: 18,432 bytes (sK + sVt only, 100% bank-conflict-free)
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_fwd_bf16_d64(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    float *__restrict__ Out,
    float *__restrict__ lse,
    uint32_t n_heads,
    uint32_t seq_len,
    float scale,
    uint32_t is_causal) {
  const uint32_t q_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t q_start = q_tile * 64;
  if (h >= n_heads || q_start >= seq_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3;
  const uint32_t d_model = n_heads * 64;
  const uint32_t head_offset = h * 64;

  __shared__ __nv_bfloat16 sK[64][72];
  __shared__ __nv_bfloat16 sVt[64][72];

  const uint32_t row_base = q_start + warp_id * 16;
  const uint32_t g_r0 = row_base + gid;
  const uint32_t g_r1 = row_base + gid + 8;

  // Load Q tile [16, 64] per warp into registers ONCE
  uint32_t q_reg[4][4];
  #pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    uint32_t col0 = kc * 16 + tid4 * 2;
    uint32_t col1 = col0 + 8;
    if (g_r0 < seq_len) {
      size_t off0 = (size_t)g_r0 * d_model + head_offset;
      q_reg[kc][0] = pack_bf16_pair(__ldg(&Q[off0 + col0]), __ldg(&Q[off0 + col0 + 1]));
      q_reg[kc][2] = pack_bf16_pair(__ldg(&Q[off0 + col1]), __ldg(&Q[off0 + col1 + 1]));
    } else {
      q_reg[kc][0] = 0;
      q_reg[kc][2] = 0;
    }
    if (g_r1 < seq_len) {
      size_t off1 = (size_t)g_r1 * d_model + head_offset;
      q_reg[kc][1] = pack_bf16_pair(__ldg(&Q[off1 + col0]), __ldg(&Q[off1 + col0 + 1]));
      q_reg[kc][3] = pack_bf16_pair(__ldg(&Q[off1 + col1]), __ldg(&Q[off1 + col1 + 1]));
    } else {
      q_reg[kc][1] = 0;
      q_reg[kc][3] = 0;
    }
  }

  float o_reg[8][4];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    o_reg[nb][0] = 0.0f;
    o_reg[nb][1] = 0.0f;
    o_reg[nb][2] = 0.0f;
    o_reg[nb][3] = 0.0f;
  }

  float m0 = -1e30f;
  float l0 = 0.0f;
  float m1 = -1e30f;
  float l1 = 0.0f;

  const uint32_t kv_limit = is_causal ? min(seq_len - 1, q_start + 63) : (seq_len - 1);

  for (uint32_t kv_start = 0; kv_start <= kv_limit; kv_start += 64) {
    // Cooperative load of K -> sK[row][d] and V^T -> sVt[d][row] (1024 float4 = 8 per thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      int flat4 = tid + it * 128;
      int row = flat4 >> 4;        // 0..63
      int d4 = (flat4 & 15) * 4;   // 0, 4, ..., 60
      uint32_t g_kv = kv_start + row;
      if (g_kv < seq_len) {
        size_t base = (size_t)g_kv * d_model + head_offset + d4;
        float4 k4 = __ldg(reinterpret_cast<const float4 *>(&K[base]));
        float4 v4 = __ldg(reinterpret_cast<const float4 *>(&V[base]));
        *reinterpret_cast<uint32_t *>(&sK[row][d4])     = pack_bf16_pair(k4.x, k4.y);
        *reinterpret_cast<uint32_t *>(&sK[row][d4 + 2]) = pack_bf16_pair(k4.z, k4.w);
        sVt[d4 + 0][row] = __float2bfloat16_rn(v4.x);
        sVt[d4 + 1][row] = __float2bfloat16_rn(v4.y);
        sVt[d4 + 2][row] = __float2bfloat16_rn(v4.z);
        sVt[d4 + 3][row] = __float2bfloat16_rn(v4.w);
      } else {
        *reinterpret_cast<uint32_t *>(&sK[row][d4])     = 0;
        *reinterpret_cast<uint32_t *>(&sK[row][d4 + 2]) = 0;
        sVt[d4 + 0][row] = __float2bfloat16_rn(0.0f);
        sVt[d4 + 1][row] = __float2bfloat16_rn(0.0f);
        sVt[d4 + 2][row] = __float2bfloat16_rn(0.0f);
        sVt[d4 + 3][row] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    // S = Q @ K^T -> s_reg[8][4]
    float s_reg[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sK[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sK[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            acc0, acc1, acc2, acc3,
            q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3],
            b0, b1,
            acc0, acc1, acc2, acc3);
      }
      s_reg[nb][0] = acc0;
      s_reg[nb][1] = acc1;
      s_reg[nb][2] = acc2;
      s_reg[nb][3] = acc3;
    }

    // Scale, causal/bounds mask, and online softmax in registers
    float bm0 = -1e30f;
    float bm1 = -1e30f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      uint32_t c0 = kv_start + nb * 8 + tid4 * 2;
      uint32_t c1 = c0 + 1;
      bool valid0_c0 = (g_r0 < seq_len) && (c0 < seq_len) && (!is_causal || c0 <= g_r0);
      bool valid0_c1 = (g_r0 < seq_len) && (c1 < seq_len) && (!is_causal || c1 <= g_r0);
      bool valid1_c0 = (g_r1 < seq_len) && (c0 < seq_len) && (!is_causal || c0 <= g_r1);
      bool valid1_c1 = (g_r1 < seq_len) && (c1 < seq_len) && (!is_causal || c1 <= g_r1);

      s_reg[nb][0] = valid0_c0 ? (s_reg[nb][0] * scale) : -1e30f;
      s_reg[nb][1] = valid0_c1 ? (s_reg[nb][1] * scale) : -1e30f;
      s_reg[nb][2] = valid1_c0 ? (s_reg[nb][2] * scale) : -1e30f;
      s_reg[nb][3] = valid1_c1 ? (s_reg[nb][3] * scale) : -1e30f;

      bm0 = fmaxf(bm0, fmaxf(s_reg[nb][0], s_reg[nb][1]));
      bm1 = fmaxf(bm1, fmaxf(s_reg[nb][2], s_reg[nb][3]));
    }
    // Group reduction across the 4 lanes owning each row (tid4 = 0..3)
    bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffff, bm0, 1));
    bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffff, bm0, 2));
    bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffff, bm1, 1));
    bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffff, bm1, 2));

    float m0_new = fmaxf(m0, bm0);
    float m1_new = fmaxf(m1, bm1);
    float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
    float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;

    float ps0 = 0.0f;
    float ps1 = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      float p00 = (s_reg[nb][0] <= -1e29f) ? 0.0f : __expf(s_reg[nb][0] - m0_new);
      float p01 = (s_reg[nb][1] <= -1e29f) ? 0.0f : __expf(s_reg[nb][1] - m0_new);
      float p10 = (s_reg[nb][2] <= -1e29f) ? 0.0f : __expf(s_reg[nb][2] - m1_new);
      float p11 = (s_reg[nb][3] <= -1e29f) ? 0.0f : __expf(s_reg[nb][3] - m1_new);
      s_reg[nb][0] = p00;
      s_reg[nb][1] = p01;
      s_reg[nb][2] = p10;
      s_reg[nb][3] = p11;
      ps0 += p00 + p01;
      ps1 += p10 + p11;

      o_reg[nb][0] *= alpha0;
      o_reg[nb][1] *= alpha0;
      o_reg[nb][2] *= alpha1;
      o_reg[nb][3] *= alpha1;
    }
    ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);

    l0 = l0 * alpha0 + ps0;
    l1 = l1 * alpha1 + ps1;
    m0 = m0_new;
    m1 = m1_new;

    // Pack P directly from s_reg -> p_reg[4][4] (zero shared memory bounce)
    uint32_t p_reg[4][4];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      p_reg[kc][0] = pack_bf16_pair(s_reg[2 * kc][0],     s_reg[2 * kc][1]);
      p_reg[kc][1] = pack_bf16_pair(s_reg[2 * kc][2],     s_reg[2 * kc][3]);
      p_reg[kc][2] = pack_bf16_pair(s_reg[2 * kc + 1][0], s_reg[2 * kc + 1][1]);
      p_reg[kc][3] = pack_bf16_pair(s_reg[2 * kc + 1][2], s_reg[2 * kc + 1][3]);
    }

    // O += P @ V
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sVt[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sVt[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            o_reg[nb][0], o_reg[nb][1], o_reg[nb][2], o_reg[nb][3],
            p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3],
            b0, b1,
            o_reg[nb][0], o_reg[nb][1], o_reg[nb][2], o_reg[nb][3]);
      }
    }
    __syncthreads();
  }

  float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (g_r0 < seq_len) {
    size_t out_off0 = (size_t)g_r0 * d_model + head_offset;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      float2 v = make_float2(o_reg[nb][0] * inv_l0, o_reg[nb][1] * inv_l0);
      *reinterpret_cast<float2 *>(&Out[out_off0 + nb * 8 + tid4 * 2]) = v;
    }
    if (lse != nullptr && tid4 == 0) {
      lse[(size_t)h * seq_len + g_r0] = (l0 > 0.0f) ? (m0 + logf(l0)) : -1e30f;
    }
  }
  if (g_r1 < seq_len) {
    size_t out_off1 = (size_t)g_r1 * d_model + head_offset;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      float2 v = make_float2(o_reg[nb][2] * inv_l1, o_reg[nb][3] * inv_l1);
      *reinterpret_cast<float2 *>(&Out[out_off1 + nb * 8 + tid4 * 2]) = v;
    }
    if (lse != nullptr && tid4 == 0) {
      lse[(size_t)h * seq_len + g_r1] = (l1 > 0.0f) ? (m1 + logf(l1)) : -1e30f;
    }
  }
}

// ---------------------------------------------------------------------------
// General Multi-Head Attention Forward Pass (d_head != 64, d_head <= 128)
// Supports optional lse output for FlashAttention-2 backward.
// ---------------------------------------------------------------------------
__global__ void kernel_fused_mha_fwd_general(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    float *__restrict__ Out,
    float *__restrict__ lse,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t is_causal) {
  uint32_t h = blockIdx.y;
  uint32_t tid_d = threadIdx.x; // [0..31]
  uint32_t tid_q = threadIdx.y; // [0..3]
  uint32_t q_idx = blockIdx.x * blockDim.y + tid_q;

  if (h >= n_heads || q_idx >= seq_len) return;
  if (d_head > MAX_DHEAD) __trap();

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  uint32_t max_k = is_causal ? (q_idx + 1) : seq_len;
  const float *q_ptr = Q + (size_t)q_idx * d_model + head_offset;

  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
  }

  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint32_t k_idx = 0; k_idx < max_k; ++k_idx) {
    const float *k_ptr = K + (size_t)k_idx * d_model + head_offset;
    const float *v_ptr = V + (size_t)k_idx * d_model + head_offset;

    float partial_dot = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
      partial_dot = fmaf(q_val[lane], __ldg(&k_ptr[d]), partial_dot);
    }
    float dot_val = warp_allreduce_sum(partial_dot);
    float score = dot_val * scale;

    float m_prev = m_i;
    float m_new = fmaxf(m_prev, score);
    float alpha = (m_prev == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
    float p = __expf(score - m_new);

    l_i = fmaf(l_i, alpha, p);
    m_i = m_new;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
      o_acc[lane] = fmaf(p, __ldg(&v_ptr[d]), o_acc[lane] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float *out_ptr = Out + (size_t)q_idx * d_model + head_offset;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
    out_ptr[d] = o_acc[lane] * inv_l;
  }
  if (lse != nullptr && tid_d == 0) {
    lse[(size_t)h * seq_len + q_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -FLT_MAX;
  }
}

extern "C" void launch_flash_mha_forward(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    float *lse,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t causal,
    uint32_t use_bf16) {
  if (d_head == 64) {
    if (use_bf16) {
      dim3 grid_dim((seq_len + 63) / 64, n_heads);
      kernel_flash_mha_fwd_bf16_d64<<<grid_dim, 128>>>(
          q, k, v, out, lse, n_heads, seq_len, scale, causal);
    } else {
      dim3 grid_dim((seq_len + 31) / 32, n_heads);
      kernel_flash_mha_fwd_tf32_d64<<<grid_dim, 128>>>(
          q, k, v, out, lse, n_heads, seq_len, scale, causal);
    }
  } else {
    dim3 block_dim(32, 4);
    dim3 grid_dim((seq_len + 3) / 4, n_heads);
    kernel_fused_mha_fwd_general<<<grid_dim, block_dim>>>(
        q, k, v, out, lse, n_heads, seq_len, d_head, scale, causal);
  }
}

extern "C" void launch_fused_attention(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t causal) {
  launch_flash_mha_forward(q, k, v, out, nullptr, 1, seq_len, d_head, scale, causal, 0);
}

extern "C" void launch_fused_mha_forward(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t causal) {
  launch_flash_mha_forward(q, k, v, out, nullptr, n_heads, seq_len, d_head, scale, causal, 0);
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Backward Preprocess: D[h, q] = sum_d Out[h, q, d] * dOut[h, q, d]
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_bwd_preprocess(
    const float *__restrict__ Out,
    const float *__restrict__ dOut,
    float *__restrict__ D,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head) {
  uint32_t h = blockIdx.y;
  uint32_t tid_d = threadIdx.x;
  uint32_t tid_q = threadIdx.y;
  uint32_t q_idx = blockIdx.x * blockDim.y + tid_q;
  if (h >= n_heads || q_idx >= seq_len) return;

  uint32_t d_model = n_heads * d_head;
  size_t off = (size_t)q_idx * d_model + h * d_head;
  float sum = 0.0f;
  for (uint32_t d = tid_d; d < d_head; d += 32) {
    sum = fmaf(__ldg(&Out[off + d]), __ldg(&dOut[off + d]), sum);
  }
  sum = warp_reduce_sum(sum);
  if (tid_d == 0) {
    D[(size_t)h * seq_len + q_idx] = sum;
  }
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Backward dK/dV (d_head == 64, TF32 Tensor Cores, Zero Atomics)
// Block: 128 threads (4 warps), Bc=32 keys/block, Br=16 queries/step
// Static shared memory: 48,256 bytes (< 48 KiB)
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_bwd_dkdv_tf32_d64(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ dOut,
    const float *__restrict__ lse,
    const float *__restrict__ D,
    float *__restrict__ dK,
    float *__restrict__ dV,
    uint32_t n_heads,
    uint32_t seq_len,
    float scale,
    uint32_t is_causal) {
  const uint32_t k_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t k_start = k_tile * 32;
  if (h >= n_heads || k_start >= seq_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t d_model = n_heads * 64;
  const uint32_t head_offset = h * 64;

  __shared__ float sK[32][68];
  __shared__ float sV[32][68];
  __shared__ float sdK[32][68];
  __shared__ float sdV[32][68];
  __shared__ float sQ[16][68];
  __shared__ float sdO[16][68];
  __shared__ float sP[16][36];
  __shared__ float sdS[16][36];
  __shared__ float sL[16];
  __shared__ float sD[16];

  for (int idx = tid; idx < 32 * 64; idx += 128) {
    int r = idx >> 6;
    int d = idx & 63;
    uint32_t k_row = k_start + r;
    bool valid = k_row < seq_len;
    sK[r][d] = valid ? __ldg(&K[(size_t)k_row * d_model + head_offset + d]) : 0.0f;
    sV[r][d] = valid ? __ldg(&V[(size_t)k_row * d_model + head_offset + d]) : 0.0f;
    sdK[r][d] = 0.0f;
    sdV[r][d] = 0.0f;
  }
  __syncthreads();

  uint32_t q_begin = is_causal ? k_start : 0;

  for (uint32_t q_start = q_begin; q_start < seq_len; q_start += 16) {
    for (int idx = tid; idx < 16 * 64; idx += 128) {
      int r = idx >> 6;
      int d = idx & 63;
      uint32_t q_row = q_start + r;
      bool valid = q_row < seq_len;
      sQ[r][d] = valid ? __ldg(&Q[(size_t)q_row * d_model + head_offset + d]) : 0.0f;
      sdO[r][d] = valid ? __ldg(&dOut[(size_t)q_row * d_model + head_offset + d]) : 0.0f;
    }
    if (tid < 16) {
      uint32_t q_row = q_start + tid;
      sL[tid] = (q_row < seq_len) ? __ldg(&lse[(size_t)h * seq_len + q_row]) : -FLT_MAX;
      sD[tid] = (q_row < seq_len) ? __ldg(&D[(size_t)h * seq_len + q_row]) : 0.0f;
    }
    __syncthreads();

    // Warps 0,1 compute S = Q @ K^T -> sP; Warps 2,3 compute dP = dO @ V^T -> sdS
    {
      int wn = warp_id & 1;
      bool is_dp = (warp_id >= 2);
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
      wmma::fill_fragment(acc, 0.0f);
      #pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b_frag;
        if (!is_dp) {
          wmma::load_matrix_sync(a_frag, &sQ[0][kt * 8], 68);
          wmma::load_matrix_sync(b_frag, &sK[wn * 16][kt * 8], 68);
        } else {
          wmma::load_matrix_sync(a_frag, &sdO[0][kt * 8], 68);
          wmma::load_matrix_sync(b_frag, &sV[wn * 16][kt * 8], 68);
        }
        #pragma unroll
        for (int t = 0; t < a_frag.num_elements; ++t) {
          a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
        }
        #pragma unroll
        for (int t = 0; t < b_frag.num_elements; ++t) {
          b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
        }
        wmma::mma_sync(acc, a_frag, b_frag, acc);
      }
      if (!is_dp) {
        wmma::store_matrix_sync(&sP[0][wn * 16], acc, 36, wmma::mem_row_major);
      } else {
        wmma::store_matrix_sync(&sdS[0][wn * 16], acc, 36, wmma::mem_row_major);
      }
    }
    __syncthreads();

    // Compute P and dS (4 rows per warp, 32 key cols)
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
      int r = warp_id * 4 + rl;
      uint32_t q_row = q_start + r;
      uint32_t k_col = k_start + lane;
      float l_val = sL[r];
      bool masked = (q_row >= seq_len) || (k_col >= seq_len) || (is_causal && k_col > q_row) || (l_val == -FLT_MAX);
      float p = masked ? 0.0f : __expf(sP[r][lane] * scale - l_val);
      float dp = masked ? 0.0f : sdS[r][lane];
      float ds = p * (dp - sD[r]) * scale;
      sP[r][lane] = p;
      sdS[r][lane] = ds;
    }
    __syncthreads();

    // Accumulate sdV += P^T @ dO and sdK += dS^T @ Q (each warp computes 2 tiles of each)
    {
      int wm = warp_id >> 1;
      int wn_base = (warp_id & 1) * 2;
      #pragma unroll
      for (int wni = 0; wni < 2; ++wni) {
        int wn = wn_base + wni;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_dv;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_dk;
        wmma::load_matrix_sync(acc_dv, &sdV[wm * 16][wn * 16], 68, wmma::mem_row_major);
        wmma::load_matrix_sync(acc_dk, &sdK[wm * 16][wn * 16], 68, wmma::mem_row_major);
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> p_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> do_frag;
          wmma::load_matrix_sync(p_frag, &sP[kt * 8][wm * 16], 36);
          wmma::load_matrix_sync(do_frag, &sdO[kt * 8][wn * 16], 68);
          #pragma unroll
          for (int t = 0; t < p_frag.num_elements; ++t) p_frag.x[t] = wmma::__float_to_tf32(p_frag.x[t]);
          #pragma unroll
          for (int t = 0; t < do_frag.num_elements; ++t) do_frag.x[t] = wmma::__float_to_tf32(do_frag.x[t]);
          wmma::mma_sync(acc_dv, p_frag, do_frag, acc_dv);

          wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> ds_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> q_frag;
          wmma::load_matrix_sync(ds_frag, &sdS[kt * 8][wm * 16], 36);
          wmma::load_matrix_sync(q_frag, &sQ[kt * 8][wn * 16], 68);
          #pragma unroll
          for (int t = 0; t < ds_frag.num_elements; ++t) ds_frag.x[t] = wmma::__float_to_tf32(ds_frag.x[t]);
          #pragma unroll
          for (int t = 0; t < q_frag.num_elements; ++t) q_frag.x[t] = wmma::__float_to_tf32(q_frag.x[t]);
          wmma::mma_sync(acc_dk, ds_frag, q_frag, acc_dk);
        }
        wmma::store_matrix_sync(&sdV[wm * 16][wn * 16], acc_dv, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(&sdK[wm * 16][wn * 16], acc_dk, 68, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  for (int idx = tid; idx < 32 * 64; idx += 128) {
    int r = idx >> 6;
    int d = idx & 63;
    uint32_t k_row = k_start + r;
    if (k_row < seq_len) {
      dK[(size_t)k_row * d_model + head_offset + d] = sdK[r][d];
      dV[(size_t)k_row * d_model + head_offset + d] = sdV[r][d];
    }
  }
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Backward dQ (d_head == 64, TF32 Tensor Cores, Zero Atomics)
// Block: 128 threads (4 warps), Br=32 queries/block, Bc=16 keys/step
// Static shared memory: 40,192 bytes (< 48 KiB)
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_bwd_dq_tf32_d64(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ dOut,
    const float *__restrict__ lse,
    const float *__restrict__ D,
    float *__restrict__ dQ,
    uint32_t n_heads,
    uint32_t seq_len,
    float scale,
    uint32_t is_causal) {
  const uint32_t q_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t q_start = q_tile * 32;
  if (h >= n_heads || q_start >= seq_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t d_model = n_heads * 64;
  const uint32_t head_offset = h * 64;

  __shared__ float sQ[32][68];
  __shared__ float sdO[32][68];
  __shared__ float sdQ[32][68];
  __shared__ float sK[16][68];
  __shared__ float sV[16][68];
  __shared__ float sP[32][20];
  __shared__ float sdS[32][20];
  __shared__ float sL[32];
  __shared__ float sD[32];

  for (int idx = tid; idx < 32 * 64; idx += 128) {
    int r = idx >> 6;
    int d = idx & 63;
    uint32_t q_row = q_start + r;
    bool valid = q_row < seq_len;
    sQ[r][d] = valid ? __ldg(&Q[(size_t)q_row * d_model + head_offset + d]) : 0.0f;
    sdO[r][d] = valid ? __ldg(&dOut[(size_t)q_row * d_model + head_offset + d]) : 0.0f;
    sdQ[r][d] = 0.0f;
  }
  if (tid < 32) {
    uint32_t q_row = q_start + tid;
    sL[tid] = (q_row < seq_len) ? __ldg(&lse[(size_t)h * seq_len + q_row]) : -FLT_MAX;
    sD[tid] = (q_row < seq_len) ? __ldg(&D[(size_t)h * seq_len + q_row]) : 0.0f;
  }
  __syncthreads();

  uint32_t max_k_end = is_causal ? min(seq_len, q_start + 32) : seq_len;

  for (uint32_t k_start = 0; k_start < max_k_end; k_start += 16) {
    for (int idx = tid; idx < 16 * 64; idx += 128) {
      int r = idx >> 6;
      int d = idx & 63;
      uint32_t k_row = k_start + r;
      bool valid = k_row < seq_len;
      sK[r][d] = valid ? __ldg(&K[(size_t)k_row * d_model + head_offset + d]) : 0.0f;
      sV[r][d] = valid ? __ldg(&V[(size_t)k_row * d_model + head_offset + d]) : 0.0f;
    }
    __syncthreads();

    // Warps 0,1 compute S[32, 16] = Q @ K^T -> sP; Warps 2,3 compute dP[32, 16] = dO @ V^T -> sdS
    {
      int wm = warp_id & 1;
      bool is_dp = (warp_id >= 2);
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
      wmma::fill_fragment(acc, 0.0f);
      #pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b_frag;
        if (!is_dp) {
          wmma::load_matrix_sync(a_frag, &sQ[wm * 16][kt * 8], 68);
          wmma::load_matrix_sync(b_frag, &sK[0][kt * 8], 68);
        } else {
          wmma::load_matrix_sync(a_frag, &sdO[wm * 16][kt * 8], 68);
          wmma::load_matrix_sync(b_frag, &sV[0][kt * 8], 68);
        }
        #pragma unroll
        for (int t = 0; t < a_frag.num_elements; ++t) {
          a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
        }
        #pragma unroll
        for (int t = 0; t < b_frag.num_elements; ++t) {
          b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
        }
        wmma::mma_sync(acc, a_frag, b_frag, acc);
      }
      if (!is_dp) {
        wmma::store_matrix_sync(&sP[wm * 16][0], acc, 20, wmma::mem_row_major);
      } else {
        wmma::store_matrix_sync(&sdS[wm * 16][0], acc, 20, wmma::mem_row_major);
      }
    }
    __syncthreads();

    if (lane < 16) {
      #pragma unroll
      for (int rl = 0; rl < 8; ++rl) {
        int r = warp_id * 8 + rl;
        uint32_t q_row = q_start + r;
        uint32_t k_col = k_start + lane;
        float l_val = sL[r];
        bool masked = (q_row >= seq_len) || (k_col >= seq_len) || (is_causal && k_col > q_row) || (l_val == -FLT_MAX);
        float p = masked ? 0.0f : __expf(sP[r][lane] * scale - l_val);
        float dp = masked ? 0.0f : sdS[r][lane];
        sdS[r][lane] = p * (dp - sD[r]) * scale;
      }
    }
    __syncthreads();

    // sdQ[32, 64] += sdS[32, 16] @ sK[16, 64]
    {
      int wm = warp_id >> 1;
      int wn_base = (warp_id & 1) * 2;
      #pragma unroll
      for (int wni = 0; wni < 2; ++wni) {
        int wn = wn_base + wni;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::load_matrix_sync(acc, &sdQ[wm * 16][wn * 16], 68, wmma::mem_row_major);
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
          wmma::load_matrix_sync(a_frag, &sdS[wm * 16][kt * 8], 20);
          wmma::load_matrix_sync(b_frag, &sK[kt * 8][wn * 16], 68);
          #pragma unroll
          for (int t = 0; t < a_frag.num_elements; ++t) {
            a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
          }
          #pragma unroll
          for (int t = 0; t < b_frag.num_elements; ++t) {
            b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
          }
          wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(&sdQ[wm * 16][wn * 16], acc, 68, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  for (int idx = tid; idx < 32 * 64; idx += 128) {
    int r = idx >> 6;
    int d = idx & 63;
    uint32_t q_row = q_start + r;
    if (q_row < seq_len) {
      dQ[(size_t)q_row * d_model + head_offset + d] = sdQ[r][d];
    }
  }
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Backward dK/dV (d_head == 64, BF16 PTX m16n8k16)
// Br=64, Bc=64, D=64, 128 threads (4 warps x 16 KV rows).
// Static shared memory: 37,376 bytes (< 48 KiB)
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_bwd_dkdv_bf16_d64(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ dOut,
    const float *__restrict__ lse,
    const float *__restrict__ D,
    float *__restrict__ dK,
    float *__restrict__ dV,
    uint32_t n_heads,
    uint32_t seq_len,
    float scale,
    uint32_t is_causal) {
  const uint32_t kv_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t kv_start = kv_tile * 64;
  if (h >= n_heads || kv_start >= seq_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3;
  const uint32_t d_model = n_heads * 64;
  const uint32_t head_offset = h * 64;

  __shared__ __nv_bfloat16 sQ[64][72];
  __shared__ __nv_bfloat16 sdO[64][72];
  __shared__ __nv_bfloat16 sQt[64][72];
  __shared__ __nv_bfloat16 sdOt[64][72];
  __shared__ float sLSE[64];
  __shared__ float sD[64];

  const uint32_t kv_base = kv_start + warp_id * 16;
  const uint32_t g_kv0 = kv_base + gid;
  const uint32_t g_kv1 = kv_base + gid + 8;

  // Load K_j and V_j tiles [16, 64] per warp into registers ONCE
  uint32_t k_reg[4][4];
  uint32_t v_reg[4][4];
  #pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    uint32_t col0 = kc * 16 + tid4 * 2;
    uint32_t col1 = col0 + 8;
    if (g_kv0 < seq_len) {
      size_t off0 = (size_t)g_kv0 * d_model + head_offset;
      k_reg[kc][0] = pack_bf16_pair(__ldg(&K[off0 + col0]), __ldg(&K[off0 + col0 + 1]));
      k_reg[kc][2] = pack_bf16_pair(__ldg(&K[off0 + col1]), __ldg(&K[off0 + col1 + 1]));
      v_reg[kc][0] = pack_bf16_pair(__ldg(&V[off0 + col0]), __ldg(&V[off0 + col0 + 1]));
      v_reg[kc][2] = pack_bf16_pair(__ldg(&V[off0 + col1]), __ldg(&V[off0 + col1 + 1]));
    } else {
      k_reg[kc][0] = 0; k_reg[kc][2] = 0;
      v_reg[kc][0] = 0; v_reg[kc][2] = 0;
    }
    if (g_kv1 < seq_len) {
      size_t off1 = (size_t)g_kv1 * d_model + head_offset;
      k_reg[kc][1] = pack_bf16_pair(__ldg(&K[off1 + col0]), __ldg(&K[off1 + col0 + 1]));
      k_reg[kc][3] = pack_bf16_pair(__ldg(&K[off1 + col1]), __ldg(&K[off1 + col1 + 1]));
      v_reg[kc][1] = pack_bf16_pair(__ldg(&V[off1 + col0]), __ldg(&V[off1 + col0 + 1]));
      v_reg[kc][3] = pack_bf16_pair(__ldg(&V[off1 + col1]), __ldg(&V[off1 + col1 + 1]));
    } else {
      k_reg[kc][1] = 0; k_reg[kc][3] = 0;
      v_reg[kc][1] = 0; v_reg[kc][3] = 0;
    }
  }

  float dk_reg[8][4];
  float dv_reg[8][4];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    dk_reg[nb][0] = 0.0f; dk_reg[nb][1] = 0.0f; dk_reg[nb][2] = 0.0f; dk_reg[nb][3] = 0.0f;
    dv_reg[nb][0] = 0.0f; dv_reg[nb][1] = 0.0f; dv_reg[nb][2] = 0.0f; dv_reg[nb][3] = 0.0f;
  }

  const uint32_t q_begin = is_causal ? kv_start : 0;

  for (uint32_t q_start = q_begin; q_start < seq_len; q_start += 64) {
    // Cooperative load of Q -> sQ, sQt and dOut -> sdO, sdOt
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      int flat4 = tid + it * 128;
      int row = flat4 >> 4;
      int d4 = (flat4 & 15) * 4;
      uint32_t g_q = q_start + row;
      if (g_q < seq_len) {
        size_t base = (size_t)g_q * d_model + head_offset + d4;
        float4 q4  = __ldg(reinterpret_cast<const float4 *>(&Q[base]));
        float4 do4 = __ldg(reinterpret_cast<const float4 *>(&dOut[base]));
        *reinterpret_cast<uint32_t *>(&sQ[row][d4])      = pack_bf16_pair(q4.x, q4.y);
        *reinterpret_cast<uint32_t *>(&sQ[row][d4 + 2])  = pack_bf16_pair(q4.z, q4.w);
        *reinterpret_cast<uint32_t *>(&sdO[row][d4])     = pack_bf16_pair(do4.x, do4.y);
        *reinterpret_cast<uint32_t *>(&sdO[row][d4 + 2]) = pack_bf16_pair(do4.z, do4.w);
        sQt[d4 + 0][row] = __float2bfloat16_rn(q4.x);
        sQt[d4 + 1][row] = __float2bfloat16_rn(q4.y);
        sQt[d4 + 2][row] = __float2bfloat16_rn(q4.z);
        sQt[d4 + 3][row] = __float2bfloat16_rn(q4.w);
        sdOt[d4 + 0][row] = __float2bfloat16_rn(do4.x);
        sdOt[d4 + 1][row] = __float2bfloat16_rn(do4.y);
        sdOt[d4 + 2][row] = __float2bfloat16_rn(do4.z);
        sdOt[d4 + 3][row] = __float2bfloat16_rn(do4.w);
      } else {
        *reinterpret_cast<uint32_t *>(&sQ[row][d4])      = 0;
        *reinterpret_cast<uint32_t *>(&sQ[row][d4 + 2])  = 0;
        *reinterpret_cast<uint32_t *>(&sdO[row][d4])     = 0;
        *reinterpret_cast<uint32_t *>(&sdO[row][d4 + 2]) = 0;
        sQt[d4 + 0][row] = __float2bfloat16_rn(0.0f);
        sQt[d4 + 1][row] = __float2bfloat16_rn(0.0f);
        sQt[d4 + 2][row] = __float2bfloat16_rn(0.0f);
        sQt[d4 + 3][row] = __float2bfloat16_rn(0.0f);
        sdOt[d4 + 0][row] = __float2bfloat16_rn(0.0f);
        sdOt[d4 + 1][row] = __float2bfloat16_rn(0.0f);
        sdOt[d4 + 2][row] = __float2bfloat16_rn(0.0f);
        sdOt[d4 + 3][row] = __float2bfloat16_rn(0.0f);
      }
    }
    if (tid < 64) {
      uint32_t g_q = q_start + tid;
      sLSE[tid] = (g_q < seq_len) ? __ldg(&lse[(size_t)h * seq_len + g_q]) : -1e30f;
      sD[tid]   = (g_q < seq_len) ? __ldg(&D[(size_t)h * seq_len + g_q])   : 0.0f;
    }
    __syncthreads();

    // S^T = K_j @ Q_i^T -> st_reg[8][4], dP^T = V_j @ dO_i^T -> dpt_reg[8][4]
    float st_reg[8][4];
    float dpt_reg[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      float acc_s0 = 0.0f, acc_s1 = 0.0f, acc_s2 = 0.0f, acc_s3 = 0.0f;
      float acc_p0 = 0.0f, acc_p1 = 0.0f, acc_p2 = 0.0f, acc_p3 = 0.0f;
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t bq0  = *reinterpret_cast<const uint32_t *>(&sQ[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bq1  = *reinterpret_cast<const uint32_t *>(&sQ[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            acc_s0, acc_s1, acc_s2, acc_s3,
            k_reg[kc][0], k_reg[kc][1], k_reg[kc][2], k_reg[kc][3],
            bq0, bq1,
            acc_s0, acc_s1, acc_s2, acc_s3);

        uint32_t bdo0 = *reinterpret_cast<const uint32_t *>(&sdO[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bdo1 = *reinterpret_cast<const uint32_t *>(&sdO[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            acc_p0, acc_p1, acc_p2, acc_p3,
            v_reg[kc][0], v_reg[kc][1], v_reg[kc][2], v_reg[kc][3],
            bdo0, bdo1,
            acc_p0, acc_p1, acc_p2, acc_p3);
      }
      st_reg[nb][0]  = acc_s0; st_reg[nb][1]  = acc_s1; st_reg[nb][2]  = acc_s2; st_reg[nb][3]  = acc_s3;
      dpt_reg[nb][0] = acc_p0; dpt_reg[nb][1] = acc_p1; dpt_reg[nb][2] = acc_p2; dpt_reg[nb][3] = acc_p3;
    }

    // Compute P^T and dS^T in registers
    float pt_f[8][4];
    float dst_f[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      uint32_t ql0 = nb * 8 + tid4 * 2;
      uint32_t ql1 = ql0 + 1;
      uint32_t g_q0 = q_start + ql0;
      uint32_t g_q1 = q_start + ql1;
      float lse0 = sLSE[ql0];
      float lse1 = sLSE[ql1];
      float d0_q = sD[ql0];
      float d1_q = sD[ql1];

      bool v00 = (g_kv0 < seq_len) && (g_q0 < seq_len) && (!is_causal || g_kv0 <= g_q0) && (lse0 > -1e29f);
      bool v01 = (g_kv0 < seq_len) && (g_q1 < seq_len) && (!is_causal || g_kv0 <= g_q1) && (lse1 > -1e29f);
      bool v10 = (g_kv1 < seq_len) && (g_q0 < seq_len) && (!is_causal || g_kv1 <= g_q0) && (lse0 > -1e29f);
      bool v11 = (g_kv1 < seq_len) && (g_q1 < seq_len) && (!is_causal || g_kv1 <= g_q1) && (lse1 > -1e29f);

      float p00 = v00 ? __expf(st_reg[nb][0] * scale - lse0) : 0.0f;
      float p01 = v01 ? __expf(st_reg[nb][1] * scale - lse1) : 0.0f;
      float p10 = v10 ? __expf(st_reg[nb][2] * scale - lse0) : 0.0f;
      float p11 = v11 ? __expf(st_reg[nb][3] * scale - lse1) : 0.0f;

      pt_f[nb][0] = p00;
      pt_f[nb][1] = p01;
      pt_f[nb][2] = p10;
      pt_f[nb][3] = p11;

      dst_f[nb][0] = v00 ? (p00 * (dpt_reg[nb][0] - d0_q) * scale) : 0.0f;
      dst_f[nb][1] = v01 ? (p01 * (dpt_reg[nb][1] - d1_q) * scale) : 0.0f;
      dst_f[nb][2] = v10 ? (p10 * (dpt_reg[nb][2] - d0_q) * scale) : 0.0f;
      dst_f[nb][3] = v11 ? (p11 * (dpt_reg[nb][3] - d1_q) * scale) : 0.0f;
    }

    uint32_t pt_reg[4][4];
    uint32_t dst_reg[4][4];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      pt_reg[kc][0]  = pack_bf16_pair(pt_f[2 * kc][0],     pt_f[2 * kc][1]);
      pt_reg[kc][1]  = pack_bf16_pair(pt_f[2 * kc][2],     pt_f[2 * kc][3]);
      pt_reg[kc][2]  = pack_bf16_pair(pt_f[2 * kc + 1][0], pt_f[2 * kc + 1][1]);
      pt_reg[kc][3]  = pack_bf16_pair(pt_f[2 * kc + 1][2], pt_f[2 * kc + 1][3]);

      dst_reg[kc][0] = pack_bf16_pair(dst_f[2 * kc][0],     dst_f[2 * kc][1]);
      dst_reg[kc][1] = pack_bf16_pair(dst_f[2 * kc][2],     dst_f[2 * kc][3]);
      dst_reg[kc][2] = pack_bf16_pair(dst_f[2 * kc + 1][0], dst_f[2 * kc + 1][1]);
      dst_reg[kc][3] = pack_bf16_pair(dst_f[2 * kc + 1][2], dst_f[2 * kc + 1][3]);
    }

    // dV_j += P^T @ dO_i and dK_j += dS^T @ Q_i
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t bdo0 = *reinterpret_cast<const uint32_t *>(&sdOt[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bdo1 = *reinterpret_cast<const uint32_t *>(&sdOt[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            dv_reg[nb][0], dv_reg[nb][1], dv_reg[nb][2], dv_reg[nb][3],
            pt_reg[kc][0], pt_reg[kc][1], pt_reg[kc][2], pt_reg[kc][3],
            bdo0, bdo1,
            dv_reg[nb][0], dv_reg[nb][1], dv_reg[nb][2], dv_reg[nb][3]);

        uint32_t bq0  = *reinterpret_cast<const uint32_t *>(&sQt[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bq1  = *reinterpret_cast<const uint32_t *>(&sQt[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            dk_reg[nb][0], dk_reg[nb][1], dk_reg[nb][2], dk_reg[nb][3],
            dst_reg[kc][0], dst_reg[kc][1], dst_reg[kc][2], dst_reg[kc][3],
            bq0, bq1,
            dk_reg[nb][0], dk_reg[nb][1], dk_reg[nb][2], dk_reg[nb][3]);
      }
    }
    __syncthreads();
  }

  if (g_kv0 < seq_len) {
    size_t off0 = (size_t)g_kv0 * d_model + head_offset;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      *reinterpret_cast<float2 *>(&dK[off0 + nb * 8 + tid4 * 2]) = make_float2(dk_reg[nb][0], dk_reg[nb][1]);
      *reinterpret_cast<float2 *>(&dV[off0 + nb * 8 + tid4 * 2]) = make_float2(dv_reg[nb][0], dv_reg[nb][1]);
    }
  }
  if (g_kv1 < seq_len) {
    size_t off1 = (size_t)g_kv1 * d_model + head_offset;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      *reinterpret_cast<float2 *>(&dK[off1 + nb * 8 + tid4 * 2]) = make_float2(dk_reg[nb][2], dk_reg[nb][3]);
      *reinterpret_cast<float2 *>(&dV[off1 + nb * 8 + tid4 * 2]) = make_float2(dv_reg[nb][2], dv_reg[nb][3]);
    }
  }
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Backward dQ (d_head == 64, BF16 PTX m16n8k16)
// Br=64, Bc=64, D=64, 128 threads (4 warps x 16 Q rows).
// Static shared memory: 27,648 bytes (< 48 KiB)
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_bwd_dq_bf16_d64(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ dOut,
    const float *__restrict__ lse,
    const float *__restrict__ D,
    float *__restrict__ dQ,
    uint32_t n_heads,
    uint32_t seq_len,
    float scale,
    uint32_t is_causal) {
  const uint32_t q_tile = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t q_start = q_tile * 64;
  if (h >= n_heads || q_start >= seq_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3;
  const uint32_t d_model = n_heads * 64;
  const uint32_t head_offset = h * 64;

  __shared__ __nv_bfloat16 sK[64][72];
  __shared__ __nv_bfloat16 sV[64][72];
  __shared__ __nv_bfloat16 sKt[64][72];

  const uint32_t row_base = q_start + warp_id * 16;
  const uint32_t g_r0 = row_base + gid;
  const uint32_t g_r1 = row_base + gid + 8;

  // Load Q_i and dO_i [16, 64] per warp into registers ONCE
  uint32_t q_reg[4][4];
  uint32_t do_reg[4][4];
  #pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    uint32_t col0 = kc * 16 + tid4 * 2;
    uint32_t col1 = col0 + 8;
    if (g_r0 < seq_len) {
      size_t off0 = (size_t)g_r0 * d_model + head_offset;
      q_reg[kc][0]  = pack_bf16_pair(__ldg(&Q[off0 + col0]),    __ldg(&Q[off0 + col0 + 1]));
      q_reg[kc][2]  = pack_bf16_pair(__ldg(&Q[off0 + col1]),    __ldg(&Q[off0 + col1 + 1]));
      do_reg[kc][0] = pack_bf16_pair(__ldg(&dOut[off0 + col0]), __ldg(&dOut[off0 + col0 + 1]));
      do_reg[kc][2] = pack_bf16_pair(__ldg(&dOut[off0 + col1]), __ldg(&dOut[off0 + col1 + 1]));
    } else {
      q_reg[kc][0] = 0;  q_reg[kc][2] = 0;
      do_reg[kc][0] = 0; do_reg[kc][2] = 0;
    }
    if (g_r1 < seq_len) {
      size_t off1 = (size_t)g_r1 * d_model + head_offset;
      q_reg[kc][1]  = pack_bf16_pair(__ldg(&Q[off1 + col0]),    __ldg(&Q[off1 + col0 + 1]));
      q_reg[kc][3]  = pack_bf16_pair(__ldg(&Q[off1 + col1]),    __ldg(&Q[off1 + col1 + 1]));
      do_reg[kc][1] = pack_bf16_pair(__ldg(&dOut[off1 + col0]), __ldg(&dOut[off1 + col0 + 1]));
      do_reg[kc][3] = pack_bf16_pair(__ldg(&dOut[off1 + col1]), __ldg(&dOut[off1 + col1 + 1]));
    } else {
      q_reg[kc][1] = 0;  q_reg[kc][3] = 0;
      do_reg[kc][1] = 0; do_reg[kc][3] = 0;
    }
  }

  float lse0   = (g_r0 < seq_len) ? __ldg(&lse[(size_t)h * seq_len + g_r0]) : -1e30f;
  float lse1   = (g_r1 < seq_len) ? __ldg(&lse[(size_t)h * seq_len + g_r1]) : -1e30f;
  float d0_val = (g_r0 < seq_len) ? __ldg(&D[(size_t)h * seq_len + g_r0])   : 0.0f;
  float d1_val = (g_r1 < seq_len) ? __ldg(&D[(size_t)h * seq_len + g_r1])   : 0.0f;

  float dq_reg[8][4];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    dq_reg[nb][0] = 0.0f; dq_reg[nb][1] = 0.0f; dq_reg[nb][2] = 0.0f; dq_reg[nb][3] = 0.0f;
  }

  const uint32_t kv_limit = is_causal ? min(seq_len - 1, q_start + 63) : (seq_len - 1);

  for (uint32_t kv_start = 0; kv_start <= kv_limit; kv_start += 64) {
    // Cooperative load of K -> sK, sKt and V -> sV
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      int flat4 = tid + it * 128;
      int row = flat4 >> 4;
      int d4 = (flat4 & 15) * 4;
      uint32_t g_kv = kv_start + row;
      if (g_kv < seq_len) {
        size_t base = (size_t)g_kv * d_model + head_offset + d4;
        float4 k4 = __ldg(reinterpret_cast<const float4 *>(&K[base]));
        float4 v4 = __ldg(reinterpret_cast<const float4 *>(&V[base]));
        *reinterpret_cast<uint32_t *>(&sK[row][d4])     = pack_bf16_pair(k4.x, k4.y);
        *reinterpret_cast<uint32_t *>(&sK[row][d4 + 2]) = pack_bf16_pair(k4.z, k4.w);
        *reinterpret_cast<uint32_t *>(&sV[row][d4])     = pack_bf16_pair(v4.x, v4.y);
        *reinterpret_cast<uint32_t *>(&sV[row][d4 + 2]) = pack_bf16_pair(v4.z, v4.w);
        sKt[d4 + 0][row] = __float2bfloat16_rn(k4.x);
        sKt[d4 + 1][row] = __float2bfloat16_rn(k4.y);
        sKt[d4 + 2][row] = __float2bfloat16_rn(k4.z);
        sKt[d4 + 3][row] = __float2bfloat16_rn(k4.w);
      } else {
        *reinterpret_cast<uint32_t *>(&sK[row][d4])     = 0;
        *reinterpret_cast<uint32_t *>(&sK[row][d4 + 2]) = 0;
        *reinterpret_cast<uint32_t *>(&sV[row][d4])     = 0;
        *reinterpret_cast<uint32_t *>(&sV[row][d4 + 2]) = 0;
        sKt[d4 + 0][row] = __float2bfloat16_rn(0.0f);
        sKt[d4 + 1][row] = __float2bfloat16_rn(0.0f);
        sKt[d4 + 2][row] = __float2bfloat16_rn(0.0f);
        sKt[d4 + 3][row] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    // S = Q_i @ K_j^T -> s_reg[8][4], dP = dO_i @ V_j^T -> dp_reg[8][4]
    float s_reg[8][4];
    float dp_reg[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      float acc_s0 = 0.0f, acc_s1 = 0.0f, acc_s2 = 0.0f, acc_s3 = 0.0f;
      float acc_p0 = 0.0f, acc_p1 = 0.0f, acc_p2 = 0.0f, acc_p3 = 0.0f;
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t bk0 = *reinterpret_cast<const uint32_t *>(&sK[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bk1 = *reinterpret_cast<const uint32_t *>(&sK[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            acc_s0, acc_s1, acc_s2, acc_s3,
            q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3],
            bk0, bk1,
            acc_s0, acc_s1, acc_s2, acc_s3);

        uint32_t bv0 = *reinterpret_cast<const uint32_t *>(&sV[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bv1 = *reinterpret_cast<const uint32_t *>(&sV[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            acc_p0, acc_p1, acc_p2, acc_p3,
            do_reg[kc][0], do_reg[kc][1], do_reg[kc][2], do_reg[kc][3],
            bv0, bv1,
            acc_p0, acc_p1, acc_p2, acc_p3);
      }
      s_reg[nb][0]  = acc_s0; s_reg[nb][1]  = acc_s1; s_reg[nb][2]  = acc_s2; s_reg[nb][3]  = acc_s3;
      dp_reg[nb][0] = acc_p0; dp_reg[nb][1] = acc_p1; dp_reg[nb][2] = acc_p2; dp_reg[nb][3] = acc_p3;
    }

    // Compute dS in registers
    float ds_f[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      uint32_t c0 = kv_start + nb * 8 + tid4 * 2;
      uint32_t c1 = c0 + 1;
      bool v00 = (g_r0 < seq_len) && (c0 < seq_len) && (!is_causal || c0 <= g_r0) && (lse0 > -1e29f);
      bool v01 = (g_r0 < seq_len) && (c1 < seq_len) && (!is_causal || c1 <= g_r0) && (lse0 > -1e29f);
      bool v10 = (g_r1 < seq_len) && (c0 < seq_len) && (!is_causal || c0 <= g_r1) && (lse1 > -1e29f);
      bool v11 = (g_r1 < seq_len) && (c1 < seq_len) && (!is_causal || c1 <= g_r1) && (lse1 > -1e29f);

      float p00 = v00 ? __expf(s_reg[nb][0] * scale - lse0) : 0.0f;
      float p01 = v01 ? __expf(s_reg[nb][1] * scale - lse0) : 0.0f;
      float p10 = v10 ? __expf(s_reg[nb][2] * scale - lse1) : 0.0f;
      float p11 = v11 ? __expf(s_reg[nb][3] * scale - lse1) : 0.0f;

      ds_f[nb][0] = v00 ? (p00 * (dp_reg[nb][0] - d0_val) * scale) : 0.0f;
      ds_f[nb][1] = v01 ? (p01 * (dp_reg[nb][1] - d0_val) * scale) : 0.0f;
      ds_f[nb][2] = v10 ? (p10 * (dp_reg[nb][2] - d1_val) * scale) : 0.0f;
      ds_f[nb][3] = v11 ? (p11 * (dp_reg[nb][3] - d1_val) * scale) : 0.0f;
    }

    uint32_t ds_reg[4][4];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      ds_reg[kc][0] = pack_bf16_pair(ds_f[2 * kc][0],     ds_f[2 * kc][1]);
      ds_reg[kc][1] = pack_bf16_pair(ds_f[2 * kc][2],     ds_f[2 * kc][3]);
      ds_reg[kc][2] = pack_bf16_pair(ds_f[2 * kc + 1][0], ds_f[2 * kc + 1][1]);
      ds_reg[kc][3] = pack_bf16_pair(ds_f[2 * kc + 1][2], ds_f[2 * kc + 1][3]);
    }

    // dQ_i += dS @ K_j
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t bkt0 = *reinterpret_cast<const uint32_t *>(&sKt[nb * 8 + gid][kc * 16 + tid4 * 2]);
        uint32_t bkt1 = *reinterpret_cast<const uint32_t *>(&sKt[nb * 8 + gid][kc * 16 + tid4 * 2 + 8]);
        mma_m16n8k16_bf16(
            dq_reg[nb][0], dq_reg[nb][1], dq_reg[nb][2], dq_reg[nb][3],
            ds_reg[kc][0], ds_reg[kc][1], ds_reg[kc][2], ds_reg[kc][3],
            bkt0, bkt1,
            dq_reg[nb][0], dq_reg[nb][1], dq_reg[nb][2], dq_reg[nb][3]);
      }
    }
    __syncthreads();
  }

  if (g_r0 < seq_len) {
    size_t off0 = (size_t)g_r0 * d_model + head_offset;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      *reinterpret_cast<float2 *>(&dQ[off0 + nb * 8 + tid4 * 2]) = make_float2(dq_reg[nb][0], dq_reg[nb][1]);
    }
  }
  if (g_r1 < seq_len) {
    size_t off1 = (size_t)g_r1 * d_model + head_offset;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      *reinterpret_cast<float2 *>(&dQ[off1 + nb * 8 + tid4 * 2]) = make_float2(dq_reg[nb][2], dq_reg[nb][3]);
    }
  }
}

// ---------------------------------------------------------------------------
// General d_head != 64 (<= 128) O(S)-memory Zero-Atomic Backward Kernels
// ---------------------------------------------------------------------------
__global__ void kernel_flash_mha_bwd_dkdv_general(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ dOut,
    const float *__restrict__ lse,
    const float *__restrict__ D,
    float *__restrict__ dK,
    float *__restrict__ dV,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t is_causal) {
  uint32_t h = blockIdx.y;
  uint32_t tid_d = threadIdx.x;
  uint32_t k_idx = blockIdx.x * blockDim.y + threadIdx.y;
  if (h >= n_heads || k_idx >= seq_len) return;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *k_ptr = K + (size_t)k_idx * d_model + head_offset;
  const float *v_ptr = V + (size_t)k_idx * d_model + head_offset;

  float k_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dv_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
    k_val[lane] = __ldg(&k_ptr[d]);
    v_val[lane] = __ldg(&v_ptr[d]);
  }

  uint32_t q_begin = is_causal ? k_idx : 0;
  for (uint32_t q_idx = q_begin; q_idx < seq_len; ++q_idx) {
    const float *q_ptr = Q + (size_t)q_idx * d_model + head_offset;
    const float *do_ptr = dOut + (size_t)q_idx * d_model + head_offset;

    float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float do_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float partial_qk = 0.0f;
    float partial_dov = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
      q_val[lane] = __ldg(&q_ptr[d]);
      do_val[lane] = __ldg(&do_ptr[d]);
      partial_qk = fmaf(q_val[lane], k_val[lane], partial_qk);
      partial_dov = fmaf(do_val[lane], v_val[lane], partial_dov);
    }
    float s = warp_allreduce_sum(partial_qk) * scale;
    float dp = warp_allreduce_sum(partial_dov);
    float l_val = __ldg(&lse[(size_t)h * seq_len + q_idx]);
    float d_val = __ldg(&D[(size_t)h * seq_len + q_idx]);
    float p = (l_val == -FLT_MAX) ? 0.0f : __expf(s - l_val);
    float ds = p * (dp - d_val) * scale;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
      dk_acc[lane] = fmaf(ds, q_val[lane], dk_acc[lane]);
      dv_acc[lane] = fmaf(p, do_val[lane], dv_acc[lane]);
    }
  }

  float *dk_ptr = dK + (size_t)k_idx * d_model + head_offset;
  float *dv_ptr = dV + (size_t)k_idx * d_model + head_offset;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
    dk_ptr[d] = dk_acc[lane];
    dv_ptr[d] = dv_acc[lane];
  }
}

__global__ void kernel_flash_mha_bwd_dq_general(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ dOut,
    const float *__restrict__ lse,
    const float *__restrict__ D,
    float *__restrict__ dQ,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t is_causal) {
  uint32_t h = blockIdx.y;
  uint32_t tid_d = threadIdx.x;
  uint32_t q_idx = blockIdx.x * blockDim.y + threadIdx.y;
  if (h >= n_heads || q_idx >= seq_len) return;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *q_ptr = Q + (size_t)q_idx * d_model + head_offset;
  const float *do_ptr = dOut + (size_t)q_idx * d_model + head_offset;

  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float do_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
    do_val[lane] = __ldg(&do_ptr[d]);
  }
  float l_val = __ldg(&lse[(size_t)h * seq_len + q_idx]);
  float d_val = __ldg(&D[(size_t)h * seq_len + q_idx]);
  uint32_t max_k = is_causal ? (q_idx + 1) : seq_len;

  for (uint32_t k_idx = 0; k_idx < max_k; ++k_idx) {
    const float *k_ptr = K + (size_t)k_idx * d_model + head_offset;
    const float *v_ptr = V + (size_t)k_idx * d_model + head_offset;

    float k_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float partial_qk = 0.0f;
    float partial_dov = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
      k_val[lane] = __ldg(&k_ptr[d]);
      partial_qk = fmaf(q_val[lane], k_val[lane], partial_qk);
      partial_dov = fmaf(do_val[lane], __ldg(&v_ptr[d]), partial_dov);
    }
    float s = warp_allreduce_sum(partial_qk) * scale;
    float dp = warp_allreduce_sum(partial_dov);
    float p = (l_val == -FLT_MAX) ? 0.0f : __expf(s - l_val);
    float ds = p * (dp - d_val) * scale;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
      dq_acc[lane] = fmaf(ds, k_val[lane], dq_acc[lane]);
    }
  }

  float *dq_ptr = dQ + (size_t)q_idx * d_model + head_offset;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4; d += 32, ++lane) {
    dq_ptr[d] = dq_acc[lane];
  }
}

extern "C" void launch_flash_mha_backward(
    const float *q,
    const float *k,
    const float *v,
    const float *out,
    const float *d_out,
    const float *lse,
    float *d_buf,
    float *d_q,
    float *d_k,
    float *d_v,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t d_head,
    float scale,
    uint32_t causal,
    uint32_t use_bf16) {
  dim3 block_prep(32, 4);
  dim3 grid_prep((seq_len + 3) / 4, n_heads);
  kernel_flash_mha_bwd_preprocess<<<grid_prep, block_prep>>>(
      out, d_out, d_buf, n_heads, seq_len, d_head);

  if (d_head == 64) {
    if (use_bf16) {
      dim3 grid_tiles((seq_len + 63) / 64, n_heads);
      kernel_flash_mha_bwd_dkdv_bf16_d64<<<grid_tiles, 128>>>(
          q, k, v, d_out, lse, d_buf, d_k, d_v, n_heads, seq_len, scale, causal);
      kernel_flash_mha_bwd_dq_bf16_d64<<<grid_tiles, 128>>>(
          q, k, v, d_out, lse, d_buf, d_q, n_heads, seq_len, scale, causal);
    } else {
      dim3 grid_tiles((seq_len + 31) / 32, n_heads);
      kernel_flash_mha_bwd_dkdv_tf32_d64<<<grid_tiles, 128>>>(
          q, k, v, d_out, lse, d_buf, d_k, d_v, n_heads, seq_len, scale, causal);
      kernel_flash_mha_bwd_dq_tf32_d64<<<grid_tiles, 128>>>(
          q, k, v, d_out, lse, d_buf, d_q, n_heads, seq_len, scale, causal);
    }
  } else {
    dim3 block_gen(32, 4);
    dim3 grid_gen((seq_len + 3) / 4, n_heads);
    kernel_flash_mha_bwd_dkdv_general<<<grid_gen, block_gen>>>(
        q, k, v, d_out, lse, d_buf, d_k, d_v, n_heads, seq_len, d_head, scale, causal);
    kernel_flash_mha_bwd_dq_general<<<grid_gen, block_gen>>>(
        q, k, v, d_out, lse, d_buf, d_q, n_heads, seq_len, d_head, scale, causal);
  }
}

// ---------------------------------------------------------------------------
// Single-Token Autoregressive KV-Cache Decode Attention
//
// In autoregressive decode, the query length is 1 (the single new token).
// The key and value caches contain the full history of cur_seq_len tokens
// (cur_seq_len <= max_seq_len).
//
// Memory Layout:
//   Q:       [1, d_model] contiguous (head h is at Q + h * d_head)
//   K_cache: [max_seq_len, d_model] contiguous (token t, head h is at K_cache +
//   t * d_model + h * d_head) V_cache: [max_seq_len, d_model] contiguous (token
//   t, head h is at V_cache + t * d_model + h * d_head) Out:     [1, d_model]
//   contiguous (head h is at Out + h * d_head)
//
// Grid: (n_heads, 1) — exactly one block (warp) per attention head.
// Block: (32, 1) — 32 threads cooperatively process head dimension d_head.
// ---------------------------------------------------------------------------
__global__ void kernel_fused_mha_decode_kv(
    const float *__restrict__ Q, const float *__restrict__ K_cache,
    const float *__restrict__ V_cache, float *__restrict__ Out,
    uint32_t n_heads, uint32_t cur_seq_len, uint32_t d_head, float scale) {
  uint32_t h = blockIdx.x;
  uint32_t tid_d = threadIdx.x; // [0..31]
  if (h >= n_heads || cur_seq_len == 0)
    return;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *q_ptr = Q + head_offset;

  // Preload Q values into registers once for the entire autoregressive decode
  // step
  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
  }

  // Online softmax state
  float m_i = -FLT_MAX;
  float l_i = 0.0f;

  // Up to 4 register slots per thread for d_head <= 128
  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint32_t t = 0; t < cur_seq_len; ++t) {
    const float *k_ptr = K_cache + (size_t)t * d_model + head_offset;
    const float *v_ptr = V_cache + (size_t)t * d_model + head_offset;

    // Compute Q . K_t across d_head using cached Q
    float partial_dot = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      partial_dot = fmaf(q_val[lane], __ldg(&k_ptr[d]), partial_dot);
    }
    float dot_val = warp_reduce_sum(partial_dot);
    dot_val = __shfl_sync(0xffffffff, dot_val, 0); // broadcast to all 32 lanes
    float score = dot_val * scale;

    // Online softmax update
    float m_prev = m_i;
    float m_new = fmaxf(m_prev, score);
    float alpha = (m_prev == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
    float p = __expf(score - m_new);

    l_i = fmaf(l_i, alpha, p);
    m_i = m_new;

    // Accumulate V_t with hardware FMA
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      o_acc[lane] = fmaf(p, __ldg(&v_ptr[d]), o_acc[lane] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float *out_ptr = Out + head_offset;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    out_ptr[d] = o_acc[lane] * inv_l;
  }
}

extern "C" void launch_fused_mha_decode_kv(const float *q, const float *k_cache,
                                           const float *v_cache, float *out,
                                           uint32_t n_heads,
                                           uint32_t cur_seq_len,
                                           uint32_t d_head, float scale) {
  dim3 block_dim(32, 1);
  dim3 grid_dim(n_heads, 1);
  kernel_fused_mha_decode_kv<<<grid_dim, block_dim>>>(
      q, k_cache, v_cache, out, n_heads, cur_seq_len, d_head, scale);
}

// ---------------------------------------------------------------------------
// Split-K / Chunked Parallel Multi-Head Attention Decode (FlashDecoding)
//
// Solves GPU under-utilization when decoding across long contexts (S >= 1024).
// Instead of launching 1 warp per head, we partition the sequence into chunks
// of size CHUNK_SIZE (e.g. 128), saturating all GPU SMs.
// ---------------------------------------------------------------------------
__global__ void kernel_fused_mha_decode_kv_splitk(
    const float *__restrict__ Q,
    const float *__restrict__ K_cache,
    const float *__restrict__ V_cache,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_o,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t chunk_size) {
  uint32_t h = blockIdx.x;
  uint32_t chunk_idx = blockIdx.y;
  uint32_t tid_d = threadIdx.x; // [0..31]

  if (h >= n_heads) return;

  uint32_t t_start = chunk_idx * chunk_size;
  if (t_start >= cur_seq_len) return;
  uint32_t t_end = (t_start + chunk_size < cur_seq_len) ? (t_start + chunk_size) : cur_seq_len;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *q_ptr = Q + head_offset;

  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint32_t t = t_start; t < t_end; ++t) {
    const float *k_ptr = K_cache + (size_t)t * d_model + head_offset;
    const float *v_ptr = V_cache + (size_t)t * d_model + head_offset;

    float partial_dot = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      partial_dot = fmaf(q_val[lane], __ldg(&k_ptr[d]), partial_dot);
    }
    float dot_val = warp_reduce_sum(partial_dot);
    dot_val = __shfl_sync(0xffffffff, dot_val, 0);
    float score = dot_val * scale;

    float m_prev = m_i;
    float m_new = fmaxf(m_prev, score);
    float alpha = (m_prev == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
    float p = __expf(score - m_new);

    l_i = fmaf(l_i, alpha, p);
    m_i = m_new;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      o_acc[lane] = fmaf(p, __ldg(&v_ptr[d]), o_acc[lane] * alpha);
    }
  }

  uint32_t num_chunks = (cur_seq_len + chunk_size - 1) / chunk_size;
  uint32_t chunk_slot = h * num_chunks + chunk_idx;

  if (tid_d == 0) {
    partial_m[chunk_slot] = m_i;
    partial_l[chunk_slot] = l_i;
  }

  float *out_chunk_ptr = partial_o + (size_t)chunk_slot * d_head;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    out_chunk_ptr[d] = o_acc[lane];
  }
}

// Reduction kernel combining partial Split-K statistics across chunks
__global__ void kernel_fused_mha_decode_kv_reduce(
    const float *__restrict__ partial_m,
    const float *__restrict__ partial_l,
    const float *__restrict__ partial_o,
    float *__restrict__ Out,
    uint32_t n_heads,
    uint32_t num_chunks,
    uint32_t d_head) {
  uint32_t h = blockIdx.x;
  uint32_t tid_d = threadIdx.x;
  if (h >= n_heads) return;

  float m_global = -FLT_MAX;
  for (uint32_t c = 0; c < num_chunks; ++c) {
    float m_c = partial_m[h * num_chunks + c];
    m_global = fmaxf(m_global, m_c);
  }

  float l_global = 0.0f;
  for (uint32_t c = 0; c < num_chunks; ++c) {
    float m_c = partial_m[h * num_chunks + c];
    float l_c = partial_l[h * num_chunks + c];
    if (m_c > -FLT_MAX) {
      l_global += l_c * __expf(m_c - m_global);
    }
  }

  float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t c = 0; c < num_chunks; ++c) {
    float m_c = partial_m[h * num_chunks + c];
    if (m_c <= -FLT_MAX) continue;
    float factor = __expf(m_c - m_global);
    const float *c_ptr = partial_o + (size_t)(h * num_chunks + c) * d_head;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      o_acc[lane] = fmaf(factor, __ldg(&c_ptr[d]), o_acc[lane]);
    }
  }

  float *out_ptr = Out + h * d_head;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    out_ptr[d] = o_acc[lane] * inv_l;
  }
}

extern "C" void launch_fused_mha_decode_kv_splitk(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *partial_m,
    float *partial_l,
    float *partial_o,
    float *out,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t chunk_size) {
  if (cur_seq_len <= chunk_size) {
    launch_fused_mha_decode_kv(q, k_cache, v_cache, out, n_heads, cur_seq_len, d_head, scale);
    return;
  }
  uint32_t num_chunks = (cur_seq_len + chunk_size - 1) / chunk_size;
  dim3 block_dim(32, 1);
  dim3 grid_splitk(n_heads, num_chunks);
  kernel_fused_mha_decode_kv_splitk<<<grid_splitk, block_dim>>>(
      q, k_cache, v_cache, partial_m, partial_l, partial_o,
      n_heads, cur_seq_len, d_head, scale, chunk_size);
  dim3 grid_reduce(n_heads, 1);
  kernel_fused_mha_decode_kv_reduce<<<grid_reduce, block_dim>>>(
      partial_m, partial_l, partial_o, out, n_heads, num_chunks, d_head);
}

// ---------------------------------------------------------------------------
// Paged Attention Multi-Head Attention Decode Kernels
//
// Enables non-contiguous physical block storage for KV caches, eliminating
// memory fragmentation and allowing linear sequence length scaling up to VRAM.
// ---------------------------------------------------------------------------
__global__ void kernel_paged_mha_decode_kv(
    const float *__restrict__ Q,
    const float *__restrict__ K_pool,
    const float *__restrict__ V_pool,
    const int32_t *__restrict__ block_table,
    float *__restrict__ Out,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t page_size) {
  uint32_t h = blockIdx.x;
  uint32_t tid_d = threadIdx.x;
  if (h >= n_heads || cur_seq_len == 0) return;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *q_ptr = Q + head_offset;

  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  size_t page_stride = (size_t)page_size * d_model;

  for (uint32_t t = 0; t < cur_seq_len; ++t) {
    uint32_t logical_page = t / page_size;
    uint32_t page_offset = t % page_size;
    int32_t phys_block = block_table[logical_page];

    size_t block_offset = (size_t)phys_block * page_stride + (size_t)page_offset * d_model + head_offset;
    const float *k_ptr = K_pool + block_offset;
    const float *v_ptr = V_pool + block_offset;

    float partial_dot = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      partial_dot = fmaf(q_val[lane], __ldg(&k_ptr[d]), partial_dot);
    }
    float dot_val = warp_reduce_sum(partial_dot);
    dot_val = __shfl_sync(0xffffffff, dot_val, 0);
    float score = dot_val * scale;

    float m_prev = m_i;
    float m_new = fmaxf(m_prev, score);
    float alpha = (m_prev == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
    float p = __expf(score - m_new);

    l_i = fmaf(l_i, alpha, p);
    m_i = m_new;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      o_acc[lane] = fmaf(p, __ldg(&v_ptr[d]), o_acc[lane] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float *out_ptr = Out + head_offset;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    out_ptr[d] = o_acc[lane] * inv_l;
  }
}

__global__ void kernel_paged_mha_decode_kv_splitk(
    const float *__restrict__ Q,
    const float *__restrict__ K_pool,
    const float *__restrict__ V_pool,
    const int32_t *__restrict__ block_table,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_o,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t page_size,
    uint32_t chunk_size) {
  uint32_t h = blockIdx.x;
  uint32_t chunk_idx = blockIdx.y;
  uint32_t tid_d = threadIdx.x;

  if (h >= n_heads) return;

  uint32_t t_start = chunk_idx * chunk_size;
  if (t_start >= cur_seq_len) return;
  uint32_t t_end = (t_start + chunk_size < cur_seq_len) ? (t_start + chunk_size) : cur_seq_len;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *q_ptr = Q + head_offset;

  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  size_t page_stride = (size_t)page_size * d_model;

  for (uint32_t t = t_start; t < t_end; ++t) {
    uint32_t logical_page = t / page_size;
    uint32_t page_offset = t % page_size;
    int32_t phys_block = block_table[logical_page];

    size_t block_offset = (size_t)phys_block * page_stride + (size_t)page_offset * d_model + head_offset;
    const float *k_ptr = K_pool + block_offset;
    const float *v_ptr = V_pool + block_offset;

    float partial_dot = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      partial_dot = fmaf(q_val[lane], __ldg(&k_ptr[d]), partial_dot);
    }
    float dot_val = warp_reduce_sum(partial_dot);
    dot_val = __shfl_sync(0xffffffff, dot_val, 0);
    float score = dot_val * scale;

    float m_prev = m_i;
    float m_new = fmaxf(m_prev, score);
    float alpha = (m_prev == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
    float p = __expf(score - m_new);

    l_i = fmaf(l_i, alpha, p);
    m_i = m_new;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      o_acc[lane] = fmaf(p, __ldg(&v_ptr[d]), o_acc[lane] * alpha);
    }
  }

  uint32_t num_chunks = (cur_seq_len + chunk_size - 1) / chunk_size;
  uint32_t chunk_slot = h * num_chunks + chunk_idx;

  if (tid_d == 0) {
    partial_m[chunk_slot] = m_i;
    partial_l[chunk_slot] = l_i;
  }

  float *out_chunk_ptr = partial_o + (size_t)chunk_slot * d_head;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    out_chunk_ptr[d] = o_acc[lane];
  }
}

// BF16 Paged Attention Kernel (2x memory compaction)
__global__ void kernel_paged_mha_decode_kv_bf16(
    const float *__restrict__ Q,
    const __nv_bfloat16 *__restrict__ K_pool,
    const __nv_bfloat16 *__restrict__ V_pool,
    const int32_t *__restrict__ block_table,
    float *__restrict__ Out,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t page_size) {
  uint32_t h = blockIdx.x;
  uint32_t tid_d = threadIdx.x;
  if (h >= n_heads || cur_seq_len == 0) return;

  uint32_t d_model = n_heads * d_head;
  uint32_t head_offset = h * d_head;
  const float *q_ptr = Q + head_offset;

  float q_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    q_val[lane] = __ldg(&q_ptr[d]);
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  size_t page_stride = (size_t)page_size * d_model;

  for (uint32_t t = 0; t < cur_seq_len; ++t) {
    uint32_t logical_page = t / page_size;
    uint32_t page_offset = t % page_size;
    int32_t phys_block = block_table[logical_page];

    size_t block_offset = (size_t)phys_block * page_stride + (size_t)page_offset * d_model + head_offset;
    const __nv_bfloat16 *k_ptr = K_pool + block_offset;
    const __nv_bfloat16 *v_ptr = V_pool + block_offset;

    float partial_dot = 0.0f;
    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      float k_f = __bfloat162float(__ldg(&k_ptr[d]));
      partial_dot = fmaf(q_val[lane], k_f, partial_dot);
    }
    float dot_val = warp_reduce_sum(partial_dot);
    dot_val = __shfl_sync(0xffffffff, dot_val, 0);
    float score = dot_val * scale;

    float m_prev = m_i;
    float m_new = fmaxf(m_prev, score);
    float alpha = (m_prev == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
    float p = __expf(score - m_new);

    l_i = fmaf(l_i, alpha, p);
    m_i = m_new;

    for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
         d += blockDim.x, ++lane) {
      float v_f = __bfloat162float(__ldg(&v_ptr[d]));
      o_acc[lane] = fmaf(p, v_f, o_acc[lane] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float *out_ptr = Out + head_offset;
  for (uint32_t d = tid_d, lane = 0; d < d_head && lane < 4;
       d += blockDim.x, ++lane) {
    out_ptr[d] = o_acc[lane] * inv_l;
  }
}

extern "C" void launch_paged_mha_decode_kv(
    const float *q,
    const float *k_pool,
    const float *v_pool,
    const int32_t *block_table,
    float *out,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t page_size) {
  dim3 block_dim(32, 1);
  dim3 grid_dim(n_heads, 1);
  kernel_paged_mha_decode_kv<<<grid_dim, block_dim>>>(
      q, k_pool, v_pool, block_table, out, n_heads, cur_seq_len, d_head, scale, page_size);
}

extern "C" void launch_paged_mha_decode_kv_splitk(
    const float *q,
    const float *k_pool,
    const float *v_pool,
    const int32_t *block_table,
    float *partial_m,
    float *partial_l,
    float *partial_o,
    float *out,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t page_size,
    uint32_t chunk_size) {
  if (cur_seq_len <= chunk_size) {
    launch_paged_mha_decode_kv(q, k_pool, v_pool, block_table, out, n_heads, cur_seq_len, d_head, scale, page_size);
    return;
  }
  uint32_t num_chunks = (cur_seq_len + chunk_size - 1) / chunk_size;
  dim3 block_dim(32, 1);
  dim3 grid_splitk(n_heads, num_chunks);
  kernel_paged_mha_decode_kv_splitk<<<grid_splitk, block_dim>>>(
      q, k_pool, v_pool, block_table, partial_m, partial_l, partial_o,
      n_heads, cur_seq_len, d_head, scale, page_size, chunk_size);
  dim3 grid_reduce(n_heads, 1);
  kernel_fused_mha_decode_kv_reduce<<<grid_reduce, block_dim>>>(
      partial_m, partial_l, partial_o, out, n_heads, num_chunks, d_head);
}

extern "C" void launch_paged_mha_decode_kv_bf16(
    const float *q,
    const __nv_bfloat16 *k_pool,
    const __nv_bfloat16 *v_pool,
    const int32_t *block_table,
    float *out,
    uint32_t n_heads,
    uint32_t cur_seq_len,
    uint32_t d_head,
    float scale,
    uint32_t page_size) {
  dim3 block_dim(32, 1);
  dim3 grid_dim(n_heads, 1);
  kernel_paged_mha_decode_kv_bf16<<<grid_dim, block_dim>>>(
      q, k_pool, v_pool, block_table, out, n_heads, cur_seq_len, d_head, scale, page_size);
}

// ---------------------------------------------------------------------------
// Position Embedding Interpolation Kernel (Context Extrapolation)
//
// Dynamically interpolates trained position embeddings to arbitrarily long sequences
// using linear position interpolation (Chen et al.).
// ---------------------------------------------------------------------------
__global__ void kernel_pos_embed_interpolate(
    const float *__restrict__ pos_table,
    float *__restrict__ out,
    uint32_t pos,
    uint32_t trained_ctx_len,
    uint32_t max_ctx_len,
    uint32_t d_model) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= d_model) return;

  if (pos < trained_ctx_len && max_ctx_len <= trained_ctx_len) {
    out[idx] = pos_table[pos * d_model + idx];
  } else {
    float scale = (float)(trained_ctx_len - 1) / (float)(max_ctx_len - 1);
    float p_scaled = (float)pos * scale;
    uint32_t p0 = (uint32_t)p_scaled;
    uint32_t p1 = (p0 + 1 < trained_ctx_len) ? (p0 + 1) : (trained_ctx_len - 1);
    float alpha = p_scaled - (float)p0;

    float v0 = pos_table[p0 * d_model + idx];
    float v1 = pos_table[p1 * d_model + idx];
    out[idx] = (1.0f - alpha) * v0 + alpha * v1;
  }
}

extern "C" void launch_pos_embed_interpolate(
    const float *pos_table,
    float *out,
    uint32_t pos,
    uint32_t trained_ctx_len,
    uint32_t max_ctx_len,
    uint32_t d_model) {
  uint32_t threads = 256;
  uint32_t blocks = (d_model + threads - 1) / threads;
  kernel_pos_embed_interpolate<<<blocks, threads>>>(
      pos_table, out, pos, trained_ctx_len, max_ctx_len, d_model);
}

// ---------------------------------------------------------------------------
// Rotary Position Embeddings (RoPE) Kernel
// ---------------------------------------------------------------------------
__global__ void kernel_apply_rope(
    float *__restrict__ qk,
    uint32_t pos,
    uint32_t n_heads,
    uint32_t d_head,
    float base_freq) {
  uint32_t h = blockIdx.x;
  uint32_t pair_idx = threadIdx.x;
  if (h >= n_heads || pair_idx >= d_head / 2) return;

  float theta = powf(base_freq, -2.0f * (float)pair_idx / (float)d_head);
  float angle = (float)pos * theta;
  float cos_val = cosf(angle);
  float sin_val = sinf(angle);

  uint32_t idx0 = h * d_head + 2 * pair_idx;
  uint32_t idx1 = idx0 + 1;

  float x0 = qk[idx0];
  float x1 = qk[idx1];

  qk[idx0] = x0 * cos_val - x1 * sin_val;
  qk[idx1] = x0 * sin_val + x1 * cos_val;
}

extern "C" void launch_apply_rope(
    float *qk,
    uint32_t pos,
    uint32_t n_heads,
    uint32_t d_head,
    float base_freq) {
  dim3 grid(n_heads, 1);
  dim3 block(d_head / 2, 1);
  kernel_apply_rope<<<grid, block>>>(qk, pos, n_heads, d_head, base_freq);
}

// ---------------------------------------------------------------------------
// Paged KV Pool Copy Row Kernels
// ---------------------------------------------------------------------------
__global__ void kernel_paged_copy_row(
    const float *__restrict__ src,
    float *__restrict__ pool,
    int32_t phys_block,
    uint32_t page_offset,
    uint32_t page_size,
    uint32_t d_model) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < d_model) {
    size_t dst_offset = ((size_t)phys_block * page_size + page_offset) * d_model + idx;
    pool[dst_offset] = src[idx];
  }
}

extern "C" void launch_paged_copy_row(
    const float *src,
    float *pool,
    int32_t phys_block,
    uint32_t page_offset,
    uint32_t page_size,
    uint32_t d_model) {
  uint32_t threads = 256;
  uint32_t blocks = (d_model + threads - 1) / threads;
  kernel_paged_copy_row<<<blocks, threads>>>(
      src, pool, phys_block, page_offset, page_size, d_model);
}

__global__ void kernel_paged_copy_row_f32_to_bf16(
    const float *__restrict__ src,
    __nv_bfloat16 *__restrict__ pool,
    int32_t phys_block,
    uint32_t page_offset,
    uint32_t page_size,
    uint32_t d_model) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < d_model) {
    size_t dst_offset = ((size_t)phys_block * page_size + page_offset) * d_model + idx;
    pool[dst_offset] = __float2bfloat16_rn(src[idx]);
  }
}

extern "C" void launch_paged_copy_row_f32_to_bf16(
    const float *src,
    __nv_bfloat16 *pool,
    int32_t phys_block,
    uint32_t page_offset,
    uint32_t page_size,
    uint32_t d_model) {
  uint32_t threads = 256;
  uint32_t blocks = (d_model + threads - 1) / threads;
  kernel_paged_copy_row_f32_to_bf16<<<blocks, threads>>>(
      src, pool, phys_block, page_offset, page_size, d_model);
}

