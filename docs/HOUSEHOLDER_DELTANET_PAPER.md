# Signed Householder-Gated DeltaNet: Systems & Exact-Adjoint CUDA Kernels

**Abstract.** We present Dark Forest's systems and CUDA implementation of **Signed Householder-Gated DeltaNet** — building directly on prior theoretical and architectural formulations by Grazzi et al. (ICLR 2025), Yang et al. (ICLR 2025), and Siems et al. (2025) — combining per-token retention $\alpha_t \in (0, 1)$ and signed Householder write/reflection rates $\beta_t \in (0, 2)$ with two custom CUDA primitives: (1) an **$O(1)$-SMEM chunk-checkpointed reverse-mode adjoint kernel (`gated_delta_scan.cu`)** and (2) a **cuBLAS chunkwise WY Tensor-Core kernel (`gated_delta_wy.cu`)**. On running binary parity trained strictly on $T \le 16$ bits (with identical initial bit-0 and bit-1 gates), the model learns `beta = (0.037, 1.906)` and reaches **`100.00%` accuracy at `T = 16, 32, 64` (`4×`) and `85.55%` at `T = 128` (`8×`)** (error drifts exponentially with $T$ because learned gates are approximate rather than exact `1.0` / `2.0`), while positive-eigenvalue DeltaNet ($\beta \le 1$) remains at chance (`50.39%–50.98%`). Across in-VRAM benchmarks on an NVIDIA RTX 5070 Laptop GPU (8 GB VRAM, PyTorch 2.11+cu128, `BH=32, D=64, C=64`), Dark Forest's Chunkwise WY kernel matches PyTorch autograd to **`2.38e-7 – 1.19e-6`** (sequential adjoint) and runs **`3.1×–19.8×` faster than vectorized PyTorch Chunkwise WY (FP32)**, crossing over PyTorch BF16 SDPA between `T = 4,096` and `T = 8,192` (**`2.87×` faster than BF16 SDPA at `T = 16,384`**).

---

## 1. Related Work & Prior Art

The mathematical formulation implemented here is **not claimed as novel theory**; it builds directly on published literature:
1. **Negative eigenvalues / $\beta_t \in [0, 2]$ in linear RNNs:** R. Grazzi, J. Siems, A. Zela, J. K. H. Franke, F. Hutter, and M. Pontil, *"Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues"*, ICLR (2025).
2. **Gated Delta rule & chunkwise parallel algorithm:** S. Yang, J. Kautz, and A. Hatamizadeh, *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*, ICLR (2025).
3. **Generalized Householder products:** J. Siems et al., *"DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products"* (2025).

Dark Forest's contribution is a **zero-Python Rust + multi-arch CUDA systems implementation** (`gated_delta_scan.cu` and `gated_delta_wy.cu`) exposed cleanly to PyTorch via `darkforest.torch_ops` with exact numerical gradient parity.

---

## 2. Mathematical Formulation (Summary)

At each token $t = 0, \dots, T-1$ for head $h$ with fast-weight state $M_t \in \mathbb{R}^{D \times D}$ ($M_{-1} = 0$):
$$\tilde{q}_t = \frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}}, \qquad \tilde{k}_t = \frac{k_t}{\sqrt{\|k_t\|_2^2 + \varepsilon}}, \qquad \varepsilon = 10^{-5}$$
$$o_t = \tilde{q}_t^\top M_{t-1}, \qquad \hat{v}_t = \tilde{k}_t^\top M_{t-1}, \qquad e_t = v_t - \alpha_t \hat{v}_t$$
$$M_t = \alpha_t M_{t-1} + \beta_t \tilde{k}_t e_t^\top = \underbrace{\alpha_t\left(I - \beta_t \tilde{k}_t \tilde{k}_t^\top\right)}_{H_t} M_{t-1} + \beta_t \tilde{k}_t v_t^\top$$

For $\|\tilde{k}_t\|_2 \le 1$, $\alpha_t \in (0, 1]$, and $\beta_t \in [0, 2]$, $\|H_t\|_2 \le \alpha_t \le 1$. Exact $\mathbb{Z}_2$ reflection occurs at $\alpha = 1, \beta = 2$; continuous gradient descent learns approximate gates, which explains the observed drift by `T = 128`.

---

## 3. Exact $O(1)$-SMEM Chunk-Checkpointed Reverse-Mode Adjoint

Implemented in `darkforest-cuda/kernels/gated_delta_scan.cu` (`1` block per `(batch, head)`, `D` threads per block):
- **Forward SMEM**: `(D² + 5D) × 4 B` (`17.3 KB` at `D = 64`). Saves 1 checkpoint per `C = 64` tokens.
- **Backward SMEM**: `(2D² + 11D) × 4 B` (`34.8 KB` at `D = 64`) plus one fixed-size chunk replay buffer `[BH, C, D, D]`.

---

## 4. Empirical Results (Honest In-VRAM Benchmarks)

### 4.1 Algorithmic Parity & Length Generalization
Reproduce with: `cargo run --release -p darkforest-core --features cuda --bin bench_householder_ai`  
Both models trained strictly on lengths $T \le 16$ (`1,200` steps × batch `16`, identical initial gates):
- **Standard DeltaNet ($\beta \le 1$) learned gates**: `alpha = (0: 1.000, 1: 0.000)`, `beta = (0: 0.004, 1: 0.407)`
- **Householder DeltaNet ($\beta \le 2$) learned gates**: `alpha = (0: 0.999, 1: 0.996)`, `beta = (0: 0.037, 1: 1.906)`

| Test Length | Scale | Standard DeltaNet ($\beta \le 1$) | **Householder ($\beta \le 2$)** |
|---:|---:|---:|---:|
| `T = 16` | `1×` | `50.98%` | **`100.00%`** |
| `T = 32` | `2×` | `50.39%` | **`100.00%`** |
| `T = 64` | `4×` | `50.98%` | **`100.00%`** |
| `T = 128` | `8×` | `50.59%` | **`85.55%`** |

### 4.2 Exact Gradient Parity vs. PyTorch 2.11+cu128 Autograd (`BH=4, T=130, D=32, C=32, β ∈ [0.10, 1.95]`)
| Tensor | Max Abs Error |
|---|---:|
| `Out` | **`2.98e-07`** |
| `dQ` | **`4.17e-07`** |
| `dK` | **`9.54e-07`** |
| `dV` | **`2.38e-07`** |
| `dAlphas` | **`1.19e-06`** |
| `dBetas` | **`4.77e-07`** |

### 4.3 Apples-to-Apples In-VRAM Benchmark (`BH=32, D=64, C=64`, Full Forward + Backward)
Reproduce with: `python benchmark/bench_wy_sota_showdown.py`  
All timings are warmed-up CUDA-event medians (5 runs) on a single **NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)**, PyTorch `2.11.0+cu128`, Dark Forest `1.3.0`. Data saved in [benchmark/results/ai_wy_sota_showdown.json](../benchmark/results/ai_wy_sota_showdown.json). **No PCIe-spill or unrolled-loop baselines are reported.**

| `T` | DF Seq SMEM FP32 (ms / MB) | **DF WY FP32 (ms / MB)** | **DF WY TF32 (ms / MB)** | PyTorch Vec WY FP32 (ms / MB) | PyTorch SDPA BF16 (ms / MB) | DF WY vs. PT WY |
|---:|---:|---:|---:|---:|---:|---:|
| `512` | `8.90 / 68.3` | **`2.50 / 102.4`** | **`2.48 / 102.4`** | `8.21 / 183.3` | `0.51 / 64.7` | **`3.3×`** |
| `1,024` | `23.90 / 104.5` | **`5.32 / 235.7`** | **`5.07 / 235.7`** | `16.56 / 356.2` | `1.24 / 113.1` | **`3.1×`** |
| `2,048` | `33.47 / 177.0` | **`12.09 / 453.6`** | **`10.28 / 453.6`** | `37.61 / 694.2` | `4.22 / 209.9` | **`3.1×`** |
| `4,096` | `64.89 / 322.0` | **`25.82 / 889.4`** | **`24.90 / 889.4`** | `114.16 / 1,370.1` | `14.74 / 403.5` | **`4.4×`** |
| `8,192` | — | **`44.40 / 1,761.0`** | **`43.32 / 1,761.0`** | `400.47 / 2,723.3` | `56.62 / 790.8` | **`9.0×`** |
| `16,384` | — | **`88.64 / 3,504.3`** | **`91.11 / 3,504.3`** | `1,754.45 / 5,429.8` | `254.28 / 1,565.4` | **`19.8×`** |

### 4.4 Honest Hardware & Baseline Caveats
- **SDPA BF16 comparison:** PyTorch's BF16 FlashAttention/cuDNN SDPA uses lower precision and half the activation memory (`1,565 MB` vs `3,504 MB` at `T=16,384`); it is faster for `T <= 4,096`, while Dark Forest's linear-time WY kernel overtakes it at `T >= 8,192` (`1.28×` faster at `T=8,192`, `2.87×` faster at `T=16,384`).
- **`flash-linear-attention` (`fla`) status:** Even with a writable local `TRITON_CACHE_DIR`, `fla` fails to compile its Triton runtime helper on this Windows 11 host (`[WinError 623] {Illegal System DLL Relocation}` inside `triton/runtime/tcc/tcc.exe`). Head-to-head comparison against `fla` remains future work on Linux.
- **Scope:** Single consumer laptop GPU (8 GB VRAM); no multi-GPU or H100/H200 scaling claims are made here.
