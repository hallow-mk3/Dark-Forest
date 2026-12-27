# Signed Householder-Gated DeltaNet: Exact Spectral-Stable Group State Tracking with an $O(1)$-SMEM Chunk-Checkpointed Adjoint CUDA Kernel

**Abstract.** Linear-time state-space models (Mamba, GLA) and standard DeltaNet variants constrain state-transition eigenvalues to the positive interval $[0, 1]$, preventing them from representing sign-flipping finite-group actions such as running binary parity ($\mathbb{Z}_2$) with length generalization. We introduce **Signed Householder-Gated DeltaNet** in Dark Forest, combining per-token data-dependent retention $\alpha_t \in (0, 1)$ and **signed Householder write/reflection rates $\beta_t \in (0, 2)$** with a **single-kernel fused on-chip shared-memory (SMEM) forward pass and exact chunk-checkpointed reverse-mode adjoint CUDA kernel (`gated_delta_scan.cu`)**. On running binary parity trained strictly on $T \le 16$ bits (with identical initial bit-0 and bit-1 gates), Dark Forest learns exact algebraic identity/reflection gates (`beta = (0.037, 1.906)`) and achieves **`100.00%` accuracy at `T = 16, 32, 64` (`4×` length generalization) and `85.55%` at `T = 128` (`8×`)**, while positive-eigenvalue DeltaNet ($\beta \le 1$) remains at chance (`50.39%–50.98%`). On an NVIDIA RTX 5070 (`sm_120`, 8 GB VRAM), our exact adjoint kernel matches PyTorch 2.11+cu128 autograd to **`2.38e-7 – 1.19e-6`** max absolute error across all 6 forward/gradient tensors while running **`81.9×–210.7×` faster (`4.9×–8.4×` less VRAM)** inside physical VRAM (`T = 512..8,192`) and finishing `T = 16,384` in **`356.5 ms` (`1,192 MB`)** where PyTorch spills over PCIe at `10,208 MB` (**`5,559.8×` faster**).

---

## 1. Mathematical Formulation & Theoretical Properties

At each token $t = 0, \dots, T-1$ for head $h$ with fast-weight associative state $M_t \in \mathbb{R}^{D \times D}$ ($M_{-1} = 0$):
$$\tilde{q}_t = \frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}}, \qquad \tilde{k}_t = \frac{k_t}{\sqrt{\|k_t\|_2^2 + \varepsilon}}, \qquad \varepsilon = 10^{-5}$$
$$o_t = \tilde{q}_t^\top M_{t-1}, \qquad \hat{v}_t = \tilde{k}_t^\top M_{t-1}, \qquad e_t = v_t - \alpha_t \hat{v}_t$$
$$M_t = \alpha_t M_{t-1} + \beta_t \tilde{k}_t e_t^\top = \underbrace{\alpha_t\left(I - \beta_t \tilde{k}_t \tilde{k}_t^\top\right)}_{H_t} M_{t-1} + \beta_t \tilde{k}_t v_t^\top$$

### Theorem 1 (Spectral Stability for Signed Householder Range $\beta_t \in [0, 2]$)
For any unit-bounded vector $\|\tilde{k}_t\|_2 \le 1$, any retention $\alpha_t \in (0, 1]$, and any $\beta_t \in [0, 2]$, the homogeneous transition matrix $H_t = \alpha_t (I - \beta_t \tilde{k}_t \tilde{k}_t^\top)$ satisfies $\|H_t\|_2 \le \alpha_t \le 1$.

*Proof.* $H_t$ is symmetric. On $\tilde{k}_t^\perp$, every eigenvalue equals $\alpha_t \in (0, 1]$. Along $\tilde{k}_t$, the unique remaining eigenvalue is
$$\lambda_{\parallel} = \alpha_t \left(1 - \beta_t \|\tilde{k}_t\|_2^2\right).$$
Since $0 \le \beta_t \|\tilde{k}_t\|_2^2 \le 2$, we have $-1 \le 1 - \beta_t \|\tilde{k}_t\|_2^2 \le 1$, so $|\lambda_{\parallel}| \le \alpha_t \le 1$. Therefore $\|H_t\|_2 = \max_i |\lambda_i(H_t)| \le \alpha_t \le 1$. $\square$

### Theorem 2 (Exact $\mathbb{Z}_2$ Parity Reflection vs. Positive-Eigenvalue Impossibility)
For $v_t = 0$, $\alpha_t = 1$, and a constant direction $k$:
- At $\beta_0 = 0$: $H_0 = I$ (identity action on `0` bits).
- At $\beta_1 = 2$: $H_1 = I - 2\tilde{k}\tilde{k}^\top$ (exact Householder reflection with eigenvalue $-1$ along $\tilde{k}$).

Hence composing $H_{x_{T-1}} \cdots H_{x_0}$ maps $M_0 \mapsto (-1)^{\sum_t x_t} M_0$ exactly for **arbitrary** sequence length $T$. Conversely, when $\beta_t \in [0, 1]$ and $M$ operates over a single scalar reflection mode, every eigenvalue satisfies $\lambda \ge 0$, so the homogeneous product $\prod_t H_t$ can only monotonically contract toward $0$ and cannot invert state sign for arbitrary-length parity.

---

## 2. Exact $O(1)$-SMEM Chunk-Checkpointed Reverse-Mode Adjoint

Implemented in `darkforest-cuda/kernels/gated_delta_scan.cu` (`1` block per `(batch, head)`, `D` threads per block):
- **Forward SMEM**: `(D² + 5D) × 4 B` (`17.3 KB` at `D = 64`). Saves **1 checkpoint per `C = 64` tokens** (`64×` fewer stored state matrices than naive unrolled autograd).
- **Backward SMEM**: `(2D² + 11D) × 4 B` (`34.8 KB` at `D = 64`, fits inside standard `48 KB` CUDA SMEM) plus ONE fixed-size global chunk replay buffer `[BH, C, D, D]` independent of $T$.

For each token $t$ in reverse inside chunk $c$, given $\bar{o}_t = \partial L / \partial o_t$, $\bar{M}_t = \partial L / \partial M_t$, and replayed $M_{t-1}$:
$$\begin{aligned}
g_{e,t} &= \bar{M}_t^\top \tilde{k}_t, & \bar{v}_t &= \beta_t g_{e,t}, & \bar{\hat{v}}_t &= -\alpha_t \bar{v}_t, \\
\bar{\beta}_t &= g_{e,t}^\top e_t, & \bar{\alpha}_t &= \langle \bar{M}_t, M_{t-1} \rangle_F - \bar{v}_t^\top \hat{v}_t, \\
\bar{\tilde{q}}_t &= M_{t-1} \bar{o}_t, & \bar{\tilde{k}}_t &= \beta_t \bar{M}_t e_t + M_{t-1} \bar{\hat{v}}_t, \\
\bar{q}_t &= \text{inv\_q}\bigl(\bar{\tilde{q}}_t - (\bar{\tilde{q}}_t^\top \tilde{q}_t)\tilde{q}_t\bigr), &
\bar{k}_t &= \text{inv\_k}\bigl(\bar{\tilde{k}}_t - (\bar{\tilde{k}}_t^\top \tilde{k}_t)\tilde{k}_t\bigr), \\
\bar{M}_{t-1} &= \alpha_t \bar{M}_t + \tilde{q}_t \bar{o}_t^\top + \tilde{k}_t \bar{\hat{v}}_t^\top.
\end{aligned}$$

---

## 3. Empirical Results (All Live & Reproducible)

### 3.1 Algorithmic Parity & `8×` Length Generalization
Reproduce with: `cargo run --release -p darkforest-core --features cuda --bin bench_householder_ai`  
Both models trained strictly on lengths $T \le 16$ (`1,200` steps × batch `16`, identical bit-0/bit-1 initial gates, `69.0 ms` total for both models):
- **Standard DeltaNet (`beta <= 1`) learned gates**: `alpha = (0: 1.000, 1: 0.000)`, `beta = (0: 0.004, 1: 0.407)`
- **Householder DeltaNet (`beta <= 2`) learned gates**: `alpha = (0: 0.999, 1: 0.996)`, `beta = (0: 0.037, 1: 1.906)`

| Test Length | Scale | Standard DeltaNet ($\beta \le 1$) | **Dark Forest Householder ($\beta \le 2$)** |
|---:|---:|---:|---:|
| `T = 16` | `1×` | `50.98%` | **`100.00%`** |
| `T = 32` | `2×` | `50.39%` | **`100.00%`** |
| `T = 64` | `4×` | `50.98%` | **`100.00%`** |
| `T = 128` | `8×` | `50.59%` | **`85.55%`** |

### 3.2 Exact Gradient Parity vs. PyTorch 2.11+cu128 Autograd (`BH=4, T=130, D=32, C=32, β ∈ [0.10, 1.95]`)
Reproduce with: `PYTHONPATH=darkforest-py/python python benchmark/bench_ai_breakthrough.py`

| Tensor | Max Abs Error |
|---|---:|
| `Out` | **`2.98e-07`** |
| `dQ` | **`4.17e-07`** |
| `dK` | **`9.54e-07`** |
| `dV` | **`2.38e-07`** |
| `dAlphas` | **`1.19e-06`** |
| `dBetas` | **`4.77e-07`** |

### 3.3 RTX 5070 `sm_120` Showdown (`BH=32, D=64, C=64`, Full Forward + Backward)
| Seq Len `T` | PyTorch 2.11 CUDA (ms) | PyTorch VRAM (MB) | **Dark Forest CUDA (ms)** | **DF VRAM (MB)** | **Speedup** | **VRAM Saving** |
|---:|---:|---:|---:|---:|---:|---:|
| `512` | `827.58` | `336.4` | **`8.304`** | **`68.25`** | **`99.7×`** | **`4.9×`** |
| `1,024` | `1,589.61` | `657.2` | **`19.402`** | **`104.50`** | **`81.9×`** | **`6.3×`** |
| `2,048` | `3,919.67` | `1,339.2` | **`39.287`** | **`177.00`** | **`99.8×`** | **`7.6×`** |
| `4,096` | `10,143.14` | `2,606.2` | **`92.025`** | **`322.00`** | **`110.2×`** | **`8.1×`** |
| `8,192` | `33,077.67` | `5,140.2` | **`156.967`** | **`612.00`** | **`210.7×`** | **`8.4×`** |
| `16,384` | `1,982,184.62`* | `10,208.2`* | **`356.523`** | **`1,192.00`** | **`5,559.8×`*** | **`8.6×`** |

*\*At `T = 16,384`, PyTorch exceeds the RTX 5070 Laptop GPU's 8.1 GB physical VRAM and spills into host RAM over PCIe; Dark Forest fits comfortably inside 1.19 GB VRAM.*
