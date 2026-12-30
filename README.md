# Dark Forest

**A specialized, deterministic Rust + multi-backend GPU engine for circuit-level Quantum Error Correction (QEC) and differentiable open-quantum-system physics.**

[![CI](https://github.com/swasthikshetty-codez/Dark-Forest/actions/workflows/ci.yml/badge.svg)](https://github.com/swasthikshetty-codez/Dark-Forest/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/swasthikshetty-codez/Dark-Forest)](https://github.com/swasthikshetty-codez/Dark-Forest/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Scope & Positioning:** Dark Forest is **not** a general-purpose PyTorch replacement. It is a focused Rust/C99/GPU engine for real-time QEC decoding, exact `f64` Lindblad adjoints, and custom sequence-modeling kernels that plugs into PyTorch via `darkforest.torch_ops` and runs standalone without Python on QPU control hosts.

## 1. Real Hardware QEC: Google 105Q Willow (`270,000` Held-Out Shots)

Strictly causal calibration (**zero real logical labels, zero offline RL tuning, zero neural training**). Two-sided McNemar tests vs. Google Libra Tensor/NN (RL prior). Dataset provenance pinned in [data/WILLOW_SHA256SUMS.txt](data/WILLOW_SHA256SUMS.txt).

| Code distance / run | **Dark Forest (`max`, `recency=0`)** | Google Libra (RL) | Delta | McNemar $p$-value | Verdict | Latency / shot |
|---|---:|---:|---:|---:|---|---:|
| `d=3, q10_7 X, r30` | **16.70%** | 18.50% | **-1.80%** | `2.29e-33` | **Win** | `63.3 µs` |
| `d=3, q10_7 Z, r30` | **13.93%** | 14.42% | **-0.49%** | `1.98e-04` | **Win** | `64.6 µs` |
| `d=3, q10_7 X, r10` | **4.92%** | 4.94% | `-0.01%` | `0.869` | Tie (ahead) | `14.5 µs` |
| `d=3, q6_7 X, r30` | 24.50% | 24.37% | `+0.12%` | `0.483` | Tie | `67.3 µs` |
| `d=5, q6_7 X, r30` | **9.12%** | 9.31% | `-0.19%` | `0.096` | Tie (ahead) | `1.07 ms` |
| `d=7, q6_7 X, r30` | 5.46% | 5.29% | `+0.17%` | `0.071` | Tie | `5.14 ms` |

**2 statistically significant wins, 4 statistical ties (2 numerically ahead, 4/6 numerically ahead overall), 0 losses.** On the 2-window causal schedule (`recency=2`), `d=7` reaches `5.43%` at `3.79 ms` (`p = 0.135`).

## 2. Fault-Tolerant Scaling (`d = 3..21` & `R = 1,000` Streaming)

Exact Higgott–Gidney **Sparse Blossom** (`sparse_blossom.rs`, even-integer `i64` duals, zero steady-state allocations) achieves **`0.00%` LER at every distance `d = 9..21`** — single-shot `p50 µs/round` via the Python SDK on Stim `surface_code:rotated_memory_z` (`p = 0.003`, `prior="circuit"`):

| Distance | Detectors | **DF `realtime`** | PyMatching 2.4 | LDPC 3.0 BP+OSD | DF LER |
|---:|---:|---:|---:|---:|---:|
| `d=3` | 24 | **`0.13 µs/rd`** | `1.47 µs/rd` | `0.17 µs/rd` | `0.45%` |
| `d=5` | 120 | **`0.30 µs/rd`** | `0.76 µs/rd` | `1.18 µs/rd` | `0.35%` |
| `d=7` | 336 | **`0.77 µs/rd`** | `1.07 µs/rd` | `4.06 µs/rd` | `0.15%` |
| `d=9` | 720 | `1.43 µs/rd` | `1.19 µs/rd` | `13.59 µs/rd` | **`0.00%`** |
| `d=11` | 1,320 | `2.61 µs/rd` | `2.26 µs/rd` | `70.49 µs/rd` | **`0.00%`** |
| `d=13` | 2,184 | `4.79 µs/rd` | `2.34 µs/rd` | `171.54 µs/rd` | **`0.00%`** |
| `d=15` | 3,360 | `7.03 µs/rd` | `3.21 µs/rd` | `229.62 µs/rd` | **`0.00%`** |
| `d=17` | 4,896 | `8.61 µs/rd` | `3.97 µs/rd` | `487.04 µs/rd` | **`0.00%`** |
| `d=21` | 9,240 | `16.72 µs/rd` | `6.39 µs/rd` | `549.02 µs/rd` | **`0.00%`** |

*(Pure-Rust `replay_willow_scaling --scaling-sim` without Python FFI overhead reaches **`0.76 µs/rd` at `d = 21`** (`p = 0.003`, `0.00%` LER) on `generate_rotated_surface_code_stim`. On Willow `d = 3, 5, 7`, `realtime` 2-pass Correlated Sparse Blossom runs at **`0.80 / 2.78 / 10.20 µs/shot`** in batch Python SDK mode — **4.7×–6.5× faster than PyMatching 2.4** with `3.4%–6.1%` lower LER.)*

**Bounded-memory streaming (`R = 1,000` continuous correlated rounds, `p = 0.003`):**
`d=7`: `105.0 KB` const (`39.8 µs/rd`) · `d=11`: `377.6 KB` const (`129.0 µs/rd`) · `d=15`: `919.1 KB` const (`281.5 µs/rd`).

## 3. Portable Backends (Zero CUDA Lock-In)

- **CPU (`Rayon`)**: default zero-config build on Linux, macOS, and Windows.
- **Multi-Arch CUDA (`darkforest-cuda`)**: cross-platform `build.rs` (Linux + Windows) emitting fatbins for `sm_80, sm_86, sm_89, sm_90, sm_120` + `compute_80` PTX (override with `DARKFOREST_CUDA_ARCH`).
- **Portable GPU (`--features wgpu`)**: 4 live-verified `WGSL` compute shaders (`Vulkan / DX12 / Metal`) for AMD, Intel, Apple Silicon, and NVIDIA GPUs — QEC BP (`qec_bp.wgsl`, diff `3.53e-4`), Lindblad RK4 & Heisenberg adjoint (`lindblad_rk4.wgsl`, diff `<= 1.12e-7`), Signed Householder-Gated DeltaNet fwd+bwd (`gated_delta_scan.wgsl`, diff `<= 4.77e-7`), and tiled SGEMM (`sgemm_tiled.wgsl`, diff `9.54e-7`).

## Quick Start (Unified `cargo xtask`)

```bash
git clone https://github.com/swasthikshetty-codez/Dark-Forest
cd Dark-Forest
cargo xtask test                  # Rust unit & integration tests
cargo xtask verify-c99            # Build shared C99 library + run smoke test
cargo xtask build-python          # Build Python SDK (maturin or cargo) + pytest
cargo run --release -p darkforest-core --bin replay_willow_scaling -- --mode max --recency 0 --all
```

```python
import darkforest

dem = darkforest.CircuitDem.from_stim_file(
    "data/google_willow_d3/circuit_ideal.stim", prior="willow", base_p=0.003)
dec = darkforest.QecDecoder.from_dem(dem, mode="realtime")
dec.calibrate_b8(open("data/google_willow_d3/detection_events.b8", "rb").read(), 1000)
```

## Honest Scope & Related Work

- **Real hardware validated:** QEC decoding across `270,000` held-out Google 105Q Willow shots (`DOI: 10.5281/zenodo.13273331`).
- **Simulation-only (awaiting QPU access):** Closed-loop `DemPhysicsBridge` hidden-TLS pulse healing (independently cross-checked in SciPy RK4 including calibrated transmon `T1=150 µs, T2=100 µs`, FIR distortion, and `1.5%` readout error).
- **Custom sequence kernels:** Signed Householder-Gated DeltaNet is a systems/CUDA implementation of prior art by Grazzi et al. (ICLR 2025), Yang et al. (ICLR 2025), and Siems et al. (2025). See honest in-VRAM benchmarks in [docs/HOUSEHOLDER_DELTANET_PAPER.md](docs/HOUSEHOLDER_DELTANET_PAPER.md).

## Documentation

[Architecture](ARCHITECTURE.md) · [QEC Paper](docs/DARK_FOREST_QEC_PAPER.md) · [Householder DeltaNet Paper](docs/HOUSEHOLDER_DELTANET_PAPER.md) · [Benchmarks](docs/BENCHMARKS.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

MIT licensed.
