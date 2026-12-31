# Dark Forest Architecture

Dark Forest is a **specialized, deterministic Rust + multi-backend GPU engine** for circuit-level Quantum Error Correction (QEC) and differentiable open-quantum-system physics. It is **not** a general-purpose PyTorch replacement: it provides a zero-Python Rust/C99 SDK for real-time QPU control pipelines and plugs cleanly into PyTorch via `darkforest.torch_ops`.

## Workspace Layout

```text
Dark-Forest/
├── darkforest-cuda/    # Multi-arch CUDA kernels (Linux & Windows) + safe Rust bindings
│   ├── build.rs        # Cross-platform nvcc discovery + fatbin/PTX (sm_80..sm_120)
│   └── kernels/        # QEC BP, Lindblad adjoint, FlashAttention-2, Householder DeltaNet
├── darkforest-core/    # Core Rust library, C99 ABI (darkforest_qec.h), CLI
│   └── src/
│       ├── quantum/    # QEC decoders, physics adjoints, hardware bridges
│       │   ├── hypergraph_decoder/  # Modularized decoder (mod, bp, matching, calibration, production)
│       │   ├── sparse_blossom.rs    # Exact Higgott-Gidney Sparse Blossom MWPM (even-int i64 duals)
│       │   ├── mwpm_sparse.rs       # Sparse connected-component MWPM & UF peeling utilities
│       │   ├── blossom_mwpm.rs      # Flat zero-alloc Edmonds Weighted Blossom workspace
│       │   ├── boundary_mps.rs      # Standalone bounded-χ 1D Boundary-MPS (one-sided Jacobi SVD)
│       │   ├── joint_mps.rs         # Exact zero-truncation 256-state Joint X+Z MPS (d=3)
│       │   ├── streaming_qec.rs     # Bounded-memory sliding-window decoder (R -> inf)
│       │   ├── backend.rs           # QecBpBackend & QuantumLindbladBackend (Cpu, Cuda, Wgpu)
│       │   ├── shaders/             # Portable WGSL: qec_bp.wgsl, lindblad_rk4.wgsl
│       │   ├── dem_physics_bridge.rs# Syndrome-to-TLS inversion & AWG pulse export
│       │   ├── stim_dem.rs          # Stim circuit -> CompiledCircuitDem compiler
│       │   └── qec_ffi.rs           # Panic-safe C99 ABI matching include/darkforest_qec.h
│       ├── autograd/, ops/, nn/     # Deterministic tensor/autograd runtime
│       ├── engine/                  # Householder DeltaNet, wgpu_delta.rs + WGSL shaders
│       └── bin/                     # CLI (`darkforest_cli`) and reproducible benchmarks
├── darkforest-py/      # PyO3 Python SDK (`darkforest`), stubs (`.pyi`), `torch_ops.py`
├── xtask/              # Dependency-free unified build/test/verify CLI (`cargo xtask`)
└── benchmark/          # Reproducible head-to-head benchmarks vs PyMatching, LDPC, PyTorch, FLA
```

## Circuit-Level QEC Decoding Pipeline

```mermaid
flowchart LR
    A["Stim Circuit / DEM"] --> B["CompiledCircuitDem"]
    B --> C["Causal Zero-Label Calibration\n(Moment Matching / BP-EM / Walsh Cumulants)"]
    C --> D{"DecodeMode"}
    D -->|"MaxAccuracy (d=3)"| E["Exact 256-State\nJoint X+Z MPS"]
    D -->|"MaxAccuracy (d>=5)"| F["CSR Sum-Product BP +\nJoint X+Z Free-Energy Ensemble"]
    D -->|"Realtime (dual-sector)"| G["2-Pass Correlated\nExact Sparse Blossom"]
    D -->|"Realtime (uncoupled)"| H["1-Pass Exact\nSparse Blossom"]
    E --> I["64-bit Observable Mask\n+ Latency Telemetry"]
    F --> I
    G --> I
    H --> I
```

## Adding a New Compute Backend in 15 Minutes

1. Implement the `QecBpBackend` trait in `darkforest-core/src/quantum/backend.rs` (match `CpuBpBackend`'s exact damped fractional Sum-Product flooding semantics).
2. Gate any backend-specific dependencies behind an optional Cargo feature in `darkforest-core/Cargo.toml` so CPU-only builds stay zero-config.
3. Add a parity test in `backend.rs` asserting max absolute LLR discrepancy `< 1e-2` vs `CpuBpBackend` on a compiled surface-code DEM.

## Using Dark Forest as a Root Dependency

`darkforest-core` separates its shared tensor/autograd/optimizer root from its domain subsystems via Cargo features (`default = ["quantum", "ai", "cluster"]`) and exposes a stable `darkforest_core::prelude`:

```toml
# Shared root only (Tensor, Value autograd, ops, optimizers, schedulers)
darkforest-core = { git = "https://github.com/Entropy-surf/Dark-Forest", default-features = false }

# Downstream Quantum Computing framework
darkforest-core = { git = "https://github.com/Entropy-surf/Dark-Forest", default-features = false, features = ["quantum"] }

# Downstream AI framework (+ optional distributed cluster)
darkforest-core = { git = "https://github.com/Entropy-surf/Dark-Forest", default-features = false, features = ["ai", "cluster"] }
```

Add `"cuda"` or `"wgpu"` to `features` for GPU acceleration.

## Common Commands

```bash
cargo xtask test                  # Rust unit + integration tests (CPU)
cargo xtask verify-c99            # Build cdylib + compile & run C99 smoke test
cargo xtask build-python          # Build Python extension (via maturin or cargo) + pytest
cargo xtask build-python --cuda   # Build Python extension with CUDA kernels + pytest
cargo xtask check-all             # fmt + clippy + tests + C99 smoke
```
