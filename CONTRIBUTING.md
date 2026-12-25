# Contributing to Dark Forest

Thank you for your interest in **Dark Forest**—a compiled Rust & CUDA autograd engine uniting **AI** and **Noisy Quantum Hardware Physics**.

## Development Setup

1. Install stable Rust (`rustup`). On Windows, run Cargo from a Visual Studio Developer PowerShell (or after `vcvars64.bat`) so MSVC `link.exe` is on `PATH`.
2. Run the verification suites before opening a PR:

```bash
# Quantum + Hybrid AI autograd verification (22 tests, includes central finite-difference checks)
cargo test --release -p darkforest-core --test quantum_autograd_test

# Core ML autograd & workspace tests
cargo test -p darkforest-core --lib
```

## High-Impact Areas to Contribute

### Quantum Physics & Hybrid AI
- **Real QPU Experiments**: Run `scripts/ibm_quantum_bridge.py` on live IBM Quantum / IQM / Rigetti backends and share real non-Markovian BLP backflow datasets & calibration reports.
- **CUDA Batched Density-Matrix Adjoint Kernels**: Accelerate `lindblad_evolve_adjoint_batch` on GPU for 5–7 body (`32×32`–`128×128`) multi-TLS chip patches.
- **2-Qubit Neural Gate Compiler**: Extend `UniversalGateCompiler` to compile `CZ` / `iSWAP` / `CNOT` pulses in microseconds under spectator TLS + residual $ZZ$ crosstalk.
- **Matrix Exponential & Magnus Integrators**: Add analytical Fréchet-derivative `expm` alongside the RK4 Heisenberg adjoint solver.

### Core AI & CUDA Runtime
- **Mixed-Precision (`bf16`) & Activation Checkpointing** for `StaticGPT2`.
- **Tensor-Core Attention Kernels** in `darkforest-cuda/kernels/attention_fused.cu`.
- **Python Bindings (`darkforest-py`)**: Expand ergonomic PyO3 wrappers for Qiskit/Cirq/PyTorch interoperability.

## Code Standards
- Every new differentiable op or solver **must** include a central finite-difference gradient check in `darkforest-core/tests/quantum_autograd_test.rs` (or `grad_check`).
- Keep commits atomic and scoped (`feat(...)`, `fix(...)`, `bench(...)`, `docs(...)`).
- Respect repository isolation rules in `rule.md`—no external sibling-directory imports.
