# Dark-Forest Project Rules

## Project Overview
**Dark-Forest** is a compiled Rust & CUDA autograd engine uniting **AI training** and **noisy quantum hardware physics** (cloned from `https://github.com/swasthikshetty-codez/Dark-Forest`). Built on a deterministic, zero-surprise Rust tensor/autograd core with optional CUDA acceleration, it powers both static-graph AI/LLM runtimes (`StaticGPT2`, fused attention) and hybrid AI × Quantum Physics (`ComplexValue` Wirtinger autograd, `f64` Heisenberg-picture adjoint Lindblad solvers, hidden-TLS discovery, and microsecond neural quantum pulse compilers).

---

## Strict Isolation Rules
- **Autonomous Training Core**: Dark-Forest operates as an independent repository with its own Git tree, Rust crates (`darkforest-core`, `darkforest-cuda`), Python bindings (`darkforest-py`), and benchmark suites.
- **Zero Cross-Contamination**:
  - No training scripts, data loaders, or CUDA kernels may import files or modules from sibling directories (`Entropy`, `Optimus`, `Flow`, etc.).
  - Dark-Forest must remain completely standalone and buildable solely via its own `Cargo.toml`, `requirements.txt`, or Python package setup.
- **Data & Checkpoint Isolation**: Datasets (`data/`), model weights, checkpoints, logs, and benchmark results must remain inside this folder or point to explicitly configured external data volumes, never referencing paths in sibling folders.
- **Git Separation**: Do not commit parent workspace files into Dark-Forest's git history, and do not track Dark-Forest changes inside sibling project trees.

