# Dark-Forest Project Rules

## Project Overview
**Dark-Forest** is a Rust autograd engine for learning the physics of noisy quantum hardware (cloned from `https://github.com/hallow-mk3/Dark-Forest`). Built on a deterministic Rust tensor/autograd core with optional CUDA acceleration, it provides complex-valued tensors with Wirtinger automatic differentiation, density-matrix evolution, differentiable Lindblad master equations, and CPTP Kraus channel learning for quantum hardware characterization and noise tomography.

---

## Strict Isolation Rules
- **Autonomous Training Core**: Dark-Forest operates as an independent repository with its own Git tree, Rust crates (`darkforest-core`, `darkforest-cuda`), Python bindings (`darkforest-py`), and benchmark suites.
- **Zero Cross-Contamination**:
  - No training scripts, data loaders, or CUDA kernels may import files or modules from sibling directories (`Entropy`, `Optimus`, `Flow`, etc.).
  - Dark-Forest must remain completely standalone and buildable solely via its own `Cargo.toml`, `requirements.txt`, or Python package setup.
- **Data & Checkpoint Isolation**: Datasets (`data/`), model weights, checkpoints, logs, and benchmark results must remain inside this folder or point to explicitly configured external data volumes, never referencing paths in sibling folders.
- **Git Separation**: Do not commit parent workspace files into Dark-Forest's git history, and do not track Dark-Forest changes inside sibling project trees.

