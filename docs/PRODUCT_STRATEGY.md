# Dark Forest Product Strategy

## Product thesis

Dark Forest is a **Rust autograd engine for learning the physics of noisy quantum hardware**.

General-purpose deep learning frameworks (PyTorch, JAX) are optimized for large-batch real-valued neural networks and carry heavy Python/runtime overhead. Learning the physics of real quantum processors—Hamiltonian tomography, Lindbladian/decoherence identification, crosstalk estimation, and pulse-level calibration—has a different profile:

- **Complex-valued linear algebra & Wirtinger calculus** are first-class, not bolted on.
- **Physical constraints** (Hermiticity $H = H^\dagger$, positive semi-definiteness $\rho \succeq 0$, unit trace $\operatorname{Tr}(\rho) = 1$, non-negative decay rates $\gamma_k \ge 0$, CPTP Kraus maps) must be preserved by construction during optimization.
- **Small-to-medium dense Hilbert spaces** ($2^n \times 2^n$ density matrices for $n \in [1, 8]$ qubits) with deep time-evolution graphs (ODE / Lindblad unrolling) are dominated by framework dispatch overhead in Python, where compiled Rust shines.
- **Deterministic, low-latency, single-binary deployment** enables embedding noise-learning and calibration loops directly alongside cryogenic control electronics and FPGA/lab hosts.

## Architecture

Dark Forest retains its deterministic `Tensor` + `Value` autograd core, optimizers (`AdamW`, `SGD`), and optional CUDA backend, and layers a first-class `quantum` physics engine on top:

```text
darkforest-core
├── tensor / autograd / optimizer   (Existing deterministic real-valued autograd + CUDA runtime)
└── quantum                         (First-class noisy quantum hardware physics engine)
    ├── complex.rs                  (ComplexValue, Wirtinger gradients, dagger, kron, commutator, trace)
    ├── operators.rs                (Pauli basis, multi-qubit strings, ladder ops, basis density matrices)
    ├── lindblad.rs                 (Differentiable GKSL/Lindblad master equation & RK4 time evolution)
    ├── channel.rs                  (Differentiable Kraus / CPTP channels: T1, T2, depolarizing, learnable)
    └── observables.rs              (Expectation values, purity, Hilbert-Schmidt & tomographic losses)
```

## Roadmap

### Phase 1: Quantum Autograd Core (Current)

- Complex-valued differentiable tensors (`ComplexValue`) with exact Wirtinger derivatives
- Hermitian, PSD density matrix, and Pauli-basis Hamiltonian parameterizations
- Differentiable Lindblad master equation solver (RK4) for continuous-time open quantum systems
- Differentiable Kraus channels (amplitude damping, dephasing, depolarizing, learnable CPTP)
- Finite-difference gradient verification suite and noisy superconducting qubit hardware tomography demo

### Phase 2: Hardware-Scale Characterization & Performance

- Native `f64` complex precision mode for high-accuracy tomography and stiff ODEs
- Adjoint sensitivity method for memory-efficient backpropagation through long Lindblad trajectories
- Matrix exponential (`expm`) and Padé/Magnus integrators with analytical Fréchet derivatives
- Time-dependent control Hamiltonians $H(t) = H_0 + \sum_k u_k(t) H_k$ for pulse-level calibration & GRAPE
- Batched multi-qubit density-matrix kernels on CPU (SIMD/Rayon) and CUDA

### Phase 3: Lab Integration & Calibration Workflows

- Readout error / POVM learning and SPAM-robust gate-set tomography (GST)
- Noise-model export/import (JSON / SafeTensors) for downstream error mitigation and circuit compilers
- Python bindings (`darkforest-py`) for interop with Qiskit, Cirq, and lab measurement datasets
