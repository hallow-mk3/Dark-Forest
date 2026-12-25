# Dark Forest

**A Rust autograd engine for learning the physics of noisy quantum hardware.**

Dark Forest is a standalone, compiled Rust automatic differentiation engine designed for characterizing, simulating, and learning open quantum systems directly from noisy measurement data. It combines a deterministic tensor/autograd core (with optional CUDA acceleration) with first-class complex-valued linear algebra, Wirtinger gradients, differentiable Lindblad master equations, and CPTP Kraus channels—all in a single zero-Python binary.

---

## Why Dark Forest for Quantum Hardware?

Real quantum processors do not follow ideal unitary circuits. They suffer from $T_1$ energy relaxation, $T_2$ pure dephasing, coherent drive miscalibration, $ZZ$ crosstalk, and non-Markovian or correlated noise. Learning these physical parameters from experimental data requires differentiating through thousands of small-matrix complex operations ($2^n \times 2^n$ density matrices) across time-evolution trajectories.

| | Python + PyTorch/JAX | Dark Forest |
|---|---|---|
| Dispatch overhead on small matrices | High (Python interpreter per step) | **Near-zero** (compiled Rust) |
| Complex / Wirtinger autograd | General tensor wrapper | **First-class physics primitives** (`ComplexValue`, `dagger`, `commutator`, `kron`) |
| Physical constraints | Manual boilerplate | **Built-in** (Hermitian $H$, PSD $\rho$, $\gamma_k \ge 0$, CPTP channels) |
| Deployment footprint | > 1.8 GB Python stack | **Single native binary** |

---

## Core Capabilities

- **Complex-Valued Autograd (`darkforest_core::quantum::complex`)**: Differentiable complex matrices (`ComplexValue`) with exact reverse-mode and Wirtinger derivatives ($\partial \mathcal{L}/\partial Z$, $\partial \mathcal{L}/\partial \bar{Z}$), conjugate transpose (`dagger`), Kronecker products (`kron`), commutators $[A, B]$, anticommutators $\{A, B\}$, and complex trace.
- **Differentiable Lindblad Master Equation (`darkforest_core::quantum::lindblad` & `adjoint`)**: Reverse-mode differentiable GKSL evolution:
  $$\frac{d\rho}{dt} = -i[H, \rho] + \sum_k \gamma_k \left(L_k \rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k, \rho\}\right)$$
  available both as an unrolled RK4 integrator and as an **O(1)-graph-size `f64` Heisenberg-picture adjoint solver** (`lindblad_evolve_adjoint`).
- **Time-Dependent Pulse Control & Noisy GRAPE (`darkforest_core::quantum::pulse`)**: Piecewise-constant control Hamiltonians $H(t) = H_{\text{drift}} + \sum_k u_k(t) H_k$ with DAC power and bandwidth smoothness regularization for open-system gate synthesis under $T_1$/$T_\phi$ decoherence.
- **Readout / SPAM Error & Finite-Shot NLL (`darkforest_core::quantum::measurement`)**: Differentiable asymmetric readout confusion matrices (`SingleQubitReadoutModel`, `ReadoutConfusionModel`), Pauli-basis measurement rotations, finite-shot multinomial simulation, and bitstring count negative log-likelihood (`shot_nll_loss`).
- **Differentiable Kraus / CPTP Channels (`darkforest_core::quantum::channel`)**: Discrete-time noisy quantum channels including amplitude damping ($T_1$), phase damping ($T_\phi$), depolarizing noise, and general learnable Kraus channels with trace-preservation regularization.
- **Quantum Observables & Tomography (`darkforest_core::quantum::observables`)**: Differentiable expectation values $\langle O \rangle = \operatorname{Re}\operatorname{Tr}(O\rho)$, purity $\operatorname{Tr}(\rho^2)$, Hilbert-Schmidt state loss, and Pauli measurement trajectory losses.
- **Deterministic Tensor & CUDA Foundation**: Built directly on Dark Forest's existing `Tensor`, `Value` autograd graph, `AdamW` optimizer, and optional CUDA kernel runtime (legacy GPT-2/ML modules remain available in the workspace).

---

## Quick Start

```bash
# Run the noisy quantum hardware physics learning demo
# (Recovers Hamiltonian detuning, Rabi drive, T1/T2 decoherence, and 2-qubit ZZ crosstalk)
cargo run --release --bin learn_quantum_hardware

# Run the quantum autograd & physics test suite (including finite-difference gradient checks)
cargo test -p darkforest-core --test quantum_autograd_test
```

### Example: Learning a Noisy Qubit's Hamiltonian & Decoherence

```rust
use darkforest_core::autograd::Value;
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    lindblad_evolve_rk4, mse_loss, pauli_x, pauli_y, pauli_z, sigma_minus,
    state_plus, ComplexValue, LindbladModel, PauliHamiltonian,
};
use darkforest_core::Tensor;

// Learnable physical parameters: detuning (omega_z), drive (omega_x),
// and unconstrained log-rates mapped to gamma_1 >= 0, gamma_phi >= 0
let omega_z = Value::leaf(Tensor::from_vec(vec![0.1], vec![1]).unwrap());
let omega_x = Value::leaf(Tensor::from_vec(vec![0.1], vec![1]).unwrap());
let raw_g1  = Value::leaf(Tensor::from_vec(vec![-1.0], vec![1]).unwrap());
let raw_gp  = Value::leaf(Tensor::from_vec(vec![-1.0], vec![1]).unwrap());

let hamiltonian = PauliHamiltonian::new(vec![
    (omega_z.clone(), pauli_z()),
    (omega_x.clone(), pauli_x()),
]);

let model = LindbladModel::new(
    hamiltonian.build().unwrap(),
    vec![(raw_g1.clone(), sigma_minus()), (raw_gp.clone(), pauli_z())],
);

let rho0 = state_plus();
let rho_t = lindblad_evolve_rk4(&model, &rho0, 0.05, 20).unwrap();
let exp_x = rho_t.expectation(&pauli_x()).unwrap();
```

---

## Project Layout

- `darkforest-core/src/quantum/` — Complex autograd, Pauli operators, Lindblad solver, Kraus channels, observables
- `darkforest-core/src/bin/learn_quantum_hardware.rs` — End-to-end single-qubit and 2-qubit noisy hardware learning demo
- `darkforest-core/tests/quantum_autograd_test.rs` — Wirtinger gradient checks, CPTP/Hermiticity invariants, and tomography convergence tests
- `darkforest-core/src/{autograd,tensor,optimizer,ops,nn,engine}` — Underlying deterministic tensor/autograd/CUDA runtime
- `docs/PRODUCT_STRATEGY.md` — Quantum hardware autograd thesis and roadmap

---

## License

MIT
