# Dark Forest

**A compiled Rust autograd engine for learning the physics of noisy quantum hardware—3.4× to 7.1× faster than PyTorch on open-quantum-system dynamics.**

Dark Forest is a standalone Rust automatic differentiation engine purpose-built for characterizing, simulating, and controlling real noisy quantum processors. It combines complex-valued Wirtinger autograd, O(1)-graph-size `f64` Heisenberg-picture adjoint Lindblad solvers, non-Markovian hidden-TLS defect discovery, exact Haar-averaged 1- and 2-qubit gate synthesis under cryogenic line distortion, SPAM readout learning from raw bitstring shots, and Fisher Information active experiment design—all in a single zero-Python native binary (with optional PyO3 Python bindings for Qiskit/IBM interop).

---

## Verified Performance vs. PyTorch

Head-to-head benchmark (`python benchmark/bench_quantum_vs_pytorch.py`, identical `f64`/`complex128` precision, Batch = 6, 20 RK4 steps, full forward + backward pass):

| Hilbert Space | PyTorch CPU `complex128` | Dark Forest Rust `f64` Batched Adjoint | Speedup |
|---|---:|---:|---:|
| **2-body (`4×4`: Qubit + 1 TLS)** | 32.24 ms | **4.51 ms** | **7.1× faster** |
| **3-body (`8×8`: Qubit + 2 TLS)** | 44.91 ms | **7.68 ms** | **5.8× faster** |
| **4-body (`16×16`: 2 Qubits + 2 TLS)** | 80.47 ms | **23.69 ms** | **3.4× faster** |

*Unrolled vs. Adjoint inside Dark Forest (2-qubit, 40 RK4 steps, fwd+bwd): `0.895 ms` vs. `49.948 ms` (**55.8× faster**).*

---

## Flagship Capability: Autonomous Hidden-TLS Discovery & Decoupling

Real superconducting qubits couple to unobserved microscopic Two-Level System (TLS) defects in the Josephson junction oxide, causing non-Markovian information backflow that breaks standard Lindblad theory. Running `cargo run --release --bin discover_hidden_tls` executes the full closed scientific loop:

1. **Detect Non-Markovianity**: Breuer-Laine-Piilo witness $\mathcal{N}_{\text{BLP}} = 0.7486 > 0$ operationally proves hidden-bath backflow.
2. **Markovian Failure**: Best 1-qubit Lindblad fit hits an irreducible MSE wall (`0.03683`).
3. **Hidden-TLS Discovery**: Differentiating through `partial_trace_env` ($\operatorname{Tr}_E[\rho_{SE}(t)]$) + `lindblad_evolve_adjoint` drops MSE by **2,205×** (`1.67e-5`) and recovers the unobserved TLS frequency ($\omega_E$) and swap coupling ($g_{\text{swap}}$).
4. **Autonomous Decoupling**: Using *only* the discovered TLS model, Dark Forest synthesizes a control pulse in **`133.8 ms`** that lifts $|0\rangle \to |1\rangle$ fidelity on the true hardware from **`0.4411` → `0.9912`** (**63.3× fewer gate errors**).

Under **both** strong hidden-TLS coupling ($g_{\text{swap}} = 1.0$) and **cryogenic control-line distortion** ($r = 0.45$), Dark Forest synthesizes full-process 1-qubit gates (`X`: **`0.9776`**, `H`: **`0.9721`**, `SX`: **`0.9744`** exact Bowdrey Haar-averaged fidelity) in `< 1 s`, and 2-qubit `CZ` gates under $ZZ$ crosstalk + a spectator TLS (`8×8` Hilbert space) to **`> 0.95`** exact 2-qubit Haar fidelity in `~2 s`.

---

## Hybrid AI × Quantum Physics: Zero-Shot Neural Quantum Controller

When a hidden TLS defect spectrally diffuses to a new frequency $\omega_E$ or coupling $g_{\text{swap}}$, re-running GRAPE takes ~900 ms. Dark Forest fuses a Rust MLP (`NeuralQuantumController`) directly *into* its `f64` Heisenberg-picture adjoint Lindblad solver—training **purely from quantum gate fidelity (zero supervised pulse labels)** in `5.36 s`.

On **unseen spectrally-diffused TLS defects** (`cargo run --release --bin neural_quantum_controller`):
- `ω_E = 0.35, g_swap = 0.75` → exact Haar $F_{\text{avg}} =$ **`0.9857`** compiled in **`31.8 µs`** (**~28,000× faster than GRAPE**)
- `ω_E = 0.50, g_swap = 0.90` → exact Haar $F_{\text{avg}} =$ **`0.9860`** compiled in **`136.1 µs`**
- `ω_E = 0.25, g_swap = 0.95` → exact Haar $F_{\text{avg}} =$ **`0.9838`** compiled in **`60.3 µs`**
- `ω_E = 0.45, g_swap = 0.65` → exact Haar $F_{\text{avg}} =$ **`0.9861`** compiled in **`37.1 µs`**

Dark Forest also includes `NeuralQuantumPhysics` (a Physics-Constrained Neural Lindbladian) that discovers unknown nonlinear drive-dependent AC Stark shifts $\omega_z(u)$ and drive-induced dephasing $\gamma_\phi(u)$ while strictly preserving Hermiticity, complete positivity, and $\operatorname{Tr}(\rho) = 1$.

### Non-Markovian Randomized Benchmarking (Persistent Hidden-TLS, Unseen Defect)

Running `cargo run --release --bin randomized_benchmarking_tls` trains a single `22.9 KB` `UniversalGateCompiler` across `{X, Y, H, SX}` (`20.7 µs/gate`) and executes deep random circuits ($L = 1 \dots 16$) continuously on a persistent 4×4 `Qubit ⊗ TLS` system **without resetting the TLS between gates**:

| Circuit Depth $L$ | Naive Survival $F(L)$ | Dark Forest $F(L)$ | Dark Forest EPG |
|---:|---:|---:|---:|
| 1 | 0.9105 | **0.9954** | **0.46%** |
| 2 | 0.5414 | **0.9816** | **0.93%** |
| 4 | 0.5480 | **0.9636** | **0.94%** |
| 8 | 0.4592 | **0.9174** | **1.12%** |
| 12 | 0.5715 | **0.9037** | **0.88%** |
| 16 | 0.5261 | **0.8623** | **1.00%** |

---

## Quick Start

```bash
# 1. Run the 22-test quantum + AI autograd verification suite
cargo test --release -p darkforest-core --test quantum_autograd_test

# 2. Non-Markovian Randomized Benchmarking (Universal 4-gate compiler, 20.7 µs/gate)
cargo run --release -p darkforest-core --bin randomized_benchmarking_tls

# 3. End-to-End Autonomous QPU Stabilizer (raw noisy shots -> decoupled gate in ~30 µs)
cargo run --release -p darkforest-core --bin autonomous_qpu_stabilizer

# 4. Zero-Shot Neural Quantum Controller & Physics-Constrained Neural Lindbladian
cargo run --release -p darkforest-core --bin neural_quantum_controller

# 2. Closed-loop Non-Markovian hidden-TLS discovery & autonomous pulse decoupling
cargo run --release -p darkforest-core --bin discover_hidden_tls

# 3. Single-qubit, 2-qubit ZZ-crosstalk, finite-shot SPAM, and Noisy GRAPE demos
cargo run --release -p darkforest-core --bin learn_quantum_hardware

# 4. Full-process gates under cryogenic distortion, 2/3/4-body scaling, & Qiskit JSON I/O
cargo run --release -p darkforest-core --bin bench_quantum_scaling

# 5. Head-to-head benchmark vs. PyTorch complex128 autograd
python benchmark/bench_quantum_vs_pytorch.py

# 6. CLI: synthesize a pre-distorted TLS-decoupled gate pulse (JSON output)
cargo run --release -p darkforest-core --bin darkforest_cli -- synthesize-gate --gate H --distortion 0.45
```

---

## Architecture (`darkforest_core::quantum`)

- `complex.rs` — `ComplexValue`, exact Wirtinger derivatives ($\partial L/\partial Z$, $\partial L/\partial \bar{Z}$), Hermitian & PSD density-matrix projections
- `adjoint.rs` — O(1)-graph `f64` Heisenberg-picture adjoint solvers (static, driven, and Rayon-parallel batched)
- `non_markovian.rs` — Differentiable `partial_trace_env` / `partial_trace_sys` and exact BLP non-Markovianity witness
- `process.rs` — Exact 1-qubit Bowdrey 6-state & 2-qubit Pauli-basis Haar-averaged gate fidelity (`X`, `Y`, `Z`, `H`, `SX`, `CZ`, `CNOT`, `iSWAP`)
- `distortion.rs` — Differentiable causal FIR & 1-pole exponential cryogenic line filters
- `measurement.rs` — Differentiable asymmetric SPAM/readout confusion matrices & finite-shot NLL
- `experiment_design.rs` — Classical Fisher Information Matrix (FIM) & D-optimal active experiment selection
- `hardware_io.rs` — Qiskit/IBM-compatible JSON shot-dataset ingestion & calibration export (also exposed in `darkforest-py`)
- `docs/QUANTUM_PAPER.md` — Technical paper with full derivations and empirical tables

---

## License

MIT
