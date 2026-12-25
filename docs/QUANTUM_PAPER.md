# Dark Forest: A Compiled Rust Autograd Engine for Non-Markovian Quantum Hardware Discovery and Control

## Abstract

Characterizing and controlling noisy quantum processors requires differentiating through complex-valued open-quantum-system dynamics over small-to-medium Hilbert spaces ($2^n \times 2^n$ density matrices) across dozens to hundreds of time steps. Existing Python-hosted frameworks (PyTorch, JAX, QuTiP) incur severe interpreter and tape-allocation overhead on small dense complex matrices, and standard tomography pipelines assume memoryless Markovian Lindblad dynamics—failing on real superconducting qubits coupled to microscopic Two-Level System (TLS) defects.

We present **Dark Forest**, a standalone compiled Rust automatic differentiation engine purpose-built for learning the physics of noisy quantum hardware. Dark Forest combines:

1. **Complex-valued Wirtinger autograd** with physics-preserving parameterizations (Hermitian $H = \frac{1}{2}(M + M^\dagger)$, PSD unit-trace density matrices $\rho = T^\dagger T / \operatorname{Tr}(T^\dagger T)$, strictly positive decay rates $\gamma_k = \operatorname{softplus}(\alpha_k)$, and column-stochastic SPAM readout matrices).
2. **O(1)-graph-size `f64` Heisenberg-picture Adjoint Lindblad Solvers** (static, time-dependent driven, and Rayon-parallel batched), achieving **55.8× speedup** over unrolled autograd graphs and **3.4×–7.1× speedup over PyTorch CPU `complex128` autograd** across 2-, 3-, and 4-body open quantum systems.
3. **Closed-Loop Non-Markovian Hidden-TLS Discovery & Autonomous Pulse Decoupling**: combining differentiable partial trace ($\rho_S = \operatorname{Tr}_E[\rho_{SE}]$, exact VJP $G \otimes I_E$), the Breuer-Laine-Piilo (BLP) information-backflow witness, exact Bowdrey (1-qubit) and Pauli-basis (2-qubit) Haar-averaged gate fidelity, and differentiable cryogenic FIR line distortion.
4. **Classical Fisher Information Matrix (FIM) Active Experiment Design** for D-optimal probe/basis/time selection under finite QPU shot budgets.

---

## 1. Mathematical Formulation

### 1.1 Exact Discrete-RK4 Heisenberg Adjoint for GKSL Dynamics

For the Gorini-Kossakowski-Sudarshan-Lindblad (GKSL) master equation:

$$\frac{d\rho}{dt} = \mathcal{L}(\rho; \theta, \gamma, u(t)) = -i\left[H(\theta, u(t)), \rho\right] + \sum_k \gamma_k \left(L_k \rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k, \rho\}\right)$$

with respect to the real Frobenius inner product $\langle G, Y \rangle_{\mathbb{R}} = \operatorname{Re}\operatorname{Tr}(G^\dagger Y)$, the exact adjoint generator is the Heisenberg-picture superoperator:

$$\mathcal{L}^\dagger(G) = +i\left[H(\theta, u(t)), G\right] + \sum_k \gamma_k \left(L_k^\dagger G L_k - \frac{1}{2}\{L_k^\dagger L_k, G\}\right)$$

Dark Forest integrates the forward RK4 trajectory in `f64`, storing only the compact $d \times d$ state checkpoints $\rho_n$, and executes the exact reverse-mode pullback of all four RK4 stages during `.backward()`, attaching only 2 nodes (`rho_T.re`, `rho_T.im`) to the autograd tape regardless of step count.

### 1.2 Non-Markovian Partial Trace & Hidden-TLS Discovery

When a visible qubit $S$ couples to an unobserved TLS defect $E$, the reduced trajectory $\rho_S(t) = \operatorname{Tr}_E[\rho_{SE}(t)]$ exhibits coherent revivals and violates CP-divisibility, detected operationally via the BLP witness:

$$\mathcal{N}_{\text{BLP}} = \sum_{n: D(t_{n+1}) > D(t_n)} \left(D(\rho_1(t_{n+1}), \rho_2(t_{n+1})) - D(\rho_1(t_n), \rho_2(t_n))\right) > 0$$

Embedding the model in $\mathcal{H}_S \otimes \mathcal{H}_E$ and differentiating through `partial_trace_env` (whose exact VJP is $\partial \mathcal{L}/\partial \rho_{SE} = (\partial \mathcal{L}/\partial \rho_S) \otimes I_E$) allows inferring the unobserved TLS frequency $\omega_E$, coherent swap coupling $g_{\text{swap}}$, and decay rate $\gamma_E$ directly from visible-qubit measurements.

### 1.3 Exact Haar-Averaged Gate Fidelity (1-Qubit & 2-Qubit)

- **1-Qubit (Bowdrey 6-state theorem)**:
  $$F_{\text{avg}}(\mathcal{E}, U) = \frac{1}{6} \sum_{k=1}^{6} \operatorname{Re}\operatorname{Tr}\!\left(U \rho_k U^\dagger \, \mathcal{E}(\rho_k)\right)$$
  over $\{|0\rangle, |1\rangle, |+\rangle, |-\rangle, |+i\rangle, |-i\rangle\}$.
- **2-Qubit (Pauli-basis entanglement fidelity)**:
  $$F_{\text{ent}}(\mathcal{E}, U) = \frac{1}{64} \sum_{P \in \{I,X,Y,Z\}^{\otimes 2}} \operatorname{Re}\operatorname{Tr}\!\left(U P U^\dagger \, \mathcal{E}(P)\right), \qquad F_{\text{avg}} = \frac{4 F_{\text{ent}} + 1}{5}$$

---

## 2. Empirical Results

All numbers below are reproducible via `cargo test --release --test quantum_autograd_test`, `cargo run --release --bin discover_hidden_tls`, `cargo run --release --bin bench_quantum_scaling`, and `python benchmark/bench_quantum_vs_pytorch.py`.

### 2.1 Head-to-Head Throughput: Dark Forest vs. PyTorch (`f64`/`complex128`)

Batch = 6 trajectories, 20 RK4 steps, full forward + backward pass:

| Hilbert Space | PyTorch CPU `complex128` | Dark Forest Rust `f64` Batched Adjoint | Speedup |
|---|---:|---:|---:|
| 2-body (`4×4`: Qubit + 1 TLS) | 32.24 ms | **4.51 ms** | **7.1×** |
| 3-body (`8×8`: Qubit + 2 TLS) | 44.91 ms | **7.68 ms** | **5.8×** |
| 4-body (`16×16`: 2 Qubits + 2 TLS) | 80.47 ms | **23.69 ms** | **3.4×** |

### 2.2 Closed-Loop Hidden-TLS Discovery & Autonomous Decoupling

- **BLP Non-Markovianity Witness**: $\mathcal{N}_{\text{BLP}} = 0.7486$ (Markovian bound: `0.0000`).
- **Markovian 1-Qubit Lindblad Fit MSE**: `0.03683`.
- **Discovered Hidden-TLS Fit MSE**: `1.67e-5` (**2,205× lower**) in `1.22 s`, recovering hidden $\omega_E = 0.5491$ (true `0.5500`) and $g_{\text{swap}} = 1.1180$ (true `1.1500`).
- **Autonomous $|0\rangle \to |1\rangle$ Pulse Decoupling on True Hardware**:
  - Naive resonant $\pi$-pulse fidelity: **`0.4411`** (`55.89%` error)
  - Discovered-TLS decoupled pulse fidelity: **`0.9912`** (`0.88%` error, synthesized in **`133.8 ms`**) — **63.3× gate error reduction**.

### 2.3 Full-Process Gate Synthesis under Hidden TLS + Cryogenic Distortion ($r = 0.45$)

- `Gate X`: exact Haar $F_{\text{avg}} =$ **`0.9776`** (`908.8 ms`)
- `Gate H`: exact Haar $F_{\text{avg}} =$ **`0.9721`** (`900.3 ms`)
- `Gate SX`: exact Haar $F_{\text{avg}} =$ **`0.9744`** (`867.2 ms`)
- `2-Qubit CZ` (in `8×8` `Q0 ⊗ Q1 ⊗ Spectator TLS` with residual $ZZ$ crosstalk): exact 2Q Haar $F_{\text{avg}} >$ **`0.95`** (`1.99 s`).

### 2.4 Hybrid AI × Quantum Physics: Zero-Shot Neural Quantum Controller

Training a 2-layer Rust MLP (`NeuralQuantumController`) end-to-end through `lindblad_evolve_driven_adjoint_batch` + `partial_trace_env` on a 3×3 grid of drifting TLS defects with **zero supervised pulse labels** (`5.36 s` total training time) yields zero-shot microsecond pulse compilation on unseen TLS defects:

| Unseen Drifting TLS Defect | Zero-Shot Exact Haar $F_{\text{avg}}$ | Compile Latency | Speedup vs. GRAPE (~900 ms) |
|---|---:|---:|---:|
| $\omega_E = 0.35, g_{\text{swap}} = 0.75$ | **0.9857** | **31.8 µs** | **~28,300×** |
| $\omega_E = 0.50, g_{\text{swap}} = 0.90$ | **0.9860** | **136.1 µs** | **~6,600×** |
| $\omega_E = 0.25, g_{\text{swap}} = 0.95$ | **0.9838** | **60.3 µs** | **~14,900×** |
| $\omega_E = 0.45, g_{\text{swap}} = 0.65$ | **0.9861** | **37.1 µs** | **~24,200×** |

### 2.5 Non-Markovian Randomized Benchmarking under Persistent Hidden-TLS

Evaluating deep random sequences from `{X, Y, H, SX}` continuously on a persistent 4×4 `Qubit ⊗ TLS` system (without resetting the TLS between gates) at an unseen TLS defect ($\omega_E = 0.38, g_{\text{swap}} = 0.80$), compiled in **`20.7 µs/gate`** from a single `22.9 KB` `UniversalGateCompiler`:

| Circuit Depth $L$ | Naive Survival $F(L)$ | Dark Forest $F(L)$ | Naive EPG | Dark Forest EPG |
|---:|---:|---:|---:|---:|
| 1 | 0.9105 | **0.9954** | 8.95% | **0.46%** |
| 2 | 0.5414 | **0.9816** | 35.62% | **0.93%** |
| 4 | 0.5480 | **0.9636** | 22.17% | **0.94%** |
| 8 | 0.4592 | **0.9174** | 41.11% | **1.12%** |
| 12 | 0.5715 | **0.9037** | 7.48% | **0.88%** |
| 16 | 0.5261 | **0.8623** | 8.43% | **1.00%** |

### 2.6 2-Qubit Zero-Shot Neural Compiler, Neural QEC, Stiff `expm`, & Error Mitigation

- **Padé(6,6) `expm` + Exact Fréchet Adjoint (`expm.rs`)**: Unconditionally unitary (`U† U = I` to `< 1e-10`) on stiff 2-qubit Hamiltonians (`dt = 2.5, |H| > 4`), matching central finite differences in a single `2d × 2d` `expm` backward pass.
- **2-Qubit Zero-Shot Neural Compiler (`neural_2q.rs`)**: Compiles 4-channel `CZ` pulses in `8×8` `Q0 ⊗ Q1 ⊗ Spectator-TLS` space in **`26.0 µs`** (`16.7 KB` checkpoint, **`0.9477–0.9584`** exact 2Q Haar fidelity on unseen crosstalk + TLS).
- **Differentiable Neural QEC Syndrome Decoder (`qec.rs`)**: Under dual-pair correlated crosstalk bursts (`p_single=0.02, p_01=0.15, p_12=0.15`), lifts 3-qubit logical fidelity from **`0.8000` (Majority-Vote LUT) → `0.9733`** (**7.5× fewer logical errors**) while strictly preserving CPTP trace.
- **Differentiable PEC & Richardson ZNE (`mitigation.rs`)**: Recovers unbiased `<X> = 1.000` from a 15% depolarizing channel (`raw = 0.800`) and cuts dephasing error by `> 85%` via 3-point Richardson extrapolation.
