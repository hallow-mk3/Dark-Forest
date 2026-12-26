# Dark Forest

**A compiled Rust & CUDA autograd engine uniting AI and Noisy Quantum Hardware Physics.**  
*Zero Python required. Single native binary. 3.4×–7.1× faster than PyTorch on open-quantum-system dynamics.*

Dark Forest started as a deterministic, zero-allocator-surprise Rust & CUDA AI training engine (`StaticGPT2`, custom fused attention kernels, `< 12 MB` binary). Today, that same Rust autograd core fuses **neural networks** directly with **differentiable open-quantum-system physics**—enabling neural networks to discover hidden quantum hardware defects and compile noise-immune quantum gates in **20–35 microseconds**.

---

## Why Unite AI and Quantum Physics in Rust?

Modern AI frameworks (PyTorch, JAX) are built around Python dispatch for huge real-valued tensors. When you combine **AI** with **real noisy quantum hardware** (superconducting qubits, oxide TLS defects, cryogenic pulse distortion, finite-shot readout), you need:
- **Neural networks + complex-valued Wirtinger autograd on the same tape** so gradients flow seamlessly from quantum density matrices ($\rho$) straight into neural weights ($\phi$).
- **Near-zero dispatch overhead** on $2^n \times 2^n$ complex density matrices unrolled across dozens of ODE steps.
- **Deterministic, sub-millisecond deployment** (`~22 KB` JSON checkpoints + a single Rust binary) fast enough to run beside a dilution refrigerator inside a qubit's coherence window.

```text
                       ┌───────────────────────────────────────────┐
                       │      Dark Forest Rust + CUDA Core         │
                       │  Tensor · Value Autograd · AdamW · CUDA   │
                       └─────────────┬──────────────┬──────────────┘
                                     │              │
                 ┌───────────────────▼───┐      ┌───▼────────────────────────┐
                 │   AI & LLM Runtime    │      │  Quantum Physics Engine    │
                 │ · StaticGPT2 (CUDA)   │      │ · Complex / Wirtinger Grad │
                 │ · Fused Attention     │      │ · f64 Heisenberg Adjoint   │
                 │ · QuantumMLP / LoRA   │      │ · Partial Trace & BLP      │
                 │ · Zero-alloc training │      │ · SPAM Readout & Shot NLL  │
                 └───────────────────┬───┘      └───┬────────────────────────┘
                                     │              │
                                     └──────┬───────┘
                                            ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │        Hybrid AI × Quantum Hardware Control              │
                 │  Raw QPU Shots ─▶ Neural Observer ─▶ Neural Compiler     │
                 │         (25 µs end-to-end · 22.5 KB checkpoint)          │
                 └──────────────────────────────────────────────────────────┘
```

---

## Headline Numbers (All Reproducible)

### 1. Dark Forest vs. PyTorch on Open Quantum Systems (`f64` / `complex128`)
Head-to-head benchmark (`python benchmark/bench_quantum_vs_pytorch.py`, Batch = 6, 20 RK4 steps, full forward + backward):

| Hilbert Space | PyTorch CPU `complex128` | Dark Forest Rust `f64` Batched Adjoint | Speedup |
|---|---:|---:|---:|
| **2-body (`4×4`: Qubit + 1 TLS)** | 32.24 ms | **4.51 ms** | **7.1× faster** |
| **3-body (`8×8`: Qubit + 2 TLS)** | 44.91 ms | **7.68 ms** | **5.8× faster** |
| **4-body (`16×16`: 2 Qubits + 2 TLS)** | 80.47 ms | **23.69 ms** | **3.4× faster** |

### 2. Autonomous Hidden-TLS Discovery & Microsecond Neural Pulse Compilation
Real superconducting qubits couple to unobserved microscopic **Two-Level System (TLS)** defects that steal excitation and bounce it back, breaking standard Markovian Lindblad theory.

- **Hidden-TLS Discovery (`discover_hidden_tls`)**: Detects BLP information backflow ($\mathcal{N}_{\text{BLP}} = 0.7486 > 0$), cuts fit MSE by **2,205×** vs. Markovian Lindblad, and lifts $|0\rangle \to |1\rangle$ gate fidelity on true hardware from **`0.4411` → `0.9912`** (**63.3× fewer errors**).
- **Zero-Shot Neural Quantum Compiler (`neural_quantum_controller`)**: Trained purely through the `f64` adjoint physics engine (**zero supervised pulse labels**); compiles `0.984–0.986` exact Haar-fidelity pulses for unseen drifting TLS defects in **`31.8 µs`** (**~28,000× faster than GRAPE**).
- **End-to-End Autonomous QPU Stabilizer (`autonomous_qpu_stabilizer`)**: Takes **raw 1,000-shot noisy measurements** → neural observer → neural pulse compiler → **`0.987–0.989` exact Haar fidelity** in **`25.1–34.5 µs`** from a **`22.5 KB`** checkpoint.

- **2-Qubit Zero-Shot Neural Entangling Gate Compiler (`neural_2q_compiler`)**: Trained end-to-end across all 16 Pauli basis operators in `8×8` `Q0 ⊗ Q1 ⊗ Spectator-TLS` space; compiles 4-channel `CZ` gates for unseen crosstalk + TLS in **`26.0 µs`** (**~75,000× faster than 2Q GRAPE**, `16.7 KB` checkpoint, up to **`0.9584`** exact 2Q Haar fidelity).
- **Closed-Loop "Syndrome-to-Pulse" Self-Healing QEC (`self_healing_qec`)**: Observes **only live 4-bit stabilizer syndromes** (zero data-qubit calibration, zero QPU pauses), updates a 16-byte fast LUT immediately, and triggers `NeuralQuantumController` (**`30.6 µs/qubit`**) to physically decouple drifting hidden TLS defects (`27.37%` → `2.68%` gate infidelity, **10.2× lower**). Cuts 5-qubit logical error rate from **`3.07%` (Static MWPM) → `1.92%` (Decoder-Only) → `0.74%` (Self-Healing QEC, 4.15× lower)**.
- **Real Google Quantum AI 105Q Willow Hardware Validation (`replay_google_willow`)**: Evaluates a **no-device-prior, online syndrome-fitted** 240-detector XY-correlated **Exact Coset-ML (`Z_0` vs `Z_1` Partition-Function)** decoder (fitting primary edge probabilities `p_ij` and 16 empirical Pauli-Y weights strictly causally on prior windows `0..w` of raw `.b8` detection events; zero logical labels, zero RL) across **4 Willow `d=3` runs (`180,000` held-out shots, `DOI: 10.5281/zenodo.13273331`)**:
  - Beats uncalibrated Static Uniform MWPM on all 4 runs (`-3.16%` to `-8.07%` abs LER, McNemar `z = +23.6` to `+37.9`, `p < 1e-122`).
  - Achieves a **statistical tie (`p > 0.01`) with Google's `Correlated Matching (SI1000 prior)` on all 4/4 runs** (`18.99%` vs `19.40%` on dev `q10_7/X/r30`, and `+0.15%–+0.30%` on the 3 fresh blind runs `q10_7/X/r10`, `q10_7/Z/r30`, `q6_7/X/r30`), while losing to Google's stronger RL/Harmony/Libra decoders (`+0.49%–+3.48%` on the 3 fresh runs).
- **Calibration-Free 3D Space-Time Rotated Surface Code (`surface_code_3d_drift`)**: Scales to `d = 3` rotated surface code (9 data + 4 Z-stabilizers × 3 noisy rounds = 16 space-time detectors, 57 DEM edges: space-like data, time-like measurement, and diagonal hook errors) via exact **`O(|E|)` analytical detector-correlation autograd** (no $2^n$ blowup) + **`274 ns/shot` exact 3D MWPM**, cutting logical error rate from **`24.25%` → `16.03%`** (Oracle: `14.56%`) with zero calibration shots.
- **AWG / FPGA Hardware Control-Plane & Real QPU Log Loader (`hardware_export`)**: Compiles `(u_x, u_y, u_z)` pulses to 14/16-bit IQ-modulated, cryogenic-pre-distorted DAC waveforms with native **QICK/RFSoC**, **Quantum Machines OPX/QUA**, **Qiskit OpenPulse**, and interleaved `[i16]` DMA exports, plus Stim/Google `.01`/`.b8`/JSON syndrome stream loaders.
- **CUDA Batched `f64` Lindblad Forward & Heisenberg Adjoint (`bench_quantum_cuda`)**: Native `sm_120` (RTX 5070) complex128 CUDA kernel scaling from `4×4` (2-body) to **`64×64` (6-body, `65.7 ms` Fwd+Adj, `Tr(ρ) = 1.0000000`, `< 3e-8` CPU parity)**.
- **Differentiable Neural QEC Syndrome Decoder (`neural_qec_decoder`)**: Trained directly through a 3-qubit CPTP density-matrix QEC cycle; lifts logical fidelity under dual-pair correlated crosstalk bursts from **`0.8000` (Majority-Vote LUT) → `0.9733`** (**7.5× fewer logical errors**).
- **Stiff Padé(6,6) `expm` + Fréchet Adjoint & Error Mitigation**: Unconditionally unitary `expm` propagator (`U† U = I` to `1e-14`) with exact `D_exp(A†)[G]` Fréchet adjoint, plus differentiable **Probabilistic Error Cancellation (PEC)** and **Richardson Zero-Noise Extrapolation (ZNE)**.

### 3. Non-Markovian Randomized Benchmarking (Persistent Hidden-TLS, Unseen Defect)
Running `randomized_benchmarking_tls` compiles `{X, Y, H, SX}` in **`20.7 µs/gate`** and executes deep random circuits ($L = 1 \dots 16$) **without resetting the TLS between gates**:

| Circuit Depth $L$ | Naive Survival $F(L)$ | Dark Forest $F(L)$ | Dark Forest EPG |
|---:|---:|---:|---:|
| 1 | 0.9105 | **0.9954** | **0.46%** |
| 2 | 0.5414 | **0.9816** | **0.93%** |
| 4 | 0.5480 | **0.9636** | **0.94%** |
| 8 | 0.4592 | **0.9174** | **1.12%** |
| 16 | 0.5261 | **0.8623** | **1.00%** |

### 4. Deterministic AI / LLM Runtime & $O(1)$ Hybrid DeltaNet Memory
- **Differentiable Surprise-Gated Delta-Rule & TTT Associative Memory (`bench_ai_delta_memory`)**: Upgrades $O(1)$ associative memory beyond Hebbian accumulation (`12.8×` lower non-orthogonal recall MSE, `6.3×` lower variable-overwrite MSE, **`919,148 tokens/sec`** at `16 KB` RAM vs `2,048 KB` KV cache, and `4,305×` MSE drop via end-to-end `Value` autograd TTT meta-training).
- **Multi-Head Hybrid Sliding-Window + Delta-Rule Attention (`bench_hybrid_deltanet`)**: At `L = 4,096` tokens (8 overwritten passkeys far outside `W = 32`), Sliding-Window drops to `0.0000` and Hybrid Hebbian to `-0.0024`, while **Hybrid DeltaNet** holds **`0.7762`** cosine recall in **`50 KB` $O(1)$ RAM** (`82×` smaller than standard KV cache) at **`192,827 tokens/sec`**.
- Trains a 12-layer GPT-2 end-to-end on an 8 GB laptop GPU in a `< 12 MB` Rust + CUDA binary with **zero per-step `cudaMalloc`/`cudaFree`**.
- Custom warp-parallel online-softmax fused attention reaches sequence length **131,072 in 1.5 GB** in isolation.

---

## Try It in 60 Seconds

```bash
# 1. Verify all 34 Quantum + AI autograd & finite-difference tests
cargo test --release -p darkforest-core --test quantum_autograd_test

# 2. Closed-Loop Syndrome-to-Pulse Self-Healing QEC (4.15x lower LER, 30.6 µs live pulse heal)
cargo run --release -p darkforest-core --bin self_healing_qec

# 3. Calibration-Free 3D Space-Time Rotated Surface Code (d=3, R=3, 274 ns/shot exact MWPM)
cargo run --release -p darkforest-core --bin surface_code_3d_drift

# 4. CUDA Batched f64 Lindblad Adjoint Benchmark (4x4 through 64x64 on GPU)
cargo run --release -p darkforest-core --features cuda --bin bench_quantum_cuda

# 5. 2-Qubit Zero-Shot Neural Entangling Gate Compiler (26 µs CZ under TLS)
cargo run --release -p darkforest-core --bin neural_2q_compiler

# 3. Differentiable Neural QEC Syndrome Decoder under correlated crosstalk
cargo run --release -p darkforest-core --bin neural_qec_decoder

# 2. Non-Markovian Randomized Benchmarking (Universal 4-gate neural compiler, 20.7 µs/gate)
cargo run --release -p darkforest-core --bin randomized_benchmarking_tls

# 3. End-to-End Autonomous QPU Stabilizer (raw noisy shots -> decoupled gate in ~30 µs)
cargo run --release -p darkforest-core --bin autonomous_qpu_stabilizer

# 4. Closed-loop Hidden-TLS Discovery & Decoupling (63.3x error reduction)
cargo run --release -p darkforest-core --bin discover_hidden_tls

# 5. Benchmark Dark Forest vs. PyTorch complex128 autograd
python benchmark/bench_quantum_vs_pytorch.py

# 6. Connect to IBM Quantum (or test offline with --mock)
python scripts/ibm_quantum_bridge.py --mock --shots 4000 --gate X
```

---

## Repository Map

| Path | What's Inside |
|---|---|
| `darkforest-core/src/quantum/` | Complex/Wirtinger autograd, `f64` Heisenberg adjoints, partial trace & BLP witness, Bowdrey 1Q & Pauli-basis 2Q fidelity, cryogenic FIR distortion, SPAM readout, FIM active experiment design, `NeuralQuantumController`, `AutonomousQPUStabilizer`, `UniversalGateCompiler` |
| `darkforest-core/src/{autograd,tensor,nn,engine}` | Deterministic Rust autograd engine, `AdamW`/`SGD`, `StaticGPT2`, LoRA, paged KV-cache |
| `darkforest-cuda/` | Custom CUDA kernels (fused attention, matmul, layernorm, quantization) |
| `darkforest-py/` | PyO3 Python bindings (`learn_quantum_hardware_json`, `synthesize_decoupling_gate_json`, `PyTensor`, `PyEngine`) |
| `scripts/ibm_quantum_bridge.py` | Ready-to-run Qiskit Runtime `SamplerV2` bridge for real IBM Quantum QPUs |
| `docs/QUANTUM_PAPER.md` | Mathematical derivations (Heisenberg RK4 adjoint, partial trace VJP, Bowdrey/Pauli fidelity) & full empirical tables |

---

## Contributing

We welcome Rust systems engineers, ML researchers, and quantum physicists! See [CONTRIBUTING.md](CONTRIBUTING.md) for high-impact open issues, including:
- **CUDA batched `f64`/`f32` Lindblad adjoint kernels** for 5–7 qubit chip patches
- **Real IBM Quantum / IQM hardware datasets** demonstrating live BLP backflow and neural pulse decoupling
- **2-qubit Universal Neural Compiler** (`CZ` / `CNOT` / `iSWAP` under spectator TLS + $ZZ$ crosstalk)
- **bf16 / mixed-precision & tensor-core attention** for the `StaticGPT2` AI runtime

---

## License

MIT
