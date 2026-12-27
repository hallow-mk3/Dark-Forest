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

### 0. Head-to-Head Showdown: Dark Forest vs. PyTorch 2.11 (RTX 5070 CUDA + CPU) & Dense Quantum Simulators
Reproduce on your machine with `python benchmark/bench_showdown.py` (NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch `2.11.0+cu128`, NumPy `2.5.5`):

| Arena | Workload | PyTorch 2.11 CUDA | **Dark Forest** | **Dark Forest Advantage** |
|---|---|---:|---:|---|
| **AI Long-Context GPU** | Delta-Rule Scan (`BH=32, D=64, T=1,024`) | 185.00 ms | **2.334 ms** (`16 KB` SMEM) | **79.3× faster** |
| **AI Long-Context GPU** | Delta-Rule Scan (`BH=32, D=64, T=4,096`) | 732.57 ms | **10.176 ms** (`16 KB` SMEM) | **72.0× faster** |
| **Open Quantum GPU** | Lindblad `complex128` (`4×4`–`32×32`, Fwd+Adj) | 58.05–79.69 ms | **16.49–23.13 ms** | **3.1×–4.4× faster** |
| **20-Qubit Dynamics** | 20Q Interacting Chain (`2^20` Hilbert space) | 67.45 ms (`16.4 MB`) | **7.48 ms (`30.6 KB`)** | **9.0× faster · 535× less RAM** |
| **50-Qubit Dynamics** | 50Q Interacting Chain (`2^50 ≈ 1.1e15` space) | `16.8M GB` (**OOM**) | **29.50 ms (`90.6 KB`)** | **Runs where dense OOMs (`1.9e11×` less RAM)** |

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
- **Real Google Quantum AI 105Q Willow Hardware Validation (`replay_google_willow`)**: Evaluates Dark Forest's **no-device-prior, zero-label, online syndrome-fitted Exact 1D Tensor-Network / MPS Coset Partition-Function Decoder (`ExactMpsCosetDecoder`)** — contracting ALL $2^{|E|}$ error subsets along time $r = 0 \dots R$ with exact bond dimension $2^4 \times 2 = 32$ (zero `m > 14` fallback, `2.2×–3.4×` faster at `27–111 µs/shot`) alongside our unified DeltaNet residual **`QuantumDeltaDecoder`** (`+3.8–8.9 µs/shot`) across **4 Willow `d=3` runs (`180,000` held-out shots, `DOI: 10.5281/zenodo.13273331`)**:
  - **`q10_7/X/r30` (`45k` shots)**: **`18.44%` LER** (`82.8 µs/shot`) — beats uncalibrated Static MWPM (`27.06%`), Google `Correlated Matching (SI1000: 19.40%)`, Google `Correlated Matching (RL: 18.87%)`, Google `Harmony (RL: 18.72%)`, and Google `Libra Tensor/NN (RL: 18.50%)`, and ties Google `Harmony (SI1000: 18.43%)` with **zero logical labels & zero device prior**.
  - **`q10_7/Z/r30` (`45k` shots)**: **`16.15%` LER** (`99.4 µs/shot`) — beats Static MWPM (`22.32%`) and Google `Correlated Matching (SI1000: 16.55%)` by `-0.40%` abs LER.
  - **`q6_7/X/r30` (`45k` shots)**: **`26.92%` LER** (`110.7 µs/shot`) — beats Static MWPM (`33.14%`), Google `Correlated Matching (SI1000: 27.71%)`, and Google `Harmony (SI1000: 27.24%)`.
  - **`q10_7/X/r10` (`45k` shots)**: **`5.71%` LER** (`27.3 µs/shot`) — beats Static MWPM (`9.06%`) and ties Google `Correlated Matching (SI1000: 5.67%)`.
- **Production Circuit-Level QEC Decoder on Real Google 105Q Willow Hardware (`replay_willow_scaling`, `stim_dem`, `hypergraph_decoder`, `joint_mps`, `streaming_qec`, `qec_ffi`, `qec_bp.cu`)**: Full Stim circuit compiler (`REPEAT`, `SHIFT_COORDS`, full Clifford set, embedded noise channels, Willow/SI1000 gate-timing priors, JSON checkpoints) + zero-allocation flat-CSR Forward-Backward Fractional Sum-Product BP (CPU & RTX 5070 `sm_120` CUDA batched kernel) + recency-window causal GPU BP-EM calibration (`prim_msg_weight = 1.0`, zero logical labels) + **Exact Zero-Truncation `256×256×2` Transfer-Matrix Joint X+Z MPS** (`d=3`) + **Exact Joint X+Z Free-Energy Conditioned Dual-MWPM Ensemble** (`d >= 5`, capturing cross-sector Pauli-Y Bayes factors & entropic degeneracy) + Soft Analog IQ readout + overlapping sliding-window `StreamingQecDecoder` + C99 FFI ABI (`include/darkforest_qec.h`) + Python SDK (`CircuitDem`, `QecDecoder`, `StreamingQecDecoder`) + CLI (`qec-compile`, `qec-calibrate`, `qec-decode`, `qec-bench`). Across **`270,000` held-out real Willow shots** (`recency=2`, strictly causal, **0 real hardware labels, 0 offline RL tuning, 0 neural training**):
  - **`mode=max` (`Exact Zero-Truncation Joint-XZ MPS` for `d=3`, `Exact Joint-XZ Free-Energy Ensemble` for `d >= 5`)** — **6/6 significant wins vs SI1000, Corr-RL & Harmony SI1000; 6/6 ahead (4 sig. wins) vs Harmony RL; 0 losses (2 sig. wins + 4 statistical ties, ahead on 3/6) vs Google Libra Tensor/NN**:
    - **`d = 3` (`q10_7/X/r30`, 45k shots)**: **`16.65%`** (`62.7 µs/shot`) — **beats ALL 5 Google decoders**, vs Libra NN (`18.50%`: **`-1.85%`**, $p = 2.54 \times 10^{-33}$).
    - **`d = 3` (`q10_7/Z/r30`, 45k shots)**: **`13.98%`** (`62.5 µs/shot`) — **beats ALL 5 Google decoders**, vs Libra NN (`14.42%`: **`-0.44%`**, $p = 8.46 \times 10^{-4}$).
    - **`d = 3` (`q10_7/X/r10`, 45k shots)**: **`4.94%`** (`16.2 µs/shot`) — beats SI1000, Corr-RL, Harmony SI1000; ties Harmony RL (`5.01%`) & **Libra NN (`4.94%`, `+0.01%`, $p = 0.921$)**.
    - **`d = 3` (`q6_7/X/r30`, 45k shots)**: **`24.43%`** (`63.2 µs/shot`) — beats SI1000, Corr-RL, Harmony SI1000; ties Harmony RL (`24.85%`) & **Libra NN (`24.37%`, `+0.06%`, $p = 0.741$)**.
    - **`d = 5` (`q6_7/X/r30`, 45k shots)**: **`9.18%`** (`821.8 µs/shot`, $\epsilon_5 = 0.337\%$, **$\Lambda_{3\to 5} = 1.99\times$**) — beats SI1000 (`11.36%`, `-2.17%`), Corr-RL (`10.66%`, `-1.48%`), Harmony SI1000 (`10.29%`, `-1.10%`), Harmony RL (`9.60%`, `-0.42%`, $p = 2.96 \times 10^{-4}$); **ahead / tie vs Libra NN (`9.31%`, `-0.13%`, $p = 0.264$)**.
    - **`d = 7` (`q6_7/X/r30`, 45k shots)**: **`5.43%`** (`3.08 ms/shot`, $\epsilon_7 = 0.191\%$, **$\Lambda_{5\to 7} = 1.76\times$**) — beats SI1000 (`6.95%`, `-1.52%`, $p = 5.07 \times 10^{-43}$), Corr-RL (`6.73%`, `-1.30%`, $p = 4.63 \times 10^{-35}$), Harmony SI1000 (`6.07%`, `-0.64%`, $p = 2.06 \times 10^{-10}$), Harmony RL (`5.82%`, `-0.39%`, $p = 4.96 \times 10^{-5}$); **statistical tie vs Libra NN (`5.29%`, `+0.14%`, $p = 0.135$)**.
  - **`mode=realtime` (fast CSR BP + GPU BP-EM `em_iters=3` + bounded Free-Energy MWPM `K=1`)**: `d=3` `17.41%` (`49.0 µs`), `r10` `5.14%` (**`10.8 µs/shot` = `1.08 µs/round`**), `Z_r30` `14.65%` (`46.7 µs`), `q6_7` `24.80%` (`50.1 µs`), `d=5` `9.37%` (`227.1 µs`, ties Libra `9.31%`), `d=7` `5.69%` (`635.8 µs`, ties Harmony RL `5.82%`).
  - **Persistent GPU `CudaQecContext` Batched BP (RTX 5070 `sm_120`, `batch=512 × 20`)**: Willow `d=3` **`14.79 µs/shot`** (`67.6 shots/ms`), `d=5` **`101.14 µs/shot`** (`9.9 shots/ms`), `d=7` **`242.09 µs/shot`** (`4.1 shots/ms`).
  - **Simulated Rotated Surface Code Scaling (`p_data = 0.004`, `MPP` rounds)**: `d=3` (`0.4 µs`), `d=5` (`1.0 µs`), `d=7` (`3.2 µs`), `d=9` (`9.4 µs`, 81 data q), `d=11` (`14.7 µs`, 121 data q).
- **Calibration-Free 3D Space-Time Rotated Surface Code (`surface_code_3d_drift`)**: Scales to `d = 3` rotated surface code (9 data + 4 Z-stabilizers × 3 noisy rounds = 16 space-time detectors, 57 DEM edges: space-like data, time-like measurement, and diagonal hook errors) via exact **`O(|E|)` analytical detector-correlation autograd** (no $2^n$ blowup) + **`274 ns/shot` exact 3D MWPM**, cutting logical error rate from **`24.25%` → `16.03%`** (Oracle: `14.56%`) with zero calibration shots.
- **AWG / FPGA Hardware Control-Plane & Real QPU Log Loader (`hardware_export`)**: Compiles `(u_x, u_y, u_z)` pulses to 14/16-bit IQ-modulated, cryogenic-pre-distorted DAC waveforms with native **QICK/RFSoC**, **Quantum Machines OPX/QUA**, **Qiskit OpenPulse**, and interleaved `[i16]` DMA exports, plus Stim/Google `.01`/`.b8`/JSON syndrome stream loaders.
- **Differentiable 10–50+ Qubit Open-Quantum-System MPS / TEBD Solver (`bench_mps_tebd_50q`)**: Breaks the dense `64×64` (6-qubit) exponential wall with canonical `f64` complex Matrix Product States + Jacobi SVD + 2nd-order Trotter-Suzuki TEBD + local $T_1 / T_\phi$ quantum-trajectory noise (`1e-10` exact dense parity on 6Q). Evolves a **50-qubit interacting chain (`2^50 ≈ 1.12 × 10^15` Hilbert space)** in **`90.6 KB` RAM** and **`26.27 ms`** (`trunc_err = 1.56e-9`), and optimizes 20-qubit coupled control pulses (`ZZ = 0.25`) to **`563,506×` lower MSE** (`3.344 → 0.000006`) in **`0.54 s`**.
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

### 4. Deterministic AI / LLM Runtime & Unified $O(1)$ HybridDeltaLM
- **CUDA Fused Shared-Memory Delta-Rule Scan (`bench_delta_cuda`, `delta_scan.cu`)**: Native `sm_120` (RTX 5070) fused kernel keeping each `(batch, head)` $D \times D$ fast-weight state strictly in **`16.0 KB` on-chip SMEM** ($O(1)$ VRAM for arbitrary sequence length $T$): **`8.34e-7`** CPU parity, **`13.8M head-tokens/sec`** at `T = 1,024` (**`11.1×`** faster than CPU), and **`1.05M` head-tokens (`T = 32,768`) in `85.3 ms`** (`12.3M head-tokens/sec`).
- **Full Trainable & $O(1)$-Streaming `HybridDeltaLM` (`train_hybrid_delta_lm`)**: Multi-layer differentiable language model uniting **Local Sliding-Window Causal Attention** with **Error-Correcting Delta-Rule Fast-Weight Recurrence** (the exact same recurrent fast-weight primitive used in `QuantumDeltaDecoder`), verified by central finite-difference gradient checks. On TinyShakespeare, `HybridDeltaLM` beats matched-size standard `GPT-2` on held-out validation perplexity (**`22.53`** vs `23.99`) while streaming `4,096` tokens at **`47,085 tokens/sec`** in **`10.2 KB`** strictly constant $O(1)$ RAM (**`300.6×` smaller** than standard KV cache at 4K, **`4,810×` smaller** at 64K).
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

## Production Interfaces (CLI · C99 FFI · Python SDK)

### 1. Standalone CLI (`darkforest_cli`)
```bash
# Build with optional CUDA acceleration
cargo build --release -p darkforest-core --features cuda --bin darkforest_cli

# Check version & CUDA status
./target/release/darkforest_cli --version

# Compile a Stim circuit to a reusable JSON DEM
darkforest_cli qec-compile data/google_willow_d3/circuit_ideal.stim --out willow_d3_dem.json --prior willow --p 0.003

# Strictly causal zero-label calibration (add --cuda for GPU BP-EM)
darkforest_cli qec-calibrate willow_d3_dem.json data/google_willow_d3/detection_events.b8 --out weights.json --shots 4500 --cuda

# Batch decode (.b8) in realtime / balanced / max mode
darkforest_cli qec-decode willow_d3_dem.json data/google_willow_d3/detection_events.b8 --weights weights.json --mode max --shots 1000

# Bounded-memory sliding-window streaming decode
darkforest_cli qec-stream willow_d3_dem.json data/google_willow_d3/detection_events.b8 --weights weights.json --shots 50

# End-to-end held-out Willow benchmark
darkforest_cli qec-bench data/google_willow_d3 --mode realtime
```

### 2. Linkable C99 Shared Library (`darkforest_qec.h`)
Building `darkforest-core` emits `darkforest_core.dll` / `darkforest_core.dll.lib` (or `.so` / `.dylib` on Unix) with a panic-safe (`catch_unwind`) C99 ABI including:
- `df_qec_version`, `df_qec_last_error`
- `df_qec_decoder_from_stim_file`, `df_qec_decoder_from_stim_str`, `df_qec_decoder_from_dem_json`
- `df_qec_decoder_calibrate_b8`, `df_qec_decoder_decode_shot`, `df_qec_decoder_decode_shot_soft`, `df_qec_decoder_decode_batch_b8` (zero-clone thread-safe), `df_qec_decoder_save_weights`, `df_qec_decoder_load_weights`
- `df_qec_stream_from_decoder`, `df_qec_stream_dets_per_round`, `df_qec_stream_push_round`, `df_qec_stream_flush`, `df_qec_stream_reset`, `df_qec_stream_free`

See [c_qec_smoke.c](darkforest-core/examples/c_qec_smoke.c) for a complete standalone C99 integration example.

### 3. Typed Python SDK (`darkforest`)
```powershell
# Build & install the CUDA-enabled Python extension and run pytest
powershell -ExecutionPolicy Bypass -File scripts/build_python.ps1
```
```python
import darkforest

dem = darkforest.CircuitDem.from_stim_file("data/google_willow_d3/circuit_ideal.stim", prior="willow", base_p=0.003)
dec = darkforest.QecDecoder.from_dem(dem, mode="realtime")
dec.calibrate_b8(open("data/google_willow_d3/detection_events.b8", "rb").read(), 1000)
preds = dec.decode_batch_b8_cuda(det_bytes, 512) if darkforest.has_cuda() else dec.decode_batch_b8(det_bytes, 512)

# Multi-observable (up to 64 logical observables) & exact memory telemetry
obs_mask = dec.decode_shot_multi([False] * dec.num_detectors)
mem_kb = dec.memory_bytes() / 1024

stream = darkforest.StreamingQecDecoder.from_decoder(dec)
chunk = stream.push_round([False] * stream.dets_per_round)
tail = stream.flush()
```

### 4. Closed-Loop Surface-Code Self-Healing & Packaging (`DemPhysicsBridge`, CMake, Docker, Release Bundle)
- **Closed-loop Surface-Code Syndrome-to-Pulse Healing (`DemPhysicsBridge`)**: Maps Stim-compiled rotated surface-code hyperedges to physical data qubits, inverts drifting hidden-TLS coupling via exact `4×4` `f64` Lindblad dynamics, and compiles 14-bit IQ AWG decoupling pulses via `NeuralQuantumController` in **`23.3 µs`**:
  - `cargo run --release -p darkforest-core --bin surface_code_self_healing`
  - Measured (`d=3, R=3`, drifted `Q4`): localized **`Q4` (`exact=true`)**, physical gate infidelity **`34.17% → 3.25%` (`10.51×`)**, LER **`1.30%` (static) / `0.62%` (oracle decoder-only) → `0.15%` (`8.67×` vs. static · `4.17×` vs. oracle)**.
- **Exact $\mathbb{F}_2$ Walsh-Hadamard 3/4-Body Cumulant Inversion**: Möbius inversion cancels all lower-order errors identically (see [DARK_FOREST_QEC_PAPER.md](docs/DARK_FOREST_QEC_PAPER.md)).
- **100% Audit Remediation**: All findings in [AUDIT_REPORT.md](docs/AUDIT_REPORT.md) resolved, including `RwLock`-synchronized `Storage` thread-safety (Audit 1.5), `TcpTransport` auth & frame limits (2.1, 2.2), and host-side CUDA `d_head` checks (2.4).
- **Cross-Platform Packaging**:
  - CMake target `darkforest::qec` ([CMakeLists.txt](darkforest-core/CMakeLists.txt)) & `pkg-config` ([darkforest_qec.pc.in](darkforest-core/darkforest_qec.pc.in))
  - Reproducible multi-stage container ([Dockerfile](Dockerfile))
  - Cross-platform CI matrix (`ubuntu`/`windows`/`macos` in [ci.yml](.github/workflows/ci.yml)) & automated release wheels/bundles ([release.yml](.github/workflows/release.yml))
  - Local verified Windows release bundle: `powershell -ExecutionPolicy Bypass -File scripts/build_release_bundle.ps1`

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
