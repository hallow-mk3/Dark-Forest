"""
Dark Forest vs. PyTorch 2.11 (CUDA + CPU) vs. SciPy/NumPy — Head-to-Head Showdown.

Measures exact, apples-to-apples wall-clock speed and memory on the SAME machine
(RTX 5070 GPU + CPU) across 3 core frontiers:
  Arena 1 (AI):      Fused Delta-Rule Fast-Weight Scan (Dark Forest CUDA sm_120 vs PyTorch CUDA)
  Arena 2 (Quantum): Open-Quantum-System Lindblad f64/complex128 (Dark Forest Rust/CUDA vs PyTorch CUDA/CPU & SciPy)
  Arena 3 (Quantum): 10Q -> 50Q Interacting Qubit Chains (Dark Forest MPS/TEBD vs Dense PyTorch CUDA Wall)

Usage:
  python benchmark/bench_showdown.py
"""

import re
import subprocess
import time
import numpy as np
import torch


def run_rust_bin(exe_path: str) -> str:
    res = subprocess.run([exe_path], capture_output=True, text=True, check=True)
    return res.stdout


def pytorch_cuda_delta_scan(bh: int, seq_len: int, d: int, device: str = "cuda"):
    """Exact same Delta-Rule recurrence in PyTorch 2.11 on RTX 5070 CUDA."""
    torch.manual_seed(42)
    q = torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)
    k = torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)
    v = torch.randn(bh, seq_len, d, device=device, dtype=torch.float32)
    alpha = 0.995
    beta = 0.85

    def run_once():
        qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-5)
        kn = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-5)
        m = torch.zeros(bh, d, d, device=device, dtype=torch.float32)
        out = torch.empty(bh, seq_len, d, device=device, dtype=torch.float32)
        for t in range(seq_len):
            qt = qn[:, t, :].unsqueeze(1)  # [BH, 1, D]
            kt = kn[:, t, :].unsqueeze(1)  # [BH, 1, D]
            vt = v[:, t, :]                # [BH, D]
            out[:, t, :] = torch.bmm(qt, m).squeeze(1)
            pred = torch.bmm(kt, m).squeeze(1)
            err = vt - alpha * pred
            m = alpha * m + beta * torch.bmm(kt.transpose(1, 2), err.unsqueeze(1))
        return out

    # Warmup
    _ = run_once()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = run_once()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def pytorch_lindblad_rk4(batch: int, dim: int, steps: int, device: str, with_grad: bool):
    """Open-quantum-system complex128 Lindblad RK4 forward (+ optional backward) in PyTorch."""
    torch.manual_seed(7)
    dtype = torch.complex128
    rho0 = torch.eye(dim, dtype=dtype, device=device).unsqueeze(0).expand(batch, dim, dim).clone() / dim
    h_re = torch.randn(dim, dim, dtype=torch.float64, device=device)
    h_re = 0.5 * (h_re + h_re.T)
    h = h_re.to(dtype).requires_grad_(with_grad)
    l_op = (torch.randn(dim, dim, dtype=torch.float64, device=device) * 0.1).to(dtype)
    l_dag = l_op.conj().T
    l_dag_l = l_dag @ l_op
    gamma = 0.05
    dt = 0.05

    def rhs(rho):
        comm = -1j * (h @ rho - rho @ h)
        diss = gamma * (l_op @ rho @ l_dag - 0.5 * (l_dag_l @ rho + rho @ l_dag_l))
        return comm + diss

    def run_once():
        if with_grad and h.grad is not None:
            h.grad.zero_()
        rho = rho0
        for _ in range(steps):
            k1 = rhs(rho)
            k2 = rhs(rho + 0.5 * dt * k1)
            k3 = rhs(rho + 0.5 * dt * k2)
            k4 = rhs(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        loss = rho[:, 0, 0].real.sum()
        if with_grad:
            loss.backward()
        return loss.item()

    _ = run_once()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = run_once()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def numpy_lindblad_rk4(batch: int, dim: int, steps: int):
    """Standard NumPy/SciPy complex128 Lindblad RK4 forward baseline on CPU."""
    rng = np.random.default_rng(7)
    rho0 = np.broadcast_to(np.eye(dim, dtype=np.complex128) / dim, (batch, dim, dim)).copy()
    h_re = rng.standard_normal((dim, dim))
    h = (0.5 * (h_re + h_re.T)).astype(np.complex128)
    l_op = (rng.standard_normal((dim, dim)) * 0.1).astype(np.complex128)
    l_dag = l_op.conj().T
    l_dag_l = l_dag @ l_op
    gamma = 0.05
    dt = 0.05

    def rhs(rho):
        comm = -1j * (h @ rho - rho @ h)
        diss = gamma * (l_op @ rho @ l_dag - 0.5 * (l_dag_l @ rho + rho @ l_dag_l))
        return comm + diss

    t0 = time.perf_counter()
    rho = rho0
    for _ in range(steps):
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * dt * k1)
        k3 = rhs(rho + 0.5 * dt * k2)
        k4 = rhs(rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return (time.perf_counter() - t0) * 1e3


def pytorch_dense_tebd_step(n_qubits: int, steps: int, device: str = "cuda"):
    """Dense 2^N complex128 statevector evolution in PyTorch CUDA (hits OOM wall at ~27-28Q)."""
    dim = 1 << n_qubits
    psi = torch.zeros(dim, dtype=torch.complex128, device=device)
    psi[0] = 1.0
    phase = torch.exp(torch.tensor(-0.08j, dtype=torch.complex128, device=device))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        # Single-qubit X-rotation sweep across all N qubits
        for q in range(n_qubits):
            view = psi.view(-1, 2, 1 << q)
            a0 = view[:, 0, :].clone()
            a1 = view[:, 1, :].clone()
            view[:, 0, :] = 0.99 * a0 - 0.1j * a1
            view[:, 1, :] = -0.1j * a0 + 0.99 * a1
        psi = psi * phase
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    vram_kb = (dim * 16) / 1024.0
    return ms, vram_kb


def main():
    print("=" * 98)
    print("  DARK FOREST vs. PYTORCH 2.11 (RTX 5070 CUDA + CPU) vs. NUMPY/SCIPY — HEAD-TO-HEAD SHOWDOWN")
    print(f"  GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | NumPy {np.__version__}")
    print("=" * 98)

    # ------------------------------------------------------------------
    # ARENA 1: AI — Fused Delta-Rule Scan (RTX 5070 GPU)
    # ------------------------------------------------------------------
    print("\n[ARENA 1] AI Long-Context Delta-Rule Fast-Weight Scan (RTX 5070 GPU, BH=32, D=64)")
    df_delta_out = run_rust_bin("target/x86_64-pc-windows-msvc/release/bench_delta_cuda.exe")
    df_delta_ms = {}
    for line in df_delta_out.splitlines():
        m = re.match(r"\s*(\d+)\s*\|\s*\d+\s*\|\s*[\d.]+ms\s*\|\s*([\d.]+)ms", line)
        if m:
            df_delta_ms[int(m.group(1))] = float(m.group(2))

    print(f"  {'Seq T':>8} | {'PyTorch 2.11 CUDA':>18} | {'Dark Forest CUDA':>18} | {'DF Speedup':>12} | {'DF SMEM State':>14}")
    print("  ---------+--------------------+--------------------+--------------+---------------")
    for seq_len in [1024, 4096]:
        pt_ms = pytorch_cuda_delta_scan(32, seq_len, 64, "cuda")
        df_ms = df_delta_ms[seq_len]
        print(f"  {seq_len:>8} | {pt_ms:>15.2f} ms | {df_ms:>15.3f} ms | {pt_ms / df_ms:>11.1f}x | {'16.0 KB O(1)':>14}")

    # ------------------------------------------------------------------
    # ARENA 2: Quantum Physics — Open-Quantum-System Lindblad (f64 / complex128)
    # ------------------------------------------------------------------
    print("\n[ARENA 2] Open-Quantum-System Lindblad Master Equation (complex128, Batch=8, 20 RK4 Steps, Fwd+Adj)")
    df_qcuda_out = run_rust_bin("target/x86_64-pc-windows-msvc/release/bench_quantum_cuda.exe")
    df_qcuda_ms = {}
    for line in df_qcuda_out.splitlines():
        m = re.search(r"(\d+)x\d+.*?\|\s*([\d.]+)\s*ms\s*\|\s*([\d.]+)\s*ms", line)
        if m:
            d_sz = int(m.group(1))
            df_qcuda_ms[d_sz] = float(m.group(2)) + float(m.group(3))

    print(f"  {'Hilbert':>8} | {'NumPy CPU (Fwd)':>16} | {'PyTorch CPU (F+B)':>18} | {'PyTorch CUDA (F+B)':>18} | {'DF CUDA (F+A)':>14} | {'DF vs PT-CUDA':>13}")
    print("  ---------+------------------+--------------------+--------------------+----------------+--------------")
    for dim in [4, 8, 16, 32, 64]:
        np_ms = numpy_lindblad_rk4(8, dim, 20)
        pt_cpu_ms = pytorch_lindblad_rk4(8, dim, 20, "cpu", with_grad=True)
        pt_gpu_ms = pytorch_lindblad_rk4(8, dim, 20, "cuda", with_grad=True)
        df_ms = df_qcuda_ms.get(dim, float("nan"))
        spd = pt_gpu_ms / df_ms if df_ms == df_ms else float("nan")
        print(f"  {f'{dim}x{dim}':>8} | {np_ms:>13.2f} ms | {pt_cpu_ms:>15.2f} ms | {pt_gpu_ms:>15.2f} ms | {df_ms:>11.2f} ms | {spd:>12.1f}x")

    # ------------------------------------------------------------------
    # ARENA 3: Quantum Scaling — 10Q -> 50Q Interacting Chains
    # ------------------------------------------------------------------
    print("\n[ARENA 3] Multi-Qubit Quantum Scaling: Dark Forest MPS/TEBD vs. Dense PyTorch 2.11 CUDA")
    df_mps_out = run_rust_bin("target/x86_64-pc-windows-msvc/release/bench_mps_tebd_50q.exe")
    df_mps = {}
    for line in df_mps_out.splitlines():
        m = re.match(r"\s*(\d+)\s*\|[^|]+\|[^|]+\|\s*([\d.]+)\s*KB\s*\|\s*([\d.]+)ms", line)
        if m:
            df_mps[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))

    print(f"  {'Qubits':>8} | {'PyTorch Dense VRAM':>20} | {'PyTorch Dense Time':>18} | {'DF MPS RAM':>12} | {'DF MPS Time':>12} | {'RAM Advantage':>14}")
    print("  ---------+----------------------+--------------------+--------------+--------------+---------------")
    for n in [10, 20, 30, 50]:
        df_kb, df_ms = df_mps[n]
        if n <= 20:
            pt_ms, pt_kb = pytorch_dense_tebd_step(n, 10, "cuda")
            pt_ram_s = f"{pt_kb:,.1f} KB"
            pt_time_s = f"{pt_ms:.2f} ms"
            ratio_s = f"{pt_kb / df_kb:,.1f}x smaller"
        else:
            pt_gb = (1 << n) * 16 / (1024.0 ** 3)
            pt_ram_s = f"{pt_gb:,.0f} GB (OOM!)"
            pt_time_s = "IMPOSSIBLE (OOM)"
            ratio_s = f"{(pt_gb * 1024 * 1024) / df_kb:.1e}x"
        print(f"  {n:>6} Q | {pt_ram_s:>20} | {pt_time_s:>18} | {df_kb:>9.1f} KB | {df_ms:>9.2f} ms | {ratio_s:>14}")


if __name__ == "__main__":
    main()
