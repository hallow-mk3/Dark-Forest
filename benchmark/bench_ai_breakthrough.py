#!/usr/bin/env python3
"""Head-to-head RTX 5070 Showdown: Dark Forest Signed Householder-Gated DeltaNet
(Fused SMEM Forward + Chunk-Checkpointed Exact Adjoint Backward) vs. PyTorch 2.11 CUDA.

1. Verifies exact forward & backward gradient parity (max_abs_err < 1e-4) across
   Out, dQ, dK, dV, dAlphas, dBetas including signed Householder beta_t in (0, 2).
2. Sweeps T = 512 .. 16,384 (BH=32, D=64, C=64), measuring Fwd+Bwd latency & VRAM.
"""

import time
import numpy as np
import torch

import darkforest


def pytorch_gated_delta_fwd(q, k, v, alphas, betas):
    # q, k, v: [BH, T, D], alphas, betas: [BH, T]
    bh, t_len, d = q.shape
    m = torch.zeros((bh, d, d), device=q.device, dtype=q.dtype)
    outs = []
    for t in range(t_len):
        qt = q[:, t, :]
        kt = k[:, t, :]
        vt = v[:, t, :]
        at = alphas[:, t].unsqueeze(-1)
        bt = betas[:, t].unsqueeze(-1)
        qn = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-5)
        kn = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-5)
        ot = torch.einsum("bd,bde->be", qn, m)
        pred = torch.einsum("bd,bde->be", kn, m)
        err = vt - at * pred
        m = at.unsqueeze(-1) * m + torch.einsum("bd,be->bde", kn, bt * err)
        outs.append(ot)
    return torch.stack(outs, dim=1)


def verify_gradient_parity():
    print("=== [1] Exact Forward & Reverse-Mode Gradient Parity (PyTorch Autograd vs. Dark Forest) ===")
    torch.manual_seed(42)
    bh, t_len, d = 4, 130, 32  # non-multiple of chunk_size=32
    device = "cuda" if torch.cuda.is_available() and darkforest.has_cuda() else "cpu"

    q_np = np.random.randn(bh, t_len, d).astype(np.float32) * 0.7
    k_np = np.random.randn(bh, t_len, d).astype(np.float32) * 0.7
    v_np = np.random.randn(bh, t_len, d).astype(np.float32) * 0.7
    a_np = np.random.uniform(0.55, 0.99, size=(bh, t_len)).astype(np.float32)
    b_np = np.random.uniform(0.10, 1.95, size=(bh, t_len)).astype(np.float32)  # signed Householder!
    do_np = np.random.randn(bh, t_len, d).astype(np.float32) * 0.5

    q = torch.tensor(q_np, device=device, requires_grad=True)
    k = torch.tensor(k_np, device=device, requires_grad=True)
    v = torch.tensor(v_np, device=device, requires_grad=True)
    a = torch.tensor(a_np, device=device, requires_grad=True)
    b = torch.tensor(b_np, device=device, requires_grad=True)
    do = torch.tensor(do_np, device=device)

    out_pt = pytorch_gated_delta_fwd(q, k, v, a, b)
    (out_pt * do).sum().backward()

    df = darkforest.gated_delta_fwd_bwd(
        q_np.ravel().tolist(),
        k_np.ravel().tolist(),
        v_np.ravel().tolist(),
        a_np.ravel().tolist(),
        b_np.ravel().tolist(),
        do_np.ravel().tolist(),
        bh, t_len, d, 32,
    )

    checks = [
        ("Out", out_pt.detach().cpu().numpy(), np.array(df["out"], dtype=np.float32).reshape(bh, t_len, d)),
        ("dQ", q.grad.cpu().numpy(), np.array(df["dq"], dtype=np.float32).reshape(bh, t_len, d)),
        ("dK", k.grad.cpu().numpy(), np.array(df["dk"], dtype=np.float32).reshape(bh, t_len, d)),
        ("dV", v.grad.cpu().numpy(), np.array(df["dv"], dtype=np.float32).reshape(bh, t_len, d)),
        ("dAlphas", a.grad.cpu().numpy(), np.array(df["dalphas"], dtype=np.float32).reshape(bh, t_len)),
        ("dBetas", b.grad.cpu().numpy(), np.array(df["dbetas"], dtype=np.float32).reshape(bh, t_len)),
    ]
    for name, ref, got in checks:
        err = float(np.max(np.abs(ref - got)))
        print(f"  {name:<8} max_abs_err = {err:.2e}")
        assert err < 1e-4, f"{name} mismatch: {err}"
    print(f"  PASS: All 6 tensors match PyTorch autograd (< 1e-4) on device={device} (CUDA={darkforest.has_cuda()})\n")


def benchmark_showdown():
    if not (torch.cuda.is_available() and darkforest.has_cuda()):
        print("CUDA not available; skipping GPU showdown.")
        return

    print("=== [2] RTX 5070 Showdown: Dark Forest CUDA SMEM Adjoint vs. PyTorch 2.11 CUDA (BH=32, D=64, C=64) ===")
    print("| Seq Len T | PyTorch Fwd+Bwd (ms) | PyTorch VRAM (MB) | Dark Forest Fwd+Bwd (ms) | DF VRAM (MB) | Speedup | VRAM Saving |")
    print("|---:|---:|---:|---:|---:|---:|---:|")

    bh, d, chunk_size = 32, 64, 64
    for t_len in (512, 1024, 2048, 4096, 8192, 16384):
        rng = np.random.default_rng(123)
        q_np = (rng.standard_normal((bh, t_len, d)) * 0.5).astype(np.float32)
        k_np = (rng.standard_normal((bh, t_len, d)) * 0.5).astype(np.float32)
        v_np = (rng.standard_normal((bh, t_len, d)) * 0.5).astype(np.float32)
        a_np = rng.uniform(0.90, 0.99, size=(bh, t_len)).astype(np.float32)
        b_np = rng.uniform(0.10, 1.95, size=(bh, t_len)).astype(np.float32)
        do_np = (rng.standard_normal((bh, t_len, d)) * 0.5).astype(np.float32)

        # Dark Forest CUDA (pure kernel time measured via cudaEvent inside kernel wrapper)
        q_l, k_l, v_l = q_np.ravel().tolist(), k_np.ravel().tolist(), v_np.ravel().tolist()
        a_l, b_l, do_l = a_np.ravel().tolist(), b_np.ravel().tolist(), do_np.ravel().tolist()
        _ = darkforest.gated_delta_fwd_bwd(q_l, k_l, v_l, a_l, b_l, do_l, bh, t_len, d, chunk_size)
        df = darkforest.gated_delta_fwd_bwd(q_l, k_l, v_l, a_l, b_l, do_l, bh, t_len, d, chunk_size)
        df_ms = (df["fwd_us"] + df["bwd_us"]) / 1000.0
        df_mb = df["vram_bytes"] / (1024.0 * 1024.0)

        # PyTorch CUDA autograd
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pt_ms = None
        pt_mb = None
        try:
            q = torch.tensor(q_np, device="cuda", requires_grad=True)
            k = torch.tensor(k_np, device="cuda", requires_grad=True)
            v = torch.tensor(v_np, device="cuda", requires_grad=True)
            a = torch.tensor(a_np, device="cuda", requires_grad=True)
            b = torch.tensor(b_np, device="cuda", requires_grad=True)
            do = torch.tensor(do_np, device="cuda")

            # Warmup for small T, single run for huge T
            if t_len <= 1024:
                o0 = pytorch_gated_delta_fwd(q, k, v, a, b)
                (o0 * do).sum().backward()
                q.grad = k.grad = v.grad = a.grad = b.grad = None
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out_pt = pytorch_gated_delta_fwd(q, k, v, a, b)
            (out_pt * do).sum().backward()
            e1.record()
            torch.cuda.synchronize()
            pt_ms = e0.elapsed_time(e1)
            pt_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            del q, k, v, a, b, do, out_pt
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

        if pt_ms is None:
            print(f"| {t_len:,} | **OOM** | **OOM (>8 GB)** | **{df_ms:.3f}** | **{df_mb:.2f}** | **∞ (PyTorch OOM)** | **Runs on 8 GB** |")
        else:
            print(f"| {t_len:,} | {pt_ms:.2f} | {pt_mb:.1f} | **{df_ms:.3f}** | **{df_mb:.2f}** | **{pt_ms/df_ms:.1f}×** | **{pt_mb/df_mb:.1f}×** |")


if __name__ == "__main__":
    verify_gradient_parity()
    benchmark_showdown()
