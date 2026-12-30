"""Head-to-Head RTX 5070 (sm_120) SOTA Kernel Showdown for Track 2.

Compares Fwd+Bwd latency (warmed-up CUDA events, median of 5 runs) and peak VRAM
across T = 512..16384 at BH=32, D=64, C=64 for:
  1. Dark Forest Chunkwise WY CUDA (FP32 exact, cuBLAS)
  2. Dark Forest Chunkwise WY CUDA (TF32 Tensor Cores, cuBLAS)
  3. Dark Forest v1.2.0 Sequential SMEM (gated_delta_scan.cu)
  4. flash-linear-attention 0.6.2 (Triton chunk_gated_delta_rule, allow_neg_eigval=True)
  5. PyTorch Vectorized Chunkwise WY (FP32 torch.bmm)
  6. PyTorch SDPA (BF16 causal FlashAttention / cuDNN SDPA)
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

# Ensure Triton / Inductor caches use a writable local directory inside the workspace
# so flash-linear-attention (fla) can benchmark cleanly head-to-head.
_CACHE_ROOT = Path(__file__).resolve().parents[1] / "target" / "triton_cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE_ROOT))
os.environ.setdefault("TRITON_HOME", str(_CACHE_ROOT))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_ROOT / "inductor"))

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "darkforest-py" / "python"))

import darkforest  # noqa: E402
from darkforest.torch_ops import householder_delta_net, release_wy_pool  # noqa: E402


def bench_cuda_fn(fn, warmup: int = 2, iters: int = 5):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2], torch.cuda.max_memory_allocated() / (1024 * 1024)


def pytorch_chunkwise_wy_fn(q, k, v, alpha, beta, dout, C=64):
    """Vectorized PyTorch FP32 Chunkwise WY baseline (no per-token Python loop)."""
    BH, T, D = q.shape
    NC = T // C
    qn = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-5)
    kn = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-5)
    qc = qn.view(BH, NC, C, D)
    kc = kn.view(BH, NC, C, D)
    vc = v.view(BH, NC, C, D)
    ac = alpha.view(BH, NC, C).clamp_min(1e-7)
    bc = beta.view(BH, NC, C)

    log_a = torch.log(ac)
    g = torch.cumsum(log_a, dim=-1)
    g_prev = g - log_a
    gamma = torch.exp(g)
    gamma_prev = torch.exp(g_prev)
    g_last = g[..., -1:]
    dec = torch.exp(g_last - g)

    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=q.dtype), diagonal=-1)
    diff_a = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    diff_p = (g_prev.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    kk = torch.matmul(kc, kc.transpose(-1, -2))
    qk = torch.matmul(qc, kc.transpose(-1, -2))
    A = bc.unsqueeze(-1) * torch.exp(diff_a) * kk * tril_strict
    P = torch.exp(diff_p) * qk * tril_strict
    I = torch.eye(C, device=q.device, dtype=q.dtype)
    T_mat = torch.linalg.solve_triangular(I + A, I.expand_as(A), upper=False, unitriangular=True)

    K_bw = (bc * gamma).unsqueeze(-1) * kc
    V_b = bc.unsqueeze(-1) * vc
    K_dec = dec.unsqueeze(-1) * kc
    W = torch.matmul(T_mat, K_bw)
    U_rhs = torch.matmul(T_mat, V_b)

    M = torch.zeros(BH, D, D, device=q.device, dtype=q.dtype)
    ckpts = []
    Us = []
    for c in range(NC):
        ckpts.append(M)
        Uc = U_rhs[:, c] - torch.matmul(W[:, c], M)
        Us.append(Uc)
        cd = torch.exp(g_last[:, c, 0]).view(BH, 1, 1)
        M = cd * M + torch.matmul(K_dec[:, c].transpose(-1, -2), Uc)
    M_ck = torch.stack(ckpts, dim=1)
    U = torch.stack(Us, dim=1)
    O_inter = torch.matmul(qc, M_ck)
    O_intra = torch.matmul(P, U)
    out = (gamma_prev.unsqueeze(-1) * O_inter + O_intra).reshape(BH, T, D)
    (out * dout).sum().backward()


def try_import_fla():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        return chunk_gated_delta_rule
    except Exception as e:
        print(f"[INFO] fla unavailable: {e}")
        return None


def main():
    assert torch.cuda.is_available(), "CUDA required"
    assert darkforest.has_cuda(), "Dark Forest CUDA required"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}, Dark Forest: {darkforest.__version__}")

    chunk_gdr_fla = try_import_fla()
    BH, D, C = 32, 64, 64
    seq_lens = [512, 1024, 2048, 4096, 8192, 16384]
    rows = []

    for T in seq_lens:
        print(f"\n=== T = {T} (BH={BH}, D={D}, C={C}) ===")
        row = {"T": T, "BH": BH, "D": D, "C": C}

        q0 = torch.randn(BH, T, D, device="cuda", dtype=torch.float32)
        k0 = torch.randn(BH, T, D, device="cuda", dtype=torch.float32)
        v0 = torch.randn(BH, T, D, device="cuda", dtype=torch.float32)
        a0 = 0.85 + 0.14 * torch.rand(BH, T, device="cuda", dtype=torch.float32)
        b0 = 0.10 + 1.85 * torch.rand(BH, T, device="cuda", dtype=torch.float32)
        do0 = torch.randn(BH, T, D, device="cuda", dtype=torch.float32)

        # 1. Dark Forest WY FP32
        def df_wy_fp32():
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            a = a0.detach().requires_grad_(True)
            b = b0.detach().requires_grad_(True)
            out = householder_delta_net(q, k, v, a, b, chunk_size=C, use_tf32=False)
            (out * do0).sum().backward()

        # Probe workspace bytes
        tmp_out = torch.empty_like(q0)
        slot, ws_bytes = darkforest.gated_delta_wy_fwd_pooled(
            q0.data_ptr(), k0.data_ptr(), v0.data_ptr(), a0.data_ptr(), b0.data_ptr(),
            tmp_out.data_ptr(), BH, T, D, C, False
        )
        darkforest.gated_delta_wy_bwd_pooled(
            slot, do0.data_ptr(), tmp_out.data_ptr(), tmp_out.data_ptr(), tmp_out.data_ptr(),
            a0.data_ptr(), b0.data_ptr(), BH, T, D, C, False
        )
        del tmp_out

        ms_fp32, torch_mb_fp32 = bench_cuda_fn(df_wy_fp32)
        ws_mb = ws_bytes / (1024 * 1024)
        total_mb_fp32 = torch_mb_fp32 + ws_mb
        row["df_wy_fp32_ms"] = round(ms_fp32, 3)
        row["df_wy_fp32_mb"] = round(total_mb_fp32, 2)
        print(f"  DF WY FP32   : {ms_fp32:8.3f} ms | {total_mb_fp32:7.2f} MB (ws={ws_mb:.1f} MB)")

        # 2. Dark Forest WY TF32
        def df_wy_tf32():
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            a = a0.detach().requires_grad_(True)
            b = b0.detach().requires_grad_(True)
            out = householder_delta_net(q, k, v, a, b, chunk_size=C, use_tf32=True)
            (out * do0).sum().backward()

        ms_tf32, torch_mb_tf32 = bench_cuda_fn(df_wy_tf32)
        row["df_wy_tf32_ms"] = round(ms_tf32, 3)
        row["df_wy_tf32_mb"] = round(torch_mb_tf32 + ws_mb, 2)
        print(f"  DF WY TF32   : {ms_tf32:8.3f} ms | {torch_mb_tf32 + ws_mb:7.2f} MB")
        release_wy_pool()
        torch.cuda.empty_cache()

        # 3. Dark Forest v1.2.0 Sequential SMEM (report only up to T=4096 to keep script fast, else compute single)
        if T <= 4096:
            ql = q0.cpu().flatten().tolist()
            kl = k0.cpu().flatten().tolist()
            vl = v0.cpu().flatten().tolist()
            al = a0.cpu().flatten().tolist()
            bl = b0.cpu().flatten().tolist()
            dl = do0.cpu().flatten().tolist()
            res_seq = darkforest.gated_delta_fwd_bwd(ql, kl, vl, al, bl, dl, BH, T, D, C)
            ms_seq = (res_seq["fwd_us"] + res_seq["bwd_us"]) / 1000.0
            mb_seq = res_seq["vram_bytes"] / (1024 * 1024)
            row["df_seq_smem_ms"] = round(ms_seq, 3)
            row["df_seq_smem_mb"] = round(mb_seq, 2)
            print(f"  DF Seq SMEM  : {ms_seq:8.3f} ms | {mb_seq:7.2f} MB")
        else:
            row["df_seq_smem_ms"] = None
            row["df_seq_smem_mb"] = None

        # 4. flash-linear-attention (Triton BF16, allow_neg_eigval=True)
        if chunk_gdr_fla is not None:
            try:
                qf = q0.view(1, BH, T, D).transpose(1, 2).to(torch.bfloat16).contiguous()
                kf = k0.view(1, BH, T, D).transpose(1, 2).to(torch.bfloat16).contiguous()
                vf = v0.view(1, BH, T, D).transpose(1, 2).to(torch.bfloat16).contiguous()
                gf = torch.log(a0.view(1, BH, T).transpose(1, 2).clamp_min(1e-7)).to(torch.float32).contiguous()
                # FLA requires use_beta_sigmoid_in_kernel=True with allow_neg_eigval=True (expects logit beta)
                b_unit = (b0 / 2.0).clamp(1e-4, 1.0 - 1e-4)
                bf = torch.logit(b_unit).view(1, BH, T).transpose(1, 2).to(torch.bfloat16).contiguous()
                dof = do0.view(1, BH, T, D).transpose(1, 2).to(torch.bfloat16).contiguous()

                def fla_step():
                    q = qf.detach().requires_grad_(True)
                    k = kf.detach().requires_grad_(True)
                    v = vf.detach().requires_grad_(True)
                    g = gf.detach().requires_grad_(True)
                    b = bf.detach().requires_grad_(True)
                    out, _ = chunk_gdr_fla(
                        q, k, v, g, b,
                        use_qk_l2norm_in_kernel=True,
                        use_beta_sigmoid_in_kernel=True,
                        allow_neg_eigval=True,
                    )
                    (out * dof).sum().backward()

                ms_fla, mb_fla = bench_cuda_fn(fla_step, warmup=2, iters=5)
                row["fla_bf16_ms"] = round(ms_fla, 3)
                row["fla_bf16_mb"] = round(mb_fla, 2)
                print(f"  FLA Triton   : {ms_fla:8.3f} ms | {mb_fla:7.2f} MB")
            except Exception as e:
                row["fla_bf16_ms"] = None
                row["fla_bf16_mb"] = None
                row["fla_error"] = str(e)[:120]
                print(f"  FLA Triton   : FAILED ({str(e)[:100]})")
            torch.cuda.empty_cache()

        # 5. PyTorch Vectorized Chunkwise WY (FP32)
        try:
            def pt_wy():
                q = q0.detach().requires_grad_(True)
                k = k0.detach().requires_grad_(True)
                v = v0.detach().requires_grad_(True)
                a = a0.detach().requires_grad_(True)
                b = b0.detach().requires_grad_(True)
                pytorch_chunkwise_wy_fn(q, k, v, a, b, do0, C=C)

            ms_pt, mb_pt = bench_cuda_fn(pt_wy, warmup=1, iters=3)
            row["pytorch_wy_fp32_ms"] = round(ms_pt, 3)
            row["pytorch_wy_fp32_mb"] = round(mb_pt, 2)
            print(f"  PyTorch WY   : {ms_pt:8.3f} ms | {mb_pt:7.2f} MB")
        except Exception as e:
            row["pytorch_wy_fp32_ms"] = None
            row["pytorch_wy_fp32_mb"] = None
            print(f"  PyTorch WY   : OOM/FAIL ({str(e)[:80]})")
        torch.cuda.empty_cache()

        # 6. PyTorch SDPA (BF16 causal Flash/cuDNN Attention — quadratic Transformer SOTA)
        try:
            qs = q0.view(1, BH, T, D).to(torch.bfloat16).contiguous()
            ks = k0.view(1, BH, T, D).to(torch.bfloat16).contiguous()
            vs = v0.view(1, BH, T, D).to(torch.bfloat16).contiguous()
            dos = do0.view(1, BH, T, D).to(torch.bfloat16).contiguous()

            def sdpa_step():
                q = qs.detach().requires_grad_(True)
                k = ks.detach().requires_grad_(True)
                v = vs.detach().requires_grad_(True)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                (out * dos).sum().backward()

            ms_sdpa, mb_sdpa = bench_cuda_fn(sdpa_step, warmup=2, iters=5)
            row["sdpa_bf16_ms"] = round(ms_sdpa, 3)
            row["sdpa_bf16_mb"] = round(mb_sdpa, 2)
            print(f"  SDPA BF16    : {ms_sdpa:8.3f} ms | {mb_sdpa:7.2f} MB")
        except Exception as e:
            row["sdpa_bf16_ms"] = None
            row["sdpa_bf16_mb"] = None
            print(f"  SDPA BF16    : OOM/FAIL ({str(e)[:80]})")
        torch.cuda.empty_cache()

        rows.append(row)

    out_dir = REPO_ROOT / "benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ai_wy_sota_showdown.json"
    csv_path = out_dir / "ai_wy_sota_showdown.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "darkforest": darkforest.__version__,
                "rows": rows,
            },
            f,
            indent=2,
        )
    all_keys = sorted({k for r in rows for k in r.keys()})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {csv_path}\nSaved: {json_path}")


if __name__ == "__main__":
    main()
