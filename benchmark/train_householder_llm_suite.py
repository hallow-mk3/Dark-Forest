"""Matched Real-LM + Chomsky State-Tracking Suite for Track 2 (RTX 5070).

Trains three strictly parameter-matched architectures:
  1. Transformer (PyTorch SDPA Flash/cuDNN + RoPE + SwiGLU)
  2. Standard Gated DeltaNet (beta in (0, 1), positive eigenvalues only)
  3. Dark Forest Signed Householder-Gated DeltaNet (beta in (0, 2))

Both DeltaNet variants execute on Dark Forest's zero-copy Chunkwise WY + cuBLAS
Tensor-Core CUDA kernel (`darkforest.torch_ops.householder_delta_net`).

Evaluates:
  - Part A: Real Language Modeling (TinyShakespeare, char-level, held-out val BPC)
  - Part B: Formal Chomsky State-Tracking with 1x / 2x / 4x Length Generalization:
      * Z_2 Parity (T_train=16 -> 16, 32, 64)
      * Z_5 Modular Sum (T_train=16 -> 16, 32, 64)
      * S_3 Non-Abelian Group Composition (T_train=16 -> 16, 32, 64)
      * MQAR Multi-Query Associative Recall (T_train=64 -> 64, 128, 256)

Also renders 3 publication-quality figures (PDF + PNG) into papers/householder_deltanet/figures/.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "darkforest-py" / "python"))

from darkforest.torch_ops import householder_delta_net, release_wy_pool  # noqa: E402


# ---------------------------------------------------------------------------
# Building Blocks (strictly matched RMSNorm + SwiGLU across all 3 models)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    _, _, T, D = x.shape
    half = D // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half
    )
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs).unsqueeze(0).unsqueeze(0)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = apply_rope(k.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class GatedDeltaMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, beta_scale: float = 2.0, chunk_size: int = 32, use_tf32: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.beta_scale = beta_scale
        self.chunk_size = chunk_size
        self.use_tf32 = use_tf32
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.a_proj = nn.Linear(d_model, n_heads, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.constant_(self.a_proj.bias, 2.5)   # high retention initially
        nn.init.constant_(self.b_proj.bias, -0.5)  # away from dead erasure beta=1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(B * self.n_heads, T, self.d_head)
        k = k.view(B, T, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(B * self.n_heads, T, self.d_head)
        v = v.view(B, T, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(B * self.n_heads, T, self.d_head)
        # Per-head scalar gates [BH, T]
        alphas = torch.sigmoid(self.a_proj(x)).permute(0, 2, 1).reshape(B * self.n_heads, T)
        betas = self.beta_scale * torch.sigmoid(self.b_proj(x)).permute(0, 2, 1).reshape(B * self.n_heads, T)
        y = householder_delta_net(q, k, v, alphas, betas, chunk_size=self.chunk_size, use_tf32=self.use_tf32)
        y = y.view(B, self.n_heads, T, self.d_head).permute(0, 2, 1, 3).contiguous().view(B, T, C)
        return self.o_proj(y)


class SequenceBlock(nn.Module):
    def __init__(self, arch: str, d_model: int, n_heads: int, d_ff: int, chunk_size: int = 32):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if arch == "transformer":
            self.mixer = CausalSelfAttention(d_model, n_heads)
        elif arch == "std_deltanet":
            self.mixer = GatedDeltaMixer(d_model, n_heads, beta_scale=1.0, chunk_size=chunk_size)
        elif arch == "householder_deltanet":
            self.mixer = GatedDeltaMixer(d_model, n_heads, beta_scale=2.0, chunk_size=chunk_size)
        else:
            raise ValueError(arch)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class SequenceModel(nn.Module):
    def __init__(
        self,
        arch: str,
        vocab_size: int,
        out_classes: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 688,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [SequenceBlock(arch, d_model, n_heads, d_ff, chunk_size=chunk_size) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_classes, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Part A: Real Language Modeling (TinyShakespeare char-level)
# ---------------------------------------------------------------------------
def run_tinystories_lm():
    print("\n================ PART A: TinyShakespeare Language Modeling ================")
    text = (REPO_ROOT / "data" / "tinyshakespeare" / "input.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    vocab_size = len(chars)
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device="cuda")
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"Dataset: {len(data):,} chars, vocab={vocab_size}, train={len(train_data):,}, val={len(val_data):,}")

    def get_batch(src, B, T):
        ix = torch.randint(0, len(src) - T - 1, (B,), device=src.device)
        x = torch.stack([src[i : i + T] for i in ix])
        y = torch.stack([src[i + 1 : i + T + 1] for i in ix])
        return x, y

    B, T, steps, eval_every = 32, 256, 600, 50
    results = {}

    for arch in ("transformer", "std_deltanet", "householder_deltanet"):
        torch.manual_seed(1337)
        model = SequenceModel(
            arch, vocab_size, vocab_size,
            d_model=256, n_heads=4, n_layers=4, d_ff=688, chunk_size=64,
        ).cuda()
        n_params = model.count_params()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.05, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

        curve_steps, curve_val_loss, curve_val_bpc = [], [], []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            x, y = get_batch(train_data, B, T)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % eval_every == 0 or step == 1:
                model.eval()
                with torch.no_grad():
                    vlosses = []
                    for _ in range(12):
                        vx, vy = get_batch(val_data, B, T)
                        vl = F.cross_entropy(model(vx).view(-1, vocab_size), vy.view(-1))
                        vlosses.append(vl.item())
                    vm = sum(vlosses) / len(vlosses)
                curve_steps.append(step)
                curve_val_loss.append(round(vm, 4))
                curve_val_bpc.append(round(vm / math.log(2.0), 4))
                if step % 150 == 0 or step == steps:
                    print(f"  [{arch:21s}] step {step:3d}/{steps} | train={loss.item():.4f} | val={vm:.4f} ({vm/math.log(2):.3f} BPC)")

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        tok_per_s = (steps * B * T) / elapsed
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        results[arch] = {
            "params": n_params,
            "final_val_loss": curve_val_loss[-1],
            "final_val_bpc": curve_val_bpc[-1],
            "tok_per_s": round(tok_per_s, 1),
            "peak_torch_mb": round(peak_mb, 2),
            "elapsed_s": round(elapsed, 2),
            "steps": curve_steps,
            "val_loss": curve_val_loss,
            "val_bpc": curve_val_bpc,
        }
        print(f"  -> {arch}: params={n_params:,}, val_bpc={curve_val_bpc[-1]:.4f}, {tok_per_s:,.0f} tok/s, {elapsed:.1f}s")
        del model, opt
        release_wy_pool()
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Part B: Formal Chomsky State-Tracking Suite (1x, 2x, 4x Length Generalization)
# ---------------------------------------------------------------------------
# S_3 multiplication table (6 elements: 0=e, 1=(123), 2=(132), 3=(12), 4=(23), 5=(13))
_S3_PERMS = [
    (0, 1, 2), (1, 2, 0), (2, 0, 1),
    (1, 0, 2), (0, 2, 1), (2, 1, 0),
]
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}
_S3_MUL = torch.tensor(
    [[_S3_IDX[tuple(_S3_PERMS[a][b_val] for b_val in _S3_PERMS[b])] for b in range(6)] for a in range(6)],
    dtype=torch.long,
)


def make_task_batch(task: str, B: int, T: int, device: str = "cuda"):
    if task == "parity_z2":
        x = torch.randint(0, 2, (B, T), device=device)
        y = torch.cumsum(x, dim=-1) % 2
        return x, y
    elif task == "mod5_z5":
        x = torch.randint(0, 5, (B, T), device=device)
        y = torch.cumsum(x, dim=-1) % 5
        return x, y
    elif task == "perm_s3":
        mul = _S3_MUL.to(device)
        x = torch.randint(0, 6, (B, T), device=device)
        y = torch.empty((B, T), dtype=torch.long, device=device)
        st = torch.zeros(B, dtype=torch.long, device=device)
        for t in range(T):
            st = mul[st, x[:, t]]
            y[:, t] = st
        return x, y
    elif task == "mqar":
        # Format: k_0, v_0, k_1, v_1, ..., [sep], q_0, ...
        # Keys: 1..16, Values: 17..32, Sep: 0
        # Even simpler fixed-length associative pairs in first half, queries in second half
        n_pairs = 8
        n_q = T - 2 * n_pairs
        x = torch.zeros((B, T), dtype=torch.long, device=device)
        y = torch.full((B, T), -100, dtype=torch.long, device=device)
        for b in range(B):
            keys = torch.randperm(16, device=device)[:n_pairs] + 1
            vals = torch.randint(17, 33, (n_pairs,), device=device)
            x[b, 0 : 2 * n_pairs : 2] = keys
            x[b, 1 : 2 * n_pairs : 2] = vals
            q_idx = torch.randint(0, n_pairs, (n_q,), device=device)
            x[b, 2 * n_pairs :] = keys[q_idx]
            y[b, 2 * n_pairs :] = vals[q_idx] - 17  # classes 0..15
        return x, y
    raise ValueError(task)


def run_chomsky_suite():
    print("\n================ PART B: Formal Chomsky State-Tracking Suite ================")
    tasks = [
        ("parity_z2", 2, 2, 16, [16, 32, 64], 1200, 3e-3),
        ("mod5_z5",   5, 5, 16, [16, 32, 64], 1400, 3e-3),
        ("perm_s3",   6, 6, 16, [16, 32, 64], 1800, 3e-3),
        ("mqar",     33, 16, 64, [64, 128, 256], 1200, 2.5e-3),
    ]
    all_res = {}

    for task, vocab, n_cls, t_train, eval_lens, steps, lr in tasks:
        print(f"\n--- Task: {task} (T_train={t_train}, eval={eval_lens}) ---")
        all_res[task] = {}
        for arch in ("transformer", "std_deltanet", "householder_deltanet"):
            torch.manual_seed(777)
            model = SequenceModel(
                arch, vocab, n_cls,
                d_model=128, n_heads=4, n_layers=2, d_ff=256, chunk_size=32,
            ).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

            for step in range(1, steps + 1):
                model.train()
                # Mild curriculum on length 1..t_train for recurrent state stability
                if step < steps // 5 and task != "mqar":
                    cur_t = max(4, t_train // 2)
                else:
                    cur_t = t_train
                x, y = make_task_batch(task, 64, cur_t)
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, n_cls), y.view(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            scores = {}
            with torch.no_grad():
                for tl in eval_lens:
                    correct_all, total_all = 0, 0
                    correct_last, total_last = 0, 0
                    for _ in range(8):
                        vx, vy = make_task_batch(task, 64, tl)
                        pred = model(vx).argmax(dim=-1)
                        mask = vy != -100
                        correct_all += (pred[mask] == vy[mask]).sum().item()
                        total_all += mask.sum().item()
                        # Last token accuracy
                        valid_last = vy[:, -1] != -100
                        correct_last += (pred[valid_last, -1] == vy[valid_last, -1]).sum().item()
                        total_last += valid_last.sum().item()
                    scores[str(tl)] = {
                        "mean_acc": round(100.0 * correct_all / max(total_all, 1), 2),
                        "last_acc": round(100.0 * correct_last / max(total_last, 1), 2),
                    }
            all_res[task][arch] = scores
            s_str = " | ".join(f"T={tl}: {scores[str(tl)]['last_acc']:5.1f}% (all {scores[str(tl)]['mean_acc']:5.1f}%)" for tl in eval_lens)
            print(f"  [{arch:21s}] {s_str}")
            del model, opt
            release_wy_pool()
            torch.cuda.empty_cache()

    return all_res


# ---------------------------------------------------------------------------
# Publication Figures (PDF + PNG)
# ---------------------------------------------------------------------------
def generate_figures(lm_res, chomsky_res):
    fig_dir = REPO_ROOT / "papers" / "householder_deltanet" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Kernel showdown scaling (from ai_wy_sota_showdown.json if present)
    showdown_path = REPO_ROOT / "benchmark" / "results" / "ai_wy_sota_showdown.json"
    if showdown_path.exists():
        sd = json.loads(showdown_path.read_text(encoding="utf-8"))
        rows = sd["rows"]
        Ts = [r["T"] for r in rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        series = [
            ("df_wy_tf32_ms", "df_wy_tf32_mb", "Dark Forest WY (TF32)", "#0f766e", "o"),
            ("df_wy_fp32_ms", "df_wy_fp32_mb", "Dark Forest WY (FP32)", "#0284c7", "s"),
            ("df_seq_smem_ms", "df_seq_smem_mb", "DF v1.2 Seq SMEM", "#64748b", "^"),
            ("fla_bf16_ms", "fla_bf16_mb", "FLA Triton (BF16)", "#d97706", "D"),
            ("pytorch_wy_fp32_ms", "pytorch_wy_fp32_mb", "PyTorch WY (FP32)", "#dc2626", "v"),
            ("sdpa_bf16_ms", "sdpa_bf16_mb", "PyTorch SDPA (BF16)", "#7c3aed", "P"),
        ]
        for km, kv, lbl, col, mk in series:
            xs = [t for t, r in zip(Ts, rows) if r.get(km) is not None]
            ys = [r[km] for r in rows if r.get(km) is not None]
            if xs:
                ax1.plot(xs, ys, label=lbl, color=col, marker=mk, linewidth=2)
            xv = [t for t, r in zip(Ts, rows) if r.get(kv) is not None]
            yv = [r[kv] for r in rows if r.get(kv) is not None]
            if xv:
                ax2.plot(xv, yv, label=lbl, color=col, marker=mk, linewidth=2)
        ax1.set_xscale("log", base=2); ax1.set_yscale("log")
        ax1.set_xlabel("Sequence Length T"); ax1.set_ylabel("Fwd+Bwd Latency (ms)")
        ax1.set_title("RTX 5070 Fwd+Bwd Latency (BH=32, D=64)")
        ax1.legend(fontsize=8)
        ax2.set_xscale("log", base=2); ax2.set_yscale("log")
        ax2.set_xlabel("Sequence Length T"); ax2.set_ylabel("Peak Memory (MB)")
        ax2.set_title("RTX 5070 Peak VRAM Usage")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_wy_sota_scaling.pdf")
        fig.savefig(fig_dir / "fig1_wy_sota_scaling.png", dpi=180)
        plt.close(fig)

    # Fig 2: Chomsky State-Tracking length generalization (last-token acc)
    task_titles = {
        "parity_z2": r"Parity ($\mathbb{Z}_2$)",
        "mod5_z5": r"Modular Sum ($\mathbb{Z}_5$)",
        "perm_s3": r"Non-Abelian Group ($S_3$)",
        "mqar": "MQAR Recall",
    }
    colors = {
        "transformer": "#7c3aed",
        "std_deltanet": "#d97706",
        "householder_deltanet": "#0f766e",
    }
    labels = {
        "transformer": "Transformer (SDPA+RoPE)",
        "std_deltanet": r"Std DeltaNet ($\beta \in (0,1)$)",
        "householder_deltanet": r"DF Householder ($\beta \in (0,2)$)",
    }
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), sharey=True)
    for ax, (task, title) in zip(axes, task_titles.items()):
        for arch in ("transformer", "std_deltanet", "householder_deltanet"):
            d = chomsky_res[task][arch]
            xs = [int(k) for k in d.keys()]
            ys = [d[k]["last_acc"] for k in d.keys()]
            ax.plot(xs, ys, marker="o", linewidth=2, color=colors[arch], label=labels[arch])
        ax.set_title(title)
        ax.set_xlabel("Eval Length T")
        ax.set_ylim(-3, 105)
        ax.set_xticks(xs)
    axes[0].set_ylabel("Last-Token Accuracy (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_chomsky_state_tracking.pdf")
    fig.savefig(fig_dir / "fig2_chomsky_state_tracking.png", dpi=180)
    plt.close(fig)

    # Fig 3: TinyShakespeare Val BPC curves
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for arch in ("transformer", "std_deltanet", "householder_deltanet"):
        d = lm_res[arch]
        ax.plot(d["steps"], d["val_bpc"], linewidth=2, color=colors[arch],
                label=f"{labels[arch]} ({d['final_val_bpc']:.3f} BPC)")
    ax.set_xlabel("Training Step (B=32, T=256)")
    ax.set_ylabel("Validation Bits-per-Character (BPC)")
    ax.set_title("TinyShakespeare Character LM (Matched ~3.2M Params)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_lm_loss_curves.pdf")
    fig.savefig(fig_dir / "fig3_lm_loss_curves.png", dpi=180)
    plt.close(fig)
    print(f"Saved publication figures to {fig_dir}")


def main():
    assert torch.cuda.is_available(), "CUDA required"
    lm_res = run_tinystories_lm()
    chomsky_res = run_chomsky_suite()

    out_dir = REPO_ROOT / "benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ai_llm_state_tracking.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "lm": lm_res,
                "chomsky": chomsky_res,
            },
            f,
            indent=2,
        )
    print(f"\nSaved: {out_path}")
    generate_figures(lm_res, chomsky_res)


if __name__ == "__main__":
    main()
