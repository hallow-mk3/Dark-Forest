"""Zero-copy PyTorch autograd wrapper for Dark Forest's Chunkwise WY + cuBLAS
Tensor-Core Signed Householder-Gated DeltaNet CUDA kernel.

Supports arbitrary multi-layer networks via pooled device workspaces (zero
cudaMalloc/cudaFree in steady-state training).
"""

from __future__ import annotations

import torch
import darkforest


class HouseholderDeltaNetFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alphas: torch.Tensor,
        betas: torch.Tensor,
        chunk_size: int = 64,
        use_tf32: bool = False,
    ) -> torch.Tensor:
        orig_dtype = q.dtype
        q_c = q.detach().to(torch.float32).contiguous()
        k_c = k.detach().to(torch.float32).contiguous()
        v_c = v.detach().to(torch.float32).contiguous()
        a_c = alphas.detach().to(torch.float32).contiguous()
        b_c = betas.detach().to(torch.float32).contiguous()

        bh, seq_len, d_head = q_c.shape
        out = torch.empty_like(q_c)
        slot, _ws_bytes = darkforest.gated_delta_wy_fwd_pooled(
            q_c.data_ptr(),
            k_c.data_ptr(),
            v_c.data_ptr(),
            a_c.data_ptr(),
            b_c.data_ptr(),
            out.data_ptr(),
            bh,
            seq_len,
            d_head,
            chunk_size,
            use_tf32,
        )
        ctx.slot = slot
        ctx.meta = (bh, seq_len, d_head, chunk_size, use_tf32, orig_dtype, q_c.device)
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bh, seq_len, d_head, chunk_size, use_tf32, orig_dtype, dev = ctx.meta
        dout = grad_out.detach().to(torch.float32).contiguous()
        dq = torch.empty((bh, seq_len, d_head), dtype=torch.float32, device=dev)
        dk = torch.empty((bh, seq_len, d_head), dtype=torch.float32, device=dev)
        dv = torch.empty((bh, seq_len, d_head), dtype=torch.float32, device=dev)
        da = torch.empty((bh, seq_len), dtype=torch.float32, device=dev)
        db = torch.empty((bh, seq_len), dtype=torch.float32, device=dev)
        darkforest.gated_delta_wy_bwd_pooled(
            ctx.slot,
            dout.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            da.data_ptr(),
            db.data_ptr(),
            bh,
            seq_len,
            d_head,
            chunk_size,
            use_tf32,
        )
        ctx.slot = -1
        return (
            dq.to(orig_dtype),
            dk.to(orig_dtype),
            dv.to(orig_dtype),
            da.to(orig_dtype),
            db.to(orig_dtype),
            None,
            None,
        )


def householder_delta_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alphas: torch.Tensor,
    betas: torch.Tensor,
    chunk_size: int = 64,
    use_tf32: bool = False,
) -> torch.Tensor:
    """Compute exact Signed Householder-Gated DeltaNet recurrence on CUDA.

    Args:
        q, k, v: ``[BH, T, D]`` CUDA tensors (``D <= 64``).
        alphas: ``[BH, T]`` decay gates in ``(0, 1)``.
        betas: ``[BH, T]`` signed Householder reflection gates in ``(0, 2)``.
        chunk_size: WY chunk size (``1 <= chunk_size <= 64``).
        use_tf32: enable TF32 Tensor Cores in cuBLAS strided batched GEMMs.
    """
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, alphas, betas)
    )
    if not needs_grad:
        orig_dtype = q.dtype
        q_c = q.detach().to(torch.float32).contiguous()
        k_c = k.detach().to(torch.float32).contiguous()
        v_c = v.detach().to(torch.float32).contiguous()
        a_c = alphas.detach().to(torch.float32).contiguous()
        b_c = betas.detach().to(torch.float32).contiguous()
        bh, seq_len, d_head = q_c.shape
        out = torch.empty_like(q_c)
        slot, _ws_bytes = darkforest.gated_delta_wy_fwd_pooled(
            q_c.data_ptr(),
            k_c.data_ptr(),
            v_c.data_ptr(),
            a_c.data_ptr(),
            b_c.data_ptr(),
            out.data_ptr(),
            bh,
            seq_len,
            d_head,
            chunk_size,
            use_tf32,
        )
        darkforest.gated_delta_wy_release_slot(slot)
        return out.to(orig_dtype)
    return HouseholderDeltaNetFunction.apply(
        q, k, v, alphas, betas, chunk_size, use_tf32
    )


def release_wy_pool() -> None:
    """Free all pooled CUDA workspaces held by Dark Forest's WY kernel."""
    darkforest.gated_delta_wy_release_pool()
