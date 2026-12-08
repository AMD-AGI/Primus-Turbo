###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Sparse-MLA attention as a multi-backend training op: the DeepSeek-V4 single-latent form and, with
``has_rope``, the DeepSeek-V3.2 / GLM-5.3 form.

Public API (``sparse_mla_func``) mirrors the DSV4 sparse-MLA convention:

* ``q``            : ``[T, H, 576]`` bf16  (512 latent + 64 rope).
* ``kv``           : ``[num_kv, 1, 576]`` bf16 single MQA latent (K == V);
                     ``[num_kv, 576]`` is also accepted.
* ``topk_indices`` : ``[T, topk]`` int32, per-token selected kv rows (-1 padded;
                     ``topk`` padded to a multiple of 64).
* ``attn_sink``    : ``[H]`` fp32 or ``None``.
* returns ``o`` : ``[T, H, 512]`` bf16 (and ``lse`` ``[T, H]`` fp32 when
  ``return_lse``).

Backend selection lives in ``kernels/attention/sparse_mla_impl.py``; each pass dispatches
on its own.
"""

from typing import Optional

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.kernels.attention.sparse_mla_impl import (
    sparse_mla_bwd_impl,
    sparse_mla_fwd_impl,
    sparse_mla_require_bwd_backend,
)

__all__ = ["sparse_mla_func"]


class SparseMLAFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, kv, topk_indices, attn_sink, kv_lora_rank, scale, return_lse, has_rope, is_grad_enabled
    ):
        # attn_sink is a learned parameter, so it can be the only input asking for a grad.
        is_grad = is_grad_enabled and any(x is not None and x.requires_grad for x in (q, kv, attn_sink))
        if is_grad and has_rope:
            sparse_mla_require_bwd_backend(q, kv, topk_indices, kv_lora_rank, has_rope)
        o, lse = sparse_mla_fwd_impl(
            q,
            kv,
            topk_indices,
            attn_sink,
            kv_lora_rank,
            scale,
            has_rope,
            default_backend=BackendType.FLYDSL.value,
        )

        if is_grad:
            ctx.save_for_backward(q, kv, o, lse, topk_indices, attn_sink)
            ctx.kv_lora_rank = kv_lora_rank
            ctx.scale = scale
            ctx.has_rope = has_rope

        return (o, lse) if return_lse else o

    @staticmethod
    def backward(ctx, do, *args):
        q, kv, o, lse, topk_indices, attn_sink = ctx.saved_tensors
        dq, dkv, dsink = sparse_mla_bwd_impl(
            q,
            kv,
            o,
            do.contiguous(),
            topk_indices,
            lse,
            attn_sink,
            ctx.kv_lora_rank,
            ctx.scale,
            ctx.has_rope,
            default_backend=BackendType.FLYDSL.value,
        )
        # inputs: q, kv, topk_indices, attn_sink, kv_lora_rank, scale, return_lse, has_rope, is_grad_enabled
        return dq, dkv, None, (dsink if dsink.numel() else None), None, None, None, None, None


def sparse_mla_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
    kv_lora_rank: int = 512,
    scale: Optional[float] = None,
    return_lse: bool = False,
    has_rope: bool = False,
):
    """Sparse-MLA attention (fwd + bwd autograd).

    Arguments:
        q: (T, H, 576) bf16 query (512 latent + 64 rope cols).
        kv: (num_kv, 1, 576) or (num_kv, 576) bf16 single latent (K == V).
        topk_indices: (T, topk) int32 per-token kv-row selection (-1 padded).
        attn_sink: (H,) fp32 per-head sink logit, or None.
        kv_lora_rank: latent width (512).
        scale: QK scale; defaults to 1 / sqrt(576).
        return_lse: also return the softmax LSE (T, H) fp32.
        has_rope: False (default) is the DeepSeek-V4 single-latent form: the 64 rope columns of q and kv
            are a zero pad and are not read. True is the DeepSeek-V3.2 / GLM-5.3 form: they take part in
            the score, and dq / dkv carry their gradients; the value stays the 512 latent columns.
            Backends: flydsl on gfx950 with 64 heads (both passes); triton for the forward only.

    Returns:
        o: (T, H, 512) bf16 (and lse (T, H) fp32 when return_lse).

    Warning (gfx1250): the DSV4 bands are detected from shapes alone, without reading
    ``topk_indices``. ``num_kv == T`` with ``topk == 128`` is taken as each token's 128-row sliding
    window (kv rows t - 127 .. t); ``num_kv = T + P`` with ``T % P == 0``, ``T // P >= 64`` and
    ``topk >= 128 + P`` as that window plus a causal pool (kv row T + p visible iff
    ``t >= (T // P) * (p + 1) - 1``). Inputs with these shapes but other indices, e.g. several
    packed sequences whose windows / pools stop at sequence boundaries, get wrong results.
    """
    return SparseMLAFunc.apply(
        q,
        kv,
        topk_indices,
        attn_sink,
        kv_lora_rank,
        scale,
        return_lse,
        has_rope,
        torch.is_grad_enabled(),
    )
