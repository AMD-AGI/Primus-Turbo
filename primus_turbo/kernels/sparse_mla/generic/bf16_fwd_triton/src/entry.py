###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DeepSeek-V4 single-latent sparse-MLA attention forward, plain Triton: the entry ``fwd``.

q [tokens, heads, 576] attends, per token, the kv rows its row of ``topk_indices`` names (-1: no row), with K == V
== the first 512 columns of kv [kv_rows, 1, 576] and an optional per-head sink logit in the softmax denominator. The
kernel is this Cell's copy of main's ``sparse_mla_fwd_triton`` (``sparse_mla_fwd.py``); the checks here are main's
gate (``SparseMlaFwdTritonBackend.can_handle``) and the asserts of the kernel's host function, as ValueError.
"""

import contextlib
import math

import torch

from .sparse_mla_fwd import sparse_mla_fwd_triton

D_QK, D_V = 576, 512  # 512 latent columns (K == V) and 64 columns the kernels do not read
HEADS_MULTIPLE = TOPK_MULTIPLE = 32


def unsupported_reason(tokens, heads, kv_rows, topk, dqk, dv):
    """Why the kernel cannot take this shape, or None."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if min(tokens, heads, kv_rows, topk) < 1:
        return "empty problem"
    if heads % HEADS_MULTIPLE or topk % TOPK_MULTIPLE:
        return f"heads and topk must be multiples of {HEADS_MULTIPLE}, not {heads} / {topk}"
    if kv_rows < tokens:
        return f"kv must have at least as many rows as there are tokens ({kv_rows} < {tokens})"
    return None


def _scale(scale):
    if scale is None:
        return 1.0 / math.sqrt(D_QK)
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(f"scale must be a finite positive number or None, not {scale!r}")
    return float(scale)


def check(q, kv, topk_indices, attn_sink):
    """(tokens, heads, kv_rows, topk) of a call; ValueError for one outside the contract."""
    if not isinstance(q, torch.Tensor) or q.dim() != 3 or q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError("q must be a [tokens, heads, 576] bfloat16 GPU tensor")
    if not isinstance(kv, torch.Tensor) or kv.dim() not in (2, 3) or kv.dtype != torch.bfloat16:
        raise ValueError("kv must be a [kv_rows, 1, 576] or [kv_rows, 576] bfloat16 tensor")
    if kv.dim() == 3 and kv.shape[1] != 1:
        raise ValueError(f"kv is one latent: [kv_rows, 1, 576], not {tuple(kv.shape)}")
    t = topk_indices
    if not isinstance(t, torch.Tensor) or t.dim() != 2 or t.dtype != torch.int32 or t.shape[0] != q.shape[0]:
        raise ValueError("topk_indices must be an int32 [tokens, topk] tensor")
    for name, x in (("q", q), ("kv", kv), ("topk_indices", t)):
        if x.device != q.device:
            raise ValueError(f"{name} must be on the GPU of q ({q.device}), not {x.device}")
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    tokens, heads, dqk = q.shape
    if attn_sink is not None:
        ok = isinstance(attn_sink, torch.Tensor) and attn_sink.dtype == torch.float32
        if not ok or tuple(attn_sink.shape) != (heads,) or attn_sink.device != q.device:
            raise ValueError(f"attn_sink must be None or an fp32 [heads] = [{heads}] tensor on {q.device}")
        if not attn_sink.is_contiguous():
            raise ValueError("attn_sink must be contiguous")
    if kv.shape[-1] != dqk:
        raise ValueError(f"kv must have the head dim of q ({dqk}), not {kv.shape[-1]}")
    reason = unsupported_reason(tokens, heads, kv.shape[0], t.shape[1], dqk, D_V)
    if reason is not None:
        raise ValueError(reason)
    return tokens, heads, kv.shape[0], t.shape[1]


def _on(device):
    return (
        contextlib.nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    )


def fwd(q, kv, topk_indices, *, attn_sink=None, scale=None):
    """(o [tokens, heads, 512] bf16, lse [tokens, heads] fp32): softmax over the named kv rows of
    q[..., :512] . kv[..., :512] * scale (and the sink, when given) times kv[..., :512]; lse is the natural log of
    the denominator, the sink included. ``scale`` None is 1/sqrt(576). See ``contract`` in the manifest."""
    scale = _scale(scale)
    check(q, kv, topk_indices, attn_sink)
    with _on(q.device):
        return sparse_mla_fwd_triton(q, kv, topk_indices, attn_sink=attn_sink, kv_lora_rank=D_V, scale=scale)
