###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DeepSeek-V4 single-latent sparse-MLA attention backward on gfx950, FlyDSL: the entry ``bwd``.

The gradients of the operator's forward from its o and lse (o [tokens, heads, 512] bf16, lse [tokens, heads] fp32,
natural log, sink included), as any sparse_mla forward returns them. The kernels are this Cell's copy of main's
``sparse_mla_bwd_flydsl`` (``sparse_mla_bwd.py``, with the 64-head kernels of ``sparse_mla_bwd_v2.py``): the host
function picks among them by the shapes, unchanged. The checks here are main's gate
(``SparseMlaBwdFlydslBackend.can_handle`` on gfx950) and the asserts of the host function, as ValueError.
"""

import contextlib
import math

import torch

from .sparse_mla_bwd import sparse_mla_bwd_flydsl

D_QK, D_V = 576, 512
HEADS = (64, 128, 256)  # dQ kernels run 64 heads per workgroup, the dsink reduction 256 % heads == 0
TOPK_MULTIPLE = 32
KV_BYTES_LIMIT = 1 << 32  # kv is gathered, and dkv stored, through one buffer resource of 32-bit size


def unsupported_reason(tokens, heads, kv_rows, topk, dqk, dv):
    """Why the kernels cannot take this shape, or None."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if min(tokens, heads, kv_rows, topk) < 1:
        return "empty problem"
    if heads not in HEADS:
        return f"heads must be one of {HEADS}, not {heads}"
    if topk % TOPK_MULTIPLE:
        return f"topk must be a multiple of {TOPK_MULTIPLE}, not {topk}"
    if kv_rows * dqk * 2 >= KV_BYTES_LIMIT:
        return f"kv must be under 4 GiB (one buffer resource), not {kv_rows} rows of {dqk}"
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


def check(q, kv, o, do, topk_indices, lse, attn_sink):
    """(tokens, heads, kv_rows, topk) of a call; ValueError for one outside the contract."""
    if not isinstance(q, torch.Tensor) or q.dim() != 3 or q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError("q must be a [tokens, heads, 576] bfloat16 GPU tensor")
    tokens, heads, dqk = q.shape
    if not isinstance(kv, torch.Tensor) or kv.dim() not in (2, 3) or kv.dtype != torch.bfloat16:
        raise ValueError("kv must be a [kv_rows, 1, 576] or [kv_rows, 576] bfloat16 tensor")
    if (kv.dim() == 3 and kv.shape[1] != 1) or kv.shape[-1] != dqk:
        raise ValueError(f"kv must be [kv_rows, 1, {dqk}] or [kv_rows, {dqk}], not {tuple(kv.shape)}")
    t = topk_indices
    if not isinstance(t, torch.Tensor) or t.dim() != 2 or t.dtype != torch.int32 or t.shape[0] != tokens:
        raise ValueError("topk_indices must be an int32 [tokens, topk] tensor")
    for name, x, shape, dtype in (
        ("o", o, (tokens, heads, D_V), torch.bfloat16),
        ("do", do, (tokens, heads, D_V), torch.bfloat16),
        ("lse", lse, (tokens, heads), torch.float32),
    ):
        if not isinstance(x, torch.Tensor) or tuple(x.shape) != shape or x.dtype != dtype:
            raise ValueError(f"{name} must be a {dtype} {list(shape)} tensor")
    for name, x in (("q", q), ("kv", kv), ("o", o), ("do", do), ("topk_indices", t), ("lse", lse)):
        if x.device != q.device:
            raise ValueError(f"{name} must be on the GPU of q ({q.device}), not {x.device}")
        if name != "do" and not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if attn_sink is not None:
        ok = isinstance(attn_sink, torch.Tensor) and attn_sink.dtype == torch.float32
        if not ok or tuple(attn_sink.shape) != (heads,) or attn_sink.device != q.device:
            raise ValueError(f"attn_sink must be None or an fp32 [heads] = [{heads}] tensor on {q.device}")
        if not attn_sink.is_contiguous():
            raise ValueError("attn_sink must be contiguous")
    reason = unsupported_reason(tokens, heads, kv.shape[0], t.shape[1], dqk, D_V)
    if reason is not None:
        raise ValueError(reason)
    return tokens, heads, kv.shape[0], t.shape[1]


def _on(device):
    return (
        contextlib.nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    )


def bwd(q, kv, o, do, topk_indices, lse, *, attn_sink=None, scale=None):
    """(dq [tokens, heads, 576] bf16, dkv shaped like kv bf16, dsink [heads] fp32 or None without a sink).

    q, kv, topk_indices, attn_sink and scale as the forward was called; o and lse as it returned them; do the
    gradient of o, in any byte order (copied when not contiguous). The last 64 columns of dq and dkv are 0, kv rows
    no token names get 0. See ``contract`` in the manifest."""
    scale = _scale(scale)
    check(q, kv, o, do, topk_indices, lse, attn_sink)
    with _on(q.device):
        dq, dkv, dsink = sparse_mla_bwd_flydsl(
            q, kv, o, do.contiguous(), topk_indices, lse, attn_sink=attn_sink, kv_lora_rank=D_V, scale=scale
        )
    return dq, dkv.view_as(kv), dsink
