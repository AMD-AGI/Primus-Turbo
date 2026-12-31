###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DeepSeek-V4 single-latent sparse-MLA attention forward on gfx950, FlyDSL: the entry ``fwd``.

The kernels are this Cell's copy of main's ``sparse_mla_fwd_flydsl`` (``sparse_mla_fwd.py``; at 64 heads the kernel
of ``sparse_mla_fwd_h64.py``). The checks here are main's gate (``SparseMlaFwdFlydslBackend.can_handle`` on gfx950)
and the asserts of the host function, as ValueError, and one more step main does not take:

For heads other than 64, main's host function picks a closed-form path from the shapes alone, which does not read
``topk_indices``: kv_rows == tokens with topk 128 is taken as each token's sliding window (rows t - 127 .. t), and
kv_rows = tokens + P with tokens % P == 0, tokens // P >= 64 and topk >= 128 + P as that window plus a causal pool
(row tokens + p for the tokens t >= (tokens // P) * (p + 1) - 1). Other indices of those shapes, packed sequences
for one, get a wrong result there. Here the rows of such a call are compared with that band first (``band_check.py``: one
Triton launch and one synchronization), and the closed form runs only when every row names exactly its rows, in any slot order; otherwise
the index-driven kernel runs.
"""

import contextlib
import math

import torch

from .band_check import is_band
from .sparse_mla_fwd import sparse_mla_fwd_flydsl

D_QK, D_V = 576, 512
HEADS_MULTIPLE = 64  # the kernels run 64 (or 128) heads per workgroup: H // 64 of them, no tail
TOPK_MULTIPLE = 32
KV_BYTES_LIMIT = 1 << 32  # kv is gathered through one buffer resource of 32-bit size
WINDOW = 128


def unsupported_reason(tokens, heads, kv_rows, topk, dqk, dv):
    """Why the kernels cannot take this shape, or None."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if min(tokens, heads, kv_rows, topk) < 1:
        return "empty problem"
    if heads % HEADS_MULTIPLE:
        return f"heads must be a multiple of {HEADS_MULTIPLE}, not {heads}"
    if topk % TOPK_MULTIPLE:
        return f"topk must be a multiple of {TOPK_MULTIPLE}, not {topk}"
    if kv_rows * dqk * 2 >= KV_BYTES_LIMIT:
        return f"kv must be under 4 GiB (one buffer resource), not {kv_rows} rows of {dqk}"
    return None


def closed_form_band(tokens, heads, kv_rows, topk):
    """(pool rows, tokens per pool row) of the closed form main's host function takes for this shape without
    reading the indices, or None when it reads them. The same conditions as there (64 heads: always read)."""
    if heads == 64 and kv_rows * D_QK * 2 < KV_BYTES_LIMIT - D_QK * 2:
        return None  # the 64-head kernel, which reads them
    if kv_rows == tokens and topk == WINDOW:
        return 0, 0
    pool = kv_rows - tokens
    if pool > 0 and tokens % pool == 0 and tokens // pool >= 64 and topk >= WINDOW + pool:
        return pool, tokens // pool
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
    tokens, heads, kv_rows, topk = check(q, kv, topk_indices, attn_sink)
    with _on(q.device):
        band = closed_form_band(tokens, heads, kv_rows, topk)
        banded_ok = band is not None and is_band(topk_indices, kv_rows, *band)
        return sparse_mla_fwd_flydsl(
            q, kv, topk_indices, attn_sink=attn_sink, kv_lora_rank=D_V, scale=scale, banded_ok=banded_ok
        )
