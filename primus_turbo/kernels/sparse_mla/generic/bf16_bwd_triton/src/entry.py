###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DeepSeek-V4 single-latent sparse-MLA attention backward, plain Triton: the entry ``bwd``.

The gradients of the forward of the operator (``o``, ``lse`` as any sparse_mla forward returns them: o
[tokens, heads, 512] bf16, lse [tokens, heads] fp32, natural log, sink included). The kernels are this Cell's copy of
main's ``sparse_mla_bwd_triton`` (``sparse_mla_bwd.py``): per rank chunk a dQ kernel that also stores dS and P, a
dKV-intermediate kernel and a gather through a CSR inverse of ``topk_indices``; no atomics. The checks here are
main's gate (``SparseMlaBwdTritonBackend.can_handle``) and the asserts of the host function, as ValueError.
"""

import contextlib
import math

import torch

from .sparse_mla_bwd import sparse_mla_bwd_triton

D_QK, D_V = 576, 512
HEADS_MULTIPLE = TOPK_MULTIPLE = 32
# The GPUs the kernels were validated on. On gfx942 their tiles need more LDS than its 64 KiB for every DeepSeek-V4
# shape but 64 heads with top-k 128 (triton OutOfResources, main's too), so this Cell does not take gfx942 calls.
CAPABILITIES = ((9, 5),)
_CAPABILITY = {}


def unsupported_reason(tokens, heads, kv_rows, topk, dqk, dv):
    """Why the kernels cannot take this shape, or None."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if min(tokens, heads, kv_rows, topk) < 1:
        return "empty problem"
    if heads % HEADS_MULTIPLE or topk % TOPK_MULTIPLE:
        return f"heads and topk must be multiples of {HEADS_MULTIPLE}, not {heads} / {topk}"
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
    reason = unsupported_reason(tokens, heads, kv.shape[0], t.shape[1], dqk, D_V)
    if reason is not None:
        raise ValueError(reason)
    if not _arch_ok(q.device):
        raise ValueError("validated on gfx950 only: on gfx942 the kernels need more LDS than there is")
    return tokens, heads, kv.shape[0], t.shape[1]


def _arch_ok(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _CAPABILITY:
        _CAPABILITY[index] = tuple(torch.cuda.get_device_capability(index)) in CAPABILITIES
    return _CAPABILITY[index]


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
        dq, dkv, dsink = sparse_mla_bwd_triton(
            q, kv, o, do.contiguous(), topk_indices, lse, attn_sink=attn_sink, kv_lora_rank=D_V, scale=scale
        )
    return dq, dkv.view_as(kv), dsink
