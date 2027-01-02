###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Full (bidirectional) FlyDSL flash attention within the segments of one packed sequence, gfx950 (MI355X):
the counterpart of the gfx1250 varlen functions in ``attention_flydsl_gfx1250_mha_impl``, with the same
arguments and results.

bf16, head_dim 64, 96 or 128, GQA, any segment lengths (empty ones included), no mask / dropout / bias. One launch
per kernel covers every segment, and the backward is deterministic (dQ and dK/dV come from kernels that each own
their output, no atomics). The kernels are those of ``primus_turbo.flydsl.flex_attention`` without a mask: the
segment count, the lengths and the softmax scale are launch arguments, so a new set of segments (every image of
a vision tower has its own) compiles nothing.
"""

import functools
import importlib.util
from typing import Optional

import torch

from primus_turbo.pytorch.core.utils import is_gfx950

__all__ = [
    "flydsl_gfx950_varlen_unsupported_reason",
    "flash_attn_flydsl_gfx950_varlen_forward_impl",
    "flash_attn_flydsl_gfx950_varlen_backward_impl",
]

_HEAD_DIMS = (64, 96, 128)
# FlashAttentionBackward options per head dim: a 32-row tile of 96 columns splits evenly over 128 threads, not 256
_BWD_CONFIG = {96: dict(num_waves=2)}
_MAX_BYTES = 1 << 32  # the kernels address each operand with 32-bit byte offsets
_MAX_SEGMENTS = 65535  # the launch grid's z
_SEGMENTS: dict = {}


@functools.lru_cache(maxsize=1)
def _unavailable_reason() -> Optional[str]:
    if not torch.cuda.is_available() or not is_gfx950():
        return "the gfx950 varlen kernels need a gfx950 GPU"
    if importlib.util.find_spec("flydsl") is None:
        return "FlyDSL is not installed"
    try:
        from primus_turbo.flydsl import flex_attention  # noqa: F401
        from primus_turbo.triton.attention import rowsum  # noqa: F401
    except Exception as exc:  # noqa: BLE001 -- a flydsl that cannot load the kernels is a decline
        return f"the gfx950 varlen kernels failed to import: {type(exc).__name__}: {exc}"
    return None


def flydsl_gfx950_varlen_unsupported_reason(q, k, v, segments) -> Optional[str]:
    """Why the kernels cannot run full attention within ``segments`` (ints, the boundaries from 0 to T) of
    packed ``[T, h, d]`` q / k / v, or None; never raises. Reads shapes and dtypes only."""
    reason = _unavailable_reason()
    if reason is not None:
        return reason
    if q.dim() != 3 or k.dim() != 3 or v.shape != k.shape:
        return (
            f"q / k / v must be [T, H, D], v as k; got {tuple(q.shape)} / {tuple(k.shape)} / {tuple(v.shape)}"
        )
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        return f"q / k / v must be bf16, got {q.dtype} / {k.dtype} / {v.dtype}"
    total, heads, dim = q.shape
    if k.shape[0] != total or k.shape[2] != dim:
        return f"q and k must share T and D, got {tuple(q.shape)} / {tuple(k.shape)}"
    if dim not in _HEAD_DIMS:
        return f"head_dim must be one of {_HEAD_DIMS}, got {dim}"
    if heads == 0 or k.shape[1] == 0 or heads % k.shape[1]:
        return f"{heads} query heads are not a multiple of {k.shape[1]} key heads"
    segments = list(segments)
    if (
        not segments
        or segments[0] != 0
        or segments[-1] != total
        or any(e < a for a, e in zip(segments, segments[1:]))
    ):
        return f"segments must run from 0 to T = {total}, non-decreasing"
    if total == 0:
        return "varlen needs at least one token"
    if len(segments) - 1 > _MAX_SEGMENTS:
        return f"at most {_MAX_SEGMENTS} segments, got {len(segments) - 1}"
    if total * heads * dim * 2 >= _MAX_BYTES:
        return f"q must be under 4 GiB, got {tuple(q.shape)}"
    return None


def _checked(q, k, v, segments):
    reason = flydsl_gfx950_varlen_unsupported_reason(q, k, v, segments)
    if reason is not None:
        raise ValueError(reason)


def _boundaries(segments, device):
    """``(int32 boundaries of the non-empty segments on device, longest length)``, kept per value: every
    layer of a tower reads the same few segmentations of its image."""
    key = (tuple(segments), device)
    kept = _SEGMENTS.get(key)
    if kept is None:
        ends = [0] + [e for a, e in zip(segments, segments[1:]) if e > a]
        longest = max(e - a for a, e in zip(ends, ends[1:]))
        kept = (torch.tensor(ends, dtype=torch.int32, device=device), longest)
        if len(_SEGMENTS) >= 64:
            _SEGMENTS.clear()
        _SEGMENTS[key] = kept
    return kept


@functools.lru_cache(maxsize=16)
def _kernels(head_dim, group, device_index):
    from primus_turbo.flydsl import flex_attention

    config = dict(dtype="bf16", head_dim=head_dim, qhead_per_kvhead=group, varlen_q=True, varlen_k=True)
    return flex_attention.FlashAttentionForward(**config), flex_attention.FlashAttentionBackward(
        **config, **_BWD_CONFIG.get(head_dim, {})
    )


def _scale(softmax_scale, head_dim):
    return float(head_dim**-0.5 if softmax_scale is None else softmax_scale)


def flash_attn_flydsl_gfx950_varlen_forward_impl(q, k, v, segments, softmax_scale=None):
    """Full attention within each segment of packed ``[T, h, d]`` q / k / v in one launch: returns
    (out ``[T, hq, d]`` contiguous, lse ``[hq, T]`` fp32 natural log)."""
    q, k, v = (t.contiguous() for t in (q, k, v))
    _checked(q, k, v, segments)
    cu, longest = _boundaries(segments, q.device)
    fwd, _ = _kernels(q.shape[2], q.shape[1] // k.shape[1], q.get_device())
    return fwd(
        q, k, v, _scale(softmax_scale, q.shape[2]), cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=longest
    )


def flash_attn_flydsl_gfx950_varlen_backward_impl(dout, q, k, v, out, lse, segments, softmax_scale=None):
    """(dq, dk, dv) of :func:`flash_attn_flydsl_gfx950_varlen_forward_impl`, whose q / k / v / out / lse
    these are; deterministic."""
    from primus_turbo.triton.attention.rowsum import rowsum_product

    dout, q, k, v = (t.contiguous() for t in (dout, q, k, v))
    _checked(q, k, v, segments)
    cu, longest = _boundaries(segments, q.device)
    _, bwd = _kernels(q.shape[2], q.shape[1] // k.shape[1], q.get_device())
    dq, dk, dv, _ = bwd(
        q,
        k,
        v,
        out,
        dout,
        lse,
        _scale(softmax_scale, q.shape[2]),
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=longest,
        max_seqlen_k=longest,
        dsum=rowsum_product(dout, out),
        # the segments cover every token, so the kernels write every element
        zero_outputs=False,
    )
    return dq, dk, dv
