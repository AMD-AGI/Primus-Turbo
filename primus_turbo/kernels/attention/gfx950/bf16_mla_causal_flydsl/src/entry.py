###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Causal MLA-shaped attention (q/k head dim 192, v head dim 128, bf16, Hq == Hkv, Sq == Skv) on gfx950: the
entries ``fwd`` and ``bwd``.

The tensors are [b, s, h, d]-shaped and their bytes are in one of two orders, which the strides say: bshd (the
tensors are contiguous) or sbhd (``t.permute(1, 0, 2, 3)`` is contiguous). Both run in place, on kernels compiled for
that order; at b == 1 the two are the same bytes and the bshd kernels run. ``fwd`` returns ``out`` [b, sq, hq, 128]
in the order of q and ``lse`` [b, hq, sq] fp32 (natural log), a view of [b, sq, hq] storage; ``bwd`` takes them
back with q, k, v and the gradient of ``out`` and returns ``dq``, ``dk``, ``dv`` in the order of q / k / v.

The kernels are this Cell's copies of the FlyDSL MLA forward (``flash_attn_fwd_mla.py`` on ``flash_attn_fwd_stock.py``)
and backward (``ops_bwd.py`` on ``flash_attn_bwd_stock.py``); ``ops_fwd.py`` and ``ops_bwd.py`` are their host
launchers as main has them. What is here is what the main impl layer
(``attention_flydsl_gfx950_mla_impl.py``) and its gate (``flydsl_gfx950_mla_unsupported_reason``) did around them:
the checks, now ``ValueError`` before anything is launched, and the choice of the byte order.
"""

import contextlib
import math

import torch

from . import ops_bwd, ops_fwd

D_QK, D_V = 192, 128
SEQ_MULTIPLE = 256  # the forward runs 256-row q blocks (the backward 32-row ones)
MAX_BATCH, MAX_HEADS, MAX_Q_BLOCKS = 1 << 7, 1 << 9, 1 << 15  # the forward's persistent job packing
I32_MAX = 2**31 - 1  # q's elements, as int32 buffer offsets
U32_MAX = 2**32 - 1
BLOCK_KV = 192  # the backward's kv band (ops_bwd.mla_bwd_*'s block_kv)
_BF16, _F32 = torch.bfloat16, torch.float32


def _default_scale():
    return 1.0 / math.sqrt(D_QK)


def _baked_scale(softmax_scale):
    """The forward's compile-time scale: None (1/sqrt(192), computed in the kernel) or the number."""
    if softmax_scale is None or abs(float(softmax_scale) - _default_scale()) <= 1e-12:
        return None
    return float(softmax_scale)


def _scale(softmax_scale):
    if softmax_scale is None:
        return None
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise ValueError(f"softmax_scale must be a number or None, not {softmax_scale!r}")
    scale = float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"softmax_scale must be finite and positive, not {scale}")
    return scale


def sbhd_dk_bytes(b, sk, hk):
    """The byte extent of the sbhd dK workspace that the backward's kv bands address: the last band of 192 rows runs
    past sk, and at b > 1 its rows sit after every batch's."""
    return -(-sk // BLOCK_KV) * BLOCK_KV * b * hk * D_QK * 2


def unsupported_reason(b, sq, sk, hq, hk, dqk, dv):
    """Why the kernels cannot take this shape, or None (the shape rules of ``supports`` and of the entries)."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if sq != sk:
        return f"self-attention only (sq == sk), got {sq} / {sk}"
    if hq != hk:
        return f"Hq == Hkv only, got {hq} / {hk}"
    if min(b, sq, hq) < 1:
        return "empty problem"
    if sq % SEQ_MULTIPLE:
        return f"the sequence length must be a multiple of {SEQ_MULTIPLE}, not {sq}"
    if b > MAX_BATCH or hq > MAX_HEADS or sq // SEQ_MULTIPLE > MAX_Q_BLOCKS:
        return f"the persistent schedule packs at most batch {MAX_BATCH}, {MAX_HEADS} heads, {MAX_Q_BLOCKS} q blocks"
    if b * sq * hq * D_QK > I32_MAX:
        return "q is too large for the int32 buffer offsets"
    return None


def _on(device):
    """The device guard of a launch on ``device``: none when it is the current one already (most calls)."""
    return (
        contextlib.nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    )


def _order(tensors):
    """'bshd' or 'sbhd': the byte order every one of these [b, s, h, d]-shaped tensors has; ValueError for others."""
    if all(t.is_contiguous() for t in tensors):
        return "bshd"
    if all(t.permute(1, 0, 2, 3).is_contiguous() for t in tensors):
        return "sbhd"
    raise ValueError(
        "q, k and v must all be contiguous (bshd bytes) or all have contiguous [s, b, h, d] views (sbhd bytes); "
        f"got strides {[tuple(t.stride()) for t in tensors]}"
    )


def _check_qkv(q, k, v):
    """(b, s, h, byte order) of q / k / v; ValueError for a call outside the contract. Written for few attribute
    reads: on small shapes the host time of a call is what it costs."""
    try:
        b, sq, hq, dqk = q.shape
        bk, sk, hk, dk = k.shape
        bv, sv, hv, dv = v.shape
        dtypes, device = (q.dtype, k.dtype, v.dtype), q.device
        same_device = k.device == device and v.device == device
    except (AttributeError, TypeError, ValueError):
        raise ValueError("q, k and v must be 4-D [b, s, h, d] torch tensors") from None
    if dtypes != (_BF16, _BF16, _BF16):
        raise ValueError(f"q, k and v must be bfloat16, not {dtypes}")
    if device.type != "cuda" or not same_device:
        raise ValueError(f"q, k and v must be on one GPU, not {q.device} / {k.device} / {v.device}")
    if dk != dqk or (bk, bv, sv, hv) != (b, b, sk, hk):
        raise ValueError(
            f"k {tuple(k.shape)} / v {tuple(v.shape)} must match each other and q {tuple(q.shape)}"
        )
    reason = unsupported_reason(b, sq, sk, hq, hk, dqk, dv)
    if reason is not None:
        raise ValueError(reason)
    order = _order((q, k, v))
    if order == "sbhd" and b > 1 and sbhd_dk_bytes(b, sk, hk) > U32_MAX:
        raise ValueError(
            "sbhd at b > 1: the backward's dK rows of the last kv band reach past 4 GiB, where main's kernel wraps "
            "around and overwrites other rows of dK (b * ceil(s / 192) * 192 * h * 384 bytes must stay under 2**32)"
        )
    return b, sq, hq, order


def fwd(q, k, v, *, softmax_scale=None):
    """Causal attention forward: q [b, s, h, 192], k [b, s, h, 192], v [b, s, h, 128] bf16 on one gfx950 GPU, all in
    bshd or all in sbhd byte order. Returns (out [b, s, h, 128] bf16 in that order, lse [b, h, s] fp32 natural log).

    ``softmax_scale`` None is 1/sqrt(192); another value is compiled into the forward. Enqueued on torch's current
    stream of q's GPU. See ``contract`` in the manifest; ValueError, with nothing launched, outside it."""
    scale = _baked_scale(_scale(softmax_scale))
    b, sq, hq, order = _check_qkv(q, k, v)
    with _on(q.device):
        if order == "bshd":
            out, lse = ops_fwd.mla_fwd_bshd(q, k, v, causal=True, return_lse=True, softmax_scale=scale)
        else:
            qs, ks, vs = (t.permute(1, 0, 2, 3) for t in (q, k, v))
            out_s, lse = ops_fwd.mla_fwd_sbhd(qs, ks, vs, causal=True, return_lse=True, softmax_scale=scale)
            out = out_s.permute(1, 0, 2, 3)
    return out, lse.view(b, sq, hq).permute(0, 2, 1)


def bwd(dout, q, k, v, out, lse, *, softmax_scale=None):
    """Causal attention backward: the q, k, v that ``fwd`` was called with, the out and lse it returned, and dout
    [b, s, h, 128] bf16, the gradient of out in any byte order (copied to the order of q when it is not in it).
    Returns (dq, dk, dv) in the order of q, k and v. ``softmax_scale`` must be the forward's.

    dQ is accumulated with bf16 atomics: the result is not bitwise repeatable. Enqueued on torch's current stream
    of q's GPU. ValueError, with nothing launched, outside the contract."""
    scale = _scale(softmax_scale)
    scale = _default_scale() if scale is None else scale
    b, sq, hq, order = _check_qkv(q, k, v)
    try:
        shapes, dtypes = (dout.shape, out.shape, lse.shape), (dout.dtype, out.dtype, lse.dtype)
        same_device = dout.device == q.device and out.device == q.device and lse.device == q.device
    except AttributeError:
        raise ValueError("dout, out and lse must be torch tensors") from None
    if shapes != ((b, sq, hq, D_V), (b, sq, hq, D_V), (b, hq, sq)) or dtypes != (_BF16, _BF16, _F32):
        raise ValueError(
            f"dout and out must be bfloat16 [b, s, h, {D_V}] = {[b, sq, hq, D_V]}, lse fp32 [b, h, s] = {[b, hq, sq]}"
        )
    if not same_device:
        raise ValueError(f"dout, out and lse must be on the GPU of q ({q.device})")
    if b > 1 and _order((out,)) != order:
        raise ValueError(f"out must be in the byte order of q ({order}), as fwd returned it")
    if not lse.transpose(1, 2).is_contiguous():
        raise ValueError("lse must be the [b, h, s] view of [b, s, h] storage that fwd returned")
    lse_k = lse.transpose(1, 2).view(b * sq, hq)
    with _on(q.device):
        if order == "bshd":
            return ops_bwd.mla_bwd_bshd(dout.contiguous(), q, k, v, out, lse_k, softmax_scale=scale)
        qs, ks, vs, outs, dos = (t.permute(1, 0, 2, 3) for t in (q, k, v, out, dout))
        grads = ops_bwd.mla_bwd_sbhd(dos.contiguous(), qs, ks, vs, outs, lse_k, softmax_scale=scale)
    return tuple(g.permute(1, 0, 2, 3) for g in grads)
