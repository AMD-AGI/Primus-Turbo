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

import math

import torch

from . import ops_bwd, ops_fwd

D_QK, D_V = 192, 128
SEQ_MULTIPLE = 256  # the forward runs 256-row q blocks (the backward 32-row ones)
MAX_BATCH, MAX_HEADS, MAX_Q_BLOCKS = 1 << 7, 1 << 9, 1 << 15  # the forward's persistent job packing
I32_MAX = 2**31 - 1  # q's elements, as int32 buffer offsets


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
    for name, t, d in (("q", q, D_QK), ("k", k, D_QK), ("v", v, D_V)):
        if not isinstance(t, torch.Tensor) or t.dim() != 4:
            raise ValueError(f"{name} must be a 4-D [b, s, h, d] torch tensor")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bfloat16, not {t.dtype}")
        if not t.is_cuda or t.device != q.device:
            raise ValueError(f"{name} must be on the GPU of q ({q.device}), not {t.device}")
        if t.shape[-1] != d:
            raise ValueError(f"{name} must have head dim {d}, not {t.shape[-1]}")
    b, sq, hq, _ = q.shape
    if k.shape[0] != b or tuple(v.shape[:3]) != tuple(k.shape[:3]):
        raise ValueError(f"k {tuple(k.shape)} / v {tuple(v.shape)} must match each other and q's batch {b}")
    sk, hk = k.shape[1], k.shape[2]
    reason = unsupported_reason(b, sq, sk, hq, hk, q.shape[-1], v.shape[-1])
    if reason is not None:
        raise ValueError(reason)
    return b, sq, hq, _order((q, k, v))


def fwd(q, k, v, *, softmax_scale=None):
    """Causal attention forward: q [b, s, h, 192], k [b, s, h, 192], v [b, s, h, 128] bf16 on one gfx950 GPU, all in
    bshd or all in sbhd byte order. Returns (out [b, s, h, 128] bf16 in that order, lse [b, h, s] fp32 natural log).

    ``softmax_scale`` None is 1/sqrt(192); another value is compiled into the forward. Enqueued on torch's current
    stream of q's GPU. See ``contract`` in the manifest; ValueError, with nothing launched, outside it."""
    scale = _baked_scale(_scale(softmax_scale))
    b, sq, hq, order = _check_qkv(q, k, v)
    with torch.cuda.device(q.device):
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
    for name, t in (("dout", dout), ("out", out)):
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != (b, sq, hq, D_V):
            raise ValueError(f"{name} must be a [b, s, h, {D_V}] = {[b, sq, hq, D_V]} tensor")
        if t.dtype != torch.bfloat16 or t.device != q.device:
            raise ValueError(f"{name} must be bfloat16 on {q.device}")
    if _order((out,)) != order and b > 1:
        raise ValueError(f"out must be in the byte order of q ({order}), as fwd returned it")
    if not isinstance(lse, torch.Tensor) or tuple(lse.shape) != (b, hq, sq):
        raise ValueError(f"lse must be the [b, h, s] = {[b, hq, sq]} tensor fwd returned")
    if lse.dtype != torch.float32 or lse.device != q.device or not lse.permute(0, 2, 1).is_contiguous():
        raise ValueError("lse must be the fp32 [b, h, s] view of [b, s, h] storage that fwd returned")
    lse_k = lse.permute(0, 2, 1).reshape(b * sq, hq)
    with torch.cuda.device(q.device):
        if order == "bshd":
            return ops_bwd.mla_bwd_bshd(dout.contiguous(), q, k, v, out, lse_k, softmax_scale=scale)
        qs, ks, vs, outs, dos = (t.permute(1, 0, 2, 3) for t in (q, k, v, out, dout))
        grads = ops_bwd.mla_bwd_sbhd(dos.contiguous(), qs, ks, vs, outs, lse_k, softmax_scale=scale)
    return tuple(g.permute(1, 0, 2, 3) for g in grads)
