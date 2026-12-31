###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Bottom-right causal MLA-shaped attention (q/k head dim 192, v head dim 128, bf16, Hq == Hkv, Sq <= Skv) on
gfx1250: the entries ``fwd`` and ``bwd``.

The tensors are [b, s, h, d]-shaped and their bytes are in one of two orders, which the strides say: bshd (the
tensors are contiguous) or sbhd (``t.transpose(0, 1)`` is contiguous). The kernels take contiguous [B, S, H, D];
sbhd storage at b > 1 is handed over as [1, s, b * h, d], the same bytes with the batch folded into the heads, so
neither order is copied. ``fwd`` returns ``out`` [b, sq, hq, 128] in the order of q and ``lse`` [b, hq, sq] fp32
(natural log, contiguous); ``bwd`` takes them back with q, k, v and the gradient of ``out`` and returns ``dq``,
``dk``, ``dv`` in the order of q / k / v.

The kernels are this Cell's copies of the FlyDSL gfx1250 MLA forward (``fwd.py`` on ``fwd_kernel.py``) and backward
(``bwd.py`` on ``bwd_delta_kernel.py``, ``bwd_dkdv_kernel.py``, ``bwd_dq_kernel.py``). What is here is what main's
impl layer (``attention_flydsl_gfx1250_mla_impl.py``) and its gate (``flydsl_gfx1250_mla_unsupported_reason``) did
around them: the checks, as ``ValueError`` before anything is launched, and the fold of the batch.
"""

import contextlib
import math

import torch

D_QK, D_V = 192, 128
SEQ_MULTIPLE = 64  # the forward's q tiles (4 waves x 16 rows), k_dqds's kv units, k_dkdv's last kv block
ROWS_B = 192  # k_dkdv's kv block (bwd_dkdv_items.ROWS_B)
GRID_LIMIT = 1 << 16  # batch * heads is a 16-bit dimension of the launch grids
_BF16, _F32 = torch.bfloat16, torch.float32


def _fwd():
    # Imported on first use: the generators and kernels are built at the first call, not at import.
    from . import fwd

    return fwd


def _bwd():
    from . import bwd

    return bwd


def unsupported_reason(b, sq, sk, hq, hk, dqk, dv):
    """Why the kernels cannot take this shape, or None: main's gate, ``bwd.shape_unsupported_reason`` restated
    (on b * h: the folded call of b > 1 sbhd storage has batch 1 and b * h heads)."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if hq != hk:
        return f"MHA only (heads_q == heads_kv), got {hq} / {hk}"
    if min(b, hq) < 1:
        return "empty problem"
    if b * hq >= GRID_LIMIT:
        return f"batch * heads must be under {GRID_LIMIT} (a 16-bit dimension of the launch grids)"
    if sq < 1 or sk < 1 or sq % SEQ_MULTIPLE or sk % SEQ_MULTIPLE:
        return f"seqlen_q and seqlen_kv must be positive multiples of {SEQ_MULTIPLE}, not {sq} / {sk}"
    if sq > sk:
        return f"bottom-right causal needs seqlen_q <= seqlen_kv, got {sq} > {sk}"
    if b * hq * sk * D_QK * 2 >= 1 << 31:
        return "k must be under 2 GiB (the kernels' 32-bit byte offsets)"
    if b * hq * (-(-sk // ROWS_B) * ROWS_B) * D_QK * 2 >= 1 << 32:
        return f"k padded to {ROWS_B}-row kv blocks must be under 4 GiB (32-bit store offsets)"
    return None


def _scale(softmax_scale):
    if softmax_scale is None:
        return D_QK**-0.5
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise ValueError(f"softmax_scale must be a number or None, not {softmax_scale!r}")
    scale = float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"softmax_scale must be finite and positive, not {scale}")
    return scale


def _on(device):
    """The device guard of a launch on ``device``: none when it is the current one already (most calls)."""
    return (
        contextlib.nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    )


def _order(tensors):
    """'bshd' or 'sbhd': the byte order every one of these [b, s, h, d]-shaped tensors has; ValueError for others."""
    if all(t.is_contiguous() for t in tensors):
        return "bshd"
    if all(t.transpose(0, 1).is_contiguous() for t in tensors):
        return "sbhd"
    raise ValueError(
        "q, k and v must all be contiguous (bshd bytes) or all have contiguous [s, b, h, d] views (sbhd bytes); "
        f"got strides {[tuple(t.stride()) for t in tensors]}"
    )


def _check_qkv(q, k, v):
    """(b, sq, hq, fold) of q / k / v; ValueError for a call outside the contract."""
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
    return b, sq, hq, b > 1 and _order((q, k, v)) == "sbhd"


def _to_kernel(t, fold):
    """[b, s, h, d] in bshd bytes -> itself; in sbhd bytes with fold -> [1, s, b*h, d], the same bytes. Copies only
    ``dout`` (the one tensor taken in any byte order)."""
    if fold:
        b, s, h, d = t.shape
        return t.transpose(0, 1).contiguous().view(1, s, b * h, d)
    return t.contiguous()


def _from_kernel(x, batch):
    """Inverse of _to_kernel; a fold comes back as a [b, s, h, d] view of sbhd storage."""
    if x.shape[0] == batch:
        return x
    _, s, bh, d = x.shape
    return x.view(s, batch, bh // batch, d).transpose(0, 1)


def fwd(q, k, v, *, softmax_scale=None):
    """Bottom-right causal attention forward: q [b, sq, h, 192], k [b, sk, h, 192], v [b, sk, h, 128] bf16 on one
    gfx1250 GPU, all in bshd or all in sbhd byte order (query i sees keys j <= i + sk - sq). Returns (out
    [b, sq, h, 128] bf16 in that order, lse [b, h, sq] fp32 natural log).

    ``softmax_scale`` None is 1/sqrt(192); the scale is a run-time argument of the kernel. Enqueued on torch's
    current stream of q's GPU. See ``contract`` in the manifest; ValueError, with nothing launched, outside it."""
    scale = _scale(softmax_scale)
    b, sq, hq, fold = _check_qkv(q, k, v)
    qk, kk, vk = (_to_kernel(t, fold) for t in (q, k, v))
    with _on(q.device):
        out, lse = _fwd().flash_attn_mla_fwd(qk, kk, vk, scale, True)
    return _from_kernel(out, b), lse.view(b, hq, sq)


def bwd(dout, q, k, v, out, lse, *, softmax_scale=None):
    """Bottom-right causal attention backward: the q, k, v that ``fwd`` was called with, the out and lse it returned,
    and dout [b, sq, h, 128] bf16, the gradient of out in any byte order (copied to the order of q when it is not in
    it). Returns (dq, dk, dv) in the order of q, k and v. ``softmax_scale`` must be the forward's.

    Every output element is written by one workgroup: the backward is deterministic. It holds a dS scratch of about
    b * h * sq * sk bytes, in head chunks over PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB (see the manifest). Enqueued on
    torch's current stream of q's GPU (and a side stream joined to it when chunked). ValueError, with nothing
    launched, outside the contract."""
    scale = _scale(softmax_scale)
    b, sq, hq, fold = _check_qkv(q, k, v)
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
    if not (out.transpose(0, 1).is_contiguous() if fold else out.is_contiguous()):
        raise ValueError("out must be in the byte order of q, as fwd returned it")
    if not lse.is_contiguous():
        raise ValueError("lse must be the contiguous [b, h, s] tensor fwd returned")
    qk, kk, vk, outk, dok = (_to_kernel(t, fold) for t in (q, k, v, out, dout))
    lsek = lse.view(1, b * hq, sq) if fold else lse
    with _on(q.device):
        grads = _bwd().flash_attn_mla_bwd(dok, qk, kk, vk, outk, lsek, scale, True)
    return tuple(_from_kernel(g, b) for g in grads)
