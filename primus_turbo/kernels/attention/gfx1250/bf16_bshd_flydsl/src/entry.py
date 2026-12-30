###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Flash attention on [b, s, h, d] tensors, FlyDSL, gfx1250 (MI455X): the entries ``fwd`` and ``bwd``.

The host side of ``flash_attn_flydsl_gfx1250_{forward,backward}_impl`` of main's
``primus_turbo/pytorch/kernels/attention/attention_flydsl_gfx1250_mha_impl.py`` (see ``provenance`` in the
manifest) without the torch custom ops, which stay in the front end: q, k, v in any byte order are made
contiguous, and ``interface.py`` (this Cell's copy of the kernel package's entry points) checks the call and
raises ValueError for what the kernels cannot take, before anything is launched. The gate of main's backend
(``_flydsl_gfx1250_ok`` of ``attention_impl.py``) is added here: a softmax_scale that is not a number, operands
not on one GPU or of different dtypes are refused too.

The two entries are one Cell because ``bwd`` consumes what ``fwd`` saved: the output and its LSE, [b, hq, sq]
float32 in natural log.
"""

from numbers import Real

import torch


def _interface():
    # Imported on first use: the package is wave32 WMMA code for gfx1250 only, and its modules raise ImportError
    # under a flydsl outside flydsl_version.FLYDSL_REQUIREMENT.
    from . import interface

    return interface


def _scale(softmax_scale, head_dim):
    if softmax_scale is None:
        return float(head_dim**-0.5)
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, Real):
        raise ValueError(f"softmax_scale must be a number or None, got {softmax_scale!r}")
    return float(softmax_scale)


def _check_operands(**tensors):
    first = next(iter(tensors.values()))
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor) or t.ndim != 4:
            raise ValueError(f"{name} must be a 4-D torch tensor [b, s, h, d]")
        if not t.is_cuda or t.device != first.device:
            raise ValueError(f"{name} must be on the GPU of the others ({first.device}), not {t.device}")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bfloat16, not {t.dtype}")


def _window_left(causal, window_left):
    try:
        wl = int(window_left)
    except (TypeError, ValueError):
        raise ValueError(f"window_left must be an int, got {window_left!r}") from None
    if wl >= 0 and not causal:
        raise ValueError(f"a sliding window (window_left {wl}) needs causal")
    return wl


def fwd(q, k, v, softmax_scale=None, causal=True, window_left=-1):
    """Forward: q [b, sq, hq, d], k / v [b, sk, hk, d] bfloat16 on one gfx1250 GPU, in any byte order (copied to
    contiguous when not). Returns (out [b, sq, hq, d] contiguous, lse [b, hq, sq] float32 natural log).

    causal is bottom-right (query i sees keys j <= i + sk - sq); ``window_left >= 0`` (causal only) also cuts keys
    below i + sk - sq - window_left. Enqueued on torch's current stream. Raises ValueError, launching nothing,
    for every call outside the manifest's ``contract``."""
    _check_operands(q=q, k=k, v=v)
    scale = _scale(softmax_scale, q.shape[-1])
    wl = _window_left(causal, window_left)
    q, k, v = (t.contiguous() for t in (q, k, v))
    with torch.cuda.device(q.device):
        return _interface().flash_attn_fwd(q, k, v, scale, bool(causal), wl)


def bwd(dout, q, k, v, out, lse, softmax_scale=None, causal=True, deterministic=False, window_left=-1):
    """Backward of ``fwd``: q, k, v, out, lse as ``fwd`` saw and returned them (contiguous), dout [b, sq, hq, d]
    bfloat16 in any byte order (copied when not contiguous), and fwd's softmax_scale, causal and window_left.

    Returns (dq, dk, dv) contiguous [b, s, h, d], dk / dv with hk heads. Unless ``deterministic``, a causal call
    of head dim 128 without a window (sq % 64 == 0, sk % 128 == 0) sums dQ with fp32 atomics. Enqueued on
    torch's current stream; the dQ chain runs on a side stream of its own, joined before returning. Raises
    ValueError, launching nothing, for every call outside the ``contract``."""
    _check_operands(dout=dout, q=q, k=k, v=v, out=out)
    scale = _scale(softmax_scale, q.shape[-1])
    wl = _window_left(causal, window_left)
    if not isinstance(lse, torch.Tensor) or lse.device != q.device:
        raise ValueError(f"lse must be a tensor on {q.device}")
    with torch.cuda.device(q.device):
        return _interface().flash_attn_bwd(
            dout.contiguous(), q, k, v, out, lse, scale, bool(causal), bool(deterministic), wl
        )
