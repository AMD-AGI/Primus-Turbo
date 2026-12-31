###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dense softmax attention with a learned sink (one extra logit per query head, in the softmax denominator only) by
AITER's Triton flash-attention kernels: ``fwd`` and ``bwd``, the calls the AITER backend of ``turbo.ops.flash_attn_func``
makes when it is given a sink.

The kernels are AITER's (``aiter.ops.triton.attention.mha._flash_attn_forward`` and
``aiter.ops.triton.attention.mha_onekernel_bwd.flash_attn_onekernel_backward``); aiter is imported at the first call,
never at import. This module does what the AITER branch of the op layer did around them: it checks the call, maps the
causal window (left, 0) to AITER's (left, -1), allocates the gradients in the storage order of q, k and v and zeroes the
dq rows that see no key. See ``contract`` in the manifest.
"""

import math

import torch

_DTYPES = (torch.float16, torch.bfloat16)
_HEAD_DIMS = (16, 32, 64, 128, 256)  # the head dims the tests cover (q, k and v alike)
_ARCHS = ("gfx942", "gfx950")
_ARCH = {}  # torch device -> gfx name of the GPU, asked once per device
_KERNELS = None


def _kernels():
    """AITER's entry points, imported at the first call."""
    global _KERNELS
    if _KERNELS is None:
        try:
            from aiter.ops.triton.attention.mha import _flash_attn_forward
            from aiter.ops.triton.attention.mha_onekernel_bwd import (
                flash_attn_onekernel_backward,
            )
        except ImportError as exc:
            raise ImportError(
                "attention/generic/bf16_sink_aiter_triton needs amd-aiter (https://github.com/ROCm/aiter); it could "
                "not be imported"
            ) from exc
        _KERNELS = {"forward": _flash_attn_forward, "backward": flash_attn_onekernel_backward}
    return _KERNELS


def _arch(device):
    arch = _ARCH.get(device)
    if arch is None:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        _ARCH[device] = arch
    return arch


def _storage(t):
    """``bshd``, ``sbhd`` or ``bhsd``: the order of the bytes of a ``[b, s, h, d]``-shaped tensor (the rule of the op
    layer's ``_infer_qkv_format``), or None."""
    s0, s1, s2, s3 = t.stride()
    if s3 != 1:
        return None
    if s0 >= s1 >= s2:
        return "bshd"
    if s1 >= s0 >= s2:
        return "sbhd"
    if s0 >= s2 >= s1:
        return "bhsd"
    return None


def _empty(shape, storage, like):
    """An uninitialised ``[b, s, h, d]``-shaped tensor whose bytes are in ``storage`` order."""
    b, s, h, d = shape
    if storage == "sbhd":
        return torch.empty((s, b, h, d), dtype=like.dtype, device=like.device).permute(1, 0, 2, 3)
    if storage == "bhsd":
        return torch.empty((b, h, s, d), dtype=like.dtype, device=like.device).permute(0, 2, 1, 3)
    return torch.empty((b, s, h, d), dtype=like.dtype, device=like.device)


def _scale(softmax_scale, head_dim):
    if softmax_scale is None:
        return head_dim**-0.5
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise ValueError(f"softmax_scale must be a number or None, not {softmax_scale!r}")
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError(f"softmax_scale must be a positive finite number, not {softmax_scale!r}")
    return float(softmax_scale)


def _window(window, causal):
    """AITER's (left, right) for the window of the call: a left bound of at least 1 or none, and on the right none or
    that of causal. AITER's Triton kernels take a left bound of 0 for none (main's adapter passed window (0, 0) on as
    plain causal attention), and no right bound but causal's."""
    try:
        left, right = (int(w) for w in window)
    except (TypeError, ValueError):
        raise ValueError(f"window must be (left, right), not {window!r}") from None
    if any(isinstance(w, bool) for w in window) or left < -1 or right < -1:
        raise ValueError(f"window sizes are -1 (unbounded) or >= 0, not {window!r}")
    if right >= 0 and not (causal and right == 0):
        raise ValueError(
            f"window {window!r}: the only right bound is that of causal (right 0 with causal=True)"
        )
    if left == 0:
        raise ValueError(
            f"window {window!r}: a left bound is at least 1 (AITER's Triton kernels read 0 as none)"
        )
    return left, -1


def _check(q, k, v, causal, window, sink):
    """The shapes, dtypes and storage of a call, or ValueError."""
    if not isinstance(causal, bool):
        raise ValueError(f"causal must be a bool, not {causal!r}")
    left, right = _window(window, causal)
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor) or t.dim() != 4:
            raise ValueError(f"{name} must be a 4-D [b, s, h, d] torch tensor")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("q, k and v must be on one GPU")
    if _arch(q.device) not in _ARCHS:
        raise ValueError(
            f"attention/generic/bf16_sink_aiter_triton is validated on {list(_ARCHS)}, not {_arch(q.device)}"
        )
    if q.dtype not in _DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"q, k and v must all be bfloat16 or all float16, not {q.dtype}, {k.dtype}, {v.dtype}"
        )
    b, sq, hq, dqk = q.shape
    _, sk, hk, dv = v.shape
    if k.shape != (b, sk, hk, dqk) or v.shape[0] != b:
        raise ValueError(
            f"q [b, sq, hq, dqk], k [b, sk, hk, dqk], v [b, sk, hk, dv] do not agree: "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if min(b, sq, sk, hq, hk) < 1:
        raise ValueError("every dimension of q, k and v must be at least 1")
    if hq % hk:
        raise ValueError(f"hq ({hq}) must be a multiple of hk ({hk})")
    if dqk != dv or dqk not in _HEAD_DIMS:
        raise ValueError(f"head dims (dqk, dv) must be equal and one of {_HEAD_DIMS}, not ({dqk}, {dv})")
    storage = _storage(q)
    if storage is None or _storage(k) != storage or _storage(v) != storage:
        raise ValueError("q, k and v must all be stored bshd, sbhd or bhsd, with unit stride along d")
    if (
        not isinstance(sink, torch.Tensor)
        or tuple(sink.shape) != (hq,)
        or not sink.is_floating_point()
        or sink.device != q.device
    ):
        raise ValueError(
            f"sink must be a floating-point tensor [hq] = [{hq}] on {q.device} (this Cell needs one)"
        )
    return storage, (left, right)


def fwd(q, k, v, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(out, lse)``: out ``[b, sq, hq, dv]`` stored bshd (contiguous) whatever the storage of q, lse fp32
    ``[b, hq, sq]`` natural log, the sink included."""
    _, (left, right) = _check(q, k, v, causal, window, sink)
    scale = _scale(softmax_scale, q.shape[-1])
    with torch.cuda.device(q.device):
        out, lse, _, _, _, *extra = _kernels()["forward"](
            q,
            k,
            v,
            0.0,
            scale,
            causal,
            left,
            right,
            None,
            None,
            True,
            False,
            q.shape[1],
            k.shape[1],
            sink=sink,
        )
    # aiter >= v0.1.30 appends an rng_state, None for this implementation: anything else is an unreviewed change.
    if extra not in ([], [None]):
        raise RuntimeError(
            "unexpected return of aiter's Triton flash-attention forward for the installed aiter"
        )
    sq, sk = q.shape[1], k.shape[1]
    if causal and sq > sk:
        # The first sq - sk query rows see no key, only the sink: their LSE is the sink logit, where the kernel
        # leaves 0 (their output, 0, is right).
        lse[:, :, : sq - sk] = sink.float().view(1, -1, 1)
    return out, lse


def bwd(dout, q, k, v, out, lse, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(dq, dk, dv, dsink)`` for the q, k, v, out and lse of one ``fwd`` call: dq, dk and dv in the storage order of
    q, k and v, dsink fp32 ``[hq]``."""
    storage, (left, _) = _check(q, k, v, causal, window, sink)
    b, sq, hq, dqk = q.shape
    _, sk, hk, dv = v.shape
    for name, t, shape in (("dout", dout, (b, sq, hq, dv)), ("out", out, (b, sq, hq, dv))):
        if (
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != shape
            or t.dtype != q.dtype
            or t.device != q.device
        ):
            raise ValueError(f"{name} must be a {q.dtype} tensor of shape {shape} on {q.device}")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have unit stride along d")
    if not isinstance(lse, torch.Tensor) or tuple(lse.shape) != (b, hq, sq) or lse.dtype != torch.float32:
        raise ValueError(f"lse must be the fp32 [b, hq, sq] = {(b, hq, sq)} of fwd")
    scale = _scale(softmax_scale, dqk)
    with torch.cuda.device(q.device):
        dq = _empty(q.shape, storage, q)
        dk = _empty(k.shape, storage, k)
        dv_ = _empty(v.shape, storage, v)
        dsink = torch.zeros_like(sink, dtype=torch.float32)
        # With causal and more queries than keys the first sq - sk query rows see no key: their dq is zero, and the
        # kernel skips the query tiles wholly inside them without writing.
        if causal and sq > sk:
            dq[:, : sq - sk].zero_()
        sliding_window = left if left >= 0 else 0  # AITER's word for no window: 0
        if sliding_window == 0 and causal and dqk == 128 and _arch(q.device) == "gfx950":
            # There AITER's one-kernel backward without a window returns wrong dq and dsink for head dim 128 (seen with
            # amd-aiter 0.1.24.post1; main's AITER backend gives the same); with a window it is right. Under causal a
            # window of sk keys excludes no key (query i sees keys down to i + (sk - sq) - sk < 0), so the mask is the
            # same and the backward takes the path that is right.
            sliding_window = sk
        _kernels()["backward"](
            dout,
            q,
            k,
            v,
            out,
            lse,
            dq,
            dk,
            dv_,
            None,
            scale,
            None,
            causal,
            None,
            None,
            sq,
            sk,
            0.0,
            0,
            0,
            USE_INT64_STRIDES=True,
            sink=sink,
            dsink=dsink,
            sliding_window=sliding_window,
        )
    return dq, dk, dv_, dsink
