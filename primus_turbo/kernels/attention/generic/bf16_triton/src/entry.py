###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of the Cell, ``fwd`` and ``bwd``: check the call against the contract (the manifest's), then launch.

Both raise ValueError, launching nothing, for a call outside the contract."""

from numbers import Real

import torch

from .launch import _lse_delta_len, dense_backward, dense_forward

DTYPES = (torch.bfloat16, torch.float16)
MAX_BATCH, MAX_SEQ, MAX_HEADS = 64, 16384, 128
MIN_HEAD_DIM, MAX_HEAD_DIM = 32, 256
MAX_ELEMENTS = 2**31 - 1  # the kernels address every tensor with 32-bit offsets


def _scale(softmax_scale, head_dim):
    if softmax_scale is None:
        return None
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, Real):
        raise ValueError(f"softmax_scale must be a number or None, not {softmax_scale!r}")
    scale = float(softmax_scale)
    if not (scale > 0.0 and scale < float("inf")):
        raise ValueError(f"softmax_scale must be positive and finite, not {softmax_scale!r}")
    return scale


def _window(window):
    try:
        left, right = (int(w) for w in window)
    except (TypeError, ValueError):
        raise ValueError(f"window must be a pair of integers (left, right), not {window!r}") from None
    if left < -1 or right < -1:
        raise ValueError(f"window bounds are -1 (none) or >= 0, not {window!r}")
    return left, right


def _check(q, k, v, causal, softmax_scale, window, sink):
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor) or t.ndim != 4:
            raise ValueError(f"{name} must be a 4-D torch tensor [b, s, h, d]")
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise ValueError(f"q, k and v must be on one GPU, not on {q.device}, {k.device} and {v.device}")
    if q.dtype not in DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"q, k and v must all be bfloat16 or all float16, not {q.dtype}, {k.dtype}, {v.dtype}"
        )
    b, sq, hq, dqk = q.shape
    bk, sk, hk, dk = k.shape
    if bk != b or dk != dqk or v.shape[:3] != k.shape[:3]:
        raise ValueError(
            f"shapes must be q [b, sq, hq, dqk], k [b, sk, hk, dqk], v [b, sk, hk, dv]; got q {tuple(q.shape)}, "
            f"k {tuple(k.shape)}, v {tuple(v.shape)}"
        )
    dv = v.shape[3]
    if not (1 <= b <= MAX_BATCH and 1 <= sq <= MAX_SEQ and 1 <= sk <= MAX_SEQ):
        raise ValueError(f"b must be in [1, {MAX_BATCH}], sq and sk in [1, {MAX_SEQ}]; got {b}, {sq}, {sk}")
    if not (1 <= hk <= hq <= MAX_HEADS) or hq % hk:
        raise ValueError(f"hq must be a multiple of hk, both in [1, {MAX_HEADS}]; got hq={hq}, hk={hk}")
    for name, d in (("dqk", dqk), ("dv", dv)):
        if not (MIN_HEAD_DIM <= d <= MAX_HEAD_DIM) or d % 2:
            raise ValueError(f"{name} must be even and in [{MIN_HEAD_DIM}, {MAX_HEAD_DIM}], not {d}")
    if max(q.numel(), k.numel(), v.numel(), b * sq * hq * dv) > MAX_ELEMENTS:
        raise ValueError(
            f"q, k, v and out must each have fewer than 2**31 elements; got {tuple(q.shape)} ..."
        )
    if not isinstance(causal, bool):
        raise ValueError(f"causal must be a bool, not {causal!r}")
    scale = _scale(softmax_scale, dqk)
    left, right = _window(window)
    if sink is not None:
        if (
            not isinstance(sink, torch.Tensor)
            or not sink.is_floating_point()
            or sink.device != q.device
            or tuple(sink.shape) != (hq,)
        ):
            raise ValueError(f"sink must be a floating-point tensor [hq] = [{hq}] on the GPU of q, or None")
    return scale, (left, right)


def fwd(q, k, v, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(out, lse)``: ``out [b, sq, hq, dv]`` (a new contiguous tensor of q's dtype) = softmax(q k^T * scale + mask)
    v per head, and ``lse``, the saved state that ``bwd`` takes (see the manifest)."""
    scale, window = _check(q, k, v, causal, softmax_scale, window, sink)
    return dense_forward(q, k, v, softmax_scale=scale, causal=causal, sink=sink, window_size=window)


def bwd(dout, q, k, v, out, lse, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(dq, dk, dv, dsink)``, float32 gradients of q, k and v (dsink in sink's dtype, None without a sink), for the
    ``out`` and ``lse`` of ``fwd`` with the same arguments. Writes the row deltas into ``lse``."""
    scale, window = _check(q, k, v, causal, softmax_scale, window, sink)
    b, sq, hq, dqk = q.shape
    sk = k.shape[1]
    if v.shape[3] != dqk and hq != k.shape[2]:
        raise ValueError(
            f"with GQA (hq {hq} != hk {k.shape[2]}) the backward takes dv == dqk only (dk and dv come out wrong "
            f"otherwise), not {dqk}, {v.shape[3]}"
        )
    if not causal and window[1] >= 0 and sq > sk + window[1]:
        raise ValueError(
            f"a window bound {window[1]} on the right leaves the first {sq - sk - window[1]} query rows without a key "
            "outside the causal mask, which the backward does not take"
        )
    want = (b, sq, hq, v.shape[3])
    for name, t in (("dout", dout), ("out", out)):
        if (
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != want
            or t.dtype != q.dtype
            or t.device != q.device
        ):
            raise ValueError(f"{name} must be a {q.dtype} tensor {list(want)} on the GPU of q")
    if (
        not isinstance(lse, torch.Tensor)
        or tuple(lse.shape) != (b, hq, _lse_delta_len(sq))
        or lse.dtype != torch.float32
        or lse.device != q.device
        or not lse.is_contiguous()
    ):
        raise ValueError(
            f"lse must be the contiguous float32 [{b}, {hq}, {_lse_delta_len(sq)}] that fwd returned"
        )
    return dense_backward(
        dout, q, k, v, out, lse, softmax_scale=scale, causal=causal, sink=sink, window_size=window
    )
