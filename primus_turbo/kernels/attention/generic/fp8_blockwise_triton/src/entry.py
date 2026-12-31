###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of the Cell, ``fwd`` and ``bwd``: check the call against the contract (the manifest's), then launch.

Both raise ValueError, launching nothing, for a call outside the contract."""

from numbers import Real

import torch

from .attention_kernel import FIXED_BLOCK_M
from .launch import _lse_delta_len, fp8_backward, fp8_forward, get_f8_fwd_dtype

MAX_BATCH, MAX_SEQ, MAX_HEADS = 64, 16384, 128
MIN_HEAD_DIM, MAX_HEAD_DIM = 32, 256
MAX_ELEMENTS = 2**31 - 1  # the kernels address every tensor with 32-bit offsets


def _check(q, q_descale, k, k_descale, v, v_descale, causal, softmax_scale, window, sink):
    tensors = (
        ("q", q),
        ("q_descale", q_descale),
        ("k", k),
        ("k_descale", k_descale),
        ("v", v),
        ("v_descale", v_descale),
    )
    for name, t in tensors:
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{name} must be a torch tensor")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.ndim != 4:
            raise ValueError(f"{name} must be 4-D [b, s, h, d]")
    if q.device.type != "cuda" or any(t.device != q.device for _, t in tensors):
        raise ValueError("q, k, v and their descales must be on one GPU")
    fp8 = get_f8_fwd_dtype(q.device)
    if any(t.dtype != fp8 for t in (q, k, v)):
        raise ValueError(
            f"q, k and v must be {fp8} (the FP8 format of this GPU), not {q.dtype}, {k.dtype}, {v.dtype}"
        )
    if not all(t.is_contiguous() for _, t in tensors):
        raise ValueError("q, k, v (contiguous bshd) and their descales must be contiguous")
    b, sq, hq, dqk = q.shape
    bk, sk, hk, dk = k.shape
    dv = v.shape[3]
    if bk != b or dk != dqk or v.shape[:3] != k.shape[:3]:
        raise ValueError(
            f"shapes must be q [b, sq, hq, dqk], k [b, sk, hk, dqk], v [b, sk, hk, dv]; got q {tuple(q.shape)}, "
            f"k {tuple(k.shape)}, v {tuple(v.shape)}"
        )
    if (
        not (1 <= b <= MAX_BATCH and 1 <= sq <= MAX_SEQ and 1 <= sk <= MAX_SEQ)
        or sq % FIXED_BLOCK_M
        or sk % FIXED_BLOCK_M
    ):
        raise ValueError(
            f"b must be in [1, {MAX_BATCH}], sq and sk multiples of {FIXED_BLOCK_M} in [1, {MAX_SEQ}]; got {b}, {sq}, {sk}"
        )
    if not (1 <= hk <= hq <= MAX_HEADS) or hq % hk:
        raise ValueError(f"hq must be a multiple of hk, both in [1, {MAX_HEADS}]; got hq={hq}, hk={hk}")
    for name, d in (("dqk", dqk), ("dv", dv)):
        if not (MIN_HEAD_DIM <= d <= MAX_HEAD_DIM) or d % 2:
            raise ValueError(f"{name} must be even and in [{MIN_HEAD_DIM}, {MAX_HEAD_DIM}], not {d}")
    if max(q.numel(), k.numel(), v.numel(), b * sq * hq * dv) > MAX_ELEMENTS:
        raise ValueError("q, k, v and out must each have fewer than 2**31 elements")
    for name, t, h, s in (
        ("q_descale", q_descale, hq, sq),
        ("k_descale", k_descale, hk, sk),
        ("v_descale", v_descale, hk, sk),
    ):
        if t.dtype != torch.float32 or tuple(t.shape) != (b, h, s // FIXED_BLOCK_M):
            raise ValueError(
                f"{name} must be float32 [{b}, {h}, {s // FIXED_BLOCK_M}], not {t.dtype} {tuple(t.shape)}"
            )
    if not isinstance(causal, bool):
        raise ValueError(f"causal must be a bool, not {causal!r}")
    if softmax_scale is None:
        scale = dqk**-0.5
    elif (
        isinstance(softmax_scale, bool)
        or not isinstance(softmax_scale, Real)
        or not 0 < float(softmax_scale) < float("inf")
    ):
        raise ValueError(f"softmax_scale must be a positive finite number or None, not {softmax_scale!r}")
    else:
        scale = float(softmax_scale)
    try:
        left, right = (int(w) for w in window)
    except (TypeError, ValueError):
        raise ValueError(f"window must be a pair of integers (left, right), not {window!r}") from None
    if left < -1 or right < -1:
        raise ValueError(f"window bounds are -1 (none) or >= 0, not {window!r}")
    if sink is not None:
        raise ValueError("this Cell has no attention sink")
    return scale, (left, right)


def fwd(
    q, q_descale, k, k_descale, v, v_descale, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None
):
    """``(out, lse)``: ``out [b, sq, hq, dv]`` bfloat16 = softmax(q k^T * scale + mask) v of the dequantized operands, P
    quantized to FP8 for the second product; ``lse`` the saved state that ``bwd`` takes (see the manifest)."""
    scale, window = _check(q, q_descale, k, k_descale, v, v_descale, causal, softmax_scale, window, sink)
    return fp8_forward(q, q_descale, k, k_descale, v, v_descale, scale, causal, window)


def bwd(
    dout,
    q,
    q_descale,
    k,
    k_descale,
    v,
    v_descale,
    out,
    lse,
    *,
    causal=False,
    softmax_scale=None,
    window=(-1, -1),
    sink=None,
):
    """``(dq, dk, dv, None)``: float32 gradients with respect to the dequantized q, k and v, for the ``out`` and ``lse``
    of ``fwd`` with the same arguments; dout is quantized to FP8 inside. Writes the row deltas into ``lse``."""
    scale, window = _check(q, q_descale, k, k_descale, v, v_descale, causal, softmax_scale, window, sink)
    b, sq, hq, dqk = q.shape
    sk, hk, dv = k.shape[1], k.shape[2], v.shape[3]
    if dv != dqk and hq != hk:
        raise ValueError(f"with GQA (hq {hq} != hk {hk}) the backward takes dv == dqk only, not {dqk}, {dv}")
    if not causal and window[1] >= 0 and sq > sk + window[1]:
        raise ValueError(
            "the backward does not take a mask that leaves a query row without a key outside causal"
        )
    want = (b, sq, hq, dv)
    for name, t in (("dout", dout), ("out", out)):
        if (
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != want
            or t.dtype != torch.bfloat16
            or t.device != q.device
        ):
            raise ValueError(f"{name} must be a bfloat16 tensor {list(want)} on the GPU of q")
    if not out.is_contiguous():
        raise ValueError("out must be the contiguous tensor fwd returned")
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
    dq, dk, dv_ = fp8_backward(
        dout, q, q_descale, k, k_descale, v, v_descale, out, lse, scale, causal, window
    )
    return dq, dk, dv_, None
