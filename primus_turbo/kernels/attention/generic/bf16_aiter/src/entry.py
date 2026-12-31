###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dense softmax attention by AITER's flash-attention kernels (its assembly v3 kernels where they apply, CK tile
otherwise), without a sink: ``fwd`` and ``bwd``, the calls the AITER backend of ``turbo.ops.flash_attn_func`` makes.

The kernels are AITER's (``aiter.ops.mha._flash_attn_forward`` / ``_flash_attn_backward``, and ``fmha_v3_bwd`` for the
gfx942 GQA head-dim-64 backward with bf16 atomics); aiter is imported at the first call, never at import. This module
does what the AITER branch of the op layer did around them: it checks the call, pads the head dims to a multiple of 8
(scaled by the unpadded head dim), allocates the output and the gradients in the storage order of q, k and v, and slices
the padding off again. See ``contract`` in the manifest.
"""

import math

import torch

_DTYPES = (torch.float16, torch.bfloat16)
_MIN_HEAD_DIM, _MAX_HEAD_DIM = 16, 256  # the head dims the tests cover (padded to a multiple of 8)
_ARCHS = ("gfx942", "gfx950")
_ARCH = {}  # torch device -> gfx name of the GPU, asked once per device
_KERNELS = None


def _kernels():
    """AITER's entry points, imported at the first call."""
    global _KERNELS
    if _KERNELS is None:
        try:
            from aiter.ops.mha import (
                _flash_attn_backward,
                _flash_attn_forward,
                fmha_v3_bwd,
                mha_bwd,
            )
        except ImportError as exc:
            raise ImportError(
                "attention/generic/bf16_aiter needs amd-aiter (https://github.com/ROCm/aiter); it could not be imported"
            ) from exc
        _KERNELS = {
            "forward": _flash_attn_forward,
            "backward": _flash_attn_backward,
            "v3_bwd": fmha_v3_bwd,
            "ck_bwd": mha_bwd,
        }
    return _KERNELS


def _arch(device):
    arch = _ARCH.get(device)
    if arch is None:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        _ARCH[device] = arch
    return arch


def _storage(t):
    """``bshd``, ``sbhd`` or ``bhsd``: the order of the bytes of a ``[b, s, h, d]``-shaped tensor (the rule of the op
    layer's ``_infer_qkv_format``: strides ordered b > s > h, s > b > h or b > h > s), or None."""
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


def _window(window):
    try:
        left, right = (int(w) for w in window)
    except (TypeError, ValueError):
        raise ValueError(f"window must be (left, right), not {window!r}") from None
    if left < -1 or right < -1 or any(isinstance(w, bool) for w in window):
        raise ValueError(f"window sizes are -1 (unbounded) or >= 0, not {window!r}")
    if left == 0 and right <= 0:
        # AITER's kernels refuse these (RuntimeError "invalid argument" from the forward or the backward).
        raise ValueError(f"window {window!r}: a left bound of 0 needs a right bound of at least 1")
    return left, right


def _check(q, k, v, causal, window, sink):
    """The shapes, dtypes and storage of a call, or ValueError."""
    if sink is not None:
        raise ValueError(
            "attention/generic/bf16_aiter takes no sink (attention/generic/bf16_sink_aiter_triton does)"
        )
    if not isinstance(causal, bool):
        raise ValueError(f"causal must be a bool, not {causal!r}")
    left, right = _window(window)
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor) or t.dim() != 4:
            raise ValueError(f"{name} must be a 4-D [b, s, h, d] torch tensor")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("q, k and v must be on one GPU")
    if _arch(q.device) not in _ARCHS:
        raise ValueError(
            f"attention/generic/bf16_aiter is validated on {list(_ARCHS)}, not {_arch(q.device)}"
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
    if min(b, sq, sk, hq, hk, dqk, dv) < 1:
        raise ValueError("every dimension of q, k and v must be at least 1")
    if hq % hk:
        raise ValueError(f"hq ({hq}) must be a multiple of hk ({hk})")
    if not (dqk == dv or (dqk, dv) == (192, 128)) or not _MIN_HEAD_DIM <= dqk <= _MAX_HEAD_DIM:
        raise ValueError(
            f"head dims (dqk, dv) must be equal and in [{_MIN_HEAD_DIM}, {_MAX_HEAD_DIM}], or (192, 128);"
            f" not ({dqk}, {dv})"
        )
    storage = _storage(q)
    if storage is None or _storage(k) != storage or _storage(v) != storage:
        raise ValueError("q, k and v must all be stored bshd, sbhd or bhsd, with unit stride along d")
    return storage, (left, right)


def _pad(t, multiple=8):
    d = t.shape[-1]
    return t if d % multiple == 0 else torch.nn.functional.pad(t, [0, multiple - d % multiple])


def fwd(q, k, v, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(out, lse)``: out ``[b, sq, hq, dv]`` in the storage order of q, lse fp32 ``[b, hq, sq]`` natural log."""
    storage, (left, right) = _check(q, k, v, causal, window, sink)
    scale = _scale(softmax_scale, q.shape[-1])
    with torch.cuda.device(q.device):
        dv = v.shape[-1]
        q_p, k_p, v_p = _pad(q), _pad(k), _pad(v)
        b, sq, hq, _ = q.shape
        out = _empty((b, sq, hq, v_p.shape[-1]), storage, q)
        _, lse, _, _ = _kernels()["forward"](
            q_p,
            k_p,
            v_p,
            0.0,
            scale,
            causal,
            left,
            right,
            0,
            None,
            None,
            None,
            None,
            None,
            True,
            False,
            out=out,
        )
    return out[..., :dv], lse


def _gfx942_gqa_hd64_atomic16(q, k, v, causal, left, right, deterministic, atomic_fp32):
    """The gfx942 GQA head-dim-64 problems with bf16 atomics that AITER's assembly kernels run but its Python entry
    sends to CK (its dk batch-stride test never holds for a GQA dk); the AITER branch of the op layer called
    ``fmha_v3_bwd`` itself for them."""
    return (
        not atomic_fp32
        and _arch(q.device) == "gfx942"
        and q.size(-1) == k.size(-1) == v.size(-1) == 64
        and q.size(2) != k.size(2)
        and q.size(1) == k.size(1)
        and q.size(1) % 64 == 0
        and not deterministic
        and left == -1
        and right in ((0, -1) if causal else (-1,))
    )


def _gfx950_masked_rectangular(q, k, causal, left, right):
    """A masked problem whose query and key lengths differ, on gfx950. For these AITER's gfx950 assembly backward
    (fmha_v3_bwd with fp32 atomics, which its Python entry picks for head dims 72 to 128 and 192 / 128) returns wrong
    dq, dk and dv when the lengths are not whole tiles (seen with amd-aiter 0.1.24.post1: causal 200 / 300, 300 / 301,
    1000 / 1023, bf16 and fp16; main's AITER backend gives the same wrong gradients). The Cell sends them to AITER's
    CK backward instead, which is right for them."""
    return _arch(q.device) == "gfx950" and q.size(1) != k.size(1) and (causal or left >= 0 or right >= 0)


def bwd(
    dout,
    q,
    k,
    v,
    out,
    lse,
    *,
    causal=False,
    softmax_scale=None,
    window=(-1, -1),
    sink=None,
    deterministic=False,
    atomic_fp32=True,
):
    """``(dq, dk, dv, None)`` in the storage order of q, k and v, for the q, k, v, out and lse of one ``fwd`` call.

    ``deterministic``: AITER's deterministic backward. ``atomic_fp32``: dq accumulated with fp32 atomics (the
    default, as the op layer's PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32), or with 16-bit ones."""
    storage, (left, right) = _check(q, k, v, causal, window, sink)
    if not isinstance(deterministic, bool) or not isinstance(atomic_fp32, bool):
        raise ValueError("deterministic and atomic_fp32 are bools")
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
    # The gfx950 assembly kernels round bf16 to nearest even only (how_v3_bf16_cvt 0), as the op layer set it.
    cvt = 0 if torch.cuda.get_device_capability(q.device) >= (9, 5) else 1
    with torch.cuda.device(q.device):
        q_p, k_p, v_p, out_p, dout_p = _pad(q), _pad(k), _pad(v), _pad(out), _pad(dout)
        dq = _empty(q_p.shape, storage, q)
        dk = _empty(k_p.shape, storage, k)
        dv_p = _empty(v_p.shape, storage, v)
        # The kernels read the philox seed and offset of the forward's dropout only with dropout, which this Cell does
        # not take; the assembly ones still want a buffer for them.
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
        if _gfx942_gqa_hd64_atomic16(q_p, k_p, v_p, causal, left, right, deterministic, atomic_fp32):
            qc, kc, vc, oc, doc = (t.contiguous() for t in (q_p, k_p, v_p, out_p, dout_p))
            dq_c = torch.zeros_like(qc)
            dk_c = dk if dk.is_contiguous() else torch.empty_like(kc)
            dv_c = dv_p if dv_p.is_contiguous() else torch.empty_like(vc)
            _kernels()["v3_bwd"](
                doc,
                qc,
                kc,
                vc,
                oc,
                lse,
                0.0,
                scale,
                causal,
                -1,
                0 if causal else -1,
                False,
                False,
                cvt,
                dq_c,
                dk_c,
                dv_c,
                None,
                rng_state,
                None,
            )
            dq.copy_(dq_c)
            if dk_c is not dk:
                dk.copy_(dk_c)
            if dv_c is not dv_p:
                dv_p.copy_(dv_c)
        elif _gfx950_masked_rectangular(q_p, k_p, causal, left, right):
            _kernels()["ck_bwd"](
                dout_p,
                q_p,
                k_p,
                v_p,
                out_p,
                lse,
                0.0,
                scale,
                causal,
                left,
                right,
                deterministic,
                dq,
                dk,
                dv_p,
                None,
                None,
                None,
                rng_state,
                None,
                None,
                None,
            )
        else:
            _kernels()["backward"](
                dout_p,
                q_p,
                k_p,
                v_p,
                out_p,
                lse,
                dq,
                dk,
                dv_p,
                None,
                0.0,
                scale,
                causal,
                left,
                right,
                None,
                None,
                deterministic,
                rng_state,
                atomic_fp32,
                cvt,
            )
    return dq[..., :dqk], dk[..., :dqk], dv_p[..., :dv], None
