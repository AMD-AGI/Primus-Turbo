###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/generic/fp8_blockwise_triton against an fp32 PyTorch math reference.

    python -m primus_turbo.kernels test attention/generic/fp8_blockwise_triton

Needs one GPU of the Cell's archs (gfx942 or gfx950), torch and triton; skipped with the reason otherwise.

The reference shares no code with the kernel: it dequantizes q, k and v (the FP8 values times their block scales) to
fp32, masks the scores, and takes the gradients from torch autograd. The kernel quantizes P (forward) and dO
(backward) to FP8 on top, so the tolerance is the one main's FP8 tests use, a relative Frobenius error of 0.1 (an SNR
of 20 dB) for out, dq, dk and dv; the errors measured are listed in REL below. A wrong mask, scale or head mapping
gives errors of order 1. LSE (not quantized) is compared absolutely, 2e-2.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
_ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if _ARCH not in ("gfx942", "gfx950"):
    pytest.skip(f"this Cell is validated on gfx942 and gfx950, not {_ARCH}", allow_module_level=True)

from primus_turbo.kernels.attention.generic.fp8_blockwise_triton.src.entry import bwd, fwd  # noqa: E402
from primus_turbo.kernels.attention.generic.fp8_blockwise_triton.src.launch import lse_rows  # noqa: E402
from primus_turbo.kernels.attention.generic.fp8_blockwise_triton.src.quantize import (  # noqa: E402
    quantize_blockwise,
)

REL = 0.1  # main's 20 dB


def reference(q, k, v, causal, scale, window):
    """(out [b, sq, hq, dv], lse [b, hq, sq], has_key [sq]) in fp32; differentiable."""
    b, sq, hq, _ = q.shape
    sk, hk = k.shape[1], k.shape[2]
    g = hq // hk
    qf = q.permute(0, 2, 1, 3)
    kf = k.permute(0, 2, 1, 3).repeat_interleave(g, dim=1)
    vf = v.permute(0, 2, 1, 3).repeat_interleave(g, dim=1)
    s = (qf @ kf.transpose(-1, -2)) * scale
    i = torch.arange(sq, device=q.device)[:, None]
    j = torch.arange(sk, device=q.device)[None, :]
    off = sk - sq
    left, right = window
    if causal:
        right = 0 if right < 0 else min(right, 0)
    allowed = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    if left >= 0:
        allowed &= j >= i + off - left
    if right >= 0:
        allowed &= j <= i + off + right
    s = s.masked_fill(~allowed, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    safe = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    p = torch.exp(s - safe[..., None])
    return (p @ vf).permute(0, 2, 1, 3), lse, allowed.any(dim=1)


def dequantize(t, descale):
    b, s, h, d = t.shape
    scales = descale.permute(0, 2, 1).reshape(b, s // 64, 1, h, 1)
    return (t.float().view(b, s // 64, 64, h, d) * scales).view(b, s, h, d)


def _rel(a, r):
    a, r = a.double(), r.double()
    if not torch.isfinite(a).all():
        return float("inf")
    return ((a - r).norm() / max(r.norm().item(), 1e-3 * r.numel() ** 0.5)).item()


def _operands(b, sq, sk, hq, hk, dqk, dv, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, sq, hq, dqk, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(b, sk, hk, dqk, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(b, sk, hk, dv, device="cuda", dtype=torch.bfloat16, generator=g)
    (q8, qd), (k8, kd), (v8, vd) = (quantize_blockwise(t) for t in (q, k, v))
    return q8, qd, k8, kd, v8, vd


def check(shape, causal=False, window=(-1, -1), scale=None, backward=True):
    b, sq, sk, hq, hk, dqk, dv = shape
    ops = _operands(*shape)
    out, lse = fwd(*ops, causal=causal, softmax_scale=scale, window=window)
    assert out.shape == (b, sq, hq, dv) and out.dtype == torch.bfloat16
    q8, qd, k8, kd, v8, vd = ops
    qr, kr, vr = (dequantize(t, d).requires_grad_() for t, d in ((q8, qd), (k8, kd), (v8, vd)))
    o_ref, lse_ref, has_key = reference(qr, kr, vr, causal, dqk**-0.5 if scale is None else scale, window)
    assert _rel(out, o_ref) < REL, ("out", _rel(out, o_ref))
    if has_key.any():
        assert (lse_rows(lse, sq) - lse_ref)[:, :, has_key].abs().max().item() < 2e-2
    if not backward:
        return
    do = torch.randn(
        out.shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    dq, dk, dv_, none = bwd(do, *ops, out, lse, causal=causal, softmax_scale=scale, window=window)
    assert none is None
    o_ref.backward(do.float())
    for name, a, r in (("dq", dq, qr.grad), ("dk", dk, kr.grad), ("dv", dv_, vr.grad)):
        assert a.shape == r.shape and a.dtype == torch.float32, name
        assert _rel(a, r) < REL, (name, _rel(a, r))


SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv)
    (2, 256, 256, 8, 2, 128, 128),
    (2, 1024, 1024, 16, 4, 128, 128),
    (1, 128, 320, 4, 4, 64, 64),  # sq < sk
    (1, 320, 128, 4, 1, 64, 64),  # sq > sk, MQA (causal: the first 192 rows see no key)
    (1, 64, 64, 1, 1, 64, 64),
]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_dense(shape, causal):
    check(shape, causal=causal)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [(32, -1), (-1, 16), (32, 0), (100, 100)], ids=str)
def test_window(window, causal):
    check((1, 256, 384, 4, 2, 64, 64), causal=causal, window=window)


@pytest.mark.parametrize("causal", [False, True])
def test_window_of_one_key(causal):
    """window (0, 0): each query sees one key, so out = v of that key and dq = dk = 0 exactly; the kernel's dq and dk
    are the FP8 rounding of dP - delta (dO quantized for dP, not for delta), checked against the scale of dv."""
    ops = _operands(1, 256, 384, 4, 2, 64, 64)
    out, lse = fwd(*ops, causal=causal, window=(0, 0))
    q8, qd, k8, kd, v8, vd = ops
    qr, kr, vr = (dequantize(t, d).requires_grad_() for t, d in ((q8, qd), (k8, kd), (v8, vd)))
    o_ref, _, _ = reference(qr, kr, vr, causal, 64**-0.5, (0, 0))
    assert _rel(out, o_ref) < REL
    do = torch.randn_like(out)
    dq, dk, dv_, _ = bwd(do, *ops, out, lse, causal=causal, window=(0, 0))
    o_ref.backward(do.float())
    assert _rel(dv_, vr.grad) < REL
    scale = vr.grad.double().pow(2).mean().sqrt().item()
    for t in (dq, dk):
        assert torch.isfinite(t).all() and t.double().pow(2).mean().sqrt().item() < REL * scale


@pytest.mark.parametrize("d", [32, 96, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_head_dims(d, causal):
    check((1, 128, 192, 4, 2, d, d), causal=causal)


@pytest.mark.parametrize("causal", [False, True])
def test_other_value_head_dim(causal):
    """The DeepSeek-V3 MLA head dims: forward and backward without GQA; with GQA the backward refuses (main's gets dk
    and dv wrong)."""
    check((1, 256, 256, 4, 4, 192, 128), causal=causal)
    shape = (1, 256, 256, 4, 2, 192, 128)
    check(shape, causal=causal, backward=False)
    ops = _operands(*shape)
    out, lse = fwd(*ops, causal=causal)
    with pytest.raises(ValueError):
        bwd(torch.ones_like(out), *ops, out, lse, causal=causal)


def test_scale():
    check((1, 128, 192, 4, 2, 128, 128), scale=0.3)


BOUNDS = [
    (64, 64, 64, 2, 1, 64, 64),
    (1, 16384, 16384, 1, 1, 64, 64),
    (1, 16384, 64, 2, 1, 64, 64),
    (1, 64, 16384, 2, 1, 256, 256),
    (1, 128, 128, 128, 128, 128, 128),
    (1, 128, 128, 128, 1, 64, 64),
]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", BOUNDS, ids=lambda s: "x".join(map(str, s)))
def test_bounds(shape, causal):
    check(shape, causal=causal)


def test_refuses_what_is_outside_the_contract():
    q8, qd, k8, kd, v8, vd = _operands(1, 128, 128, 4, 2, 64, 64)
    other = torch.float8_e4m3fnuz if q8.dtype == torch.float8_e4m3fn else torch.float8_e4m3fn
    bf = torch.zeros(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
    refused = {
        "bf16 operands": (bf, qd, k8, kd, v8, vd),
        "the other FP8 format": (q8.view(other), qd, k8.view(other), kd, v8.view(other), vd),
        "a descale of another shape": (q8, qd[:, :, :1], k8, kd, v8, vd),
        "a float16 descale": (q8, qd.half(), k8, kd, v8, vd),
        "a sequence not a multiple of 64": (
            q8[:, :96].contiguous(),
            qd[:, :, :2].contiguous(),
            k8,
            kd,
            v8,
            vd,
        ),
        "non-contiguous q": (q8.transpose(1, 2).contiguous().transpose(1, 2), qd, k8, kd, v8, vd),
        "hq not a multiple of hk": (q8[:, :, :3].contiguous(), qd[:, :3].contiguous(), k8, kd, v8, vd),
        "on the CPU": (q8.cpu(), qd.cpu(), k8.cpu(), kd.cpu(), v8.cpu(), vd.cpu()),
    }
    for what, args in refused.items():
        with pytest.raises(ValueError):
            fwd(*args)
            pytest.fail(f"accepted {what}")
    ops = (q8, qd, k8, kd, v8, vd)
    for what, kwargs in {
        "a sink": dict(sink=torch.zeros(4, device="cuda")),
        "a window bound below -1": dict(window=(-2, 0)),
        "a negative scale": dict(softmax_scale=-1.0),
    }.items():
        with pytest.raises(ValueError):
            fwd(*ops, **kwargs)
            pytest.fail(f"accepted {what}")
    out, lse = fwd(*ops)
    do = torch.randn_like(out)
    for what, args in {
        "a float16 dout": (do.half(), *ops, out, lse),
        "an lse of another shape": (do, *ops, out, lse[:, :1]),
    }.items():
        with pytest.raises(ValueError):
            bwd(*args)
            pytest.fail(f"accepted {what}")
    q8, qd, k8, kd, v8, vd = _operands(1, 320, 128, 4, 1, 64, 64)
    out, lse = fwd(q8, qd, k8, kd, v8, vd, window=(-1, 0))
    with pytest.raises(ValueError):  # rows without a key outside causal
        bwd(torch.ones_like(out), q8, qd, k8, kd, v8, vd, out, lse, window=(-1, 0))
