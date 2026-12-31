###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx1250/bf16_triton against an fp32 PyTorch math reference.

    python -m primus_turbo.kernels test attention/gfx1250/bf16_triton

Needs a gfx1250 GPU, torch and triton; skipped with the reason otherwise. Not run when the Cell was written (no gfx1250
machine was reachable): these are the tests of attention/generic/bf16_triton, which passed on gfx942 and gfx950.

The reference shares no code with the kernel: q, k and v are upcast to fp32, the scores are masked, the sink is an
extra logit per head in the softmax denominator, and the gradients come from torch autograd. Tolerances: a relative
Frobenius error of 1e-2 for bf16 and 2e-3 for fp16 (out, dq, dk, dv) and 2e-2 / 4e-3 for the sink gradient (a sum over
every query row), measured errors being about 2e-3 for bf16 and 2.5e-4 for fp16; a wrong mask or head mapping gives
errors of order 1. The norm of a reference that is zero (a window of one key has dq = dk = 0) is floored at 1e-3 per
element. LSE is compared absolutely (1e-3) on the rows that see a key.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
_ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if _ARCH != "gfx1250":
    pytest.skip(f"this Cell is written for gfx1250, not {_ARCH}", allow_module_level=True)

from primus_turbo.kernels.attention.gfx1250.bf16_triton.src.entry import bwd, fwd  # noqa: E402
from primus_turbo.kernels.attention.gfx1250.bf16_triton.src.launch import _lse_delta_views  # noqa: E402

TOL = {torch.bfloat16: 1e-2, torch.float16: 2e-3}


def reference(q, k, v, causal, scale, window, sink):
    """(out [b, sq, hq, dv], lse [b, hq, sq], has_key [sq]) in fp32; differentiable."""
    b, sq, hq, _ = q.shape
    sk, hk = k.shape[1], k.shape[2]
    g = hq // hk
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(g, dim=1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(g, dim=1)
    s = (qf @ kf.transpose(-1, -2)) * scale
    i = torch.arange(sq, device=q.device)[:, None]
    j = torch.arange(sk, device=q.device)[None, :]
    off = sk - sq  # bottom-right aligned
    left, right = window
    if causal:
        right = 0 if right < 0 else min(right, 0)
    allowed = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    if left >= 0:
        allowed &= j >= i + off - left
    if right >= 0:
        allowed &= j <= i + off + right
    s = s.masked_fill(~allowed, float("-inf"))
    logits = (
        s if sink is None else torch.cat([s, sink.float().view(1, hq, 1, 1).expand(b, hq, sq, 1)], dim=-1)
    )
    lse = torch.logsumexp(logits, dim=-1)
    safe = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    p = torch.exp(s - safe[..., None])
    return (p @ vf).permute(0, 2, 1, 3), lse, allowed.any(dim=1)


def _rel(a, r):
    a, r = a.double(), r.double()
    if not torch.isfinite(a).all():
        return float("inf")
    return ((a - r).norm() / max(r.norm().item(), 1e-3 * r.numel() ** 0.5)).item()


def _inputs(b, sq, sk, hq, hk, dqk, dv, dtype=torch.bfloat16, sink=False, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, sq, hq, dqk, device="cuda", dtype=dtype, generator=g)
    k = torch.randn(b, sk, hk, dqk, device="cuda", dtype=dtype, generator=g)
    v = torch.randn(b, sk, hk, dv, device="cuda", dtype=dtype, generator=g)
    s = torch.randn(hq, device="cuda", dtype=torch.float32, generator=g) if sink else None
    return q, k, v, s


def check(shape, causal=False, window=(-1, -1), sink=False, scale=None, dtype=torch.bfloat16, backward=True):
    b, sq, sk, hq, hk, dqk, dv = shape
    q, k, v, s = _inputs(*shape, dtype=dtype, sink=sink)
    out, lse = fwd(q, k, v, causal=causal, softmax_scale=scale, window=window, sink=s)
    assert out.shape == (b, sq, hq, dv) and out.dtype == dtype
    qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
    sr = None if s is None else s.detach().clone().requires_grad_()
    o_ref, lse_ref, has_key = reference(qr, kr, vr, causal, dqk**-0.5 if scale is None else scale, window, sr)
    tol = TOL[dtype]
    assert _rel(out, o_ref) < tol, ("out", _rel(out, o_ref))
    lse_rows = _lse_delta_views(lse, sq)[0][:, :, has_key]
    if has_key.any():
        assert (lse_rows - lse_ref[:, :, has_key]).abs().max().item() < 1e-3
    if not backward:
        return
    do = torch.randn(
        out.shape, device="cuda", dtype=dtype, generator=torch.Generator(device="cuda").manual_seed(7)
    )
    dq, dk, dv_, dsink = bwd(do, q, k, v, out, lse, causal=causal, softmax_scale=scale, window=window, sink=s)
    o_ref.backward(do.float())
    for name, a, r in (("dq", dq, qr.grad), ("dk", dk, kr.grad), ("dv", dv_, vr.grad)):
        assert a.shape == r.shape and a.dtype == torch.float32, name
        assert _rel(a, r) < tol, (name, _rel(a, r))
    if s is None:
        assert dsink is None
    else:
        assert dsink.shape == s.shape and _rel(dsink, sr.grad) < 2 * tol, ("dsink", _rel(dsink, sr.grad))


SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv)
    (2, 256, 256, 8, 2, 128, 128),  # whole 64-row blocks, GQA
    (2, 200, 300, 8, 8, 64, 64),  # ragged, MHA, sq < sk
    (1, 300, 130, 4, 1, 64, 64),  # MQA, sq > sk (causal: the first 170 rows see no key)
    (3, 65, 63, 6, 3, 96, 96),  # one row and one key past a block, non-power-of-two head dim
    (1, 1, 1, 1, 1, 64, 64),
]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_dense(shape, causal):
    check(shape, causal=causal)


WINDOWS = [(32, -1), (-1, 16), (32, 16), (32, 0), (0, 0), (100, 100)]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", WINDOWS, ids=str)
def test_window(window, causal):
    check((1, 257, 513, 4, 2, 64, 64), causal=causal, window=window)


@pytest.mark.parametrize(
    "shape, causal, window",
    [
        ((2, 256, 256, 8, 2, 64, 64), True, (-1, -1)),
        ((2, 256, 256, 8, 2, 64, 64), True, (64, 0)),  # GPT-OSS: a sliding window and a sink
        ((2, 100, 77, 8, 8, 64, 64), False, (-1, -1)),
        ((1, 300, 130, 4, 1, 64, 64), True, (-1, -1)),  # rows without a key: their output is 0
        ((1, 300, 130, 4, 1, 64, 64), False, (-1, -1)),
    ],
)
def test_sink(shape, causal, window):
    check(shape, causal=causal, window=window, sink=True)


@pytest.mark.parametrize("d", [32, 34, 48, 72, 96, 128, 136, 200, 256])
def test_head_dims(d):
    check((1, 130, 190, 4, 2, d, d), causal=True)


@pytest.mark.parametrize("dqk, dv", [(192, 128), (64, 128), (128, 64)])
@pytest.mark.parametrize("causal", [False, True])
def test_other_value_head_dim(dqk, dv, causal):
    """dv != dqk: forward and backward without GQA (the DeepSeek-V3 MLA head dims); with GQA the forward only, the
    backward refuses it (main's backward gets dk and dv wrong there)."""
    check((2, 256, 256, 4, 4, dqk, dv), causal=causal)
    check((1, 130, 190, 4, 4, dqk, dv), causal=causal)
    shape = (1, 130, 190, 4, 2, dqk, dv)
    check(shape, causal=causal, backward=False)
    q, k, v, _ = _inputs(*shape)
    out, lse = fwd(q, k, v, causal=causal)
    with pytest.raises(ValueError):
        bwd(torch.ones_like(out), q, k, v, out, lse, causal=causal)


def test_scale_and_fp16():
    check((1, 130, 190, 4, 2, 128, 128), scale=0.3)
    check((2, 256, 256, 8, 2, 128, 128), causal=True, dtype=torch.float16)
    check((1, 200, 300, 4, 4, 64, 64), window=(16, 8), sink=True, dtype=torch.float16)


@pytest.mark.parametrize("order", ["sbhd", "bhsd", "expanded"])
def test_storage_orders(order):
    """[b, s, h, d]-shaped views of other storage, as the public operator passes them, give the bits of bshd."""
    shape = (2, 128, 192, 4, 2, 64, 64)
    q, k, v, _ = _inputs(*shape)
    if order == "expanded":  # one key/value row for every batch entry: a stride of 0
        k, v = k[:1].expand_as(k), v[:1].expand_as(v)
        views = q, k, v
    elif order == "sbhd":
        views = [t.transpose(0, 1).contiguous().transpose(0, 1) for t in (q, k, v)]
    else:
        views = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v)]
    contiguous = [t.contiguous() for t in views]
    o1, l1 = fwd(*views, causal=True)
    o2, l2 = fwd(*contiguous, causal=True)
    assert torch.equal(o1, o2) and torch.equal(_lse_delta_views(l1, 128)[0], _lse_delta_views(l2, 128)[0])
    do = torch.randn_like(o1)
    for a, b_ in zip(bwd(do, *views, o1, l1, causal=True)[:3], bwd(do, *contiguous, o2, l2, causal=True)[:3]):
        assert torch.equal(a, b_)
    if order == "expanded":
        check(shape, causal=True)


BOUNDS = [  # the ends of the claimed ranges: b, sq, sk 1..64 / 16384, hq, hk 1..128, d 32..256
    (64, 64, 64, 2, 1, 32, 32),
    (1, 16384, 16384, 1, 1, 64, 64),
    (1, 16384, 1, 2, 1, 64, 64),
    (1, 1, 16384, 2, 1, 256, 256),
    (1, 128, 128, 128, 128, 128, 128),
    (1, 128, 128, 128, 1, 64, 64),
]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", BOUNDS, ids=lambda s: "x".join(map(str, s)))
def test_bounds(shape, causal):
    check(shape, causal=causal)


def test_largest_tensors():
    """q and out of 2**31 * 254 / 256 elements, under the 32-bit offsets of the kernels: the last batch entry and the
    last kv-head group are checked against the reference."""
    b, s, hq, hk, d = 8, 16384, 64, 8, 254
    q, k, v, _ = _inputs(b, s, s, hq, hk, d, d)
    out, lse = fwd(q, k, v, causal=True)
    do = torch.randn_like(out)
    dq, dk, dv, _ = bwd(do, q, k, v, out, lse, causal=True)
    g = hq // hk
    for bi, kv in ((b - 1, hk - 1), (0, 0)):
        heads = slice(kv * g, (kv + 1) * g)
        qr = q[bi : bi + 1, :, heads].float().requires_grad_()
        kr = k[bi : bi + 1, :, kv : kv + 1].float().requires_grad_()
        vr = v[bi : bi + 1, :, kv : kv + 1].float().requires_grad_()
        o_ref, _, _ = reference(qr, kr, vr, True, d**-0.5, (-1, -1), None)
        assert _rel(out[bi : bi + 1, :, heads], o_ref) < 1e-2
        o_ref.backward(do[bi : bi + 1, :, heads].float())
        assert _rel(dq[bi : bi + 1, :, heads], qr.grad) < 1e-2
        assert _rel(dk[bi : bi + 1, :, kv : kv + 1], kr.grad) < 1e-2
        assert _rel(dv[bi : bi + 1, :, kv : kv + 1], vr.grad) < 1e-2
        del qr, kr, vr, o_ref
        torch.cuda.empty_cache()


def test_refuses_what_is_outside_the_contract():
    q, k, v, _ = _inputs(1, 64, 64, 4, 2, 64, 64)
    big = torch.empty(1, device="cuda", dtype=torch.bfloat16)
    refused_fwd = {
        "fp32": dict(q=q.float(), k=k.float(), v=v.float()),
        "mixed dtypes": dict(q=q, k=k.half(), v=v),
        "on the CPU": dict(q=q.cpu(), k=k.cpu(), v=v.cpu()),
        "3-D": dict(q=q[0], k=k[0], v=v[0]),
        "hq not a multiple of hk": dict(q=q[:, :, :3], k=k, v=v),
        "hk above hq": dict(q=q[:, :, :1], k=k, v=v),
        "odd head dim": dict(q=q[..., :63], k=k[..., :63], v=v),
        "head dim below 32": dict(q=q[..., :30], k=k[..., :30], v=v),
        "head dim above 256": dict(q=big.expand(1, 64, 4, 258), k=big.expand(1, 64, 2, 258), v=v),
        "batch mismatch": dict(q=q, k=k.expand(2, -1, -1, -1), v=v.expand(2, -1, -1, -1)),
        "b above 64": dict(
            q=big.expand(65, 4, 4, 64), k=big.expand(65, 4, 2, 64), v=big.expand(65, 4, 2, 64)
        ),
        "sq above 16384": dict(q=big.expand(1, 16385, 4, 64), k=k, v=v),
        "2**31 elements": dict(
            q=big.expand(4, 16384, 128, 256), k=big.expand(4, 64, 128, 256), v=big.expand(4, 64, 128, 256)
        ),
    }
    for what, args in refused_fwd.items():
        with pytest.raises(ValueError):
            fwd(**args)
            pytest.fail(f"accepted {what}")
    for what, kwargs in {
        "a window bound below -1": dict(window=(-2, -1)),
        "a window that is not a pair": dict(window=(1,)),
        "a causal flag that is not a bool": dict(causal=1),
        "a zero scale": dict(softmax_scale=0.0),
        "a sink of another shape": dict(sink=torch.zeros(3, device="cuda")),
        "an integer sink": dict(sink=torch.zeros(4, device="cuda", dtype=torch.int32)),
    }.items():
        with pytest.raises(ValueError):
            fwd(q, k, v, **kwargs)
            pytest.fail(f"accepted {what}")
    out, lse = fwd(q, k, v)
    do = torch.randn_like(out)
    for what, args in {
        "an lse of another shape": (do, q, k, v, out, lse[:, :, :-1]),
        "an out of another dtype": (do, q, k, v, out.half(), lse),
        "a dout of another shape": (do[:, :-1], q, k, v, out, lse),
    }.items():
        with pytest.raises(ValueError):
            bwd(*args)
            pytest.fail(f"accepted {what}")


def test_backward_refuses_rows_without_a_key_outside_causal():
    """A window bound on the right leaves the first rows without a key when sq > sk + right: main's backward returns
    NaN for them unless the mask is the causal one, so the backward refuses that; the forward computes it."""
    shape = (1, 300, 130, 4, 1, 64, 64)
    check(shape, window=(-1, 0), backward=False)
    q, k, v, _ = _inputs(*shape)
    out, lse = fwd(q, k, v, window=(-1, 0))
    with pytest.raises(ValueError):
        bwd(torch.ones_like(out), q, k, v, out, lse, window=(-1, 0))
    check(shape, causal=True, window=(-1, 0))  # the same mask from causal is computed
