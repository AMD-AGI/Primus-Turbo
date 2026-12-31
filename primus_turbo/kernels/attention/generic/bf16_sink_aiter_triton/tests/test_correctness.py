###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/generic/bf16_sink_aiter_triton against an fp32 PyTorch reference (forward, and backward by
autograd, the sink's gradient included).

    python -m primus_turbo.kernels test attention/generic/bf16_sink_aiter_triton

Needs one gfx942 or gfx950 GPU, torch, triton and amd-aiter; skipped with the reason otherwise. The first call of a
shape compiles AITER's Triton kernels.

Tolerances: the kernels read bf16 / fp16 operands and write bf16 / fp16 results, so each output element carries a
rounding error of up to 2**-8 (bf16) relative to the exact result of those operands. The tests ask for a norm-wise
relative error under 1e-2 for out and 2e-2 for dq, dk, dv and dsink (sums over a whole sequence), with an absolute
floor of 1e-3 per element for references that are (nearly) zero; lse is fp32 throughout and is asked to agree within
1e-2.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
if ARCH not in ("gfx942", "gfx950"):
    pytest.skip(f"this Cell is validated on gfx942 and gfx950, not {ARCH}", allow_module_level=True)
pytest.importorskip("aiter", reason="needs amd-aiter")

from primus_turbo import kernels  # noqa: E402

KERNEL = "attention/generic/bf16_sink_aiter_triton"
fwd = kernels.entry(KERNEL, "fwd")
bwd = kernels.entry(KERNEL, "bwd")
BF16, FP16 = torch.bfloat16, torch.float16


def reference(q, k, v, sink, *, causal, scale, window=(-1, -1)):
    """fp32 math: (out [b, sq, hq, dv], lse [b, hq, sq]) for q [b, sq, hq, d], k and v [b, sk, hk, d], each kv head
    serving hq / hk query heads, and sink [hq], one more logit per query head in the softmax denominator with no value
    behind it; query i sees key j when j - i - (sk - sq) is within [-left, right] (an unbounded side -1), causal making
    right at most 0. Differentiable in q, k, v and sink."""
    b, sq, hq, _ = q.shape
    sk, hk = k.shape[1], k.shape[2]
    g = hq // hk
    qf = q.permute(0, 2, 1, 3)
    kf = k.permute(0, 2, 1, 3).repeat_interleave(g, dim=1)
    vf = v.permute(0, 2, 1, 3).repeat_interleave(g, dim=1)
    s = (qf @ kf.transpose(-1, -2)) * scale
    i = torch.arange(sq, device=q.device)[:, None]
    j = torch.arange(sk, device=q.device)[None, :]
    left, right = window
    if causal:
        right = 0 if right < 0 else min(right, 0)
    allowed = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    if left >= 0:
        allowed &= j >= i + (sk - sq) - left
    if right >= 0:
        allowed &= j <= i + (sk - sq) + right
    s = s.masked_fill(~allowed, float("-inf"))
    sink = sink.view(1, hq, 1, 1)
    m = torch.maximum(s.amax(dim=-1, keepdim=True), sink.expand(b, hq, sq, 1)).detach()
    e = torch.exp(s - m)
    l = e.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
    return ((e / l) @ vf).permute(0, 2, 1, 3), (m + torch.log(l)).squeeze(-1)


def storage_of(t):
    s0, s1, s2, _ = t.stride()
    return "bshd" if s0 >= s1 >= s2 else "sbhd" if s1 >= s0 >= s2 else "bhsd"


def make(shape, dtype, storage, gen):
    x = torch.randn(shape, generator=gen, device="cuda").to(dtype)
    if storage == "sbhd":
        return x.transpose(0, 1).contiguous().transpose(0, 1)
    if storage == "bhsd":
        return x.transpose(1, 2).contiguous().transpose(1, 2)
    return x


def assert_close(x, ref, rtol, what):
    x, ref = x.float(), ref.float()
    assert torch.isfinite(x).all(), f"{what}: not finite"
    err, size = (x - ref).norm().item(), ref.norm().item()
    assert err <= rtol * size + 1e-3 * ref.numel() ** 0.5, (
        f"{what}: |x - ref| = {err:.4g}, |ref| = {size:.4g}"
    )


def run_case(
    b,
    sq,
    sk,
    hq,
    hk,
    d,
    *,
    causal=False,
    window=(-1, -1),
    dtype=BF16,
    storage="bshd",
    scale=None,
    sink_dtype=torch.float32,
    seed=0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = make((b, sq, hq, d), dtype, storage, gen)
    k = make((b, sk, hk, d), dtype, storage, gen)
    v = make((b, sk, hk, d), dtype, storage, gen)
    dout = make((b, sq, hq, d), dtype, storage, gen)
    sink = (torch.randn((hq,), generator=gen, device="cuda") * 2).to(sink_dtype)
    out, lse = fwd(q, k, v, causal=causal, softmax_scale=scale, window=window, sink=sink)
    dq, dk, dv, dsink = bwd(
        dout, q, k, v, out, lse, causal=causal, softmax_scale=scale, window=window, sink=sink
    )
    torch.cuda.synchronize()
    assert out.shape == (b, sq, hq, d) and out.dtype == dtype and lse.shape == (b, hq, sq)
    assert out.is_contiguous(), "out is stored bshd"
    assert (dq.shape, dk.shape, dv.shape, dsink.shape) == (q.shape, k.shape, v.shape, sink.shape)
    assert dsink.dtype == torch.float32
    if (
        b > 1 and sq > 1 and sk > 1
    ):  # at b == 1 or s == 1 the storage orders are not told apart by the strides
        assert {storage_of(t) for t in (dq, dk, dv)} == {storage}, (
            "gradients keep the storage order of q, k, v"
        )
    qf, kf, vf, sf = (t.detach().float().requires_grad_() for t in (q, k, v, sink))
    ref_out, ref_lse = reference(
        qf, kf, vf, sf, causal=causal, scale=d**-0.5 if scale is None else scale, window=window
    )
    ref_out.backward(dout.float())
    assert_close(out, ref_out, 1e-2, "out")
    assert (lse - ref_lse).abs().max().item() <= 1e-2, "lse"
    for name, x, ref in (
        ("dq", dq, qf.grad),
        ("dk", dk, kf.grad),
        ("dv", dv, vf.grad),
        ("dsink", dsink, sf.grad),
    ):
        assert_close(x, ref, 2e-2, name)


CASES = {
    # GPT-OSS: GQA, head dim 64, causal with a sliding window of 128 (window (128, 0), or (128, -1) with causal)
    "gpt-oss-window": dict(b=2, sq=1024, sk=1024, hq=16, hk=2, d=64, causal=True, window=(128, 0)),
    "gpt-oss-window-1": dict(b=2, sq=1024, sk=1024, hq=16, hk=2, d=64, causal=True, window=(128, -1)),
    "gpt-oss-full": dict(b=2, sq=1024, sk=1024, hq=16, hk=2, d=64, causal=True),
    "non-causal": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=64),
    "non-causal-window": dict(b=2, sq=500, sk=700, hq=8, hk=2, d=64, window=(64, -1)),
    "window-1": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=64, causal=True, window=(1, 0)),
    # sequences that are not tile multiples, rectangular, rows that see only the sink
    "odd": dict(b=3, sq=77, sk=1000, hq=8, hk=8, d=64, causal=True, window=(100, 0)),
    "causal-sq<sk": dict(b=2, sq=200, sk=300, hq=8, hk=2, d=64, causal=True),
    "causal-sq>sk": dict(b=2, sq=300, sk=200, hq=8, hk=2, d=64, causal=True),
    "causal-sq>sk-window": dict(b=2, sq=300, sk=200, hq=8, hk=2, d=64, causal=True, window=(50, 0)),
    "sq>sk": dict(b=2, sq=300, sk=200, hq=8, hk=2, d=64),
    "decode": dict(b=4, sq=1, sk=1000, hq=8, hk=2, d=64, causal=True),
    # head dims: every power of two the Cell takes
    "d16": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=16),
    "d32": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=32, causal=True),
    "d128": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=128, causal=True, window=(128, 0)),
    # head dim 128, causal without a window: on gfx950 the Cell gives AITER's backward a window of sk keys
    "d128-causal": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=128, causal=True),
    "d128-causal-odd": dict(b=1, sq=1000, sk=1000, hq=4, hk=1, d=128, causal=True),
    "d128-causal-sq<sk": dict(b=2, sq=200, sk=300, hq=8, hk=2, d=128, causal=True),
    "d128-causal-sq>sk": dict(b=2, sq=300, sk=200, hq=8, hk=2, d=128, causal=True),
    "d128-causal-fp16": dict(b=2, sq=256, sk=256, hq=8, hk=8, d=128, causal=True, dtype=FP16),
    "d128-causal-s4096": dict(b=1, sq=4096, sk=4096, hq=16, hk=2, d=128, causal=True),
    "d128-non-causal": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=128),
    "d16-causal": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=16, causal=True),
    "d256": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=256, causal=True),
    # precisions, the sink's dtype, storage orders, scale
    "fp16": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=64, causal=True, dtype=FP16),
    "sink-bf16": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=64, causal=True, sink_dtype=BF16),
    "sbhd": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=64, causal=True, window=(128, 0), storage="sbhd"),
    "bhsd": dict(b=2, sq=512, sk=512, hq=8, hk=2, d=64, causal=True, storage="bhsd"),
    "scale": dict(b=2, sq=256, sk=256, hq=8, hk=2, d=64, causal=True, scale=0.3),
    "mqa": dict(b=2, sq=512, sk=512, hq=16, hk=1, d=64, causal=True),
    # the corners of the claimed ranges
    "b64": dict(b=64, sq=16, sk=16, hq=2, hk=1, d=64, causal=True),
    "s1": dict(b=2, sq=1, sk=1, hq=8, hk=2, d=64),
    "s16384": dict(b=1, sq=16384, sk=16384, hq=1, hk=1, d=64, causal=True, window=(128, 0)),
    "sq1-sk16384": dict(b=1, sq=1, sk=16384, hq=4, hk=1, d=64),
    "sq16384-sk1": dict(b=1, sq=16384, sk=1, hq=2, hk=2, d=64),
    "h128": dict(b=1, sq=256, sk=256, hq=128, hk=128, d=64, causal=True),
    "h128-mqa": dict(b=1, sq=256, sk=256, hq=128, hk=1, d=64),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_the_reference(name):
    run_case(**CASES[name])


def _ops(b=1, sq=64, sk=64, hq=4, hk=2, dqk=64, dv=64, dtype=BF16, device="cuda"):
    shapes = ((b, sq, hq, dqk), (b, sk, hk, dqk), (b, sk, hk, dv))
    return tuple(torch.ones(s, dtype=dtype, device=device) for s in shapes)


def test_refuses_what_is_outside_the_contract():
    q, k, v = _ops()
    sink = torch.zeros(4, device="cuda")
    wide = torch.ones((1, 64, 4, 128), dtype=BF16, device="cuda")
    refused = {
        "no sink": (_ops(), dict(sink=None)),
        "a sink of another shape": (_ops(), dict(sink=torch.zeros(2, device="cuda"))),
        "an integer sink": (_ops(), dict(sink=torch.zeros(4, dtype=torch.int32, device="cuda"))),
        "fp32": (_ops(dtype=torch.float32), dict(sink=sink)),
        "mixed dtypes": ((q, k, v.half()), dict(sink=sink)),
        "hq not a multiple of hk": (_ops(hq=3, hk=2), dict(sink=torch.zeros(3, device="cuda"))),
        "unequal head dims": (_ops(dqk=128, dv=64), dict(sink=sink)),
        "a head dim that is not a power of two": (_ops(dqk=96, dv=96), dict(sink=sink)),
        "a head dim above 256": (_ops(dqk=512, dv=512), dict(sink=sink)),
        "a strided head dim": ((wide[..., ::2], k, v), dict(sink=sink)),
        "operands on the CPU": (_ops(device="cpu"), dict(sink=sink.cpu())),
        "a right bound without causal": (_ops(), dict(sink=sink, window=(-1, 0))),
        "a right bound beyond causal": (_ops(), dict(sink=sink, causal=True, window=(-1, 4))),
        "a left bound of 0": (_ops(), dict(sink=sink, causal=True, window=(0, 0))),
        "a window below -1": (_ops(), dict(sink=sink, window=(-2, -1))),
        "causal that is not a bool": (_ops(), dict(sink=sink, causal=1)),
    }
    for what, (operands, options) in refused.items():
        with pytest.raises(ValueError):
            fwd(*operands, **options)
            pytest.fail(f"fwd accepted {what}")
    out, lse = fwd(q, k, v, sink=sink)
    for what, args in {
        "an lse of another shape": (out, q, k, v, out, lse[:, :, :-1]),
        "a dout of another dtype": (out.half(), q, k, v, out, lse),
    }.items():
        with pytest.raises(ValueError):
            bwd(*args, sink=sink)
            pytest.fail(f"bwd accepted {what}")
