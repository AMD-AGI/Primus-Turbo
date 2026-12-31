###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/generic/bf16_aiter against an fp32 PyTorch reference (forward, and backward by autograd).

    python -m primus_turbo.kernels test attention/generic/bf16_aiter

Needs one gfx942 or gfx950 GPU, torch and amd-aiter; skipped with the reason otherwise. The first call of a kernel
variant may make aiter compile it (minutes); in a container whose aiter package directory is not writable, point
AITER_JIT_DIR at a writable directory.

Tolerances: the kernels read bf16 / fp16 operands and write bf16 / fp16 results, so each output element carries a
rounding error of up to 2**-8 (bf16) relative to the exact result of those operands. The tests ask for a norm-wise
relative error under 1e-2 for out (about twice that rounding) and 2e-2 for the gradients, whose sums over a whole
sequence add the rounding of every product, with an absolute floor of 1e-3 per element for references that are
(nearly) zero; lse is fp32 throughout and is asked to agree within 1e-2, with -inf exactly where a row sees no key.
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
if ARCH not in ("gfx942", "gfx950"):
    pytest.skip(f"this Cell is validated on gfx942 and gfx950, not {ARCH}", allow_module_level=True)
pytest.importorskip("aiter", reason="needs amd-aiter")

from primus_turbo import kernels  # noqa: E402

KERNEL = "attention/generic/bf16_aiter"
fwd = kernels.entry(KERNEL, "fwd")
bwd = kernels.entry(KERNEL, "bwd")
BF16, FP16 = torch.bfloat16, torch.float16


def reference(q, k, v, *, causal, scale, window=(-1, -1)):
    """fp32 math: (out [b, sq, hq, dv], lse [b, hq, sq]) for q [b, sq, hq, d], k and v [b, sk, hk, d], each kv head
    serving hq / hk query heads; query i sees key j when j - i - (sk - sq) is within [-left, right] (an unbounded side
    -1), causal making right at most 0. Rows that see no key give 0 and lse -inf. Differentiable."""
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
    m = s.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m).detach()
    e = torch.exp(s - m)
    l = e.sum(dim=-1, keepdim=True)
    p = e / torch.where(l == 0, torch.ones_like(l), l)
    return (p @ vf).permute(0, 2, 1, 3), (m + torch.log(l)).squeeze(-1)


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
    dqk,
    dv,
    *,
    causal=False,
    window=(-1, -1),
    dtype=BF16,
    storage="bshd",
    scale=None,
    seed=0,
    **bwd_options,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = make((b, sq, hq, dqk), dtype, storage, gen)
    k = make((b, sk, hk, dqk), dtype, storage, gen)
    v = make((b, sk, hk, dv), dtype, storage, gen)
    dout = make((b, sq, hq, dv), dtype, storage, gen)
    out, lse = fwd(q, k, v, causal=causal, softmax_scale=scale, window=window)
    dq, dk, dv_, dsink = bwd(
        dout, q, k, v, out, lse, causal=causal, softmax_scale=scale, window=window, **bwd_options
    )
    torch.cuda.synchronize()
    assert dsink is None
    assert out.shape == (b, sq, hq, dv) and out.dtype == dtype and lse.shape == (b, hq, sq)
    assert (dq.shape, dk.shape, dv_.shape) == (q.shape, k.shape, v.shape)
    if (
        b > 1 and sq > 1 and sk > 1
    ):  # at b == 1 or s == 1 the storage orders are not told apart by the strides
        assert {storage_of(t) for t in (out, dq, dk, dv_)} == {storage}, (
            "outputs keep the storage order of q, k, v"
        )
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    ref_out, ref_lse = reference(
        qf, kf, vf, causal=causal, scale=dqk**-0.5 if scale is None else scale, window=window
    )
    ref_out.backward(dout.float())
    assert_close(out, ref_out, 1e-2, "out")
    seen = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), seen), "lse is -inf exactly where a row sees no key"
    if seen.any():
        assert (lse[seen] - ref_lse[seen]).abs().max().item() <= 1e-2, "lse"
    for name, x, ref in (("dq", dq, qf.grad), ("dk", dk, kf.grad), ("dv", dv_, vf.grad)):
        assert_close(x, ref, 2e-2, name)


CASES = {
    # Llama-like GQA heads, every mask form
    "gqa": dict(b=2, sq=1024, sk=1024, hq=8, hk=2, dqk=128, dv=128),
    "gqa-causal": dict(b=2, sq=1024, sk=1024, hq=8, hk=2, dqk=128, dv=128, causal=True),
    "mqa-causal": dict(b=2, sq=512, sk=512, hq=16, hk=1, dqk=128, dv=128, causal=True),
    "mha": dict(b=2, sq=512, sk=512, hq=4, hk=4, dqk=128, dv=128),
    # sequences that are not tile multiples, rectangular, bottom-right causal, rows without keys
    "odd": dict(b=3, sq=77, sk=1000, hq=6, hk=3, dqk=128, dv=128),
    "odd-causal": dict(b=3, sq=1000, sk=1023, hq=6, hk=3, dqk=128, dv=128, causal=True),
    "causal-sq>sk": dict(b=2, sq=300, sk=200, hq=8, hk=2, dqk=128, dv=128, causal=True),
    "sq>sk": dict(b=2, sq=300, sk=200, hq=8, hk=2, dqk=128, dv=128),
    "decode": dict(b=4, sq=1, sk=1000, hq=8, hk=2, dqk=128, dv=128, causal=True),
    # causal with fewer queries than keys, lengths not whole tiles: gfx950 takes AITER's CK backward for them
    "causal-sq<sk": dict(b=2, sq=200, sk=300, hq=8, hk=2, dqk=128, dv=128, causal=True),
    "causal-300/301": dict(b=2, sq=300, sk=301, hq=8, hk=2, dqk=128, dv=128, causal=True),
    "causal-17/300": dict(b=2, sq=17, sk=300, hq=8, hk=2, dqk=128, dv=128, causal=True),
    "causal-sq<sk-fp16": dict(b=2, sq=200, sk=300, hq=8, hk=2, dqk=128, dv=128, causal=True, dtype=FP16),
    "causal-sq<sk-d192": dict(b=2, sq=200, sk=300, hq=8, hk=8, dqk=192, dv=128, causal=True),
    "causal-sq<sk-d96": dict(b=2, sq=200, sk=300, hq=8, hk=2, dqk=96, dv=96, causal=True),
    "right0-sq<sk": dict(b=2, sq=200, sk=300, hq=8, hk=2, dqk=128, dv=128, window=(-1, 0)),
    "causal-sq<sk-whole-tiles": dict(b=2, sq=512, sk=1024, hq=8, hk=2, dqk=128, dv=128, causal=True),
    # windows: causal with a left bound, two-sided, right only
    "window-causal": dict(b=2, sq=1024, sk=1024, hq=8, hk=2, dqk=128, dv=128, causal=True, window=(128, 0)),
    "window-causal-1": dict(
        b=2, sq=1024, sk=1024, hq=8, hk=2, dqk=128, dv=128, causal=True, window=(128, -1)
    ),
    "window-both": dict(b=2, sq=700, sk=900, hq=8, hk=2, dqk=128, dv=128, window=(64, 32)),
    "window-right": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=128, dv=128, window=(-1, 32)),
    "window-d64": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=64, dv=64, causal=True, window=(100, 0)),
    # head dims: the range's ends, 64, the DeepSeek MLA pair, ones the Cell pads to a multiple of 8
    "d16": dict(b=2, sq=256, sk=256, hq=8, hk=2, dqk=16, dv=16, causal=True),
    "d64": dict(b=2, sq=1024, sk=1024, hq=8, hk=2, dqk=64, dv=64, causal=True),
    "d256": dict(b=2, sq=256, sk=256, hq=8, hk=2, dqk=256, dv=256, causal=True),
    "d192-128": dict(b=2, sq=512, sk=512, hq=8, hk=8, dqk=192, dv=128, causal=True),
    "d36-padded": dict(b=2, sq=256, sk=256, hq=8, hk=2, dqk=36, dv=36),
    "d250-padded": dict(b=1, sq=256, sk=300, hq=4, hk=2, dqk=250, dv=250, causal=True),
    # precisions and storage orders
    "fp16": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=128, dv=128, dtype=FP16),
    "fp16-causal-d64": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=64, dv=64, dtype=FP16, causal=True),
    "sbhd": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=128, dv=128, causal=True, storage="sbhd"),
    "bhsd": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=128, dv=128, causal=True, storage="bhsd"),
    "sbhd-d60-padded": dict(b=2, sq=300, sk=300, hq=4, hk=4, dqk=60, dv=60, storage="sbhd"),
    "scale": dict(b=2, sq=256, sk=256, hq=8, hk=2, dqk=128, dv=128, causal=True, scale=0.3),
    # backward forms
    "deterministic": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=128, dv=128, causal=True, deterministic=True),
    "atomic16": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=128, dv=128, causal=True, atomic_fp32=False),
    # gfx942: the GQA head-dim-64 backward on fmha_v3_bwd with bf16 atomics
    "atomic16-gqa-d64": dict(
        b=2, sq=1024, sk=1024, hq=8, hk=2, dqk=64, dv=64, causal=True, atomic_fp32=False
    ),
    "atomic16-gqa-d64-nc": dict(b=2, sq=512, sk=512, hq=8, hk=2, dqk=64, dv=64, atomic_fp32=False),
    # the corners of the claimed ranges
    "b64": dict(b=64, sq=16, sk=16, hq=2, hk=1, dqk=128, dv=128, causal=True),
    "s1": dict(b=2, sq=1, sk=1, hq=8, hk=2, dqk=128, dv=128),
    "s16384": dict(b=1, sq=16384, sk=16384, hq=1, hk=1, dqk=128, dv=128, causal=True),
    "sq1-sk16384": dict(b=1, sq=1, sk=16384, hq=4, hk=1, dqk=64, dv=64),
    "sq16384-sk1": dict(b=1, sq=16384, sk=1, hq=2, hk=2, dqk=128, dv=128),
    "h128": dict(b=1, sq=256, sk=256, hq=128, hk=128, dqk=128, dv=128, causal=True),
    "h128-mqa": dict(b=1, sq=256, sk=256, hq=128, hk=1, dqk=64, dv=64),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_the_reference(name):
    run_case(**CASES[name])


def test_same_bits_on_a_second_call():
    """The forward and the deterministic backward give the same bits on the same inputs."""
    gen = torch.Generator(device="cuda").manual_seed(1)
    shapes = ((2, 512, 8, 128), (2, 512, 2, 128), (2, 512, 2, 128), (2, 512, 8, 128))
    q, k, v, dout = (make(s, BF16, "bshd", gen) for s in shapes)
    first = fwd(q, k, v, causal=True)
    again = fwd(q, k, v, causal=True)
    assert all(torch.equal(x, y) for x, y in zip(first, again))
    g1 = bwd(dout, q, k, v, *first, causal=True, deterministic=True)[:3]
    g2 = bwd(dout, q, k, v, *first, causal=True, deterministic=True)[:3]
    assert all(torch.equal(x, y) for x, y in zip(g1, g2))


def test_operands_on_another_gpu_than_the_current_one():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    gen = torch.Generator(device="cuda:1").manual_seed(0)
    q, k, v = (torch.randn(s, generator=gen, device="cuda:1").to(BF16) for s in ((1, 128, 4, 128),) * 3)
    out, lse = fwd(q, k, v, causal=True)
    assert out.device == q.device and torch.isfinite(out).all()


def _ops(b=1, sq=64, sk=64, hq=4, hk=2, dqk=128, dv=128, dtype=BF16, device="cuda"):
    shapes = ((b, sq, hq, dqk), (b, sk, hk, dqk), (b, sk, hk, dv))
    return tuple(torch.ones(s, dtype=dtype, device=device) for s in shapes)


def test_refuses_what_is_outside_the_contract():
    q, k, v = _ops()
    wide = torch.ones((1, 64, 4, 256), dtype=BF16, device="cuda")
    refused = {
        "a sink": (_ops(), dict(sink=torch.zeros(4, device="cuda"))),
        "fp32": (_ops(dtype=torch.float32), {}),
        "mixed dtypes": ((q, k, v.half()), {}),
        "hq not a multiple of hk": (_ops(hq=3, hk=2), {}),
        "unequal head dims": (_ops(dqk=128, dv=64), {}),
        "a head dim above 256": (_ops(dqk=264, dv=264), {}),
        "a head dim below 16": (_ops(dqk=8, dv=8), {}),
        "a strided head dim": ((wide[..., ::2], k, v), {}),
        "mixed storage orders": (
            (_ops(b=2)[0].transpose(1, 2).contiguous().transpose(1, 2), *_ops(b=2)[1:]),
            {},
        ),
        "3-D operands": ((q[0], k[0], v[0]), {}),
        "operands on the CPU": (_ops(device="cpu"), {}),
        "batch sizes that differ": ((q, *_ops(b=2)[1:]), {}),
        "a window below -1": (_ops(), dict(window=(-2, -1))),
        "a window that is not a pair": (_ops(), dict(window=5)),
        "causal that is not a bool": (_ops(), dict(causal=1)),
        "a scale that is not a number": (_ops(), dict(softmax_scale="0.1")),
    }
    for what, (operands, options) in refused.items():
        with pytest.raises(ValueError):
            fwd(*operands, **options)
            pytest.fail(f"fwd accepted {what}")
    out, lse = fwd(q, k, v)
    for what, (args, options) in {
        "an lse of another shape": ((out, q, k, v, out, lse[:, :, :-1]), {}),
        "a dout of another shape": ((out[:, :-1], q, k, v, out, lse), {}),
        "deterministic that is not a bool": ((out, q, k, v, out, lse), dict(deterministic=None)),
    }.items():
        with pytest.raises(ValueError):
            bwd(*args, **options)
            pytest.fail(f"bwd accepted {what}")
