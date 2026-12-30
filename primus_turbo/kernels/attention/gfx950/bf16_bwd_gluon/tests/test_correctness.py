###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx950/bf16_bwd_gluon against fp32 PyTorch autograd.

    python -m primus_turbo.kernels test attention/gfx950/bf16_bwd_gluon

The reference is plain PyTorch math in fp32 (scores, mask, softmax, P V) differentiated by autograd; out and lse are
taken from it, so the backward is tested on its own (and once with the out and lse of the Gluon forward Cell, which
main pairs it with). Tolerance for dK and dV (kept in fp32 registers): the max error against the fp32 reference may be
at most twice the error of the same autograd done by PyTorch in the input dtype, plus 1e-3 of the largest reference
gradient. dQ is summed across key tiles in a bf16 scratch with 16-bit atomics (for fp16 inputs too), which the kernel
documents as about 49 dB SNR at s = 1024 and 3 dB less per doubling of s: its relative (norm) error may be three
times that. dQ is not bitwise repeatable, so only dK and dV are compared bitwise between calls. Every new shape compiles the kernels; the shapes
cover the claim (range bounds, both head-dim pairs, query-group splits including uneven ones, storage orders, strides,
alignment) rather than many sizes. Head dims (128, 128) are refused (not validated: their kernel needs a Triton with
per-kernel llvm_cl_opts). Needs one gfx950 GPU and a Triton with Gluon CDNA4 and per-kernel llvm_fn_attrs; skipped
with the reason otherwise.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)
try:
    import triton.experimental.gluon.language.amd.cdna4  # noqa: F401
    from triton.backends.amd.compiler import HIPOptions
except ImportError:
    pytest.skip("the installed Triton has no Gluon CDNA4 support", allow_module_level=True)
if "llvm_fn_attrs" not in HIPOptions.__dataclass_fields__:
    pytest.skip("the installed Triton has no per-kernel llvm_fn_attrs", allow_module_level=True)

from primus_turbo.kernels import entry  # noqa: E402

bwd = entry("attention/gfx950/bf16_bwd_gluon")
BF16, FP16 = torch.bfloat16, torch.float16


def attention(q, k, v, causal, scale):
    """(out [b, sq, hq, dv], lse [b, hq, sq]) with the matmuls in q's dtype; the key/value head of query head h is
    h // (hq / hk); bottom-right-aligned causal mask."""
    qf, kf, vf = (t.transpose(1, 2) for t in (q, k, v))
    group = qf.shape[1] // kf.shape[1]
    kf, vf = kf.repeat_interleave(group, 1), vf.repeat_interleave(group, 1)
    s = (qf @ kf.transpose(-1, -2)).float() * scale
    sq, sk = s.shape[-2:]
    if causal:
        i = torch.arange(sq, device=s.device)[:, None]
        j = torch.arange(sk, device=s.device)[None, :]
        s = s.masked_fill(j > i + (sk - sq), float("-inf"))
    lse = torch.logsumexp(s, -1)
    return (torch.softmax(s, -1).to(q.dtype) @ vf).transpose(1, 2), lse


def autograd(q, k, v, dout, causal, scale, dtype):
    """(out, lse, dq, dk, dv) of ``attention`` with the math in ``dtype``, one key/value head group at a time."""
    b, s, hq, _ = q.shape
    hk = k.shape[2]
    group = hq // hk
    out = torch.empty((b, s, hq, v.shape[3]), device=q.device, dtype=dtype)
    lse = torch.empty((b, hq, s), device=q.device)
    grads = [torch.empty(t.shape, device=q.device, dtype=dtype) for t in (q, k, v)]
    for j in range(hk):
        heads, kv = slice(j * group, (j + 1) * group), slice(j, j + 1)
        qq, kk, vv = (t.detach().to(dtype).requires_grad_() for t in (q[:, :, heads], k[:, :, kv], v[:, :, kv]))
        o, l = attention(qq, kk, vv, causal, scale)
        o.backward(dout[:, :, heads].to(dtype))
        out[:, :, heads], lse[:, heads] = o.detach(), l.detach()
        grads[0][:, :, heads], grads[1][:, :, kv], grads[2][:, :, kv] = qq.grad, kk.grad, vv.grad
    return (out, lse, *grads)


def make(shape, dtype, storage="bshd", gen=None):
    b, s, h, d = shape
    if storage == "bhsd":
        return torch.randn(b, h, s, d, device="cuda", dtype=dtype, generator=gen).transpose(1, 2)
    if storage == "misaligned":  # contiguous, starting one element (2 bytes) into its allocation
        flat = torch.randn(b * s * h * d + 1, device="cuda", dtype=dtype, generator=gen)
        return flat[1:].view(shape)
    return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)


def operands(b, s, hq, hk, dqk, dv, dtype=BF16, storage="bshd", seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if storage == "packed":  # q, k and v as views of one buffer, as a fused QKV projection leaves them
        if dqk == dv:
            qkv = torch.randn(b, s, hq + 2 * hk, dqk, device="cuda", dtype=dtype, generator=gen)
            q, k, v = qkv[:, :, :hq], qkv[:, :, hq : hq + hk], qkv[:, :, hq + hk :]
        else:
            qk = torch.randn(b, s, hq + hk, dqk, device="cuda", dtype=dtype, generator=gen)
            q, k, v = qk[:, :, :hq], qk[:, :, hq:], make((b, s, hk, dv), dtype, gen=gen)
        dout = make((b, s, hq, dv), dtype, gen=gen)
    else:
        q, k, v, dout = (
            make(shape, dtype, storage, gen) for shape in ((b, s, hq, dqk), (b, s, hk, dqk), (b, s, hk, dv), (b, s, hq, dv))
        )
    return q, k, v, dout


def dq_tolerance(s):
    """Three times the relative error of dQ's documented SNR (49 dB at s = 1024, 3 dB less per doubling)."""
    return 3 * 10 ** (-(49 - 3 * math.log2(s / 1024)) / 20)


def dense_strides(like):
    """The strides a gradient has: those of the operand where it is dense, else dense ones in the same order of
    dimensions (what torch.empty_like gives)."""
    return torch.empty_like(like).stride()


def assert_matches(q, k, v, dout, causal, out=None, lse=None):
    scale = q.shape[-1] ** -0.5
    ref = autograd(q, k, v, dout, causal, scale, torch.float32)
    low = autograd(q, k, v, dout, causal, scale, q.dtype)
    if out is None:
        out, lse = ref[0].to(q.dtype), ref[1]
    results = [bwd(dout, q, k, v, out, lse, causal=causal) for _ in range(3)]  # compile, record a plan, replay it
    for name, i, like in (("dq", 0, q), ("dk", 1, k), ("dv", 2, v)):
        got = results[0][i]
        assert got.shape == like.shape and got.dtype == like.dtype and got.stride() == dense_strides(like), name
        want, base = ref[2 + i], low[2 + i]
        if name == "dq":
            rel = ((got.float() - want).norm() / want.norm()).item()
            assert rel <= dq_tolerance(q.shape[1]), (name, rel, dq_tolerance(q.shape[1]))
            continue
        err = (got.float() - want).abs().max().item()
        baseline = (base.float() - want).abs().max().item()
        assert err <= 2 * baseline + 1e-3 * want.abs().max().item(), (name, err, baseline)
    assert all(r[3] is None for r in results)
    for again in results[1:]:  # dK and dV are bitwise repeatable, dQ is not (16-bit atomics)
        assert torch.equal(again[1], results[0][1]) and torch.equal(again[2], results[0][2])


# (b, s, hq, hk, dqk, dv)
SHAPES = [
    (2, 256, 8, 8, 192, 128),  # the smallest sequence
    (2, 1024, 8, 8, 192, 128),  # QK 192 / V 128
    (1, 2048, 16, 16, 192, 128),  # DeepSeek-V3 heads at tensor parallel 8
    (1, 4096, 4, 4, 192, 128),
    (1, 256, 128, 128, 192, 128),  # the most heads
    (1, 512, 1, 1, 192, 128),  # one head
    (16, 256, 4, 4, 192, 128),  # the largest batch
    (1, 16384, 1, 1, 192, 128),  # the longest sequence
]


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "b%d_s%d_hq%d_hk%d_d%d_%d" % s)
def test_matches_the_reference(shape, causal):
    assert_matches(*operands(*shape), causal)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("storage", ["bhsd", "packed", "misaligned"])
@pytest.mark.parametrize("dims", [(192, 128)], ids=["d192_128"])
def test_strides_and_alignment(dims, storage, causal):
    """bhsd storage and views of a packed QKV buffer are read in place; operands that are not 16-byte aligned are
    copied to aligned memory first. The gradients have the strides of q, k and v where those are dense, else dense
    strides in the same order of dimensions."""
    dqk, dv = dims
    hq, hk = (8, 2) if dqk == 128 else (4, 4)
    assert_matches(*operands(2, 1024, hq, hk, dqk, dv, storage=storage), causal)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("dims", [(192, 128)], ids=["d192_128"])
def test_fp16(dims, causal):
    dqk, dv = dims
    assert_matches(*operands(2, 1024, 8, 8 if dqk == 192 else 2, dqk, dv, dtype=FP16), causal)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("dims", [(192, 128)], ids=["d192_128"])
def test_after_the_gluon_forward(dims, causal):
    """With the out and lse of attention/gfx950/bf16_fwd_gluon, the forward main pairs it with."""
    dqk, dv = dims
    try:
        fwd = entry("attention/gfx950/bf16_fwd_gluon")
    except Exception as exc:  # noqa: BLE001 - that Cell is only a partner of this test
        pytest.skip(f"attention/gfx950/bf16_fwd_gluon is not available: {exc}")
    q, k, v, dout = operands(2, 1024, 8, 8 if dqk == 192 else 2, dqk, dv)
    out, lse = fwd(q, k, v, causal=causal)
    assert_matches(q, k, v, dout, causal, out, lse)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("dims", [(192, 128)], ids=["d192_128"])
def test_lse_at_any_strides(dims, causal):
    """lse as the [b, hq, s] view of a [b, s, hq] tensor, as FlyDSL's forward hands it over in main."""
    dqk, dv = dims
    q, k, v, dout = operands(2, 512, 8, 8 if dqk == 192 else 2, dqk, dv)
    out, lse = autograd(q, k, v, dout, causal, dqk**-0.5, torch.float32)[:2]
    lse = lse.transpose(1, 2).contiguous().transpose(1, 2)
    assert not lse.is_contiguous()
    assert_matches(q, k, v, dout, causal, out.to(q.dtype), lse)


@pytest.mark.parametrize("dims", [(192, 128)], ids=["d192_128"])
def test_runs_on_the_current_stream(dims):
    dqk, dv = dims
    q, k, v, dout = operands(2, 1024, 8, 2 if dqk == 128 else 8, dqk, dv)
    out, lse = autograd(q, k, v, dout, True, dqk**-0.5, torch.float32)[:2]
    out = out.to(q.dtype)
    want = bwd(dout, q, k, v, out, lse, causal=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            got = bwd(dout, q, k, v, out, lse, causal=True)
    stream.synchronize()
    assert torch.equal(got[1], want[1]) and torch.equal(got[2], want[2])
    assert (got[0].float() - want[0].float()).abs().max().item() <= 1e-2 * want[0].float().abs().max().item()


def test_refuses_what_is_outside_the_contract():
    def call(b=1, s=256, hq=4, hk=4, dqk=192, dv=128, sk=None, dtype=BF16):
        q, k, v, dout = operands(b, s, hq, hk, dqk, dv, dtype)
        if sk is not None:
            k, v = operands(b, sk, hq, hk, dqk, dv, dtype)[1:3]
        out = torch.zeros_like(dout)
        lse = torch.zeros((b, hq, s), device="cuda")
        return [dout, q, k, v, out, lse]

    good = call()
    bad = {
        "a sink": (good, dict(sink=torch.zeros(4, device="cuda"))),
        "a window": (good, dict(window=(64, 0))),
        "another scale": (good, dict(softmax_scale=0.1)),
        "a NaN scale": (good, dict(softmax_scale=float("nan"))),
        "head dims 128 / 128 (not validated)": (call(hq=4, hk=2, dqk=128, dv=128), {}),
        "head dims 128 / 128, MHA": (call(dqk=128, dv=128), {}),
        "head dim 64": (call(dqk=64, dv=64), {}),
        "head dims 128 / 64": (call(dqk=128, dv=64), {}),
        "head dims 192 / 192": (call(dqk=192, dv=192), {}),
        "QK 192 with GQA": (call(hq=4, hk=2, dqk=192, dv=128), {}),
        "sq != sk": (call(s=256, sk=512), {}),
        "a sequence not a multiple of 256": (call(s=384), {}),
        "hq not a multiple of hk": (call(hq=6, hk=4), {}),
        "fp32": (call(dtype=torch.float32), {}),
        "an fp16 lse": ([*good[:5], good[5].half()], {}),
        "an lse of another shape": ([*good[:5], good[5][:, :, :128]], {}),
        "mixed dtypes": ([good[0].half(), *good[1:]], {}),
        "operands on the CPU": ([t.cpu() for t in good], {}),
        "a 3-D q": ([good[0], good[1][0], *good[2:]], {}),
        "a sliced head dim": ([good[0], good[1][..., :128], good[2][..., :128], *good[3:]], {}),
        "a non-bool causal": (good, dict(causal=1)),
    }
    for what, (args, kw) in bad.items():
        with pytest.raises(ValueError):
            bwd(*args, **kw)
            pytest.fail(f"accepted {what}")
