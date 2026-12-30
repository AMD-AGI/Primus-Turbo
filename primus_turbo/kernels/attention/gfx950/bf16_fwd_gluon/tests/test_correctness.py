###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx950/bf16_fwd_gluon against an fp32 PyTorch reference.

    python -m primus_turbo.kernels test attention/gfx950/bf16_fwd_gluon

The reference is plain PyTorch math in fp32 (scores, mask, softmax, P V, logsumexp), sharing no code with the kernel.
Tolerance: the error of the Cell's out against the fp32 reference may be at most twice the error of the same math done
by PyTorch in the input dtype (matmuls in bf16 / fp16, probabilities rounded to the input dtype before P V, as the
kernel does), plus 1e-3; lse, which the kernel keeps in fp32, within 1e-3 of the reference (relative above 1). Every
new shape compiles and autotunes the kernel (5 to 30 s), so the shapes cover the claim (range bounds, tile edges,
every option and code path) rather than many sizes. Needs one gfx950 GPU and a Triton with Gluon CDNA4; skipped with
the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)
try:
    import triton.experimental.gluon.language.amd.cdna4  # noqa: F401
except ImportError:
    pytest.skip("the installed Triton has no Gluon CDNA4 support", allow_module_level=True)

from primus_turbo.kernels import entry  # noqa: E402

fwd = entry("attention/gfx950/bf16_fwd_gluon")
BF16, FP16 = torch.bfloat16, torch.float16


def reference(q, k, v, causal, scale, dtype=torch.float32):
    """(out [b, sq, hq, dv], lse [b, hq, sq]) with the math in ``dtype``: fp32 is the reference, the input dtype the
    error baseline. Bottom-right-aligned causal mask; the key/value head of query head h is h // (hq / hk)."""
    qf, kf, vf = (t.to(dtype).transpose(1, 2) for t in (q, k, v))
    group = qf.shape[1] // kf.shape[1]
    kf, vf = kf.repeat_interleave(group, 1), vf.repeat_interleave(group, 1)
    s = (qf @ kf.transpose(-1, -2)).float() * scale
    sq, sk = s.shape[-2:]
    if causal:
        i = torch.arange(sq, device=s.device)[:, None]
        j = torch.arange(sk, device=s.device)[None, :]
        s = s.masked_fill(j > i + (sk - sq), float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.softmax(s, -1).to(dtype)
    return (p @ vf).transpose(1, 2), lse


def reference_by_head(q, k, v, causal, scale, dtype=torch.float32):
    """``reference`` one query head at a time (long sequences)."""
    b, sq, hq, _ = q.shape
    group, dv = hq // k.shape[2], v.shape[3]
    out = torch.empty((b, sq, hq, dv), device=q.device, dtype=torch.float32 if dtype == torch.float32 else dtype)
    lse = torch.empty((b, hq, sq), device=q.device)
    for h in range(hq):
        kv = slice(h // group, h // group + 1)
        out[:, :, h : h + 1], lse[:, h : h + 1] = reference(
            q[:, :, h : h + 1], k[:, :, kv], v[:, :, kv], causal, scale, dtype
        )
    return out, lse


def operands(b, sq, sk, hq, hk, dqk, dv, dtype=BF16, storage="bshd", seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def make(s, h, d):
        if storage == "bshd":
            return torch.randn(b, s, h, d, device="cuda", dtype=dtype, generator=gen)
        return torch.randn(b, h, s, d, device="cuda", dtype=dtype, generator=gen).transpose(1, 2)

    return make(sq, hq, dqk), make(sk, hk, dqk), make(sk, hk, dv)


def assert_matches(q, k, v, causal=False, softmax_scale=None, storage="bshd"):
    b, sq, hq, dqk = q.shape
    dv = v.shape[-1]
    scale = dqk**-0.5 if softmax_scale is None else softmax_scale
    # the first call compiles, the second records a launch plan, the third replays it
    results = [fwd(q, k, v, causal=causal, softmax_scale=softmax_scale) for _ in range(3)]
    out, lse = results[0]
    assert out.shape == (b, sq, hq, dv) and out.dtype == q.dtype
    assert lse.shape == (b, hq, sq) and lse.dtype == torch.float32 and lse.is_contiguous()
    assert out.is_contiguous() if storage == "bshd" else out.transpose(1, 2).is_contiguous(), out.stride()
    for again, lse_again in results[1:]:
        assert torch.equal(again, out) and torch.equal(lse_again, lse)
    ref = reference_by_head if b * hq * sq * k.shape[1] > 2**30 else reference
    ref_out, ref_lse = ref(q, k, v, causal, scale)
    low_out, _ = ref(q, k, v, causal, scale, q.dtype)
    err = (out.float() - ref_out).abs().max().item()
    baseline = (low_out.float() - ref_out).abs().max().item()
    assert err <= 2 * baseline + 1e-3, (err, baseline)
    lse_err = (lse - ref_lse).abs().max().item()
    assert lse_err <= 1e-3 * max(1.0, ref_lse.abs().max().item()), lse_err


HEAD_DIMS = [(1, 1), (8, 8), (40, 40), (64, 64), (80, 80), (96, 96), (128, 128), (160, 160), (192, 192), (256, 256),
             (192, 128), (128, 64), (256, 128), (96, 64), (128, 1)]  # fmt: skip


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("dims", HEAD_DIMS, ids=lambda d: f"dqk{d[0]}_dv{d[1]}")
def test_head_dims(dims, causal):
    """Every head-dim bucket of the kernel (padded to a power of two >= 16), masked and whole, dv < dqk natively (QK
    192 / V 128) and zero-padded (dqk a power of two); sequence lengths no tile multiple, sk > sq under causal."""
    dqk, dv = dims
    assert_matches(*operands(2, 300, 517 if causal else 300, 4, 2, dqk, dv), causal=causal)


SEQUENCES = [(1, 1), (1, 7), (7, 1), (127, 129), (255, 257), (1023, 1025), (513, 4097), (1, 16384), (16384, 16384)]


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("seqs", SEQUENCES, ids=lambda s: f"sq{s[0]}_sk{s[1]}")
def test_sequence_lengths(seqs, causal):
    """The bounds of sq and sk (1 and 16384), lengths one off the tiles (64, 128, 256), sq < sk under causal."""
    sq, sk = seqs
    if causal and sq > sk:
        pytest.skip("causal needs sq <= sk (refused, see test_refuses)")
    assert_matches(*operands(1, sq, sk, 2, 1, 128, 128), causal=causal)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize(
    "heads", [(1, 128, 128), (1, 128, 1), (1, 1, 1), (64, 2, 2), (3, 12, 4), (1, 6, 3)], ids=lambda h: "b%d_hq%d_hk%d" % h
)
def test_batch_and_heads(heads, causal):
    """The bounds of b (64), hq and hk (1 and 128), MHA, GQA and MQA, groups that are no power of two."""
    b, hq, hk = heads
    assert_matches(*operands(b, 256, 256, hq, hk, 128, 128), causal=causal)


@pytest.mark.parametrize("storage", ["bshd", "bhsd"])
@pytest.mark.parametrize("dtype", [BF16, FP16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_dtypes_and_storage(dtype, storage, causal):
    """bf16 and fp16, bshd and bhsd storage (out in the storage of q), on the specialized D128 schedules (sq == sk, a
    multiple of 256) and on QK 192 / V 128 with sq < sk."""
    assert_matches(*operands(2, 1024, 1024, 8, 2, 128, 128, dtype, storage), causal=causal, storage=storage)
    assert_matches(*operands(2, 384, 640, 4, 4, 192, 128, dtype, storage), causal=causal, storage=storage)


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("s", [128, 256, 384, 512])
def test_short_causal_classes(s, dtype):
    """The short-causal kernel (causal, D 128, sq == sk <= 512 and a multiple of 128)."""
    assert_matches(*operands(2, s, s, 8, 8, 128, 128, dtype), causal=True)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("scale", [0.3, -0.05, 1.0])
def test_softmax_scale(scale, causal):
    """A scale other than the default, negative too."""
    assert_matches(*operands(1, 512, 512, 4, 2, 64, 64), causal=causal, softmax_scale=scale)


@pytest.mark.parametrize("dims", [(128, 128), (192, 128), (64, 64)], ids=lambda d: f"dqk{d[0]}_dv{d[1]}")
def test_operands_not_on_16_bytes(dims):
    """Contiguous operands that start 2 bytes into their allocation (main fails to compile for k or v, and for q at
    head dim 128): copied to aligned memory first."""
    dqk, dv = dims
    q, k, v = operands(2, 1024, 1024, 4, 4 if dqk == 192 else 2, dqk, dv)

    def shifted(t):
        flat = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
        flat[1:] = t.reshape(-1)
        return flat[1:].view(t.shape)

    for which in ("q", "k", "v"):
        args = [shifted(t) if name == which else t for name, t in zip("qkv", (q, k, v))]
        assert args["qkv".index(which)].data_ptr() % 16
        assert_matches(*args, causal=True)


def test_runs_on_the_current_stream():
    """The launch goes to torch's current stream: a side stream's result is complete after that stream syncs."""
    q, k, v = operands(2, 1024, 1024, 8, 2, 128, 128)
    want, _ = fwd(q, k, v, causal=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            got, _ = fwd(q, k, v, causal=True)
    stream.synchronize()
    assert torch.equal(got, want)


def test_refuses_what_is_outside_the_contract():
    q, k, v = operands(1, 128, 128, 4, 2, 64, 64)
    bad = {
        "a sink": dict(args=(q, k, v), kw=dict(sink=torch.zeros(4, device="cuda"))),
        "a left window": dict(args=(q, k, v), kw=dict(window=(16, -1))),
        "a right window": dict(args=(q, k, v), kw=dict(window=(-1, 0))),
        "a NaN scale": dict(args=(q, k, v), kw=dict(softmax_scale=float("nan"))),
        "a bool scale": dict(args=(q, k, v), kw=dict(softmax_scale=True)),
        "causal with sq > sk": dict(args=operands(1, 129, 128, 4, 2, 64, 64), kw=dict(causal=True)),
        "hq not a multiple of hk": dict(args=operands(1, 128, 128, 6, 4, 64, 64), kw={}),
        "dv > dqk": dict(args=operands(1, 128, 128, 4, 2, 64, 128), kw={}),
        "dqk > 256": dict(args=operands(1, 128, 128, 2, 2, 288, 288), kw={}),
        "fp32": dict(args=operands(1, 128, 128, 4, 2, 64, 64, torch.float32), kw={}),
        "mixed dtypes": dict(args=(q, k.half(), v), kw={}),
        "operands on the CPU": dict(args=tuple(t.cpu() for t in (q, k, v)), kw={}),
        "3-D operands": dict(args=(q[0], k[0], v[0]), kw={}),
        "batches that differ": dict(args=(q, *operands(2, 128, 128, 4, 2, 64, 64)[1:]), kw={}),
        "k and v of other lengths": dict(args=(q, k, v[:, :64]), kw={}),
        "a strided q": dict(args=(q[:, ::2], k[:, ::2], v[:, ::2]), kw={}),
        "a sliced head dim": dict(args=(q[..., :32], k[..., :32], v[..., :32]), kw={}),
        "mixed storage orders": dict(
            args=(q, *operands(1, 128, 128, 4, 2, 64, 64, storage="bhsd")[1:]), kw={}
        ),
        "a non-bool causal": dict(args=(q, k, v), kw=dict(causal=1)),
    }
    for what, call in bad.items():
        with pytest.raises(ValueError):
            fwd(*call["args"], **call["kw"])
            pytest.fail(f"accepted {what}")
