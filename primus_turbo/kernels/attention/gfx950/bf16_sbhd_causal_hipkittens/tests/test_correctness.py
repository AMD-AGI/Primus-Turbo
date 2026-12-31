###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx950/bf16_sbhd_causal_hipkittens against a PyTorch reference.

    python -m primus_turbo.kernels test attention/gfx950/bf16_sbhd_causal_hipkittens

Needs one gfx950 GPU and torch; skipped with the reason otherwise. The Cell's library is built with the package; after
an edit, in a checkout: ``python -m primus_turbo.kernels build attention/gfx950/bf16_sbhd_causal_hipkittens``.

The reference is the attention written out in PyTorch (q k^T * scale with each query head reading key head
h // (hq / hk), the bottom-right causal mask with the left window, softmax, P v, logsumexp; the gradients by autograd),
computed per batch entry and per chunk of query rows so that the largest claimed shapes fit. It runs twice: in fp32
(the truth) and with bf16 operands as a bf16 implementation computes it (products and P rounded to bf16, sums in
fp32, out and the gradients returned in bf16). A tensor of the Cell passes when its largest error against the fp32
reference is at most FACTOR times the largest error of the bf16 reference (the criterion of the FlashAttention tests:
no less accurate than the same computation in bf16) plus one bf16 rounding step at the tensor's largest magnitude (a
sum accumulated in another order may round to the neighbouring bf16 value; lse, returned in fp32, gets LSE_FLOOR),
and never less than ABS_FLOOR (with a window of 0 every row sees one key, and dq and dk are exactly zero). Shapes of more than CHECK_ALL_BATCHES_UP_TO batch entries are checked on
their first and last entries (all of them run).
"""

import ctypes
import math

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx950":
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.kernels import _build  # noqa: E402
from primus_turbo.kernels.attention.gfx950.bf16_sbhd_causal_hipkittens.src import (  # noqa: E402
    supports as supports_module,
)

KERNEL = "attention/gfx950/bf16_sbhd_causal_hipkittens"
CELL = kernels.by_id(KERNEL)
fwd = kernels.entry(KERNEL, "fwd")
bwd = kernels.entry(KERNEL, "bwd")
LIBRARY = "libattn_hipkittens.so"

FACTOR = 2.0
LSE_FLOOR = 1e-3
ABS_FLOOR = 1e-4
CHECK_ALL_BATCHES_UP_TO = 8

# (b, sq, sk, hq, hk, d, window_left, softmax_scale or None)
SHAPES = [
    # whole tiles, and ragged lengths around the tiles (32 query rows, 64 / 128 key rows)
    (2, 256, 256, 8, 2, 128, -1, None),
    (2, 1000, 1000, 8, 8, 128, -1, None),
    (2, 1000, 1000, 16, 4, 64, -1, None),
    (1, 777, 1500, 16, 2, 128, -1, None),
    (3, 33, 65, 4, 1, 64, -1, None),
    (2, 1, 1, 2, 1, 64, -1, None),
    (1, 1, 4097, 4, 2, 128, -1, None),
    (4, 31, 31, 2, 2, 128, -1, None),
    (1, 129, 257, 8, 4, 64, -1, None),
    # left windows: the diagonal only, one more key, around the tile sizes, wider than the sequence
    (2, 1024, 1024, 8, 2, 128, 0, None),
    (2, 1024, 1024, 8, 2, 64, 1, None),
    (1, 2048, 2048, 8, 1, 64, 127, None),
    (1, 2048, 2048, 8, 1, 128, 128, None),
    (1, 1000, 3000, 4, 2, 128, 500, None),
    (1, 1024, 1024, 4, 4, 64, 5000, None),
    # heads: MQA with the most query heads, as many kv heads as the claim allows, groups of 12, 5 and 8
    (1, 512, 512, 128, 1, 128, -1, None),
    (1, 512, 512, 128, 128, 64, -1, None),
    (2, 384, 384, 96, 8, 128, -1, None),
    (1, 300, 300, 40, 8, 64, -1, None),
    (2, 1024, 1024, 64, 8, 128, -1, None),
    # another softmax scale
    (2, 512, 512, 8, 2, 128, -1, 0.05),
    (1, 300, 600, 4, 1, 64, 100, 0.2),
    # the ends of the claimed ranges: b 64, s 32768, and a shape whose largest buffers are just below 4 GiB
    (64, 64, 64, 2, 1, 64, -1, None),
    (64, 100, 200, 4, 2, 128, -1, None),
    (1, 32768, 32768, 1, 1, 64, -1, None),
    (1, 32768, 32768, 2, 1, 128, -1, None),
    (1, 30000, 32768, 4, 2, 128, 4096, None),
    (63, 2048, 2048, 128, 128, 128, -1, None),
]


def _sbhd(t):
    """A [b, s, h, d] tensor with the same values, stored in sbhd order."""
    return t.transpose(0, 1).contiguous().transpose(0, 1)


def _inputs(b, sq, sk, hq, hk, d, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return _sbhd(torch.randn(shape, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16))

    return randn(b, sq, hq, d), randn(b, sk, hk, d), randn(b, sk, hk, d), randn(b, sq, hq, d)


def _reference(q, k, v, dout, scale, left, batches, dtype):
    """out [n, sq, hq, d], lse [n, hq, sq], dq, dk, dv of the batch entries ``batches``, all fp32. With
    ``dtype=torch.bfloat16`` the products and P are rounded to bf16 as a bf16 kernel does (sums in fp32)."""
    _, sq, hq, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    group, off = hq // hk, sk - sq
    rows = max(1, min(sq, 2**25 // (hq * sk)))
    results = {name: [] for name in ("out", "lse", "dq", "dk", "dv")}
    for i in batches:
        qb, kb, vb = (
            t[i].float().requires_grad_() for t in (q, k, v)
        )  # fp32 leaves: fp32 sums of the gradients
        outs, lses = [], []
        for r0 in range(0, sq, rows):
            r1 = min(sq, r0 + rows)
            qc = qb[r0:r1].to(dtype)
            kc = kb.to(dtype).repeat_interleave(group, dim=1)
            vc = vb.to(dtype).repeat_interleave(group, dim=1)
            s = torch.einsum("qhd,khd->hqk", qc, kc).float() * scale
            row = torch.arange(r0, r1, device=q.device)[:, None] + off
            col = torch.arange(sk, device=q.device)[None, :]
            allowed = col <= row
            if left >= 0:
                allowed &= col >= row - left
            s = s.masked_fill(~allowed, float("-inf"))
            lse = torch.logsumexp(s, dim=-1)
            p = torch.exp(s - lse[..., None]).to(dtype)
            o = torch.einsum("hqk,khd->qhd", p, vc).float()
            (o * dout[i, r0:r1].float()).sum().backward()
            outs.append(o.detach())
            lses.append(lse.detach())
        results["out"].append(torch.cat(outs))
        results["lse"].append(torch.cat(lses, dim=1))
        results["dq"].append(qb.grad)
        results["dk"].append(kb.grad)
        results["dv"].append(vb.grad)
    return {name: torch.stack(values) for name, values in results.items()}


def _bf16_step(x):
    """The distance between neighbouring bf16 values at the largest magnitude of ``x`` (8 significant bits)."""
    largest = x.abs().max().item()
    return 2.0 ** (math.floor(math.log2(largest)) - 7) if largest > 0 else 0.0


def _check(got, scale, left, q, k, v, dout):
    b, d = q.shape[0], q.shape[-1]
    batches = list(range(b)) if b <= CHECK_ALL_BATCHES_UP_TO else [0, b - 1]
    scale = d**-0.5 if scale is None else scale
    exact = _reference(q, k, v, dout, scale, left, batches, torch.float32)
    rounded = _reference(q, k, v, dout, scale, left, batches, torch.bfloat16)
    for name in ("out", "dq", "dk", "dv"):  # returned in bf16, as the Cell returns them
        rounded[name] = rounded[name].to(torch.bfloat16).float()
    report = {}
    for name, tensor in got.items():
        cell = tensor[batches].float()
        assert torch.isfinite(cell).all(), f"{name} is not finite"
        error = (cell - exact[name]).abs().max().item()
        allowed = FACTOR * (rounded[name] - exact[name]).abs().max().item()
        allowed += LSE_FLOOR if name == "lse" else max(_bf16_step(exact[name]), ABS_FLOOR)
        report[name] = (round(error, 6), round(allowed, 6))
    assert all(error <= allowed for error, allowed in report.values()), report
    return report


def _run(q, k, v, dout, scale=None, left=-1):
    out, lse = fwd(q, k, v, causal=True, softmax_scale=scale, window=(left, 0))
    dq, dk, dv, dsink = bwd(dout, q, k, v, out, lse, causal=True, softmax_scale=scale, window=(left, 0))
    assert dsink is None
    return {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv}


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s[:6])) + f"_w{s[6]}_s{s[7]}")
def test_matches_the_reference(shape):
    b, sq, sk, hq, hk, d, left, scale = shape
    q, k, v, dout = _inputs(b, sq, sk, hq, hk, d)
    got = _run(q, k, v, dout, scale, left)
    out, lse = got["out"], got["lse"]
    assert out.shape == (b, sq, hq, d) and out.transpose(0, 1).is_contiguous() and out.dtype == torch.bfloat16
    assert lse.shape == (b, hq, sq) and lse.dtype == torch.float32
    for name, t in (("dq", q), ("dk", k), ("dv", v)):
        g = got[name]
        assert g.shape == t.shape and g.dtype == torch.bfloat16 and g.transpose(0, 1).is_contiguous(), name
    torch.cuda.synchronize()
    print(shape, _check(got, scale, left, q, k, v, dout))


def test_a_right_bound_of_minus_one_is_causal_too():
    q, k, v, _ = _inputs(2, 300, 400, 4, 2, 128)
    a = fwd(q, k, v, causal=True, window=(-1, -1))
    b = fwd(q, k, v, causal=True, window=(-1, 0))
    c = fwd(q, k, v, causal=True, window=(-7, 0))  # any negative left bound is no window
    for x, y in ((a, b), (a, c)):
        assert torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])


def test_dout_in_another_order_and_lse_with_its_singleton_axis():
    q, k, v, dout = _inputs(2, 300, 300, 8, 2, 64)
    out, lse = fwd(q, k, v, causal=True)
    expected = bwd(dout, q, k, v, out, lse, causal=True)
    dout_bshd = dout.contiguous()  # bshd order at b == 2
    assert not dout_bshd.transpose(0, 1).is_contiguous()
    for got in (
        bwd(dout_bshd, q, k, v, out, lse, causal=True),
        bwd(dout, q, k, v, out, lse.unsqueeze(2), causal=True),
    ):
        for x, y in zip(got[:3], expected[:3]):
            assert torch.equal(x, y)


def test_contiguous_bshd_at_one_batch_entry_is_sbhd():
    q, k, v, dout = (t.contiguous() for t in _inputs(1, 200, 300, 4, 2, 128))
    _check(_run(q, k, v, dout), None, -1, q, k, v, dout)


def test_the_backward_is_deterministic():
    for shape in ((2, 1000, 1000, 16, 2, 128), (1, 777, 1500, 32, 4, 64)):
        q, k, v, dout = _inputs(*shape)
        out, lse = fwd(q, k, v, causal=True)
        first = bwd(dout, q, k, v, out, lse, causal=True)
        again = bwd(dout, q, k, v, out, lse, causal=True)
        assert all(torch.equal(x, y) for x, y in zip(first[:3], again[:3])), shape


def test_enqueues_on_the_current_stream():
    """The work runs on torch's current stream: inputs a side stream is still writing are read only once written."""
    q, k, v, dout = _inputs(2, 2048, 2048, 16, 4, 128)
    expected = _run(q, k, v, dout)
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        late = [torch.full_like(t, float("nan")) for t in (q, k, v, dout)]
        torch.cuda._sleep(200_000_000)  # GPU time on the side stream before the copies below
        for dst, src in zip(late, (q, k, v, dout)):
            dst.copy_(src)
        got = _run(*late)
    side.synchronize()
    assert all(torch.equal(got[name], expected[name]) for name in expected)


def _library(name):
    function = getattr(_build.library(CELL, LIBRARY), name)
    function.restype = ctypes.c_int32
    p, i = ctypes.c_void_p, ctypes.c_int64
    if name == "hk_attn_fwd":
        function.argtypes = [ctypes.POINTER(i)] + [p] * 5 + [i] * 7 + [ctypes.c_double, ctypes.c_int32, p]
    else:
        function.argtypes = [ctypes.POINTER(i)] + [p] * 13 + [i] * 7 + [ctypes.c_double, i, ctypes.c_int32, p]
    function.argtypes += [ctypes.c_char_p, i]
    return function


def _plan(name, sq, sk, b, hq, hk, d, left=-1):
    """(status, plan) of the library's query for a shape."""
    function, plan = _library(name), (ctypes.c_int64 * 3)()
    error = ctypes.create_string_buffer(256)
    if name == "hk_attn_fwd":
        status = function(plan, *([None] * 5), sq, sk, b, hq, hk, d, left, 1.0, 1, None, error, 256)
    else:
        status = function(plan, *([None] * 13), sq, sk, b, hq, hk, d, left, 1.0, 0, 1, None, error, 256)
    return status, tuple(plan)


def test_the_plan_pads_to_the_multiples_supports_assumes():
    for d in (64, 128):
        status, (sq_pad, sk_pad, _) = _plan("hk_attn_bwd", 1, 1, 1, 1, 1, d)
        assert status == 0 and (sq_pad, sk_pad) == (supports_module.Q_ALIGN, supports_module.KV_ALIGN)
        status, (sq_pad, sk_pad, _) = _plan("hk_attn_fwd", 1, 1, 1, 1, 1, d)
        assert (
            status == 0 and supports_module.Q_ALIGN % sq_pad == 0 and supports_module.KV_ALIGN % sk_pad == 0
        )
    # shapes of test_matches_the_reference whose backward splits the dK/dV head group (the workspace path)
    split = [s for s in SHAPES if _plan("hk_attn_bwd", s[1], s[2], s[0], s[3], s[4], s[5], s[6])[1][2] > 1]
    assert split, "no shape above runs the split dK/dV path"
    print("shapes with a split dK/dV:", split)


REQUESTS = [  # (shape, whether the entries take it); the large ones are asked of the library's plan only
    ({"b": 2, "sq": 100, "sk": 200, "hq": 8, "hk": 2, "dqk": 128, "dv": 128}, True),
    ({"b": 2, "sq": 100, "sk": 200, "hq": 8, "hk": 2, "dqk": 64, "dv": 64}, True),
    ({"b": 2, "sq": 200, "sk": 100, "hq": 8, "hk": 2, "dqk": 128, "dv": 128}, False),  # sq > sk
    (
        {"b": 2, "sq": 100, "sk": 200, "hq": 6, "hk": 4, "dqk": 128, "dv": 128},
        False,
    ),  # hq not a multiple of hk
    ({"b": 2, "sq": 100, "sk": 200, "hq": 8, "hk": 2, "dqk": 96, "dv": 96}, False),  # head dim
    ({"b": 63, "sq": 2048, "sk": 2048, "hq": 128, "hk": 128, "dqk": 128, "dv": 128}, True),  # below 4 GiB
    ({"b": 64, "sq": 2048, "sk": 2048, "hq": 128, "hk": 128, "dqk": 128, "dv": 128}, False),  # q of 4 GiB
    ({"b": 63, "sq": 2017, "sk": 2048, "hq": 128, "hk": 128, "dqk": 128, "dv": 128}, True),  # q pads to 2048
    ({"b": 4, "sq": 1, "sk": 32641, "hq": 128, "hk": 128, "dqk": 128, "dv": 128}, False),  # k pads to 4 GiB
    ({"b": 4, "sq": 1, "sk": 32640, "hq": 128, "hk": 128, "dqk": 128, "dv": 128}, True),
]


def test_supports_agrees_with_the_entries():
    """``supports`` (with the declared shapes) takes what the library's plan takes, and the small ones run.
    (``kernels.accepts`` cannot ask it: it refuses every request of a Cell that declares no layout.)"""
    for shape, taken in REQUESTS:
        request = kernels.request(CELL, shape)
        assert (CELL.covers(shape) and supports_module.supports(request)) == taken, shape
        args = [shape[f] for f in ("sq", "sk", "b", "hq", "hk", "dqk")]
        for name in ("hk_attn_fwd", "hk_attn_bwd"):
            status = _plan(name, *args)[0]
            assert status == (0 if taken else 2), (name, shape, status)
        if taken and shape["b"] * shape["sk"] * shape["hk"] <= 1 << 20:  # small enough to run
            b, sq, sk, hq, hk, d = (shape[f] for f in ("b", "sq", "sk", "hq", "hk", "dqk"))
            _run(*_inputs(b, sq, sk, hq, hk, d))
    assert not supports_module.supports({**kernels.request(CELL, REQUESTS[0][0]), "precision": "fp16"})


def test_refuses_what_is_outside_the_contract():
    q, k, v, dout = _inputs(2, 64, 128, 4, 2, 128)
    out, lse = fwd(q, k, v, causal=True)
    wide = _inputs(2, 64, 128, 4, 2, 256)
    refused_options = {
        "non-causal": {"causal": False},
        "causal given as 1": {"causal": 1},
        "a window to the right": {"causal": True, "window": (-1, 4)},
        "a window that is not a pair": {"causal": True, "window": 5},
        "a sink": {"causal": True, "sink": torch.zeros(4, device="cuda")},
        "a NaN scale": {"causal": True, "softmax_scale": float("nan")},
        "a scale that is a bool": {"causal": True, "softmax_scale": True},
    }
    for what, options in refused_options.items():
        with pytest.raises(ValueError):
            fwd(q, k, v, **options)
            pytest.fail(f"fwd accepted {what}")
        with pytest.raises(ValueError):
            bwd(dout, q, k, v, out, lse, **options)
            pytest.fail(f"bwd accepted {what}")
    fp16 = [t.half() for t in (q, k, v)]
    refused_operands = {
        "fp16": fp16,
        "mixed dtypes": (q, fp16[1], v),
        "head dim 256": wide[:3],
        "a narrower v": (q, k, v[..., :64]),
        "hq not a multiple of hk": (q[:, :, :3], k, v),
        "sq above sk": (q, k[:, :32], v[:, :32]),
        "bshd storage at b == 2": (q.contiguous(), k.contiguous(), v.contiguous()),
        "a strided head dim": (q[..., ::2], k[..., ::2], v[..., ::2]),
        "tensors on the CPU": [t.cpu() for t in (q, k, v)],
        "3-D tensors": (q[0], k[0], v[0]),
    }
    for what, operands in refused_operands.items():
        with pytest.raises(ValueError):
            fwd(*operands, causal=True)
            pytest.fail(f"fwd accepted {what}")
    refused_backward = {
        "lse of another shape": (dout, q, k, v, out, lse[:, :, :-1]),
        "lse in bf16": (dout, q, k, v, out, lse.bfloat16()),
        "an out of another shape": (dout, q, k, v, out[:, :-1], lse),
        "out in bshd storage": (dout, q, k, v, out.contiguous(), lse),
        "dout in fp32": (dout.float(), q, k, v, out, lse),
        "dout of another shape": (dout[:, :-1], q, k, v, out, lse),
    }
    for what, arguments in refused_backward.items():
        with pytest.raises(ValueError):
            bwd(*arguments, causal=True)
            pytest.fail(f"bwd accepted {what}")


def test_the_library_reports_a_status_and_a_message():
    function = _library("hk_attn_fwd")
    q, k, v, _ = _inputs(1, 64, 128, 2, 1, 64)
    out = torch.full((64, 1, 2, 64), 7.0, dtype=torch.bfloat16, device="cuda")
    lse = torch.full((1, 2, 1, 64), 7.0, dtype=torch.float32, device="cuda")
    qs, ks, vs = (t.transpose(0, 1) for t in (q, k, v))
    pointers = [qs.data_ptr(), ks.data_ptr(), vs.data_ptr(), out.data_ptr(), lse.data_ptr()]
    stream = torch.cuda.current_stream().cuda_stream
    error = ctypes.create_string_buffer(256)
    cases = {
        "a null output": ([*pointers[:3], None, pointers[4]], (64, 128, 1, 2, 1, 64, -1), 1),
        "head dim 96": (pointers, (64, 128, 1, 2, 1, 96, -1), 2),
        "sq above sk": (pointers, (129, 128, 1, 2, 1, 64, -1), 2),
        "a window below -1": (pointers, (64, 128, 1, 2, 1, 64, -2), 2),
        "no kv head": (pointers, (64, 128, 1, 2, 0, 64, -1), 2),
    }
    for what, (ptrs, shape, expected) in cases.items():
        error.value = b""
        assert function(None, *ptrs, *shape, 0.125, 0, stream, error, 256) == expected, what
        assert error.value, what
    backward = _library("hk_attn_bwd")
    n_split = _plan("hk_attn_bwd", 64, 128, 1, 2, 1, 64)[1][2]
    dummies = [out.data_ptr()] * 13  # never dereferenced: the calls are refused first
    nulls = [None] * 13
    assert backward(None, *nulls, 64, 128, 1, 2, 1, 64, -1, 0.125, n_split, 0, stream, error, 256) == 1
    assert backward(None, *dummies, 64, 128, 1, 2, 1, 64, -1, 0.125, n_split + 1, 0, stream, error, 256) == 1
    torch.cuda.synchronize()
    assert (out == 7.0).all() and (lse == 7.0).all()


def test_the_default_scale_is_one_over_the_square_root_of_the_head_dim():
    q, k, v, _ = _inputs(1, 128, 256, 4, 2, 64)
    a = fwd(q, k, v, causal=True)
    b = fwd(q, k, v, causal=True, softmax_scale=0.125)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_operands_at_any_offset_of_an_allocation():
    """Tensors stored in sbhd order whose first element is not 16-byte aligned give the same results."""
    q, k, v, dout = _inputs(2, 200, 300, 8, 2, 128)
    expected = _run(q, k, v, dout)

    def shifted(t, by):
        s = t.transpose(0, 1)  # [s, b, h, d], contiguous
        flat = torch.full((s.numel() + by,), float("nan"), dtype=t.dtype, device=t.device)
        flat[by:] = s.reshape(-1)
        return flat[by:].view(s.shape).transpose(0, 1)

    for by in ((1, 0, 0, 0), (0, 3, 0, 0), (0, 0, 5, 0), (0, 0, 0, 7), (1, 3, 5, 7)):
        operands = [shifted(t, n) for t, n in zip((q, k, v, dout), by)]
        assert [t.data_ptr() % 16 for t in operands] == [2 * n for n in by]
        got = _run(*operands)
        assert all(torch.equal(got[name], expected[name]) for name in expected), by
