###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx950/bf16_sbhd_causal_flydsl against an fp32 reference written out below.

    python -m primus_turbo.kernels test attention/gfx950/bf16_sbhd_causal_flydsl

Needs one gfx950 GPU, torch, triton and flydsl; skipped with the reason otherwise (the test on operands of
another GPU needs two).
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.attention.gfx950.bf16_sbhd_causal_flydsl.src.entry import (  # noqa: E402
    bwd,
    fwd,
)
from primus_turbo.kernels.attention.gfx950.bf16_sbhd_causal_flydsl.src.supports import (  # noqa: E402
    supports,
)

KERNEL_ID = "attention/gfx950/bf16_sbhd_causal_flydsl"


# -- reference -------------------------------------------------------------------------------------
def reference(q, k, v, dout, window_left=-1, sink=None):
    """Attention in fp32 from [B, S, H, D] tensors, forward and backward written out by hand, a few heads at a
    time: out, lse [B, Hq, Sq] and dq, dk, dv (and dsink with a sink). Bottom-right causal: query i sees keys
    i + Sk - Sq - W <= j <= i + Sk - Sq. Shares no code with the kernels."""
    B, Sq, Hq, D = q.shape
    _, Sk, Hk, _ = k.shape
    G, scale, dev = Hq // Hk, D**-0.5, q.device
    i = torch.arange(Sq, device=dev)[:, None] + (Sk - Sq)
    j = torch.arange(Sk, device=dev)[None, :]
    allowed = (j <= i) & ((j >= i - window_left) if window_left >= 0 else True)
    f32 = dict(device=dev, dtype=torch.float32)
    out, lse = torch.empty(B, Sq, Hq, D, **f32), torch.empty(B, Hq, Sq, **f32)
    dq, dk, dv = (
        torch.zeros(B, Sq, Hq, D, **f32),
        torch.zeros(B, Sk, Hk, D, **f32),
        torch.zeros(B, Sk, Hk, D, **f32),
    )
    dsink, dsink_scale = torch.zeros(Hq, **f32), torch.zeros(Hq, **f32)
    chunk = max(1, min(Hq, (1 << 28) // (Sq * Sk)))
    for b in range(B):
        for h0 in range(0, Hq, chunk):
            hs = list(range(h0, min(Hq, h0 + chunk)))
            kv_heads = [h // G for h in hs]
            qh = q[b, :, hs].float().transpose(0, 1)
            kh = k[b, :, kv_heads].float().transpose(0, 1)
            vh = v[b, :, kv_heads].float().transpose(0, 1)
            s = (qh @ kh.transpose(-1, -2) * scale).masked_fill(~allowed, float("-inf"))
            m = s.amax(-1, keepdim=True)
            den = torch.exp(s - m).sum(-1, keepdim=True)
            if sink is not None:
                sk_ = sink[hs].float().view(-1, 1, 1)
                m_new = torch.maximum(m, sk_)
                den = den * torch.exp(m - m_new) + torch.exp(sk_ - m_new)
                m = m_new
            row_lse = m + torch.log(den)
            p = torch.exp(s - row_lse)
            o = p @ vh
            out[b, :, hs], lse[b, hs] = o.transpose(0, 1), row_lse.squeeze(-1)
            doh = dout[b, :, hs].float().transpose(0, 1)
            delta = (doh * o).sum(-1, keepdim=True)
            ds = p * (doh @ vh.transpose(-1, -2) - delta)
            dq[b, :, hs] = (ds @ kh * scale).transpose(0, 1)
            dkh = (ds.transpose(-1, -2) @ qh * scale).transpose(0, 1)
            dvh = (p.transpose(-1, -2) @ doh).transpose(0, 1)
            for n, h in enumerate(hs):
                dk[b, :, h // G] += dkh[:, n]
                dv[b, :, h // G] += dvh[:, n]
            if sink is not None:
                terms = torch.exp(sink[hs].float().view(-1, 1, 1) - row_lse) * delta
                dsink[hs] -= terms.sum(dim=(1, 2))
                dsink_scale[hs] += terms.abs().sum(dim=(1, 2))
    has_sink = sink is not None
    return dict(
        out=out, lse=lse, dq=dq, dk=dk, dv=dv, dsink=dsink if has_sink else None, dsink_scale=dsink_scale
    )


# -- tolerances ------------------------------------------------------------------------------------
# Every result is checked twice. As a whole: ||x - ref|| <= REL * ||ref|| + FLOOR * sqrt(numel), the floor
# covering an exactly-zero reference (one key: dq = dk = 0). Row by row (out, dq rows of each (b, query, h),
# dk / dv rows of each (b, key, h)): each row's error <= ROW * max(its own reference norm, the median row
# norm), so a block that is wrong or missing shows even in a large tensor; the median keeps rows whose
# reference is near zero (dq of a query that sees few keys) from failing on rounding alone. The kernels round
# operands and results to bf16 (2**-8 relative). Measured on gfx950 over the cases below: whole-tensor errors
# under 3e-3 for out and 5.1e-3 for the gradients, row ratios under 0.045 for dq and 0.011 for out, dk and dv;
# a lost band or a wrong mask costs a row its whole value (ratio 1) or, spread over a block, 0.1 and more.
# dsink[h] = -sum_i exp(sink_h - lse_i) * delta_i is a sum of terms of both signs, so it is held to its terms:
# |x - ref| <= DSINK * sum_i |term_i| per head (delta is formed from the bf16 out: 2**-8 relative per term).
REL = {"out": 1e-2, "dq": 1.5e-2, "dk": 1.5e-2, "dv": 1.5e-2}
DSINK = 1e-2
ROW = 0.06
FLOOR = 1e-4
LSE_ATOL = 2e-2  # natural log; the bf16-rounded scores move it by about 1e-3 of its value


def _check_dsink(x, ref, scale):
    err = (x.float() - ref).abs()
    bound = DSINK * scale + FLOOR
    print(f"METRIC dsink terms={(err / scale.clamp_min(FLOOR)).max().item():.3e}")
    assert (err <= bound).all(), f"dsink: errors {err.tolist()} above {bound.tolist()}"


def _check_close(name, x, ref):
    x = x.float()
    assert torch.isfinite(x).all(), f"{name}: non-finite values"
    err = (x - ref).norm().item()
    bound = REL[name] * ref.norm().item() + FLOOR * math.sqrt(ref.numel())
    assert err <= bound, f"{name}: |x - ref| = {err:.4g} > {bound:.4g} (|ref| = {ref.norm().item():.4g})"
    rows, ref_rows = x.reshape(-1, x.shape[-1]), ref.reshape(-1, ref.shape[-1])
    row_err = (rows - ref_rows).norm(dim=-1)
    ref_norm = ref_rows.norm(dim=-1)
    ratio = row_err / torch.maximum(ref_norm, ref_norm.median()).clamp_min(FLOOR)
    worst = ratio.argmax().item()
    print(f"METRIC {name} whole={err / max(ref.norm().item(), 1e-30):.3e} row={ratio[worst].item():.3e}")
    assert ratio[worst].item() <= ROW, (
        f"{name}: row {worst} is off by {row_err[worst].item():.4g}, its reference norm {ref_norm[worst].item():.4g}, "
        f"the median {ref_norm.median().item():.4g}"
    )


def _inputs(b, sq, sk, hq, hk, d, has_sink, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, sq, hq, d, device="cuda", generator=g).to(torch.bfloat16)
    k = torch.randn(b, sk, hk, d, device="cuda", generator=g).to(torch.bfloat16)
    v = torch.randn(b, sk, hk, d, device="cuda", generator=g).to(torch.bfloat16)
    dout = torch.randn(b, sq, hq, d, device="cuda", generator=g).to(torch.bfloat16)
    sink = (2 * torch.randn(hq, device="cuda", generator=g)).float() if has_sink else None
    return q, k, v, dout, sink


def _sbhd(t):
    return t.transpose(0, 1).contiguous()


def _run(q, k, v, dout, window_left=-1, sink=None, deterministic=False):
    """fwd and bwd of the Cell on the SBHD copies of [B, S, H, D] tensors; results as [B, S, H, D] views."""
    b, sq, hq, _ = q.shape
    ws = (window_left, 0) if window_left >= 0 else (-1, -1)
    qs, ks, vs = _sbhd(q), _sbhd(k), _sbhd(v)
    out, lse = fwd(qs, ks, vs, causal=True, window_size=ws, return_lse=True, sink=sink)
    lse_bhs = lse.view(b, sq, hq).permute(0, 2, 1)
    grads = bwd(
        dout.transpose(0, 1), qs, ks, vs, out, lse_bhs, window_size=ws, sink=sink, deterministic=deterministic
    )
    assert len(grads) == (4 if sink is not None else 3)
    res = dict(out=out.transpose(0, 1), lse=lse_bhs, dq=grads[0].transpose(0, 1))
    res.update(
        dk=grads[1].transpose(0, 1), dv=grads[2].transpose(0, 1), dsink=grads[3] if sink is not None else None
    )
    return res


# (b, sq, sk, hq, hk, d, window_left, sink, deterministic)
CASES = [
    # the corners of the claimed ranges
    (1, 1, 1, 2, 1, 64, -1, False, False),
    (1, 1, 1, 1, 1, 128, -1, False, False),
    (1, 1, 16384, 8, 1, 128, -1, False, False),
    (1, 16384, 16384, 8, 1, 128, -1, False, False),
    (1, 16384, 16384, 4, 2, 64, -1, True, True),
    (16, 256, 256, 4, 2, 128, -1, False, False),
    (16, 333, 333, 2, 1, 64, -1, True, False),
    (16, 1024, 1024, 8, 1, 128, 64, False, True),
    (1, 512, 512, 128, 128, 128, -1, False, False),
    (1, 512, 512, 128, 1, 128, -1, False, False),
    (1, 512, 512, 64, 1, 64, -1, False, False),
    (1, 512, 512, 2, 1, 64, -1, False, False),
    # lengths off the 64 / 128 / 256 tiles, and sq < sk
    (2, 17, 17, 4, 2, 128, -1, False, False),
    (1, 63, 63, 2, 1, 64, -1, False, False),
    (1, 65, 65, 2, 1, 64, -1, False, False),
    (3, 100, 100, 4, 4, 128, -1, False, False),
    (1, 383, 383, 2, 2, 128, -1, False, False),
    (1, 1001, 1001, 8, 1, 128, -1, False, True),
    (2, 1001, 1001, 5, 5, 128, -1, False, False),
    (1, 512, 512, 6, 6, 64, -1, False, False),
    (1, 100, 1000, 4, 1, 64, -1, False, False),
    (2, 129, 257, 4, 2, 128, -1, False, False),
    (2, 512, 2048, 16, 2, 128, -1, False, False),
    (2, 1024, 1024, 8, 8, 128, -1, False, False),
    (2, 1024, 1024, 8, 1, 64, -1, False, False),
    (2, 8192, 8192, 16, 2, 128, -1, False, False),
    # left windows: the narrowest, off the tile grid, ones that cover everything (any sk - sq), and on rectangular
    # shapes (sk - sq a multiple of 64)
    (1, 1024, 1024, 4, 1, 64, 64, False, False),
    (1, 1024, 1024, 4, 1, 128, 64, False, False),
    (1, 1000, 1000, 4, 2, 128, 100, False, False),
    (1, 1000, 1000, 4, 2, 128, 100, False, True),
    (2, 777, 1481, 4, 2, 64, 200, True, False),
    (1, 999, 1127, 4, 2, 64, 300, True, True),
    (2, 1001, 1065, 4, 4, 128, 128, False, False),
    (1, 1000, 1002, 4, 4, 128, 1001, False, False),
    (1, 1024, 1024, 4, 4, 128, 1023, False, False),
    (1, 1024, 1024, 4, 4, 128, 5000, True, True),
    (1, 4096, 4096, 8, 1, 128, 4032, False, False),
    (1, 8192, 16384, 8, 8, 128, 1024, False, False),
    # sinks
    (2, 1024, 1024, 8, 1, 64, -1, True, False),
    (1, 1000, 1500, 8, 8, 128, -1, True, False),
    (1, 1000, 1500, 8, 8, 128, -1, True, True),
    (2, 1024, 1024, 8, 2, 64, 128, True, False),
]


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=lambda c: "b{}_sq{}_sk{}_hq{}_hk{}_d{}_w{}_{}{}".format(
        *c[:7], "sink" if c[7] else "nosink", "_det" if c[8] else ""
    ),
)
def test_matches_the_reference(case):
    b, sq, sk, hq, hk, d, window_left, has_sink, deterministic = case
    q, k, v, dout, sink = _inputs(b, sq, sk, hq, hk, d, has_sink, seed=sum(case[:7]))
    got = _run(q, k, v, dout, window_left, sink, deterministic)
    ref = reference(q, k, v, dout, window_left, sink)
    assert (got["lse"] - ref["lse"]).abs().max().item() <= LSE_ATOL
    for name in ("out", "dq", "dk", "dv"):
        _check_close(name, got[name], ref[name])
    if has_sink:
        _check_dsink(got["dsink"], ref["dsink"], ref["dsink_scale"])


def test_deterministic_is_reproducible_and_fwd_returns_out_alone():
    q, k, v, dout, sink = _inputs(2, 1001, 1065, 8, 2, 128, True, seed=5)
    first = _run(q, k, v, dout, 128, sink, deterministic=True)
    again = _run(q, k, v, dout, 128, sink, deterministic=True)
    for name in ("out", "lse", "dq", "dk", "dv", "dsink"):
        assert torch.equal(first[name], again[name]), name
    out = fwd(_sbhd(q), _sbhd(k), _sbhd(v), window_size=(128, 0), sink=sink)
    assert isinstance(out, torch.Tensor) and torch.equal(out, first["out"].transpose(0, 1))


def test_a_head_ratio_of_128_takes_the_split_k_backward():
    """main's a16 backward returns a wrong dV at hq / hk = 128; the Cell takes the split-K path there, which
    is reproducible bit for bit, whatever deterministic says."""
    q, k, v, dout, _ = _inputs(1, 512, 512, 128, 1, 128, False, seed=21)
    fast = _run(q, k, v, dout, deterministic=False)
    exact = _run(q, k, v, dout, deterministic=True)
    for name in ("dq", "dk", "dv"):
        assert torch.equal(fast[name], exact[name]), name


def test_on_another_stream_and_strided_dout():
    """A call on a side stream gives the same results; a dout that is a strided view is taken."""
    q, k, v, dout, _ = _inputs(2, 700, 900, 8, 2, 64, False, seed=9)
    want = _run(q, k, v, dout, deterministic=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        got = _run(q, k, v, dout, deterministic=True)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for name in ("out", "lse", "dq", "dk", "dv"):
        assert torch.equal(want[name], got[name]), name
    # dout as the [s, b, h, d] view of [b, s, h, d] storage is not contiguous
    assert not dout.transpose(0, 1).is_contiguous()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_operands_on_a_gpu_that_is_not_current_and_one_gpu_per_process():
    """The operands' GPU is made current for the call; a call on another GPU than the process's first is
    refused (its compiled kernels cannot launch there), launching nothing."""
    q, k, v, dout, sink = _inputs(1, 600, 600, 4, 2, 128, True, seed=13)
    want = _run(q, k, v, dout, -1, sink, deterministic=True)  # cuda:0, the process's GPU from here on
    with torch.cuda.device(1):
        got = _run(q, k, v, dout, -1, sink, deterministic=True)
    torch.cuda.synchronize(0)
    for name in ("out", "lse", "dq", "dk", "dv", "dsink"):
        assert torch.equal(want[name], got[name]), name
    other = torch.device("cuda", 1)
    with pytest.raises(ValueError, match="one GPU per process"):
        _run(*(t.to(other) for t in (q, k, v, dout)), -1, sink.to(other), deterministic=True)
    torch.cuda.synchronize(other)


def _sbhd_operands(sq=128, sk=128, b=2, hq=4, hk=2, d=128, dtype=torch.bfloat16, device="cuda"):
    q = torch.randn(sq, b, hq, d, device=device).to(dtype)
    k = torch.randn(sk, b, hk, d, device=device).to(dtype)
    v = torch.randn(sk, b, hk, d, device=device).to(dtype)
    return q, k, v


def test_fwd_refuses_what_is_outside_the_contract():
    q, k, v = _sbhd_operands()
    refused = {
        "float16": dict(args=_sbhd_operands(dtype=torch.float16)),
        "mixed dtypes": dict(args=(q, k.half(), v)),
        "a head dim of 96": dict(args=_sbhd_operands(d=96)),
        "different head dims of q and v": dict(args=(q, k, v[..., :64].contiguous())),
        "a 3-D q": dict(args=(q[0], k, v)),
        "q not contiguous": dict(args=(q.transpose(0, 1).contiguous().transpose(0, 1), k, v)),
        "k on the CPU": dict(args=(q, k.cpu(), v)),
        "batches that do not agree": dict(args=(q, k[:, :1].contiguous(), v[:, :1].contiguous())),
        "a head ratio of 3": dict(args=_sbhd_operands(hq=6, hk=2)),
        "a head ratio of 512": dict(args=_sbhd_operands(hq=512, hk=1, sq=64, sk=64)),
        "hq * d not a multiple of 128": dict(args=_sbhd_operands(hq=1, hk=1, d=64)),
        "sq > sk": dict(args=_sbhd_operands(sq=256, sk=128)),
        "sq above 16384": dict(args=_sbhd_operands(sq=16385, sk=16385, b=1, hq=2, hk=2)),
        "b above 16": dict(args=_sbhd_operands(b=17)),
        "causal=False": dict(args=(q, k, v), kw=dict(causal=False)),
        "a right window": dict(args=(q, k, v), kw=dict(window_size=(-1, 16))),
        "a left window of 63": dict(args=(q, k, v), kw=dict(window_size=(63, 0))),
        "a window with sk - sq = 2": dict(args=_sbhd_operands(sq=126, sk=128), kw=dict(window_size=(64, 0))),
        "another softmax_scale": dict(args=(q, k, v), kw=dict(softmax_scale=0.1)),
        "a float16 sink": dict(
            args=(q, k, v), kw=dict(sink=torch.zeros(4, device="cuda", dtype=torch.float16))
        ),
        "a sink of another length": dict(args=(q, k, v), kw=dict(sink=torch.zeros(3, device="cuda"))),
    }
    for what, call in refused.items():
        with pytest.raises(ValueError):
            fwd(*call["args"], **call.get("kw", {}))
            pytest.fail(f"accepted {what}")
    torch.cuda.synchronize()


def test_bwd_refuses_what_is_outside_the_contract():
    q, k, v = _sbhd_operands()
    out, lse = fwd(q, k, v, return_lse=True)
    lse_bhs = lse.view(2, 128, 4).permute(0, 2, 1)
    dout = torch.randn_like(q)
    ok = (dout, q, k, v, out, lse_bhs)
    bwd(*ok)
    refused = {
        "lse as fwd returned it, not the [b, hq, sq] view": (dout, q, k, v, out, lse),
        "a float16 dout": (dout.half(), q, k, v, out, lse_bhs),
        "an out of another shape": (dout, q, k, v, out[:-1], lse_bhs),
        "an out that is not contiguous": (
            dout,
            q,
            k,
            v,
            out.transpose(0, 1).contiguous().transpose(0, 1),
            lse_bhs,
        ),
        "a float16 lse": (dout, q, k, v, out, lse_bhs.half()),
    }
    for what, args in refused.items():
        with pytest.raises(ValueError):
            bwd(*args)
            pytest.fail(f"accepted {what}")
    with pytest.raises(ValueError):
        bwd(*ok, softmax_scale=0.5)
    with pytest.raises(ValueError):
        bwd(*ok, window_size=(32, 0))
    torch.cuda.synchronize()


def test_supports_agrees_with_the_entry():
    from primus_turbo import kernels

    cell = kernels.by_id(KERNEL_ID)
    shapes = [
        dict(b=2, sq=128, sk=128, hq=4, hk=2, dqk=128, dv=128),
        dict(b=2, sq=128, sk=256, hq=8, hk=1, dqk=64, dv=64),
        dict(b=1, sq=64, sk=64, hq=6, hk=2, dqk=128, dv=128),  # head ratio 3
        dict(b=1, sq=64, sk=64, hq=1, hk=1, dqk=64, dv=64),  # hq * d = 64
        dict(b=1, sq=256, sk=128, hq=4, hk=4, dqk=128, dv=128),  # sq > sk
        dict(b=8, sq=16384, sk=16384, hq=64, hk=8, dqk=128, dv=128),  # q of 2**31 bytes
    ]
    for shape in shapes:
        request = kernels.request(cell, shape)
        assert cell.covers({f: request[f] for f in shape})
        q, k, v = _sbhd_operands(shape["sq"], shape["sk"], shape["b"], shape["hq"], shape["hk"], shape["dqk"])
        try:
            fwd(q, k, v)
            ran = True
        except ValueError:
            ran = False
        assert supports(request) == ran, shape
    assert not supports(kernels.request(cell, shapes[0], contiguous=False))
    assert not supports(kernels.request(cell, dict(shapes[0], dv=64)))


# -- the largest tensors ---------------------------------------------------------------------------
def _check_slices(got, q, k, v, dout):
    """got (out, dq, dk, dv as [B, S, H, D] views) against the reference on the first and last batch and
    kv-head group only: an offset that overflows shows at the high end of the tensors."""
    b, hq, hk = q.shape[0], q.shape[2], k.shape[2]
    g = hq // hk
    for bi in sorted({0, b - 1}):
        for gi in sorted({0, hk - 1}):
            hs = slice(gi * g, (gi + 1) * g)
            sl = slice(bi, bi + 1)
            ref = reference(q[sl, :, hs], k[sl, :, gi : gi + 1], v[sl, :, gi : gi + 1], dout[sl, :, hs])
            _check_close("out", got["out"][sl, :, hs], ref["out"])
            _check_close("dq", got["dq"][sl, :, hs], ref["dq"])
            _check_close("dk", got["dk"][sl, :, gi : gi + 1], ref["dk"])
            _check_close("dv", got["dv"][sl, :, gi : gi + 1], ref["dv"])


def test_largest_tensors_and_the_2_gib_bound():
    """q and k just under 2 GiB (the bound; main raises from 2**31 bytes on) are right at the high end; at the
    bound the call is refused."""
    q, k, v, dout, _ = _inputs(8, 16384, 16384, 63, 63, 128, False, seed=31)
    assert q.numel() * 2 < 2**31 < q.numel() * 2 * 65 // 63
    _check_slices(_run(q, k, v, dout), q, k, v, dout)
    del q, k, v, dout
    torch.cuda.empty_cache()
    big = torch.empty(16384, 8, 64, 128, device="cuda", dtype=torch.bfloat16)  # 2**31 bytes
    with pytest.raises(ValueError, match="2147483648 bytes"):
        fwd(big, big, big)
    small = torch.empty(16384, 8, 8, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="2147483648 bytes"):
        fwd(big, small, small)  # q at the bound, k far under it
