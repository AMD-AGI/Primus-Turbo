###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx1250/bf16_bshd_flydsl against an fp32 reference written out below.

    python -m primus_turbo.kernels test attention/gfx1250/bf16_bshd_flydsl

Needs one gfx1250 GPU, torch and a flydsl of the kernels' requirement (flydsl_version.py); skipped with the
reason otherwise.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels.attention.gfx1250.bf16_bshd_flydsl.src.entry import (  # noqa: E402
    bwd,
    fwd,
)
from primus_turbo.kernels.attention.gfx1250.bf16_bshd_flydsl.src.supports import (  # noqa: E402
    supports,
)

KERNEL_ID = "attention/gfx1250/bf16_bshd_flydsl"


# -- reference -------------------------------------------------------------------------------------
def reference(q, k, v, dout, window_left=-1, sink=None, causal=True):
    """Attention in fp32 from [B, S, H, D] tensors, forward and backward written out by hand, a few heads at a
    time: out, lse [B, Hq, Sq] and dq, dk, dv (and dsink with a sink). Bottom-right causal: query i sees keys
    i + Sk - Sq - W <= j <= i + Sk - Sq; without causal every key. Shares no code with the kernels."""
    B, Sq, Hq, D = q.shape
    _, Sk, Hk, _ = k.shape
    G, scale, dev = Hq // Hk, D**-0.5, q.device
    i = torch.arange(Sq, device=dev)[:, None] + (Sk - Sq)
    j = torch.arange(Sk, device=dev)[None, :]
    allowed = ((j <= i) if causal else torch.ones_like(j <= i)) & (
        (j >= i - window_left) if window_left >= 0 else True
    )
    f32 = dict(device=dev, dtype=torch.float32)
    out, lse = torch.empty(B, Sq, Hq, D, **f32), torch.empty(B, Hq, Sq, **f32)
    dq, dk, dv = (
        torch.zeros(B, Sq, Hq, D, **f32),
        torch.zeros(B, Sk, Hk, D, **f32),
        torch.zeros(B, Sk, Hk, D, **f32),
    )
    dsink = torch.zeros(Hq, **f32)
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
                dsink[hs] -= (torch.exp(sink[hs].float().view(-1, 1, 1) - row_lse) * delta).sum(dim=(1, 2))
    return dict(out=out, lse=lse, dq=dq, dk=dk, dv=dv, dsink=dsink if sink is not None else None)


# -- tolerances ------------------------------------------------------------------------------------
# Every result is checked twice. As a whole: ||x - ref|| <= REL * ||ref|| + FLOOR * sqrt(numel), the floor
# covering an exactly-zero reference (one key: dq = dk = 0). Row by row (out, dq rows of each (b, query, h),
# dk / dv rows of each (b, key, h)): each row's error <= ROW * max(its own reference norm, the median row
# norm), so a block that is wrong or missing shows even in a large tensor; the median keeps rows whose
# reference is near zero (dq of a query that sees few keys) from failing on rounding alone. The kernels round
# operands and results to bf16 (2**-8 relative). Measured on gfx950 for the Cells of the same operation there (not yet on gfx1250): whole-tensor errors
# under 4e-3 for out and 6e-3 for the gradients, row ratios under 0.03; a lost band or a wrong mask costs a
# row its whole value (ratio 1) or, spread over a block, 0.1 and more.
REL = {"out": 1e-2, "dq": 1.5e-2, "dk": 1.5e-2, "dv": 1.5e-2, "dsink": 3e-2}
ROW = 0.06
FLOOR = 1e-4
LSE_ATOL = 2e-2  # natural log; the bf16-rounded scores move it by about 1e-3 of its value


def _check_close(name, x, ref):
    x = x.float()
    assert torch.isfinite(x).all(), f"{name}: non-finite values"
    err = (x - ref).norm().item()
    bound = REL[name] * ref.norm().item() + FLOOR * math.sqrt(ref.numel())
    assert err <= bound, f"{name}: |x - ref| = {err:.4g} > {bound:.4g} (|ref| = {ref.norm().item():.4g})"
    if name == "dsink":
        return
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


def _inputs(b, sq, sk, hq, hk, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, sq, hq, d, device="cuda", generator=g).to(torch.bfloat16)
    k = torch.randn(b, sk, hk, d, device="cuda", generator=g).to(torch.bfloat16)
    v = torch.randn(b, sk, hk, d, device="cuda", generator=g).to(torch.bfloat16)
    dout = torch.randn(b, sq, hq, d, device="cuda", generator=g).to(torch.bfloat16)
    return q, k, v, dout


def _run(q, k, v, dout, causal, window_left=-1, deterministic=False):
    out, lse = fwd(q, k, v, causal=causal, window_left=window_left)
    dq, dk, dv = bwd(
        dout, q, k, v, out, lse, causal=causal, deterministic=deterministic, window_left=window_left
    )
    return dict(out=out, lse=lse, dq=dq, dk=dk, dv=dv)


# (b, sq, sk, hq, hk, d, causal, window_left, deterministic): main's gfx1250 shapes, which reach both forward
# tilings at every head ratio, split and unsplit dK/dV, split and grouped dQ and the fused backward, plus the
# corners of the claimed ranges
CASES = [
    (1, 128, 128, 2, 1, 128, True, -1, False),
    (2, 256, 256, 8, 2, 128, True, -1, False),
    (1, 512, 512, 4, 4, 128, False, -1, False),
    (1, 256, 512, 8, 2, 128, True, -1, True),
    (2, 256, 256, 16, 1, 128, True, -1, False),
    (1, 256, 256, 64, 8, 128, True, -1, False),
    (1, 1024, 1024, 32, 8, 128, True, -1, False),
    (2, 2048, 2048, 32, 8, 128, True, -1, False),
    (2, 1024, 1024, 64, 32, 128, True, -1, True),
    (1, 2048, 2048, 64, 8, 128, True, -1, False),
    (1, 1024, 1024, 128, 8, 128, True, -1, False),
    (1, 512, 4096, 16, 16, 128, True, -1, False),
    (1, 1024, 1024, 128, 128, 128, True, -1, False),
    (1, 64, 32, 1, 1, 128, False, -1, False),
    (1, 64, 64, 1, 1, 64, True, -1, False),
    (1, 512, 256, 8, 2, 128, False, -1, False),
    (1, 1024, 1024, 32, 8, 64, True, -1, False),
    (1, 1024, 1024, 128, 128, 64, True, -1, False),
    (2, 256, 256, 16, 1, 64, False, -1, False),
    (1, 1024, 1024, 32, 8, 64, True, 31, False),
    (1, 1024, 1024, 128, 128, 64, True, 500, False),
    (1, 256, 512, 8, 2, 64, True, 100, False),
    (1, 1024, 1024, 32, 8, 128, True, 100, False),
    (1, 1024, 1024, 128, 128, 128, True, 20, True),
]


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=lambda c: "b{}_sq{}_sk{}_hq{}_hk{}_d{}_{}_w{}{}".format(
        *c[:6], "causal" if c[6] else "full", c[7], "_det" if c[8] else ""
    ),
)
def test_matches_the_reference(case):
    b, sq, sk, hq, hk, d, causal, window_left, deterministic = case
    q, k, v, dout = _inputs(b, sq, sk, hq, hk, d, seed=sum(case[:6]))
    got = _run(q, k, v, dout, causal, window_left, deterministic)
    ref = reference(q, k, v, dout, window_left, None, causal)
    assert (got["lse"] - ref["lse"]).abs().max().item() <= LSE_ATOL
    for name in ("out", "dq", "dk", "dv"):
        _check_close(name, got[name], ref[name])


def test_any_byte_order():
    """sbhd and bhsd storage seen as [b, s, h, d] give the results of contiguous bshd."""
    q, k, v, dout = _inputs(2, 256, 256, 8, 2, 128, seed=3)
    want = _run(q, k, v, dout, True, deterministic=True)
    for perm in ((1, 0, 2, 3), (0, 2, 1, 3)):
        views = [t.permute(*perm).contiguous().permute(*perm) for t in (q, k, v, dout)]
        got = _run(*views, True, deterministic=True)
        for name in ("out", "lse", "dq", "dk", "dv"):
            assert torch.equal(want[name], got[name]), (perm, name)


def test_refuses_what_is_outside_the_contract():
    q, k, v, dout = _inputs(1, 128, 128, 4, 2, 128, seed=1)
    refused = {
        "float16": (q.half(), k.half(), v.half()),
        "a head dim of 96": tuple(t[..., :96] for t in (q, k, v)),
        "sq not a multiple of 64": (q[:, :96], k, v),
        "sk not a multiple of 32": (q, k[:, :80], v[:, :80]),
        "a head ratio of 32": (
            torch.zeros(1, 128, 32, 128, device="cuda", dtype=torch.bfloat16),
            k[:, :, :1],
            v[:, :, :1],
        ),
        "a 3-D q": (q[0], k, v),
        "k on the CPU": (q, k.cpu(), v),
    }
    for what, args in refused.items():
        with pytest.raises(ValueError):
            fwd(*args)
            pytest.fail(f"accepted {what}")
    with pytest.raises(ValueError):
        fwd(q, k, v, causal=False, window_left=64)
    with pytest.raises(ValueError):
        fwd(q, k[:, :64], v[:, :64], causal=True)  # sq > sk with causal
    with pytest.raises(ValueError):
        fwd(q, k, v, softmax_scale="0.1")
    out, lse = fwd(q, k, v)
    with pytest.raises(ValueError):
        bwd(dout, q, k, v, out, lse.transpose(1, 2))
    with pytest.raises(ValueError):
        bwd(dout, q, k, v, out[:, :64], lse)
    torch.cuda.synchronize()


def test_supports_agrees_with_the_entry():
    from primus_turbo import kernels

    cell = kernels.by_id(KERNEL_ID)
    shapes = [
        dict(b=1, sq=128, sk=128, hq=4, hk=2, dqk=128, dv=128),
        dict(b=1, sq=128, sk=256, hq=16, hk=1, dqk=64, dv=64),
        dict(b=1, sq=128, sk=96, hq=4, hk=4, dqk=128, dv=128),
        dict(b=1, sq=192, sk=160, hq=4, hk=4, dqk=128, dv=128),  # sq > sk: refused under causal
        dict(b=1, sq=128, sk=128, hq=64, hk=2, dqk=128, dv=128),  # head ratio 32
    ]
    for shape in shapes:
        request = kernels.request(cell, shape)
        q, k, v, _ = _inputs(
            shape["b"], shape["sq"], shape["sk"], shape["hq"], shape["hk"], shape["dqk"], seed=0
        )
        try:
            fwd(q, k, v, causal=True)
            ran = True
        except ValueError:
            ran = False
        assert supports(request) == ran, shape
