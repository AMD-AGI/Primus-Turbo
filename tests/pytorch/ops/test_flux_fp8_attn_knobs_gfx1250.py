###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""FLUX.1 FP8 attention precision knobs (flux_attn_fp8):
  * FLUX_FP8_ATTN_DELTA_DO8 / delta_do8: dS's delta = rowsum(O deq(dO8)), the dO that dP = dO8 V8 takes. O, lse, dO8,
    nl and dV are unchanged; nd = -s_do rowsum(O dO8); the softmax-gradient identity sum_j dS_ij = 0 of the kernel's
    dS holds to the bf16-O floor, and dQ moves toward the float64 gradient (RMSNormed Q / K with a mean direction).
  * FLUX_FP8_ATTN_LSUM=2: l = the fp32 sum of the e4m3 P8 the PV product takes. Only l changes (the PV accumulator is
    bit-identical to LSUM=0), it equals the online sum of the dumped P8, and the O gain vs float64 moves by the
    normalizer gap toward 0.
"""
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx1250 FP8 attention kernels",
)

if torch.cuda.is_available():
    from primus_turbo.triton.attention import flux_attn_fp8 as fa

D = 128
SM = 1.0 / math.sqrt(D)


def _rms(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def _inputs(seed=0, B=2, S=512, H=8, beta=2.5):
    """RMSNormed Q / K with a shared mean direction (as FLUX's QK-norm), V with a mean, row-scaled dO."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    q = _rms(r(B, S, H, D) + 0.5 * r(1, 1, H, D)) * math.sqrt(beta)
    k = _rms(r(B, S, H, D) + 1.0 * r(1, 1, H, D)) * math.sqrt(beta)
    v = r(B, S, H, D) + 0.5 * r(1, 1, H, D)
    do = r(B, S, H, D) * torch.exp(0.5 * r(B, S, H, 1)) * 1e-3
    return [x.bfloat16() for x in (q, k, v, do)]


def _word(seed):
    return torch.tensor([1234567 + seed], dtype=torch.int32, device="cuda")


def _run(q, k, v, do, sch, lsum, dd8, seed=0):
    old_l, old_c = fa.LSUM, fa.CAP
    fa.LSUM, fa.CAP = lsum, {}
    try:
        o, lse, ctx = fa.flux_attn_fp8_fwd(q, k, v, SM, word=_word(seed), scheme=sch)
        dq, dk, dv = fa.flux_attn_fp8_bwd(do, o, lse, ctx, SM, scheme=sch, delta_do8=dd8)
        out = dict(fa.CAP)
    finally:
        fa.LSUM, fa.CAP = old_l, old_c
    out.update(o=o, lse=lse, dq=dq, dk=dk, dv=dv)
    return out


def _bits(a, b):
    dt = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    return torch.equal(a.contiguous().view(dt), b.contiguous().view(dt))


def _ref64(q, k, v, do):
    B, S, H, _ = q.shape
    out = {n: torch.empty(B, S, H, D, dtype=torch.float64, device="cuda") for n in ("o", "dq")}
    for b in range(B):
        for h in range(H):
            qq, kk, vv, dd = (x[b, :, h].double() for x in (q, k, v, do))
            p = torch.softmax(qq @ kk.T * SM, -1)
            o = p @ vv
            ds = p * (dd @ vv.T - (dd * o).sum(-1, keepdim=True))
            out["o"][b, :, h] = o
            out["dq"][b, :, h] = ds @ kk * SM
    return out


def _identity(r):
    """median over rows of |sum_j dS_ij| / sum_j |dS_ij|, dS in float64 from the kernel's own operands and nd."""
    q8, k8, v8, do8 = (r[n].double() for n in ("q8", "k8", "v8", "do8"))
    sc = r["sc_bwd"].double()
    nl, nd = r["nl"].double(), r["nd"].double()
    B, S, H, _ = q8.shape
    rs = []
    for b in range(B):
        for h in range(H):
            p = torch.exp2((q8[b, :, h] @ k8[b, :, h].T) * (SM * 1.4426950408889634 * sc[0] * sc[1])
                           + nl[b, h][:, None]) / 256.0
            ds = p * ((do8[b, :, h] @ v8[b, :, h].T) * (sc[2] * sc[3]) + nd[b, h][:, None])
            rs.append(ds.sum(-1).abs() / ds.abs().sum(-1))
    return float(torch.cat(rs).median())


def _rel(a, r):
    return float((a.double() - r).norm() / r.norm())


@pytest.mark.parametrize("sch", [0, 4])
def test_delta_do8(sch):
    q, k, v, do = _inputs(seed=1)
    off = _run(q, k, v, do, sch, 0, 0)
    on = _run(q, k, v, do, sch, 0, 1)
    for n in ("o", "lse", "do8", "nl", "dv", "sc_bwd"):
        assert _bits(off[n], on[n]), n
    nd64 = -(on["o"].double() * on["do8"].double()).sum(-1).permute(0, 2, 1) * float(on["sc_bwd"][3])
    assert float((on["nd"].double() - nd64).abs().max() / nd64.abs().max()) < 1e-6
    r_off, r_on = _identity(off), _identity(on)
    assert r_on < 0.5 * r_off, (r_off, r_on)
    ref = _ref64(q, k, v, do)
    e_off, e_on = _rel(off["dq"], ref["dq"]), _rel(on["dq"], ref["dq"])
    assert e_on < e_off, (e_off, e_on)
    for n in ("dq", "dk", "dv"):
        assert torch.isfinite(on[n].float()).all(), n


@pytest.mark.parametrize("sch", [0, 4])
def test_lsum2(sch):
    q, k, v, do = _inputs(seed=2, B=1, S=512, H=4)
    B, S, H = q.shape[:3]
    res = {}
    for lsum in (0, 2):
        old = fa.LSUM
        fa.LSUM = lsum
        try:
            dbg = {"ops": 1}
            o, lse, ctx = fa.flux_attn_fp8_fwd(q, k, v, SM, word=_word(0), scheme=sch, dbg=dbg)
        finally:
            fa.LSUM = old
        f = dbg["fwd"]
        res[lsum] = dict(o=o, acc=f[: B * H * S * D].clone(), l=f[B * H * S * D:].view(B, H, S).double(),
                         ops=dbg["fwd_ops"])
    assert _bits(res[0]["acc"], res[2]["acc"])   # LSUM only changes l
    bn = fa.CFG["fwd"][1]
    NSS = B * H * S * S
    ops = res[2]["ops"]
    p8 = ops[NSS: 2 * NSS].view(B, H, S, S // bn, bn).double().sum(-1)
    al = ops[2 * NSS:].view(B, H, S, S // bn).double()
    l64 = torch.zeros(B, H, S, dtype=torch.float64, device="cuda")
    for t in range(S // bn):
        l64 = l64 * al[..., t] + p8[..., t]
    assert float(((res[2]["l"] - l64) / l64).abs().max()) < 1e-5
    gap = float(((l64 - res[0]["l"]) / res[0]["l"]).mean())   # sum P8 vs sum P: e4m3 RN of P loses mass
    assert -5e-3 < gap < 0, gap
    ref = _ref64(q, k, v, do)["o"]
    g = {n: float(((res[n]["o"].double() - ref) * ref).sum() / (ref * ref).sum()) for n in (0, 2)}
    assert abs((g[2] - g[0]) + gap) < 0.25 * abs(gap) + 2e-4, (g, gap)   # O moves by -gap


def test_defaults():
    assert fa.LSUM in (0, 1, 2)
    assert isinstance(fa.DELTA_DO8, bool)
