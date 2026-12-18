###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""numbug in-situ bias check of the FLUX.1 FP8 attention products (flux_attn_fp8_probe), as the Primus census calls it
after a training forward / backward:
  * a record per product (QK, PV, dP_dkdv, dV, dK, dP_dq, dQ) and the replay equals the training call bit for bit;
  * the dumped products match fp64 of their dumped operands (a misplaced or mis-signed block gives O(1));
  * the plain replay shows the floor bias (positive control), Scheme 4 passes its bars;
  * the backward's Q K^T recomputation (operands swapped) is the forward's WMMA bit for bit.
"""
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx1250 FP8 attention kernels",
)

if torch.cuda.is_available():
    from primus_turbo.pytorch.ops import scheme2
    from primus_turbo.triton.attention import flux_attn_fp8 as fa
    from primus_turbo.triton.attention import flux_attn_fp8_probe as fp
    from primus_turbo.triton.attention.fp8_attn_signs import CallSeed

WANT = {"QK", "PV", "dP_dkdv", "dV", "dK", "dP_dq", "dQ"}


def _call(sch, seed=0, B=2, S=512, H=8):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn((B, S, H, 128), device="cuda", generator=g).bfloat16() for _ in range(3))
    do = (torch.randn((B, S, H, 128), device="cuda", generator=g) * 1e-2).bfloat16()
    sm = 1.0 / math.sqrt(128)
    word = None
    if sch == 4:
        scheme2.dseed("cuda")
        scheme2.set_dseed(scheme2.dseed_value(101 + seed))
        cs = CallSeed(0)
        cs.ensure(q.device)
        word = cs.next(q.device)
    o, lse, ctx = fa.flux_attn_fp8_fwd(q, k, v, sm, word=word, scheme=sch)
    old, fa.CAP = fa.CAP, {}
    try:
        dq, dk, dv = fa.flux_attn_fp8_bwd(do, o, lse, ctx, sm, scheme=sch)
        cap = dict(fa.CAP)
    finally:
        fa.CAP = old
    q8, k8, v8, sc, sds = ctx
    recs = fp.fwd(q8, k8, v8, sc, sds, o, lse, sch=sch) + fp.bwd(q8, k8, v8, sc, sds, cap, dq, dk, dv, sch=sch)
    torch.cuda.synchronize()
    return recs


@pytest.mark.parametrize("sch", [0, 1, 4])
def test_records_repro_layout(sch):
    recs = _call(sch)
    assert {r["gemm"] for r in recs} == WANT | ({"Psum"} if fa.LSUM == 1 else set())
    assert all(r["repro"]["ok"] for r in recs), [r["repro"] for r in recs]
    for r in recs:   # dump layout: errors beyond RN are WMMA-sized, not O(1)
        assert r["kernel"]["rms"] < 1e-2 and r["plain_rerun"]["rms"] < 1e-2, (r["gemm"], r["kernel"])
    fwd = [r for r in recs if r["gemm"] == "QK"][0]
    assert fwd["qk_recompute"]["ab_symmetric"], fwd["qk_recompute"]


def test_plain_control_and_scheme4():
    for seed in range(3):
        recs = _call(4, seed=seed)
        for r in recs:
            assert r["plain_rerun"]["z_2way"] < -3, (r["gemm"], r["plain_rerun"])
            assert r["verdict"] in ("pass", "weak-control"), (r["gemm"], r["kernel"], r.get("kappa"))


def test_census_labels():
    assert fp.label(fp.products("fwd", 4, True, 0)) == "s4"
    assert fp.label(fp.products("bwd", 4, True, 0)) == "s4"
    assert fp.label(fp.products("bwd", 4, False, 0)) == "s4-partial"
    assert fp.label(fp.products("fwd", 1, False, 0)) == "s1"
    assert fp.label(fp.products("bwd", 0, False, 0)) == "plain"
