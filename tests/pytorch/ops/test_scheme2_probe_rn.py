###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""scheme2 GEMM probe statistics beyond correct rounding (_stats: bias_rn, z_rn_tile, z_rn_2way; host-only, CPU):
  * a correctly rounded output (RN to its dtype) has bias_rn = 0 exactly, whatever the sign skew of the product;
  * a floor-rounded output has bias_rn < 0 with z_rn_2way well below -3;
  * the sigma-tile clustering counts the 256 x 256 program tiles of 2-D and grouped 3-D sub-blocks.
"""
import torch

from primus_turbo.pytorch.ops import scheme2


def _floor_bf16(x):
    """round toward -inf to bf16 (the WMMA floor bias in its crudest form): RN, then one bf16 ulp down where RN
    rounded up (bit step: down for positive values, up in magnitude for negative ones; x near 0 is not used)."""
    y = x.to(torch.bfloat16)
    b = y.view(torch.int16)
    up = y.double() > x
    return torch.where(up, torch.where(y > 0, b - 1, b + 1), b).view(torch.bfloat16)


def test_rn_exact_is_zero_bias_on_skewed_product():
    g = torch.Generator().manual_seed(0)
    ref = (torch.rand((256, 512), generator=g, dtype=torch.float64) + 0.5) * 3.0   # all positive (sign-skewed)
    out = scheme2._rn_cast(ref, torch.bfloat16).to(torch.bfloat16)
    st = scheme2._stats(out, ref)
    assert st["bias_rn"] == 0.0 and st["frac_rn_exact"] == 1.0, st
    assert st["out_dtype"] == "bfloat16" and st["n_tiles"] == 2
    assert {"bias", "ci95", "below", "rms", "snr_db", "n"} <= set(st)   # the old fields stay


def test_floor_is_caught():
    g = torch.Generator().manual_seed(1)
    ref = torch.randn((256, 512), generator=g, dtype=torch.float64)
    st = scheme2._stats(_floor_bf16(ref), ref)
    assert st["bias_rn"] < 0 and st["z_rn_2way"] < -3, st


def test_grouped_tiles():
    g = torch.Generator().manual_seed(2)
    ref = torch.randn((32, 256, 256), generator=g, dtype=torch.float64)
    st = scheme2._stats(scheme2._rn_cast(ref, torch.bfloat16).to(torch.bfloat16), ref)
    assert st["n_tiles"] == 32 and st["bias_rn"] == 0.0, st


def _rne_ref(x, mant, emin):
    """exact RNE of fp64 values x to a binary format with `mant` significand bits and minimum normal exponent emin
    (subnormals included, no overflow): q = x / ulp is exact in fp64, ties go to the even integer."""
    e = (torch.frexp(x)[1] - 1).clamp_min(emin).double()
    ulp = torch.exp2(e - (mant - 1))
    q = x / ulp
    fl = torch.floor(q)
    d = q - fl
    up = (d > 0.5) | ((d == 0.5) & (torch.remainder(fl, 2) == 1))
    return (fl + up.double()) * ulp


def test_rn_cast_is_single_rounding():
    one = torch.tensor([1.0 + 2.0 ** -8 + 2.0 ** -40, -(1.0 + 2.0 ** -8 + 2.0 ** -40), 1.0 + 2.0 ** -11 + 2.0 ** -45],
                       dtype=torch.float64)
    assert scheme2._rn_cast(one, torch.bfloat16)[:2].tolist() == [1.0078125, -1.0078125]   # x.to(bf16) gives 1.0
    assert scheme2._rn_cast(one, torch.float16)[2].item() == 1.0 + 2.0 ** -10               # x.to(fp16) gives 1.0
    g = torch.Generator().manual_seed(3)
    n = 1 << 18
    for dt, mant, emin, k0, k1 in ((torch.bfloat16, 8, -126, -140, 120), (torch.float16, 11, -14, -26, 14)):
        x = torch.randn(n, generator=g, dtype=torch.float64) * torch.exp2(torch.randint(k0, k1, (n,), generator=g).double())
        b = _rne_ref(x, mant, emin)
        ulp = torch.exp2((torch.frexp(b)[1] - 1).clamp_min(emin).double() - (mant - 1))
        # values within 2^-40 relative of a midpoint: the cases a double rounding through fp32 gets wrong
        mid = b + 0.5 * ulp * torch.sign(b) * (1 + 2.0 ** -40 * torch.randn(n, generator=g, dtype=torch.float64))
        for v in (x, mid):
            assert torch.equal(scheme2._rn_cast(v, dt), _rne_ref(v, mant, emin))
        assert not torch.equal(mid.to(dt).double(), _rne_ref(mid, mant, emin))   # the plain cast does double-round
    f = torch.randn(1 << 16, generator=g, dtype=torch.float64)
    assert torch.equal(scheme2._rn_cast(f, torch.float32), f.to(torch.float32).to(torch.float64))
