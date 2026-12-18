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
    out = ref.to(torch.bfloat16)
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
    st = scheme2._stats(ref.to(torch.bfloat16), ref)
    assert st["n_tiles"] == 32 and st["bias_rn"] == 0.0, st
