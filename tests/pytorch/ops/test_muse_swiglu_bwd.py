###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FlyDSL backward of Muse Spark's expert SwiGLU (gfx950, gfx1250) against eager bf16 autograd of ``silu(a) * b``."""

import pytest
import torch
import torch.nn.functional as F

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250

pytestmark = pytest.mark.gfx1250

if not (is_gfx950() or is_gfx1250()):
    pytest.skip("gfx950 / gfx1250 kernels", allow_module_level=True)

from primus_turbo.flydsl.activation.muse_swiglu_bwd_kernel import (  # noqa: E402
    muse_swiglu_bwd,
    muse_swiglu_bwd_supported,
)


def _eager_bwd(x, g):
    xx = x.detach().requires_grad_()
    a, b = torch.chunk(xx, 2, dim=-1)
    (F.silu(a) * b).backward(g)
    return xx.grad


@pytest.mark.parametrize("rows", [0, 1, 37, 4096])
@pytest.mark.parametrize("inter", [2048, 4096])
def test_swiglu_bwd(rows, inter):
    gen = torch.Generator(device="cuda").manual_seed(rows + inter)
    x = torch.randn(rows, 2 * inter, device="cuda", generator=gen).to(torch.bfloat16)
    g = torch.randn(rows, inter, device="cuda", generator=gen).to(torch.bfloat16)
    assert muse_swiglu_bwd_supported(x)
    dx = muse_swiglu_bwd(x, g)
    assert dx.shape == x.shape and dx.dtype == x.dtype
    if rows:
        torch.testing.assert_close(dx.float(), _eager_bwd(x, g).float(), atol=1.6e-2, rtol=1e-2)


def test_supported():
    assert not muse_swiglu_bwd_supported(torch.zeros(4, 2 * 1000, device="cuda", dtype=torch.bfloat16))
    assert not muse_swiglu_bwd_supported(torch.zeros(4, 8192, device="cuda", dtype=torch.float32))
