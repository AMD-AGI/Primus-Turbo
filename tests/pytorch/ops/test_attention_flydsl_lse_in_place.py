###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The non-causal backward reads the forward's LSE in place: the op layer hands over the forward's [B * S, H] buffer as
a [B, H, S] view (strides S * H, 1, H), and the delta pass (odo) reads its rows there and writes the score GEMM's
C-init next to delta, instead of the host's transposed, prescaled copy. gfx950: dQ / dK / dV equal the contiguous-LSE
path's bit for bit (dQ within its atomic spread), on contiguous and fused-QKV strided operands; the in-place path
launches no elementwise / transpose kernel.
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and is_gfx950()), reason="gfx950 FlyDSL attention")


def _ops(S, B, H, D, strided, seed):
    import primus_turbo.pytorch.kernels.attention.attention_flydsl_impl as FI

    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(S, B, 3 * H, D, dtype=torch.bfloat16, device="cuda", generator=g)
    q, k, v = base.split(H, dim=2)
    if not strided:
        q, k, v = (t.contiguous() for t in (q, k, v))
    do = torch.randn(S, B, H, D, dtype=torch.bfloat16, device="cuda", generator=g)
    o, lse = FI.flash_attn_sbhd_flydsl_forward_impl(q, k, v, causal=False, return_lse=True)
    lse_v = lse.view(B, S, H).permute(0, 2, 1)  # what the op layer hands the backward
    assert lse_v.stride() == (S * H, 1, H)
    return q, k, v, do, o, lse_v


def _bwd(q, k, v, do, o, lse):
    import primus_turbo.pytorch.kernels.attention.attention_flydsl_impl as FI

    r = FI.flash_attn_sbhd_flydsl_backward_impl(do, q, k, v, o, lse, causal=False)
    torch.cuda.synchronize()
    return [t.clone() for t in r[:3]]


@gpu
@pytest.mark.parametrize(
    "shape", [(512, 32, 24, 128), (512, 2, 8, 128), (1024, 2, 6, 128), (1024, 4, 16, 64)]
)
@pytest.mark.parametrize("strided", [False, True])
def test_lse_in_place_bitwise(shape, strided):
    q, k, v, do, o, lse_v = _ops(*shape, strided, seed=sum(shape) + strided)
    ref = _bwd(q, k, v, do, o, lse_v.contiguous())
    ref2 = _bwd(q, k, v, do, o, lse_v.contiguous())
    got = _bwd(q, k, v, do, o, lse_v)
    assert torch.equal(got[1], ref[1]) and torch.equal(got[2], ref[2]), (
        "dK / dV differ from the contiguous LSE's"
    )
    spread = (ref[0].float() - ref2[0].float()).abs().max()
    assert (got[0].float() - ref[0].float()).abs().max() <= 2 * spread + 1e-6


@gpu
def test_no_lse_copy_kernel():
    """Under the profiler the in-place path launches no elementwise / transpose kernel: odo, the body, the dQ
    un-permute."""
    q, k, v, do, o, lse_v = _ops(512, 4, 24, 128, True, seed=5)
    _bwd(q, k, v, do, o, lse_v)  # compile / warm
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        _bwd(q, k, v, do, o, lse_v)
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert not any("elementwise" in n or "lset" in n for n in names), names
    assert any("odo_lse" in n for n in names), names
