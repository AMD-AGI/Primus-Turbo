###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 BF16 Mega MoE activation kernels on their own, against an fp32 torch autograd reference.

* A pool larger than 4 GiB: buffer offsets are 32-bit bytes, so rows past 4 GiB need the per-row
  64-bit base; the last rows are checked against the reference.
"""

import pytest
import torch

import primus_turbo.pytorch  # noqa: F401  (pytorch before the mega kernels)
from primus_turbo.flydsl.utils.glu_activation import GLUActivation
from primus_turbo.pytorch.core.utils import is_gfx1250
from tests.pytorch.ops.test_mega_bf16_gfx1250_fused_moe import _clamp

gfx1250 = pytest.mark.skipif(not is_gfx1250(), reason="gfx1250 kernel")

_BM = 256  # pool block (symm_buffer.BLOCK_M)
# bf16 outputs of an fp32 result
_RTOL = 1.6e-2


def _kernels():
    from primus_turbo.flydsl.mega.gfx1250.swiglu_kernel import (
        swiglu_backward_flydsl_kernel,
        swiglu_flydsl_kernel,
    )

    return swiglu_flydsl_kernel, swiglu_backward_flydsl_kernel


def _check(tag, got, want):
    assert not got.isnan().any(), f"{tag}: NaN"
    # absolute slack for the values a sum cancels to
    atol = 1e-3 * want.abs().max().item()
    torch.testing.assert_close(got.float(), want, rtol=_RTOL, atol=atol, msg=lambda m: f"{tag}: {m}")


def _reference(l1, dact, scale, a):
    """fp32 ``(act, act * scale, dx, grad_gate)`` of the spec, dx with the routing weight in."""
    x = l1.float().requires_grad_()
    gate, up = x.chunk(2, dim=-1)
    g = _clamp(gate, a.gate_clamp_lo, a.gate_clamp_hi)
    u = up if a.up_clamp is None else _clamp(up, -a.up_clamp, a.up_clamp)
    act = g * torch.sigmoid(a.alpha * g) * (u + a.glu_offset)
    w = scale.unsqueeze(-1)
    (act * w).backward(dact.float())
    act = act.detach()
    return act, act * w, x.grad, (dact.float() * act).sum(-1)


@gfx1250
def test_pool_past_4gib():
    """[360448, 6144] bf16 is 4.4 GB: rows past 349,525 are beyond one buffer resource's reach."""
    fwd, bwd = _kernels()
    a = GLUActivation()
    I, rows = 3072, 1408 * _BM
    torch.manual_seed(0)
    l1 = (torch.randn(rows, 2 * I, device="cuda", dtype=torch.bfloat16) * 4).contiguous()
    assert l1.numel() * l1.element_size() > 2**32
    dact = torch.randn(rows, I, device="cuda", dtype=torch.bfloat16)
    scale = torch.rand(rows, device="cuda") + 0.05
    ntb = torch.tensor([rows // _BM], dtype=torch.int32, device="cuda")

    out = fwd(l1, ntb, scale=scale, activation=a)
    dx, grad_gate, act_w = bwd(dact, l1, ntb, scale=scale, return_gate=True, return_act_w=True, activation=a)
    # the column-tiled variant (no gate reduction) is a different kernel body
    dx_only = bwd(dact, l1, ntb, scale=scale, activation=a)
    for lo, hi in ((0, _BM), (rows - 8 * _BM, rows)):
        _, act_scaled, dx_ref, gg_ref = _reference(l1[lo:hi], dact[lo:hi], scale[lo:hi], a)
        for tag, g, w in (
            ("fwd", out[lo:hi], act_scaled),
            ("bwd dx", dx[lo:hi], dx_ref),
            ("bwd dx only", dx_only[lo:hi], dx_ref),
            ("bwd act_w", act_w[lo:hi], act_scaled),
            ("bwd grad_gate", grad_gate[lo:hi], gg_ref),
        ):
            _check(f"rows [{lo}, {hi}) {tag}", g, w)
