###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 BF16 Mega MoE activation kernels on their own, against an fp32 torch autograd reference.

* SiTU (``GLUActivation.situ``): the pool is built from 32-row bands that each sit in one regime of
  the tanh bounds -- both halves inside them, the gate far past its bound (``tanh`` saturated, its
  linear factor's gradient ~0 while the sigmoid's is not), ``up`` far past its bound, and both far
  enough out that the kernels' ``exp`` overflows to infinity -- and every band is checked on its own,
  so a wrong saturated branch cannot hide in the rest of the tensor.
* A pool larger than 4 GiB: buffer offsets are 32-bit bytes, so rows past 4 GiB need the per-row
  64-bit base; the last rows are checked against the reference.
"""

import pytest
import torch

import primus_turbo.pytorch  # noqa: F401  (pytorch before the mega kernels)
from primus_turbo.flydsl.utils.glu_activation import (
    GLUActivation,
    activation_constexpr,
    clamp_only,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from tests.pytorch.ops.test_mega_bf16_gfx1250_fused_moe import _clamp

gfx1250 = pytest.mark.skipif(not is_gfx1250(), reason="gfx1250 kernel")

_BM = 256  # pool block (symm_buffer.BLOCK_M)
_BAND = 32
_REGIMES = ("inside", "gate_saturated", "up_saturated", "exp_overflow")
# bf16 outputs of an fp32 result
_RTOL = 1.6e-2


def _kernels():
    from primus_turbo.flydsl.mega.gfx1250.swiglu_kernel import (
        swiglu_backward_flydsl_kernel,
        swiglu_flydsl_kernel,
    )

    return swiglu_flydsl_kernel, swiglu_backward_flydsl_kernel


def _situ_pool(rows, I, beta, linear_beta, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(scale):
        return torch.randn(rows, I, generator=g, device="cuda") * scale

    def far(lo, hi):
        sign = torch.where(torch.rand(rows, I, generator=g, device="cuda") < 0.5, -1.0, 1.0)
        return sign * (lo + (hi - lo) * torch.rand(rows, I, generator=g, device="cuda"))

    regime = (torch.arange(rows, device="cuda") // _BAND) % len(_REGIMES)
    gate = torch.where((regime == 1).unsqueeze(-1), far(2 * beta, 4 * beta), randn(beta / 2))
    up = torch.where(
        (regime == 2).unsqueeze(-1), far(2 * linear_beta, 4 * linear_beta), randn(linear_beta / 2)
    )
    # e^(2x / bound) and the sigmoid's e^(-g) past fp32's range
    gate = torch.where((regime == 3).unsqueeze(-1), far(100.0, 200.0), gate)
    up = torch.where((regime == 3).unsqueeze(-1), far(1000.0, 2000.0), up)
    return torch.cat([gate, up], dim=-1).bfloat16(), regime


def _check(tag, got, want):
    assert not got.isnan().any(), f"{tag}: NaN"
    # absolute slack for the values a sum cancels to, and tanh near 0
    atol = 1e-3 * want.abs().max().item()
    torch.testing.assert_close(got.float(), want, rtol=_RTOL, atol=atol, msg=lambda m: f"{tag}: {m}")


def _reference(l1, dact, scale, a):
    """fp32 ``(act, act * scale, dx, grad_gate)`` of the spec, dx with the routing weight in."""
    x = l1.float().requires_grad_()
    gate, up = x.chunk(2, dim=-1)
    g = _clamp(gate, a.gate_clamp_lo, a.gate_clamp_hi)
    u = up if a.up_clamp is None else _clamp(up, -a.up_clamp, a.up_clamp)
    lin = g if a.gate_tanh_bound is None else a.gate_tanh_bound * torch.tanh(g / a.gate_tanh_bound)
    if a.up_tanh_bound is not None:
        u = a.up_tanh_bound * torch.tanh(u / a.up_tanh_bound)
    act = lin * torch.sigmoid(a.alpha * g) * (u + a.glu_offset)
    w = scale.unsqueeze(-1)
    (act * w).backward(dact.float())
    act = act.detach()
    return act, act * w, x.grad, (dact.float() * act).sum(-1)


@gfx1250
@pytest.mark.parametrize("I", [3072, 1536])
@pytest.mark.parametrize("linear_beta", [25.0, None])
def test_situ_kernels(I, linear_beta):
    fwd, bwd = _kernels()
    a = GLUActivation.situ(4.0, linear_beta)
    rows = 3 * _BM
    l1, regime = _situ_pool(rows, I, 4.0, 25.0)
    dact = torch.randn(rows, I, device="cuda").bfloat16()
    scale = torch.rand(rows, device="cuda") + 0.05
    ntb = torch.tensor([rows // _BM], dtype=torch.int32, device="cuda")
    act, act_scaled, dx, grad_gate = _reference(l1, dact, scale, a)

    got = {
        "fwd": fwd(l1, ntb, activation=a),
        "fwd scaled": fwd(l1, ntb, scale=scale, activation=a),
    }
    got_dx, got_gg, got_aw = bwd(
        dact, l1, ntb, scale=scale, return_gate=True, return_act_w=True, activation=a
    )
    # the column-tiled variant (no gate reduction) is a different kernel body
    got_dx_only = bwd(dact, l1, ntb, scale=scale, activation=a)
    want = {"fwd": act, "fwd scaled": act_scaled}
    for k, name in enumerate(_REGIMES):
        band = regime == k
        checks = [(t, got[t][band], want[t][band]) for t in got]
        checks += [
            ("bwd dgate", got_dx[band, :I], dx[band, :I]),
            ("bwd dup", got_dx[band, I:], dx[band, I:]),
            ("bwd dx only", got_dx_only[band], dx[band]),
            ("bwd act_w", got_aw[band], act_scaled[band]),
            ("bwd grad_gate", got_gg[band], grad_gate[band]),
        ]
        for tag, g, w in checks:
            _check(f"[{name}] {tag}", g, w)


def test_situ_rejects_hard_clamp():
    with pytest.raises(ValueError):
        activation_constexpr(GLUActivation(gate_tanh_bound=4.0))  # default gate clamp +-10 is still set
    with pytest.raises(ValueError):
        activation_constexpr(GLUActivation.situ()._replace(up_clamp=7.0))


def test_kernels_without_tanh_refuse_situ():
    with pytest.raises(NotImplementedError):
        clamp_only(activation_constexpr(GLUActivation.situ()), "kernel")
    assert len(clamp_only(activation_constexpr(GLUActivation()), "kernel")) == 5


@gfx1250
def test_mxfp8_mega_moe_refuses_situ():
    from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_fp8_impl import (
        glu_form,
    )

    with pytest.raises(NotImplementedError, match="SiLU-SwiGLU"):
        glu_form(GLUActivation.situ())


@gfx1250
@pytest.mark.parametrize("activation", [None, "situ"])
def test_pool_past_4gib(activation):
    """[360448, 6144] bf16 is 4.4 GB: rows past 349,525 are beyond one buffer resource's reach."""
    fwd, bwd = _kernels()
    a = GLUActivation.situ() if activation == "situ" else GLUActivation()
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
