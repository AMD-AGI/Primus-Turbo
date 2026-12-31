###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FlyDSL backward of Muse Spark's centered norm and gated residual regions (gfx950, gfx1250) against the eager formulas
of Primus's ``compiled_norms`` (fp32 math, the same roundings): the input gradients within one bf16 rounding step,
the weight gradients added into an fp32 ``main_grad`` that already holds a value."""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250

pytestmark = pytest.mark.gfx1250

if not (is_gfx950() or is_gfx1250()):
    pytest.skip("gfx950 / gfx1250 kernels", allow_module_level=True)

from primus_turbo.flydsl.normalization.muse_norm_bwd_kernel import (  # noqa: E402
    muse_centered_norm_bwd_accum,
    muse_gated_residual_bwd_accum,
    muse_norm_bwd_supported,
)

EPS = 1e-6
BF = torch.bfloat16


def _rms_bwd32(n32, r, gn32):
    return r * (gn32 - n32 * (gn32 * n32).mean(-1, keepdim=True))


def _add_into(main, grad32, param_dtype):
    main.add_(grad32.to(param_dtype).to(main.dtype))


def _centered_ref(x, gain, g, eps, main, param_dtype):
    x32 = x.float()
    r = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    n32 = x32 * r
    g32 = g.float()
    _add_into(main, (g32 * n32).reshape(-1, x.shape[-1]).sum(0), param_dtype)
    return _rms_bwd32(n32, r, g32 * gain).to(x.dtype)


def _gated_ref(branch, residual, gate, post_gain, g, temperature, eps, gate_main, post_main, post_dtype=None):
    rs = lambda t: t.reshape(-1, t.shape[-1]).sum(0)  # noqa: E731
    b32 = branch.float()
    u32 = b32 if post_gain is None else (b32 * post_gain).to(branch.dtype).float()
    r = torch.rsqrt(u32.pow(2).mean(-1, keepdim=True) + eps)
    n32 = u32 * r
    post32 = n32.to(branch.dtype).float()
    w = gate.float() / temperature
    beta, sm = torch.sigmoid(w), torch.sigmoid(-w)
    q = sm * (1.0 + beta)
    alpha = torch.sqrt(torch.clamp(q, min=1e-3))
    g32 = g.float()
    d_residual = (alpha * g32).to(residual.dtype)
    d_alpha, d_beta = rs(g32 * residual.float()), rs(g32 * post32)
    d_q = torch.where(q >= 1e-3, d_alpha * 0.5 / alpha, torch.zeros_like(alpha))
    d_w = (d_beta + d_q * sm) * beta * (1.0 - beta) - d_q * (1.0 + beta) * sm * (1.0 - sm)
    _add_into(gate_main, d_w / temperature, gate.dtype)
    d_u32 = _rms_bwd32(n32, r, (beta * g32).to(branch.dtype).float())
    if post_gain is None:
        return d_u32.to(branch.dtype), d_residual
    d_u32 = d_u32.to(branch.dtype).float()
    _add_into(post_main, rs(d_u32 * b32), post_dtype)
    return (d_u32 * post_gain).to(branch.dtype), d_residual


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _inputs(rows, h, seed, gate_dtype=BF):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x, res, g = (torch.randn(rows, h, device="cuda", generator=gen).to(BF) for _ in range(3))
    gain = (1 + 0.1 * torch.randn(h, device="cuda", generator=gen)).float()
    gate = (0.5 * torch.randn(h, device="cuda", generator=gen)).to(gate_dtype)
    return x, res, g, gain, gate


@pytest.mark.parametrize("rows,h", [(256, 4096), (512, 8192), (4096, 8192)])
def test_centered_norm_bwd(rows, h):
    x, _, g, gain, _ = _inputs(rows, h, 0)
    assert muse_norm_bwd_supported(x)
    m_ref = torch.full((h,), 0.5, device="cuda")
    m = m_ref.clone()
    dx_ref = _centered_ref(x, gain, g, EPS, m_ref, BF)
    dx = muse_centered_norm_bwd_accum(x, gain, g, EPS, m, BF)
    torch.testing.assert_close(dx.float(), dx_ref.float(), atol=2e-2, rtol=1e-2)
    assert _rel(m - 0.5, m_ref - 0.5) < 1e-3


@pytest.mark.parametrize("rows,h", [(256, 4096), (512, 8192), (4096, 8192)])
@pytest.mark.parametrize("post", [False, True])
@pytest.mark.parametrize("gate_dtype", [torch.float32, BF])  # Muse Spark keeps the gate fp32
def test_gated_residual_bwd(rows, h, post, gate_dtype):
    x, res, g, gain, gate = _inputs(rows, h, 1, gate_dtype)
    post_gain = gain if post else None
    gm_ref, pm_ref = torch.full((h,), 0.25, device="cuda"), torch.full((h,), 0.5, device="cuda")
    gm, pm = gm_ref.clone(), pm_ref.clone()
    args = lambda a, b: (x, res, gate, post_gain, g, 1.0, EPS, a, b if post else None, BF if post else None)  # noqa: E731
    db_ref, dr_ref = _gated_ref(*args(gm_ref, pm_ref))
    db, dr = muse_gated_residual_bwd_accum(*args(gm, pm))
    torch.testing.assert_close(db.float(), db_ref.float(), atol=2e-2, rtol=1e-2)
    assert torch.equal(dr, dr_ref)
    assert _rel(gm - 0.25, gm_ref - 0.25) < 1e-3
    if post:
        assert _rel(pm - 0.5, pm_ref - 0.5) < 1e-3


def test_supported():
    assert not muse_norm_bwd_supported(torch.zeros(16, 4000, device="cuda", dtype=BF))
    assert not muse_norm_bwd_supported(torch.zeros(10, 8192, device="cuda", dtype=BF))
    assert not muse_norm_bwd_supported(torch.zeros(16, 8192, device="cuda", dtype=torch.float32))
