###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 FlyDSL soft-capped cross entropy (statistics + gradient, soft-cap tables in LDS) against the Triton
kernels it replaces in Primus (``tests/pytorch/ref/muse_softcap_ce_ref.py``): bit for bit."""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx1250

pytestmark = pytest.mark.gfx1250

if not is_gfx1250():
    pytest.skip("gfx1250 kernels", allow_module_level=True)

import primus_turbo.pytorch.kernels.cross_entropy.muse_softcap_ce_impl  # noqa: E402,F401
from primus_turbo.pytorch.kernels.cross_entropy.muse_softcap_ce_impl import (  # noqa: E402
    muse_softcap_ce_supported,
)
from tests.pytorch.ref import muse_softcap_ce_ref as ref  # noqa: E402

DEV = torch.device("cuda")
MULT = 0.17677669529663687
IGNORE = -100
OPS = torch.ops.primus_turbo


def _bits(t):
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _tables(cap):
    tz = ref.tz_table(MULT, cap, DEV)
    half = ref.t3_half(tz)
    if half is None:
        pytest.skip(f"t3 is not odd for cap {cap} on this build")
    return ref.z_table(MULT, cap, DEV), tz, half


def _inputs(rows, vocab, scale, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(rows, vocab, device=DEV, generator=gen) * scale).bfloat16()
    y = torch.randint(0, vocab, (rows,), device=DEV, generator=gen)
    y[::7] = IGNORE
    y[1] = vocab - 1
    y[2] = vocab + 3  # out of range, not ignored: loss +inf, no target column
    up = torch.randn(rows, device=DEV, generator=gen)
    return x, y, up


def _run_both(x, y, up, cap, round_once, zero_ignored, round_dt=True):
    zt, tz, half = _tables(cap)
    st_ref, loss_ref = ref.stats_ref(x, zt, y, IGNORE)
    dx_ref = x.clone()
    ref.grad_ref(dx_ref, tz, y, st_ref, up, MULT, cap, IGNORE, round_once, zero_ignored, round_dt)
    st, loss = OPS.muse_softcap_ce_stats(x, zt, y, IGNORE)
    dx = x.clone()
    OPS.muse_softcap_ce_grad(dx, half, y, st, up, MULT, cap, IGNORE, round_once, zero_ignored, round_dt)
    return (st, loss, dx), (st_ref, loss_ref, dx_ref)


def _assert_bitwise(got, want):
    for name, a, b in zip(("stats", "loss", "dx"), got, want):
        diff = (_bits(a) != _bits(b)).nonzero()
        assert diff.numel() == 0, f"{name}: {diff.shape[0]} elements differ, first at {diff[:4].tolist()}"


@pytest.mark.parametrize("round_once, zero_ignored", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("cap", [20.0, 30.0, 32.0, 1.0])
@pytest.mark.parametrize("scale", [2.0, 300.0])
def test_muse_shape_bitwise(scale, cap, round_once, zero_ignored):
    x, y, up = _inputs(48, 202112, scale)
    assert muse_softcap_ce_supported(x, cap)
    _assert_bitwise(*_run_both(x, y, up, cap, round_once, zero_ignored))


@pytest.mark.parametrize("vocab", [32768, 32768 + 16, 65536, 100000])
@pytest.mark.parametrize("round_dt", [True, False])
def test_other_widths_bitwise(vocab, round_dt):
    x, y, up = _inputs(37, vocab, 50.0, seed=vocab)
    _assert_bitwise(*_run_both(x, y, up, 20.0, False, False, round_dt))


def test_extreme_logits_and_ignored_rows():
    x, y, up = _inputs(24, 202112, 50.0, seed=3)
    x[0] = float("inf")
    x[1] = float("-inf")
    x[3, ::3] = 3e38
    x[4, 7] = 1e30  # one dominant logit: the row's sum rounds to 1
    x[5] = 0.0
    x[6, ::2] = -0.0
    x[8] = torch.finfo(torch.bfloat16).tiny
    y[10:20] = IGNORE
    up[11] = float("inf")  # an ignored row's gradient: +0 with zero_ignored, else 0 * inf
    up[12] = -2.0
    for round_once, zero_ignored in [(False, False), (True, True)]:
        _assert_bitwise(*_run_both(x, y, up, 20.0, round_once, zero_ignored))


def test_all_rows_ignored():
    x, y, up = _inputs(16, 65536, 2.0, seed=5)
    y.fill_(IGNORE)
    (st, loss, dx), want = _run_both(x, y, up, 20.0, True, True)
    _assert_bitwise((st, loss, dx), want)
    assert not loss.any() and not dx.float().any()


def test_persistent_rows_beyond_the_grid():
    rows = 4 * torch.cuda.get_device_properties(DEV).multi_processor_count + 5
    x, y, up = _inputs(rows, 32768, 10.0, seed=7)
    _assert_bitwise(*_run_both(x, y, up, 20.0, False, False))


def test_supported():
    x = torch.empty(4, 202112, device=DEV, dtype=torch.bfloat16)
    assert muse_softcap_ce_supported(x, 20.0)
    assert not muse_softcap_ce_supported(torch.empty(4, 50257, device=DEV, dtype=torch.bfloat16), 20.0)
    assert not muse_softcap_ce_supported(torch.empty(4, 202104, device=DEV, dtype=torch.bfloat16), 20.0)
    assert not muse_softcap_ce_supported(torch.empty(4, 16384, device=DEV, dtype=torch.bfloat16), 20.0)
    assert not muse_softcap_ce_supported(x.float(), 20.0)
    assert not muse_softcap_ce_supported(x, 64.0)
    assert not muse_softcap_ce_supported(x, 0.0)
    flat = torch.empty(4 * 202112 + 1, device=DEV, dtype=torch.bfloat16)
    assert not muse_softcap_ce_supported(flat[1:].view(4, 202112), 20.0)


def test_ops_reject_what_the_kernels_do_not_take():
    zt, _, half = _tables(20.0)
    y = torch.zeros(4, dtype=torch.int64, device=DEV)
    with pytest.raises(ValueError):
        OPS.muse_softcap_ce_stats(torch.empty(4, 5000, device=DEV, dtype=torch.bfloat16), zt, y, IGNORE)
    with pytest.raises(ValueError):
        OPS.muse_softcap_ce_stats(torch.empty(4, 32768, device=DEV, dtype=torch.bfloat16), half, y, IGNORE)
    with pytest.raises(ValueError):
        OPS.muse_softcap_ce_stats(torch.empty(3, 32768, device=DEV, dtype=torch.bfloat16), zt, y, IGNORE)


def test_opcheck():
    zt, _, half = _tables(20.0)
    x, y, up = _inputs(8, 32768, 10.0, seed=11)
    torch.library.opcheck(OPS.muse_softcap_ce_stats.default, (x, zt, y, IGNORE))
    st, _ = OPS.muse_softcap_ce_stats(x, zt, y, IGNORE)
    torch.library.opcheck(
        OPS.muse_softcap_ce_grad.default, (x.clone(), half, y, st, up, MULT, 20.0, IGNORE, True, False, True)
    )


def test_torch_compile_fullgraph_is_bitwise_eager():
    zt, _, half = _tables(20.0)
    x, y, up = _inputs(16, 202112, 50.0, seed=13)

    def step(x, zt, half, y, up):
        st, loss = OPS.muse_softcap_ce_stats(x, zt, y, IGNORE)
        OPS.muse_softcap_ce_grad(x, half, y, st, up, MULT, 20.0, IGNORE, False, False, True)
        return loss

    x_eager, x_comp = x.clone(), x.clone()
    loss_eager = step(x_eager, zt, half, y, up)
    torch._dynamo.reset()
    loss_comp = torch.compile(step, fullgraph=True)(x_comp, zt, half, y, up)
    assert torch.equal(_bits(loss_comp), _bits(loss_eager))
    assert torch.equal(_bits(x_comp), _bits(x_eager))
