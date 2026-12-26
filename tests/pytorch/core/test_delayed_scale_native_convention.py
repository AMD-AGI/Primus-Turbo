###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``DelayedScaling``'s scale against the convention of the FlyDSL dual quantizer's own delayed update, on the host.

The recipe finds ``scale = 448 / max(amax, 1e-12)`` and a cast multiplies by it; its ``scale_inv`` is ``1 / scale``. The
fused FlyDSL quantizer (``flydsl_quant_fp8_mxfp4_dual_delayed``) keeps ``scale_inv = max(amax, 1e-12) * fl(1 / 448)`` and
casts with ``1 / scale_inv``. Both are float32 and both are correct roundings of the same real number up to the error of
their two or three operations, so they are not always the same float. This file enumerates every positive normal bfloat16
abs-max (the whole domain of an activation's amax: a tensor's abs-max is one of its own bf16 values) and pins what the two
conventions disagree on: never by more than 2 ulp, and by the counts below (a change of them means a formula moved).

The recipe's side is the recipe itself: every abs-max is recorded into a state made by ``DelayedScaling.make_state`` and turned
into a scale by ``DelayedScaling.step()``. The dual quantizer's side is the formula of its finalize kernel (``_build_amax_s2``),
which has no host entry point. Pure float32 arithmetic on the CPU (IEEE round to nearest); no kernel and no GPU.

Of the 32,512 amax values, 11,021 lie below the 1e-12 floor, where both conventions clamp to the same value; the amax values
an activation or a weight can actually have are the 21,491 at or above it, so the 11,585 cast multipliers and the 12,260
``scale_inv`` that differ are counted over those, not over all 32,512.
"""

import pytest
import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingStrategy

F32 = torch.float32
FP8_MAX = 448.0

# every positive normal bf16 (exponent 1..254) as a float32: the abs-max an activation can have
ALL_AMAX = (torch.arange(0x0080, 0x7F80, dtype=torch.int32) << 16).view(F32)
_ONE = torch.tensor(1.0, dtype=F32)
_INV448 = _ONE / torch.tensor(448.0, dtype=F32)


def _ulp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.view(torch.int32).to(torch.int64) - b.view(torch.int32).to(torch.int64)).abs()


def _recipe(amax: torch.Tensor):
    """The recipe's scale for each abs-max in ``amax``, and the ``scale_inv`` the GEMM reads.

    Each value is recorded into a slot of a state made by ``DelayedScaling.make_state`` (three slots per state) and
    ``DelayedScaling.step()`` turns them into scales; the GEMM's ``scale_inv`` is ``1 / scale`` (what the cast of
    ``quantize_fp8`` writes)."""
    recipe = DelayedScaling()
    config = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)  # E4M3: 448 for the three slots
    n = amax.numel()
    states = [recipe.make_state(config, torch.device("cpu")) for _ in range((n + 2) // 3)]
    flat = torch.cat(
        [amax, torch.zeros(3 * len(states) - n, dtype=F32)]
    )  # a zero amax keeps its slot's scale 1
    for i, state in enumerate(states):
        for j in range(3):
            state.amax[j].fill_(flat[3 * i + j])
    recipe.step()
    scale = torch.stack([t for state in states for t in state.scale])[:n].clone()
    return scale, _ONE / scale


@pytest.fixture(scope="module")
def recipe_all():
    """``(scale, scale_inv)`` of the recipe for every amax of ``ALL_AMAX``, made once."""
    return _recipe(ALL_AMAX)


def _flydsl_dual(amax: torch.Tensor):
    """The dual quantizer's finalize (``_build_amax_s2``) and cast: ``scale_inv = amax * fl(1/448)``, multiplier ``1 / scale_inv``."""
    scale_inv = torch.clamp(amax, min=1e-12) * _INV448
    return _ONE / scale_inv, scale_inv


def test_the_domain_is_every_positive_normal_bf16():
    assert ALL_AMAX.numel() == 32512
    assert ALL_AMAX[0].item() == 2.0**-126 and torch.isfinite(ALL_AMAX).all()
    assert int((ALL_AMAX >= 1e-12).sum()) == 21491  # the amax values that are not clamped by the floor


def test_the_recipe_scale_is_448_over_the_clamped_amax(recipe_all):
    """The recipe's own scales are the float32 ``448 / max(amax, 1e-12)`` that the other tests compare against."""
    scale, _ = recipe_all
    expected = torch.tensor(FP8_MAX, dtype=F32) / torch.clamp(ALL_AMAX, min=1e-12)
    assert torch.equal(scale, expected)


def test_the_two_conventions_differ_by_at_most_two_ulp_over_the_whole_amax_domain(recipe_all):
    mult_n, si_n = _flydsl_dual(ALL_AMAX)
    mult_r, si_r = recipe_all
    for name, a, b in (("cast multiplier", mult_n, mult_r), ("scale_inv", si_n, si_r)):
        assert _ulp(a, b).max().item() <= 2, f"the {name} of the two conventions differs by more than 2 ulp"
    # measured on the CPU, written down so that a change of either formula is seen
    assert int((_ulp(mult_n, mult_r) != 0).sum()) == 11585
    assert int((_ulp(si_n, si_r) != 0).sum()) == 12260
    hist = [int((_ulp(mult_n, mult_r) == k).sum()) for k in range(4)]
    assert hist == [20927, 11081, 504, 0]
    # all of the differences are at or above the floor, where the amax is not clamped: 11,585 and 12,260 of the 21,491
    reachable = ALL_AMAX >= 1e-12
    assert int((_ulp(mult_n, mult_r)[reachable] != 0).sum()) == 11585
    assert int((_ulp(si_n, si_r)[reachable] != 0).sum()) == 12260


def test_against_the_eager_division_by_448_the_cast_multiplier_is_within_one_ulp(recipe_all):
    """The eager arithmetic a Python caller writes (``amax / 448``), not the kernel's multiply by ``fl(1/448)``."""
    si_eager = torch.clamp(ALL_AMAX, min=1e-12) / torch.tensor(FP8_MAX, dtype=F32)
    mult_eager = _ONE / si_eager
    mult_r, si_r = recipe_all
    assert _ulp(mult_eager, mult_r).max().item() <= 1
    assert _ulp(si_eager, si_r).max().item() <= 1


def test_the_recipes_scale_of_an_amax_is_the_cast_multiplier_of_its_reciprocal_up_to_one_rounding(recipe_all):
    """``scale_inv = 1 / scale`` and ``1 / scale_inv`` are within one ulp of ``scale``: the GEMM's dequantization and the cast
    stay consistent with each other inside the recipe's own convention."""
    scale, scale_inv = recipe_all
    assert _ulp(_ONE / scale_inv, scale).max().item() <= 1


@pytest.mark.parametrize("amax", [0.0, float("nan"), float("inf")])
def test_a_degenerate_amax_gives_the_recipe_no_new_scale(amax):
    """``step()`` keeps the previous scale for an amax that is 0, NaN or Inf (the flydsl convention would turn it into a
    scale of 4.5e14, NaN or 0): the recipe's own rule, from its source, not a property of the formula above."""
    from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
    from primus_turbo.pytorch.core.delayed_scaling_forward import make_forward_state
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScalingStrategy,
    )

    config = Float8QuantConfig(
        strategy=ScalingStrategy.DELAYED, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2
    )
    recipe = DelayedScaling()
    state = make_forward_state(recipe, config, torch.device("cpu"))
    state.amax[0].fill_(4.0)
    state.amax[1].fill_(2.0)
    recipe.step()
    assert state.scale[0].item() == 112.0 and state.scale[1].item() == 224.0
    state.amax[0].fill_(amax)
    state.amax[1].fill_(1.0)
    recipe.step()
    assert state.scale[0].item() == 112.0  # kept
    assert state.scale[1].item() == 448.0  # a usable amax moves it
    assert state._ready == (True, True, True)
