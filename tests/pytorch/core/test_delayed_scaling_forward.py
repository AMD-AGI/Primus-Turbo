###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``ForwardDelayedScalingState``: a delayed-scaling state for a GEMM that casts the input and the weight and never the
output gradient (the tensorwise FP8 forward with an MXFP4 backward of ``gemm_fp8``).

Host only: the states live on the CPU and a forward-only cast is modelled by what the real cast does to them (it raises
the amax of the operands it casts, ``quantize_fp8(..., scale=, amax_out=)``), so no kernel runs. The tests pin down what
the forward-only state relies on in ``DelayedScalingState`` / ``DelayedScaling`` (the nine values of ``_cast_args()``, the
``_ready`` tuple, the waiting list and its poll), so that a change of those fails here.
"""

import copy

import pytest
import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling, DelayedScalingState
from primus_turbo.pytorch.core.delayed_scaling_forward import (
    FORWARD_OPERANDS,
    ForwardDelayedScalingState,
    forward_cast_args,
    make_forward_state,
)
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingStrategy,
    float8_e4m3,
)

CPU = torch.device("cpu")
DELAYED = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
FP8_MAX = torch.finfo(float8_e4m3).max


def _cast(state, x_amax, w_amax):
    """What a forward-only GEMM does with ``state``: cast the input and the weight with the scales it finds there, and
    raise the amax of each to the abs-max of what it cast (the cast kernel does it in place). Returns what it cast
    with, as ``(input scale, weight scale, input ready, weight ready)``."""
    scale_x, scale_w, amax_x, amax_w, ready_x, ready_w = forward_cast_args(state)
    used = (None if scale_x is None else float(scale_x), None if scale_w is None else float(scale_w))
    if amax_x is not None:
        amax_x.copy_(torch.maximum(amax_x, torch.tensor(x_amax)))
    if amax_w is not None:
        amax_w.copy_(torch.maximum(amax_w, torch.tensor(w_amax)))
    return (*used, ready_x, ready_w)


def _scales(state):
    return [float(t) for t in state.scale]


# ── what the forward-only state relies on in #721's classes ─────────────────────────────────────────────────


def test_the_state_contract_is_nine_values_in_three_slots():
    recipe = DelayedScaling()
    state = recipe.make_state(DELAYED, CPU)
    args = state._cast_args()
    assert len(args) == 9  # (3 scales, 3 amaxes, 3 ready flags); forward_cast_args reads 0, 1, 3, 4, 6, 7
    assert len(state.scale) == len(state.amax) == len(state._ready) == 3
    assert all(isinstance(r, bool) for r in state._ready)
    assert isinstance(recipe._waiting, list) and recipe._ready_poll is None


def test_a_plain_state_used_forward_only_never_turns_ready():
    """The behaviour that ``ForwardDelayedScalingState`` exists for: nothing records into the output-gradient slot of a
    state made by ``make_state``, so it waits for ever and every step() after the first starts a host copy and reads it
    back one step later. If the recipe ever learns to leave a slot out, this test fails and the subclass can go."""
    recipe = DelayedScaling()
    states = [recipe.make_state(DELAYED, CPU) for _ in range(3)]
    for step in range(5):
        for s in states:
            _cast(s, 3.0 + step, 0.5)
        recipe.step()
        # the first step() packs and reads the flags back at once; every later one starts a copy and reads it at the next
        assert len(recipe._waiting) == 3 and (recipe._ready_poll is not None) == (step > 0)
    # the two operands that record did turn ready (one step() late), the output gradient never does
    assert [s._ready for s in states] == [(True, True, False)] * 3 and not any(s.ready for s in states)


# ── the forward-only state ───────────────────────────────────────────────────────────────────────────────────


def test_a_forward_state_is_ready_after_the_first_step_and_waits_for_nothing():
    recipe = DelayedScaling()
    states = [make_forward_state(recipe, DELAYED, CPU) for _ in range(3)]
    assert [s._ready for s in states] == [(False, False, True)] * 3 and not any(s.ready for s in states)
    assert all(
        isinstance(s, DelayedScalingState) for s in states
    )  # what gemm_fp8's own isinstance check asks
    log = []
    for step in range(5):
        used = [_cast(s, 3.0 + step, 0.5) for s in states]
        recipe.step()
        log.append(
            (used[0], len(recipe._waiting), recipe._ready_poll is not None, all(s.ready for s in states))
        )
    # step 0 casts dynamically (not ready, scale None-free: the state is registered, so it records), from step 1 on every
    # operand casts with the scale of the previous step's amax, and nothing waits or polls from the first step() on
    assert [(u[2], u[3]) for u, *_ in log] == [(False, False)] + [(True, True)] * 4
    assert [(w, p, r) for _, w, p, r in log] == [(0, False, True)] * 5
    assert [u[0] for u, *_ in log[1:]] == pytest.approx([FP8_MAX / (3.0 + i) for i in range(4)])
    assert [u[1] for u, *_ in log[1:]] == pytest.approx([FP8_MAX / 0.5] * 4)


@pytest.mark.parametrize("amax", [0.037, 1.0, 3.0, 4.0, 5.0, 1234.5])
def test_the_scale_of_the_input_and_the_weight_is_the_one_of_the_recipe_bit_for_bit(amax):
    """The forward state adds no arithmetic: its input and weight scales are what a plain state of the same recipe finds
    from the same amaxes, ``fp8_max / max(amax, 1e-12)``."""
    recipe = DelayedScaling()
    forward = make_forward_state(recipe, DELAYED, CPU)
    plain = recipe.make_state(DELAYED, CPU)
    for s in (forward, plain):
        s.amax[0].fill_(amax)
        s.amax[1].fill_(amax / 3)
    recipe.step()
    assert torch.equal(forward.scale[0], plain.scale[0]) and torch.equal(forward.scale[1], plain.scale[1])
    expected = torch.tensor(FP8_MAX, dtype=torch.float32) / torch.clamp_min(torch.tensor(amax), 1e-12)
    assert torch.equal(forward.scale[0], expected)
    assert forward._ready == (True, True, True)


def test_the_output_gradient_slot_is_never_read_and_never_changes():
    """``forward_cast_args`` takes indices 0, 1, 3, 4, 6 and 7 of ``_cast_args()``. A state whose output-gradient slot holds
    poison casts as one that does not, and the poison stays where it was."""

    class _Guarded(tuple):
        def __getitem__(self, i):
            if i in (2, 5, 8):
                raise AssertionError(f"the output-gradient slot {i} was read")
            return super().__getitem__(i)

        def __iter__(self):
            raise AssertionError("the nine values were iterated, the output-gradient slot with them")

    class _Stub:
        def _cast_args(self):
            return _Guarded(("sx", "sw", "sg", "ax", "aw", "ag", "rx", "rw", "rg"))

    assert forward_cast_args(_Stub()) == ("sx", "sw", "ax", "aw", "rx", "rw")

    def run(poison):
        recipe = DelayedScaling()
        s = make_forward_state(recipe, DELAYED, CPU)
        if poison:
            s.scale[2].fill_(float("nan"))
            s.amax[2].fill_(float("inf"))
        trace = []
        for step in range(4):
            trace.append(_cast(s, 3.0 + step, 0.5))
            recipe.step()
        return s, trace

    clean, clean_trace = run(False)
    poisoned, poisoned_trace = run(True)
    assert clean_trace == poisoned_trace
    assert torch.equal(clean.scale[0], poisoned.scale[0]) and torch.equal(clean.scale[1], poisoned.scale[1])
    assert poisoned._ready == (
        True,
        True,
        True,
    )  # a non-finite amax in the unused slot keeps the scale, not the flag
    assert (
        torch.isnan(poisoned.scale[2]) and clean.scale[2] == 1.0
    )  # step() left the scale of the unused slot alone


def test_an_activation_only_state_for_a_weight_that_carries_its_own_scale():
    recipe = DelayedScaling()
    states = [make_forward_state(recipe, DELAYED, CPU, operands=("input",)) for _ in range(2)]
    assert states[0].operands == ("input",) and states[0]._ready == (False, True, True)
    for _ in range(3):
        for s in states:
            _cast(s, 2.0, 0.0)  # the weight cast does not use this state: its amax is never raised
        recipe.step()
    assert all(s.ready for s in states) and recipe._waiting == []
    assert [_scales(s)[0] for s in states] == pytest.approx([FP8_MAX / 2.0] * 2)
    assert [_scales(s)[1] for s in states] == [1.0, 1.0]  # the weight slot of this state never held a scale


def test_a_state_made_by_the_helper_survives_everything_that_clears_the_flags():
    recipe = DelayedScaling()
    state = make_forward_state(recipe, DELAYED, CPU)

    def one_step(x_amax=3.0):
        _cast(state, x_amax, 0.5)
        recipe.step()

    one_step()
    assert state.ready
    # recipe.reset() / state.reset(): drop the scales and bootstrap again (resume, rollback, warm-up)
    for reset in (recipe.reset, state.reset):
        reset()
        assert state._ready == (False, False, True) and not state.ready
        assert _cast(state, 6.0, 0.5)[2:] == (
            False,
            False,
        )  # casts dynamically until a step() gives it scales
        recipe.step()
        assert state.ready and recipe._waiting == [] and recipe._ready_poll is None
    # a move that starts over from the meta device
    meta_recipe = DelayedScaling()
    meta = make_forward_state(meta_recipe, DELAYED, torch.device("meta"))
    assert meta._ready == (False, False, True)
    meta.to(CPU)
    assert meta._ready == (False, False, True) and meta.device == CPU
    # a deep copy belongs to no recipe and casts dynamically; registered again it is a forward state again
    clone = copy.deepcopy(state)
    assert isinstance(clone, ForwardDelayedScalingState) and not clone._registered
    assert forward_cast_args(clone) == (None, None, None, None, False, False)
    recipe.register(clone)
    assert clone._registered and clone._ready == (False, False, True) and clone.operands == FORWARD_OPERANDS
    for _ in range(2):
        _cast(clone, 2.0, 2.0)
        recipe.step()
    assert clone.ready and recipe._waiting == []
    recipe.drop(clone)
    assert not clone._registered and forward_cast_args(clone)[4:] == (False, False)


def test_non_finite_and_zero_amaxes_keep_the_previous_scale():
    recipe = DelayedScaling()
    s = make_forward_state(recipe, DELAYED, CPU, operands=("input",))
    _cast(s, 4.0, 0.0)
    recipe.step()
    kept = float(s.scale[0])
    assert kept == pytest.approx(FP8_MAX / 4.0)
    for bad in (float("nan"), float("inf"), 0.0):
        _cast(s, bad, 0.0)
        recipe.step()
        assert float(s.scale[0]) == kept
    assert s.ready
    # an operand whose amax was never usable stays not ready and keeps casting dynamically
    fresh = make_forward_state(recipe, DELAYED, CPU, operands=("input",))
    _cast(fresh, 0.0, 0.0)
    recipe.step()
    assert fresh._ready == (False, True, True) and _cast(fresh, 1.0, 0.0)[2] is False


def test_a_ready_operand_that_does_not_record_this_step_has_no_amax():
    recipe = DelayedScaling(refresh_interval=2)
    s = make_forward_state(recipe, DELAYED, CPU)
    for step in range(3):
        _, _, amax_x, amax_w, ready_x, ready_w = forward_cast_args(s)
        if step == 0:
            assert amax_x is not None and amax_w is not None and not ready_x  # step 0 records
        elif step == 1:
            assert (
                ready_x and ready_w and amax_x is None and amax_w is None
            )  # ready, and the interval skips this step
        else:
            assert ready_x and ready_w and amax_x is not None and amax_w is not None
        _cast(s, 2.0, 2.0)
        recipe.step()


def test_the_helper_refuses_what_make_state_refuses_and_a_bad_operand_list():
    recipe = DelayedScaling()
    with pytest.raises(ValueError, match="ScalingStrategy.DELAYED config"):
        make_forward_state(recipe, Float8QuantConfig(), CPU)
    with pytest.raises(TypeError, match="DelayedScaling recipe"):
        make_forward_state(object(), DELAYED, CPU)
    for bad in ((), ("output_gradient",), ("input", "input"), ("input", "grad")):
        with pytest.raises(ValueError, match="non-empty subset"):
            make_forward_state(recipe, DELAYED, CPU, operands=bad)
    with pytest.raises(TypeError, match="collection of names"):
        make_forward_state(recipe, DELAYED, CPU, operands="input")
    assert recipe.states() == []  # nothing was registered by the refusals


def test_the_format_of_the_config_is_kept_for_the_checks_of_gemm_fp8():
    recipe = DelayedScaling()
    s = make_forward_state(
        recipe, Float8QuantConfig(format=Format.E4M3, strategy=ScalingStrategy.DELAYED), CPU
    )
    assert s.format == Format.E4M3 and s.fp8_max[:2] == (FP8_MAX, FP8_MAX)
