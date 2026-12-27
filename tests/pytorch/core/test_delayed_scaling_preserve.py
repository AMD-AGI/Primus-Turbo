###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``preserve_delayed_scaling`` / ``DelayedScalingSnapshot``: a ``DelayedScaling`` recipe evaluated around and put back.

Host only: the states live on the CPU and a cast is modelled by what the real cast does to a state (it raises the amax of
the operand it casts), as in ``test_delayed_scaling_forward.py``, so no kernel runs. The tests pin down what the snapshot
relies on in ``DelayedScaling`` (``_buffers``, ``_repack``, ``_waiting``, ``_ready_poll``, ``_num_steps``,
``_schedule.record``) and in the states (``_ready``, ``_unused``): a change of any of them fails here. The GPU side (the
fused cast raising the amax inside its launch, stream ordering, no host synchronisation, a compiled step) is in
``tests/pytorch/ops/test_fp8_h16_preserve_gfx950.py``.
"""

import copy

import pytest
import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.delayed_scaling_forward import (
    DelayedScalingSnapshot,
    forward_cast_args,
    make_forward_state,
    preserve_delayed_scaling,
)
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingStrategy,
    float8_e4m3,
)

CPU = torch.device("cpu")
DELAYED = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
FP8_MAX = torch.finfo(float8_e4m3).max


def _cast(state, x_amax, w_amax):
    """What a forward-only GEMM does with ``state``: raise the amax of the input and of the weight to the abs-max of what it
    casts, for the operands that record this step (``quantize_fp8(..., scale=, amax_out=)`` does it in place)."""
    _, _, amax_x, amax_w, _, _ = forward_cast_args(state)
    if amax_x is not None:
        amax_x.copy_(torch.maximum(amax_x, torch.tensor(x_amax)))
    if amax_w is not None:
        amax_w.copy_(torch.maximum(amax_w, torch.tensor(w_amax)))


def _capture(recipe, states):
    """Everything ``preserve_delayed_scaling`` promises to bring back, as values that compare with ``==``."""
    return {
        "scale": [bytes(s.detach().numpy().tobytes()) for s, _, _ in recipe._buffers],
        "amax": [bytes(a.detach().numpy().tobytes()) for _, a, _ in recipe._buffers],
        "ready": [s._ready for s in states],
        "unused": [getattr(s, "_unused", None) for s in states],
        "waiting": [(r(), b, row) for r, b, row in recipe._waiting],
        "poll": recipe._ready_poll,
        "num_steps": recipe._num_steps,
        "record": recipe._schedule.record,
    }


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if k == "poll":
            assert a[k] is b[k], "the readiness poll"
        else:
            assert a[k] == b[k], k


def _trained(steps=3, **recipe_args):
    """A recipe with a forward state, an activation-only forward state and a plain state, packed and trained ``steps`` steps."""
    recipe = DelayedScaling(**recipe_args)
    states = [
        make_forward_state(recipe, DELAYED, CPU),
        make_forward_state(recipe, DELAYED, CPU, operands=("input",)),
        recipe.make_state(DELAYED, CPU),
    ]
    for step in range(steps):
        for i, s in enumerate(states):
            _cast(s, 3.0 + step + i, 0.5 if i != 1 else 0.0)
        recipe.step()
    return recipe, states


def _evaluate(states, per_batch_step, recipe, batches=4, big=1000.0):
    """An evaluation: forwards that cast with the scales they find and raise the amaxes, with or without a ``step()`` per batch."""
    for batch in range(batches):
        for i, s in enumerate(states):
            _cast(s, big + batch + i, big / 2 if i != 1 else 0.0)
        if per_batch_step:
            recipe.step()


# ── the snapshot and the restore ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("per_batch_step", [False, True], ids=["casts_only", "step_per_batch"])
def test_an_evaluation_inside_preserve_leaves_every_value_the_recipe_holds_unchanged(per_batch_step):
    recipe, states = _trained()
    before = _capture(recipe, states)
    views = [(t.data_ptr(), t.untyped_storage().data_ptr()) for s in states for t in (*s.scale, *s.amax)]
    with preserve_delayed_scaling(recipe) as snapshot:
        assert isinstance(snapshot, DelayedScalingSnapshot)
        _evaluate(states, per_batch_step, recipe)
        # the evaluation did change the recipe (not vacuous): the raised amaxes, or the scales a step() made from them
        assert _capture(recipe, states) != before
    _same(_capture(recipe, states), before)
    # restored in place: every state's tensors are still the views they were, into the same flat buffers
    assert views == [
        (t.data_ptr(), t.untyped_storage().data_ptr()) for s in states for t in (*s.scale, *s.amax)
    ]
    assert (
        states[0].scale[0].untyped_storage().data_ptr() == recipe._buffers[0][0].untyped_storage().data_ptr()
    )


def test_the_values_come_back_bit_for_bit_including_the_row_padding_and_a_nan():
    recipe, states = _trained()
    scale, amax, _ = recipe._buffers[0]
    amax[0, 1:] = torch.tensor([float("nan"), -0.0, 1e-39])  # padding of the first row, with odd bit patterns
    scale[3, 0] = float("inf")
    before = _capture(recipe, states)
    with preserve_delayed_scaling(recipe):
        scale.fill_(7.0)
        amax.fill_(-1.0)
    _same(_capture(recipe, states), before)


def test_after_an_evaluation_the_next_training_steps_are_those_of_a_run_that_never_evaluated():
    """A run that evaluates (with a ``step()`` per batch or without) and a control that does not, from the same state,
    through the same training steps: every scale, amax, ready flag and waiting entry is the same at every step. The state
    here has a pending promotion in the readiness poll at the entry: ``b`` did not run in the first step, so its operands
    got their scale only in the second update, whose flags the next ``step()`` reads."""

    def run(evaluate, per_batch_step=False):
        recipe = DelayedScaling()
        a = make_forward_state(recipe, DELAYED, CPU)
        b = make_forward_state(recipe, DELAYED, CPU)
        _cast(a, 3.0, 0.5)
        recipe.step()  # packs; b has no usable amax, so it stays waiting
        assert b._ready == (False, False, True)
        _cast(a, 4.0, 0.5)
        _cast(b, 2.0, 1.0)
        recipe.step()  # b's amaxes are usable now, and the flags that say so are a pending poll
        assert recipe._ready_poll is not None and b._ready == (False, False, True)
        if evaluate:
            with preserve_delayed_scaling(recipe):
                _evaluate([a, b], per_batch_step, recipe, batches=3)
        trace = []
        for t in range(4):
            _cast(a, 5.0 + t, 0.5)
            _cast(b, 6.0 + t, 0.5)
            recipe.step()
            trace.append(
                (
                    [bytes(x.numpy().tobytes()) for x in (recipe._buffers[0][0], recipe._buffers[0][1])],
                    a._ready,
                    b._ready,
                    len(recipe._waiting),
                    recipe._ready_poll is not None,
                    recipe._num_steps,
                )
            )
        return trace

    control = run(False)
    assert control[0][2] == (
        True,
        True,
        True,
    )  # the control readies b at the first step: the promotion that was pending
    assert run(True, per_batch_step=False) == control
    assert run(True, per_batch_step=True) == control


def test_a_poll_pending_at_entry_is_the_one_in_place_at_exit_whatever_the_evaluation_did_to_it():
    recipe = DelayedScaling()
    states = [
        recipe.make_state(DELAYED, CPU) for _ in range(2)
    ]  # plain states: the output-gradient slot never readies
    for step in range(3):
        for s in states:
            _cast(s, 3.0 + step, 0.5)
        recipe.step()
    poll, waiting = recipe._ready_poll, list(recipe._waiting)
    assert poll is not None and waiting  # pending at entry
    with preserve_delayed_scaling(recipe):
        _evaluate(states, per_batch_step=True, recipe=recipe, batches=3)
        assert (
            recipe._ready_poll is not poll
        )  # the evaluation's step() read the entry poll and started its own
    assert recipe._ready_poll is poll and recipe._waiting == waiting


def test_a_poll_started_inside_never_survives_the_restore_and_would_ready_an_operand_whose_scale_is_one():
    def run(leave_the_evaluations_poll):
        recipe = DelayedScaling()
        a = make_forward_state(recipe, DELAYED, CPU)
        b = make_forward_state(recipe, DELAYED, CPU)
        _cast(a, 3.0, 0.5)
        recipe.step()  # b did not run: not ready, scale 1, nothing pending (the packing step read its flags at once)
        assert b._ready == (False, False, True) and recipe._ready_poll is None and float(b.scale[0]) == 1.0
        with preserve_delayed_scaling(recipe):
            _cast(a, 4.0, 0.5)
            _cast(b, 2.0, 1.0)
            recipe.step()  # the evaluation gives b a scale and starts a poll that says so
            inside_poll = recipe._ready_poll
            assert inside_poll is not None and float(b.scale[0]) == pytest.approx(FP8_MAX / 2.0)
        assert recipe._ready_poll is None and b._ready == (False, False, True) and float(b.scale[0]) == 1.0
        if leave_the_evaluations_poll:  # what a restore that kept the evaluation's poll would leave behind
            recipe._ready_poll = inside_poll
        _cast(a, 4.0, 0.5)  # a training step that does not run b
        recipe.step()
        return b._ready, float(b.scale[0])

    assert run(False) == (
        (False, False, True),
        1.0,
    )  # b still casts dynamically until a step gives it a real scale
    assert run(True) == ((True, True, True), 1.0)  # the hazard: ready, and casting with the initial scale 1


def test_the_flags_the_unused_slots_and_the_waiting_list_of_a_forward_state_come_back():
    recipe = DelayedScaling()
    s = make_forward_state(recipe, DELAYED, CPU, operands=("input",))
    other = make_forward_state(recipe, DELAYED, CPU)
    _cast(other, 3.0, 0.5)  # s did not run: not ready
    recipe.step()
    assert s._ready == (False, True, True) and s._unused == (False, True, True) and len(recipe._waiting) == 1
    before = _capture(recipe, [s, other])
    with preserve_delayed_scaling(recipe):
        for _ in range(3):  # the evaluation runs s and readies its input operand
            _cast(s, 2.0, 0.0)
            _cast(other, 3.0, 0.5)
            recipe.step()
        assert s._ready == (True, True, True) and recipe._waiting == []
        s._unused = (False, False, True)  # even the mask itself is put back
        s._ready = (True, False, True)
    assert s._ready == (False, True, True) and s._unused == (False, True, True)
    _same(_capture(recipe, [s, other]), before)


def test_the_step_count_and_the_refresh_schedule_are_put_back():
    recipe, states = _trained(steps=3, refresh_interval=2)
    before = _capture(recipe, states)
    assert before["num_steps"] == 3 and before["record"] is False  # the next step does not record
    with preserve_delayed_scaling(recipe):
        _evaluate(states, per_batch_step=True, recipe=recipe, batches=3)
        assert recipe._num_steps == 6
    _same(_capture(recipe, states), before)
    # and the cadence goes on from there: step 3 skips the amaxes, step 4 records
    _, _, amax_x, _, _, _ = forward_cast_args(states[0])
    assert amax_x is None
    recipe.step()
    assert forward_cast_args(states[0])[2] is not None


def test_an_exception_in_the_block_restores_and_propagates():
    recipe, states = _trained()
    before = _capture(recipe, states)
    with pytest.raises(KeyError, match="boom"):
        with preserve_delayed_scaling(recipe):
            _evaluate(states, per_batch_step=True, recipe=recipe, batches=2)
            raise KeyError("boom")
    _same(_capture(recipe, states), before)


def test_a_snapshot_is_independent_of_the_buffers_and_can_restore_again_and_blocks_nest():
    recipe, states = _trained()
    outer_before = _capture(recipe, states)
    with preserve_delayed_scaling(recipe) as outer:
        _evaluate(states, per_batch_step=True, recipe=recipe, batches=2)
        inner_before = _capture(recipe, states)
        with preserve_delayed_scaling(recipe):
            _evaluate(states, per_batch_step=True, recipe=recipe, batches=3)
        _same(_capture(recipe, states), inner_before)
        recipe._buffers[0][1].fill_(9.0)  # the saved copy is not a view of the buffer
        outer.restore()
        _same(_capture(recipe, states), outer_before)
        _evaluate(states, per_batch_step=False, recipe=recipe, batches=1)
        outer.restore()  # again, to the same point
        _same(_capture(recipe, states), outer_before)
    _same(_capture(recipe, states), outer_before)


def test_a_recipe_with_no_state_and_a_deep_copy_of_a_state_are_fine():
    empty = DelayedScaling()
    with preserve_delayed_scaling(empty):
        pass
    recipe, states = _trained()
    clone = copy.deepcopy(
        states[0]
    )  # belongs to no recipe: casts dynamically and is not part of the snapshot
    before = _capture(recipe, states)
    with preserve_delayed_scaling(recipe):
        _cast(clone, 99.0, 99.0)
        assert forward_cast_args(clone) == (None, None, None, None, False, False)
        _evaluate(states, per_batch_step=True, recipe=recipe, batches=2)
    _same(_capture(recipe, states), before)


# ── what it refuses ──────────────────────────────────────────────────────────────────────────────────────


def test_it_refuses_states_that_are_not_packed_yet_and_what_is_not_a_recipe():
    recipe = DelayedScaling()
    make_forward_state(recipe, DELAYED, CPU)
    with pytest.raises(RuntimeError, match="not packed"):
        with preserve_delayed_scaling(recipe):
            pytest.fail("the block must not run")
    recipe.step()  # packs
    with preserve_delayed_scaling(recipe):
        pass
    with pytest.raises(TypeError, match="DelayedScaling recipe"):
        preserve_delayed_scaling(object()).__enter__()
    with pytest.raises(TypeError, match="DelayedScaling recipe"):
        DelayedScalingSnapshot(DELAYED)


CHANGES = ["make", "register", "drop", "reset", "move", "make_then_step"]


def _bytes(tensors):
    return [bytes(t.detach().numpy().tobytes()) for t in tensors]


@pytest.mark.parametrize("change", CHANGES)
def test_it_refuses_to_restore_a_recipe_whose_states_changed_in_the_block_and_writes_nothing_back(change):
    """``make_then_step`` is the one that no ``_repack`` flag shows: a state made in the block and then a ``step()`` in the
    block, which packs the recipe again into new flat buffers and so consumes ``_repack``. Only the buffers' identity says the
    layout changed. For every change: what the evaluation left in the buffers the snapshot was made of, and the step count and
    the readiness poll it left, are what is there after the refusal. A restore that wrote the saved values back first and then
    raised would leave the saved ones."""
    recipe, states = _trained()
    extra = copy.deepcopy(states[0])
    old_buffers = [t for scale, amax, _ in recipe._buffers for t in (scale, amax)]
    entry = _bytes(old_buffers)
    with pytest.raises(RuntimeError, match="cannot be restored"):
        with preserve_delayed_scaling(recipe):
            _evaluate(states, per_batch_step=True, recipe=recipe, batches=2)
            if change == "make":
                make_forward_state(recipe, DELAYED, CPU)
            elif change == "register":
                recipe.register(extra)
            elif change == "drop":
                recipe.drop(states[2])
            elif change == "reset":
                states[0].reset()
            elif change == "move":
                states[0].to(torch.device("meta"))
            else:
                make_forward_state(recipe, DELAYED, CPU)
                recipe.step()
                assert not recipe._repack  # packed again: the flag that the other changes leave is gone
            left = (_bytes(old_buffers), recipe._num_steps, recipe._ready_poll)
            assert left[0] != entry, (
                "the evaluation must have changed the buffers, or the test proves nothing"
            )
    assert recipe._repack == (change != "make_then_step")
    assert (_bytes(old_buffers), recipe._num_steps) == left[:2]
    assert recipe._ready_poll is left[2]


def test_a_failed_restore_does_not_hide_the_exception_of_the_block():
    recipe, states = _trained()
    with pytest.raises(RuntimeError, match="cannot be restored") as info:
        with preserve_delayed_scaling(recipe):
            make_forward_state(recipe, DELAYED, CPU)
            raise ValueError("the evaluation failed")
    assert isinstance(info.value.__context__, ValueError)
