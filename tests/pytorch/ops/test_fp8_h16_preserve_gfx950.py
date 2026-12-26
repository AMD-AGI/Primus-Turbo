###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``preserve_delayed_scaling`` around an evaluation that runs the tensorwise FP8 forward with an MXFP4 H16 backward on a gfx950 GPU.

The casts of this route raise the recipe's amax inside their own launch (the fused dual kernel folds it with an atomic max; the
HIP cast of a forward without a backward does the same), so a restore has to be ordered after them: the snapshot and the
restore are device copies on the current stream. Checked here, with ``gemm_fp8`` and states that the recipe has packed:

  - an evaluation, with and without a ``recipe.step()`` per batch, through the fused cast (a forward whose inputs need a gradient)
    and through the HIP cast (no gradient): scale, amax and ready flags come back bit for bit, and the recipe then trains exactly
    as a control that never evaluated, also when the evaluation is compiled and when the training steps are;
  - a readiness poll pending at the entry, whose promotion the evaluation's own ``step()`` consumes, is back in place at the exit;
  - snapshot and restore enqueue device copies and read nothing back (the CUDA sync debug mode would raise), and on a side stream
    the whole round trip is ordered after the casts that stream launched.
"""

import contextlib

import pytest
import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.delayed_scaling_forward import (
    DelayedScalingSnapshot,
    make_forward_state,
    preserve_delayed_scaling,
)
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, Format, ScalingStrategy
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.ops import gemm_fp8

GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
pytestmark = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

BF16 = torch.bfloat16
F4 = Format.E2M1_X2
H16 = Float8QuantConfig(strategy=ScalingStrategy.DELAYED, dgrad_format=F4, wgrad_format=F4)
M, N, K = 300, 512, 1024


def _operands(seed, amp, requires_grad):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(M, K, device="cuda", dtype=BF16, generator=g) * amp).requires_grad_(requires_grad)
    w = (torch.randn(N, K, device="cuda", dtype=BF16, generator=g) * 0.05 * amp).requires_grad_(requires_grad)
    grad = torch.randn(M, N, device="cuda", dtype=BF16, generator=g)
    return x, w, grad


def _train(fn, recipe, states, step, only=None):
    """One training step: a forward and a backward through each state's GEMM (``only``: just those states), then ``step()``."""
    for i, state in enumerate(states):
        if only is not None and i not in only:
            continue
        x, w, grad = _operands(100 * step + i, 1.0 + step, True)
        fn(x, w, trans_b=True, config=H16, scaling_state=state).backward(grad)
    recipe.step()


def _evaluate(fn, recipe, states, mode, per_batch_step, batches=3):
    """An evaluation with data far above the training's: ``fused`` is a forward whose operands need a gradient (the fused dual
    cast raises the amax in its launch), ``hip`` one without (``quantize_fp8``'s own cast does)."""
    for batch in range(batches):
        for i, state in enumerate(states):
            x, w, _ = _operands(900 + 10 * batch + i, 60.0, mode == "fused")
            if mode == "fused":
                fn(
                    x, w, trans_b=True, config=H16, scaling_state=state
                )  # forward only: the backward never runs
            else:
                with torch.no_grad():
                    fn(x, w, trans_b=True, config=H16, scaling_state=state)
        if per_batch_step:
            recipe.step()


def _bits(t):
    return t.view(torch.int32)


def _capture(recipe, states):
    return {
        "scale": [s.clone() for s, _, _ in recipe._buffers],
        "amax": [a.clone() for _, a, _ in recipe._buffers],
        "ready": [s._ready for s in states],
        "waiting": [
            (b, row) for _, b, row in recipe._waiting
        ],  # the states of two recipes are never the same objects
        "poll": recipe._ready_poll,
        "num_steps": recipe._num_steps,
    }


def _assert_same(a, b, poll=True):
    for key in ("scale", "amax"):
        assert len(a[key]) == len(b[key])
        for u, v in zip(a[key], b[key]):
            assert torch.equal(_bits(u), _bits(v)), f"{key} differs bitwise"
    assert a["ready"] == b["ready"] and a["waiting"] == b["waiting"] and a["num_steps"] == b["num_steps"]
    if poll:
        assert a["poll"] is b["poll"], "the readiness poll"


def _differs(a, b):
    return any(not torch.equal(_bits(u), _bits(v)) for k in ("scale", "amax") for u, v in zip(a[k], b[k]))


def _setup(n_states=2):
    recipe = DelayedScaling()
    states = [make_forward_state(recipe, H16, "cuda") for _ in range(n_states)]
    return recipe, states


@pytest.mark.parametrize("per_batch_step", [False, True], ids=["casts_only", "step_per_batch"])
@pytest.mark.parametrize("mode", ["fused", "hip"])
def test_an_evaluation_inside_preserve_leaves_scale_amax_and_ready_bitwise_unchanged(mode, per_batch_step):
    recipe, states = _setup()
    for step in range(3):
        _train(gemm_fp8, recipe, states, step)
    assert all(s.ready for s in states)
    # registered and packed: every state's tensors are views of the recipe's flat buffers
    flat_scale, flat_amax, _ = recipe._buffers[0]
    assert states[0].scale[0].untyped_storage().data_ptr() == flat_scale.untyped_storage().data_ptr()
    assert states[0].amax[1].untyped_storage().data_ptr() == flat_amax.untyped_storage().data_ptr()
    before = _capture(recipe, states)
    # a control that never evaluates, from the same training steps
    control, control_states = _setup()
    for step in range(3):
        _train(gemm_fp8, control, control_states, step)
    with preserve_delayed_scaling(recipe):
        _evaluate(gemm_fp8, recipe, states, mode, per_batch_step)
        assert _differs(_capture(recipe, states), before), (
            "the evaluation must change the recipe, or the test proves nothing"
        )
    # no synchronisation between the last evaluation launch and the comparison below is needed: the restore is ordered after it
    _assert_same(_capture(recipe, states), before)
    for step in range(3, 5):  # the recipe trains on as if it had never evaluated
        _train(gemm_fp8, recipe, states, step)
        _train(gemm_fp8, control, control_states, step)
        _assert_same(_capture(recipe, states), _capture(control, control_states), poll=False)


def test_a_compiled_training_step_and_a_compiled_evaluation_around_preserve():
    compiled = torch.compile(gemm_fp8, fullgraph=True)

    def run(evaluate):
        torch._dynamo.reset()
        recipe, states = _setup(n_states=1)
        for step in range(3):
            _train(compiled, recipe, states, step)
        before = _capture(recipe, states)
        if evaluate:
            with preserve_delayed_scaling(recipe):
                _evaluate(compiled, recipe, states, "fused", per_batch_step=True)
                assert _differs(_capture(recipe, states), before)
            _assert_same(_capture(recipe, states), before)
        for step in range(3, 5):
            _train(compiled, recipe, states, step)
        return _capture(recipe, states)

    _assert_same(run(True), run(False), poll=False)


def test_a_poll_pending_at_entry_with_a_promotion_in_it_survives_an_evaluation_that_steps():
    """``b`` does not run in the first step, so its operands get their first scale only in the second update; the flags that say
    so are a poll (a pinned host copy and an event) that the next ``step()`` reads. An evaluation that steps reads it and starts
    its own; after the restore the entry poll is back and the training step that follows readies ``b`` as a control does."""

    def run(evaluate):
        recipe, states = _setup()
        _train(gemm_fp8, recipe, states, 0, only={0})
        assert states[1]._ready == (False, False, True) and recipe._ready_poll is None
        _train(gemm_fp8, recipe, states, 1)
        poll = recipe._ready_poll
        assert poll is not None and states[1]._ready == (False, False, True)
        if evaluate:
            before = _capture(recipe, states)
            with preserve_delayed_scaling(recipe):
                _evaluate(gemm_fp8, recipe, states, "fused", per_batch_step=True, batches=2)
                assert recipe._ready_poll is not poll and states[1].ready
            _assert_same(_capture(recipe, states), before)
            assert recipe._ready_poll is poll and states[1]._ready == (False, False, True)
        _train(gemm_fp8, recipe, states, 2)
        assert states[1].ready
        return _capture(recipe, states)

    _assert_same(run(True), run(False), poll=False)


@contextlib.contextmanager
def _no_host_sync():
    """The CUDA sync debug mode in ``error``: a host synchronisation inside raises. Skips where the mode does nothing."""
    try:
        torch.cuda.set_sync_debug_mode("error")
    except Exception as e:  # pragma: no cover - a build without the debug mode
        pytest.skip(f"no CUDA sync debug mode: {e}")
    try:
        try:
            torch.zeros(1, device="cuda").item()
        except RuntimeError:
            pass
        else:  # pragma: no cover
            pytest.skip("the CUDA sync debug mode does not catch a .item() on this build")
        yield
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_snapshot_and_restore_read_nothing_back_to_the_host():
    """The two device copies are enqueued with the evaluation's casts still in flight, and neither waits for them."""
    recipe, states = _setup()
    for step in range(2):
        _train(gemm_fp8, recipe, states, step)
    torch.cuda.synchronize()
    before = _capture(recipe, states)
    with _no_host_sync():
        snapshot = DelayedScalingSnapshot(recipe)
    _evaluate(gemm_fp8, recipe, states, "hip", per_batch_step=False, batches=2)  # launched, not waited for
    with _no_host_sync():
        snapshot.restore()
    torch.cuda.synchronize()
    _assert_same(_capture(recipe, states), before)


def test_on_a_side_stream_the_round_trip_is_ordered_after_the_casts_that_stream_launched():
    recipe, states = _setup()
    for step in range(3):
        _train(gemm_fp8, recipe, states, step)
    torch.cuda.synchronize()
    before = _capture(recipe, states)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        with preserve_delayed_scaling(recipe):
            _evaluate(gemm_fp8, recipe, states, "fused", per_batch_step=False, batches=4)
    side.synchronize()
    _assert_same(_capture(recipe, states), before)
