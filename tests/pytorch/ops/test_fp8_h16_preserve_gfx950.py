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
  - snapshot and restore enqueue device copies and read nothing back (the CUDA sync debug mode would raise);
  - streams, in both directions: casts launched on a side stream inside a block on the training stream, and a block entered
    and left on a side stream while training runs on the default one. Each is ordered with ``wait_stream`` and then matches a
    control that never evaluated; work queued ahead of the side stream's casts and of the training step's update makes the
    order matter;
  - under ``torch.compile``, an evaluation that starts with a state not ready and readies it compiles the casts for the new
    flags, and the training step after the restore compiles nothing.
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


def _graphs():
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def test_a_compiled_training_step_and_a_compiled_evaluation_around_preserve():
    """The state is not ready at the entry: it ran for the first time in the last training step, so its scale is pending in the
    readiness poll. The evaluation's ``step()`` readies it, which compiles the casts for the new flags (counted, the graph for a
    ready operand is new). The restore puts the flags back (``_assert_same`` compares them), so the next training step casts with
    the flags it did before the evaluation: it finds its graph and compiles nothing (counted). Values match a control that never
    evaluated."""
    compiled = torch.compile(gemm_fp8, fullgraph=True)

    def run(evaluate):
        torch._dynamo.reset()
        recipe, states = _setup(n_states=1)
        _train(
            compiled, recipe, states, 0, only=set()
        )  # packs the recipe; the state ran nowhere, so it has no scale
        _train(
            compiled, recipe, states, 1
        )  # its first forward casts dynamically; the flags that say it got a scale are pending
        assert states[0]._ready == (False, False, True) and recipe._ready_poll is not None
        graphs_before = _graphs()
        if evaluate:
            before = _capture(recipe, states)
            with preserve_delayed_scaling(recipe):
                _evaluate(compiled, recipe, states, "fused", per_batch_step=True, batches=2)
                assert states[0].ready, "the evaluation must ready the state, or the test proves nothing"
                assert _differs(_capture(recipe, states), before)
                assert _graphs() > graphs_before, "the new flags must cost a compile"
            _assert_same(_capture(recipe, states), before)
            assert states[0]._ready == (False, False, True)
            graphs_after_evaluation = _graphs()
        _train(compiled, recipe, states, 2)
        if evaluate:
            assert _graphs() == graphs_after_evaluation, (
                "the training step after the restore must compile nothing"
            )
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


_CYCLES_PER_MS = []


def _spin(ms):
    """Occupy the current stream for about ``ms`` milliseconds with a kernel that uses one wave, so that kernels of other streams
    still run meanwhile (a stream busy with large GEMMs would starve them, and the order would not matter)."""
    if not _CYCLES_PER_MS:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(1)
        torch.cuda.synchronize()
        start.record()
        torch.cuda._sleep(10**7)
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end)
        if elapsed < 0.1:  # pragma: no cover - a build whose sleep kernel does not sleep
            pytest.skip("torch.cuda._sleep does not sleep on this build")
        _CYCLES_PER_MS.append(10**7 / elapsed)
    torch.cuda._sleep(int(ms * _CYCLES_PER_MS[0]))


def _warm():
    """A training step and an evaluation on a throwaway recipe, and the spin's calibration: after it no kernel is built or loaded
    while a spin is pending (the host would wait for a build, the spin would end meanwhile, and the streams would be ordered by
    that wait and not by ``wait_stream``; the first call of a ready-state variant of the cast is such a build)."""
    recipe, states = _setup()
    for step in range(4):
        _train(gemm_fp8, recipe, states, step)
    with preserve_delayed_scaling(recipe):
        _evaluate(gemm_fp8, recipe, states, "fused", per_batch_step=True, batches=2)
    _spin(1)
    torch.cuda.synchronize()


def test_casts_launched_on_a_side_stream_inside_the_block_are_ordered_by_wait_stream():
    """The snapshot and the restore are on the training stream, the evaluation's casts on a side stream. The snapshot is queued
    behind a spin on the training stream, the casts follow a shorter one on the side stream: without ``side.wait_stream(train)`` they
    would run before the snapshot and it would hold their amaxes; without ``train.wait_stream(side)`` the restore would run before
    them and they would raise the restored amaxes."""
    _warm()
    recipe, states = _setup()
    for step in range(3):
        _train(gemm_fp8, recipe, states, step)
    before = _capture(recipe, states)
    train, side = torch.cuda.current_stream(), torch.cuda.Stream()
    _spin(80)
    if train.query():
        pytest.skip("the spin was done before the block was entered: the order proves nothing (a slow host)")
    with preserve_delayed_scaling(recipe):
        side.wait_stream(train)  # the casts come after the snapshot
        with torch.cuda.stream(side):
            _spin(20)
            _evaluate(gemm_fp8, recipe, states, "fused", per_batch_step=False, batches=3)
        train.wait_stream(side)  # the restore comes after the casts
        assert _differs(_capture(recipe, states), before), (
            "the casts must change the amaxes, or the test proves nothing"
        )
    _assert_same(_capture(recipe, states), before)
    torch.cuda.synchronize()
    _assert_same(_capture(recipe, states), before)


def test_a_block_entered_and_left_on_another_stream_than_the_training_stream_is_ordered_by_wait_stream():
    """Training runs on the default stream, the block on a side stream. The update of the last training step is queued behind a spin, so
    a snapshot that did not wait for it would hold the scales from before, and the restore, which comes after a longer spin and the
    evaluation, would then undo that update; a training step that did not wait for the restore would run first, and the restore would
    undo it too. Compared with a control that never evaluates, after the block, and after one more training step once the device is
    idle."""

    _warm()

    def run(evaluate):
        recipe, states = _setup()
        for step in range(3):
            _train(gemm_fp8, recipe, states, step)
        if evaluate:
            _spin(300)  # longer than the host takes to queue the training step
        _train(gemm_fp8, recipe, states, 3)
        if evaluate:
            train, side = torch.cuda.current_stream(), torch.cuda.Stream()
            if train.query():
                pytest.skip(
                    "the training step was done before the block was entered: the order proves nothing (a slow host)"
                )
            side.wait_stream(train)  # the snapshot comes after the training step's update
            with torch.cuda.stream(side):
                with preserve_delayed_scaling(recipe):
                    _spin(600)
                    _evaluate(gemm_fp8, recipe, states, "fused", per_batch_step=True, batches=2)
            train.wait_stream(side)  # the next forward comes after the restore
        after_block = _capture(recipe, states)
        _train(gemm_fp8, recipe, states, 4)
        torch.cuda.synchronize()
        return after_block, _capture(recipe, states)

    (block_a, step_a), (block_b, step_b) = run(True), run(False)
    _assert_same(block_a, block_b, poll=False)
    _assert_same(step_a, step_b, poll=False)
