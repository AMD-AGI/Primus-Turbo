###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Deferred weight gradients: ``wgrad_sink`` on ``gemm`` / ``gemm_fp8`` / ``gemm_fp4``.

The bar is bitwise: a call with a sink must give the same output, dX and dW as the call without one
(``test_deferred_bitwise``). The call without a sink is the default path every existing caller still takes;
``test_bf16_default_path_stays_in_one_graph`` checks that it is still traced into one compiled graph.
"""

import gc
import pathlib
import subprocess
import sys
import threading
import weakref
from dataclasses import dataclass
from typing import Callable, Optional

import pytest
import torch

from primus_turbo.pytorch.core.backend import GlobalBackendManager
from primus_turbo.pytorch.core.deferred_wgrad import WgradTask
from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.delayed_scaling_forward import make_forward_state
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingStrategy,
    float8_e4m3,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor, QuantizedTensorPair
from primus_turbo.pytorch.ops import gemm, gemm_fp4, gemm_fp8
from primus_turbo.pytorch.ops.quantization import set_sr_seed
from tests.pytorch.ops.deferred_wgrad_ref import ListSink, run_tasks
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    _det_seed,
    _int_view,
    fp4_config,
    make_generator,
    mx8_config,
    poison_allocator,
    poison_workspaces,
    randn,
    require_mxfp4,
    require_mxfp8,
)


# ---------------------------------------------------------------------------
# the cases: one entry per op / recipe
# ---------------------------------------------------------------------------
def _mx8_fp4_bwd_config(sr: bool = False) -> Float8QuantConfig:
    import dataclasses

    base = mx8_config()
    fp4 = dataclasses.replace(fp4_config(), use_gradient_sr=sr)
    return dataclasses.replace(
        base, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, fp4_backward=fp4
    )


@dataclass
class Case:
    name: str
    op: Callable  # (a, w, dtype, **kw) -> out
    needs: Optional[Callable] = None  # a skip check
    sr: bool = False  # draws a stochastic-rounding seed in backward
    # token counts the op accepts: gemm_fp4 has no padding, an unaligned M faults in the kernel; M=31 made the
    # Triton rowwise kernel fault on the unmodified base (phase A of the M11 T1a run)
    m_align: int = 1
    m_min: int = 1

    def call(self, a, w, sink=None, **extra):
        kw = dict(extra)
        if sink is not None:
            kw["wgrad_sink"] = sink
        return self.op(a, w, **kw)

    def call_plain(self, a, w):  # never mentions wgrad_sink: runs on the base revision too
        return self.op(a, w)

    def skip_unless_m(self, m):
        if m % self.m_align or m < self.m_min:
            pytest.skip(f"{self.name} needs M % {self.m_align} == 0 and M >= {self.m_min}")

    def skip_unless_supported(self):
        if self.needs is not None:
            self.needs()


def _fp8_op(config_fn, delayed: bool = False):
    """``gemm_fp8`` with ``config_fn()``. ``delayed``: with the delayed-scaling state of a recipe, a new one for every call so that
    the call without a sink and the call with one of a bitwise comparison start from the same state."""

    def op(a, w, **kw):
        config = config_fn()
        state = make_forward_state(DelayedScaling(), config, a.device) if delayed else None
        return gemm_fp8(a, w, False, True, a.dtype, config, scaling_state=state, **kw)

    return op


CASES = {
    c.name: c
    for c in [
        Case("bf16", lambda a, w, **kw: gemm(a, w, trans_b=True, **kw)),
        Case("mxfp8", _fp8_op(mx8_config), needs=require_mxfp8),
        Case("tensorwise", _fp8_op(lambda: Float8QuantConfig())),
        Case(
            "tensorwise_delayed",
            _fp8_op(lambda: Float8QuantConfig(strategy=ScalingStrategy.DELAYED), delayed=True),
        ),
        Case(
            "rowwise",
            _fp8_op(lambda: Float8QuantConfig(granularity=ScalingGranularity.ROWWISE)),
            m_min=128,
        ),
        Case(
            "blockwise",
            _fp8_op(
                lambda: Float8QuantConfig(
                    granularity=ScalingGranularity.BLOCKWISE, block_size=128, scale_dtype=ScaleDtype.FP32
                )
            ),
        ),
        Case(
            "mxfp4",
            lambda a, w, **kw: gemm_fp4(a, w, False, True, a.dtype, fp4_config(), **kw),
            needs=require_mxfp4,
            m_align=256,
        ),
        Case("mx8_fp4bwd", _fp8_op(_mx8_fp4_bwd_config), needs=require_mxfp4),
        Case(
            "mx8_fp4bwd_sr",
            _fp8_op(lambda: _mx8_fp4_bwd_config(sr=True)),
            needs=require_mxfp4,
            sr=True,
        ),
    ]
}
# The first two are the ones the first build step implements; the rest follow the same pattern.
CASE_PARAMS = [pytest.param(n, id=n) for n in CASES]

# (m, k, n): M off every padding multiple, and aligned.
SHAPES = [(31, 512, 384), (257, 1024, 512), (1024, 1024, 2048)]


def make_inputs(m, k, n, dtype, seed):
    gen = make_generator(seed)
    a = randn((m, k), dtype, gen)
    w = randn((n, k), dtype, gen, scale=0.05)
    g = randn((m, n), dtype, gen)
    return a, w, g


@pytest.fixture(autouse=True)
def _reset_backends():
    GlobalBackendManager.reset()
    yield
    GlobalBackendManager.reset()


# ---------------------------------------------------------------------------
# immediate vs deferred
# ---------------------------------------------------------------------------
def _same_bits(x: torch.Tensor, y: torch.Tensor) -> bool:
    return x.shape == y.shape and x.dtype == y.dtype and bool((_int_view(x) == _int_view(y)).all())


def _param(w0, grad_mode, prior):
    w = torch.nn.Parameter(w0.clone())
    hooks = []
    w.register_post_accumulate_grad_hook(lambda p: hooks.append(1))
    if grad_mode in ("fp32_accum", "fp32_fresh"):
        w.grad_dtype = torch.float32  # what FSDP2 sets for a reduce-in-fp32 parameter
    if prior is not None:
        w.grad = prior.clone()
    return w, hooks


def _prior(grad_mode, w0):
    gen = make_generator(99)
    if grad_mode == "bf16_accum":
        return randn(tuple(w0.shape), w0.dtype, gen)
    if grad_mode == "fp32_accum":
        return randn(tuple(w0.shape), torch.float32, gen)
    return None


def _immediate(case, a0, w0, g, grad_mode, sentinel, seed=7):
    prior = _prior(grad_mode, w0)
    w, hooks = _param(w0, grad_mode, prior)
    a = a0.clone().requires_grad_(True)
    poison_allocator(sentinel)
    if case.sr:
        set_sr_seed(seed)
    out = case.call(a, w)
    poison_workspaces(sentinel)
    out.backward(g)
    torch.cuda.synchronize()
    return out.detach(), a.grad, w.grad, len(hooks)


def _deferred(case, a0, w0, g, grad_mode, sentinel, seed=7):
    prior = _prior(grad_mode, w0)
    w, hooks = _param(w0, grad_mode, prior)
    a = a0.clone().requires_grad_(True)
    sink = ListSink()
    poison_allocator(sentinel)
    if case.sr:
        set_sr_seed(seed)
    out = case.call(a, w, sink)
    poison_workspaces(sentinel)
    out.backward(g)
    torch.cuda.synchronize()
    # backward made no weight gradient and ran no accumulator
    assert len(sink.tasks) == 1 and sink.tasks[0].params == (w,)
    assert sink.tasks[0].nbytes > 0
    assert len(hooks) == 0
    if prior is None:
        assert w.grad is None
    else:
        assert _same_bits(w.grad, prior)
    poison_allocator(sentinel ^ 0x55)
    poison_workspaces(sentinel ^ 0x55)
    raw = run_tasks(sink.tasks)[0][0]
    torch.cuda.synchronize()
    return out.detach(), a.grad, w.grad, len(hooks), raw


@pytest.mark.parametrize("grad_mode", ["fresh", "bf16_accum", "fp32_accum", "fp32_fresh"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("m, k, n", SHAPES)
@pytest.mark.parametrize("case_name", CASE_PARAMS)
def test_deferred_bitwise(case_name, m, k, n, dtype, grad_mode):
    """T-1 / T-2: output, dX, dW and the parameter's final .grad equal the immediate path, bit for bit."""
    case = CASES[case_name]
    case.skip_unless_supported()
    case.skip_unless_m(m)
    if case_name == "blockwise" and (m % 128 or dtype == torch.float16):
        pytest.skip("blockwise: M multiple of 128 and bf16 only")
    a0, w0, g = make_inputs(m, k, n, dtype, seed=1000 + m + n)
    i_out, i_dx, i_dw, i_hooks = _immediate(case, a0, w0, g, grad_mode, 0x7D)
    d_out, d_dx, d_dw, d_hooks, d_raw = _deferred(case, a0, w0, g, grad_mode, 0x7E)
    assert _same_bits(i_out, d_out), "forward output differs"
    assert _same_bits(i_dx, d_dx), "dX differs"
    assert _same_bits(i_dw, d_dw), "param.grad differs"
    assert i_hooks == d_hooks == 1
    if grad_mode == "fresh":
        assert _same_bits(i_dw, d_raw), "task dW differs from the immediate dW"
        assert d_raw.dtype == w0.dtype


@pytest.mark.parametrize("m", [1, 4096])
def test_deferred_bitwise_bf16_extreme_m(m):
    case = CASES["bf16"]
    a0, w0, g = make_inputs(m, 512, 384, torch.bfloat16, seed=5)
    i = _immediate(case, a0, w0, g, "fresh", 0x7D)
    d = _deferred(case, a0, w0, g, "fresh", 0x7E)
    assert all(_same_bits(x, y) for x, y in zip(i[:3], d[:3]))


def test_deferred_a_without_grad():
    """The activation needs no gradient (first linear of a stage): the weight gradient is still made."""
    case = CASES["bf16"]
    a0, w0, g = make_inputs(31, 512, 384, torch.bfloat16, seed=3)
    w, _ = _param(w0, "fresh", None)
    out = case.call(a0, w)
    out.backward(g)
    w_i = w.grad.clone()
    sink = ListSink()
    w2, hooks = _param(w0, "fresh", None)
    out = case.call(a0, w2, sink)
    assert out.requires_grad
    out.backward(g)
    assert len(sink.tasks) == 1 and w2.grad is None and not hooks
    run_tasks(sink.tasks)
    assert _same_bits(w_i, w2.grad)


def test_weight_without_grad_makes_no_task():
    case = CASES["bf16"]
    a0, w0, g = make_inputs(31, 512, 384, torch.bfloat16, seed=3)
    a = a0.clone().requires_grad_(True)
    sink = ListSink()
    out = case.call(a, w0.clone(), sink)  # w requires no grad
    out.backward(g)
    assert sink.tasks == [] and a.grad is not None
    with torch.no_grad():
        case.call(a, torch.nn.Parameter(w0.clone()), sink)
    assert sink.tasks == []


# ---------------------------------------------------------------------------
# T-4: refusals, no side effects
# ---------------------------------------------------------------------------
def _quantized_weight(w):
    return QuantizedTensor.quantize(w.detach(), float8_e4m3, ScalingGranularity.TENSORWISE)


@pytest.mark.parametrize("case_name", CASE_PARAMS)
def test_refusals_have_no_side_effects(case_name, monkeypatch):
    case = CASES[case_name]
    case.skip_unless_supported()
    a0, w0, g = make_inputs(256, 512, 384, torch.bfloat16, seed=11)
    a = a0.clone().requires_grad_(True)
    sink = ListSink()

    # non-leaf weight (a cast, view or to_local of a Parameter)
    w = torch.nn.Parameter(w0.clone())
    with pytest.raises(ValueError, match="leaf"):
        case.call(a, w * 1.0, sink)
    with pytest.raises(ValueError, match="leaf"):
        case.call(a, w.view(w.shape[0], -1), sink)

    # a sink without push
    with pytest.raises(ValueError, match="push"):
        case.call(a, w, object())

    # fused main_grad accumulation: refused before the weight is flagged
    w.main_grad = torch.zeros_like(w, dtype=torch.float32)
    w.grad_added_to_main_grad = False
    with pytest.raises(ValueError, match="fuse_bgrad_accum_pattern"):
        case.call(a, w, sink, fuse_bgrad_accum_pattern="megatron")
    assert w.grad_added_to_main_grad is False

    # quantized weights
    if case_name != "bf16":
        qw = _quantized_weight(w0)
        with pytest.raises(ValueError, match="quantized"):
            case.call(a, qw, sink)
        with pytest.raises(ValueError, match="quantized"):
            case.call(a, QuantizedTensorPair(qw, None), sink)

    # stream capture, forward
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="CUDA graph"):
        case.call(a, w, sink)
    monkeypatch.undo()

    # stream capture, backward (the forward ran before the capture started)
    out = case.call(a, w, sink)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph"):
        out.backward(g)
    monkeypatch.undo()

    assert sink.tasks == [], "a refused call pushed a task"


def test_the_tensorwise_mxfp4_backward_route_refuses_a_sink():
    """The tensorwise forward on an MXFP4 backward (``strategy=DELAYED``, E2M1_X2 backward formats) returns the weight gradient
    the ordinary way, so ``gemm_fp8`` refuses a sink up front instead of silently not deferring. Host test: nothing is quantized
    or launched."""
    config = Float8QuantConfig(
        strategy=ScalingStrategy.DELAYED, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2
    )
    state = make_forward_state(DelayedScaling(), config, torch.device("cpu"))
    a = torch.randn(256, 512, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(384, 512, dtype=torch.bfloat16))
    sink = ListSink()
    with pytest.raises(ValueError, match="wgrad_sink.*MXFP4 backward"):
        gemm_fp8(a, w, False, True, torch.bfloat16, config, scaling_state=state, wgrad_sink=sink)
    assert sink.tasks == [], "a refused call pushed a task"


# ---------------------------------------------------------------------------
# T-5: mutation guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", ["bf16", "mxfp8"])
def test_inplace_write_to_held_operand_raises(case_name):
    case = CASES[case_name]
    case.skip_unless_supported()
    a0, w0, g = make_inputs(257, 512, 384, torch.bfloat16, seed=21)
    for victim in range(4 if case_name == "mxfp8" else 2):  # every held operand
        a = a0.clone().requires_grad_(True)
        w = torch.nn.Parameter(w0.clone())
        sink = ListSink()
        case.call(a, w, sink).backward(g.clone())
        task = sink.tasks[0]
        op = task._operands[victim]
        with torch.no_grad():
            (op.view(torch.uint8) if op.dtype != torch.uint8 else op).add_(0)
        with pytest.raises(RuntimeError, match="modified in place"):
            task.compute()
        task.release()


def test_inplace_write_to_user_activation_raises():
    """bf16 keeps the caller's own activation: writing it after backward would change dW."""
    a0, w0, g = make_inputs(31, 512, 384, torch.bfloat16, seed=22)
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    CASES["bf16"].call(a, w, sink).backward(g)
    with torch.no_grad():
        a.mul_(2)
    with pytest.raises(RuntimeError, match="modified in place"):
        sink.tasks[0].compute()


def test_compute_returns_a_gradient_without_autograd_history():
    """Host test. A task runs in the caller's grad mode, and the activation it holds can still require grad: ``fn`` must run
    with grad mode off, so the dW has no ``grad_fn`` (the immediate path's has none either)."""
    a = torch.randn(8, 4, requires_grad=True)
    g = torch.randn(8, 3)
    modes = []

    def dw_fn(a_, g_):
        modes.append(torch.is_grad_enabled())
        return g_.t() @ a_  # a differentiable op, as a bf16 dW that is not a custom op

    task = WgradTask((torch.nn.Parameter(torch.zeros(3, 4)),), dw_fn, (a, g), "dw")
    assert torch.is_grad_enabled()
    (dw,) = task.compute()
    assert modes == [False]
    assert not dw.requires_grad and dw.grad_fn is None


def test_compute_twice_raises():
    a0, w0, g = make_inputs(31, 512, 384, torch.bfloat16, seed=24)
    sink = ListSink()
    CASES["bf16"].call(a0.clone().requires_grad_(True), torch.nn.Parameter(w0.clone()), sink).backward(g)
    sink.tasks[0].compute()
    with pytest.raises(RuntimeError, match="already called"):
        sink.tasks[0].compute()


def test_bf16_data_swap_between_forward_and_backward_raises():
    """The bf16 path saves a detach() alias of the weight; after `w.data = other` dX would read the old storage."""
    a0, w0, g = make_inputs(31, 512, 384, torch.bfloat16, seed=25)
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    out = CASES["bf16"].call(a, w, sink)
    w.data = w0.clone() * 2
    with pytest.raises(RuntimeError, match="storage changed"):
        out.backward(g)
    assert sink.tasks == []


def test_compute_after_release_raises():
    a0, w0, g = make_inputs(31, 512, 384, torch.bfloat16, seed=23)
    sink = ListSink()
    CASES["bf16"].call(a0.clone().requires_grad_(True), torch.nn.Parameter(w0.clone()), sink).backward(g)
    sink.tasks[0].release()
    sink.tasks[0].release()  # idempotent
    with pytest.raises(RuntimeError, match="released"):
        sink.tasks[0].compute()


# ---------------------------------------------------------------------------
# T-6: one weight used three times
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("grad_mode", ["fresh", "fp32_accum"])
@pytest.mark.parametrize("case_name", ["bf16", "mxfp8", "tensorwise", "tensorwise_delayed", "mxfp4"])
def test_weight_used_three_times(case_name, grad_mode):
    case = CASES[case_name]
    case.skip_unless_supported()
    gen = make_generator(31)
    m, k, n = 256, 512, 384
    xs = [randn((m, k), torch.bfloat16, gen) for _ in range(3)]
    gs = [randn((m, n), torch.bfloat16, gen) for _ in range(3)]
    w0 = randn((n, k), torch.bfloat16, gen, scale=0.05)

    def run(sink):
        w, hooks = _param(w0, grad_mode, _prior(grad_mode, w0))
        a = [x.clone().requires_grad_(True) for x in xs]
        loss = sum((case.call(a[i], w, sink) * gs[i]).float().sum() for i in range(3))
        loss.backward()
        return w, a, hooks

    w_i, a_i, h_i = run(None)
    sink = ListSink()
    w_d, a_d, h_d = run(sink)
    assert len(sink.tasks) == 3 and len(h_d) == 0
    run_tasks(sink.tasks)
    assert len(h_i) == len(h_d) == 1
    for x, y in zip(a_i, a_d):
        assert _same_bits(x.grad, y.grad)
    assert _same_bits(w_i.grad, w_d.grad)


@pytest.mark.parametrize("grad_mode", ["fresh", "fp32_accum"])
@pytest.mark.parametrize("case_name", ["bf16", "mxfp8", "tensorwise"])
def test_f_b_interleave_then_weight_steps(case_name, grad_mode):
    """The order of a pipeline stage with two microbatches: F0 B0 F1 B1, then W0 W1. Forward 1 and backward 1 run while
    task 0 holds its operands, and each W feeds the weight's accumulator on its own, so the weight is accumulated once
    per microbatch as on the immediate path. Both dW tasks, dX and the final ``.grad`` equal the immediate path."""
    case = CASES[case_name]
    case.skip_unless_supported()
    gen = make_generator(37)
    m, k, n = 256, 512, 384
    xs = [randn((m, k), torch.bfloat16, gen) for _ in range(2)]
    gs = [randn((m, n), torch.bfloat16, gen) for _ in range(2)]
    w0 = randn((n, k), torch.bfloat16, gen, scale=0.05)

    def stage(sink):
        w, hooks = _param(w0, grad_mode, _prior(grad_mode, w0))
        a = [x.clone().requires_grad_(True) for x in xs]
        out0 = case.call(a[0], w, sink)  # F0
        out0.backward(gs[0])  # B0
        poison_workspaces(0x5A)  # whatever the next microbatch leaves in the scratch buffers
        out1 = case.call(a[1], w, sink)  # F1
        out1.backward(gs[1])  # B1
        return w, a, hooks

    w_i, a_i, h_i = stage(None)
    sink = ListSink()
    w_d, a_d, h_d = stage(sink)
    assert len(sink.tasks) == 2 and len(h_d) == 0
    assert (w_d.grad is None) == (grad_mode == "fresh")  # backward made no weight gradient
    t0, t1 = sink.take()
    poison_allocator(0x7E)
    poison_workspaces(0x7E)
    run_tasks([t0])  # W0
    assert len(h_d) == 1
    run_tasks([t1])  # W1
    torch.cuda.synchronize()
    assert len(h_i) == len(h_d) == 2
    for x, y in zip(a_i, a_d):
        assert _same_bits(x.grad, y.grad)
    assert _same_bits(w_i.grad, w_d.grad)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("m, k, n", [(31, 512, 384), (257, 1024, 512)])
def test_dense_sink_with_a_weight_stored_k_by_n(m, k, n, dtype):
    """``gemm(a, w, trans_b=False)`` takes the weight as (K, N), the other layout of the dense op, and defers its dW
    the same way: output, dX and the weight gradient equal the immediate path bit for bit."""
    gen = make_generator(1000 + m + n)
    a0 = randn((m, k), dtype, gen)
    w0 = randn((k, n), dtype, gen, scale=0.05)
    g = randn((m, n), dtype, gen)

    def run(sink):
        w = torch.nn.Parameter(w0.clone())
        a = a0.clone().requires_grad_(True)
        out = gemm(a, w, trans_b=False, **({} if sink is None else {"wgrad_sink": sink}))
        out.backward(g)
        return out.detach(), a.grad, w

    i_out, i_dx, w_i = run(None)
    sink = ListSink()
    d_out, d_dx, w_d = run(sink)
    assert len(sink.tasks) == 1 and w_d.grad is None and sink.tasks[0].params == (w_d,)
    run_tasks(sink.tasks)
    torch.cuda.synchronize()
    assert w_d.grad.shape == (k, n)
    assert _same_bits(i_out, d_out) and _same_bits(i_dx, d_dx) and _same_bits(w_i.grad, w_d.grad)


# ---------------------------------------------------------------------------
# T-7: threads and streams
# ---------------------------------------------------------------------------
def test_push_on_engine_thread_compute_on_main():
    a0, w0, g = make_inputs(257, 512, 384, torch.bfloat16, seed=41)
    sink = ListSink()
    CASES["mxfp8"].skip_unless_supported()
    w = torch.nn.Parameter(w0.clone())
    CASES["mxfp8"].call(a0.clone().requires_grad_(True), w, sink).backward(g)
    assert sink.threads[0] != threading.get_ident(), "backward ran on the calling thread"
    dw = sink.tasks[0].compute()[0]
    _, _, i_dw, _ = _immediate(CASES["mxfp8"], a0, w0, g, "fresh", 0x7D)
    assert _same_bits(dw, i_dw)

    # compute from another thread, too (a fresh task: a task computes once)
    sink = ListSink()
    CASES["mxfp8"].call(a0.clone().requires_grad_(True), torch.nn.Parameter(w0.clone()), sink).backward(g)
    box = []
    t = threading.Thread(target=lambda: box.append(sink.tasks[0].compute()[0]))
    t.start()
    t.join()
    torch.cuda.synchronize()
    assert _same_bits(box[0], i_dw)


# Bound for the fresh-thread case below. The fixed tree needs a few seconds after the process starts; the tree without the
# fix takes a memory fault in the GEMM and then spins, so the case runs in a child process that the test can kill.
_FRESH_THREAD_CASE_TIMEOUT_S = 180


def _fresh_thread_case():
    """Runs in a child process (see the test below): ``compute()`` in a new thread, with the operands on device 1."""
    case = CASES["bf16"]
    dev = torch.device("cuda", 1)
    with torch.cuda.device(dev):
        a0, w0, g = (t.to(dev) for t in make_inputs(256, 512, 384, torch.bfloat16, seed=43))
        _, _, i_dw, _ = _immediate(case, a0, w0, g, "fresh", 0x7D)
        sink = ListSink()
        case.call(a0.clone().requires_grad_(True), torch.nn.Parameter(w0.clone()), sink).backward(g)
    task = sink.tasks[0]
    assert task._stream.device == dev
    box, errors = [], []

    def work():
        assert torch.cuda.current_device() == 0  # what the test is about
        try:
            box.append(task.compute()[0])
        except BaseException as exc:  # noqa: BLE001  (re-raised below, in the main thread)
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    torch.cuda.synchronize(dev)
    assert box[0].device == dev
    assert _same_bits(box[0], i_dw)


def test_compute_in_a_fresh_thread_runs_on_the_backward_device():
    """A new thread starts on device 0. compute() must still run the dW GEMM, and the stream wait, on the device the
    backward ran on; run on device 0 with the operands on device 1 the GEMM faults or returns dW on the wrong device.

    The case runs in a child process with a time limit: without the fix the child takes a memory fault and then spins,
    and a test that ran it in this process would hang the session instead of failing."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    from tests.pytorch.test_utils import child_process_env

    code = "from tests.pytorch.ops.test_deferred_wgrad import _fresh_thread_case; _fresh_thread_case()"
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=pathlib.Path(__file__).resolve().parents[3],
            env=child_process_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=_FRESH_THREAD_CASE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        tail = (exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout) or ""
        pytest.fail(
            f"compute() in a fresh thread did not finish within {_FRESH_THREAD_CASE_TIMEOUT_S} s "
            f"(the child was killed); its output ends:\n{tail[-2000:]}"
        )
    assert result.returncode == 0, f"exit code {result.returncode}; the output ends:\n{result.stdout[-3000:]}"


@pytest.mark.parametrize("case_name", ["bf16", "mxfp8"])
def test_compute_on_other_stream_waits_for_push_stream(case_name):
    case = CASES[case_name]
    case.skip_unless_supported()
    a0, w0, g = make_inputs(1024, 1024, 2048, torch.bfloat16, seed=42)
    _, _, i_dw, _ = _immediate(case, a0, w0, g, "fresh", 0x7D)
    side = torch.cuda.Stream()
    sink = ListSink()
    w = torch.nn.Parameter(w0.clone())
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        a = a0.clone().requires_grad_(True)
        out = case.call(a, w, sink)
        torch.cuda._sleep(2_000_000_000)  # the backward kernels queue behind this
        out.backward(g)
    # the default stream is current here; compute() must wait for `side`
    dw = sink.tasks[0].compute()[0]
    assert sink.tasks[0]._stream == side
    torch.cuda.synchronize()
    assert _same_bits(dw, i_dw)


# ---------------------------------------------------------------------------
# T-8: released tasks free memory
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", ["bf16", "mxfp8", "mxfp4"])
def test_release_frees_operands(case_name):
    case = CASES[case_name]
    case.skip_unless_supported()
    a0, w0, g0 = make_inputs(1024, 1024, 2048, torch.bfloat16, seed=51)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()

    def make_task():
        a = a0.clone().requires_grad_(True)
        g = g0.clone()
        out = case.call(a, w, sink)
        out.backward(g)  # a, g, out and the graph go out of scope with this frame

    make_task()
    gc.collect()
    torch.cuda.synchronize()
    task = sink.tasks[0]
    refs = [weakref.ref(t) for t in task._operands]
    held = torch.cuda.memory_allocated()
    assert any(r() is not None for r in refs)
    task.release()
    gc.collect()
    torch.cuda.synchronize()
    assert all(r() is None for r in refs), "released task still references its operands"
    assert torch.cuda.memory_allocated() < held, "release() freed nothing"


# ---------------------------------------------------------------------------
# T-9: compile (graph break around the sink call)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", ["bf16", "mxfp8"])
def test_sink_under_torch_compile(case_name):
    case = CASES[case_name]
    case.skip_unless_supported()
    a0, w0, g = make_inputs(257, 512, 384, torch.bfloat16, seed=61)

    def run(fn):
        a = a0.clone().requires_grad_(True)
        w = torch.nn.Parameter(w0.clone())
        sink = ListSink()
        out = fn(a, w, sink)
        out.backward(g)
        assert len(sink.tasks) == 1
        run_tasks(sink.tasks)
        return out.detach(), a.grad, w.grad

    def body(a, w, sink):
        return case.call(a * 1.0, w, sink) + 0.0

    eager = run(body)
    torch._dynamo.reset()
    compiled = run(torch.compile(body, backend="aot_eager", fullgraph=False))
    for x, y in zip(eager, compiled):
        assert _same_bits(x, y)


def test_bf16_default_path_stays_in_one_graph():
    """gemm without a sink is still traced into the caller's graph: one graph, no breaks."""
    a0, w0, _ = make_inputs(257, 512, 384, torch.bfloat16, seed=62)
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(lambda a, w: CASES["bf16"].call_plain(a, w))(a, w)
    assert explanation.graph_count == 1, explanation.break_reasons
    assert explanation.graph_break_count == 0, explanation.break_reasons


@pytest.mark.parametrize("case_name", ["mxfp8", "mxfp4"])
def test_gfx1250_dense_mx_ops_refuse_a_sink(case_name, monkeypatch):
    """On gfx1250 the MX GEMMs read their own operand layout (``gemm_fp4`` has not been run there with a deferred dW
    either): a sink is refused in the forward, before anything is quantized, as the grouped ops do. Run here on
    gfx950 with the arch query (and for MXFP8 the recipe lookup) replaced."""
    import importlib

    case = CASES[case_name]
    case.skip_unless_supported()
    mod = importlib.import_module(
        "primus_turbo.pytorch.ops." + ("gemm_fp8" if case_name == "mxfp8" else "gemm_fp4")
    )
    monkeypatch.setattr(mod, "is_gfx1250", lambda: True)
    if case_name == "mxfp8":
        monkeypatch.setattr(mod, "mx1250_recipes", lambda *a, **kw: ("a", "a_t", "w"))
    a0, w0, _ = make_inputs(256, 512, 384, torch.bfloat16, seed=17)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    with pytest.raises(ValueError, match="gfx1250"):
        case.call(a0.clone().requires_grad_(True), w, sink)
    assert sink.tasks == [] and w.grad is None
