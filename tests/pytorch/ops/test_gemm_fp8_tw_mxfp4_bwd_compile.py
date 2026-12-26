###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_fp8`` with the tensorwise FP8 forward on delayed scales and the MXFP4 H16 backward under ``torch.compile``, on the host.

The route is traced into the caller's graph: ``torch.compile(..., fullgraph=True)`` takes the forward and the backward without
a graph break, with every kernel a registered op the tracer meets through its fake, and the ``DelayedScalingState``'s scale and
amax tensors as graph inputs, the amaxes mutated in place by the op. No kernel runs here: the three ops the route reaches
(``quantize_fp8_mxfp4_h16_dual_impl``, ``gemm_fp8_impl``, ``gemm_mxfp4_h16_bwd_impl``) get pure-torch CPU kernels for the test, which
stand in for the GPU ones with the same contract (the cast multiplies by the scale it is given or by its own, the amax is raised
to the abs-max in place). The compiled call is then compared with the eager one bit for bit, state and gradients included. The
kernels themselves, compiled by Inductor on a gfx950 GPU, are in ``test_fp8_h16_dual_gfx950.py``.
"""

import dataclasses
import importlib
import re

import pytest
import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.delayed_scaling_forward import make_forward_state
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingStrategy,
    float8_e4m3,
)

fp8_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")

BF16 = torch.bfloat16
F4 = Format.E2M1_X2
FP8_MAX = 448.0
H16 = Float8QuantConfig(strategy=ScalingStrategy.DELAYED, dgrad_format=F4, wgrad_format=F4)
M, N, K = 300, 256, 512  # M is padded to 512 inside; N and K are the packers' tiles


# ── CPU kernels for the three ops, with the contract of the GPU ones ──────────────────────────────────────────


def _cpu_dual(x, scale, amax, pack_col):
    xf = x.float()
    if amax is not None:
        torch.maximum(amax, x.abs().amax().float(), out=amax)
    if scale is None:  # dynamic: the tensor's own scale, as ``quantize_fp8`` TENSORWISE finds it
        scale = torch.tensor(FP8_MAX) / xf.abs().amax().clamp(min=1e-12)
    q = (xf * scale).clamp(-FP8_MAX, FP8_MAX).to(float8_e4m3)
    r, c = x.shape
    if pack_col:  # bytes that depend on x only, as the real column pack does
        col = x.t().contiguous().view(torch.uint8)[:, : r // 2].contiguous()
        col_s = torch.zeros(c, r // 32, dtype=torch.uint8)
    else:
        col, col_s = x.new_empty((0,), dtype=torch.uint8), x.new_empty((0,), dtype=torch.uint8)
    return q, torch.reciprocal(scale).reshape(()).clone(), col, col_s


def _cpu_gemm(a, a_si, trans_a, b, b_si, trans_b, out_dtype, trans_c, granularity, default_backend):
    out = (a.float() * a_si) @ (b.float() * b_si).t()
    return out.to(out_dtype)


def _cpu_bwd(grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad=True, want_wgrad=True):
    m, n = grad_out.shape
    k = w_col.shape[0] if want_dgrad else x_col.shape[0]
    g = grad_out.float()
    grad_x = (
        (g.sum() + w_col.float().sum()).expand(m, k).to(BF16).clone()
        if want_dgrad
        else g.new_empty((0,)).to(BF16)
    )
    grad_w = (
        (g.sum() + x_col.float().sum()).expand(n, k).to(BF16).clone()
        if want_wgrad
        else g.new_empty((0,)).to(BF16)
    )
    return grad_x, grad_w


@pytest.fixture
def cpu_kernels(monkeypatch):
    """The three ops get a CPU kernel for the length of a test; the route is gfx950-only, so the device check is pretended."""
    monkeypatch.setattr(fp8_ops, "is_gfx950_device", lambda device: True)
    lib = torch.library.Library("primus_turbo", "FRAGMENT")
    torch.library.register_kernel("primus_turbo::quantize_fp8_mxfp4_h16_dual_impl", "cpu", _cpu_dual, lib=lib)
    torch.library.register_kernel("primus_turbo::gemm_fp8_impl", "cpu", _cpu_gemm, lib=lib)
    torch.library.register_kernel("primus_turbo::gemm_mxfp4_h16_bwd_impl", "cpu", _cpu_bwd, lib=lib)
    yield
    lib._destroy()


def _inputs(step, requires_grad=True):
    g = torch.Generator().manual_seed(step)
    x = (torch.randn(M, K, generator=g) * (1 + step)).to(BF16).requires_grad_(requires_grad)
    w = (torch.randn(N, K, generator=g) * 0.05).to(BF16).requires_grad_(requires_grad)
    return x, w, torch.randn(M, N, generator=g).to(BF16)


def _run(fn, steps=3, **kwargs):
    """``steps`` forward + backward + ``recipe.step()`` calls; returns what each produced and the state's buffers."""
    recipe = DelayedScaling()
    state = make_forward_state(recipe, H16, torch.device("cpu"))
    seen = []
    for step in range(steps):
        x, w, g = _inputs(step, **kwargs)
        out = fn(x, w, trans_b=True, config=H16, scaling_state=state)
        if x.requires_grad or w.requires_grad:
            out.backward(g)
        seen.append(
            (
                out.detach().clone(),
                None if x.grad is None else x.grad.clone(),
                None if w.grad is None else w.grad.clone(),
            )
        )
        # the amax the call recorded, before ``step()`` turns it into the scale and zeroes it
        seen.append(torch.stack(list(state.amax)))
        recipe.step()
        seen.append(torch.stack(list(state.scale)))
    return seen, state


def _equal(a, b):
    assert len(a) == len(b)
    for u, v in zip(a, b):
        if isinstance(u, tuple):
            _equal(u, v)
        elif u is None or v is None:
            assert u is None and v is None
        else:
            assert torch.equal(u, v)


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_the_route_compiles_as_one_graph_and_equals_eager_bit_for_bit(cpu_kernels):
    eager, eager_state = _run(fp8_ops.gemm_fp8)
    torch._dynamo.reset()
    compiled, compiled_state = _run(torch.compile(fp8_ops.gemm_fp8, backend="aot_eager", fullgraph=True))
    _equal(eager, compiled)
    assert eager_state._ready == compiled_state._ready == (True, True, True)
    assert (
        float(compiled_state.amax[2]) == 0.0 and float(compiled_state.scale[2]) == 1.0
    )  # the gradient slot is untouched


def test_the_compiled_graph_holds_the_registered_ops_and_no_eager_kernel(cpu_kernels):
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.print_readable(print_output=False))
        return gm.forward

    x, w, _ = _inputs(0, requires_grad=False)
    state = make_forward_state(DelayedScaling(), H16, torch.device("cpu"))
    torch.compile(fp8_ops.gemm_fp8, backend=backend, fullgraph=True)(
        x, w, trans_b=True, config=H16, scaling_state=state
    )
    (text,) = graphs  # one graph: no break
    for op in ("quantize_fp8_mxfp4_h16_dual_impl", "gemm_fp8_impl"):
        assert op in text, f"{op} is not in the traced graph"
    assert (
        text.count("torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl.default(") == 2
    )  # the activation's, the weight's


def test_there_is_no_graph_break_and_one_recompile_when_the_operands_turn_ready(cpu_kernels):
    from torch._dynamo.utils import counters

    counters.clear()
    _run(torch.compile(fp8_ops.gemm_fp8, backend="aot_eager", fullgraph=True), steps=4)
    assert dict(counters["graph_break"]) == {}
    # step 0 casts dynamically (not ready); the first ``recipe.step()`` readies the state: steps 1-3 are one more graph
    assert counters["stats"]["unique_graphs"] == 2


def test_no_grad_and_a_frozen_weight_compile_and_equal_eager(cpu_kernels):
    with torch.no_grad():
        eager, _ = _run(fp8_ops.gemm_fp8, requires_grad=False)
    torch._dynamo.reset()
    with torch.no_grad():
        compiled, _ = _run(
            torch.compile(fp8_ops.gemm_fp8, backend="aot_eager", fullgraph=True), requires_grad=False
        )
    _equal(eager, compiled)


def test_a_state_that_belongs_to_no_recipe_compiles_and_casts_dynamically(cpu_kernels):
    import copy

    state = make_forward_state(DelayedScaling(), H16, torch.device("cpu"))
    clone = copy.deepcopy(state)  # no recipe: no scale, no amax
    x, w, _ = _inputs(0, requires_grad=False)
    compiled = torch.compile(fp8_ops.gemm_fp8, backend="aot_eager", fullgraph=True)
    assert torch.equal(
        compiled(x, w, trans_b=True, config=H16, scaling_state=clone),
        fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=clone),
    )


# ── the ops' fakes and registration ───────────────────────────────────────────────────────────────────────────


def test_the_dual_op_mutates_only_its_amax_argument():
    schema = str(torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl.default._schema)
    assert re.search(r"Tensor\(a\d*!\)\? amax", schema), schema
    assert schema.count("!") == 1, schema  # nothing else is written in place


def test_every_refusal_of_the_route_still_comes_first_under_compile(cpu_kernels):
    x, w, _ = _inputs(0, requires_grad=False)
    state = make_forward_state(DelayedScaling(), H16, torch.device("cpu"))
    compiled = torch.compile(fp8_ops.gemm_fp8, backend="aot_eager", fullgraph=True)
    with pytest.raises(Exception, match="N and K must be multiples of 256"):
        compiled(x[:, :384], w[:, :384], trans_b=True, config=H16, scaling_state=state)


def test_the_h16_config_round_trips_through_the_compiler():
    source, globals_ = H16.__fx_repr__()
    assert eval(source, dict(globals_)) == H16
    assert hash(H16) == hash(dataclasses.replace(H16))
