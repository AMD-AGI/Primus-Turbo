###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Deferred weight gradients for the grouped ops: ``wgrad_sink`` on ``grouped_gemm``, ``grouped_gemm_fp8``,
``grouped_gemm_fp4``, ``grouped_mlp_fp8`` and ``grouped_mlp_fp4``.

The bar is bitwise, as for the dense ops (``test_deferred_wgrad.py``): a call with a sink must give the same
output, dX (and grad_probs for the MLPs) and dW as the call without one.

One task is pushed per call. It owns the stacked ``[E, ...]`` weight (the grouped GEMMs) or both stacked weights
``(w1, w2)`` (the MLPs, one task, params in that order). The dW kernels write every expert's slice, so an expert
with no tokens gets an all-zero slice exactly as on the immediate path.
"""

import dataclasses
import gc
import importlib
import inspect
import threading
import weakref
from dataclasses import dataclass
from typing import Callable, List, Optional

import pytest
import torch

from primus_turbo.pytorch.core.backend import GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    float8_e4m3,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
)
from primus_turbo.pytorch.ops import (
    grouped_gemm,
    grouped_gemm_fp4,
    grouped_gemm_fp8,
    grouped_mlp_fp4,
)
from primus_turbo.pytorch.ops.grouped_mlp_fp8 import grouped_mlp_fp8
from primus_turbo.pytorch.ops.quantization import set_sr_seed
from tests.pytorch.ops.deferred_wgrad_ref import (
    ListSink,
    run_tasks,
)
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    _det_seed,
    _int_view,
    fp4_config,
    make_generator,
    mx8_config,
    poison_allocator,
    poison_workspaces,
    randn,
    require_gfx950,
    require_mxfp4,
    require_mxfp8,
)


@pytest.fixture(autouse=True)
def _reset_backends():
    GlobalBackendManager.reset()
    yield
    GlobalBackendManager.reset()


# ---------------------------------------------------------------------------
# token distributions
# ---------------------------------------------------------------------------
DISTS = ["uniform", "ragged", "zero_first", "zero_mid", "zero_last", "one_expert"]


def make_lens(dist: str, experts: int, total: int, seed: int = 3) -> torch.Tensor:
    """int64 group lengths on the device, summing to ``total``."""
    if dist == "one_expert":
        lens = torch.zeros(experts, dtype=torch.int64)
        lens[min(1, experts - 1)] = total
        return lens.cuda()
    if dist == "uniform":
        lens = torch.full((experts,), total // experts, dtype=torch.int64)
    else:
        gen = torch.Generator().manual_seed(seed)
        w = 0.2 + 0.8 * torch.rand(experts, generator=gen)
        lens = (w / w.sum() * total).to(torch.int64)
    zero = {"zero_first": 0, "zero_mid": experts // 2, "zero_last": experts - 1}.get(dist)
    if zero is not None:
        assert experts >= 2
        lens[zero] = 0
    # the remainder goes to the last expert that may have tokens
    target = next(i for i in reversed(range(experts)) if i != zero)
    lens[target] += total - int(lens.sum())
    assert int(lens.sum()) == total and int(lens.min()) >= 0
    return lens.cuda()


def empty_experts(lens: torch.Tensor) -> List[int]:
    return [i for i, n in enumerate(lens.tolist()) if n == 0]


# ---------------------------------------------------------------------------
# the grouped GEMM cases: one entry per op / recipe
# ---------------------------------------------------------------------------
def _fp8(config_fn, trans_b=True):
    return lambda a, w, lens, **kw: grouped_gemm_fp8(
        a, w, lens, trans_b=trans_b, out_dtype=a.dtype, config=config_fn(), **kw
    )


def _bw_config():
    return Float8QuantConfig(
        granularity=ScalingGranularity.BLOCKWISE, block_size=128, scale_dtype=ScaleDtype.FP32
    )


def _rw_config():
    return Float8QuantConfig(granularity=ScalingGranularity.ROWWISE)


@dataclass
class GCase:
    name: str
    op: Callable  # (a, w, lens, **kw) -> out
    trans_b: bool = True  # the weight is [E, N, K] (True) or [E, K, N]
    needs: Optional[Callable] = None
    # shapes (K, N) the op accepts
    shapes: tuple = ((512, 384),)
    # an expert without tokens has a defined (all +0) dW slice. The FP4 variable-K kernels do not promise it;
    # the FP4 cases below set True because it was measured.
    empty_defined: bool = True
    bf16_only: bool = False
    sr: bool = False  # stochastic rounding: the seed is reset before each call

    def call(self, a, w, lens, sink=None, **extra):
        kw = dict(extra)
        if sink is not None:
            kw["wgrad_sink"] = sink
        if self.sr:
            set_sr_seed(7)
        return self.op(a, w, lens, **kw)

    def call_plain(self, a, w, lens):  # never mentions wgrad_sink: runs on the base revision too
        return self.op(a, w, lens)

    def skip_unless_supported(self):
        if self.needs is not None:
            self.needs()

    def weight_shape(self, e, k, n):
        return (e, n, k) if self.trans_b else (e, k, n)


GCASES = {
    c.name: c
    for c in [
        GCase(
            "bf16_nt",
            lambda a, w, lens, **kw: grouped_gemm(a, w, lens, trans_b=True, **kw),
            shapes=((512, 384), (448, 352)),
        ),
        GCase(
            "bf16_nn",
            lambda a, w, lens, **kw: grouped_gemm(a, w, lens, trans_b=False, **kw),
            trans_b=False,
        ),
        GCase(
            "fp8_tensorwise",
            _fp8(lambda: Float8QuantConfig()),
            shapes=((512, 384), (704, 352)),  # 704 and 352 are not multiples of 128: padded operands
        ),
        GCase("fp8_tensorwise_nn", _fp8(lambda: Float8QuantConfig(), trans_b=False), trans_b=False),
        GCase("fp8_rowwise", _fp8(_rw_config)),
        GCase("fp8_rowwise_nn", _fp8(_rw_config, trans_b=False), trans_b=False),
        GCase("fp8_blockwise", _fp8(_bw_config), bf16_only=True),
        GCase("fp8_blockwise_nn", _fp8(_bw_config, trans_b=False), trans_b=False, bf16_only=True),
        GCase("fp8_mx", _fp8(mx8_config), needs=require_mxfp8),
        GCase(
            "fp4_mx",
            lambda a, w, lens, **kw: grouped_gemm_fp4(
                a, w, lens, trans_b=True, out_dtype=a.dtype, config=fp4_config(), **kw
            ),
            needs=require_mxfp4,
            shapes=((512, 384), (704, 352)),
            # the kernel does not promise it; the tests assert an all-zero dW slice for an empty expert on the
            # immediate and the deferred path, and compare the two bitwise
            empty_defined=True,
        ),
    ]
}
GCASE_PARAMS = [pytest.param(n, id=n) for n in GCASES]
# grouped FP4 with stochastic rounding of the gradient quantization. Not in GCASES: its calls draw from the SR stream, so
# only the tests that reset the seed (GCase.call does) can compare two calls.
GSR_CASE = GCase(
    "fp4_mx_sr",
    lambda a, w, lens, **kw: grouped_gemm_fp4(
        a,
        w,
        lens,
        trans_b=True,
        out_dtype=a.dtype,
        config=dataclasses.replace(fp4_config(), use_gradient_sr=True),
        **kw,
    ),
    needs=require_mxfp4,
    shapes=((512, 384), (704, 352)),
    # the kernel does not promise it; the tests assert an all-zero dW slice for an empty expert on the
    # immediate and the deferred path, and compare the two bitwise
    empty_defined=True,
    sr=True,
)
# one representative per implementation (Function), for the cheaper tests
GCASE_REPS = [
    pytest.param(n, id=n)
    for n in ("bf16_nt", "fp8_tensorwise", "fp8_rowwise", "fp8_blockwise", "fp8_mx", "fp4_mx")
]


def make_inputs(case: GCase, lens: torch.Tensor, k: int, n: int, dtype, seed: int):
    gen = make_generator(seed)
    total = int(lens.sum())
    a = randn((total, k), dtype, gen)
    w = randn(case.weight_shape(len(lens), k, n), dtype, gen, scale=0.05)
    g = randn((total, n), dtype, gen)
    return a, w, g


# ---------------------------------------------------------------------------
# immediate vs deferred
# ---------------------------------------------------------------------------
def _same_bits(x: torch.Tensor, y: torch.Tensor) -> bool:
    return x.shape == y.shape and x.dtype == y.dtype and bool((_int_view(x) == _int_view(y)).all())


def _same_bits_on(x: torch.Tensor, y: torch.Tensor, lens, defined: bool) -> bool:
    """Equal everywhere, or (an op that leaves an empty expert's slice undefined) on the experts with tokens."""
    if defined:
        return _same_bits(x, y)
    keep = [i for i, n in enumerate(lens.tolist()) if n > 0]
    return _same_bits(x[keep], y[keep])


def _param(w0, grad_mode, prior):
    w = torch.nn.Parameter(w0.clone())
    hooks = []
    w.register_post_accumulate_grad_hook(lambda p: hooks.append(1))
    if grad_mode == "fp32_accum":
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


def _immediate(case, a0, w0, lens, g, grad_mode, sentinel):
    w, hooks = _param(w0, grad_mode, _prior(grad_mode, w0))
    a = a0.clone().requires_grad_(True)
    poison_allocator(sentinel)
    out = case.call(a, w, lens)
    poison_workspaces(sentinel)
    out.backward(g)
    torch.cuda.synchronize()
    return out.detach(), a.grad, w.grad, len(hooks)


def _deferred(case, a0, w0, lens, g, grad_mode, sentinel):
    prior = _prior(grad_mode, w0)
    w, hooks = _param(w0, grad_mode, prior)
    a = a0.clone().requires_grad_(True)
    sink = ListSink()
    poison_allocator(sentinel)
    out = case.call(a, w, lens, sink)
    poison_workspaces(sentinel)
    out.backward(g)
    torch.cuda.synchronize()
    # backward made no weight gradient and ran no accumulator
    assert len(sink.tasks) == 1 and sink.tasks[0].params == (w,)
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


def check_bitwise(case, e, k, n, dtype, dist, grad_mode, total, seed=0):
    case.skip_unless_supported()
    if case.bf16_only and dtype != torch.bfloat16:
        pytest.skip(f"{case.name}: bf16 only")
    lens = make_lens(dist, e, total)
    a0, w0, g = make_inputs(case, lens, k, n, dtype, seed=1000 + total + n + seed)
    i_out, i_dx, i_dw, i_hooks = _immediate(case, a0, w0, lens, g, grad_mode, 0x7D)
    d_out, d_dx, d_dw, d_hooks, d_raw = _deferred(case, a0, w0, lens, g, grad_mode, 0x7E)
    assert _same_bits(i_out, d_out), "forward output differs"
    assert _same_bits(i_dx, d_dx), "dX differs"
    assert _same_bits_on(i_dw, d_dw, lens, case.empty_defined), "param.grad differs"
    assert i_hooks == d_hooks == 1
    assert d_raw.shape == w0.shape and d_raw.dtype == w0.dtype
    if grad_mode == "fresh":
        assert _same_bits_on(i_dw, d_raw, lens, case.empty_defined), "task dW differs from the immediate dW"
        assert i_dw.stride() == d_raw.stride(), "task dW has another layout than the immediate dW"
    if case.empty_defined:
        # an expert with no tokens: an all-zero slice, +0.0 bits, as on the immediate path
        for i in empty_experts(lens):
            assert not bool(_int_view(d_raw[i]).any()), f"expert {i} (no tokens) has a non-zero dW slice"
            if grad_mode == "fresh":  # otherwise param.grad also holds what was accumulated before
                assert not bool(_int_view(i_dw[i]).any()), (
                    f"expert {i} (no tokens): immediate slice is not zero"
                )


# T-10: every op x every token distribution, 8 experts, a total that is off every padding multiple
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("case_name", GCASE_PARAMS)
def test_grouped_deferred_bitwise_distributions(case_name, dist):
    check_bitwise(GCASES[case_name], 8, 512, 384, torch.bfloat16, dist, "fresh", total=8 * 80 + 13)


@pytest.mark.parametrize("grad_mode", ["fresh", "fp32_accum"])
@pytest.mark.parametrize("dist", ["ragged", "zero_mid", "one_expert"])
def test_grouped_fp4_sr_deferred_bitwise(dist, grad_mode):
    """grouped_gemm_fp4 with SR: the stochastic grad_out quantization stays in backward, so the bits match."""
    check_bitwise(GSR_CASE, 8, 512, 384, torch.bfloat16, dist, grad_mode, total=8 * 80 + 13)


def test_grouped_fp4_sr_seed_counter_matches_immediate():
    """The seed stream after a deferred call continues exactly as after an immediate one (grouped_gemm_fp4.py docstring)."""
    GSR_CASE.skip_unless_supported()
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(GSR_CASE, lens, 512, 384, torch.bfloat16, seed=71)
    gen = make_generator(78)
    a_next = randn((256, 512), torch.bfloat16, gen)
    w_next = randn((2, 384, 512), torch.bfloat16, gen, scale=0.05)
    l_next = torch.tensor([128, 128], device="cuda")
    sr_config = dataclasses.replace(fp4_config(), use_gradient_sr=True)

    def after(sink):
        a = a0.clone().requires_grad_(True)
        w = torch.nn.Parameter(w0.clone())
        GSR_CASE.call(a, w, lens, sink).backward(g)  # GSR_CASE.call seeds the stream
        if sink is not None:
            run_tasks(sink.tasks)
        an = a_next.clone().requires_grad_(True)  # the next SR draw continues the stream
        out = grouped_gemm_fp4(an, w_next, l_next, trans_b=True, config=sr_config)
        out.backward(torch.ones_like(out))
        return an.grad

    assert _same_bits(after(None), after(ListSink()))


# expert counts: an EP shard has few local experts (2), a flat layer many (32); E=1 is the single-expert branch
@pytest.mark.parametrize("dist", ["uniform", "zero_mid"])
@pytest.mark.parametrize("e", [2, 4, 32])
@pytest.mark.parametrize("case_name", GCASE_REPS)
def test_grouped_deferred_bitwise_expert_counts(case_name, e, dist):
    check_bitwise(GCASES[case_name], e, 512, 384, torch.bfloat16, dist, "fresh", total=e * 64 + 7)


# shapes whose K / N are not multiples of 128 (padded operands, m_real / n_real recovery)
@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_tensorwise", "fp4_mx"])
def test_grouped_deferred_bitwise_unaligned_kn(case_name):
    check_bitwise(
        GCASES[case_name],
        4,
        *GCASES[case_name].shapes[1],
        torch.bfloat16,
        "ragged",
        "fresh",
        total=4 * 96 + 5,
    )


@pytest.mark.parametrize("grad_mode", ["bf16_accum", "fp32_accum"])
@pytest.mark.parametrize("case_name", GCASE_REPS)
def test_grouped_deferred_bitwise_grad_modes(case_name, grad_mode):
    check_bitwise(GCASES[case_name], 8, 512, 384, torch.bfloat16, "zero_mid", grad_mode, total=8 * 80 + 13)


@pytest.mark.parametrize("case_name", GCASE_PARAMS)
def test_grouped_deferred_bitwise_fp16(case_name):
    check_bitwise(GCASES[case_name], 8, 512, 384, torch.float16, "ragged", "fresh", total=8 * 80 + 13)


def test_grouped_deferred_single_expert_branch():
    """bf16 with one expert takes the dense hipBLASLt path (and has a zero-token special case)."""
    case = GCASES["bf16_nt"]
    check_bitwise(case, 1, 512, 384, torch.bfloat16, "uniform", "fresh", total=200)
    check_bitwise(case, 1, 512, 384, torch.bfloat16, "uniform", "fp32_accum", total=200)


def test_grouped_deferred_single_expert_no_tokens():
    """One expert and no token routed to it: dX and dW are zeros, the task still hands back a zero dW."""
    case = GCASES["bf16_nt"]
    w0 = randn((1, 384, 512), torch.bfloat16, make_generator(4), scale=0.05)
    lens = torch.zeros(1, dtype=torch.int64, device="cuda")
    a0 = torch.empty((0, 512), dtype=torch.bfloat16, device="cuda")
    g = torch.empty((0, 384), dtype=torch.bfloat16, device="cuda")
    i = _immediate(case, a0, w0, lens, g, "fresh", 0x7D)
    d = _deferred(case, a0, w0, lens, g, "fresh", 0x7E)
    assert _same_bits(i[0], d[0]) and _same_bits(i[2], d[2]) and _same_bits(i[2], d[4])
    assert not bool(_int_view(d[4]).any())
    assert i[2].stride() == d[4].stride()


def test_grouped_deferred_a_without_grad():
    """An activation that needs no gradient still gets its dW: the Function has a backward through the weight."""
    case = GCASES["bf16_nt"]
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=7)
    _, _, i_dw, _ = _immediate(case, a0, w0, lens, g, "fresh", 0x7D)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    out = case.call(a0.clone(), w, lens, sink)
    out.backward(g)
    assert len(sink.tasks) == 1
    assert _same_bits(sink.tasks[0].compute()[0], i_dw)


def test_grouped_weight_without_grad_makes_no_task():
    case = GCASES["fp8_tensorwise"]
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=8)
    a = a0.clone().requires_grad_(True)
    sink = ListSink()
    out = case.call(a, w0.clone(), lens, sink)  # a plain tensor that needs no gradient
    out.backward(g)
    assert sink.tasks == [] and a.grad is not None


def test_grouped_deferred_tail_rows_beyond_the_groups():
    """A fixed-capacity dispatch buffer: rows past sum(group_lens) are stale and must not reach dW."""
    require_gfx950("the over-allocated FlyDSL grouped layouts")
    case = GCASES["fp4_mx"]
    case.skip_unless_supported()
    lens = make_lens("zero_first", 4, 4 * 64)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=9)
    pad = 224
    gen = make_generator(10)
    a_pad = torch.cat([a0, randn((pad, 512), torch.bfloat16, gen)])
    g_pad = torch.cat([g, randn((pad, 384), torch.bfloat16, gen)])

    def run(sink):
        w = torch.nn.Parameter(w0.clone())
        a = a_pad.clone().requires_grad_(True)
        out = case.call(a, w, lens, sink)
        out.backward(g_pad)
        dw = w.grad if sink is None else run_tasks(sink.tasks)[0][0]
        return out.detach(), dw

    i_out, i_dw = run(None)
    d_out, d_dw = run(ListSink())
    assert _same_bits(i_out[: int(lens.sum())], d_out[: int(lens.sum())])
    assert _same_bits_on(i_dw, d_dw, lens, False)


# ---------------------------------------------------------------------------
# T-11: grouped MLPs
# ---------------------------------------------------------------------------
@dataclass
class MCase:
    name: str
    op: Callable  # (x, w1, w2, probs, lens, **kw) -> out
    shape: tuple  # (M, K, I, E)
    needs: Optional[Callable] = None
    sr: bool = False

    def call(self, x, w1, w2, probs, lens, sink=None, **extra):
        kw = dict(extra)
        if sink is not None:
            kw["wgrad_sink"] = sink
        return self.op(x, w1, w2, probs, lens, **kw)

    def skip_unless_supported(self):
        if self.needs is not None:
            self.needs()


def _mlp8(config_fn, activation="silu", clamp=None):
    return lambda x, w1, w2, probs, lens, **kw: grouped_mlp_fp8(
        x,
        w1,
        w2,
        lens,
        probs=probs,
        trans_w1=True,
        trans_w2=True,
        config=config_fn(),
        activation=activation,
        clamp_limit=clamp,
        **kw,
    )


def _mlp4(sr=False, activation="silu", clamp=None):
    return lambda x, w1, w2, probs, lens, **kw: grouped_mlp_fp4(
        x,
        w1,
        w2,
        lens,
        probs=probs,
        trans_w1=True,
        trans_w2=True,
        config=dataclasses.replace(Float4QuantConfig(), use_gradient_sr=sr),
        activation=activation,
        clamp_limit=clamp,
        **kw,
    )


MCASES = {
    c.name: c
    for c in [
        MCase("fp8_tensorwise", _mlp8(lambda: Float8QuantConfig()), (1024, 1024, 512, 4)),
        MCase(
            "fp8_tensorwise_gelu_clamp", _mlp8(lambda: Float8QuantConfig(), "gelu", 1.0), (1024, 1024, 320, 4)
        ),
        MCase(
            "fp8_mx",
            _mlp8(mx8_config),
            (1024, 1024, 512, 4),
            needs=lambda: (require_mxfp8(), require_gfx950("MXFP8 GLU")),
        ),
        MCase("fp4_mx", _mlp4(), (1024, 896, 512, 4), needs=require_mxfp4),
        MCase(
            "fp4_mx_gelu_clamp", _mlp4(activation="gelu", clamp=0.1), (1024, 896, 320, 4), needs=require_mxfp4
        ),
        MCase("fp4_mx_sr", _mlp4(sr=True), (1024, 896, 512, 4), needs=require_mxfp4, sr=True),
    ]
}
MCASE_PARAMS = [pytest.param(n, id=n) for n in MCASES]


def make_mlp_inputs(case: MCase, dist: str, seed: int = 5):
    m, k, i, e = case.shape
    lens = make_lens(dist, e, m)
    gen = make_generator(seed)
    x = randn((m, k), torch.bfloat16, gen, scale=0.1)
    w1 = randn((e, 2 * i, k), torch.bfloat16, gen, scale=0.05)
    w2 = randn((e, k, i), torch.bfloat16, gen, scale=0.02)
    probs = torch.rand(m, device="cuda", dtype=torch.float32, generator=gen) + 0.25
    g = randn((m, k), torch.bfloat16, gen)
    return lens, x, w1, w2, probs, g


def _mlp_run(case, lens, x0, w10, w20, probs0, g, sink, sentinel, grad_mode="fresh"):
    p1, h1 = _param(w10, grad_mode, _prior(grad_mode, w10))
    p2, h2 = _param(w20, grad_mode, _prior(grad_mode, w20))
    x = x0.clone().requires_grad_(True)
    probs = probs0.clone().requires_grad_(True)
    poison_allocator(sentinel)
    if case.sr:
        set_sr_seed(7)
    out = case.call(x, p1, p2, probs, lens, sink)
    poison_workspaces(sentinel)
    out.backward(g)
    torch.cuda.synchronize()
    raw = None
    if sink is not None:
        assert len(sink.tasks) == 1 and sink.tasks[0].params == (p1, p2)
        assert len(h1) == len(h2) == 0
        poison_allocator(sentinel ^ 0x55)
        poison_workspaces(sentinel ^ 0x55)
        raw = run_tasks(sink.tasks)[0]
        torch.cuda.synchronize()
    assert len(h1) == len(h2) == 1
    return out.detach(), x.grad, probs.grad, p1.grad, p2.grad, raw


@pytest.mark.parametrize("dist", ["uniform", "ragged", "zero_first", "zero_mid", "zero_last", "one_expert"])
@pytest.mark.parametrize("case_name", MCASE_PARAMS)
def test_grouped_mlp_deferred_bitwise(case_name, dist):
    case = MCASES[case_name]
    case.skip_unless_supported()
    lens, x0, w10, w20, probs0, g = make_mlp_inputs(case, dist)
    imm = _mlp_run(case, lens, x0, w10, w20, probs0, g, None, 0x7D)
    dfr = _mlp_run(case, lens, x0, w10, w20, probs0, g, ListSink(), 0x7E)
    for name, i, d in zip(("out", "dX", "grad_probs", "dW1", "dW2"), imm[:5], dfr[:5]):
        assert _same_bits(i, d), f"{name} differs"
    assert _same_bits(imm[3], dfr[5][0]) and _same_bits(imm[4], dfr[5][1]), "task dW differs"
    assert imm[3].stride() == dfr[5][0].stride() and imm[4].stride() == dfr[5][1].stride()
    for i in empty_experts(lens):
        for dw in dfr[5]:
            assert not bool(_int_view(dw[i]).any()), f"expert {i} (no tokens) has a non-zero dW slice"


@pytest.mark.parametrize("grad_mode", ["bf16_accum", "fp32_accum"])
@pytest.mark.parametrize("case_name", ["fp8_tensorwise", "fp8_mx", "fp4_mx"])
def test_grouped_mlp_deferred_grad_modes(case_name, grad_mode):
    case = MCASES[case_name]
    case.skip_unless_supported()
    lens, x0, w10, w20, probs0, g = make_mlp_inputs(case, "zero_mid")
    imm = _mlp_run(case, lens, x0, w10, w20, probs0, g, None, 0x7D, grad_mode)
    dfr = _mlp_run(case, lens, x0, w10, w20, probs0, g, ListSink(), 0x7E, grad_mode)
    for name, i, d in zip(("out", "dX", "grad_probs", "dW1", "dW2"), imm[:5], dfr[:5]):
        assert _same_bits(i, d), f"{name} differs"


def test_grouped_mlp_sr_seed_counter_matches_immediate():
    """The SR grad_out quantization stays in backward, so the seed stream advances as without a sink."""
    case = MCASES["fp4_mx_sr"]
    case.skip_unless_supported()
    lens, x0, w10, w20, probs0, g = make_mlp_inputs(case, "ragged")
    gen = make_generator(77)
    a_next = randn((256, 512), torch.bfloat16, gen)
    w_next = randn((2, 384, 512), torch.bfloat16, gen, scale=0.05)
    l_next = torch.tensor([128, 128], device="cuda")
    sr_config = dataclasses.replace(fp4_config(), use_gradient_sr=True)

    def after(sink):
        # set_sr_seed(7) runs inside _mlp_run, before its forward; the next SR draw continues the stream
        _mlp_run(case, lens, x0, w10, w20, probs0, g, sink, 0x7D)
        a = a_next.clone().requires_grad_(True)
        out = grouped_gemm_fp4(a, w_next, l_next, trans_b=True, config=sr_config)
        out.backward(torch.ones_like(out))
        return a.grad

    assert _same_bits(after(None), after(ListSink()))


# ---------------------------------------------------------------------------
# T-4: refusals, no side effects
# ---------------------------------------------------------------------------
def _quantized_weight(w0):
    return QuantizedTensor.quantize(w0.detach(), float8_e4m3, ScalingGranularity.TENSORWISE)


@pytest.mark.parametrize("case_name", GCASE_PARAMS)
def test_grouped_refusals_have_no_side_effects(case_name, monkeypatch):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=11)
    a = a0.clone().requires_grad_(True)
    sink = ListSink()

    # non-leaf weight (a cast, view or to_local of a Parameter)
    w = torch.nn.Parameter(w0.clone())
    with pytest.raises(ValueError, match="leaf"):
        case.call(a, w * 1.0, lens, sink)
    with pytest.raises(ValueError, match="leaf"):
        case.call(a, w.view(*w.shape), lens, sink)

    # a sink without push
    with pytest.raises(ValueError, match="push"):
        case.call(a, w, lens, object())

    # fused main_grad accumulation: refused before the weight is flagged
    w.main_grad = torch.zeros_like(w, dtype=torch.float32)
    w.grad_added_to_main_grad = False
    with pytest.raises(ValueError, match="fuse_bgrad_accum_pattern"):
        case.call(a, w, lens, sink, fuse_bgrad_accum_pattern="megatron")
    assert w.grad_added_to_main_grad is False

    # quantized weights
    if case_name.startswith("fp8_tensorwise") or case_name.startswith("fp8_rowwise"):
        qw = _quantized_weight(w0)
        with pytest.raises(ValueError, match="quantized"):
            case.call(a, qw, lens, sink)
        with pytest.raises(ValueError, match="quantized"):
            case.call(a, QuantizedTensorPair(qw, None), lens, sink)

    # stream capture, forward
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="CUDA graph"):
        case.call(a, w, lens, sink)
    monkeypatch.undo()

    # stream capture, backward (the forward ran before the capture started)
    out = case.call(a, w, lens, sink)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph"):
        out.backward(g)
    monkeypatch.undo()

    assert sink.tasks == [], "a refused call pushed a task"


@pytest.mark.parametrize("case_name", MCASE_PARAMS)
def test_grouped_mlp_refusals_have_no_side_effects(case_name, monkeypatch):
    case = MCASES[case_name]
    case.skip_unless_supported()
    lens, x0, w10, w20, probs0, g = make_mlp_inputs(case, "ragged")
    x = x0.clone().requires_grad_(True)
    probs = probs0.clone().requires_grad_(True)
    w1, w2 = torch.nn.Parameter(w10.clone()), torch.nn.Parameter(w20.clone())
    sink = ListSink()

    with pytest.raises(ValueError, match="leaf"):
        case.call(x, w1 * 1.0, w2, probs, lens, sink)
    with pytest.raises(ValueError, match="leaf"):
        case.call(x, w1, w2.view(*w2.shape), probs, lens, sink)
    with pytest.raises(ValueError, match="push"):
        case.call(x, w1, w2, probs, lens, object())

    # one weight needs a gradient and the other does not: the single task owns both
    w2_frozen = torch.nn.Parameter(w20.clone(), requires_grad=False)
    with pytest.raises(ValueError, match="every weight"):
        case.call(x, w1, w2_frozen, probs, lens, sink)

    for w in (w1, w2):
        w.main_grad = torch.zeros_like(w, dtype=torch.float32)
        w.grad_added_to_main_grad = False
    with pytest.raises(ValueError, match="fuse_wgrad_accum_pattern"):
        case.call(x, w1, w2, probs, lens, sink, fuse_wgrad_accum_pattern="megatron")
    assert w1.grad_added_to_main_grad is False and w2.grad_added_to_main_grad is False

    qw = _quantized_weight(w10)
    with pytest.raises(ValueError, match="quantized"):
        case.call(x, qw, w2, probs, lens, sink)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="CUDA graph"):
        case.call(x, w1, w2, probs, lens, sink)
    monkeypatch.undo()
    out = case.call(x, w1, w2, probs, lens, sink)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph"):
        out.backward(g)
    monkeypatch.undo()
    assert sink.tasks == []


def test_grouped_fp8_fp4_backward_config_still_refused_with_a_sink():
    """The grouped FP8 ops have no MXFP4 backward: the config is refused with or without a sink, same error."""
    require_mxfp4()
    lens = make_lens("uniform", 4, 4 * 64)
    case = GCASES["fp8_mx"]
    a0, w0, _ = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=12)
    cfg = dataclasses.replace(
        mx8_config(), dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, fp4_backward=fp4_config()
    )
    w = torch.nn.Parameter(w0.clone())
    for sink in (None, ListSink()):
        kw = {} if sink is None else {"wgrad_sink": sink}
        with pytest.raises(ValueError, match="fp4_backward"):
            grouped_gemm_fp8(a0, w, lens, trans_b=True, config=cfg, **kw)


MEGA_MOE_REFUSALS = [
    "fused_mega_moe",
    "fused_mega_moe_stage1",
    "fused_mega_moe_stage2",
    "fused_mega_moe_fp8_stage1",
    "fused_mega_moe_fp8_stage2",
]


@pytest.mark.parametrize("name", MEGA_MOE_REFUSALS)
def test_mega_moe_refuses_wgrad_sink(name):
    """The mega-MoE ops redispatch x across ranks in the dW1 backward: a deferred dW1 cannot be replayed."""
    mod = pytest.importorskip(
        "primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8"
        if "fp8" in name
        else "primus_turbo.pytorch.ops.moe.fused_mega_moe"
    )
    fn = getattr(mod, name)
    required = sum(
        1
        for p in inspect.signature(fn).parameters.values()
        if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD
    )
    # refused before any argument is looked at: nothing is dispatched
    with pytest.raises(ValueError, match="wgrad_sink"):
        fn(*([None] * required), wgrad_sink=ListSink())


def test_wgrad_sink_refuses_weight_segments():
    """``b`` as a sequence of more than one segment runs ``GroupedGemmSegmentsFunc``, which has no deferred path: a sink is
    refused up front, before any operand is looked at. A one-element sequence is the plain tensor and is not refused."""
    sink = ListSink()
    a = torch.empty(8, 16, dtype=torch.bfloat16)
    segments = [torch.empty(2, 16, 16, dtype=torch.bfloat16), torch.empty(2, 16, 16, dtype=torch.bfloat16)]
    lens = torch.tensor([2, 2, 2, 2], dtype=torch.int64)
    offs = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64)
    with pytest.raises(ValueError, match="wgrad_sink does not take weight segments"):
        grouped_gemm(a, segments, lens, offs, wgrad_sink=sink)
    assert sink.tasks == []


@pytest.mark.parametrize("op", ["grouped_gemm_fp8", "grouped_mlp_fp8"])
def test_gfx1250_mx_layout_refuses_a_sink(op, monkeypatch):
    """On gfx1250 the MX GEMMs read their own operand layout, not validated for a deferred dW: refused, before any
    quantization. Run here on gfx950 with the arch query and the recipe lookup replaced."""
    require_mxfp8()
    mod = importlib.import_module(f"primus_turbo.pytorch.ops.{op}")
    recipes = ("a", "a_t", "w")
    monkeypatch.setattr(mod, "is_gfx1250", lambda: True)
    monkeypatch.setattr(mod, "mx1250_recipes", lambda *a, **kw: recipes)
    sink = ListSink()
    if op == "grouped_gemm_fp8":
        case = GCASES["fp8_mx"]
        lens = make_lens("ragged", 4, 4 * 64 + 5)
        a0, w0, _ = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=15)
        w = torch.nn.Parameter(w0.clone())
        with pytest.raises(ValueError, match="gfx1250 operand layout"):
            case.call(a0.clone().requires_grad_(True), w, lens, sink)
    else:
        case = MCASES["fp8_mx"]
        lens, x0, w10, w20, probs0, _ = make_mlp_inputs(case, "ragged")
        w1, w2 = torch.nn.Parameter(w10.clone()), torch.nn.Parameter(w20.clone())
        with pytest.raises(ValueError, match="gfx1250 operand layout"):
            case.call(x0.clone().requires_grad_(True), w1, w2, probs0, lens, sink)
    assert sink.tasks == []


def test_grouped_mlp_fp4_refuses_a_sink_with_a_lazy_permuted_activation():
    """The H1 gather fusion hands the MLP a placeholder plus the un-permuted source; the handoff is not validated for a
    deferred dW, so the sink is refused (and the handoff entry is consumed, not leaked)."""
    moe_gather = importlib.import_module("primus_turbo.pytorch.ops.moe_gather")
    case = MCASES["fp4_mx"]
    case.skip_unless_supported()
    lens, x0, w10, w20, probs0, _ = make_mlp_inputs(case, "ragged")
    m, k = x0.shape
    src = x0.clone()
    dest2src = torch.arange(m, device="cuda", dtype=torch.int32)
    placeholder = torch.empty(1, k, dtype=x0.dtype, device="cuda").expand(m, k)
    w1, w2 = torch.nn.Parameter(w10.clone()), torch.nn.Parameter(w20.clone())
    sink = ListSink()
    try:
        moe_gather.register_permuted_activation_seam(placeholder, src, dest2src, probs0)
        with pytest.raises(ValueError, match="lazy permuted activation"):
            case.call(placeholder, w1, w2, probs0, lens, sink)
        assert not moe_gather._PERMUTED_ACTIVATION_SEAM_TABLE
    finally:
        moe_gather._PERMUTED_ACTIVATION_SEAM_TABLE.clear()
    assert sink.tasks == []


# ---------------------------------------------------------------------------
# T-5: mutation guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", GCASE_REPS)
def test_grouped_inplace_write_to_held_operand_raises(case_name):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=21)
    n_operands = len(_task_for(case, a0, w0, lens, g)._operands)
    assert n_operands >= 2
    for victim in range(n_operands):  # every held operand, group tables included
        task = _task_for(case, a0, w0, lens, g)
        torch.autograd.graph.increment_version(
            task._operands[victim]
        )  # an in-place write, as autograd sees it
        with pytest.raises(RuntimeError, match="modified in place"):
            task.compute()
        task.release()


def _task_for(case, a0, w0, lens, g):
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    case.call(a, w, lens.clone(), sink).backward(g.clone())
    return sink.tasks[0]


def test_grouped_inplace_write_to_user_activation_raises():
    """bf16 keeps the caller's own activation: writing it after backward would change dW."""
    case = GCASES["bf16_nt"]
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=22)
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    case.call(a, w, lens, sink).backward(g)
    with torch.no_grad():
        a.mul_(2)
    with pytest.raises(RuntimeError, match="modified in place"):
        sink.tasks[0].compute()


def test_grouped_compute_twice_and_after_release_raise():
    case = GCASES["bf16_nt"]
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=24)
    task = _task_for(case, a0, w0, lens, g)
    task.compute()
    with pytest.raises(RuntimeError, match="already called"):
        task.compute()
    task = _task_for(case, a0, w0, lens, g)
    task.release()
    with pytest.raises(RuntimeError, match="released"):
        task.compute()


def test_grouped_bf16_data_swap_between_forward_and_backward_raises():
    """The bf16 path saves a detach() alias of the weight; after `w.data = other` dX would read the old storage."""
    case = GCASES["bf16_nt"]
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=25)
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    out = case.call(a, w, lens, sink)
    w.data = w0.clone() * 2
    with pytest.raises(RuntimeError, match="storage changed"):
        out.backward(g)
    assert sink.tasks == []


# ---------------------------------------------------------------------------
# T-6: one weight used three times
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("grad_mode", ["fresh", "fp32_accum"])
@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_tensorwise", "fp8_mx", "fp4_mx"])
def test_grouped_weight_used_three_times(case_name, grad_mode):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("zero_mid", 4, 4 * 64 + 5)
    k, n = 512, 384
    gen = make_generator(31)
    total = int(lens.sum())
    xs = [randn((total, k), torch.bfloat16, gen) for _ in range(3)]
    gs = [randn((total, n), torch.bfloat16, gen) for _ in range(3)]
    w0 = randn(case.weight_shape(4, k, n), torch.bfloat16, gen, scale=0.05)

    def run(sink):
        w, hooks = _param(w0, grad_mode, _prior(grad_mode, w0))
        a = [x.clone().requires_grad_(True) for x in xs]
        loss = sum((case.call(a[i], w, lens, sink) * gs[i]).float().sum() for i in range(3))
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
    assert _same_bits_on(w_i.grad, w_d.grad, lens, case.empty_defined)


# ---------------------------------------------------------------------------
# T-7: threads and streams
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_mx"])
def test_grouped_push_on_engine_thread_compute_elsewhere(case_name):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=41)
    _, _, i_dw, _ = _immediate(case, a0, w0, lens, g, "fresh", 0x7D)
    sink = ListSink()
    case.call(a0.clone().requires_grad_(True), torch.nn.Parameter(w0.clone()), lens, sink).backward(g)
    assert sink.threads[0] != threading.get_ident(), "backward ran on the calling thread"
    assert _same_bits(sink.tasks[0].compute()[0], i_dw)

    sink = ListSink()
    case.call(a0.clone().requires_grad_(True), torch.nn.Parameter(w0.clone()), lens, sink).backward(g)
    box = []
    t = threading.Thread(target=lambda: box.append(sink.tasks[0].compute()[0]))
    t.start()
    t.join()
    torch.cuda.synchronize()
    assert _same_bits(box[0], i_dw)


@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_mx", "fp4_mx"])
def test_grouped_compute_on_other_stream_waits_for_push_stream(case_name):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 8, 8 * 128 + 9)
    a0, w0, g = make_inputs(case, lens, 1024, 1024, torch.bfloat16, seed=42)
    _, _, i_dw, _ = _immediate(case, a0, w0, lens, g, "fresh", 0x7D)
    side = torch.cuda.Stream()
    sink = ListSink()
    w = torch.nn.Parameter(w0.clone())
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        a = a0.clone().requires_grad_(True)
        out = case.call(a, w, lens, sink)
        torch.cuda._sleep(2_000_000_000)  # the backward kernels queue behind this
        out.backward(g)
    dw = sink.tasks[0].compute()[0]
    assert sink.tasks[0]._stream == side
    torch.cuda.synchronize()
    assert _same_bits_on(dw, i_dw, lens, case.empty_defined)


# ---------------------------------------------------------------------------
# T-8: released tasks free memory
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_mx", "fp4_mx"])
def test_grouped_release_frees_operands(case_name):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 8, 8 * 128 + 9)
    a0, w0, g0 = make_inputs(case, lens, 1024, 1024, torch.bfloat16, seed=51)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()

    def make_task():
        a = a0.clone().requires_grad_(True)
        g = g0.clone()
        case.call(a, w, lens, sink).backward(g)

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
    assert all(r() is None or r() is lens for r in refs), "released task still references its operands"
    assert torch.cuda.memory_allocated() < held, "release() freed nothing"


def test_grouped_mlp_release_frees_operands():
    case = MCASES["fp8_tensorwise"]
    lens, x0, w10, w20, probs0, g = make_mlp_inputs(case, "ragged")
    p1, p2 = torch.nn.Parameter(w10.clone()), torch.nn.Parameter(w20.clone())
    sink = ListSink()

    def make_task():
        x = x0.clone().requires_grad_(True)
        probs = probs0.clone().requires_grad_(True)
        case.call(x, p1, p2, probs, lens, sink).backward(g.clone())

    make_task()
    gc.collect()
    torch.cuda.synchronize()
    task = sink.tasks[0]
    held = torch.cuda.memory_allocated()
    task.release()
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() < held


# ---------------------------------------------------------------------------
# T-9: compile (graph break around the sink call)
# ---------------------------------------------------------------------------
def _compile_body(case, lens):
    def body(a, w, sink):
        return case.call(a * 1.0, w, lens, sink) + 0.0

    return body


def _compile_run(case, a0, w0, g, fn):
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    sink = ListSink()
    out = fn(a, w, sink)
    out.backward(g)
    assert len(sink.tasks) == 1
    run_tasks(sink.tasks)
    return out.detach(), a.grad, w.grad


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_tensorwise", "fp8_mx"])
def test_grouped_sink_under_torch_compile(case_name, backend):
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, g = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=61)
    body = _compile_body(case, lens)
    eager = _compile_run(case, a0, w0, g, body)
    torch._dynamo.reset()
    compiled = _compile_run(case, a0, w0, g, torch.compile(body, backend=backend, fullgraph=False))
    for x, y in zip(eager, compiled):
        assert _same_bits(x, y)


def _break_reasons(case, lens, a0, w0, with_sink):
    torch._dynamo.reset()
    a = a0.clone().requires_grad_(True)
    w = torch.nn.Parameter(w0.clone())
    if with_sink:
        explanation = torch._dynamo.explain(_compile_body(case, lens))(a, w, ListSink())
    else:
        explanation = torch._dynamo.explain(lambda a, w: case.call_plain(a * 1.0, w, lens) + 0.0)(a, w)
    torch._dynamo.reset()
    return explanation


@pytest.mark.parametrize("case_name", ["bf16_nt", "fp8_tensorwise", "fp8_mx"])
def test_grouped_sink_graph_break_count(case_name):
    """The sink call runs untraced (T-9). Dynamo reports one graph break per frame of the ``torch.compiler.disable``d
    call it skips (two here: the op's own frame and its caller's), so the count is not a bare 1. It is pinned against
    the immediate path, measured in the same test: the FP8 ops are already disabled, so the sink must add no break;
    the bf16 op is traceable, so its sink path adds exactly the breaks one disabled call costs (measured on fp8)."""
    case = GCASES[case_name]
    case.skip_unless_supported()
    lens = make_lens("ragged", 4, 4 * 64 + 5)
    a0, w0, _ = make_inputs(case, lens, 512, 384, torch.bfloat16, seed=62)
    immediate = _break_reasons(case, lens, a0, w0, with_sink=False)
    sink = _break_reasons(case, lens, a0, w0, with_sink=True)
    if case_name == "bf16_nt":
        ref = GCASES["fp8_tensorwise"]
        ref.skip_unless_supported()
        a1, w1, _ = make_inputs(ref, lens, 512, 384, torch.bfloat16, seed=62)
        one_disabled_call = _break_reasons(ref, lens, a1, w1, with_sink=False).graph_break_count
        assert one_disabled_call >= 1
        assert immediate.graph_break_count == 0, f"bf16 immediate: {immediate.break_reasons}"
        expected = one_disabled_call
    else:
        expected = immediate.graph_break_count
    assert sink.graph_break_count == expected, (
        f"{case_name}: sink {sink.graph_break_count} graph breaks, expected {expected} "
        f"(immediate {immediate.graph_break_count}): {sink.break_reasons}"
    )
    assert all("torch.compiler.disable" in r.reason for r in sink.break_reasons), sink.break_reasons
