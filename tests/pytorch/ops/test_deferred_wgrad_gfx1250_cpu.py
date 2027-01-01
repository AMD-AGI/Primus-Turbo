###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``wgrad_sink`` on the grouped MXFP4 ops is refused on gfx1250, as it is on ``gemm_fp4`` (CPU only).

No gfx1250 device is needed: the arch query of each op module is replaced, and the next step after the guard
(``_setup_fused_grad_accum``, the first thing the forward does that reads the weights' flags) is replaced by a
sentinel. A refused call must raise before it, and the same call on another arch must get as far as it, so the guard
is what refuses. The real kernels are not run.
"""

import importlib

import pytest
import torch

from tests.pytorch.ops.deferred_wgrad_ref import ListSink

G, M, K, N = 2, 256, 256, 256


class _GotPastTheGuard(Exception):
    pass


def _groups():
    """Lengths and offsets on the host: the ops derive the offsets on the device when they are not given."""
    return torch.tensor([M // 2, M // 2], dtype=torch.int64), torch.tensor([0, M // 2, M], dtype=torch.int64)


def _grouped_gemm_fp4(mod, sink):
    a = torch.randn(M, K, dtype=torch.bfloat16)
    b = torch.nn.Parameter(torch.randn(G, N, K, dtype=torch.bfloat16))
    lens, offs = _groups()
    return mod.grouped_gemm_fp4(a, b, lens, offs, wgrad_sink=sink), b


def _grouped_mlp_fp4(mod, sink):
    x = torch.randn(M, K, dtype=torch.bfloat16)
    w1 = torch.nn.Parameter(torch.randn(G, 2 * N, K, dtype=torch.bfloat16))
    w2 = torch.nn.Parameter(torch.randn(G, K, N, dtype=torch.bfloat16))
    lens, offs = _groups()
    probs = torch.ones(M, dtype=torch.float32)
    out = mod.grouped_mlp_fp4(
        x, w1, w2, lens, probs, offs, trans_w1=True, trans_w2=True, activation="gelu", wgrad_sink=sink
    )
    return out, w1


CASES = {"grouped_gemm_fp4": _grouped_gemm_fp4, "grouped_mlp_fp4": _grouped_mlp_fp4}


@pytest.fixture(params=sorted(CASES))
def op(request, monkeypatch):
    """``(call, module, steps)``: the op's module with a supported MXFP4 device and the sentinel in place; ``steps`` counts the
    calls of the step after the guard."""
    name = request.param
    mod = importlib.import_module(f"primus_turbo.pytorch.ops.{name}")
    steps = []

    def sentinel(*args, **kwargs):
        steps.append(1)
        raise _GotPastTheGuard

    monkeypatch.setattr(mod, "check_mxfp4_support", lambda: (True, ""))
    monkeypatch.setattr(mod, "_setup_fused_grad_accum", sentinel)
    return (lambda sink: CASES[name](mod, sink)), mod, steps


def test_a_sink_is_refused_on_gfx1250_before_anything_else_runs(op, monkeypatch):
    call, mod, steps = op
    monkeypatch.setattr(mod, "is_gfx1250", lambda: True, raising=False)
    sink = ListSink()
    with pytest.raises(ValueError, match=r"wgrad_sink is not supported on gfx1250"):
        call(sink)
    assert steps == [] and sink.tasks == []


def test_the_same_call_on_another_arch_gets_past_the_guard(op, monkeypatch):
    call, mod, steps = op
    monkeypatch.setattr(mod, "is_gfx1250", lambda: False, raising=False)
    with pytest.raises(_GotPastTheGuard):
        call(ListSink())
    assert steps == [1]


def test_a_call_without_a_sink_is_not_refused_on_gfx1250(op, monkeypatch):
    call, mod, steps = op
    monkeypatch.setattr(mod, "is_gfx1250", lambda: True, raising=False)
    with pytest.raises(_GotPastTheGuard):
        call(None)
    assert steps == [1]
