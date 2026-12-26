###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GroupedGemmFunc calls the grouped GEMM implementation directly in eager and the custom op under torch.compile:
both give the same bits, forward and backward."""

import importlib

import pytest
import torch

from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
    grouped_gemm_eager,
    grouped_gemm_impl,
)
from primus_turbo.pytorch.ops import grouped_gemm

pytestmark = pytest.mark.gfx1250
# the module, not the grouped_gemm function primus_turbo.pytorch.ops exports under the same name
grouped_gemm_ops = importlib.import_module("primus_turbo.pytorch.ops.grouped_gemm")


def _inputs(seed=0, G=8, M=2048, N=512, K=256):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    lens = torch.randint(0, 2 * M // G, (G,), device="cuda", generator=gen)
    lens[-1] += M - int(lens.sum())  # skewed, possibly empty groups, summing to M
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16, generator=gen) * K**-0.5
    dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16, generator=gen)
    return a, b, lens.to(torch.int64), dy


def _run(a, b, lens, dy, fn=grouped_gemm):
    a, b = a.clone().requires_grad_(), b.clone().requires_grad_()
    out = fn(a, b, lens, trans_b=True)
    out.backward(dy)
    return out.detach(), a.grad, b.grad


def test_eager_call_matches_the_custom_op(monkeypatch):
    a, b, lens, dy = _inputs()
    eager = _run(a, b, lens, dy)
    monkeypatch.setattr(grouped_gemm_ops, "_grouped_gemm", lambda: grouped_gemm_impl)
    op = _run(a, b, lens, dy)
    for name, got, want in zip(("out", "da", "db"), eager, op):
        assert torch.equal(got, want), name


def test_the_custom_op_is_called_under_compile(monkeypatch):
    assert grouped_gemm_ops._grouped_gemm() is grouped_gemm_eager
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert grouped_gemm_ops._grouped_gemm() is grouped_gemm_impl


def test_compiled_matches_eager():
    a, b, lens, dy = _inputs(seed=1)
    eager = _run(a, b, lens, dy)
    torch._dynamo.reset()
    compiled = _run(a, b, lens, dy, torch.compile(grouped_gemm, backend="aot_eager"))
    for name, got, want in zip(("out", "da", "db"), compiled, eager):
        assert torch.equal(got, want), name
