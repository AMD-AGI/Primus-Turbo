###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""From the public GEMM to the kernel that runs, forward and backward: what ``dispatch_report()`` says ran, and why, is
what ran. The kernels are watched where they are entered, below the dispatch, so the two accounts are independent.

``primus_turbo/pytorch/ops/gemm/README.md`` follows the same calls by hand."""

import functools

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo import kernels
from primus_turbo.kernels import _build
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.ops.gemm import bf16
from primus_turbo.pytorch.ops.gemm.bf16 import GEMMKernelDispatcher

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("the GEMM Cells are validated for gfx950", allow_module_level=True)
HIPBLASLT_CELL, HIPKITTENS = "gemm/gfx950/general_hipblaslt", "gemm/gfx950/bf16_nt_hipkittens"
TRITON = "gemm/gfx950/bf16_persistent_triton"
if _build.hipcc() is None and _build.built(kernels.by_id(HIPBLASLT_CELL)) is None:
    pytest.skip("needs hipcc to build the native Cells, or a shipped build", allow_module_level=True)
BF16 = PrecisionType.BF16_FP16_FP32
M, N, K = 512, 1024, 256


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("PRIMUS_TURBO_KERNEL_CELLS", "PRIMUS_TURBO_AUTO_TUNE", "PRIMUS_TURBO_GEMM_BACKEND"):
        monkeypatch.delenv(name, raising=False)

    def reset():
        dispatch_cells.set_kernel_cells(None)
        GlobalBackendManager.reset()
        reset_dispatch_report()

    reset()
    yield
    reset()


@pytest.fixture
def ran(monkeypatch):
    """``(kernel ID, timed)`` of every kernel that is entered, in order; ``timed``: by the tuner, not for the caller."""
    entered, timing = [], []

    def watched(kernel_id, function):
        def call(*args, **kwargs):
            entered.append((kernel_id, bool(timing)))
            return function(*args, **kwargs)

        return call

    entry, triton_cell = dispatch_cells._entry, bf16._triton_cell
    library = torch.ops.primus_turbo_cpp_extension
    profile = GEMMKernelDispatcher.profile

    def timed_profile(cls, impl, **kwargs):
        timing.append(impl)
        try:
            return profile(impl, **kwargs)
        finally:
            timing.pop()

    @functools.lru_cache(maxsize=None)  # set_kernel_cells clears it
    def watched_entry(kernel_id, layout):
        return watched(kernel_id, entry(kernel_id, layout))

    monkeypatch.setattr(dispatch_cells, "_entry", watched_entry)
    monkeypatch.setattr(
        bf16, "_triton_cell", lambda arch: watched(f"gemm/{arch}/bf16_persistent_triton", triton_cell(arch))
    )
    monkeypatch.setattr(library, "hipblaslt_gemm", watched("legacy/hipblaslt", library.hipblaslt_gemm))
    monkeypatch.setattr(GEMMKernelDispatcher, "profile", classmethod(timed_profile))
    return entered


def step():
    """One forward and backward of ``y = x w^T``: the product and its two gradients, checked."""
    torch.manual_seed(0)
    x = (torch.randn(M, K, dtype=torch.bfloat16, device="cuda") / 8).requires_grad_()
    w = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / 8).requires_grad_()
    grad = torch.randn(M, N, dtype=torch.bfloat16, device="cuda") / 8
    y = turbo.ops.gemm(x, w, trans_b=True)
    y.backward(grad)
    a, b, g = x.detach().double(), w.detach().double(), grad.double()
    for got, exact in ((y, a @ b.T), (x.grad, g @ b), (w.grad, g.T @ a)):
        torch.testing.assert_close(got.double(), exact, rtol=2e-2, atol=2e-2 * float(exact.abs().max()))


def reported():
    """``{(kernel, source, how auto-tune knew): calls}``."""
    counts = {}
    for row in dispatch_report():
        assert row["dispatcher"] == "GEMMKernelDispatcher"
        for how, calls in row.get("tune", {None: row["calls"]}).items():
            counts[row["kernel"], row["source"], how] = calls
    return counts


def calls_by_kernel(counts):
    total = {}
    for (kernel, *_), calls in counts.items():
        total[kernel] = total.get(kernel, 0) + calls
    return total


def for_the_caller(entered):
    kernels_run = [kernel for kernel, timed in entered if not timed]
    return {kernel: kernels_run.count(kernel) for kernel in set(kernels_run)}


def test_by_default_hipblaslt_runs_all_three_gemms(ran):
    step()
    assert ran == [("legacy/hipblaslt", False)] * 3
    assert reported() == {("legacy/hipblaslt", "default", None): 3}


@pytest.mark.parametrize("kernel", [HIPBLASLT_CELL, TRITON])
def test_a_pinned_cell_runs_all_three_gemms(ran, kernel):
    GlobalBackendManager.set_gemm_backend(kernel=kernel, precision=BF16)
    step()
    assert ran == [(kernel, False)] * 3
    assert reported() == {(kernel, "user", None): 3}


def test_a_pinned_cell_without_a_backward_says_so_there(ran):
    """An NT Cell runs the forward; the first gradient is another layout, and nothing else is run in its place."""
    GlobalBackendManager.set_gemm_backend(kernel=HIPKITTENS, precision=BF16)
    with pytest.raises(ValueError, match=f"{HIPKITTENS} cannot handle this call: it has the layouts"):
        step()
    assert ran == [(HIPKITTENS, False)]
    assert reported() == {(HIPKITTENS, "user", None): 1}


def test_auto_tune_measures_once_then_remembers(ran):
    GlobalBackendManager.set_auto_tune(True)

    step()  # nothing is known: every candidate is timed, and the fastest runs once more, for the caller
    first = reported()
    assert {(source, how) for _, source, how in first} == {("autotune", "fresh")} and sum(first.values()) == 3
    assert {"legacy/hipblaslt", HIPBLASLT_CELL, HIPKITTENS, TRITON} <= {k for k, timed in ran if timed}
    winners = for_the_caller(ran)
    assert winners == calls_by_kernel(first)

    for how in ("memory", "disk"):
        ran.clear()
        reset_dispatch_report()
        if how == "disk":
            GEMMKernelDispatcher._cache.clear()  # what a new process starts with
        step()
        assert not any(timed for _, timed in ran)
        assert {(source, h) for _, source, h in reported()} == {("autotune", how)}
        assert for_the_caller(ran) == calls_by_kernel(reported()) == winners


def test_a_pinned_backend_is_tuned_within_and_reported_as_the_users(ran):
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, BF16)
    step()
    assert {kernel for kernel, _ in ran} == {"legacy/hipblaslt", HIPBLASLT_CELL}
    assert {source for _, source, _ in reported()} == {"user"}
    assert for_the_caller(ran) == calls_by_kernel(reported())
