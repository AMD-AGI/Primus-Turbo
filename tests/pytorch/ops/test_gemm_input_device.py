###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM of operands on GPU 1 while GPU 0 is current, whichever way the kernel is chosen: tuned, timed and run on
GPU 1, with nothing allocated on GPU 0. Needs two GPUs. After a copy between two GPUs a kernel on the wrong one still gives
the right numbers, so the tests look at where it ran. The rule itself is tested without a GPU in
``tests/pytorch/core/test_autotune_store.py``."""

import json
import os
from pathlib import Path

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels import _tune_store as tune_store
from primus_turbo.kernels.gemm.dispatch_bf16 import GEMMKernelDispatcher
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.ops.gemm import gemm_accum_impl

if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    pytest.skip("needs two GPUs", allow_module_level=True)
BF16 = PrecisionType.BF16_FP16_FP32
M, N, K = 512, 1024, 256


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("PRIMUS_TURBO_KERNEL_CELLS", raising=False)
    monkeypatch.delenv("PRIMUS_TURBO_AUTO_TUNE", raising=False)
    dispatch_cells.set_kernel_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()
    torch.cuda.set_device(0)
    yield
    torch.cuda.set_device(0)
    dispatch_cells.set_kernel_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()


@pytest.fixture
def allocations():
    """How many blocks were allocated on GPU 0 since the test began."""
    stats = lambda: torch.cuda.memory_stats(0).get("allocation.all.allocated", 0)  # noqa: E731
    before = stats()
    return lambda: stats() - before


def operands(seed=1, layout="NT"):
    generator = torch.Generator("cuda:1").manual_seed(seed)
    shape = {"generator": generator, "dtype": torch.bfloat16, "device": "cuda:1"}
    a = torch.randn((K, M) if layout[0] == "T" else (M, K), **shape) / 8
    return a, torch.randn((N, K) if layout[1] == "T" else (K, N), **shape) / 8


def close(out, ref):
    assert out.device == torch.device("cuda:1")
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def rows():
    return [
        (r["source"], r["kernel"], r.get("tune"))
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMKernelDispatcher"
    ]


def test_auto_tune_times_and_runs_on_the_gpu_of_the_operands(monkeypatch, allocations):
    timed, profiled = [], []
    profile, device_profile = GEMMKernelDispatcher.profile, tune_store.device_profile

    def counted(cls, backend, **kwargs):
        ms = profile(backend, **kwargs)
        timed.append((backend.kernel_id(**kwargs), torch.cuda.current_device(), kwargs["a"].device.index, ms))
        return ms

    monkeypatch.setattr(GEMMKernelDispatcher, "profile", classmethod(counted))
    monkeypatch.setattr(
        tune_store, "device_profile", lambda index: (profiled.append(index), device_profile(index))[1]
    )
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands()
    out = turbo.ops.gemm(a, b, trans_b=True)
    assert torch.cuda.current_device() == 0
    close(out, a.double() @ b.double().T)
    assert len({kernel for kernel, *_ in timed}) > 1
    assert {(current, index) for _, current, index, _ in timed} == {(1, 1)}
    # The events are of the stream the kernels ran on: a GEMM of this size takes microseconds, not nothing.
    assert min(ms for *_, ms in timed) > 1e-3
    assert set(profiled) == {1}
    (file,) = Path(os.environ["PRIMUS_TURBO_AUTOTUNE_CACHE"]).rglob("gemm.json")
    content = json.loads(file.read_text())
    assert file.parts[-3] == device_profile(1)[0] and content["device"] == device_profile(1)[1]
    ((source, kernel, how),) = rows()
    assert (source, how) == ("autotune", {"fresh": 1})
    assert kernel == next(iter(content["records"].values()))["winner"]

    timed.clear()
    close(turbo.ops.gemm(a, b, trans_b=True), a.double() @ b.double().T)
    assert timed == [] and torch.cuda.current_device() == 0 and allocations() == 0


@pytest.mark.parametrize("pin", ["default", "backend", "kernel"])
@pytest.mark.parametrize("layout", ["NT", "NN", "TN"])
def test_a_call_runs_on_the_gpu_of_the_operands_whichever_way_it_is_chosen(pin, layout, allocations):
    kernel = f"gemm/{arch_of(1)}/bf16_persistent_triton"
    if pin == "backend":
        GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    elif pin == "kernel":
        GlobalBackendManager.set_gemm_backend(kernel=kernel, precision=BF16)
    a, b = operands(layout=layout)
    out = turbo.ops.gemm(a, b, trans_a=layout[0] == "T", trans_b=layout[1] == "T")
    close(out, (a.T if layout[0] == "T" else a).double() @ (b.T if layout[1] == "T" else b).double())
    assert rows() == [
        ("default", "legacy/hipblaslt", None) if pin == "default" else ("user", kernel, None),
    ]
    assert torch.cuda.current_device() == 0 and allocations() == 0


def test_a_training_step_and_fused_accumulation(allocations):
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands()
    x, w = a.clone().requires_grad_(), b.clone().requires_grad_()
    y = turbo.ops.gemm(x, w, trans_b=True)
    grad = torch.ones_like(y) / 64
    y.backward(grad)
    close(y, a.double() @ b.double().T)
    close(x.grad, grad.double() @ b.double())
    close(w.grad, grad.double().T @ a.double())
    a, b = operands(layout="TN")
    out = torch.full((M, N), 0.5, device="cuda:1")
    gemm_accum_impl(a, True, b, False, torch.bfloat16, False, out)
    close(out, 0.5 + a.double().T @ b.double())
    assert torch.cuda.current_device() == 0 and allocations() == 0
