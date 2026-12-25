###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A pinned backend with auto-tune on, through the public GEMM: the Kernel Cells of that backend decide whether it takes a
call, without ``PRIMUS_TURBO_KERNEL_CELLS``. On gfx950 two backends take a bf16 GEMM through a Cell only."""

import gc
import json
import os
from pathlib import Path

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo import kernels
from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.ops.gemm import bf16 as dispatch
from primus_turbo.pytorch.ops.gemm import gemm_accum_impl
from primus_turbo.pytorch.ops.gemm.bf16 import CELLS

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
BF16 = PrecisionType.BF16_FP16_FP32
HIPKITTENS, FLYDSL = "gemm/gfx950/bf16_nt_hipkittens", "gemm/gfx950/bf16_nt_one_group_flydsl"
GFX950 = arch_of(0) == "gfx950"
gfx950 = pytest.mark.skipif(not GFX950, reason="the Cells of these backends are for gfx950")
CELL_ONLY = [
    pytest.param(BackendType.HIPKITTENS, HIPKITTENS, id="HIPKITTENS"),
    pytest.param(BackendType.FLYDSL, FLYDSL, id="FLYDSL"),
]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("PRIMUS_TURBO_KERNEL_CELLS", raising=False)
    monkeypatch.delenv("PRIMUS_TURBO_AUTO_TUNE", raising=False)
    dispatch_cells.set_kernel_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    dispatch_cells.set_kernel_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()
    gc.collect()  # a graph that is garbage ends the process when it is collected while another one is captured


@pytest.fixture
def ran(monkeypatch):
    """The kernel IDs of every execution, timings included, whichever way it is reached."""
    ids = []
    entry = dispatch_cells._entry

    def counted_entry(kernel_id, layout):
        run = entry(kernel_id, layout)
        return lambda *args, **kwargs: (ids.append(kernel_id), run(*args, **kwargs))[1]

    counted_entry.cache_clear = entry.cache_clear
    monkeypatch.setattr(dispatch_cells, "_entry", counted_entry)
    for backend in (dispatch.GEMMHipBLASLtBackend, dispatch.GEMMTritonBackend, dispatch.GEMMFlyDSLBackend):
        execute = backend.execute
        monkeypatch.setattr(
            backend,
            "execute",
            staticmethod(lambda _b=backend, _run=execute, **kw: (ids.append(_b.__name__), _run(**kw))[1]),
        )
    return ids


def operands(seed=1, m=512, n=1024, k=256, layout="NT", dtype=torch.bfloat16):
    torch.manual_seed(seed)
    a = torch.randn((k, m) if layout[0] == "T" else (m, k), dtype=dtype, device="cuda") / 8
    return a, torch.randn((n, k) if layout[1] == "T" else (k, n), dtype=dtype, device="cuda") / 8


def close(out, ref):
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def rows():
    return [
        (r["source"], r["backend"], r["kernel"], r.get("tune"))
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMKernelDispatcher"
    ]


def records():
    files = list(Path(os.environ["PRIMUS_TURBO_AUTOTUNE_CACHE"]).rglob("gemm.json"))
    return [r for file in files for r in json.loads(file.read_text())["records"].values()]


def pin(backend, auto_tune=True):
    GlobalBackendManager.set_auto_tune(auto_tune)
    GlobalBackendManager.set_gemm_backend(backend, BF16)


def refused(kind, *args, **kwargs):
    with pytest.raises(kind) as error:
        turbo.ops.gemm(*args, **kwargs)
    return str(error.value)


@gfx950
@pytest.mark.parametrize("backend, kernel", CELL_ONLY)
def test_auto_tune_runs_the_cell_of_the_pinned_backend(ran, backend, kernel):
    pin(backend)
    a, b = operands()
    for how in ("fresh", "memory"):
        reset_dispatch_report()
        close(turbo.ops.gemm(a, b, trans_b=True), a.double() @ b.double().T)
        assert rows() == [("user", backend.name, kernel, {how: 1})]
    dispatch.GEMMKernelDispatcher._cache.clear()  # what a new process starts with
    before = len(ran)
    turbo.ops.gemm(a, b, trans_b=True)
    assert len(ran) == before + 1  # from the file: run, not timed
    assert set(ran) == {kernel}  # no other implementation of any backend, not even to time it
    (record,) = records()
    assert set(record["candidates"]) == {kernel} and record["signature"]["backend"] == backend.name

    gc.collect()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    reset_dispatch_report()
    with torch.cuda.graph(graph):
        out = turbo.ops.gemm(a, b, trans_b=True)
    assert rows() == [("user", backend.name, kernel, {"memory": 1})]
    x, y = operands(2)
    a.copy_(x)
    b.copy_(y)
    graph.replay()
    torch.cuda.synchronize()
    close(out, x.double() @ y.double().T)


@gfx950
@pytest.mark.parametrize("backend, kernel", CELL_ONLY)
def test_a_captured_call_that_was_not_tuned_raises(ran, backend, kernel):
    pin(backend)
    a, b = operands()
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        said = refused(RuntimeError, a, b, trans_b=True)
    assert backend.name in said and "Run the call once before the capture" in said
    assert ran == [] and records() == []


@gfx950
@pytest.mark.parametrize("backend, kernel", CELL_ONLY)
def test_a_call_its_cells_do_not_take_is_refused_with_the_reason(ran, backend, kernel):
    pin(backend)
    a, b = operands(layout="NN")
    said = refused(ValueError, a, b)
    assert f"User specified backend {backend.name} cannot handle the given inputs" in said
    assert f"{kernel}: it has the layouts ['NT'], the call is NN" in said
    a, b = operands(dtype=torch.float32)
    assert "the call is fp32" in refused(ValueError, a, b, trans_b=True)
    a, b = operands()
    with pytest.raises(ValueError, match=f"{backend.name} cannot handle.*it does not accumulate"):
        gemm_accum_impl(
            a,
            False,
            b,
            True,
            torch.bfloat16,
            False,
            torch.zeros(512, 1024, dtype=torch.bfloat16, device="cuda"),
        )
    assert ran == [] and records() == [] and rows() == []


@gfx950
def test_a_cell_without_evidence_is_named_as_the_reason(ran, monkeypatch):
    from primus_turbo.kernels import _records

    monkeypatch.setattr(_records, "validated", lambda cell, claim=None: False)
    dispatch_cells.set_kernel_cells(None)  # forget the candidates found so far
    pin(BackendType.HIPKITTENS)
    said = refused(ValueError, *operands(), trans_b=True)
    assert f"{HIPKITTENS}: no passing correctness record for NT bf16 with its current source" in said
    assert ran == []


@gfx950
def test_the_switch_and_the_list_keep_their_meaning(ran, monkeypatch):
    a, b = operands()
    pin(BackendType.HIPKITTENS)
    monkeypatch.setenv("PRIMUS_TURBO_KERNEL_CELLS", "0")
    GlobalBackendManager.reset()
    dispatch_cells.set_kernel_cells(None)
    pin(BackendType.HIPKITTENS)
    assert "Its Kernel Cells are turned off" in refused(ValueError, a, b, trans_b=True)
    dispatch_cells.set_kernel_cells(False)
    assert "Its Kernel Cells are turned off" in refused(ValueError, a, b, trans_b=True)
    dispatch_cells.set_kernel_cells([FLYDSL])
    said = refused(ValueError, a, b, trans_b=True)
    assert f"It has no Kernel Cell for this operator among those named ({FLYDSL})" in said
    assert ran == [] and records() == []
    dispatch_cells.set_kernel_cells([HIPKITTENS])
    close(turbo.ops.gemm(a, b, trans_b=True), a.double() @ b.double().T)
    assert set(ran) == {HIPKITTENS}


@pytest.mark.parametrize("backend, kernel", CELL_ONLY[:1])
def test_without_auto_tune_the_pin_is_what_it_was(ran, backend, kernel):
    pin(backend, auto_tune=False)
    said = refused(ValueError, *operands(), trans_b=True)
    assert f"User specified backend {backend.name} cannot handle the given inputs" in said
    assert ran == [] and records() == [] and rows() == []


@pytest.mark.skipif(GFX950, reason="gfx950 has the Cell")
def test_a_gpu_without_a_cell_of_the_backend_is_the_reason(ran):
    pin(BackendType.HIPKITTENS)
    said = refused(ValueError, *operands(), trans_b=True)
    assert f"{HIPKITTENS}: it is for gfx950, this GPU is {arch_of(0)}" in said
    assert ran == [] and records() == []


def test_every_reason_is_one_a_reader_can_act_on(monkeypatch):
    """``why_no_cell`` of every technology that has a dense Cell, for a call no Cell takes: each is named with a reason."""
    a, b = operands(dtype=torch.float64)
    call = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=a.dtype, trans_c=False)
    cells = [c for c in kernels.discover(operator="gemm")[0] if c.harness == "gemm"]
    for backend in {c.backend for c in cells}:
        said = CELLS.why_no_cell(backend, **call)
        for cell in cells:
            assert (f"{cell.kernel_id}: it takes" in said) == (cell.backend == backend)
        assert "None;" not in said and "None." not in said
