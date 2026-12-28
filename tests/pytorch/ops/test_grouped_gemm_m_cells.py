###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Kernel Cells of the grouped-M GEMM in its dispatch (``dispatch/grouped_gemm/_cells.py``): how a call
reads in the words of the harness, what runs it by default (``dispatch/grouped_gemm/policies/``), and the Cells pinned by
their ID or found by auto-tune. On the GPU of the run: the Cells named are its defaults."""

import json
import os
from pathlib import Path

import pytest
import torch

from primus_turbo.common.device import arch_of
from primus_turbo.dispatch import _cells as dispatch_cells
from primus_turbo.dispatch.grouped_gemm import api as dispatch
from primus_turbo.dispatch.grouped_gemm import policies
from primus_turbo.dispatch.grouped_gemm._cells import GROUPED_M
from primus_turbo.kernels._cell import form_name
from primus_turbo.pytorch.core.backend import (
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)

pytestmark = pytest.mark.gfx1250

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

ARCH = arch_of(torch.cuda.current_device())
BF16 = PrecisionType.BF16_FP16_FP32
DISPATCHER = dispatch.GroupedGEMMKernelDispatcher
SHAPE = {"g": 4, "m": 256, "n": 256, "k": 512}


def default_cell(layout):
    found = policies.cell(ARCH, "flydsl", "grouped_gemm", layout)
    if found is None:
        pytest.skip(f"{ARCH} has no default grouped-M Cell")
    return found[0]


def takes_cap_cu(kernel_id):
    return True in dispatch_cells.cell_of(kernel_id).takes.get("cap_cu", ())


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("PRIMUS_TURBO_KERNEL_CELLS", raising=False)
    monkeypatch.delenv("PRIMUS_TURBO_AUTO_TUNE", raising=False)
    monkeypatch.delenv("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", raising=False)

    def reset():
        dispatch_cells.set_kernel_cells(None)
        GlobalBackendManager.reset()
        reset_dispatch_report()

    reset()
    yield
    reset()


@pytest.fixture
def timings(monkeypatch):
    """The kernel IDs the tuner times, once per timing."""
    timed, profile = [], DISPATCHER.profile

    def counted(cls, backend, **kwargs):
        timed.append(backend.kernel_id(**kwargs))
        return profile(backend, **kwargs)

    monkeypatch.setattr(DISPATCHER, "profile", classmethod(counted))
    return timed


def operands(trans_b=True, lens=(100, 0, 28, 128)):
    g, n, k = SHAPE["g"], SHAPE["n"], SHAPE["k"]
    rng = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(sum(lens), k, device="cuda", generator=rng).bfloat16()
    b = torch.randn((g, n, k) if trans_b else (g, k, n), device="cuda", generator=rng).bfloat16()
    lens = torch.tensor(lens, dtype=torch.int64, device="cuda")
    return a, b, lens, dispatch.group_offs_from_lens(lens)


def reference(a, b, offs, trans_b):
    bounds = offs.tolist()
    weights = [w.double().T if trans_b else w.double() for w in b]
    return torch.cat([a[i:j].double() @ w for w, i, j in zip(weights, bounds, bounds[1:])])


def close(out, ref):
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def rows():
    return [r for r in dispatch_report() if r["dispatcher"] == "GroupedGEMMKernelDispatcher"]


def tuned_records():
    (path,) = Path(os.environ["PRIMUS_TURBO_AUTOTUNE_CACHE"]).rglob("grouped_gemm.json")
    return json.loads(path.read_text())["records"]


# ---- a call in the words of the harness ----


def _said(trans_b=True, **change):
    a, b, lens, offs = operands(trans_b)
    call = dict(a=a, b=b, group_lens=lens, group_offs=offs, trans_a=False, trans_b=trans_b, num_cu=None)
    calls = GROUPED_M.calls(**{**call, **change})
    return [(c.layout, dict(c.shape), form_name(c.form), c.contiguous) for c in calls]


def test_the_wording_of_a_call():
    """NT or NN by the layout of ``b``, with ``cap_cu`` when the CUs are limited. Operands that are not contiguous are
    copied first; a call without rows is worded with one, and no Cell is called for it."""
    a, b, _, offs = operands()
    assert _said() == [("NT", SHAPE, "", True)]
    assert _said(trans_b=False) == [("NN", SHAPE, "", True)]
    assert _said(num_cu=32) == [("NT", SHAPE, "cap_cu", True)]
    every = torch.cuda.get_device_properties(0).multi_processor_count
    assert _said(num_cu=every) == [("NT", SHAPE, "", True)]  # all of them is no limit
    assert _said(a=torch.cat([a, a], dim=1)[:, : SHAPE["k"]]) == [("NT", SHAPE, "", True)]
    assert _said(a=a[:0]) == [("NT", {**SHAPE, "m": 1}, "", True)]
    assert _said(schedule="work_steal") == []
    assert _said(trans_a=True) == []
    assert _said(b=b.half()) == []
    assert _said(b=b.transpose(1, 2)) == []  # k is not the last dimension of b
    assert _said(group_offs=offs[:-1]) == []


# ---- by default ----


@pytest.mark.parametrize("trans_b", [True, False], ids=["NT", "NN"])
def test_the_default_cell_runs_a_call(trans_b):
    kernel = default_cell("NT" if trans_b else "NN")
    a, b, lens, offs = operands(trans_b)
    close(dispatch.grouped_gemm(a, b, lens, offs, trans_b), reference(a, b, offs, trans_b))
    assert [(r["source"], r["backend"], r["kernel"]) for r in rows()] == [("default", "FLYDSL", kernel)]


def test_a_limit_of_the_cus_goes_to_a_kernel_that_honours_it():
    """The default Cell where it takes ``cap_cu``, the library otherwise: a limit is never ignored."""
    kernel = default_cell("NT")
    a, b, lens, offs = operands()
    close(dispatch.grouped_gemm(a, b, lens, offs, True, num_cu=32), reference(a, b, offs, True))
    (row,) = rows()
    assert (row["kernel"] == kernel) is takes_cap_cu(kernel)


def test_operands_without_rows_call_no_kernel():
    default_cell("NT")
    _, b, lens, offs = operands()
    a = torch.empty(0, SHAPE["k"], dtype=torch.bfloat16, device="cuda")
    zero = torch.zeros_like(lens)
    out = dispatch.grouped_gemm(a, b, zero, dispatch.group_offs_from_lens(zero), True)
    assert out.shape == (0, SHAPE["n"])


# ---- pinned by its ID ----


@pytest.mark.parametrize("trans_b", [True, False], ids=["NT", "NN"])
def test_a_pinned_cell_runs_the_calls_of_its_harness(timings, trans_b):
    kernel = default_cell("NT" if trans_b else "NN")
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_grouped_gemm_backend(kernel=kernel, precision=BF16)
    a, b, lens, offs = operands(trans_b)
    close(dispatch.grouped_gemm(a, b, lens, offs, trans_b), reference(a, b, offs, trans_b))
    assert [(r["source"], r["backend"], r["kernel"]) for r in rows()] == [("user", "FLYDSL", kernel)]
    assert timings == []


@pytest.mark.parametrize("case", ["layout", "arch", "schedule", "cap_cu"])
def test_a_pinned_cell_that_cannot_run_the_call_raises_with_the_reason(case):
    nt = default_cell("NT")
    other = "gfx950" if ARCH == "gfx1250" else "gfx1250"
    elsewhere = policies.cell(other, "flydsl", "grouped_gemm", "NT")[0]
    kernel, change, reason = {
        "layout": (nt, {"trans_b": False}, "the call is NN"),
        "arch": (elsewhere, {}, f"it is for {other}, this GPU is {ARCH}"),
        "schedule": (nt, {"schedule": "work_steal"}, "it has no schedule 'work_steal'"),
        "cap_cu": (nt, {"num_cu": 32}, "it does not take cap_cu=True"),
    }[case]
    if case == "cap_cu" and takes_cap_cu(nt):
        pytest.skip(f"{nt} takes cap_cu")
    GlobalBackendManager.set_grouped_gemm_backend(kernel=kernel, precision=BF16)
    call = dict(trans_b=True, num_cu=None, schedule="static")
    call.update(change)
    a, b, lens, offs = operands(call["trans_b"])
    with pytest.raises(ValueError) as error:
        dispatch.grouped_gemm(a, b, lens, offs, **call)
    assert kernel in str(error.value) and reason in str(error.value), str(error.value)
    assert rows() == []


# ---- auto-tune ----


@pytest.mark.parametrize("trans_b", [True, False], ids=["NT", "NN"])
def test_auto_tune_times_the_cells_and_keeps_the_winner_on_disk(timings, trans_b):
    kernel = default_cell("NT" if trans_b else "NN")
    GlobalBackendManager.set_auto_tune(True)
    a, b, lens, offs = operands(trans_b)
    ref = reference(a, b, offs, trans_b)
    close(dispatch.grouped_gemm(a, b, lens, offs, trans_b), ref)
    (record,) = tuned_records().values()
    assert kernel in record["candidates"] and set(timings) == set(record["candidates"])
    assert record["signature"]["g"] == SHAPE["g"] and record["signature"]["trans_b"] is trans_b
    assert [(r["source"], r["kernel"]) for r in rows()] == [("autotune", record["winner"])]
    timings.clear()
    DISPATCHER.clear_all_caches()  # what a new process starts with
    reset_dispatch_report()
    close(dispatch.grouped_gemm(a, b, lens, offs, trans_b), ref)
    assert timings == [] and [(r["kernel"], r["tune"]) for r in rows()] == [(record["winner"], {"disk": 1})]
