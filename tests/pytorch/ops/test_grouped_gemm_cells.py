###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Kernel Cells of the variable-K grouped GEMM in its dispatch (``dispatch/grouped_gemm/_cells.py``):
how a call reads in the words of the harness, and the ways to choose a kernel that every operator with
``dispatch/_cells.py`` has: pinned by its ID, or found by auto-tune with the winners kept on disk. The last
test is what the shared code is for: a new Cell joins by its directory alone."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

import primus_turbo
from primus_turbo import kernels
from primus_turbo.dispatch import _cells as dispatch_cells
from primus_turbo.dispatch.grouped_gemm import api as dispatch
from primus_turbo.dispatch.grouped_gemm._cells import VARIABLE_K
from primus_turbo.kernels import _records as records
from primus_turbo.kernels._cell import form_name
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("the Cell these tests name is for gfx950", allow_module_level=True)

CELL = "grouped_gemm/gfx950/bf16_tn_variable_k_flydsl"
OTHER = "grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl"
BF16 = PrecisionType.BF16_FP16_FP32
DISPATCHER = dispatch.GroupedGEMMVariableKKernelDispatcher


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("PRIMUS_TURBO_KERNEL_CELLS", raising=False)
    monkeypatch.delenv("PRIMUS_TURBO_AUTO_TUNE", raising=False)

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


def operands(m=192, n=256, lens=(100, 0, 28, 128), dtype=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(0)
    a, b = (torch.randn(sum(lens), c, device="cuda", generator=g).to(dtype) for c in (m, n))
    lens = torch.tensor(lens, dtype=torch.int64, device="cuda")
    return a, b, lens, dispatch.group_offs_from_lens(lens)


def reference(a, b, lens, offs, trans_c=False):
    rows = [slice(lo, lo + n) for lo, n in zip(offs.tolist(), lens.tolist())]
    out = torch.stack([a[r].double().T @ b[r].double() for r in rows])
    return out.transpose(1, 2) if trans_c else out


def close(out, ref):
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def rows(dispatcher="GroupedGEMMVariableKKernelDispatcher"):
    return [r for r in dispatch_report() if r["dispatcher"] == dispatcher]


def tuned_records():
    (path,) = Path(os.environ["PRIMUS_TURBO_AUTOTUNE_CACHE"]).rglob("grouped_gemm_variable_k.json")
    return json.loads(path.read_text())["records"]


# ---- a call in the words of the harness ----


def _calls(trans_c=False, num_cu=None, **into):
    a, b, lens, _ = operands()
    call = dict(a=a, b=b, group_lens=lens, trans_a=True, trans_b=False, trans_c=trans_c, num_cu=num_cu)
    return VARIABLE_K.calls(**call, **into)


def _said(calls):
    return [(dict(c.shape)["m"], dict(c.shape)["n"], form_name(c.form)) for c in calls]


def test_the_wordings_of_a_call():
    """The preferred one first. A transposed product is also that of the operands exchanged; an fp32 ``out`` that may
    be replaced is overwritten by a Cell that can, and added to by one that cannot."""
    assert _said(_calls()) == [(192, 256, "")]
    assert _said(_calls(trans_c=True)) == [(192, 256, "trans_c"), (256, 192, "")]
    # a limit of the CUs is a hint: worded with cap_cu, for a Cell that honours it, then without
    assert _said(_calls(num_cu=32)) == [(192, 256, "cap_cu"), (192, 256, "")]
    every = torch.cuda.get_device_properties(0).multi_processor_count
    assert _said(_calls(num_cu=every)) == [(192, 256, "")]  # all of them is no limit
    fp32 = dict(inplace_add_to_out=True, out=torch.zeros(4, 192, 256, device="cuda"))
    assert _said(_calls(**fp32)) == [(192, 256, "write=add out=fp32")]
    assert _said(_calls(**fp32, may_store=True)) == [(192, 256, "out=fp32"), (192, 256, "write=add out=fp32")]
    bf16 = dict(fp32, out=fp32["out"].bfloat16())
    assert _said(_calls(**bf16, may_store=True)) == [(192, 256, "write=add")]
    assert _calls(schedule="work_steal") == ()
    assert _calls(trans_c=True, **fp32) == ()  # out would be [4, 256, 192]


def test_a_cell_without_a_transposed_store_gets_the_operands_exchanged(monkeypatch):
    """The Cell has one, so take it away: the same product, without a word about it in the Cell."""
    real = kernels.by_id(CELL)
    monkeypatch.setitem(real.manifest, "takes", {"cap_cu": True})
    monkeypatch.setattr(dispatch_cells, "_cell", lambda kernel_id: real)
    dispatch_cells._supported.cache_clear()
    a, b, lens, offs = operands()
    call = dict(a=a, b=b, group_lens=lens, group_offs=offs, trans_a=True, trans_b=False, trans_c=True)
    try:
        assert VARIABLE_K.wording(CELL, VARIABLE_K.calls(**call, num_cu=None)).how == ("overwrite", True)
        backend = VARIABLE_K._cell_backend(CELL)
        close(backend.execute(**call, num_cu=None), reference(a, b, lens, offs, trans_c=True))
    finally:
        dispatch_cells._supported.cache_clear()


# ---- pinned by its ID ----


@pytest.mark.parametrize("trans_c", [False, True])
def test_a_pinned_cell_runs_the_calls_of_its_harness(timings, trans_c):
    """The setting is that of the whole operator: the grouped-M calls, which this Cell is not for, run their default."""
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_grouped_gemm_backend(kernel=CELL, precision=BF16)
    a, b, lens, offs = operands()
    out = dispatch.grouped_gemm_variable_k(a, b, lens, offs, trans_c)
    close(out, reference(a, b, lens, offs, trans_c))
    assert [(r["source"], r["backend"], r["kernel"]) for r in rows()] == [("user", "FLYDSL", CELL)]
    assert timings == []
    GlobalBackendManager.set_auto_tune(False)
    w = torch.randn(4, 256, 192, device="cuda").bfloat16()
    dispatch.grouped_gemm(a, w, lens, offs, trans_b=True)
    (row,) = rows("GroupedGEMMKernelDispatcher")
    assert row["source"] == "default"


def test_a_cell_is_pinned_in_the_environment(monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", f"BF16:{CELL}")
    a, b, lens, offs = operands()
    close(dispatch.grouped_gemm_variable_k(a, b, lens, offs, False), reference(a, b, lens, offs))
    assert [(r["source"], r["kernel"]) for r in rows()] == [("user", CELL)]


@pytest.mark.parametrize(
    "kernel, call, reason",
    [
        ("grouped_gemm/gfx950/no_such_cell", {}, "no Kernel Cell has this ID"),
        ("grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl", {}, "it is for gfx1250, this GPU is gfx950"),
        (CELL, {"m": 191}, "its supports function refuses"),
        (CELL, {"lens": (1,) * 65}, "is outside its shapes"),
        (CELL, {"schedule": "work_steal"}, "it has no schedule 'work_steal'"),
        (CELL, {"into": torch.float32}, "it does not take write=add"),
        (CELL, {"into": torch.float16}, "out is float16, not bfloat16 or float32"),
    ],
)
def test_a_pinned_cell_that_cannot_run_the_call_raises_with_the_reason(kernel, call, reason):
    GlobalBackendManager.set_grouped_gemm_backend(kernel=kernel, precision=BF16)
    call = dict(call)
    into, schedule = call.pop("into", None), call.pop("schedule", "static")
    a, b, lens, offs = operands(**call)
    with pytest.raises(ValueError) as error:
        if into is None:
            dispatch.grouped_gemm_variable_k(a, b, lens, offs, False, schedule=schedule)
        else:
            out = torch.zeros(4, 192, 256, dtype=into, device="cuda")
            dispatch.grouped_gemm_variable_k_into(a, b, lens, offs, False, out)
    assert kernel in str(error.value) and reason in str(error.value), str(error.value)
    assert rows() == []


# ---- auto-tune ----


@pytest.mark.parametrize("trans_c", [False, True])
def test_auto_tune_times_the_cell_and_keeps_the_winner_on_disk(timings, trans_c):
    GlobalBackendManager.set_auto_tune(True)
    a, b, lens, offs = operands()
    ref = reference(a, b, lens, offs, trans_c)
    close(dispatch.grouped_gemm_variable_k(a, b, lens, offs, trans_c), ref)
    (record,) = tuned_records().values()
    assert CELL in record["candidates"] and set(timings) == set(record["candidates"])
    assert record["signature"]["g"] == 4 and record["signature"]["trans_c"] is trans_c
    assert [(r["source"], r["kernel"]) for r in rows()] == [("autotune", record["winner"])]
    timings.clear()
    DISPATCHER.clear_all_caches()  # what a new process starts with
    reset_dispatch_report()
    close(dispatch.grouped_gemm_variable_k(a, b, lens, offs, trans_c), ref)
    assert timings == [] and [(r["kernel"], r["tune"]) for r in rows()] == [(record["winner"], {"disk": 1})]


def test_a_cell_competes_in_each_form_it_takes_whatever_is_on_record(monkeypatch):
    """Its records are the Cell's own data: the dispatch does not read them."""
    monkeypatch.setattr(records, "evidence", lambda *a, **k: pytest.fail("the dispatch read the records"))
    dispatch_cells.set_kernel_cells(None)
    for trans_c in (False, True):
        assert tuple(VARIABLE_K.candidates(True, "flydsl", _calls(trans_c))) == (CELL,)


def test_who_may_store(monkeypatch):
    """The caller's leave to store reaches a kernel that cannot change between the writes of one ``out``: a pinned one,
    or a pinned backend while nothing makes it choose."""
    asked = []
    stub = classmethod(lambda cls, *choices, **kw: asked.append(kw["may_store"]))
    monkeypatch.setattr(DISPATCHER, "dispatch", stub)
    out = torch.zeros(4, 192, 256, device="cuda")

    def may_store(**pin):
        GlobalBackendManager._grouped_gemm_backend = None
        if pin:
            GlobalBackendManager.set_grouped_gemm_backend(precision=BF16, **pin)
        dispatch.grouped_gemm_variable_k_into(*operands(), False, out, may_store=True)
        return asked.pop()

    assert not may_store()
    assert may_store(backend=BackendType.FLYDSL) and may_store(kernel=CELL)
    assert not may_store(kernel=OTHER)  # a Cell of the grouped-M harness: nothing is pinned for these calls
    GlobalBackendManager.set_auto_tune(True)
    assert not may_store(backend=BackendType.FLYDSL) and may_store(kernel=CELL)
    GlobalBackendManager.set_auto_tune(False)
    dispatch_cells.set_kernel_cells(True)
    assert not may_store(backend=BackendType.FLYDSL) and may_store(kernel=CELL)


# ---- a new Cell ----

_CHILD = """
import json, sys, torch
import primus_turbo
primus_turbo.__git_commit__ = "0" * 40  # this copy is no git checkout
from primus_turbo import kernels
from primus_turbo.kernels import _records
from primus_turbo.dispatch.grouped_gemm import api as dispatch
from primus_turbo.dispatch.grouped_gemm.contracts import grouped_gemm_variable_k as harness
from primus_turbo.pytorch.core.backend import GlobalBackendManager, PrecisionType, dispatch_report

NEW, OLD = sys.argv[1:]
cell = kernels.by_id(NEW)
shape = {"g": 4, "m": 192, "n": 256, "k": 256}
verdict = harness.check(kernels.entry(cell), shape)
_records.append(cell.path, "validate", NEW, shape, verdict, _records.environment(), layout="TN", precision="bf16")

D = dispatch.GroupedGEMMVariableKKernelDispatcher
timed, profile = [], D.profile
D.profile = classmethod(lambda cls, impl, **kw: (timed.append(impl.kernel_id(**kw)), profile(impl, **kw))[1])

def run(m=192):
    a, b, offs, lens = harness.inputs({**shape, "m": m})
    out = dispatch.grouped_gemm_variable_k(a, b, lens, offs, False)
    ref = torch.stack(harness.reference(a, b, offs, lens))
    timed_now = sorted(set(timed))
    timed.clear()
    return {"error": float((out.double() - ref).abs().max() / ref.abs().max()), "timed": timed_now}

seen = {"verdict": verdict["status"], "default": run()}
GlobalBackendManager.set_auto_tune(True)
seen.update(tuned=run(), outside=run(m=320))
GlobalBackendManager.set_auto_tune(False)
GlobalBackendManager.set_grouped_gemm_backend(kernel=NEW, precision=PrecisionType.BF16_FP16_FP32)
seen["pinned"] = run()
seen["ran"] = [r["kernel"] for r in dispatch_report() if r["source"] == "user"]
print(json.dumps(seen))
"""


def test_a_new_cell_joins_by_its_directory_alone(tmp_path):
    """A copy of the package with one directory more. No other file says that the Cell exists, and it has all that the
    others have: it competes in auto-tune where its shapes and its records allow it, and it can be pinned."""
    package = Path(primus_turbo.__file__).resolve().parent
    copy = tmp_path / "primus_turbo"
    shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    for library in package.rglob("*.so"):
        target = copy / library.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(library)
    new = "grouped_gemm/gfx950/bf16_tn_variable_k_small_flydsl"
    before = {p for p in copy.rglob("*") if p.is_file()}
    shutil.copytree(copy / "kernels" / CELL, copy / "kernels" / new)
    (copy / "kernels" / new / "results.jsonl").unlink()
    manifest = copy / "kernels" / new / "manifest.yaml"
    said = yaml.safe_load(manifest.read_text())
    said.update(shapes=[{"g": [1, 8], "m": [2, 256], "n": [2, 256], "k": [1, 4096]}])
    manifest.write_text(yaml.safe_dump(said))
    assert kernels.check(copy) == []

    env = dict(os.environ, PYTHONPATH=f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, new, CELL], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-4000:]
    seen = json.loads(run.stdout.strip().splitlines()[-1])
    assert seen["verdict"] == "pass"
    assert all(seen[call]["error"] < 2e-2 for call in ("default", "tuned", "outside", "pinned"))
    assert seen["default"]["timed"] == []
    assert {new, CELL} <= set(seen["tuned"]["timed"])
    assert CELL in seen["outside"]["timed"] and new not in seen["outside"]["timed"]
    assert seen["pinned"]["timed"] == [] and seen["ran"] == [new]
    added = {p for p in copy.rglob("*") if p.is_file() and "__pycache__" not in p.parts} - before
    assert all(p.is_relative_to(copy / "kernels" / new) for p in added)
