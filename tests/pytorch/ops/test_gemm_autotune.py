###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM's three ways to choose a kernel, through the public operator: the default
(hipBLASLt), a pinned Kernel Cell, and auto-tune with its winners kept on disk
(``PRIMUS_TURBO_AUTOTUNE_CACHE``). The file format and its locking are tested without a GPU in
``tests/pytorch/core/test_autotune_store.py``."""

import functools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo import kernels
from primus_turbo.kernels import _build
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels import _tune_store as tune_store
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.ops.gemm import gemm_accum_impl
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
_CHECKOUT = Path(__file__).resolve().parents[3]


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


@pytest.fixture
def timings(monkeypatch):
    """The kernel IDs the tuner times, once per timing."""
    timed = []
    profile = GEMMKernelDispatcher.profile

    def counted(cls, backend, **kwargs):
        timed.append(backend.kernel_id(**kwargs))
        return profile(backend, **kwargs)

    monkeypatch.setattr(GEMMKernelDispatcher, "profile", classmethod(counted))
    return timed


def operands(m, n, k, layout="NT", seed=0):
    torch.manual_seed(seed)
    a = torch.randn((k, m) if layout[0] == "T" else (m, k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((n, k) if layout[1] == "T" else (k, n), dtype=torch.bfloat16, device="cuda")
    return a / 8, b / 8


def reference(a, b, layout="NT"):
    a, b = a.double(), b.double()
    return (a.T if layout[0] == "T" else a) @ (b.T if layout[1] == "T" else b)


def close(out, ref):
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def rows():
    return [r for r in dispatch_report() if r["dispatcher"] == "GEMMKernelDispatcher"]


def tuning_file():
    files = list(Path(os.environ["PRIMUS_TURBO_AUTOTUNE_CACHE"]).rglob("gemm.json"))
    assert len(files) <= 1, files
    return files[0] if files else None


def tuned_records():
    path = tuning_file()
    return {} if path is None else json.loads(path.read_text())["records"]


# ---- default and pinned: nothing is tuned ----


def test_the_default_is_hipblaslt_and_tunes_nothing(timings):
    a, b = operands(512, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    assert [(r["source"], r["kernel"]) for r in rows()] == [("default", "legacy/hipblaslt")]
    assert timings == [] and tuning_file() is None


def test_a_pinned_cell_runs_as_pinned_and_tunes_nothing_with_auto_tune_on(timings):
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_gemm_backend(kernel=HIPKITTENS, precision=BF16)
    a, b = operands(512, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    assert [(r["source"], r["kernel"]) for r in rows()] == [("user", HIPKITTENS)]
    assert timings == [] and tuning_file() is None


@pytest.mark.parametrize(
    "kernel, call, reason",
    [
        ("gemm/gfx950/no_such_cell", ((512, 1024, 256), "NT"), "no Kernel Cell has this ID"),
        (HIPKITTENS, ((512, 1024, 256), "NN"), "it has the layouts ['NT'], the call is NN"),
        (HIPKITTENS, ((300, 1024, 256), "NT"), "its supports function refuses"),
        (HIPKITTENS, ((512, 1024, 4), "NT"), "is outside its shapes"),
        (
            "gemm/gfx942/bf16_persistent_triton",
            ((512, 1024, 256), "NT"),
            "it is for gfx942, this GPU is gfx950",
        ),
        (
            "gemm/gfx950/fp8_tensorwise_ck",
            ((512, 1024, 256), "NT"),
            "it is a Cell of gemm (gemm_fp8_tensorwise), and this call is of gemm",
        ),
    ],
)
def test_a_pinned_cell_that_cannot_run_the_call_raises_with_the_reason(timings, kernel, call, reason):
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_gemm_backend(kernel=kernel, precision=BF16)
    (m, n, k), layout = call
    a, b = operands(m, n, k, layout)
    with pytest.raises(ValueError) as error:
        turbo.ops.gemm(a, b, trans_a=layout[0] == "T", trans_b=layout[1] == "T")
    assert kernel in str(error.value) and reason in str(error.value), str(error.value)
    assert timings == [] and tuning_file() is None and rows() == []


def test_a_pinned_cell_that_cannot_be_loaded_raises(monkeypatch, timings):
    def unloadable(kernel_id, layout):
        raise _build.BuildError(f"{kernel_id}: build failed (exit 1)")

    monkeypatch.setattr(dispatch_cells, "_entry", unloadable)
    GlobalBackendManager.set_gemm_backend(kernel=TRITON, precision=BF16)
    a, b = operands(512, 1024, 256)
    with pytest.raises(ValueError, match=f"{TRITON} cannot be loaded here: BuildError"):
        turbo.ops.gemm(a, b, trans_b=True)


# ---- auto-tune ----


def test_auto_tune_alone_times_the_cells_and_keeps_the_winner(timings):
    """Without PRIMUS_TURBO_KERNEL_CELLS: the Cells with current evidence compete with hipBLASLt."""
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    (record,) = tuned_records().values()
    assert {"legacy/hipblaslt", HIPBLASLT_CELL, HIPKITTENS, TRITON} <= set(record["candidates"])
    assert set(timings) == set(record["candidates"]) and record["winner"] in record["times_ms"]
    assert record["signature"]["m"] == 512 and record["signature"]["backend"] is None
    assert json.loads(tuning_file().read_text())["commit"] == tune_store.turbo_commit()
    (row,) = rows()
    assert (row["source"], row["kernel"], row["tune"]) == ("autotune", record["winner"], {"fresh": 1})

    # the same call again: from memory, nothing timed
    timings.clear()
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    assert timings == [] and rows()[0]["tune"] == {"fresh": 1, "memory": 1}

    # a new process: from the file, nothing timed
    script = (
        "import json, torch\n"
        "import primus_turbo.pytorch as turbo\n"
        "from primus_turbo.pytorch.core.backend import GlobalBackendManager, dispatch_report\n"
        "from primus_turbo.pytorch.ops.gemm.bf16 import GEMMKernelDispatcher\n"
        "timed, profile = [], GEMMKernelDispatcher.profile\n"
        "GEMMKernelDispatcher.profile = classmethod(lambda cls, impl, **kw: (timed.append(1), profile(impl, **kw))[1])\n"
        "GlobalBackendManager.set_auto_tune(True)\n"
        "torch.manual_seed(0)\n"
        "a = torch.randn(512, 256, dtype=torch.bfloat16, device='cuda') / 8\n"
        "b = torch.randn(1024, 256, dtype=torch.bfloat16, device='cuda') / 8\n"
        "out = turbo.ops.gemm(a, b, trans_b=True).double()\n"
        "ref = a.double() @ b.double().T\n"
        "error = float((out - ref).abs().max() / ref.abs().max())\n"
        "rows = [r for r in dispatch_report() if r['dispatcher'] == 'GEMMKernelDispatcher']\n"
        "print(json.dumps({'timed': len(timed), 'rows': rows, 'error': error}))\n"
    )
    env = dict(os.environ, PYTHONPATH=f"{_CHECKOUT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    run = subprocess.run(
        [sys.executable, "-c", script], cwd=_CHECKOUT, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-4000:]
    child = json.loads(run.stdout.strip().splitlines()[-1])
    assert child["timed"] == 0 and child["error"] < 2e-2
    assert [(r["kernel"], r["tune"]) for r in child["rows"]] == [(record["winner"], {"disk": 1})]


def test_a_training_step_tunes_its_three_gemms_and_runs_them_from_memory_after(timings):
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 1024, 256)
    for step in range(2):
        x, w = a.clone().requires_grad_(), b.clone().requires_grad_()
        y = turbo.ops.gemm(x, w, trans_b=True)
        grad = torch.ones_like(y) / 64
        y.backward(grad)
        close(y, reference(a, b))
        close(x.grad, grad.double() @ b.double())
        close(w.grad, grad.double().T @ a.double())
        if step == 0:
            assert len(tuned_records()) == 3  # NT, NN and TN
            timings.clear()
    assert timings == []
    assert sum(r["tune"].get("memory", 0) for r in rows()) == 3


@pytest.mark.parametrize("initial", [1.0, -2.5])
def test_an_accumulating_gemm_adds_into_out_once(timings, initial):
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(256, 384, 512, "TN")
    out = torch.full((256, 384), initial, dtype=torch.float32, device="cuda")
    gemm_accum_impl(a, True, b, False, torch.bfloat16, False, out)
    close(out, initial + reference(a, b, "TN"))
    assert len(timings) > 2  # timed several times, on a scratch buffer
    (record,) = tuned_records().values()
    assert record["signature"]["accumulate"] and record["signature"]["into"]["dtype"] == "float32"
    gemm_accum_impl(a, True, b, False, torch.bfloat16, False, out)
    close(out, initial + 2 * reference(a, b, "TN"))


def test_a_pinned_backend_tunes_its_own_implementations_only(timings):
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, BF16)
    a, b = operands(512, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    (record,) = tuned_records().values()
    assert set(record["candidates"]) == {"legacy/hipblaslt", HIPBLASLT_CELL} == set(timings)
    assert record["signature"]["backend"] == "HIPBLASLT"
    (row,) = rows()
    assert (row["source"], row["backend"], row["kernel"]) == ("user", "HIPBLASLT", record["winner"])


def test_cells_turned_off_are_not_timed(timings):
    dispatch_cells.set_kernel_cells(False)
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    assert set(timings) == {"legacy/hipblaslt", TRITON}  # the Triton backend's own kernel is its Cell


# ---- Cells that specialize, with a timer the test controls ----

WIDE, NARROW = "gemm/gfx950/fake_bf16_wide_triton", "gemm/gfx950/fake_bf16_narrow_triton"


@pytest.fixture
def two_triton_cells(monkeypatch):
    """Two Cells of the TRITON backend: one for every shape, one for m <= 1024 only, both NT bf16. A
    timer returns the times of ``times`` and counts what it timed."""
    fake = {
        WIDE: [{"m": [1, 16384], "n": [1, 16384], "k": [1, 16384]}],
        NARROW: [{"m": [1, 1024], "n": [1, 16384], "k": [1, 16384]}],
    }

    @functools.lru_cache(maxsize=None)  # set_kernel_cells clears it
    def cell(kernel_id):
        if kernel_id not in fake:
            return real_cell(kernel_id)
        shapes = fake[kernel_id]
        return SimpleNamespace(
            kernel_id=kernel_id,
            operator="gemm",
            harness="gemm",
            backend="triton",
            arch="gfx950",
            archs=["gfx950"],
            status="active",
            frameworks=["pytorch"],
            layouts=["NT"],
            precisions=["bf16"],
            takes={},
            shapes=shapes,
            covers=lambda s: all(lo <= s[f] <= hi for f, (lo, hi) in shapes[0].items()),
        )

    @functools.lru_cache(maxsize=None)  # set_kernel_cells clears it
    def load(kernel_id, layout):
        if kernel_id not in fake:
            return real_load(kernel_id, layout)
        return (lambda a, b, out: out.copy_(a @ b.T)), None

    @functools.lru_cache(maxsize=None)  # set_kernel_cells clears it
    def of_backend(selection, operator, harness, backend, arch):
        return (NARROW, WIDE) if backend == "triton" else ()

    @functools.lru_cache(maxsize=None)  # set_kernel_cells clears it
    def supported(kernel_id, call):
        if kernel_id not in fake:
            return real_supported(kernel_id, call)
        return (call.layout, call.precision) == ("NT", "bf16") and cell(kernel_id).covers(dict(call.shape))

    real_cell, real_load, real_supported = (
        dispatch_cells._cell,
        dispatch_cells._load,
        dispatch_cells._supported,
    )
    fingerprint = dispatch_cells.source_fingerprint
    monkeypatch.setattr(dispatch_cells, "_cell", cell)
    monkeypatch.setattr(dispatch_cells, "_load", load)
    monkeypatch.setattr(dispatch_cells, "_of_backend", of_backend)
    monkeypatch.setattr(dispatch_cells, "_supported", supported)
    monkeypatch.setattr(
        dispatch_cells, "source_fingerprint", lambda k: "fake" if k in fake else fingerprint(k)
    )
    automatic = dispatch_cells._automatic
    monkeypatch.setattr(dispatch_cells, "_automatic", lambda k, claim: k in fake or automatic(k, claim))

    times = {"legacy/hipblaslt": 0.30, TRITON: 0.40, WIDE: 0.20, NARROW: 0.10}
    timed = []

    def profile(cls, backend, **kwargs):
        kernel = backend.kernel_id(**kwargs)
        timed.append(kernel)
        backend.execute(**kwargs)
        return times[kernel]

    monkeypatch.setattr(GEMMKernelDispatcher, "profile", classmethod(profile))
    yield times, timed


def test_a_specialized_cell_competes_and_the_fastest_wins(two_triton_cells):
    times, timed = two_triton_cells
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    assert set(timed) == {"legacy/hipblaslt", TRITON, WIDE, NARROW}
    assert rows()[0]["kernel"] == NARROW

    # m = 2048 is outside the narrow Cell: it is not timed, and the fastest of the others wins
    timed.clear()
    a, b = operands(2048, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    assert set(timed) == {"legacy/hipblaslt", TRITON, WIDE}
    winners = {json.loads(k)["m"]: r["winner"] for k, r in tuned_records().items()}
    assert winners == {512: NARROW, 2048: WIDE}

    # the library kernel wins where it is the fastest
    times["legacy/hipblaslt"] = 0.05
    a, b = operands(1024, 1024, 256)
    close(turbo.ops.gemm(a, b, trans_b=True), reference(a, b))
    winners = {json.loads(k)["m"]: r["winner"] for k, r in tuned_records().items()}
    assert winners == {512: NARROW, 2048: WIDE, 1024: "legacy/hipblaslt"}


def test_a_record_is_not_used_after_its_candidates_changed(two_triton_cells, monkeypatch):
    times, timed = two_triton_cells
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 1024, 256)
    turbo.ops.gemm(a, b, trans_b=True)
    GEMMKernelDispatcher._cache.clear()  # what a new process starts with
    timed.clear()
    turbo.ops.gemm(a, b, trans_b=True)
    assert timed == []  # from the file
    # the narrow Cell's source changes: tuned again
    fingerprint = dispatch_cells.source_fingerprint
    monkeypatch.setattr(
        dispatch_cells, "source_fingerprint", lambda k: "edited" if k == NARROW else fingerprint(k)
    )
    GEMMKernelDispatcher._cache.clear()
    turbo.ops.gemm(a, b, trans_b=True)
    assert NARROW in timed
