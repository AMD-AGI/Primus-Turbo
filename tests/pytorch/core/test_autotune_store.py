###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Auto-tune winners on disk (``dispatch/_tune_store.py`` and the tuning of ``AutoKernelDispatcher``), with
a dispatcher whose implementations and timer the tests control (``autotune_fakes``). No GPU: the
real GEMM is in ``tests/pytorch/ops/test_gemm_autotune.py``."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.dispatch import _select as _dispatch
from primus_turbo.dispatch import _tune_store as tune_store
from primus_turbo.dispatch._select import AutoKernelDispatcher, BackendEntry, KernelBackend
from primus_turbo.pytorch.core.backend import (
    BackendChoice,
    BackendType,
    GlobalBackendManager,
    dispatch_report,
    reset_dispatch_report,
)
from tests.pytorch.core import autotune_fakes as fakes
from tests.pytorch.core.autotune_fakes import LT, NARROW, WIDE, FakeDispatcher

A, B = "a" * 40, "b" * 40
_CHECKOUT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def fake_machine(monkeypatch, tmp_path):
    for name in ("turbo_commit", "device_profile", "runtime_profile"):
        monkeypatch.setattr(tune_store, name, getattr(tune_store, name))  # restored after the test
    fakes.install(A)
    fakes.reset()
    fakes.TIMES.update({LT.kernel_id(): 3.0, WIDE.kernel_id(): 2.0, NARROW.kernel_id(): 1.0})
    monkeypatch.setenv("PRIMUS_TURBO_AUTOTUNE_CACHE", str(tmp_path / "cache"))
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    fakes.reset()
    GlobalBackendManager.reset()
    reset_dispatch_report()


def file_of(commit=A):
    return (
        Path(os.environ["PRIMUS_TURBO_AUTOTUNE_CACHE"])
        / commit
        / "fakegpu-1cu-00000000"
        / "hipfake-000000000000"
        / "fake.json"
    )


def records(commit=A):
    return json.loads(file_of(commit).read_text())["records"]


def tune(x, restrict=None, **more):
    """(winner's kernel ID, how, timings this call ran)."""
    before = len(fakes.PROFILED)
    winner, how = FakeDispatcher._tune({"x": x, **more}, restrict)
    return (None if winner is None else winner.kernel_id()), how, len(fakes.PROFILED) - before


def new_process():
    """What a new process starts with: no winner in memory."""
    FakeDispatcher._cache.clear()


def test_tuned_once_then_from_memory_then_from_disk():
    assert tune(1) == (NARROW.kernel_id(), "fresh", 6)  # 3 candidates, timed forward and back
    record = next(iter(records().values()))
    assert record["winner"] == NARROW.kernel_id()
    assert record["times_ms"] == {LT.kernel_id(): 3.0, WIDE.kernel_id(): 2.0, NARROW.kernel_id(): 1.0}
    assert set(record["candidates"]) == {LT.kernel_id(), WIDE.kernel_id(), NARROW.kernel_id()}
    assert json.loads(file_of().read_text())["commit"] == A
    assert tune(1) == (NARROW.kernel_id(), "memory", 0)
    new_process()
    assert tune(1) == (NARROW.kernel_id(), "disk", 0)
    assert tune(1) == (NARROW.kernel_id(), "memory", 0)


def test_the_fastest_wins_and_a_candidate_that_does_not_take_the_call_is_not_timed():
    fakes.TIMES[LT.kernel_id()] = 0.5
    assert tune(1)[0] == LT.kernel_id()
    fakes.PROFILED.clear()
    assert tune(4096) == (LT.kernel_id(), "fresh", 4)  # NARROW takes x <= 1024 only
    assert NARROW.kernel_id() not in fakes.PROFILED


def test_a_candidate_that_fails_is_out_and_nothing_false_is_written():
    def broken(**kwargs):
        raise RuntimeError("no kernel for this shape")

    class Broken(fakes.impl("gemm/fake/broken_triton", BackendType.TRITON)):
        execute = staticmethod(broken)

    fakes.TIMES[Broken.kernel_id()] = 0.01  # it would win if it ran
    FakeDispatcher.candidates = [Broken, LT]
    assert tune(1)[:2] == (LT.kernel_id(), "fresh")
    assert next(iter(records().values()))["failed"] == {Broken.kernel_id(): "no kernel for this shape"}
    new_process()
    FakeDispatcher.candidates = [Broken]
    winner, why = FakeDispatcher._tune({"x": 2})
    assert winner is None and why == "Broken: RuntimeError: no kernel for this shape"
    assert len(records()) == 1  # no winner was invented for x = 2


def test_a_winner_timed_while_another_process_measured_is_not_kept_on_disk(monkeypatch):
    """The lease of the GPU was not granted: this process runs what it found, the next one times it again."""
    granted = [False]

    @contextlib.contextmanager
    def lease(device, wait, waiting):
        waiting("process 1")
        yield granted[0]

    monkeypatch.setattr(_dispatch._gpu_lease, "lease", lease)
    winner = NARROW.kernel_id()
    assert tune(1) == (winner, "fresh", 6) and tune(1) == (winner, "memory", 0)
    assert not file_of().exists()
    new_process()
    granted[0] = True
    assert tune(1) == (winner, "fresh", 6) and len(records()) == 1
    new_process()
    assert tune(1) == (winner, "disk", 0)


def test_another_commit_tunes_what_it_meets_and_keeps_the_records_of_the_first():
    tune(1)
    tune(2)
    new_process()
    fakes.install(B)
    assert tune(1)[1:] == ("fresh", 6)
    assert set(json.loads(k)["x"] for k in records(B)) == {1}  # x = 2 is not tuned before it is met
    new_process()
    fakes.install(A)
    assert tune(1)[1:] == ("disk", 0) and tune(2)[1:] == ("disk", 0)


@pytest.mark.parametrize(
    "change",
    ["the winner's code", "the dispatch code", "a new candidate", "the winner is gone"],
)
def test_a_record_of_other_code_or_other_candidates_is_tuned_again(change):
    tune(1)
    tune(4096)
    new_process()
    if change == "the winner's code":
        fakes.CODE[NARROW.kernel_id()] = "code-2"
    elif change == "the dispatch code":
        fakes.SELECTOR[0] = "selector-2"
    elif change == "a new candidate":
        FakeDispatcher.candidates = [*fakes.ALL, fakes.impl("gemm/fake/new_triton", BackendType.TRITON)]
    else:
        FakeDispatcher.candidates = [LT, WIDE]
    winner, how, timed = tune(1)
    assert how == "fresh" and timed > 0
    key = json.dumps({"accumulate": False, "backend": None, "x": 1}, separators=(",", ":"), sort_keys=True)
    assert records()[key]["winner"] == winner
    # the other record is still there, and still used where it holds
    assert len(records()) == 2
    if change == "the winner's code":  # NARROW does not take x = 4096: that record has other candidates
        assert tune(4096)[1] == "disk"


def test_a_damaged_record_is_a_miss_and_the_others_are_kept():
    tune(1)
    tune(2)
    data = json.loads(file_of().read_text())
    key = next(k for k in data["records"] if json.loads(k)["x"] == 1)
    data["records"][key] = {"winner": 7}
    file_of().write_text(json.dumps(data))
    new_process()
    assert tune(2)[1] == "disk"
    assert tune(1)[1] == "fresh"
    assert len(records()) == 2


def test_a_file_that_cannot_be_read_is_a_miss_and_is_replaced():
    tune(1)
    file_of().write_text('{"schema": 1, "records": {')  # cut off
    new_process()
    assert tune(1)[1] == "fresh"
    assert len(records()) == 1


def test_a_file_of_a_newer_format_is_not_overwritten():
    tune(1)
    text = json.dumps({"schema": tune_store.SCHEMA + 1, "records": {}})
    file_of().write_text(text)
    new_process()
    assert tune(1)[1] == "fresh"  # tuned and used in this process
    assert file_of().read_text() == text


@pytest.mark.parametrize("where", ["json.dump", "os.replace"])
def test_an_interrupted_write_leaves_the_file_as_it_was(where):
    tune(1)
    before = file_of().read_text()

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt  # the process is stopped there

    new_process()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            tune_store.json if where == "json.dump" else tune_store.os, where.split(".")[1], interrupted
        )
        with pytest.raises(KeyboardInterrupt):
            tune(2)
    assert file_of().read_text() == before
    assert [p.name for p in file_of().parent.iterdir() if p.name.endswith(".tmp")] == []
    new_process()
    assert tune(1)[1] == "disk"


def test_off_reads_and_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("PRIMUS_TURBO_AUTOTUNE_CACHE", "off")
    assert tune_store.cache_root() is None
    assert tune(1)[1] == "fresh"
    new_process()
    assert tune(1)[1] == "fresh"
    assert not (tmp_path / "cache").exists()


def tuned_by_an_earlier_run():
    data = json.loads(file_of().read_text())
    for record in data["records"].values():
        record["tuned_at"] = "2026-01-01T00:00:00Z"
    file_of().write_text(json.dumps(data))


def test_force_times_again_what_an_earlier_run_tuned_and_the_run_then_reads_it(monkeypatch):
    tune(1)
    tuned_by_an_earlier_run()
    new_process()
    assert tune(1) == (NARROW.kernel_id(), "disk", 0)
    monkeypatch.setenv("PRIMUS_TURBO_AUTOTUNE_FORCE", "1")
    envs.reset_cache()
    new_process()
    fakes.TIMES[WIDE.kernel_id()] = 0.5
    assert tune(1) == (WIDE.kernel_id(), "fresh", 6)
    assert next(iter(records().values()))["winner"] == WIDE.kernel_id()
    new_process()  # another process of this run
    assert tune(1) == (WIDE.kernel_id(), "disk", 0)
    assert not tune_store.tuned_this_run({}) and not tune_store.tuned_this_run({"tuned_at": "yesterday"})


def test_the_default_directory_is_under_the_primus_turbo_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("PRIMUS_TURBO_AUTOTUNE_CACHE")
    monkeypatch.setenv("PRIMUS_TURBO_CACHE", str(tmp_path / "pt"))
    assert tune_store.cache_root() == tmp_path / "pt" / "autotune"


def test_a_pinned_backend_competes_alone_under_a_key_of_its_own():
    fakes.TIMES[LT.kernel_id()] = 0.1  # fastest of all, but not of the TRITON backend
    assert tune(1, BackendType.TRITON) == (NARROW.kernel_id(), "fresh", 4)
    assert tune(1) == (LT.kernel_id(), "fresh", 6)
    keys = {json.loads(k)["backend"] for k in records()}
    assert keys == {"TRITON", None}


def test_dispatch_reports_how_the_winner_was_found():
    GlobalBackendManager.set_auto_tune(True)
    default = BackendChoice(BackendType.HIPBLASLT)
    assert FakeDispatcher.dispatch(default, x=1) == NARROW.kernel_id()
    assert FakeDispatcher.dispatch(default, x=1) == NARROW.kernel_id()
    new_process()
    assert FakeDispatcher.dispatch(default, x=1) == NARROW.kernel_id()
    (row,) = [r for r in dispatch_report() if r["dispatcher"] == "FakeDispatcher"]
    assert row["source"] == "autotune" and row["kernel"] == NARROW.kernel_id()
    assert row["tune"] == {"fresh": 1, "memory": 1, "disk": 1}
    # a pinned backend is "user"; with auto-tune on its own implementations compete
    GlobalBackendManager.set_auto_tune(None)
    reset_dispatch_report()
    pinned = BackendChoice(backend=BackendType.TRITON)
    assert FakeDispatcher.dispatch(default, pinned, x=1) == WIDE.kernel_id()  # the backend's own choice
    GlobalBackendManager.set_auto_tune(True)
    assert FakeDispatcher.dispatch(default, pinned, x=1) == NARROW.kernel_id()
    rows = {(r["source"], r["kernel"]): r.get("tune") for r in dispatch_report()}
    assert rows == {("user", WIDE.kernel_id()): None, ("user", NARROW.kernel_id()): {"fresh": 1}}


def test_an_accumulating_call_is_timed_on_scratch_and_adds_once():
    GlobalBackendManager.set_auto_tune(True)
    out = torch.full((4,), 3.0)
    FakeDispatcher.dispatch(BackendChoice(BackendType.HIPBLASLT), x=5, accumulate=True, out=out)
    assert len(fakes.PROFILED) == 6
    torch.testing.assert_close(out, torch.full((4,), 8.0))


# ---- a CUDA graph is captured: what is in memory is used, and nothing else is done ----


@pytest.fixture
def capture(monkeypatch):
    """Call it to begin a capture. From then on, touching the tuning file or timing a candidate is an error, which the
    test sees even if the dispatcher would go on without the file."""
    touched = []

    def forbid(name):
        def touch(*args, **kwargs):
            touched.append(name)
            raise AssertionError(f"{name} during a capture")

        return touch

    def begin():
        monkeypatch.setattr(FakeDispatcher, "_is_graph_capturing", staticmethod(lambda: True))
        for name in ("path", "lookup", "records", "signature_lock", "save"):
            monkeypatch.setattr(tune_store.TuneStore, name, forbid(name))
        for name in ("_flock", "cache_root"):
            monkeypatch.setattr(tune_store, name, forbid(name))
        for name in ("_race", "profile"):
            monkeypatch.setattr(FakeDispatcher, name, classmethod(forbid(name)))
        reset_dispatch_report()

    yield begin
    assert touched == []


def reported():
    return [(r["source"], r["kernel"], r.get("tune")) for r in dispatch_report()]


DEFAULT, TRITON = BackendChoice(BackendType.HIPBLASLT), BackendChoice(backend=BackendType.TRITON)


@pytest.mark.parametrize("found", ["fresh", "disk"])
def test_a_captured_call_runs_the_winner_of_its_warm_up(capture, found):
    GlobalBackendManager.set_auto_tune(True)
    if found == "disk":
        tune(1)
        new_process()
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == NARROW.kernel_id()
    assert reported() == [("autotune", NARROW.kernel_id(), {found: 1})]
    capture()
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == NARROW.kernel_id()  # not the default, hipBLASLt
    assert reported() == [("autotune", NARROW.kernel_id(), {"memory": 1})]


def test_a_captured_call_without_a_warm_up_runs_the_default(capture):
    GlobalBackendManager.set_auto_tune(True)
    tune(1)
    tune(2)
    new_process()
    tune(1)
    capture()
    # x = 2 is in the file only, x = 1 accumulating is another signature than x = 1
    assert FakeDispatcher.dispatch(DEFAULT, x=2) == LT.kernel_id()
    assert FakeDispatcher.dispatch(DEFAULT, x=1, accumulate=True, out=torch.zeros(4)) == LT.kernel_id()
    assert reported() == [("default", LT.kernel_id(), None)]


def test_a_captured_call_of_a_pinned_backend_runs_that_backend(capture):
    GlobalBackendManager.set_auto_tune(True)
    fakes.TIMES[LT.kernel_id()] = 0.1  # the fastest of all, not of the pinned backend
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == LT.kernel_id()
    assert FakeDispatcher.dispatch(DEFAULT, x=2) == LT.kernel_id()
    assert FakeDispatcher.dispatch(DEFAULT, TRITON, x=1) == NARROW.kernel_id()
    capture()
    assert FakeDispatcher.dispatch(DEFAULT, TRITON, x=1) == NARROW.kernel_id()
    # x = 2 was tuned without the pin only: the backend's own choice, not the winner of all
    assert FakeDispatcher.dispatch(DEFAULT, TRITON, x=2) == WIDE.kernel_id()
    assert sorted(reported(), key=str) == [
        ("user", NARROW.kernel_id(), {"memory": 1}),
        ("user", WIDE.kernel_id(), None),
    ]


def test_a_captured_call_with_auto_tune_off_ignores_what_was_tuned(capture):
    tune(1)
    tune(1, BackendType.TRITON)
    capture()
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == LT.kernel_id()
    assert FakeDispatcher.dispatch(DEFAULT, TRITON, x=1) == WIDE.kernel_id()


def test_a_pinned_kernel_goes_before_the_winner_in_a_capture(capture, monkeypatch):
    GlobalBackendManager.set_auto_tune(True)
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == NARROW.kernel_id()
    monkeypatch.setattr(FakeDispatcher, "_kernel_backend", classmethod(lambda cls, kernel, **kw: WIDE))
    capture()
    assert FakeDispatcher.dispatch(DEFAULT, BackendChoice(kernel=WIDE.kernel_id()), x=1) == WIDE.kernel_id()


def test_a_dispatcher_with_a_tune_of_its_own_is_not_asked_during_a_capture(capture, monkeypatch):
    GlobalBackendManager.set_auto_tune(True)
    asked = []
    monkeypatch.setattr(
        FakeDispatcher, "tune", classmethod(lambda cls, **kwargs: asked.append(kwargs) or WIDE)
    )
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == WIDE.kernel_id()
    capture()
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == LT.kernel_id()
    assert len(asked) == 1


# ---- a pinned backend that takes a call only through a Cell auto-tune finds ----

CELL = fakes.impl("gemm/fake/bf16_hipkittens", BackendType.HIPKITTENS, takes=lambda x: x <= 1024)
KITTENS = BackendChoice(backend=BackendType.HIPKITTENS)


@pytest.fixture
def cell_only(monkeypatch):
    """HIPKITTENS without a kernel of its own (``can_handle`` is False, as while Cells are not turned on), and its Cell,
    the slowest candidate of all. Returns what runs, by kernel ID, timings included."""

    class Existing(KernelBackend):
        technology = BackendType.HIPKITTENS

        @staticmethod
        def can_handle(**kwargs):
            return False

        @staticmethod
        def execute(**kwargs):
            raise AssertionError("it takes no call")

    ran = []
    for backend in (LT, WIDE, NARROW, CELL):
        execute = backend.execute
        monkeypatch.setattr(
            backend,
            "execute",
            staticmethod(lambda _b=backend, _run=execute, **kw: (ran.append(_b.kernel_id()), _run(**kw))[1]),
        )
    monkeypatch.setattr(
        FakeDispatcher,
        "_backends",
        {**FakeDispatcher._backends, BackendType.HIPKITTENS: BackendEntry(Existing)},
    )
    FakeDispatcher.candidates = [LT, WIDE, NARROW, CELL]
    fakes.TIMES[CELL.kernel_id()] = 9.0
    reset_dispatch_report()
    return ran


def test_auto_tune_finds_the_cell_of_a_pinned_backend_that_has_nothing_else(cell_only, capture):
    GlobalBackendManager.set_auto_tune(True)
    for how in ("fresh", "memory", "disk"):
        if how == "disk":
            new_process()
        reset_dispatch_report()
        assert FakeDispatcher.dispatch(DEFAULT, KITTENS, x=1) == CELL.kernel_id()
        assert reported() == [("user", CELL.kernel_id(), {how: 1})]
    (record,) = records().values()
    assert set(record["candidates"]) == {CELL.kernel_id()} and record["signature"]["backend"] == "HIPKITTENS"
    capture()
    assert FakeDispatcher.dispatch(DEFAULT, KITTENS, x=1) == CELL.kernel_id()
    assert reported() == [("user", CELL.kernel_id(), {"memory": 1})]
    assert set(cell_only) == {CELL.kernel_id()}  # nothing of another backend, not even to time it


def test_a_pinned_backend_without_a_candidate_is_an_error_that_says_why(cell_only, monkeypatch):
    GlobalBackendManager.set_auto_tune(True)
    monkeypatch.setattr(
        FakeDispatcher,
        "_why_none",
        classmethod(lambda cls, backend, x, **kw: f"x={x} is outside its shapes."),
    )
    with pytest.raises(ValueError) as error:
        FakeDispatcher.dispatch(DEFAULT, KITTENS, x=2048)
    said = str(error.value)
    assert "User specified backend HIPKITTENS cannot handle the given inputs" in said
    assert "x=2048 is outside its shapes." in said
    assert cell_only == [] and reported() == [] and not file_of().exists()


def test_a_pinned_backend_with_auto_tune_off_takes_what_it_took(cell_only):
    with pytest.raises(ValueError, match="HIPKITTENS cannot handle the given inputs"):
        FakeDispatcher.dispatch(DEFAULT, KITTENS, x=1)
    assert cell_only == [] and reported() == [] and not file_of().exists()


def test_a_pinned_backend_whose_candidates_all_fail_says_how(cell_only, monkeypatch):
    def broken(**kwargs):
        raise MemoryError("no room")

    monkeypatch.setattr(CELL, "execute", staticmethod(broken))
    GlobalBackendManager.set_auto_tune(True)
    with pytest.raises(RuntimeError, match=r"HIPKITTENS has .* chose none: Fake\[.*\]: MemoryError: no room"):
        FakeDispatcher.dispatch(DEFAULT, KITTENS, x=1)
    assert cell_only == [] and reported() == [] and not file_of().exists()


def test_a_captured_call_only_a_cell_takes_has_to_be_tuned_before(cell_only, capture):
    GlobalBackendManager.set_auto_tune(True)
    capture()
    with pytest.raises(RuntimeError, match="HIPKITTENS has .* Run the call once before the capture"):
        FakeDispatcher.dispatch(DEFAULT, KITTENS, x=1)
    with pytest.raises(ValueError, match="HIPKITTENS cannot handle the given inputs"):
        FakeDispatcher.dispatch(DEFAULT, KITTENS, x=2048)
    assert cell_only == [] and reported() == []


# ---- the operands are on another GPU than the current one ----


@pytest.fixture
def two_gpus(monkeypatch):
    """Two GPUs that are only a number: GPU 0 is current and the operands are on GPU 1. Returns ``(current, seen)``:
    the current GPU, and ``(what, the GPU that was current)`` of everything the dispatcher does with a device."""
    current, seen = [0], []

    class Device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            self.before, current[0] = current[0], self.index

        def __exit__(self, *error):
            current[0] = self.before

    def noting(what, function):
        def noted(*args, **kwargs):
            seen.append((what, current[0]))
            return function(*args, **kwargs)

        return noted

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "device", Device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", noting("synchronize", lambda: None))
    monkeypatch.setattr(FakeDispatcher, "_input_device", classmethod(lambda cls, kwargs: 1))
    monkeypatch.setattr(FakeDispatcher, "_device_index", AutoKernelDispatcher.__dict__["_device_index"])
    for name in ("_tuning_inputs", "profile"):
        real = getattr(FakeDispatcher, name).__func__
        monkeypatch.setattr(FakeDispatcher, name, classmethod(noting(name, real)))
    for impl in (LT, WIDE, NARROW):
        monkeypatch.setattr(impl, "execute", staticmethod(noting("execute", impl.execute)))
    profile = tune_store.device_profile
    monkeypatch.setattr(
        tune_store,
        "device_profile",
        lambda index: (seen.append(("device_profile", index)), profile(index))[1],
    )
    return current, seen


def test_a_call_is_tuned_and_run_on_the_gpu_of_its_operands(two_gpus):
    current, seen = two_gpus
    GlobalBackendManager.set_auto_tune(True)
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == NARROW.kernel_id()
    whats = {"synchronize", "_tuning_inputs", "profile", "execute", "device_profile"}
    assert {what for what, _ in seen} == whats and {gpu for _, gpu in seen} == {1}
    assert current == [0]
    seen.clear()
    assert FakeDispatcher.tune(x=2) is NARROW  # the public tune() as well
    assert {gpu for _, gpu in seen} == {1} and current == [0]


@pytest.mark.parametrize("mode", ["default", "pinned backend", "pinned kernel", "fallback"])
def test_every_way_to_choose_runs_on_the_gpu_of_the_operands(two_gpus, monkeypatch, mode):
    current, seen = two_gpus
    default, user, kernel = DEFAULT, None, LT.kernel_id()
    if mode == "pinned backend":
        user, kernel = TRITON, WIDE.kernel_id()
    elif mode == "pinned kernel":
        monkeypatch.setattr(FakeDispatcher, "_kernel_backend", classmethod(lambda cls, kernel, **kw: NARROW))
        user = BackendChoice(kernel=NARROW.kernel_id())
        kernel = NARROW.kernel_id()
    elif mode == "fallback":
        default = BackendChoice(BackendType.CK)  # not registered: the first backend that takes the call runs
    assert FakeDispatcher.dispatch(default, user, x=1) == kernel
    assert seen == [("execute", 1)] and current == [0]


def test_the_callers_gpu_is_current_again_after_an_error(two_gpus, monkeypatch):
    current, seen = two_gpus

    def broken(**kwargs):
        seen.append(("broken", current[0]))
        raise MemoryError("no room")

    monkeypatch.setattr(LT, "execute", staticmethod(broken))
    with pytest.raises(MemoryError):
        FakeDispatcher.dispatch(DEFAULT, x=1)
    assert seen == [("broken", 1)] and current == [0]


def test_a_capture_on_the_callers_gpu_is_not_disturbed_by_a_call_on_another(two_gpus, monkeypatch):
    current, seen = two_gpus
    GlobalBackendManager.set_auto_tune(True)
    monkeypatch.setattr(FakeDispatcher, "_is_graph_capturing", staticmethod(lambda: current[0] == 0))
    assert FakeDispatcher.dispatch(DEFAULT, x=1) == LT.kernel_id()
    assert seen == [("execute", 1)]


# ---- several processes ----


def run_tuner(tmp_path, name, x, delay, commit=A):
    env = dict(os.environ, PYTHONPATH=f"{_CHECKOUT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    result = tmp_path / f"{name}.json"
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.pytorch.core.autotune_fakes", commit, str(x), str(delay), str(result)],
        cwd=_CHECKOUT,
        env=env,
    )
    return process, result


def wait(processes):
    for process, result in processes:
        assert process.wait(timeout=300) == 0
    return [json.loads(result.read_text()) for _, result in processes]


def test_processes_that_miss_the_same_call_tune_it_once(tmp_path):
    results = wait([run_tuner(tmp_path, f"p{i}", 1, 0.3) for i in range(4)])
    assert sorted(r["how"] for r in results) == ["disk", "disk", "disk", "fresh"]
    assert sum(r["profiled"] for r in results) == 6
    assert {r["winner"] for r in results} == {NARROW.kernel_id()}


def test_processes_that_tune_different_calls_keep_both_records(tmp_path):
    results = wait([run_tuner(tmp_path, "one", 1, 0.3), run_tuner(tmp_path, "two", 4096, 0.3)])
    assert [r["how"] for r in results] == ["fresh", "fresh"]
    assert {json.loads(k)["x"] for k in records()} == {1, 4096}


def test_with_force_the_processes_of_a_run_time_a_call_once(tmp_path, monkeypatch):
    tune(1)
    tuned_by_an_earlier_run()
    monkeypatch.setenv("PRIMUS_TURBO_AUTOTUNE_FORCE", "1")
    results = wait([run_tuner(tmp_path, f"p{i}", 1, 0.3) for i in range(4)])
    assert sorted(r["how"] for r in results) == ["disk", "disk", "disk", "fresh"]
    assert sum(r["profiled"] for r in results) == 6


def test_a_process_killed_while_it_tunes_does_not_block_the_next(tmp_path):
    victim, _ = run_tuner(tmp_path, "victim", 1, 30.0)  # holds the lock of x = 1 while it is timed
    lock_dir = file_of().parent / ".locks"
    deadline = time.monotonic() + 120
    while not (lock_dir.is_dir() and any(lock_dir.iterdir())) and time.monotonic() < deadline:
        time.sleep(0.1)
    time.sleep(1.0)  # past taking the lock
    victim.send_signal(signal.SIGKILL)
    victim.wait()
    start = time.monotonic()
    assert tune(1) == (NARROW.kernel_id(), "fresh", 6)
    assert time.monotonic() - start < 10
