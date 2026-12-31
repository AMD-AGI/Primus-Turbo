###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""tools/ci/run_pytest.py, which reruns only the failed tests of a CI step that is retried. Host-only."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

RUN_PYTEST = Path(__file__).resolve().parents[3] / "tools" / "ci" / "run_pytest.py"

# Each test appends its name to ran.txt. test_flaky does what FLAKY says, only while the file "once" is there.
SUITE = """
import os, pathlib, signal, time
import pytest
if os.environ.get("BROKEN") and pathlib.Path("once").exists():
    raise RuntimeError("cannot be collected")

def ran(name):
    with open("ran.txt", "a") as f:
        f.write(name + "\\n")

@pytest.mark.parametrize("i", range(12))
def test_pass(i):
    ran(f"pass{i}")

def test_flaky():
    ran("flaky")
    if pathlib.Path("once").exists():
        if os.environ.get("FLAKY") == "crash":
            os._exit(1)
        if os.environ.get("FLAKY") == "hang":
            time.sleep(60)
        assert os.environ.get("FLAKY") != "fail"

def test_last():
    ran("last")
"""
EVERY = sorted([*(f"pass{i}" for i in range(12)), "flaky", "last"])
XDIST = ("-n", "2", "--dist", "worksteal")


@pytest.fixture
def attempt(tmp_path):
    (tmp_path / "test_suite.py").write_text(SUITE)
    (tmp_path / "test_other.py").write_text("def test_other():\n    pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "once").touch()

    def run(*args, timeout=None, **env):
        """One attempt: (exit code, sorted names of the tests that ran, output)."""
        ran = tmp_path / "ran.txt"
        ran.write_text("")
        command = [sys.executable, str(RUN_PYTEST), "-v", *(args or ("test_suite.py",))]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV"))} | env
        if timeout:
            command = ["timeout", "-k", "5s", timeout, *command]
        p = subprocess.run(command, cwd=tmp_path, env=env, text=True, capture_output=True)
        return p.returncode, sorted(ran.read_text().split()), p.stdout + p.stderr

    run.passes_from_now_on = (tmp_path / "once").unlink
    run.path = tmp_path
    return run


@pytest.mark.parametrize(
    "args, flaky",
    [
        ((), "fail"),
        (XDIST, "fail"),
        (XDIST, "crash"),
        ((*XDIST, "--timeout=5", "--timeout-method=thread"), "hang"),  # the timeout ends the worker
    ],
    ids=["one process", "xdist", "worker crash", "test timeout"],
)
def test_retry_runs_only_what_failed(attempt, args, flaky):
    args = ("test_suite.py", *args)
    code, ran, out = attempt(*args, FLAKY=flaky)
    assert (code, ran) == (1, EVERY) and "::warning" not in out
    code, ran, out = attempt(*args, FLAKY=flaky)
    assert (code, ran) == (1, ["flaky"])
    assert "::warning title=Retrying only the 1 failed tests::test_suite.py::test_flaky" in out
    attempt.passes_from_now_on()
    assert attempt(*args)[:2] == (0, ["flaky"])
    assert attempt(*args)[:2] == (0, EVERY)  # nothing failed: no record is left


@pytest.mark.parametrize(
    "args, first",
    [
        (("-n", "1", "--max-worker-restart=0"), dict(FLAKY="crash")),
        ((), dict(FLAKY="crash")),  # ends pytest itself, as a per-test timeout may
        ((), dict(FLAKY="hang", timeout="5s")),
        (XDIST, dict(FLAKY="hang", timeout="8s")),
        ((), dict(BROKEN="1")),
        (XDIST, dict(BROKEN="1")),
        (("-x",), dict(FLAKY="fail")),
    ],
    ids=[
        "no worker left",
        "crash",
        "timeout",
        "xdist timeout",
        "collection",
        "xdist collection",
        "-x",
    ],
)
def test_retry_runs_everything_after_an_incomplete_run(attempt, args, first):
    code, _, _ = attempt("test_suite.py", "test_other.py", *args, **first)
    assert code != 0
    attempt.passes_from_now_on()
    code, ran, out = attempt("test_suite.py", "test_other.py", *args)
    assert (code, ran) == (0, EVERY) and "::warning" not in out


def test_steps_keep_separate_records(attempt):
    assert attempt("test_suite.py", FLAKY="fail")[0] == 1
    attempt.passes_from_now_on()
    assert attempt("test_suite.py", "-k", "not other")[:2] == (0, EVERY)
    assert attempt("test_suite.py")[:2] == (0, ["flaky"])


def test_retry_fails_when_a_failed_test_is_gone(attempt):
    assert attempt("test_suite.py", FLAKY="fail")[0] == 1
    suite = attempt.path / "test_suite.py"
    suite.write_text(suite.read_text().replace("test_flaky", "test_renamed"))
    attempt.passes_from_now_on()
    code, _, out = attempt("test_suite.py")
    assert code == 1 and "::error::The retry did not run test_suite.py::test_flaky" in out
