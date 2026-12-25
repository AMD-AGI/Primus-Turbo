###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``kernels/_gpu_lease``: one measurement at a time on a GPU. Needs no GPU, no torch and no build."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import primus_turbo.common.envs as envs
from primus_turbo.kernels import _gpu_lease

ROOT = Path(__file__).resolve().parents[3]
ADDRESSES = {0: "0000:05:00.0", 1: "0000:15:00.0"}


@pytest.fixture(autouse=True)
def gpus(monkeypatch, tmp_path):
    """Two GPUs, unused, and a directory of locks of their own."""
    monkeypatch.setenv("PRIMUS_TURBO_GPU_LOCKS", str(tmp_path / "locks"))
    envs.reset_cache()
    monkeypatch.setattr(_gpu_lease, "pci_address", ADDRESSES.get)
    monkeypatch.setattr(_gpu_lease, "_PCI_DEVICES", tmp_path / "pci")
    for address in ADDRESSES.values():
        (tmp_path / "pci" / address).mkdir(parents=True)
    load(tmp_path, 0, 0), load(tmp_path, 1, 0)
    yield
    envs.reset_cache()


def load(tmp_path, device, percent):
    (tmp_path / "pci" / ADDRESSES[device] / "gpu_busy_percent").write_text(f"{percent}\n")


@pytest.fixture
def other_process():
    """``start(device)``: a process that holds the lease of a GPU until it is told to stop."""
    body = (
        "import sys\nfrom primus_turbo.kernels import _gpu_lease\n"
        "_gpu_lease.pci_address = lambda device: sys.argv[1]\n"
        "with _gpu_lease.lease(0) as held:\n    print(held, flush=True)\n    sys.stdin.readline()\n"
        "print('released', flush=True)\n"
    )
    started = []

    def start(device):
        command = [sys.executable, "-c", body, ADDRESSES[device]]
        process = subprocess.Popen(
            command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ)
        )
        started.append(process)
        assert process.stdout.readline() == "True\n"
        return process

    yield start
    for process in started:
        process.kill()
        process.communicate()


def test_two_processes_do_not_measure_on_one_gpu(other_process):
    process = other_process(0)
    with _gpu_lease.lease(0) as held:
        assert held is False
    with _gpu_lease.lease(1) as held:  # another GPU is another lease
        assert held is True
    said = []
    threading.Timer(0.3, lambda: (process.stdin.write("\n"), process.stdin.flush())).start()
    with _gpu_lease.lease(0, wait=20, waiting=said.append) as held:
        assert held is True
    assert len(said) == 1 and str(process.pid) in said[0]


def test_a_process_that_is_killed_leaves_no_lease(other_process):
    process = other_process(0)
    process.send_signal(signal.SIGKILL)
    process.wait()
    with _gpu_lease.lease(0, wait=5) as held:
        assert held is True


def test_what_a_measurement_measures_inside_has_the_lease_already(other_process):
    with _gpu_lease.lease(0) as outer, _gpu_lease.lease(0) as inner:
        assert outer is True and inner is True
        found = []

        def backward():  # autograd runs on a thread of its own
            with _gpu_lease.lease(0) as held:
                found.append(held)

        thread = threading.Thread(target=backward)
        thread.start()
        thread.join()
        assert found == [True]
    other_process(0)  # the last one to leave gave it back


def test_a_removed_lock_file_is_not_a_lock(tmp_path):
    with _gpu_lease.lease(0) as held:
        assert held is True
        (file,) = (tmp_path / "locks").iterdir()
        assert oct(file.stat().st_mode)[-3:] == "666" and str(os.getpid()) in file.read_text()
    file.unlink()
    with _gpu_lease.lease(0) as held:
        assert held is True and file.exists()


def test_without_locks_there_is_no_answer(monkeypatch, tmp_path):
    with _gpu_lease.lease(7) as held:  # torch does not know this GPU
        assert held is None
    (tmp_path / "file").write_text("")
    for value in ("off", "0", str(tmp_path / "file" / "below")):
        monkeypatch.setenv("PRIMUS_TURBO_GPU_LOCKS", value)
        envs.reset_cache()
        with _gpu_lease.lease(0) as held:
            assert held is None


def test_the_default_directory_is_one_that_containers_share(monkeypatch):
    monkeypatch.delenv("PRIMUS_TURBO_GPU_LOCKS")
    envs.reset_cache()
    assert _gpu_lease.directory() in (Path("/dev/shm/primus_turbo_gpu"), Path("/tmp/primus_turbo_gpu"))


def test_a_benchmark_does_not_start_on_a_gpu_in_use(tmp_path, capsys):
    load(tmp_path, 0, 97)
    with pytest.raises(SystemExit, match="in use \\(97 %\\).*--allow-busy"):
        with _gpu_lease.measuring(0):
            pytest.fail("it started")
    with _gpu_lease.measuring(0, allow_busy=True) as found:
        assert found == 97
    assert "WARNING" in capsys.readouterr().err
    with _gpu_lease.lease(0) as held:  # neither kept the lease
        assert held is True


def test_a_benchmark_waits_for_another_and_gives_up(other_process, capsys):
    process = other_process(0)
    begin = time.monotonic()
    with pytest.raises(SystemExit, match="was not free in 0 s"):
        with _gpu_lease.measuring(0, wait=0.2):
            pytest.fail("it started")
    assert 0.2 <= time.monotonic() - begin < 10
    assert f"measured on by process {process.pid}" in capsys.readouterr().err


def test_a_benchmark_says_when_it_was_not_alone(tmp_path, capsys):
    with _gpu_lease.measuring(0) as found:
        assert found == 0
    assert capsys.readouterr().err == ""
    with _gpu_lease.measuring(0):
        load(tmp_path, 0, 60)
    assert "something else started on it" in capsys.readouterr().err


def test_a_driver_that_reports_no_load_stops_nothing(tmp_path):
    (tmp_path / "pci" / ADDRESSES[0] / "gpu_busy_percent").unlink()
    with _gpu_lease.measuring(0) as found:
        assert found is None
