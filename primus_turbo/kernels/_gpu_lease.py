###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One measurement at a time on a GPU, whoever makes it.

A time measured while something else runs on the GPU is not a time of the kernel, and nothing in the
number says so. Several agents on one machine meet that case by default: each sees every GPU. Two guards:

- ``lease(device)`` is held by whoever times something: the benchmark of a Cell, auto-tune. It is a
  ``flock`` lock on a file named after the PCI address of the GPU, so it does not depend on how a process
  numbers its GPUs, and the system drops it when its process ends, however it ends. A process holds it
  once: what it times inside, such as the auto-tune of a baseline, has it already.
- ``busy_percent(device)`` is what the driver says about the GPU, for everything that asks for no lease:
  a server, a training run. ``measuring`` looks at it before and after a benchmark. Auto-tune does not: it
  runs inside a job that keeps the GPU busy itself.

The files are in ``/dev/shm/primus_turbo_gpu``, which a container that shares the IPC namespace of its host
(``docker run --ipc=host``) shares too; ``PRIMUS_TURBO_GPU_LOCKS`` names another directory, or ``off``.
Importing this module imports no framework.
"""

import contextlib
import fcntl
import getpass
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import primus_turbo.common.envs as envs

__all__ = ["busy_percent", "lease", "measuring"]

IDLE_PERCENT = 5  # what an unused GPU may show
BENCH_WAIT_S = 1800.0
TUNE_WAIT_S = 60.0  # a training step waits for it
_OFF = ("0", "off", "false", "no", "none")
_PCI_DEVICES = Path("/sys/bus/pci/devices")
_POLL_S = 0.05
_guard = threading.Lock()
_held = {}  # (process, file) -> [descriptor, how many times this process has it]


def pci_address(device) -> Optional[str]:
    """``0000:05:00.0`` for a GPU of this process (its torch index), or None when torch cannot say."""
    try:
        import torch

        props = torch.cuda.get_device_properties(device)
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except Exception:  # noqa: BLE001 -- no GPU, or a torch without these fields: then there is no lease
        return None


def directory() -> Optional[Path]:
    """Where the lock files are, or None when ``PRIMUS_TURBO_GPU_LOCKS`` turns them off."""
    value = envs.PRIMUS_TURBO_GPU_LOCKS
    if value is not None:
        return None if value.strip().lower() in _OFF else Path(value).expanduser()
    shared = Path("/dev/shm")
    return (shared if os.access(shared, os.W_OK) else Path("/tmp")) / "primus_turbo_gpu"


def _open(path):
    """A descriptor of the lock file, which every user of the machine can lock."""
    if not path.parent.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(path.parent, 0o1777)
    # Without O_CREAT first: in a directory like /tmp the system refuses it on the file of another user.
    for flags in (os.O_RDWR, os.O_RDONLY):
        with contextlib.suppress(FileNotFoundError, PermissionError):
            return os.open(path, flags | os.O_NOFOLLOW)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666)
    with contextlib.suppress(OSError):
        os.fchmod(fd, 0o666)  # whatever the umask is
    return fd


def _user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):  # a user without a name, as in a container
        return f"user {os.getuid()}"


def _try(path) -> Optional[int]:
    """The descriptor of the lock on ``path``, or None when another process has it."""
    fd, held = _open(path), False
    try:
        with contextlib.suppress(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # a lock on a file that was removed meanwhile is none
            with contextlib.suppress(FileNotFoundError):
                held = os.path.samestat(os.fstat(fd), os.stat(path))
    finally:
        if not held:
            os.close(fd)
    if not held:
        return None
    with contextlib.suppress(OSError):  # for the message of who waits; not possible when opened read-only
        text = f"process {os.getpid()} of {_user()}: {' '.join(sys.argv)[:200]}\n"
        os.ftruncate(fd, 0)
        os.pwrite(fd, text.encode("utf-8", "replace"), 0)
    return fd


def _acquire(key) -> bool:
    with _guard:
        if key in _held:
            _held[key][1] += 1
            return True
        fd = _try(key[1])
        if fd is None:
            return False
        _held[key] = [fd, 1]
        return True


def _release(key) -> None:
    with _guard:
        _held[key][1] -= 1
        if _held[key][1] == 0:
            fd, _ = _held.pop(key)
            with contextlib.suppress(OSError):
                os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _holder(path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip() or "another process"
    except OSError:
        return "another process"


@contextlib.contextmanager
def lease(device, wait: float = 0.0, waiting=None):
    """Hold the lease of a GPU of this process. Yields ``True``; ``False`` when another process still has
    it after ``wait`` seconds; ``None`` when there are no leases here (turned off, no GPU, no file system
    that locks). ``waiting(holder)`` is called once, before a wait."""
    root, address = directory(), pci_address(device)
    if root is None or address is None:
        yield None
        return
    key, deadline = (os.getpid(), root / f"{address}.lock"), time.monotonic() + wait
    try:
        held = _acquire(key)
        while not held and time.monotonic() < deadline:
            if waiting is not None:
                waiting(_holder(key[1]))
                waiting = None
            time.sleep(_POLL_S)
            held = _acquire(key)
    except OSError:
        yield None
        return
    try:
        yield held
    finally:
        if held:
            _release(key)


def busy_percent(device, samples: int = 10) -> Optional[int]:
    """The highest load the driver reports for a GPU of this process over ``samples`` tenths of a second,
    the work of this process included; None where it reports none."""
    address, highest = pci_address(device), None
    if address is None:
        return None
    for i in range(samples):
        if i:
            time.sleep(0.1)
        try:
            now = int((_PCI_DEVICES / address / "gpu_busy_percent").read_text())
        except (OSError, ValueError):
            return highest
        highest = now if highest is None else max(highest, now)
    return highest


@contextlib.contextmanager
def measuring(device, wait: float = BENCH_WAIT_S, allow_busy: bool = False):
    """Around a benchmark, before it puts anything on the GPU: hold the lease and see that the GPU is
    unused. Exits with the reason when it is not, unless ``allow_busy``. Yields the load it found, for the
    records. Says so when the GPU is still in use after the benchmark, which then was not alone."""

    def say(text):
        print(text, file=sys.stderr, flush=True)

    def waiting(holder):
        say(f"GPU {pci_address(device)} is being measured on by {holder}; waiting up to {wait:.0f} s")

    with lease(device, wait, waiting) as held:
        if held is False:
            sys.exit(f"GPU {pci_address(device)} was not free in {wait:.0f} s. Choose another one.")
        load = busy_percent(device)
        if load is not None and load > IDLE_PERCENT:
            text = f"GPU {pci_address(device)} is in use ({load} %) by something that takes no lease"
            if not allow_busy:
                sys.exit(f"{text}. Choose another one, or time it all the same with --allow-busy.")
            say(f"WARNING: {text}; these times are not those of the kernels alone.")
        yield load
        if load is None or load > IDLE_PERCENT:
            return
        deadline = time.monotonic() + 3.0  # what this process ran may show for a moment
        while (after := busy_percent(device, samples=3)) is not None and after > IDLE_PERCENT:
            if time.monotonic() >= deadline:
                say(
                    f"WARNING: GPU {pci_address(device)} is in use ({after} %) after the benchmark: something "
                    "else started on it meanwhile. Measure again."
                )
                return
