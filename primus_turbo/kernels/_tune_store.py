###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Auto-tune winners kept on disk, so that a new process runs them without timing anything again.

One JSON file per operator, per Primus-Turbo commit, per device and per runtime::

    <root>/<commit>/<device profile>/<runtime profile>/<operator>.json

``<root>`` is ``PRIMUS_TURBO_AUTOTUNE_CACHE``, by default ``$PRIMUS_TURBO_CACHE/autotune``
(``~/.cache/primus_turbo/autotune``). The file maps a call signature to the implementation that
won its race, with the measured times and the fingerprints of every candidate. Which tile or
pipeline an implementation then runs is its own business (a Cell's ``src/config.py``), not this
file's.

- **commit**: the full SHA of the Primus-Turbo that tuned. A source checkout asks git; an installed
  package reads what the build recorded (``primus_turbo._build_info``). Another commit reads and
  writes another directory, so the records of each one stay.
- **device profile**: the architecture, the number of compute units, and a hash of the device's name
  and memory size.
- **runtime profile**: a hash of the versions of torch, HIP, hipBLASLt, Triton and FlyDSL.

Concurrency. A process that has to tune a signature first takes the lock of that signature
(``.locks/<hash>.lock`` beside the file) and reads the file again: of several processes that miss
the same signature, one times it and the others read its result. Other signatures are tuned at the
same time. A write takes the file's own lock for as long as it reads, merges and replaces the file;
the new content is written to a temporary file in the same directory and renamed over it, so a
reader sees the old file or the new one, never a part. The locks are ``flock`` locks: the system
drops them when their process ends, however it ends, and a lock that is not granted within its
time is given up on (the process then tunes, or skips the write, without it).

Timing again. With ``PRIMUS_TURBO_AUTOTUNE_FORCE=1`` a record is used only if it was tuned after
this process started (:func:`tuned_this_run`). The first process of a run to miss a signature
times it and replaces the record under the signature's lock, and the others of the run read that
one: each signature is timed once per run.
"""

import contextlib
import fcntl
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger

__all__ = [
    "SCHEMA",
    "TUNED_AT",
    "TuneStore",
    "cache_root",
    "device_profile",
    "runtime_profile",
    "tuned_this_run",
    "turbo_commit",
]

# Version of the file format. A file of another version is not read; one of an older version is
# replaced at the next write, one of a newer version is left as it is.
SCHEMA = 1
# Longest wait for another process that is tuning the same signature, and for the file's own lock.
SIGNATURE_LOCK_TIMEOUT_S = 900.0
FILE_LOCK_TIMEOUT_S = 60.0
_OFF = ("0", "off", "false", "no", "none")
# The ``tuned_at`` of a record, in UTC, to the second.
TUNED_AT = "%Y-%m-%dT%H:%M:%SZ"


def _process_start() -> float:
    """When this process started, in seconds since the epoch: from ``/proc`` on Linux, else now."""
    try:
        with open("/proc/stat", encoding="ascii") as f:
            boot = next(float(line.split()[1]) for line in f if line.startswith("btime "))
        after_name = Path("/proc/self/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
        return boot + int(after_name[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return time.time()


_STARTED = _process_start()


def _short_hash(value: Any, length: int = 12) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", str(text)).strip("_") or "unknown"


def cache_root() -> Optional[Path]:
    """The directory of the tuning files, or None when ``PRIMUS_TURBO_AUTOTUNE_CACHE`` turns them off."""
    value = envs.PRIMUS_TURBO_AUTOTUNE_CACHE
    if value is not None and value.strip().lower() in _OFF:
        return None
    if value is None:
        return Path(envs.PRIMUS_TURBO_CACHE).expanduser() / "autotune"
    return Path(value).expanduser()


def tuned_this_run(record: dict) -> bool:
    """Whether a record was tuned after this process started, to the second of its ``tuned_at``."""
    try:
        tuned = datetime.strptime(record["tuned_at"], TUNED_AT).replace(tzinfo=timezone.utc)
    except (KeyError, TypeError, ValueError):
        return False
    return tuned.timestamp() >= int(_STARTED)


@functools.lru_cache(maxsize=None)
def turbo_commit() -> str:
    """The full commit SHA of the Primus-Turbo that runs: git's HEAD when the package is the
    ``primus_turbo`` directory of a git checkout (whatever the current directory is), else the commit
    the build recorded, else ``"unknown"``."""
    import primus_turbo

    package = Path(primus_turbo.__file__).resolve().parent

    def git(*args):
        run = subprocess.run(
            ["git", *args], cwd=package, capture_output=True, text=True, timeout=10, check=True
        )
        return run.stdout.strip()

    try:
        top = Path(git("rev-parse", "--show-toplevel")).resolve()
        if (top / "primus_turbo").resolve() == package:  # not a package installed inside another repository
            commit = git("rev-parse", "HEAD")
            if re.fullmatch(r"[0-9a-f]{40}", commit):
                return commit
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    recorded = getattr(primus_turbo, "__git_commit__", "unknown")
    return recorded if re.fullmatch(r"[0-9a-f]{40}", recorded or "") else "unknown"


@functools.lru_cache(maxsize=None)
def device_profile(device_index: int) -> Tuple[str, Dict[str, Any]]:
    """``(directory name, description)`` of a GPU, the same for every GPU of one model."""
    import torch

    from primus_turbo.common.device import device_arch

    props = torch.cuda.get_device_properties(device_index)
    info = {
        "arch": device_arch(device_index) or "unknown",
        "name": props.name,
        "compute_units": props.multi_processor_count,
        "memory_bytes": props.total_memory,
    }
    return _safe(f"{info['arch']}-{info['compute_units']}cu-{_short_hash(info, 8)}"), info


def _rocm_homes():
    """Where the hipBLASLt headers may be: ``ROCM_HOME`` / ``ROCM_PATH``, the ROCm SDK Python packages,
    ``/opt/rocm``."""
    for name in ("ROCM_HOME", "ROCM_PATH"):
        if os.environ.get(name):  # envs: allow (ROCm's variables)
            yield Path(os.environ[name])  # envs: allow (ROCm's variables)
    for package in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        spec = importlib.util.find_spec(package)
        if spec is not None and spec.origin is not None:
            yield Path(spec.origin).parent
    yield Path("/opt/rocm")


def _hipblaslt_version() -> Optional[str]:
    headers = (home / "include" / "hipblaslt" / "hipblaslt-version.h" for home in _rocm_homes())
    header = next((h for h in headers if h.is_file()), None)
    if header is None:
        return None
    try:
        text = header.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    parts = re.findall(r"#define\s+HIPBLASLT_VERSION_(?:MAJOR|MINOR|PATCH|TWEAK)\s+(\S+)", text)
    return ".".join(parts) or None


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@functools.lru_cache(maxsize=None)
def runtime_profile() -> Tuple[str, Dict[str, Any]]:
    """``(directory name, description)`` of the libraries whose change can change a winner."""
    import torch

    info = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "hipblaslt": _hipblaslt_version(),
        "triton": _package_version("triton") or _package_version("pytorch-triton-rocm"),
        "flydsl": _package_version("flydsl"),
    }
    return _safe(f"hip{info['hip']}-{_short_hash(info, 12)}"), info


@contextlib.contextmanager
def _flock(path: Path, timeout: float):
    """Hold the ``flock`` lock of ``path`` (created if needed). Yields whether it was granted: False
    after ``timeout`` seconds, or on a file system without locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    granted = False
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                granted = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
            except OSError:  # no locks on this file system
                break
        yield granted
    finally:
        if granted:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class TuneStore:
    """The tuning file of one operator (``name``): read a record, hold the lock of a signature while
    it is tuned, and merge a new record into the file."""

    def __init__(self, name: str):
        self.name = name

    def path(self, device_index: int) -> Optional[Path]:
        """The file for a device of this process, or None when the files are turned off."""
        root = cache_root()
        if root is None:
            return None
        device, _ = device_profile(device_index)
        runtime, _ = runtime_profile()
        return root / turbo_commit() / device / runtime / f"{self.name}.json"

    @staticmethod
    def _load(path: Path) -> Tuple[Optional[dict], Optional[str]]:
        """``(content, None)``, ``(None, None)`` for no file, or ``(None, why)`` for one that cannot be read."""
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None, None
        except OSError as e:
            return None, f"cannot be read ({e})"
        try:
            data = json.loads(text)
        except ValueError as e:
            return None, f"is not valid JSON ({e})"
        if not isinstance(data, dict) or not isinstance(data.get("records"), dict):
            return None, "has no records"
        if data.get("schema") != SCHEMA:
            return None, f"is of format {data.get('schema')!r}, this Primus-Turbo reads {SCHEMA}"
        return data, None

    def records(self, path: Path) -> Dict[str, dict]:
        """The records of the file, by signature key; empty for a missing or unreadable file (said once)."""
        data, why = self._load(path)
        if why is not None:
            logger.warning(f"Auto-tune: {path} {why}; its records are not used.", once=True)
        return {} if data is None else data["records"]

    def lookup(self, path: Path, key: str) -> Optional[dict]:
        record = self.records(path).get(key)
        return record if isinstance(record, dict) else None

    @contextlib.contextmanager
    def signature_lock(self, path: Path, key: str):
        """Held while one process tunes ``key``; yields whether the lock was granted."""
        lock = path.parent / ".locks" / f"{self.name}-{hashlib.sha256(key.encode()).hexdigest()[:24]}.lock"
        try:
            with _flock(lock, SIGNATURE_LOCK_TIMEOUT_S) as granted:
                if not granted:
                    logger.warning(
                        f"Auto-tune: the lock {lock} was not granted in {SIGNATURE_LOCK_TIMEOUT_S:.0f} s; "
                        "tuning without it.",
                        once=True,
                    )
                yield granted
        except OSError as e:  # the directory cannot be created: tune without a lock
            logger.warning(f"Auto-tune: cannot use the lock {lock}: {e}", once=True)
            yield False

    def save(self, path: Path, key: str, record: dict, header: dict) -> bool:
        """Merge ``record`` under ``key`` into the file and replace it in one rename. The other
        records are kept as they are. False, with a warning, when it could not be written."""
        try:
            with _flock(path.with_name(f".{path.name}.lock"), FILE_LOCK_TIMEOUT_S):
                data, why = self._load(path)
                if data is None and why is not None and path.exists():
                    newer = re.search(r"format (\d+)", why)
                    if newer and int(newer.group(1)) > SCHEMA:
                        logger.warning(f"Auto-tune: {path} {why}; it is left as it is.", once=True)
                        return False
                    logger.warning(f"Auto-tune: {path} {why}; it is replaced.", once=True)
                data = data or {"records": {}}
                data.update(header, schema=SCHEMA)
                data["records"][key] = record
                fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=1, sort_keys=True)
                        f.write("\n")
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, path)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
                    raise
            return True
        except OSError as e:
            logger.warning(f"Auto-tune: cannot write {path}: {e}", once=True)
            return False
