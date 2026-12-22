###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Records of a Kernel Cell's measurements: the lines of its ``results.jsonl``.

A record is one JSON object with at least the keys of ``REQUIRED``. A Cell's benchmark and validation
append records with ``append``; they are never typed or edited by hand. ``source`` is a hash of
the Cell's implementation, so a record says which code it measured even when the checkout was not
committed.
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from primus_turbo.kernels._cell import RECORD_KEYS, RECORD_KINDS

# kind: one of KINDS            time: UTC, ISO 8601             kernel: the kernel ID
# source: source_hash(cell)     commit: git HEAD or "unknown"   command: what produced the record
# shape: the operator's fields  environment: environment()      result: what the harness returned
# `python -m primus_turbo.kernels check` holds every line of a results.jsonl to these.
KINDS, REQUIRED = RECORD_KINDS, RECORD_KEYS
_ARCH_OF_CAPABILITY = {(9, 4): "gfx942", (9, 5): "gfx950", (12, 5): "gfx1250"}


def source_hash(cell_dir):
    """sha256 over ``manifest.yaml`` and every file under ``src/`` of a Cell (paths and contents)."""
    cell_dir, digest = Path(cell_dir), hashlib.sha256()
    files = [cell_dir / "manifest.yaml", *sorted(p for p in (cell_dir / "src").rglob("*") if p.is_file())]
    for path in files:
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(cell_dir).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _commit(cell_dir):
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cell_dir, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment(libraries=()):
    """The GPU and software a measurement ran on; ``libraries`` names more modules to report."""
    import torch

    device = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device))
    versions = {"python": sys.version.split()[0], "torch": torch.__version__, "rocm": torch.version.hip}
    for name in libraries:
        try:
            versions[name] = str(getattr(__import__(name), "__version__", "unknown"))
        except ImportError:
            versions[name] = None
    return {
        "gpu": torch.cuda.get_device_name(device),
        "gpus_visible": torch.cuda.device_count(),
        "arch": _ARCH_OF_CAPABILITY.get(capability, f"capability {capability}"),
        "versions": versions,
    }


def append(cell_dir, kind, kernel, shape, result, environment, command=None, **extra):
    """Append one record to ``<cell_dir>/results.jsonl`` and return it. ``command`` is how to run the
    measurement again; by default the command line of this process."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}, not {kind!r}")
    record = {
        "kind": kind,
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel": kernel,
        "source": source_hash(cell_dir),
        "commit": _commit(cell_dir),
        "command": " ".join(sys.argv) if command is None else command,
        "shape": shape,
        "environment": environment,
        "result": result,
        **extra,
    }
    with open(Path(cell_dir) / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record
