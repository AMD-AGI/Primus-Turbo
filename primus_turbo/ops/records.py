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

from primus_turbo.kernels._cell import (
    COMMON,
    MANIFEST,
    RECORD_KEYS,
    RECORD_KINDS,
    CellError,
    _yaml,
    load_component,
)

# kind: one of KINDS            time: UTC, ISO 8601             kernel: the kernel ID
# source: source_hash(cell)     commit: git HEAD or "unknown"   command: what produced the record
# shape: the operator's fields  environment: environment()      result: what the harness returned
# `python -m primus_turbo.kernels check` holds every line of a results.jsonl to these.
KINDS, REQUIRED = RECORD_KINDS, RECORD_KEYS
_ARCH_OF_CAPABILITY = {(9, 4): "gfx942", (9, 5): "gfx950", (12, 5): "gfx1250"}


def _files(directory):
    return sorted(p for p in Path(directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def _components(cell_dir, root):
    """The components a Cell uses, directly or through another component, sorted."""
    try:
        todo = list(_yaml(Path(cell_dir) / MANIFEST).get("common_deps") or [])
    except (CellError, AttributeError):
        return []
    seen = set()
    while todo:
        path = todo.pop()
        if isinstance(path, str) and path not in seen:
            seen.add(path)
            try:
                todo += load_component(path, root).get("common_deps") or []
            except CellError:
                pass  # `python -m primus_turbo.kernels check` reports it; the hash covers what exists
    return sorted(seen)


def source_hash(cell_dir, root=None):
    """sha256 over the code a Cell's measurements depend on (paths and contents): its
    ``manifest.yaml``, every file under its ``src/``, and every file of the common components it
    uses, directly or through another component. Changing a component therefore changes the hash of
    every Cell that uses it. ``legacy_deps`` are not covered. ``root`` is the package directory that
    holds ``kernels/`` and ``common/``; by default the one this Cell is in."""
    cell_dir, digest = Path(cell_dir), hashlib.sha256()
    for path in [cell_dir / MANIFEST, *_files(cell_dir / "src")]:
        digest.update(path.relative_to(cell_dir).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    root = Path(root) if root is not None else cell_dir.resolve().parents[3]
    for component in _components(cell_dir, root):
        for path in _files(root / COMMON / component):
            name = f"{COMMON}/{path.relative_to(root / COMMON).as_posix()}"
            digest.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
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
