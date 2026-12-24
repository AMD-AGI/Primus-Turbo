###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Records of a Kernel Cell's measurements: the lines of its ``results.jsonl``.

A record is one JSON object with at least the keys of ``REQUIRED``. A Cell's benchmark and validation
append records with ``append``; they are never typed or edited by hand. ``source`` is a hash of
the Cell's implementation, so a record says which code it measured even when the checkout was not
committed; ``harness`` is a hash of the harness that judged it, and ``build`` names the build that
ran, for a Cell with native code.

``evidence(cell)`` reads the records back: which of the Cell's claims have a passing correctness
record for the source and the harness of today.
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
    RESULTS,
    CellError,
    _yaml,
    harness_modules,
    harness_path,
    load,
    load_component,
)

# kind: one of KINDS            time: UTC, ISO 8601             kernel: the kernel ID
# source: source_hash(cell)     commit: git HEAD or "unknown"   command: what produced the record
# shape: the operator's fields  environment: environment()      result: what the harness returned
# `python -m primus_turbo.kernels check` holds every line of a results.jsonl to these.
KINDS, REQUIRED = RECORD_KINDS, RECORD_KEYS
_ARCH_OF_CAPABILITY = {(9, 4): "gfx942", (9, 5): "gfx950", (12, 5): "gfx1250"}


def _generated(path):
    """Whether hipify wrote ``path`` beside its source (``x_hip.h`` from ``x.h``, ``x.hip`` from ``x.cu``), as a build of
    a source tree does."""
    if path.suffix == ".hip":
        return path.with_suffix(".cu").is_file()
    return path.stem.endswith("_hip") and path.with_name(path.name.replace("_hip.", ".")).is_file()


def _files(directory):
    files = (p for p in Path(directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted(p for p in files if not _generated(p))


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


def harness_hash(cell):
    """sha256 over the harness that judges a Cell (``_harness/<harness>.py`` and the modules beside
    it that it imports, directly or through another): what "correct" and the operands of a call mean. None for a Cell without one.
    """
    names = harness_modules(cell.root, cell.operator, cell.harness)
    if not names:
        return None
    files = {name: harness_path(cell.root, cell.operator, name).read_bytes() for name in names}
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + files[name] + b"\0")
    return digest.hexdigest()


def evidence(cell):
    """``{(layout, precision): state}`` for what a Cell claims, from the ``validate`` records of its
    ``results.jsonl``. Only records of the Cell's current source and current harness count; the
    latest one of each shape does.

    ``pass``    every shape on record passed        ``fail``     one of them did not
    ``stale``   there are records, of other code    ``missing``  there is none"""
    source, harness = source_hash(cell.path, cell.root), harness_hash(cell)
    states = {(layout, p): "missing" for layout in cell.layouts or [None] for p in cell.precisions}
    path, latest = cell.path / RESULTS, {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        record = json.loads(line)
        claim = (record.get("layout"), record.get("precision"))
        if record["kind"] != "validate" or claim not in states:
            continue
        if record["source"] == source and record.get("harness") == harness:
            latest[claim, json.dumps(record["shape"], sort_keys=True)] = record["result"]["status"]
        else:
            states[claim] = "stale"
    for claim in {claim for claim, _ in latest}:
        passed = all(status == "pass" for (c, _), status in latest.items() if c == claim)
        states[claim] = "pass" if passed else "fail"
    return states


def validated(cell):
    """Whether every claim of a Cell has passing correctness evidence for its current source."""
    try:
        return set(evidence(cell).values()) == {"pass"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):  # a damaged file is no evidence
        return False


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
    from primus_turbo.kernels import _build

    cell_dir = Path(cell_dir).resolve()
    cell = load(cell_dir, cell_dir.parents[3])
    record = {
        "kind": kind,
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel": kernel,
        "source": source_hash(cell.path, cell.root),
        "harness": harness_hash(cell),
        "commit": _commit(cell_dir),
        "command": " ".join(sys.argv) if command is None else command,
        "shape": shape,
        "environment": environment,
        "result": result,
        **extra,
    }
    if _build.steps(cell):
        out = _build.built(cell)
        record["build"] = json.loads((out / _build.INFO).read_text(encoding="utf-8")) if out else None
    with open(Path(cell_dir) / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record
