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
ran, for a Cell with native code. Both hashes are of what runs: a comment, a docstring, the wrapping of
a line or the description in a manifest is not in them (``_code``), so editing one keeps the records.

``evidence(cell, arch)`` reads the records back: which of the Cell's claims have passing correctness
records of that architecture for the source and the harness of today, on every shape the harness requires.
"""

import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from primus_turbo.kernels import _code
from primus_turbo.kernels._cell import (
    COMMON,
    COMPONENT,
    MANIFEST,
    RECORD_KEYS,
    RECORD_KINDS,
    RESULTS,
    CellError,
    _yaml,
    form_name,
    form_values,
    forms,
    harness_components,
    harness_constants,
    harness_modules,
    harness_path,
    load,
    load_component,
    not_default,
    unit_files,
)

# kind: one of KINDS            time: UTC, ISO 8601             kernel: the kernel ID
# source: source_hash(cell)     commit: git HEAD or "unknown"   command: what produced the record
# shape: the operator's fields  environment: environment()      result: what the harness returned
# `python -m primus_turbo.kernels check` holds every line of a results.jsonl to these.
KINDS, REQUIRED = RECORD_KINDS, RECORD_KEYS
# The status of a ``validate`` record that says a shape is outside what the Cell takes: nothing ran.
UNSUPPORTED = "unsupported"
# The keys of a manifest that say something about a Cell and change nothing in what it does or claims.
NOT_IN_THE_HASH = ("description", "provenance", "parent", "owner", "status", "tests", "benchmarks")
_ARCH_OF_CAPABILITY = {(9, 4): "gfx942", (9, 5): "gfx950", (12, 5): "gfx1250"}


def _generated(path):
    """Whether hipify wrote ``path`` beside its source (``x_hip.h`` from ``x.h``, ``x.hip`` from ``x.cu``), as a build of
    a source tree does."""
    if path.suffix == ".hip":
        return path.with_suffix(".cu").is_file()
    return path.stem.endswith("_hip") and path.with_name(path.name.replace("_hip.", ".")).is_file()


def _files(directory):
    """The files under a directory that are code or data: no license, README, or file that a build wrote."""
    files = (p for p in Path(directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted(p for p in files if not _generated(p) and not _code.is_prose(p))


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


def _manifest_code(path):
    """What a manifest says that a measurement depends on, as canonical JSON; its bytes if it cannot be read."""
    try:
        manifest = _yaml(path)
        kept = {k: v for k, v in manifest.items() if k not in NOT_IN_THE_HASH}
        if isinstance(kept.get("contract"), str):
            kept["contract"] = " ".join(kept["contract"].split())
        return json.dumps(kept, sort_keys=True, default=str).encode()
    except (CellError, AttributeError, TypeError):
        return Path(path).read_bytes()


def _component_files(component, root):
    """``(headers and modules, compile units)`` of a component. The units (``sources`` in its manifest) are
    built into the package's own library; a Cell gets one only when it names it."""
    directory = root / COMMON / component
    try:
        named = unit_files(directory, load_component(component, root).get("sources") or [])
    except CellError:
        named = []
    files = [p for p in _files(directory) if p != directory / COMPONENT]
    return [p for p in files if p not in named], [p for p in files if p in named]


def _names(text, unit):
    """Whether ``text`` (of a build command, a script, a source) names the compile unit ``unit``, or a
    pattern it may be one of."""
    if unit.name.encode() in text:
        return True
    globs = re.findall(rb"[^\s\"'/\0]*[*?\[][^\s\"'/\0]*", text)
    return any(fnmatch.fnmatchcase(unit.name, g.decode("utf-8", "replace")) for g in globs if b"." in g)


def source_hash(cell_dir, root=None):
    """sha256 over the code a Cell's measurements depend on: what its ``manifest.yaml`` declares, every
    file under its ``src/``, and the files of the common components it uses, directly or through another
    component. Changing a component therefore changes the hash of every Cell that uses it, unless the change
    is in text (``_code``) or in a compile unit that this Cell does not build. ``root`` is the package
    directory that holds ``kernels/`` and ``common/``; by default the one this Cell is in."""
    cell_dir = Path(cell_dir)
    root = Path(root) if root is not None else cell_dir.resolve().parents[3]
    parts = {MANIFEST: _manifest_code(cell_dir / MANIFEST)}
    parts.update((p.relative_to(cell_dir).as_posix(), _code.code(p)) for p in _files(cell_dir / "src"))
    units = {}

    def name(path):
        return f"{COMMON}/{path.relative_to(root / COMMON).as_posix()}"

    for component in _components(cell_dir, root):
        files, compiled = _component_files(component, root)
        parts.update((name(p), _code.code(p)) for p in files)
        units.update((p, _code.code(p)) for p in compiled)
    # a unit may name another one
    new = list(parts.values())
    while new:
        text = b"\0".join(new)
        named = [p for p in units if _names(text, p)]
        new = [units[p] for p in named]
        parts.update((name(p), units.pop(p)) for p in named)
    digest = hashlib.sha256()
    for part in sorted(parts):
        digest.update(part.encode() + b"\0" + hashlib.sha256(parts[part]).digest())
    return digest.hexdigest()


def harness_hash(cell):
    """sha256 over the harness that judges a Cell (``_harness/<harness>.py``, the modules beside it and the components
    that it imports, directly or through another): what "correct" and the operands of a call mean. None for a Cell
    without one."""
    names = harness_modules(cell.root, cell.operator, cell.harness)
    if not names:
        return None
    files = {name: harness_path(cell.root, cell.operator, name) for name in names}
    for component in harness_components(cell.root, cell.operator, cell.harness):
        shared, _ = _component_files(component, cell.root)
        files.update((f"{COMMON}/{p.relative_to(cell.root / COMMON).as_posix()}", p) for p in shared)
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + hashlib.sha256(_code.code(files[name])).digest())
    return digest.hexdigest()


def evidence(cell, arch=None):
    """``{claim: state}`` for what a Cell claims on an architecture (default: its only one), from the ``validate``
    records of its ``results.jsonl``. A claim is ``(layout, precision)``, and ``(layout, precision, form)`` for each form
    of a call other than the default one (``form_name``): what is on record for one says nothing about another. Only
    records of that architecture, of the Cell's current source and of its current harness count; the latest one of each
    shape does.

    ``pass``     every shape on record passed, and with them all that the harness requires (``REQUIRED``, for a form
                 beside the first ``REQUIRED_FORMS``), except the ones on record as not supported by the Cell
    ``fail``     one of them did not pass
    ``partial``  a required shape is not on record
    ``stale``    there are records, of other code        ``missing``  there is none"""
    if arch is None:
        if len(cell.archs) != 1:
            raise ValueError(f"{cell.kernel_id} is for {cell.archs}: evidence is of one architecture")
        arch = cell.archs[0]
    source, harness = source_hash(cell.path, cell.root), harness_hash(cell)
    constants = harness_constants(cell.root, cell.operator, cell.harness)[0] or {}
    names = form_names(cell)
    required = {
        name: constants.get("REQUIRED_FORMS" if i else "REQUIRED", ()) for i, name in enumerate(names)
    }
    states = {
        _claim(layout, p, form): "missing"
        for layout in cell.layouts or [None]
        for p in cell.precisions
        for form in names
    }
    path, latest = cell.path / RESULTS, {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        record = json.loads(line)
        claim = _claim(record.get("layout"), record.get("precision"), record.get("form"))
        if record["kind"] != "validate" or claim not in states or record["environment"].get("arch") != arch:
            continue
        if record["source"] == source and record.get("harness") == harness:
            latest.setdefault(claim, {})[_shape_key(record["shape"])] = record["result"]["status"]
        else:
            states[claim] = "stale"
    for claim, of_shape in latest.items():
        results = set(of_shape.values()) - {UNSUPPORTED}
        lacking = [s for s in required[claim[2] if len(claim) > 2 else ""] if _shape_key(s) not in of_shape]
        states[claim] = "fail" if results - {"pass"} else "partial" if lacking or not results else "pass"
    return states


def _shape_key(shape):
    return json.dumps(shape, sort_keys=True)


def _claim(layout, precision, form):
    return (layout, precision, form) if form else (layout, precision)


def form_names(cell):
    """The names of the forms a Cell claims (``""``: the default one), the one its benchmark times first."""
    known = form_values(cell)
    return [form_name(not_default(form, known)) for form in forms(cell)]


def validated(cell, claim=None, arch=None):
    """Whether a claim of a Cell, or without one every claim, has passing correctness evidence for its current
    source on an architecture, or without one on each of the Cell's."""
    try:
        for one in [arch] if arch else cell.archs:
            states = evidence(cell, one)
            if (states.get(claim) != "pass") if claim is not None else (set(states.values()) != {"pass"}):
                return False
        return True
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
