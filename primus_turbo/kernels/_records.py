###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Records of a Kernel Cell's measurements: the lines of its ``results.jsonl``.

A record is one JSON object with at least the keys of ``REQUIRED``. A Cell's benchmark and validation
append records with ``append``; they are never typed or edited by hand. ``commit`` is the git HEAD of the
checkout the record was made in: to see the code it measured, check out that commit. ``build`` names the
build that ran, for a Cell with native code.

``evidence(cell, arch)`` reads the records back: which of the Cell's claims have passing correctness
records of that architecture, on every shape the harness requires. The latest record of each shape counts,
whatever its commit; ``commits(cell, arch)`` says which commits those records are of.
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from primus_turbo.kernels._cell import (
    RECORD_KEYS,
    RECORD_KINDS,
    RESULTS,
    contract_constants,
    form_name,
    form_values,
    forms,
    load,
    not_default,
    root_of,
)

# kind: one of KINDS            time: UTC, ISO 8601             kernel: the kernel ID
# commit: git HEAD or "unknown" command: what produced the record
# shape: the operator's fields  environment: environment()      result: what the harness returned
# `python -m primus_turbo.kernels check` holds every line of a results.jsonl to these.
KINDS, REQUIRED = RECORD_KINDS, RECORD_KEYS
# The status of a ``validate`` record that says a shape is outside what the Cell takes: nothing ran.
UNSUPPORTED = "unsupported"
_ARCH_OF_CAPABILITY = {(9, 4): "gfx942", (9, 5): "gfx950", (12, 5): "gfx1250"}


def _latest(cell, arch, claims):
    """``{claim: {shape: record}}``: the latest ``validate`` record of each shape of each of ``claims`` on ``arch``."""
    path, latest = cell.path / RESULTS, {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        record = json.loads(line)
        claim = _claim(record.get("layout"), record.get("precision"), record.get("form"))
        if record["kind"] == "validate" and claim in claims and record["environment"].get("arch") == arch:
            latest.setdefault(claim, {})[_shape_key(record["shape"])] = record
    return latest


def _arch(cell, arch):
    if arch is None:
        if len(cell.archs) != 1:
            raise ValueError(f"{cell.kernel_id} is for {cell.archs}: evidence is of one architecture")
        arch = cell.archs[0]
    return arch


def _claims(cell):
    return [
        _claim(layout, p, form)
        for layout in cell.layouts or [None]
        for p in cell.precisions
        for form in form_names(cell)
    ]


def evidence(cell, arch=None):
    """``{claim: state}`` for what a Cell claims on an architecture (default: its only one), from the ``validate``
    records of its ``results.jsonl``. A claim is ``(layout, precision)``, and ``(layout, precision, form)`` for each form
    of a call other than the default one (``form_name``): what is on record for one says nothing about another. Only
    records of that architecture count; the latest one of each shape does.

    ``pass``     every shape on record passed, and with them all that the harness requires (``REQUIRED``, for a form
                 beside the first ``REQUIRED_FORMS``), except the ones on record as not supported by the Cell
    ``fail``     one of them did not pass
    ``partial``  a required shape is not on record       ``missing``  there is none"""
    arch = _arch(cell, arch)
    constants = contract_constants(cell.root, cell.operator, cell.harness)[0] or {}
    names = form_names(cell)
    required = {
        name: constants.get("REQUIRED_FORMS" if i else "REQUIRED", ()) for i, name in enumerate(names)
    }
    states = dict.fromkeys(_claims(cell), "missing")
    for claim, of_shape in _latest(cell, arch, states).items():
        results = {r["result"]["status"] for r in of_shape.values()} - {UNSUPPORTED}
        lacking = [s for s in required[claim[2] if len(claim) > 2 else ""] if _shape_key(s) not in of_shape]
        states[claim] = "fail" if results - {"pass"} else "partial" if lacking or not results else "pass"
    return states


def commits(cell, arch=None):
    """The commits of the records ``evidence`` counts, sorted."""
    latest = _latest(cell, _arch(cell, arch), set(_claims(cell)))
    return sorted({r["commit"] for of_shape in latest.values() for r in of_shape.values()})


def _shape_key(shape):
    return json.dumps(shape, sort_keys=True)


def _claim(layout, precision, form):
    return (layout, precision, form) if form else (layout, precision)


def form_names(cell):
    """The names of the forms a Cell claims (``""``: the default one), the one its benchmark times first."""
    known = form_values(cell)
    return [form_name(not_default(form, known)) for form in forms(cell)]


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
    cell = load(cell_dir, root_of(cell_dir))
    record = {
        "kind": kind,
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel": kernel,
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
