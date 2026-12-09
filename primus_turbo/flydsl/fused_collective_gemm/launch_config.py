###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Launch knobs of the fused collective GEMMs from a file.

``PRIMUS_TURBO_FUSED_GEMM_CONFIG`` names a JSON file every rank reads once, at its first fused
launch. Its rules override the shape heuristics of the kernels for the launches they match::

    {
      "rules": [
        {"kernel": "gemm_a2a", "match": {"num_ranks": 8, "wgrad": false}, "set": {"num_pull_cu": 24}},
        {"kernel": "gemm_a2a", "match": {"num_ranks": 8, "M": 4096, "K": [4096, 8192], "wgrad": false},
         "set": {"BM": 256}},
        {"kernel": "ag_gemm", "match": {"T": {"min": 4096}, "Cq": 1536}, "set": {"BM": 128, "num_push": 32}}
      ]
    }

``kernel`` is one of ``KNOBS``; ``set`` holds knobs of that kernel (``KNOBS[kernel]``). ``match`` holds
shape fields of that kernel (``SHAPE[kernel]``): a value, a list of values, or ``{"min": a, "max": b}``
(either bound may be left out); a field left out matches everything. Every matching rule applies, in
file order, a later one over an earlier one. A knob a call site is given in code (the ``*_tuning``
arguments of the Ulysses ops) wins over the file, and the file over the heuristics.

The ranks of a group launch one kernel together and have to agree on its layout: they must all read
the same file. Nothing checks that; a group whose ranks read different rules can hang.

Shape fields:

* ``gemm_a2a`` / ``a2a_gemm``: ``num_ranks``, ``M`` (rows per rank), ``N`` (GEMM output columns),
  ``K`` (GEMM input columns), ``wgrad`` (the weight gradient runs in the launch).
* ``ag_gemm`` / ``gemm_rs``: ``num_ranks``, ``T`` (rows per rank), ``Cq`` / ``Ckv`` (latent widths),
  ``heads`` (per rank); ``gemm_rs`` also ``wgrad``.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger

__all__ = ["KNOBS", "SHAPE", "launch_overrides", "reload"]

KNOBS = {
    "gemm_a2a": ("BM", "num_lead", "num_pull_cu", "num_tail_pull", "wgrad_at"),
    "a2a_gemm": ("BM", "num_push", "push_split", "wgrad_at"),
    "ag_gemm": ("BM", "num_push"),
    "gemm_rs": ("BM", "RB", "num_lead", "num_red_cu", "num_tail_red"),
}
_A2A_SHAPE = ("num_ranks", "M", "N", "K", "wgrad")
SHAPE = {
    "gemm_a2a": _A2A_SHAPE,
    "a2a_gemm": _A2A_SHAPE,
    "ag_gemm": ("num_ranks", "T", "Cq", "Ckv", "heads"),
    "gemm_rs": ("num_ranks", "T", "Cq", "Ckv", "heads", "wgrad"),
}

_UNLOADED = object()
_rules: Any = _UNLOADED
_resolved: Dict[Tuple, Dict[str, int]] = {}


def _fail(path, i, msg):
    raise ValueError(f"PRIMUS_TURBO_FUSED_GEMM_CONFIG={path}: rule {i}: {msg}")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _check_match_value(path, i, field, v):
    scalar = (lambda x: isinstance(x, bool)) if field == "wgrad" else _is_int
    if scalar(v):
        return
    if field != "wgrad":
        if isinstance(v, list) and v and all(_is_int(x) for x in v):
            return
        if isinstance(v, dict) and v and set(v) <= {"min", "max"} and all(_is_int(x) for x in v.values()):
            return
    _fail(path, i, f"match[{field!r}] = {v!r} is not a value, a list of values or a min/max range")


def _parse(path: str) -> List[Tuple[str, Dict[str, Any], Dict[str, int]]]:
    with open(path) as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or not isinstance(doc.get("rules"), list) or set(doc) != {"rules"}:
        raise ValueError(f'PRIMUS_TURBO_FUSED_GEMM_CONFIG={path}: expected {{"rules": [...]}}')
    rules = []
    for i, rule in enumerate(doc["rules"]):
        if not isinstance(rule, dict) or not {"kernel", "set"} <= set(rule) <= {"kernel", "match", "set"}:
            _fail(path, i, 'expected {"kernel": ..., "match": {...}, "set": {...}}')
        kernel, match, knobs = rule["kernel"], rule.get("match", {}), rule["set"]
        if kernel not in KNOBS:
            _fail(path, i, f"unknown kernel {kernel!r}, expected one of {sorted(KNOBS)}")
        if not isinstance(match, dict) or not isinstance(knobs, dict) or not knobs:
            _fail(path, i, '"match" must be an object and "set" a non-empty object')
        for field, v in match.items():
            if field not in SHAPE[kernel]:
                _fail(path, i, f"{kernel} has no shape field {field!r}, expected one of {SHAPE[kernel]}")
            _check_match_value(path, i, field, v)
        for knob, v in knobs.items():
            if knob not in KNOBS[kernel]:
                _fail(path, i, f"{kernel} has no knob {knob!r}, expected one of {KNOBS[kernel]}")
            if not _is_int(v) or v < 0:
                _fail(path, i, f"set[{knob!r}] = {v!r} is not a non-negative integer")
        rules.append((kernel, match, knobs))
    return rules


def _load():
    global _rules
    path: Optional[str] = envs.PRIMUS_TURBO_FUSED_GEMM_CONFIG
    _rules = _parse(path) if path else []
    if path:
        logger.info(f"[fused-gemm-config] {len(_rules)} rule(s) from {path}", once=True)
    return _rules


def reload() -> None:
    """Forget the file and what it resolved to; the next launch reads the variable and the file again."""
    global _rules
    _rules = _UNLOADED
    _resolved.clear()


def _matches(want, have) -> bool:
    if isinstance(want, list):
        return have in want
    if isinstance(want, dict):
        return want.get("min", have) <= have <= want.get("max", have)
    return have == want


def launch_overrides(kernel: str, **shape) -> Dict[str, int]:
    """The knobs the file sets for this launch of ``kernel`` (empty without a file or a matching rule).
    ``shape`` gives every field of ``SHAPE[kernel]``."""
    rules = _load() if _rules is _UNLOADED else _rules
    if not rules:
        return {}
    assert set(shape) == set(SHAPE[kernel]), f"{kernel}: shape fields {sorted(shape)} != {SHAPE[kernel]}"
    key = (kernel,) + tuple(shape[f] for f in SHAPE[kernel])
    out = _resolved.get(key)
    if out is None:
        out = {}
        for rule_kernel, match, knobs in rules:
            if rule_kernel == kernel and all(_matches(v, shape[f]) for f, v in match.items()):
                out.update(knobs)
        _resolved[key] = out
        if out:
            logger.info(f"[fused-gemm-config] {kernel} {shape}: {out}")
    return dict(out)
