###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 kernels and the H16 packers do not depend on the Flux environment through their imports (host).

Several modules under ``primus_turbo/flydsl`` are selectors: they import ``primus_turbo.common.flux``, read the
``FLUX_*`` variables once and re-export either a Flux fork or the stock module. A kernel that imports a helper through
a selector gets different code depending on the environment of the process, which is the dependence the H16 packers
lost when their switches became arguments. The A6W4 GEMM, the A6W4 quantisers and the H16 packers import the
implementation modules directly (``gemm_helper_stock``, ``mxfp4_h16_quant_kernel``); the Flux fork and the stock module
are identical for every name they take (checked by comparing the syntax trees when the imports were redirected).

Not covered: the backward GEMMs of the A6W4 route are the stock MXFP4 GEMM (``gemm_fp4_impl_stock``), whose own helper
imports go through the ``gemm_helper`` and ``gemm_epilogue_helper`` selectors as they do for every MXFP4 GEMM caller on
this branch. Comparing the syntax trees of the names that kernel imports, the Flux fork and the stock helper agree on all
but ``_next_sr_seed`` (stochastic-rounding epilogues) and ``StoreCPerTensor`` (SwiGLU epilogues), which the plain NT GEMM
does not use.

Two checks. A static one: from the kernel modules, following the module-level imports, ``primus_turbo.common.flux`` is
never reached, and the function-level imports that reach a selector are exactly the packed-scale path of the packers,
which the A6W4 route does not call (it passes ``preshuffled=False``). A dynamic one, in fresh interpreters with and
without the Flux environment of Primus' native recipe: the helpers the kernels use come from the same modules.
"""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import primus_turbo

ROOT = Path(primus_turbo.__file__).resolve().parent.parent

#: The kernel modules the A6W4 route runs.
ENTRY_MODULES = (
    "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned",
    "primus_turbo.flydsl.quantization.a6w4_quant",
    "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel",
    "primus_turbo.flydsl.utils.gemm_epilogue_helper_main",
)
FLUX = "primus_turbo.common.flux"
#: (importing module, imported selector) pairs allowed at function level: the packed-scale path of the packers
#: (``warm_packed_scale_api`` and ``_emit_b_scale_repack``), reached only through ``flydsl_quant_mxfp4_h16_dual_bias_packed``;
#: and the fp8 epilogues of the shared epilogue helper, which no A6W4 launch builds.
ALLOWED_FUNCTION_LEVEL = {
    ("primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel", "primus_turbo.flydsl.gemm.gemm_mxfp4_kernel"),
    (
        "primus_turbo.flydsl.utils.gemm_epilogue_helper_main",
        "primus_turbo.flydsl.quantization.mxfp8_quant_flydsl",
    ),
}


def _path_of(mod: str):
    base = ROOT / mod.replace(".", "/")
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.exists():
            return p
    return None


def _edges(mod: str):
    """The ``primus_turbo`` modules ``mod`` imports: a list of ``(target, inside_a_function)``."""
    p = _path_of(mod)
    if p is None:
        return []
    tree = ast.parse(p.read_text())
    pkg = mod if p.name == "__init__.py" else mod.rsplit(".", 1)[0]
    out = []

    def visit(node, in_fn):
        for ch in ast.iter_child_nodes(node):
            fn = in_fn or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(ch, ast.Import):
                out.extend((a.name, in_fn) for a in ch.names if a.name.startswith("primus_turbo"))
            elif isinstance(ch, ast.ImportFrom):
                if ch.level:
                    parts = pkg.split(".")
                    parts = parts[: len(parts) - (ch.level - 1)]
                    m = ".".join(parts + ([ch.module] if ch.module else []))
                else:
                    m = ch.module or ""
                if m.startswith("primus_turbo"):
                    out.append((m, in_fn))
                    out.extend((f"{m}.{a.name}", in_fn) for a in ch.names if _path_of(f"{m}.{a.name}"))
            visit(ch, fn)

    visit(tree, False)
    return out


def _closure(entries, function_level: bool):
    """Module -> (parent, via_function) for everything ``entries`` import, transitively."""
    seen, todo = {}, [(e, None) for e in entries]
    while todo:
        mod, via = todo.pop()
        if mod in seen:
            continue
        seen[mod] = via
        for target, in_fn in _edges(mod):
            if target not in seen and (function_level or not in_fn):
                todo.append((target, (mod, in_fn)))
    return seen


def _selectors(modules):
    return {m for m in modules if any(t == FLUX for t, _ in _edges(m))}


def test_module_level_imports_never_reach_the_flux_environment_module():
    seen = _closure(ENTRY_MODULES, function_level=False)
    assert FLUX not in seen, f"{FLUX} is imported by {seen[FLUX]}"
    assert not _selectors(seen), (
        f"selector modules in the module-level import closure: {sorted(_selectors(seen))}"
    )


def test_function_level_imports_reach_only_the_known_selector_edges():
    selectors = _selectors(_closure(ENTRY_MODULES, function_level=True))
    edges = {
        (mod, target)
        for mod in _closure(ENTRY_MODULES, function_level=False)
        for target, in_fn in _edges(mod)
        if in_fn and target in selectors
    }
    new = sorted(edges - ALLOWED_FUNCTION_LEVEL)
    assert not new, f"new function-level import of a selector: {new}"
    assert edges, (
        "the walker found none of the known function-level edges: it is not looking at function bodies"
    )


def test_the_checker_sees_a_selector_import():
    """Control: the walker does find the dependence on the old import (the selector ``gemm_helper``)."""
    assert FLUX in _closure(["primus_turbo.flydsl.utils.gemm_helper"], function_level=False)
    assert "primus_turbo.flydsl.utils.gemm_helper" in _selectors({"primus_turbo.flydsl.utils.gemm_helper"})


# ── dynamic: the same helpers with and without the Flux environment ───────────────────────────────────────────

NATIVE_ENV = {
    "FLUX_FP4_PASSES": "dgrad,wgrad",
    "FLUX_FP4_DISPATCH": "fusion",
    "FLUX_FP8_FUSE_BIAS_EPILOGUE": "1",
    "PRIMUS_MXFP4_BIAS_FOLD": "1",
    "FLUX_MXFP4_TURBO_PACKED": "1",
    "PRIMUS_TURBO_DGATE_ACC_ATOMIC": "0",
    "FLUX_GATE_STRIDED": "1",
}
_FLUX_VARS = set(NATIVE_ENV) | {
    "FLUX_L3_AMAX_MODE",
    "FLUX_FP4_H16_STOCK",
    "FLUX_MXFP4_P3_GEMM",
    "FLUX_FP4_FPROP_CAST",
}
_PRELUDE = textwrap.dedent(
    """
    import json, sys, types
    import torch
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda d=0: types.SimpleNamespace(
            major=9, minor=5, multi_processor_count=256, name="gfx950-shim")
    """
)
_BODY = textwrap.dedent(
    """
    import primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned as k
    import primus_turbo.flydsl.quantization.a6w4_quant as q
    import primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel as h
    import primus_turbo.flydsl.utils.gemm_epilogue_helper_main as e
    where = {
        "kernel.block_mn": k.block_mn, "kernel.run_compiled": k.run_compiled, "kernel.xcd_remap_pid": k.xcd_remap_pid,
        "h16.xcd_remap_pid": h.xcd_remap_pid, "h16.xcd_remap_pid_blocked": h.xcd_remap_pid_blocked,
        "epilogue.cvt": e._cvt_microblock_to_fp4, "epilogue.rht16": e._rht16_pair, "epilogue.sr_hash": e._sr_hash,
        "kernel.dg_kk_is_h16": k._DG_KK is h._DG_KK,
    }
    print(json.dumps({n: (f if isinstance(f, bool) else f.__module__) for n, f in where.items()}))
    """
)


def _run(env_extra):
    env = {k: v for k, v in os.environ.items() if k not in _FLUX_VARS}
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + _BODY], env=env, capture_output=True, text=True, timeout=600
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(importlib.util.find_spec("flydsl") is None, reason="FlyDSL is not installed")
def test_helpers_come_from_the_same_modules_with_and_without_the_flux_environment():
    plain, native = _run({}), _run(NATIVE_ENV)
    assert plain == native, {k: (plain[k], native[k]) for k in plain if plain[k] != native[k]}
    assert plain["kernel.block_mn"] == "primus_turbo.flydsl.utils.gemm_helper_stock"
    # run_compiled lives in launch_cache; gemm_helper_stock re-exports it
    assert plain["kernel.run_compiled"] == "primus_turbo.flydsl.utils.launch_cache"
    assert plain["h16.xcd_remap_pid_blocked"] == "primus_turbo.flydsl.utils.gemm_helper_stock"
    assert plain["epilogue.cvt"] == "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel"
    assert plain["kernel.dg_kk_is_h16"] is True
