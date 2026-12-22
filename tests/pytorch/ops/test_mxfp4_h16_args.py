###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The H16 packers take their five switches as arguments; the legacy selector still reads the environment (host).

``mxfp4_h16_quant_kernel`` (once ``mxfp4_quant_kernel_flux``) read five variables when it was imported:
``PRIMUS_MXFP4_BIAS_FOLD``, ``FLUX_MXFP4_TURBO_PACKED``, ``PRIMUS_TURBO_DGATE_ACC_ATOMIC``, ``FLUX_GATE_STRIDED`` and
``FLUX_L3_AMAX_MODE``. They are arguments now (``bias_fold``, ``turbo_packed``, ``dgate_atomic``, ``strided_gate``,
``amax_mode``) with the defaults of the unset variables, and the plan and launch caches key on them. The selector
``mxfp4_quant_kernel`` and the old module name ``mxfp4_quant_kernel_flux`` bind the variables as the defaults of those
arguments (``mxfp4_h16_legacy_env``), so a caller that passes none of them, Primus' native MXFP4 linear, behaves as
before. These tests run without a GPU: the source and signatures, the argument defaults, the cache keys, the legacy
binding with the packers stubbed, and the names Primus imports, in fresh interpreters for the import-time environment.
"""

import ast
import inspect
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.quantization import mxfp4_h16_legacy_env as legacy
from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

#: The variables the legacy selection reads, and the ones that choose it.
SWITCH_ENV = (
    "PRIMUS_MXFP4_BIAS_FOLD",
    "FLUX_MXFP4_TURBO_PACKED",
    "PRIMUS_TURBO_DGATE_ACC_ATOMIC",
    "FLUX_GATE_STRIDED",
    "FLUX_L3_AMAX_MODE",
)
#: What Primus' native Flux recipe exports (examples/mlperf/flux1/config_common.sh at 4b0fe7d46): the three non-default
#: switches, and FLUX_FP4_PASSES, which makes the selector load the H16 packers.
NATIVE_ENV = {
    "FLUX_FP4_PASSES": "dgrad,wgrad",
    "FLUX_FP4_DISPATCH": "fusion",
    "FLUX_FP8_FUSE_BIAS_EPILOGUE": "1",
    "PRIMUS_MXFP4_BIAS_FOLD": "1",
    "FLUX_MXFP4_TURBO_PACKED": "1",
    "PRIMUS_TURBO_DGATE_ACC_ATOMIC": "0",
    "FLUX_GATE_STRIDED": "1",
}

#: Every name Primus' native MXFP4 linear imports from the selector (primus/backends/diffusion/models/quantization/
#: mxfp4_linear_dual.py at 4b0fe7d46), plus the module value it reads off it.
NATIVE_SELECTOR_NAMES = (
    "_turbo_packed_layout_agrees",
    "warm_packed_scale_api",
    "flydsl_quant_mxfp4_h16",
    "flydsl_quant_mxfp4_h16_dual",
    "flydsl_quant_mxfp4_h16_dual_bias",
    "flydsl_quant_mxfp4_h16_dual_bias_legs",
    "flydsl_quant_mxfp4_h16_dual_bias_legs_dgelu",
    "flydsl_quant_mxfp4_h16_dual_bias_packed",
    "dual_bias_packed_eligible",
    "flydsl_quant_mxfp4_h16_dual_bias_dgelu",
    "flydsl_quant_mxfp4_h16_dual_bias_gate",
    "flydsl_quant_mxfp4_h16_col",
    "flydsl_quant_fp8_mxfp4_dual",
    "flydsl_quant_fp8_mxfp4_dual_delayed",
    "flydsl_quant_fp8_mxfp4_dual_legs_delayed",
    "flydsl_quant_a6w4_act_dual",
    "flydsl_quant_a6w4_act_dual_lnmod",
    "flydsl_quant_a6w4_act_dual_legs",
    "flydsl_quant_a6w4_act_dual_legs_merged",
    "a6w4_act_dual_legs_eligible",
    "fp8_dual_legs_eligible",
    "fp8_dual_eligible",
    "GATE_ROW_STRIDE_OK",
)

# A subprocess starts without a GPU on a host: pretend one gfx950 device, as the host test runner does.
_PRELUDE = textwrap.dedent(
    """
    import json, os, sys, types
    import torch
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda d=0: types.SimpleNamespace(
            major=9, minor=5, multi_processor_count=256, name="gfx950-shim")
    """
)


def _run(body: str, env_extra=None) -> dict:
    """Run ``body`` in a fresh interpreter, with none of the variables above but ``env_extra``, whose last line prints a
    JSON object; return it."""
    drop = set(SWITCH_ENV) | set(NATIVE_ENV) | {"FLUX_FP4_H16_STOCK", "FLUX_MXFP4_P3_GEMM"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ── the packer module reads no environment variable ──────────────────────────────────────────────────────────


def test_packer_module_source_has_no_environment_access():
    """No ``os`` / ``environ`` / ``getenv`` / ``envs`` anywhere in the packer module: its switches are arguments."""
    tree = ast.parse(inspect.getsource(h16))
    offences = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            offences.append(f"line {node.lineno}: .{node.attr}")
        if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
            offences.append(f"line {node.lineno}: {node.id}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(n.endswith(("common.envs", "common.flux")) or n in ("envs", "os") for n in names):
                offences.append(f"line {node.lineno}: import of the environment helpers")
    assert not offences, offences


def test_h16_switches_are_arguments_with_the_old_defaults():
    defaults = {
        (h16.bias_fold_mode, "bias_fold"): True,
        (h16.dual_bias_packed_eligible, "bias_fold"): True,
        (h16.flydsl_quant_mxfp4_h16_dual_bias, "bias_fold"): True,
        (h16.flydsl_quant_mxfp4_h16_dual_bias_legs, "bias_fold"): True,
        (h16.flydsl_quant_mxfp4_h16_dual_bias_packed, "bias_fold"): True,
        (h16.warm_packed_scale_api, "turbo_packed"): False,
        (h16.flydsl_quant_mxfp4_h16_dual_bias_gate, "bias_fold"): True,
        (h16.flydsl_quant_mxfp4_h16_dual_bias_gate, "dgate_atomic"): True,
        (h16.flydsl_quant_mxfp4_h16_dual_bias_gate, "strided_gate"): False,
        (h16.flydsl_quant_fp8_mxfp4_dual_delayed, "amax_mode"): "wave",
        (h16.flydsl_quant_fp8_mxfp4_dual_legs_delayed, "amax_mode"): "wave",
    }
    for (fn, arg), want in defaults.items():
        got = inspect.signature(fn).parameters[arg].default
        assert got == want, f"{fn.__name__}({arg}=...) defaults to {got!r}, want {want!r}"
    for name in ("GATE_ROW_STRIDE_OK", "_TURBO_PACKED", "_DGATE_ACC_ATOMIC", "_l3_amax_mode"):
        assert not hasattr(h16, name), f"{name} was an environment-derived module value"


def test_h16_switches_ignore_the_environment(monkeypatch):
    for name in SWITCH_ENV:
        monkeypatch.setenv(name, "thread" if name == "FLUX_L3_AMAX_MODE" else "0")
    # the bias fold: "tail" for a wide, power-of-two-tile shape, "stage2" otherwise, None only when asked for
    assert h16.bias_fold_mode(16384, 12288) == "tail"
    assert h16.bias_fold_mode(16384, 3072) == "stage2"
    assert h16.bias_fold_mode(16384, 12288, bias_fold=False) is None
    assert h16.bias_fold_mode(16384, 12288, False) is None
    assert h16._check_amax_mode("Wave") == "wave"
    assert h16._check_amax_mode(" block ") == "block"
    with pytest.raises(ValueError, match="amax_mode"):
        h16._check_amax_mode("warp")


def test_h16_plan_caches_are_keyed_on_the_switches(monkeypatch):
    """A plan built for one setting is never served for the other: each public packer builds a plan per setting."""
    built = []

    def stub(name):
        def make(*args, **kwargs):
            built.append(name)
            return lambda *a, **k: name

        return make

    fp4 = torch.float4_e2m1fn_x2
    x = torch.empty(128, 256, dtype=torch.bfloat16)
    bx, bw = torch.empty(256, 4, dtype=torch.uint8), torch.empty(256, 8, dtype=torch.uint8)
    gate, y, y_bias = (
        torch.empty(2, 256, dtype=torch.bfloat16),
        x.clone(),
        torch.empty(256, dtype=torch.bfloat16),
    )
    xs = [torch.empty(128, 256, dtype=torch.bfloat16)]

    cases = [
        (
            "_H16_DUAL_BIAS_PLAN",
            "_make_h16_dual_bias_plan",
            "bias_fold",
            (True, False),
            lambda v: h16.flydsl_quant_mxfp4_h16_dual_bias(x, fp4, 0, bias_fold=v),
        ),
        (
            "_H16_DUAL_BIAS_LEGS_PLAN",
            "_make_h16_dual_bias_legs_plan",
            "bias_fold",
            (True, False),
            lambda v: h16.flydsl_quant_mxfp4_h16_dual_bias_legs(x, (256,), fp4, 0, bias_fold=v),
        ),
        (
            "_H16_DUAL_BIAS_PACKED_PLAN",
            "_make_h16_dual_bias_tile_plan",
            "bias_fold",
            (True, False),
            lambda v: h16.flydsl_quant_mxfp4_h16_dual_bias_packed(x, (256,), fp4, bx, bw, 0, bias_fold=v),
        ),
        (
            "_GATE_PLAN",
            "_make_gate_plan",
            "dgate_atomic",
            (True, False),
            lambda v: h16.flydsl_quant_mxfp4_h16_dual_bias_gate(
                x, gate, y, y_bias, fp4, bx, bw, 0, dgate_atomic=v
            ),
        ),
        (
            "_GATE_PLAN",
            "_make_gate_plan",
            "bias_fold",
            (True, False),
            lambda v: h16.flydsl_quant_mxfp4_h16_dual_bias_gate(
                x, gate, y, y_bias, fp4, bx, bw, 0, bias_fold=v
            ),
        ),
        (
            "_FP8_DUAL_DELAYED_PLAN",
            "_make_fp8_dual_delayed_plan",
            "amax_mode",
            ("wave", "thread"),
            lambda v: h16.flydsl_quant_fp8_mxfp4_dual_delayed(
                x, fp4, torch.float8_e4m3fn, None, 0, amax_mode=v
            ),
        ),
        (
            "_FP8_DUAL_LEGS_PLAN",
            "_make_fp8_dual_legs_plan",
            "amax_mode",
            ("wave", "thread"),
            lambda v: h16.flydsl_quant_fp8_mxfp4_dual_legs_delayed(
                xs, (False,), fp4, torch.float8_e4m3fn, None, 0, amax_mode=v
            ),
        ),
    ]
    for cache, maker, switch, values, call in cases:
        monkeypatch.setattr(h16, cache, {})
        monkeypatch.setattr(h16, maker, stub(maker))
        built.clear()
        for value in values:
            call(value)
            call(value)  # the second call of a setting is a hit
        assert built == [maker, maker], (cache, switch, built)


def test_the_gate_fallback_packs_with_the_bias_fold_it_was_given(monkeypatch):
    """An ``L = R / B`` that is not a multiple of 64 takes the unfused fallback. Its ``dual_bias_packed`` call used to
    leave ``bias_fold`` out, so it folded (the default) where the legacy ``PRIMUS_MXFP4_BIAS_FOLD=0`` did not: the plan
    key and the call both carry the setting now, and the legacy view binds it like the other switches."""
    packed = []
    monkeypatch.setattr(h16, "_GATE_PLAN", {})
    monkeypatch.setattr(
        h16,
        "flydsl_quant_mxfp4_h16_dual_bias_packed",
        lambda *a, **k: packed.append(k.get("bias_fold")) or ("p",),
    )
    monkeypatch.setattr(h16, "_gate_dgate_reduce", lambda dy, y, y_bias, B: "dgate")
    fp4 = torch.float4_e2m1fn_x2
    dy = torch.empty(64, 256, dtype=torch.bfloat16)  # B = 2: L = 32
    gate = torch.empty(2, 256, dtype=torch.bfloat16)
    bx, bw = torch.empty(256, 4, dtype=torch.uint8), torch.empty(256, 8, dtype=torch.uint8)
    y, y_bias = dy.clone(), torch.empty(256, dtype=torch.bfloat16)
    args = (dy, gate, y, y_bias, fp4, bx, bw)
    assert h16.flydsl_quant_mxfp4_h16_dual_bias_gate(*args, bias_fold=False) == ("p", "dgate")
    h16.flydsl_quant_mxfp4_h16_dual_bias_gate(*args, bias_fold=True)
    h16.flydsl_quant_mxfp4_h16_dual_bias_gate(*args)  # the default is the fold
    h16.flydsl_quant_mxfp4_h16_dual_bias_gate(*args, bias_fold=False)  # a hit of the first plan
    assert packed == [False, True, True, False]
    assert len({key[-1] for key in h16._GATE_PLAN}) == 2 and len(h16._GATE_PLAN) == 2
    # the legacy view binds it: a caller that passes none gets PRIMUS_MXFP4_BIAS_FOLD=0's setting
    view = legacy._LegacyView(h16, dict(NATIVE_SWITCHES, bias_fold=False))
    view.flydsl_quant_mxfp4_h16_dual_bias_gate(*args)
    view.flydsl_quant_mxfp4_h16_dual_bias_gate(*args, bias_fold=True)
    assert packed[-2:] == [False, True]


def test_the_gate_packer_makes_a_strided_gate_contiguous_unless_told_not_to(monkeypatch):
    seen = []
    monkeypatch.setattr(h16, "_GATE_PLAN", {})
    monkeypatch.setattr(
        h16, "_make_gate_plan", lambda *a, **k: lambda dy, gate, *rest: seen.append(gate.is_contiguous())
    )
    fp4 = torch.float4_e2m1fn_x2
    dy = torch.empty(128, 256, dtype=torch.bfloat16)
    gate = torch.empty(2, 512, dtype=torch.bfloat16)[:, :256]  # row stride 512, 256 columns
    bx, bw = torch.empty(256, 4, dtype=torch.uint8), torch.empty(256, 8, dtype=torch.uint8)
    y, y_bias = dy.clone(), torch.empty(256, dtype=torch.bfloat16)
    h16.flydsl_quant_mxfp4_h16_dual_bias_gate(dy, gate, y, y_bias, fp4, bx, bw)
    h16.flydsl_quant_mxfp4_h16_dual_bias_gate(dy, gate, y, y_bias, fp4, bx, bw, strided_gate=True)
    assert seen == [True, False]


# ── the legacy selection: the five variables as the defaults of the arguments ───────────────────────────────


@pytest.mark.parametrize(
    "env, want",
    [
        (
            {},
            dict(bias_fold=True, turbo_packed=False, dgate_atomic=True, strided_gate=False, amax_mode="wave"),
        ),
        (
            NATIVE_ENV,
            dict(bias_fold=True, turbo_packed=True, dgate_atomic=False, strided_gate=True, amax_mode="wave"),
        ),
        ({"PRIMUS_MXFP4_BIAS_FOLD": "0"}, dict(bias_fold=False)),
        ({"PRIMUS_MXFP4_BIAS_FOLD": "2"}, dict(bias_fold=False)),  # anything but "1" turned the fold off
        ({"PRIMUS_MXFP4_BIAS_FOLD": "1"}, dict(bias_fold=True)),
        ({"FLUX_MXFP4_TURBO_PACKED": "1"}, dict(turbo_packed=True)),
        ({"FLUX_MXFP4_TURBO_PACKED": "true"}, dict(turbo_packed=False)),  # only "1" turned it on
        ({"PRIMUS_TURBO_DGATE_ACC_ATOMIC": "0"}, dict(dgate_atomic=False)),
        ({"PRIMUS_TURBO_DGATE_ACC_ATOMIC": "1"}, dict(dgate_atomic=True)),
        ({"PRIMUS_TURBO_DGATE_ACC_ATOMIC": "off"}, dict(dgate_atomic=True)),  # only "0" turned it off
        ({"FLUX_GATE_STRIDED": "1"}, dict(strided_gate=True)),
        ({"FLUX_GATE_STRIDED": "yes"}, dict(strided_gate=False)),
        ({"FLUX_L3_AMAX_MODE": "thread"}, dict(amax_mode="thread")),
    ],
    ids=lambda v: "-".join(f"{k}={x}" for k, x in v.items()) if isinstance(v, dict) and len(v) < 4 else None,
)
def test_legacy_variables_map_to_the_arguments(monkeypatch, env, want):
    for name in SWITCH_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    envs.reset_cache("PRIMUS_TURBO_DGATE_ACC_ATOMIC")  # envs parses a variable at its first read
    try:
        got = legacy.read_switches()
    finally:
        envs.reset_cache("PRIMUS_TURBO_DGATE_ACC_ATOMIC")
    assert {k: got[k] for k in want} == want
    assert set(got) == set(legacy.SWITCHES)


def _fake_packers():
    """A stand-in for the packer module: one function per kind of switch use, and values that are not functions."""
    module = type(sys)("fake_h16")
    calls = []

    def bias(x, fp4, scale_rounding_mode=0, bias_fold=True):
        calls.append(("bias", x, fp4, scale_rounding_mode, bias_fold))

    def gate(dy, gate, scale_rounding_mode=0, dgate_atomic=True, strided_gate=False):
        calls.append(("gate", dy, gate, scale_rounding_mode, dgate_atomic, strided_gate))

    def warm(turbo_packed=False):
        calls.append(("warm", turbo_packed))

    def delayed(x, amax_mode="wave"):
        calls.append(("delayed", x, amax_mode))

    def plain(x, y=1):
        calls.append(("plain", x, y))

    module.bias, module.gate, module.warm, module.delayed, module.plain = bias, gate, warm, delayed, plain
    module.CONSTANT = 7
    module._check_amax_mode = lambda m: str(m).strip().lower()
    return module, calls


NATIVE_SWITCHES = dict(
    bias_fold=True, turbo_packed=True, dgate_atomic=False, strided_gate=True, amax_mode="thread"
)


def test_legacy_view_binds_the_switches_a_caller_does_not_pass():
    module, calls = _fake_packers()
    view = legacy._LegacyView(module, NATIVE_SWITCHES)
    view.bias("x", "fp4")
    view.gate("dy", "g", 3)
    view.warm()
    view.delayed("x")
    assert calls == [
        ("bias", "x", "fp4", 0, True),
        ("gate", "dy", "g", 3, False, True),
        ("warm", True),
        ("delayed", "x", "thread"),
    ]


def test_legacy_view_keeps_what_a_caller_passes():
    module, calls = _fake_packers()
    view = legacy._LegacyView(module, NATIVE_SWITCHES)
    view.gate("dy", "g", 0, True, False)  # positionally
    view.gate("dy", "g", dgate_atomic=True)  # by keyword; strided_gate still bound
    view.warm(False)
    view.delayed("x", amax_mode="block")
    assert calls == [
        ("gate", "dy", "g", 0, True, False),
        ("gate", "dy", "g", 0, True, True),
        ("warm", False),
        ("delayed", "x", "block"),
    ]


def test_legacy_view_forwards_everything_else_untouched():
    module, calls = _fake_packers()
    view = legacy._LegacyView(module, NATIVE_SWITCHES)
    assert view.plain is module.plain  # no switch, no wrapper
    assert view.CONSTANT == 7
    assert view.GATE_ROW_STRIDE_OK is True
    assert view._TURBO_PACKED is True
    assert view._DGATE_ACC_ATOMIC is False
    assert view._l3_amax_mode() == "thread"
    with pytest.raises(AttributeError):
        _ = view.no_such_name  # the selector then tries the stock module
    assert {"bias", "plain", "CONSTANT", "GATE_ROW_STRIDE_OK", "_l3_amax_mode"} <= set(dir(view))
    # the bound function documents the legacy defaults and keeps its own metadata
    sig = inspect.signature(view.gate)
    assert sig.parameters["dgate_atomic"].default is False and sig.parameters["strided_gate"].default is True
    assert sig.parameters["scale_rounding_mode"].default == 0
    assert view.gate.__name__ == "gate"
    assert view.gate is view.gate  # resolved once


def test_legacy_view_reads_a_module_global_live():
    """A value a packer rebinds later (``_PACKED_API`` after ``warm_packed_scale_api``) is not cached by an earlier read;
    only callables are resolved once."""
    module, calls = _fake_packers()
    module._PACKED_API = "unset"
    module._PACKED_GEMM_MOD = None
    view = legacy._LegacyView(module, NATIVE_SWITCHES)
    assert view._PACKED_API == "unset" and view._PACKED_GEMM_MOD is None
    module._PACKED_API, module._PACKED_GEMM_MOD = "turbo", "gemm"
    assert view._PACKED_API == "turbo" and view._PACKED_GEMM_MOD == "gemm"
    assert "_PACKED_API" not in vars(view)
    assert view.bias is view.bias and "bias" in vars(view)


def test_every_packer_with_a_switch_is_bound_by_the_view():
    """Each public function of the packer module that has a switch argument comes back from the view with that default
    set from the variables; the ones without, and the internal builders, come back as they are."""
    view = legacy._LegacyView(h16, NATIVE_SWITCHES)
    took = set()
    for name, fn in inspect.getmembers(h16, inspect.isfunction):
        if fn.__module__ != h16.__name__:
            continue
        params = inspect.signature(fn).parameters
        switches = [n for n in legacy.SWITCHES if n in params]
        got = getattr(view, name)
        if (
            not switches
            or name.startswith("_")
            or any(params[n].default is params[n].empty for n in switches)
        ):
            assert got is fn, name  # no switch, or a builder that is handed it
            continue
        took.add(name)
        params = inspect.signature(got).parameters
        for n in switches:
            assert params[n].default == NATIVE_SWITCHES[n], (name, n)
    # the packers that took a switch before they were arguments, and bias_fold_mode / warm_packed_scale_api
    assert {
        "bias_fold_mode",
        "warm_packed_scale_api",
        "dual_bias_packed_eligible",
        "flydsl_quant_mxfp4_h16_dual_bias",
        "flydsl_quant_mxfp4_h16_dual_bias_legs",
        "flydsl_quant_mxfp4_h16_dual_bias_packed",
        "flydsl_quant_mxfp4_h16_dual_bias_gate",
        "flydsl_quant_fp8_mxfp4_dual_delayed",
        "flydsl_quant_fp8_mxfp4_dual_legs_delayed",
    } <= took


# ── what Primus imports still resolves, with the variables applied ───────────────────────────────────────────


def test_native_imports_resolve_through_the_selector_with_the_variables_applied():
    out = _run(
        f"""
        import inspect, importlib
        import primus_turbo.pytorch  # noqa
        sel = importlib.import_module("primus_turbo.flydsl.quantization.mxfp4_quant_kernel")
        old = importlib.import_module("primus_turbo.flydsl.quantization.mxfp4_quant_kernel_flux")
        h16 = importlib.import_module("primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel")
        names = {NATIVE_SELECTOR_NAMES!r}
        missing = []
        for n in names:
            try:
                getattr(sel, n)
            except AttributeError:
                missing.append(n)
        def default(mod, fn, arg):
            return inspect.signature(getattr(mod, fn)).parameters[arg].default
        gate = "flydsl_quant_mxfp4_h16_dual_bias_gate"
        print(json.dumps({{
            "missing": missing,
            "selector_is_legacy_view": type(sel._implementation).__name__,
            "old_name_same_objects": all(getattr(old, n) is getattr(sel, n) for n in names if n != "GATE_ROW_STRIDE_OK"),
            "selector_gate": [default(sel, gate, "dgate_atomic"), default(sel, gate, "strided_gate"),
                              sel.GATE_ROW_STRIDE_OK, sel._TURBO_PACKED, sel._DGATE_ACC_ATOMIC],
            "selector_warm": default(sel, "warm_packed_scale_api", "turbo_packed"),
            "selector_fold": default(sel, "flydsl_quant_mxfp4_h16_dual_bias", "bias_fold"),
            "selector_amax": default(sel, "flydsl_quant_fp8_mxfp4_dual_delayed", "amax_mode"),
            "selector_fold_mode": sel.bias_fold_mode(16384, 12288),
            # the private constants a mounted gemm_a6w4_kernel_tuned.py imports from the old name
            "old_consts": [old._DG_KB_TWO_LOG2E == h16._DG_KB_TWO_LOG2E, old._DG_KK == h16._DG_KK],
            # the packer module itself is not bound: its defaults are the unset variables', whatever the environment says
            "h16_gate": [default(h16, gate, "dgate_atomic"), default(h16, gate, "strided_gate")],
            "h16_warm": default(h16, "warm_packed_scale_api", "turbo_packed"),
        }}))
        """,
        env_extra=NATIVE_ENV,
    )
    assert out["missing"] == []
    assert out["selector_is_legacy_view"] == "_LegacyView"
    assert out["old_name_same_objects"]
    assert out["selector_gate"] == [False, True, True, True, False]
    assert out["selector_warm"] is True
    assert out["selector_fold"] is True
    assert out["selector_amax"] == "wave"
    assert out["selector_fold_mode"] == "tail"
    assert out["old_consts"] == [True, True]
    assert out["h16_gate"] == [True, False]
    assert out["h16_warm"] is False


def test_the_selector_without_the_variables_binds_the_defaults():
    out = _run(
        """
        import inspect, importlib
        import primus_turbo.pytorch  # noqa
        old = importlib.import_module("primus_turbo.flydsl.quantization.mxfp4_quant_kernel_flux")
        gate = old.flydsl_quant_mxfp4_h16_dual_bias_gate
        p = inspect.signature(gate).parameters
        print(json.dumps({"dgate_atomic": p["dgate_atomic"].default, "strided_gate": p["strided_gate"].default,
                          "gate_stride_ok": old.GATE_ROW_STRIDE_OK, "turbo_packed": old._TURBO_PACKED,
                          "dgate_acc": old._DGATE_ACC_ATOMIC, "amax": old._l3_amax_mode()}))
        """
    )
    assert out == {
        "dgate_atomic": True,
        "strided_gate": False,
        "gate_stride_ok": False,
        "turbo_packed": False,
        "dgate_acc": True,
        "amax": "wave",
    }
