###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Launch ``@flyc.jit`` functions through cached ``flyc.compile`` objects."""

import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.jit_argument import is_type_param_annotation, resolve_signature

_COMPILED = {}
_CONSTEXPR_POSITIONS = {}


def _constexpr_positions(launcher):
    positions = _CONSTEXPR_POSITIONS.get(id(launcher))
    if positions is None:
        params = inspect.signature(launcher.func).parameters.values()
        positions = tuple(
            i
            for i, param in enumerate(params)
            if inspect.isclass(param.annotation) and issubclass(param.annotation, fx.Constexpr)
        )
        _CONSTEXPR_POSITIONS[id(launcher)] = positions
    return positions


def run_launcher(launcher, *args):
    """Run ``launcher(*args)`` through a ``flyc.compile``'d object, one per launcher, constexpr values
    and tensor dtype / rank.

    A compiled call skips ``@flyc.jit``'s per-call signature bind and cache-key build (~40 us -> ~5 us
    of host time), which is most of a small launch. A tensor that is only addressed through its base
    pointer compiles layout-dynamic, so one compiled object serves every shape. ``args`` are all of the
    launcher's arguments, positionally (stream last). Under CUDA-graph capture this takes the raw
    launcher, as a compiled object regresses there."""
    if torch.cuda.is_current_stream_capturing():
        launcher(*args)
        return
    key = (id(launcher),) + tuple(args[i] for i in _constexpr_positions(launcher))
    key += tuple((a.dtype, a.dim()) for a in args if isinstance(a, torch.Tensor))
    compiled = _COMPILED.get(key)
    if compiled is None:
        # the compile runs the launch once
        _COMPILED[key] = flyc.compile(launcher, *args)
    else:
        compiled(*args)


_AUTOTUNED = {}
_PARAMS = {}  # id(launcher) -> (launcher, signature, ((name, compiled in), ...))


def _sig(launcher):
    """The launch function's signature (an autotuner's, or a ``@flyc.jit`` function's) and its parameters'
    (name, compiled in), cached per launcher; the launcher is kept with them, so a reused ``id`` cannot match."""
    entry = _PARAMS.get(id(launcher))
    if entry is None or entry[0] is not launcher:
        # FlyDSL's own resolution: a module with `from __future__ import annotations` has string annotations
        sig = resolve_signature(getattr(launcher, "fn", launcher).func)
        params = tuple((p.name, _compile_time(p.annotation)) for p in sig.parameters.values())
        entry = _PARAMS[id(launcher)] = (launcher, sig, params)
    return entry[1], entry[2]


def _compile_time(annotation) -> bool:
    """Whether FlyDSL compiles the argument in (as ``convert_to_jit_arguments`` decides); other values are runtime."""
    if annotation is inspect.Parameter.empty:
        return False
    if isinstance(annotation, str):  # left unresolved: keyed by value, which can only add compiled objects
        return True
    return fx.Constexpr.is_constexpr_annotation(annotation) or is_type_param_annotation(annotation)


def _layout(t):
    return (t.dtype, t.device, tuple(t.shape), t.stride())


def _cache_key(launcher, bound):
    """What a compiled object is specialized on: compile-time (Constexpr / type parameter) and autotune-key values,
    the layout of every tensor (a ``flyc.from_torch_tensor`` argument compiles its layout in), and only the type of
    a runtime scalar."""
    key = [id(launcher)]
    tuned_on = set(getattr(launcher, "key", None) or ())
    for name, compiled_in in _sig(launcher)[1]:
        if name not in bound or name == "stream":
            continue
        v = bound[name]
        if isinstance(v, torch.Tensor):
            key.append((name, _layout(v)))
        elif isinstance(getattr(v, "torch_tensor", None), torch.Tensor):
            key.append((name, type(v), _layout(v.torch_tensor)))
        elif compiled_in or name in tuned_on:
            key.append((name, v))
        else:
            key.append((name, type(v)))
    return tuple(key)


def _positional(launcher, args, kwargs, tuned):
    bound = _sig(launcher)[0].bind(*args, **kwargs, **tuned)
    bound.apply_defaults()
    return list(bound.arguments.values())


def _run_cached(launcher, args, kwargs):
    if torch.cuda.is_current_stream_capturing():
        launcher(*args, **kwargs)
        return
    key = _cache_key(launcher, _sig(launcher)[0].bind_partial(*args, **kwargs).arguments)
    entry = _AUTOTUNED.get(key)
    if entry is None or entry[0] is not launcher:
        tuned, fn = {}, launcher
        if hasattr(
            launcher, "resolve_config"
        ):  # an autotuner: its config for these arguments (tunes on a miss)
            config = launcher.resolve_config(*args, **kwargs)
            if config.compiler_opts() or config.pre_hook or launcher.pre_hook or launcher.reset_to_zero:
                _AUTOTUNED[key] = (launcher, None, None)
                launcher(*args, **kwargs)
                return
            tuned, fn = config.all_kwargs(), launcher.fn
        # the compile runs the launch once
        _AUTOTUNED[key] = (launcher, flyc.compile(fn, *_positional(launcher, args, kwargs, tuned)), tuned)
        return
    _, compiled, tuned = entry
    if compiled is None:
        launcher(*args, **kwargs)
        return
    compiled(*_positional(launcher, args, kwargs, tuned))


def run_autotuned(tuner, *args, **kwargs):
    """Run an ``@autotune``-wrapped ``@flyc.jit`` launcher through a cached ``flyc.compile`` object.

    Calling the autotuner directly builds its key and then traces the whole launcher on every call
    (FlyDSL 0.5 traces a ``@flyc.jit`` body before it looks for a cached binary): milliseconds of host
    time per call for kernels that run in well under one. Here the config is resolved once per call
    signature (``Autotuner.resolve_config``, which tunes on a miss) and the launcher is compiled with it;
    later calls go straight to the compiled object. ``args`` / ``kwargs`` are the launcher's arguments without
    the tuned ones. Under CUDA-graph capture, and for autotuners whose launches need hooks or compiler hints,
    this calls the autotuner as before."""
    _run_cached(tuner, args, kwargs)


def run_jit(launcher, *args, **kwargs):
    """``run_autotuned`` for a plain ``@flyc.jit`` launcher whose arguments ``run_launcher``'s key does not cover:
    keyword arguments, runtime scalars, or ``flyc.from_torch_tensor`` arguments (their layout is compiled in)."""
    _run_cached(launcher, args, kwargs)
