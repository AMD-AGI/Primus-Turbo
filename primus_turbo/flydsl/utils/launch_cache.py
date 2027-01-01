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

"""Launch ``@flyc.jit`` functions through cached ``flyc.compile`` objects.

Since flydsl 0.5 a direct call of a ``@flyc.jit`` function retraces the whole launcher to MLIR and
hashes the module to find its artifact: several milliseconds of host time on every launch. A
``flyc.compile``'d object launches in ~10-20 us, but it never re-checks anything: it runs the one
specialization it was compiled for with whatever it is called with. So a host-side launch must go
through a compiled object, and its cache key must cover everything the trace bakes in.

``run_launcher`` derives that key itself: the launcher object (one built per call by a factory
closes over its own Python values), the value of every ``Constexpr`` / ``Type`` argument, the type
of every other argument and, for a tensor, its dtype, rank and unit-stride axis (a bare
``torch.Tensor`` compiles layout-dynamic), the ``__cache_signature__`` of an argument that has one
(a ``flyc.from_torch_tensor`` wrapper, a custom ``JitArgument``), and the compile hints in effect. ``run_compiled`` takes a key from the caller,
for a launch whose key the caller already holds.

Both still trace each specialization once per process. A launcher defined at module level under
``primus_turbo/flydsl`` skips that too: its first launch in a process loads the object exported
for it by aiter's ``FlyDSLAotCache`` (one per module, under ``AITER_FLYDSL_AOT_CACHE_DIR``,
default ``aot`` in ``FLYDSL_RUNTIME_CACHE_DIR``), exporting it first if no process has. The disk
key is the launcher's module and name with the rest of the in-process key, plus the contents of
that module and of the primus_turbo sources it imports, transitively (read from their text; one
that imports by a computed name stands for every source in its directory), and the values of the
variables they read. A launcher a factory builds stays in-process: the values it closes over are
in no key. ``AITER_FLYDSL_AOT_CACHE`` sets the mode (``0`` off, ``verify`` re-traces each hit and
fails on a stale entry).
"""

import ast
import functools
import glob
import inspect
import os
import sys

import flydsl.compiler as flyc
import torch
from flydsl.compiler.jit_function import (
    JitFunction,
    is_type_param_annotation,
    resolve_signature,
)
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr.typing import Constexpr, Stream

from primus_turbo.common.logger import logger

__all__ = ["bind_args", "launch_key", "run_compiled", "run_launcher", "run_launcher_cached"]

_COMPILED = {}
# module -> aiter's FlyDSLAotCache for its launchers, made at their first in-process miss; None without one
_AOT = {}
_FLYDSL_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_ROOT = os.path.dirname(os.path.dirname(_FLYDSL_DIR))
# the switches that pick between implementations at import, whether or not a module imports them
_AOT_SWITCHES = (
    os.path.join(_ROOT, "primus_turbo", "common", "envs.py"),
    os.path.join(_ROOT, "primus_turbo", "common", "flux.py"),
)
# flux.enabled(name) reads switches by a name no source spells out
_AOT_ENV_PREFIXES = ("FLUX_", "PRIMUS_", "PT_")
_AOT_FAILED = set()
# launcher -> (signature, positions of its trace-time arguments, default of each parameter)
_SPECS = {}
_EMPTY = inspect.Parameter.empty


def _spec(launcher):
    spec = _SPECS.get(launcher)
    if spec is None:
        sig = resolve_signature(launcher.func)
        params = list(sig.parameters.values())
        baked = tuple(
            i
            for i, p in enumerate(params)
            if p.annotation is not _EMPTY
            and (Constexpr.is_constexpr_annotation(p.annotation) or is_type_param_annotation(p.annotation))
        )
        spec = _SPECS[launcher] = (sig, baked, tuple(p.default for p in params))
    return spec


# scalar argument types whose key is the type alone; a launch's key is built on every call
_TYPE_KEYED = frozenset((int, bool, float, str, type(None)))


def _arg_key(a):
    cls = type(a)
    if cls is torch.Tensor or (cls not in _TYPE_KEYED and isinstance(a, torch.Tensor)):
        stride = a.stride()
        return (a.dtype, len(stride), stride.index(1) if 1 in stride else None)
    if cls in _TYPE_KEYED:
        return cls
    signature = getattr(a, "__cache_signature__", None)
    if signature is not None:
        return (cls, signature())
    return cls


def _hashable(key):
    try:
        hash(key)
        return key
    except TypeError:
        return repr(key)


def bind_args(launcher, args, kwargs):
    """``args`` / ``kwargs`` of a call of ``launcher`` as the full positional tuple a compiled
    object takes."""
    bound = _spec(launcher)[0].bind(*args, **kwargs)
    bound.apply_defaults()
    return tuple(bound.arguments.values())


def _launch_key(launcher, baked, args):
    """``launch_key`` before ``_hashable``: a dict lookup hashes it anyway."""
    hints = CompilationContext.get_compile_hints()
    return (
        launcher,
        tuple([args[i] for i in baked]),
        tuple(map(_arg_key, args)),
        tuple(sorted(hints.items())) if hints else None,
    )


def launch_key(launcher, args):
    """The ``run_launcher`` cache key of ``launcher(*args)``; ``args`` are complete and positional."""
    return _hashable(_launch_key(launcher, _spec(launcher)[1], args))


def _plain(value):
    """``value`` in the terms a ``FlyDSLAotCache`` key may hold; TypeError for anything else."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, (tuple, list)):
        return tuple(map(_plain, value))
    raise TypeError(type(value).__name__)


def _plain_arg_key(a):
    if isinstance(a, torch.Tensor):
        stride = a.stride()
        return (str(a.dtype), len(stride), stride.index(1) if 1 in stride else None)
    if isinstance(a, (torch.cuda.Stream, Stream)):
        return "stream"
    if isinstance(a, (bool, int, float)):
        return type(a).__name__
    raise TypeError(type(a).__name__)


def _aot_key(launcher, args):
    """``launch_key`` with the launcher named by its module and qualified name, so that another
    process finds the same entry; None for a launch the persistent cache must not serve."""
    func = launcher.func
    module = sys.modules.get(func.__module__)
    path = getattr(module, "__file__", None)
    if path is None or not os.path.realpath(path).startswith(_FLYDSL_DIR + os.sep):
        return None
    owner = module
    for name in func.__qualname__.split("."):
        owner = getattr(owner, name, None)
    if owner is not launcher:  # built by a factory: the values it closes over are in no key
        return None
    _, baked, defaults = _spec(launcher)
    if len(args) != len(defaults):
        return None
    hints = CompilationContext.get_compile_hints()
    try:
        return (
            func.__module__,
            func.__qualname__,
            tuple(_plain(args[i]) for i in baked),
            tuple(_plain_arg_key(a) for i, a in enumerate(args) if i not in baked),
            _plain(sorted(hints.items())) if hints else None,
        )
    except TypeError:
        return None


def _module_file(name):
    """The source of module ``name`` if it is primus_turbo's, else None."""
    if name.partition(".")[0] != "primus_turbo":
        return None
    base = os.path.join(_ROOT, *name.split("."))
    for path in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(path):
            return os.path.realpath(path)
    return None


@functools.cache
def _imports(path):
    """The primus_turbo sources ``path`` imports, anywhere in it; every source in its directory if
    it imports by a computed name."""
    module = ".".join(os.path.relpath(path, _ROOT)[: -len(".py")].split(os.sep))
    found = set()
    with open(path, "rb") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = module.rsplit(".", node.level)[0] if node.level else ""
            target = ".".join(part for part in (base, node.module) if part)
            names = [target, *(f"{target}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Call) and ast.unparse(node.func).endswith(
            ("import_module", "__import__", "spec_from_file_location")
        ):
            pattern = os.path.join(os.path.dirname(path), "**", "*.py")
            found.update(os.path.realpath(f) for f in glob.glob(pattern, recursive=True))
            continue
        else:
            continue
        found.update(f for f in map(_module_file, names) if f is not None)
    return frozenset(found)


def _sources_of(path):
    """``path`` and the primus_turbo sources it imports, transitively."""
    seen, todo = set(), [os.path.realpath(path)]
    while todo:
        f = todo.pop()
        if f not in seen:
            seen.add(f)
            todo.extend(_imports(f))
    return sorted(seen)


def _aot_cache(module):
    """aiter's ``FlyDSLAotCache`` for the launchers of ``module``, None without one."""
    if module not in _AOT:
        _AOT[module] = None
        try:
            from aiter.ops.flydsl import aot_cache

            sources = (*_sources_of(sys.modules[module].__file__), *_AOT_SWITCHES)
            # every variable the sources read by name: the cache refuses to build without them
            env = set(aot_cache._undeclared_env(aot_cache._source_files(sources), ()))
            env.update(k for k in os.environ if k.startswith(_AOT_ENV_PREFIXES))  # envs: allow
            name = module.replace(".", "__")
            _AOT[module] = aot_cache.FlyDSLAotCache(name, sources=sources, env=sorted(env))
        except Exception as e:  # noqa: BLE001 -- no aiter, or one without the cache
            if "unavailable" not in _AOT_FAILED:
                _AOT_FAILED.add("unavailable")
                logger.warning(f"FlyDSL AOT cache unavailable, launchers trace in every process: {e!r}")
    return _AOT[module]


def _aot_load(launcher, args):
    """The persistent cache's object for ``launcher(*args)``, exported first if no process has;
    None to compile it in-process instead."""
    key = _aot_key(launcher, args)
    cache = None if key is None else _aot_cache(key[0])
    if cache is None:
        return None
    # the cache keys runtime arguments by FlyDSL's signature, which a torch stream has not
    aot_args = tuple(Stream(a) if isinstance(a, torch.cuda.Stream) else a for a in args)
    try:
        return cache.preload(key, lambda: launcher, *aot_args)
    except Exception as e:  # noqa: BLE001 -- the launch goes on in-process
        if type(e).__name__ == "_StaleEntryError":
            raise
        name = f"{key[0]}.{key[1]}"
        if (name, type(e)) not in _AOT_FAILED:
            _AOT_FAILED.add((name, type(e)))
            logger.warning(f"FlyDSL AOT cache: {name} compiles in-process: {e!r}")
        return None


def run_launcher(launcher, *args, **kwargs):
    """Run ``launcher(*args, **kwargs)`` through a ``flyc.compile``'d object, one per
    ``launch_key``. A launcher that is not ``@flyc.jit`` (a plain Python closure) is called as is.

    A positional call with no ``kwargs`` skips the signature bind; trailing parameters with a
    default may be left out of it. Under CUDA-graph capture this calls the launcher as is, as a
    compiled object regresses there. The process-wide cache keeps every launcher it ran alive: a
    launcher built per shape by an evicting builder takes ``run_launcher_cached`` instead."""
    run_launcher_cached(_COMPILED, launcher, *args, **kwargs)


def run_launcher_cached(cache: dict, launcher, *args, **kwargs):
    """``run_launcher`` into the caller's ``cache``, which goes when the caller drops it."""
    if not isinstance(launcher, JitFunction) or torch.cuda.is_current_stream_capturing():
        return launcher(*args, **kwargs)
    _, baked, defaults = _spec(launcher)
    if kwargs:
        args = bind_args(launcher, args, kwargs)
    elif len(args) < len(defaults):
        missing = defaults[len(args) :]
        if _EMPTY in missing:
            raise TypeError(f"{launcher.func.__name__}() missing positional arguments")
        args = args + missing
    key = _launch_key(launcher, baked, args)
    try:
        compiled = cache.get(key)
    except TypeError:  # an unhashable compile-time value: keyed by its repr, as launch_key does
        key = repr(key)
        compiled = cache.get(key)
    if compiled is None:
        compiled = _aot_load(launcher, args)
        if compiled is not None:
            cache[key] = compiled
            compiled(*args)
            return
        # the compile runs this launch; COMPILE_ONLY returns None and runs nothing
        compiled = flyc.compile(launcher, *args)
        if compiled is not None:
            cache[key] = compiled
    else:
        compiled(*args)


def run_compiled(cache: dict, key, launch, *args):
    """``flyc.compile`` the launch once per ``key``, then call the compiled object.

    The caller owns the key: it must cover the launch's identity (some callers build the closure
    per call) plus any argument value the compile bakes in, such as an ``M`` outside the
    builder's key."""
    compiled = cache.get(key)
    if compiled is None:
        compiled = _aot_load(launch, args) if isinstance(launch, JitFunction) else None
        if compiled is not None:
            cache[key] = compiled
            compiled(*args)
            return
        compiled = flyc.compile(launch, *args)
        if compiled is not None:
            cache[key] = compiled
    else:
        compiled(*args)
