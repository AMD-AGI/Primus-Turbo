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

"""EP-safe autotuner: flydsl's Autotuner with concurrency-safe disk cache I/O."""

import json
import os
import sys
from contextlib import contextmanager

# subclass flydsl's autotuner; reuse its Config verbatim
from flydsl import Config
from flydsl.autotune import Autotuner as _BaseAutotuner

try:
    import fcntl  # POSIX advisory file lock for the shared config cache
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None

__all__ = ["Config", "autotune", "Autotuner", "CompiledLaunch"]


class _suppress_stdout_stderr:
    """Redirect stdout/stderr to /dev/null (silences flydsl JIT prints)."""

    def __enter__(self):
        # Flush pending Python-buffered output before swapping the fd.
        sys.stdout.flush()
        sys.stderr.flush()
        self._outnull = open(os.devnull, "w")
        self._errnull = open(os.devnull, "w")
        self._out_fd = os.dup(sys.stdout.fileno())
        self._err_fd = os.dup(sys.stderr.fileno())
        os.dup2(self._outnull.fileno(), sys.stdout.fileno())
        os.dup2(self._errnull.fileno(), sys.stderr.fileno())
        return self

    def __exit__(self, *_):
        # Flush into /dev/null before restoring the real fd, else buffered output leaks.
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._out_fd, sys.stdout.fileno())
        os.dup2(self._err_fd, sys.stderr.fileno())
        os.close(self._out_fd)
        os.close(self._err_fd)
        self._outnull.close()
        self._errnull.close()


@contextmanager
def _file_lock(lock_path):
    """Exclusive advisory lock around the shared config cache (local FS only; no-op without fcntl)."""
    if fcntl is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock_path, "w")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


class Autotuner(_BaseAutotuner):
    """flydsl's autotuner with EP-safe disk I/O so concurrent ranks can't lose keys or read torn files."""

    def __call__(self, *args, **kwargs):
        key = self._make_key(args, kwargs)
        # Cache hit = real run: never suppress, so kernel errors surface.
        if key in self.cache:
            return self._run_config(self.cache[key], args, kwargs)
        # First tune for this key: silence flydsl's per-config progress prints.
        with _suppress_stdout_stderr():
            return super().__call__(*args, **kwargs)

    def resolve_config(self, *args, **kwargs):
        """The tuned config of this call's key, tuning it first when new; launches nothing on a hit."""
        if self._make_key(args, kwargs) in self.cache:
            return super().resolve_config(*args, **kwargs)
        with _suppress_stdout_stderr():
            return super().resolve_config(*args, **kwargs)

    def _run_config(self, config, args, kwargs):
        # The base class switches to the call's stream (torch.cuda.stream) on every launch, ~10 us of
        # host time; only the reset_to_zero zeroing needs it, the kernel launches on its explicit stream.
        if self.reset_to_zero:
            return super()._run_config(config, args, kwargs)
        merged = dict(kwargs)
        merged.update(config.all_kwargs())
        return self._run_with_hints(config.compiler_opts(), args, merged)

    def _lock_file(self):
        return self._cache_file.with_suffix(".lock")

    def _load_disk_cache(self):
        # lock so we never read while another rank is mid-write
        with _file_lock(self._lock_file()):
            super()._load_disk_cache()

    def _save_disk_cache(self):
        # lock + read-merge-write + atomic replace: keep every rank's key, never torn
        with _file_lock(self._lock_file()):
            disk = {}
            if self._cache_file.exists():
                try:
                    disk = json.loads(self._cache_file.read_text())
                except Exception:  # noqa: BLE001  corrupt/legacy file -> rebuild from ours
                    disk = {}
            # merge our freshly tuned keys on top of whatever peers already wrote
            for key, config in self.cache.items():
                disk[json.dumps(list(key))] = config.to_dict()
            # keep in-memory cache in sync with the merged on-disk view
            self.cache = {tuple(json.loads(k)): Config.from_dict(v) for k, v in disk.items()}
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_file.with_name(f"{self._cache_file.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(disk, indent=2))
            os.replace(tmp, self._cache_file)  # atomic on the same filesystem


class CompiledLaunch:
    """Launches an autotuned ``@flyc.jit`` function through one compiled call per static key.

    The generic call rebuilds the JIT cache key and the autotune key from every argument, 0.1-0.2 ms
    of host time per launch for the mega MoE kernels. That is device idle time whenever the stream is
    empty at the launch: at the start of a forward, and after the prologue's read-back.

    ``constexpr_names`` are the function's ``Constexpr`` parameters in signature order, tuned ones
    included; the runtime parameters come before them and ``stream`` after."""

    def __init__(self, tuner, constexpr_names):
        self._tuner = tuner
        self._constexpr_names = tuple(constexpr_names)
        # (compiled call, its constexpr values) by everything the compiled code is specialised on
        self._cache = {}

    def __call__(self, runtime_args, constexprs, stream, static_key=()):
        """``constexprs`` holds the untuned constexpr values by name; ``static_key`` whatever else the
        code is specialised on (statically shaped tensors, tensor dtypes that vary)."""
        import flydsl.compiler as flyc

        cache_key = (tuple(constexprs.values()), static_key)
        cached = self._cache.get(cache_key)
        if cached is not None:
            compiled, constexpr_values = cached
            compiled(*runtime_args, *constexpr_values, stream)
            return
        tuner = self._tuner
        config = tuner.resolve_config(*runtime_args, **constexprs, stream=stream)
        if config.compiler_opts():  # compile hints apply through the generic call only
            tuner(*runtime_args, **constexprs, stream=stream)
            return
        merged = {**constexprs, **config.all_kwargs()}
        constexpr_values = tuple(merged[name] for name in self._constexpr_names)
        # compiles on first use and launches once: this call's launch
        compiled = flyc.compile(tuner.fn, *runtime_args, *constexpr_values, stream)
        if compiled is not None:  # None under compile-only
            self._cache[cache_key] = (compiled, constexpr_values)


def autotune(
    configs,
    key=None,
    warmup=5,
    rep=25,
    prune_configs_by=None,
    reset_to_zero=None,
    pre_hook=None,
    post_hook=None,
    do_bench=None,
):
    """Decorator: wrap a @flyc.jit function in the EP-safe Autotuner (flydsl-compatible)."""

    def decorator(fn):
        return Autotuner(
            fn,
            configs,
            key,
            warmup,
            rep,
            prune_configs_by=prune_configs_by,
            reset_to_zero=reset_to_zero,
            pre_hook=pre_hook,
            post_hook=post_hook,
            do_bench_fn=do_bench,
        )

    return decorator
