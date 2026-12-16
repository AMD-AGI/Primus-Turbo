"""Host-cheap relaunch of an already compiled Triton / Gluon kernel (PRIMUS_TURBO_FAST_LAUNCH=1).

JITFunction.run re-derives the full specialization of every argument on every launch (type / alignment / 2 GB
buffer-range checks per tensor, hashing of every constexpr incl. the Gluon layouts, option parsing) before it finds the
cached binary: ~35-60 us of Python per launch, ~1.4k launches per FLUX step. FastLaunch keys a launch on a cheaper
tuple that determines Triton's specialization (same kernel binary, same argument values -> bit-identical results):
  * caller-supplied static key: identity of the constexpr / option kwargs (the caller guarantees they are a pure
    function of it, e.g. a plan dict cached per shape);
  * every tensor argument: dtype, 16-byte alignment of data_ptr, storage within 2 GB (AMD buffer-op 'S' attribute);
  * positional ints: their exact value (shapes / strides: a small finite set);
  * "runtime" ints (sign keys that change every call): Triton's int specialization classes only (== 1, % 16 == 0,
    int32 range), so a new key value hits the same binary exactly as JITFunction.run would.
  * the stages-inspection hook's hash, if one is installed: JITFunction.run selects the binary by exactly this hash
    (its "custom_pipeline" specialization entry), so a hit reuses the binary the hook already produced.
A miss (or any launch hook / pre-run hook / debug knob) goes through the normal fn[grid](...) path, which compiles or
finds the binary; its bound-argument order is then recorded. PRIMUS_TURBO_FAST_LAUNCH_CHECK=1: every hit also runs
Triton's own binder + cache-key computation and asserts it selects the very same compiled kernel (validation mode).
"""
import os

import torch
from triton import knobs
from triton.runtime.driver import driver

ENABLED = os.environ.get("PRIMUS_TURBO_FAST_LAUNCH", "0") == "1"
CHECK = os.environ.get("PRIMUS_TURBO_FAST_LAUNCH_CHECK", "0") == "1"
_MAX32 = 2**31 - 1
_I32_LO, _I32_HI = -(2**31), 2**31


def _tsig(t):
    return (t.dtype, (t.data_ptr() & 15) == 0, t.untyped_storage().nbytes() <= _MAX32)


def _rsig(v):
    return (v == 1, v % 16 == 0, _I32_LO <= v < _I32_HI)


class FastLaunch:
    def __init__(self, fn, runtime=()):
        self.fn = fn
        self.runtime = tuple(runtime)  # kwarg names that are runtime ints with per-call values
        self.cache = {}
        self.hits = 0
        self.misses = 0

    def __call__(self, grid, static_key, args, kwargs):
        # Any launch hook / pre-run hook / debug knob: normal path (an empty HookChain is a no-op; the launch metadata
        # only feeds hooks, so it is not built here). A stages-inspection hook only acts at compile time and enters
        # Triton's cache key through its hash alone, so it joins this key instead of forcing the slow path (the
        # Scheme 3 C-negate fold installs one for the whole run).
        eh = knobs.runtime.launch_enter_hook
        xh = knobs.runtime.launch_exit_hook
        if (
            (eh is not None and getattr(eh, "calls", True))
            or (xh is not None and getattr(xh, "calls", True))
            or self.fn.pre_run_hooks
            or knobs.runtime.debug
        ):
            return self.fn[grid](*args, **kwargs)
        sh = knobs.runtime.add_stages_inspection_hook
        shash = sh()[1] if sh is not None else None
        sig = []
        for a in args:
            if isinstance(a, int):  # bool is an int: exact value either way
                sig.append(a)
            elif a is None or isinstance(a, float):
                sig.append(a if a is None else ("f", a))
            else:
                sig.append(_tsig(a))
        rt = tuple(_rsig(kwargs[n]) if n in kwargs else None for n in self.runtime)
        dev = driver.active.get_current_device()
        key = (dev, grid, static_key, tuple(sig), rt, tuple(kwargs), shash)
        ent = self.cache.get(key)
        if ent is None:
            self.misses += 1
            kernel = self.fn[grid](*args, **kwargs)
            binder = self.fn.device_caches[dev][4]
            bound, _, _ = binder(*args, **kwargs)
            names = list(self.fn.arg_names)
            plan = []
            for i, n in enumerate(names):
                if i < len(args):
                    plan.append((0, i))
                elif n in kwargs:
                    plan.append((1, n))
                else:
                    plan.append((2, bound[n]))
            kernel._init_handles()
            self.cache[key] = (kernel, plan, (args, dict(kwargs)) if CHECK else None)
            return kernel
        self.hits += 1
        kernel, plan = ent[0], ent[1]
        vals = [args[v] if s == 0 else (kwargs[v] if s == 1 else v) for s, v in plan]
        if self.fn.used_global_vals:
            for (name, _), (val, gd) in self.fn.used_global_vals.items():
                if gd.get(name, val) != val:
                    raise RuntimeError(f"global {name} changed since {self.fn} was compiled")
        if CHECK:
            kc, kkc, _, _, binder = self.fn.device_caches[dev]
            from triton.runtime.jit import compute_cache_key

            kw2 = dict(kwargs)  # the extra option kwargs JITFunction.run adds before binding
            kw2["debug"] = kw2.get("debug", self.fn.debug) or knobs.runtime.debug
            kw2["instrumentation_mode"] = knobs.compilation.instrumentation_mode
            kw2["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
            bound, spec, opts = binder(*args, **kw2)
            if shash is not None:  # as JITFunction.run
                spec.append(f'("custom_pipeline", {shash})')
            ref = kc.get(compute_cache_key(kkc, spec, opts))
            if ref is not kernel:
                extra = {k: kw2[k] for k in ("debug", "instrumentation_mode", "fpsan_homomorphic_casts")}
                _, spec0, opts0 = binder(*ent[2][0], **dict(ent[2][1], **extra))
                diff = [(n, x, y) for n, x, y in zip(self.fn.arg_names, spec0, spec) if x != y]
                raise AssertionError(
                    f"FastLaunch key collision for {self.fn}: {diff} opts_equal={opts0 == opts} "
                    f"ref_none={ref is None} n={len(kc)}"
                )
            bv = list(bound.values())
            assert len(bv) == len(vals) and all(
                x is y or (not isinstance(x, torch.Tensor) and x == y) for x, y in zip(bv, vals)
            ), f"FastLaunch argument mismatch for {self.fn}"
        stream = driver.active.get_current_stream(dev)
        g = grid
        kernel.run(g[0], g[1] if len(g) > 1 else 1, g[2] if len(g) > 2 else 1, stream, kernel.function,
                   kernel.packed_metadata, None, eh, xh, *vals)
        return kernel
