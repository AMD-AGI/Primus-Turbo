###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Cached launch plans for Gluon kernels that run as several Triton launches.

One eager call of the gfx950 backward spends 140-190 us on the host: every Triton launch
re-specializes 20-70 arguments.  The kernels themselves take 60-1000 us.  A launch plan records,
for one call signature, the compiled kernels and their bound arguments, and later calls with the
same signature replay those launches directly.

A plan is used only after it reproduced the normal path on perturbed copies of the inputs: dK and
dV bit-identical, dQ within 40 dB (its 16-bit atomic accumulation order alone moves it by
51-57 dB).  A signature that fails the check, or that the recorder cannot describe, keeps the
normal path, and so does a call whose inputs share storage or that runs under a Triton launch
hook.  No plan is recorded while a CUDA graph is being captured.  A plan holds no tensors:
outputs and scratch are allocated per call, as on the normal path.
"""

import threading
import warnings

import torch

_LOCK = threading.RLock()
_PLANS = {}  # signature -> _Plan, or None when the signature must use the normal path
_MAX_PLANS = 64
_STATS = {"hits": 0, "recorded": 0, "rejected": 0}


def clear():
    """Drop every plan."""
    with _LOCK:
        _PLANS.clear()


def stats():
    return dict(_STATS, plans=sum(p is not None for p in _PLANS.values()))


def _tsig(t):
    return (tuple(t.shape), t.stride(), t.dtype, t.device.index, t.data_ptr() % 16)


def signature(tensors, flags):
    """Everything that selects a route or shapes a launch argument, but no tensor contents."""
    return (tuple(None if t is None else _tsig(t) for t in tensors), flags)


class _Plan:
    """Launches of one signature.  Tensor arguments are described by where they come from:

    ("in", i)                            caller tensor i
    ("view", i, size, stride, offset)    a view of caller tensor i
    ("out", j)                           returned tensor j, fresh per call
    ("outview", j, size, stride, offset) a view of returned tensor j
    ("scratch", k, size, stride, offset) a view of internal buffer k, fresh per call
    """

    __slots__ = ("launches", "sources", "scratch", "out_specs", "n_out")

    def __init__(self):
        # sources: the distinct tensor arguments of all launches, each built once per call;
        # scratch: (elements, dtype) per internal buffer
        self.launches, self.sources, self.scratch, self.out_specs, self.n_out = [], [], [], [], 0


def _storage_ptr(t):
    return t.untyped_storage().data_ptr()


def _share_storage(tensors):
    ptrs = [_storage_ptr(t) for t in tensors if t is not None]
    return len(set(ptrs)) != len(ptrs)


def _hook_set(hook):
    """Triton's launch hooks are None when unset, or a HookChain whose `calls` is empty."""
    if hook is None:
        return False
    calls = getattr(hook, "calls", None)
    return True if calls is None else bool(calls)


def _launch_hooked():
    from triton import knobs

    return _hook_set(knobs.runtime.launch_enter_hook) or _hook_set(knobs.runtime.launch_exit_hook)


def _record(call, tensors, n_ret):
    """Run `call` once normally, recording its Triton launches.  Returns (result, plan or None)."""
    from triton.runtime import driver
    from triton.runtime import jit as tjit

    recorded = []
    orig = tjit.JITFunction.run
    recorder = threading.get_ident()

    def run(self, *args, grid, warmup, **kwargs):
        kernel = orig(self, *args, grid=grid, warmup=warmup, **kwargs)
        if threading.get_ident() != recorder:
            # JITFunction.run is patched for the whole process: another thread's launch is not
            # part of this call.
            return kernel
        try:
            if kernel is None or warmup:
                raise ValueError("not a plain launch")
            device = driver.active.get_current_device()
            binder = self.device_caches[device][4]
            kw = dict(kwargs)
            kw["debug"] = kw.get("debug", self.debug) or tjit.knobs.runtime.debug
            kw["instrumentation_mode"] = tjit.knobs.compilation.instrumentation_mode
            kw["fpsan_homomorphic_casts"] = tjit.knobs.compilation.fpsan_homomorphic_casts
            bound_args, _, _ = binder(*args, **kw)
            g = grid(bound_args) if callable(grid) else grid
            g = tuple(g) + (1,) * (3 - len(g))
            recorded.append((kernel, g, list(bound_args.values())))
        except Exception:
            # The launch itself went through.  These are Triton internals: if they moved, the
            # call still has its normal result and this signature simply gets no plan.
            recorded.append(None)
        return kernel

    tjit.JITFunction.run = run
    try:
        result = call()
    finally:
        tjit.JITFunction.run = orig
    if not recorded or any(r is None for r in recorded):
        return result, None
    rets = list(result[:n_ret])
    if len(result) != n_ret or not all(isinstance(t, torch.Tensor) for t in rets):
        return result, None
    if any(t is x for t in rets for x in tensors) or _share_storage(rets):
        return result, None
    device = tensors[0].device
    plan = _Plan()
    plan.n_out = n_ret
    plan.out_specs = [(tuple(t.shape), t.stride(), t.dtype) for t in rets]
    in_base = {_storage_ptr(t): i for i, t in enumerate(tensors) if t is not None}
    out_base = {_storage_ptr(t): j for j, t in enumerate(rets)}
    in_slot = {id(t): i for i, t in enumerate(tensors) if t is not None}
    out_slot = {id(t): j for j, t in enumerate(rets)}
    scratch_slot = {}
    for kernel, g, vals in recorded:
        slots = []
        for pos, a in enumerate(vals):
            if not isinstance(a, torch.Tensor):
                continue
            if a.device != device:
                return result, None
            view = (tuple(a.shape), a.stride())
            ptr = _storage_ptr(a)
            if id(a) in in_slot:
                slots.append((pos, ("in", in_slot[id(a)])))
            elif id(a) in out_slot:
                slots.append((pos, ("out", out_slot[id(a)])))
            elif ptr in in_base:
                i = in_base[ptr]
                offset = a.storage_offset() - tensors[i].storage_offset()
                whole = offset == 0 and view == (tuple(tensors[i].shape), tensors[i].stride())
                slots.append((pos, ("in", i) if whole else ("view", i, *view, offset)))
            elif ptr in out_base:
                j = out_base[ptr]
                offset = a.storage_offset() - rets[j].storage_offset()
                whole = offset == 0 and view == (tuple(rets[j].shape), rets[j].stride())
                slots.append((pos, ("out", j) if whole else ("outview", j, *view, offset)))
            else:
                k = scratch_slot.get(ptr)
                if k is None:
                    k = scratch_slot[ptr] = len(plan.scratch)
                    plan.scratch.append((a.untyped_storage().nbytes() // a.element_size(), a.dtype))
                elif plan.scratch[k][1] != a.dtype:
                    return result, None
                slots.append((pos, ("scratch", k, *view, a.storage_offset())))
        plan.launches.append((kernel, g, vals, slots))
    index = {}
    for n, (kernel, g, vals, slots) in enumerate(plan.launches):
        for pos, _ in slots:  # the templates must not keep any tensor alive
            vals[pos] = None
        plan.launches[n] = (kernel, g, vals, [(pos, index.setdefault(src, len(index))) for pos, src in slots])
    plan.sources = list(index)
    return result, plan


def _whole(buffer, size, stride, offset):
    """Whether a scratch view is its whole buffer in contiguous order: then it is allocated in
    that shape directly."""
    expected, elements = [], 1
    for dim in reversed(size):
        expected.append(elements)
        elements *= dim
    return offset == 0 and elements == buffer[0] and tuple(reversed(expected)) == tuple(stride)


def _replay(plan, tensors):
    from triton import knobs
    from triton.runtime import driver

    device = tensors[0].device
    outs = [
        torch.empty_strided(size, stride, dtype=dtype, device=device)
        for size, stride, dtype in plan.out_specs
    ]
    # Scratch is fresh per call, like the normal path: two calls in flight (two streams, two
    # threads) must not share a buffer.
    scratch = [None] * len(plan.scratch)
    built = []
    for src in plan.sources:
        kind = src[0]
        if kind == "in":
            built.append(tensors[src[1]])
        elif kind == "out":
            built.append(outs[src[1]])
        elif kind == "scratch":
            k = src[1]
            buffer = plan.scratch[k]
            if scratch[k] is None and _whole(buffer, src[2], src[3], src[4]):
                scratch[k] = torch.empty(src[2], dtype=buffer[1], device=device)
                built.append(scratch[k])
                continue
            if scratch[k] is None:
                scratch[k] = torch.empty(buffer[0], dtype=buffer[1], device=device)
            built.append(scratch[k].as_strided(src[2], src[3], src[4]))
        else:
            base = tensors[src[1]] if kind == "view" else outs[src[1]]
            built.append(base.as_strided(src[2], src[3], base.storage_offset() + src[4]))
    stream = driver.active.get_current_stream(driver.active.get_current_device())
    enter, leave = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
    for kernel, g, template, slots in plan.launches:
        vals = list(template)
        for pos, n in slots:
            vals[pos] = built[n]
        kernel.run(
            g[0], g[1], g[2], stream, kernel.function, kernel.packed_metadata, None, enter, leave, *vals
        )
    return tuple(outs)


_GENERATORS = {}


def _probe_generator(device):
    generator = _GENERATORS.get(device)
    if generator is None:
        generator = _GENERATORS[device] = torch.Generator(device=device)
        generator.manual_seed(0x51A7)
    return generator


def _perturbed(t, k):
    """A copy with the same shape, strides and alignment but different, nonzero contents."""
    c = torch.empty_strided(tuple(t.shape), t.stride(), dtype=t.dtype, device=t.device)
    c.copy_(t)
    if t.is_floating_point():
        # Scaling alone would leave an all-zero tensor (a zero gradient, say) at zero, every
        # output at zero, and any plan at all would then pass the check.
        scale = max(float(t.float().abs().mean()), 1e-2)
        # A private generator: the check must not advance the caller's random stream (a
        # later dropout mask would depend on whether this call hit the cache).
        noise = torch.randn(
            c.shape, generator=_probe_generator(t.device), device=t.device, dtype=torch.float32
        )
        c.mul_(0.75 + 0.03125 * k).add_(noise.to(c.dtype), alpha=0.0625 * scale)
    return c


def _same(a, b, exact):
    if not bool(torch.isfinite(b).all()) or not bool(b.any()):
        return False  # nothing to compare against
    if exact:
        return bool((a == b).all())
    a, b = a.float(), b.float()
    # dQ is accumulated with 16-bit atomics: two normal runs differ by 51-57 dB.  A stale input is far below 40 dB.
    return (a - b).pow(2).sum().item() <= 1e-4 * b.pow(2).sum().item()


def _verified(plan, call_with, tensors, sig, exact_out):
    """Replay must match the normal path on perturbed inputs (twice: fresh buffers each time)."""
    probe = [None if t is None else _perturbed(t, i) for i, t in enumerate(tensors)]
    if signature(probe, sig[1]) != sig:
        return False
    ref = tuple(t.clone() for t in call_with(probe)[: plan.n_out])
    for _ in range(2):
        got = _replay(plan, probe)
        torch.cuda.synchronize(tensors[0].device)
        for j, (a, b) in enumerate(zip(got, ref)):
            if a.shape != b.shape or a.stride() != b.stride() or not _same(a, b, exact=j in exact_out):
                return False
    return True


def run(sig, tensors, call_with, n_ret=3, exact_out=(1, 2)):
    """Serve one call.  call_with(tensors) runs the normal path and returns n_ret tensors."""
    plan = _PLANS.get(sig, False)
    if plan is None or _share_storage(tensors) or _launch_hooked():
        # Shared storage is not part of the signature, and a replay has no launch metadata
        # to hand a hook.
        return call_with(tensors)
    if plan:
        _STATS["hits"] += 1
        return _replay(plan, tensors)
    if torch.cuda.is_current_stream_capturing():
        # Recording checks the plan against the normal path, which reads results back and
        # synchronizes; neither is allowed while a CUDA graph is being captured.  The
        # signature stays undecided for a later call outside the capture.
        return call_with(tensors)
    with _LOCK:
        if len(_PLANS) >= _MAX_PLANS:
            _PLANS.pop(next(iter(_PLANS)))
        result, plan = _record(lambda: call_with(tensors), tensors, n_ret)
        ok = False
        if plan is not None:
            try:
                ok = _verified(plan, call_with, tensors, sig, exact_out)
            except Exception as exc:  # the check must never break a correct normal call
                warnings.warn(
                    f"Gluon launch plan check failed ({type(exc).__name__}: {exc}); using the normal path"
                )
        _PLANS[sig] = plan if ok else None
        _STATS["recorded" if ok else "rejected"] += 1
        return result
