###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A dispatcher that keeps a tuning file, with implementations and a timer the tests control. No GPU.

``python -m tests.pytorch.core.autotune_fakes <commit> <x> <delay s> <result file>`` tunes one call
in a process of its own and writes what happened as JSON: how many timings it ran, the winner and
where it came from (``fresh``, ``disk``, ``memory``).
"""

import json
import sys
import time

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.dispatch import _tune_store as tune_store
from primus_turbo.pytorch.core.dispatch._select import (
    AutoKernelDispatcher,
    BackendEntry,
    KernelBackend,
    TuneCache,
)

TIMES = {}  # kernel ID -> ms the timer reports
PROFILED = []  # the kernel IDs timed by this process, once per timing
DELAY = [0.0]  # seconds every timing takes
CODE = {}  # kernel ID -> the hash of its code; a test edits it to simulate an edited implementation
SELECTOR = ["selector-1"]


def impl(name, backend, takes=None):
    """An implementation named ``name`` of ``backend``: it adds ``x`` into ``out`` when it accumulates."""

    class _Impl(KernelBackend):
        technology = backend

        @staticmethod
        def kernel_id(**kwargs):
            return name

        @staticmethod
        def can_handle(x, **kwargs):
            return takes is None or takes(x)

        @staticmethod
        def execute(x, out=None, accumulate=False, **kwargs):
            if accumulate:
                out.add_(x)
            return name

    _Impl.__name__ = f"Fake[{name}]"
    return _Impl


# The hipBLASLt library kernel, and two Cells of one backend: one for every x, one for x <= 1024 only.
LT = impl("legacy/hipblaslt", BackendType.HIPBLASLT)
WIDE = impl("gemm/fake/bf16_wide_triton", BackendType.TRITON)
NARROW = impl("gemm/fake/bf16_narrow_triton", BackendType.TRITON, takes=lambda x: x <= 1024)
ALL = [LT, WIDE, NARROW]


class FakeDispatcher(AutoKernelDispatcher):
    _backends = {BackendType.HIPBLASLT: BackendEntry(LT), BackendType.TRITON: BackendEntry(WIDE)}
    _cache = TuneCache(64)
    _store = tune_store.TuneStore("fake")
    _tune_pinned = True
    candidates = list(ALL)

    @classmethod
    def make_key(cls, x, accumulate=False, **kwargs):
        return (x, bool(accumulate))

    @classmethod
    def _signature(cls, kwargs, restrict):
        backend = None if restrict is None else restrict.name
        return {"x": kwargs["x"], "accumulate": bool(kwargs.get("accumulate")), "backend": backend}

    @classmethod
    def _device_index(cls, kwargs):
        return 0

    @classmethod
    def _tune_candidates(cls, **kwargs):
        return [c for c in cls.candidates if c.can_handle(**kwargs)]

    @classmethod
    def _pinned_candidates(cls, backend, **kwargs):
        return [c for c in cls._tune_candidates(**kwargs) if c.technology == backend]

    @classmethod
    def _tuning_inputs(cls, kwargs):
        if kwargs.get("accumulate"):
            return {**kwargs, "out": torch.zeros_like(kwargs["out"])}
        return kwargs

    @classmethod
    def _selector_fingerprint(cls):
        return SELECTOR[0]

    @classmethod
    def _impl_fingerprint(cls, impl, kwargs):
        return CODE.get(impl.kernel_id(), "code-1")

    @classmethod
    def _enum_for_impl(cls, impl):
        return impl.technology

    @classmethod
    def profile(cls, backend, **kwargs):
        PROFILED.append(backend.kernel_id())
        backend.execute(**kwargs)  # an accumulating call runs here as it would: on what it is given
        time.sleep(DELAY[0])
        return TIMES.get(backend.kernel_id(), 1.0)


def install(commit="a" * 40):
    """Profiles of a machine that need no GPU; ``commit`` is the Primus-Turbo commit the process says it is."""
    tune_store.turbo_commit = lambda: commit
    tune_store.device_profile = lambda index: ("fakegpu-1cu-00000000", {"arch": "fake", "compute_units": 1})
    tune_store.runtime_profile = lambda: ("hipfake-000000000000", {"torch": torch.__version__})


def reset():
    FakeDispatcher._cache.clear()
    FakeDispatcher.candidates = list(ALL)
    PROFILED.clear()
    TIMES.clear()
    CODE.clear()
    SELECTOR[0] = "selector-1"
    DELAY[0] = 0.0


if __name__ == "__main__":
    commit, x, delay, result = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    install(commit)
    TIMES.update({LT.kernel_id(): 3.0, WIDE.kernel_id(): 2.0, NARROW.kernel_id(): 1.0})
    DELAY[0] = delay
    winner, how = FakeDispatcher._tune({"x": x})
    with open(result, "w") as f:
        json.dump({"winner": winner.kernel_id(), "how": how, "profiled": len(PROFILED)}, f)
