###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import contextlib

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.kernels._dispatch import AutoKernelDispatcher
from primus_turbo.pytorch.core.utils import build_ck, is_gfx950, is_gfx1250

# hipBLASLt's grouped launch reads ``group_lens`` on the host, to cut the operands into one GEMM per group: it waits
# for the stream first (``pre_sync``), or it could read lengths that a queued kernel has yet to write.
HIPBLASLT_WAITS = True


def _rewritten_call():
    """Marks the profile runs below, whose group layout is not the caller's, so a FlyDSL kernel
    tune on the call's own arguments waits for a real call (see ``runtime.rewritten_call``)."""
    try:
        from primus_turbo.common.flydsl.autotune.runtime import rewritten_call
    except ImportError:
        return contextlib.nullcontext()
    return rewritten_call()


def default_grouped_backend(accumulate: bool = False, schedule: str = "static") -> int:
    """The default backend of ``grouped_gemm``'s passes, as a ``BackendType`` value: the FlyDSL Kernel Cells on
    gfx950 and gfx1250, CK elsewhere. ``accumulate`` (a wgrad added into ``out``) is hipBLASLt's where the
    architecture's Cell has no beta=1 epilogue, and ``schedule="work_steal"`` is CK's alone. A shape the default does
    not take falls back through the dispatcher."""
    if schedule == "work_steal":
        return BackendType.CK.value
    if is_gfx1250() or (is_gfx950() and not accumulate):
        return BackendType.FLYDSL.value
    return default_grouped_fp8_backend(accumulate)


def default_grouped_fp8_backend(accumulate: bool = False) -> int:
    """The default backend of the tensorwise and rowwise grouped FP8 GEMMs, as a ``BackendType`` value: CK where it is
    built and can run (it has no beta=1 epilogue and no gfx1250 kernels), else hipBLASLt."""
    return (
        BackendType.CK if build_ck() and not is_gfx1250() and not accumulate else BackendType.HIPBLASLT
    ).value


def _lb_group_lens(group_lens: torch.Tensor, total: int) -> torch.Tensor:
    """Evenly distribute total across num_groups (for tuning only).

    NOTE: This is intentionally workload-agnostic; it is used to stabilize
    profiling for autotune by reducing variance from highly imbalanced groups.
    """
    num_groups = int(group_lens.numel())
    if num_groups <= 0:
        return group_lens
    base, rem = divmod(int(total), num_groups)
    out = torch.full((num_groups,), base, dtype=torch.int64, device=group_lens.device)
    if rem:
        out[:rem] += 1
    return out


def group_offs_from_lens(group_lens: torch.Tensor) -> torch.Tensor:
    """Compute prefix-sum offsets from group lengths."""
    assert group_lens.is_cuda, "group_lens must be on CUDA"

    group_offs = torch.ops.primus_turbo_cpp_extension.grouped_gemm_compute_offs(group_lens)

    return group_offs


class BaseGroupedGEMMKernelDispatcher(AutoKernelDispatcher):
    """Unified grouped-GEMM autotune dispatcher.

    During autotune/tuning, to make profiling more stable, we load-balance
    `group_lens` and use the balanced `group_lens/group_offs` for profiling and
    backend selection (profiling only).

    Subclasses must implement `make_key()` and provide `_backends` / `_cache`.
    """

    @classmethod
    @torch.no_grad()
    def tune(cls, **kwargs):
        """Tune with load-balanced group_lens (profiling only)."""
        key = cls.make_key(**kwargs)

        cached_backend = cls._cache.get(key) if cls._cache is not None else None
        if cached_backend is not None:
            return cached_backend

        a: torch.Tensor = kwargs["a"]
        group_lens: torch.Tensor = kwargs["group_lens"]
        lb_group_lens = _lb_group_lens(group_lens, int(a.size(0)))
        lb_group_offs = group_offs_from_lens(lb_group_lens)

        prof_kwargs = dict(kwargs)
        prof_kwargs["group_lens"] = lb_group_lens
        prof_kwargs["group_offs"] = lb_group_offs
        if kwargs.get("group_offs_out", None) is not None:
            prof_kwargs["group_offs_out"] = lb_group_offs

        best_backend = None
        best_time = float("inf")
        for entry in cls._backends.values():
            if not entry.autotune:
                continue
            if entry.impl.can_handle(**kwargs):
                torch.cuda.synchronize()
                try:
                    with _rewritten_call():
                        cur_time = cls.profile(entry.impl, **prof_kwargs)
                except Exception:
                    cur_time = float("inf")
                finally:
                    torch.cuda.synchronize()
                if cur_time < best_time:
                    best_time = cur_time
                    best_backend = entry.impl

        if best_backend is not None and cls._cache is not None:
            cls._cache.put(key, best_backend)
        return best_backend


class BaseGroupedGEMMVariableKKernelDispatcher(AutoKernelDispatcher):
    """Unified variable-K grouped-GEMM autotune dispatcher.

    During autotune/tuning, we compute `total_k` and load-balance `group_lens`
    accordingly, then use the balanced `group_lens/group_offs` for profiling and
    backend selection (profiling only).

    Subclasses must implement `make_key()` and provide `_backends` / `_cache`.
    """

    @classmethod
    @torch.no_grad()
    def tune(cls, **kwargs):
        """Tune with load-balanced variable-K group_lens (profiling only)."""
        key = cls.make_key(**kwargs)

        cached_backend = cls._cache.get(key) if cls._cache is not None else None
        if cached_backend is not None:
            return cached_backend

        a: torch.Tensor = kwargs["a"]
        b: torch.Tensor = kwargs["b"]
        group_lens: torch.Tensor = kwargs["group_lens"]
        trans_a: bool = kwargs["trans_a"]
        trans_b: bool = kwargs["trans_b"]
        trans_c: bool = kwargs["trans_c"]

        if trans_c:
            lhs = b
            trans_lhs = not trans_b
        else:
            lhs = a
            trans_lhs = trans_a

        total_k = int(lhs.size(0) if trans_lhs else lhs.size(1))
        lb_group_lens = _lb_group_lens(group_lens, total_k)
        lb_group_offs = group_offs_from_lens(lb_group_lens)

        prof_kwargs = dict(kwargs)
        prof_kwargs["group_lens"] = lb_group_lens
        prof_kwargs["group_offs"] = lb_group_offs

        best_backend = None
        best_time = float("inf")
        for entry in cls._backends.values():
            if not entry.autotune:
                continue
            if entry.impl.can_handle(**kwargs):
                torch.cuda.synchronize()
                try:
                    with _rewritten_call():
                        cur_time = cls.profile(entry.impl, **prof_kwargs)
                except Exception:
                    cur_time = float("inf")
                finally:
                    torch.cuda.synchronize()
                if cur_time < best_time:
                    best_time = cur_time
                    best_backend = entry.impl

        if best_backend is not None and cls._cache is not None:
            cls._cache.put(key, best_backend)
        return best_backend
