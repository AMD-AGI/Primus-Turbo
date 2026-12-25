###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Helpers of the ``main_grad`` tests (``mxfp6_wgrad_into_``, ``gemm_fp6``, ``mlp_fp6``, ``mlp_proj_fp6`` and
``linear_main_grad`` with ``fuse_bgrad_accum_pattern="megatron"``): ``main_grad`` views of one flat gradient buffer,
the ownership records of a step, and the compile checks (no graph break, no allocation of the buffer's size)."""

import math
from typing import List, Sequence, Tuple

import pytest
import torch

from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950

BF16 = torch.bfloat16
requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 kernels require gfx950"
)
# the two plans the gfx950 tests run: AITER's layout, and the recipe of an MXFP6 forward with MXFP4 dgrad / wgrad on
# FLYDSL_HYBRID GEMMs (the wgrad GEMM is not in AITER's layout, so a store needs an aligned buffer)
GPU_CONFIGS = {
    "aiter": Float6QuantConfig(),
    "recipe": Float6QuantConfig(
        default_backend=BackendType.FLYDSL_HYBRID, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2
    ),
}
ALIGN = 64  # elements: each view of the flat buffer starts on a 64-element boundary (Primus's PARAM_ALIGN)


def slice_of(t: torch.Tensor) -> Tuple[int, int, torch.dtype]:
    """The identity ``core.grad_ownership`` records for a buffer."""
    return (t.data_ptr(), t.numel(), t.dtype)


def flat_views(
    shapes: Sequence[Sequence[int]], pad: int, *, dtype=BF16, device="cuda", fill: float = float("nan")
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """One flat zero buffer with a view per shape, back to back (each on a 64-element boundary) behind ``pad``
    elements, as a distributed optimizer's gradient buffer holds the ``main_grad``s. The views start as ``fill``
    (NaN: an element a store misses stays NaN, so it shows). Returns ``(flat, views)``."""
    offsets, offset = [], pad
    for shape in shapes:
        offsets.append(offset)
        offset += -(-math.prod(shape) // ALIGN) * ALIGN
    flat = torch.zeros(offset, dtype=dtype, device=device)
    views = [flat[o : o + math.prod(s)].view(tuple(s)) for o, s in zip(offsets, shapes)]
    for view in views:
        view.fill_(fill)
    return flat, views


def outside_views_untouched(flat: torch.Tensor, views: Sequence[torch.Tensor]) -> bool:
    """Whether every element of ``flat`` outside the views (the pad, the gaps, the tail) is still the zero it started
    as. Looked at region by region, so a buffer of gigabytes is not copied."""
    spans = sorted(
        (v.storage_offset() - flat.storage_offset(), v.storage_offset() - flat.storage_offset() + v.numel())
        for v in views
    )
    cursor = 0
    for start, stop in spans:
        if start > cursor and bool(flat[cursor:start].any()):
            return False
        cursor = max(cursor, stop)
    return not (cursor < flat.numel() and bool(flat[cursor:].any()))


def fresh_ownership() -> None:
    """Empty the ownership log (two rotations: the producer log, then what it handed on)."""
    grad_ownership.begin_step()
    grad_ownership.begin_step()


def records() -> frozenset:
    """The slices recorded as overwritten since the last ``fresh_ownership`` / ``records`` call."""
    return grad_ownership.begin_step()


def compiled_fullgraph(fn):
    """``fn`` under Inductor with ``fullgraph=True`` (a graph break is an error), from clean dynamo state and counters."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    return torch.compile(fn, backend="inductor", fullgraph=True)


def graph_breaks() -> dict:
    """The graph breaks dynamo has counted since ``compiled_fullgraph`` (an empty dict: none)."""
    return dict(torch._dynamo.utils.counters["graph_break"])


def peak_growth(fn) -> int:
    """How far the allocator's peak rose above its level before ``fn()`` ran (bytes)."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before
