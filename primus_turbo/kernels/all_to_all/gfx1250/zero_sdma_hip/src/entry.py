###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of all_to_all/gfx1250/zero_sdma_hip (bound by ``src/bind.py``)::

    ctx = context(group, *, num_queues=None, bank_cap=None)   # the state of the calls on one process group
    run(ctx, x, out, *, chunks=None, mode=None) -> None                  # out [ranks * m, n]: block src from rank src (all_to_all of x [ranks * m, n])
    ctx.symmetric_empty(shape, dtype)            # a buffer every rank maps: an out in it takes the one-hop path
    ctx.release()                                # collective: frees the heaps and the SDMA queues

``x`` ``[ranks * m, n]`` (row block ``d`` for rank ``d``), ``out`` ``[ranks * m, n]`` preallocated (block ``src`` from rank ``src``), of one dtype (moved as bytes), on the current GPU, contiguous. ``chunks``: pieces per peer (None: production's ``default_chunks``); ``mode`` ``push`` (None) or ``pull``: the two-hop path. Every rank of the group calls ``run`` with the same shapes, in the same order, on the current stream; once
the stream moves past the call ``out`` is complete and ``x`` may be reused. Every call this Cell cannot compute
raises ``ValueError`` before anything is enqueued."""

from typing import Optional

import torch

from . import device
from .context_coll import CollectiveContext
from .op import zero_all_to_all
from .workspace import MAX_CHUNKS

KERNEL = "all_to_all/gfx1250/zero_sdma_hip"
ARCH = "gfx1250"
DTYPES = (torch.bfloat16, torch.float32, torch.uint8)


def context(group, *, num_queues: Optional[int] = None, bank_cap: Optional[int] = None) -> CollectiveContext:
    """The context of this Cell's calls on ``group`` (a ``torch.distributed`` process group of 1 to 8 ranks, one
    GPU each). The workspace and the SDMA queues are made by the first call, every rank at once, and grow with the
    calls (collective). ``num_queues``: SDMA queues (None: production's default); ``bank_cap``: the most bank bytes
    one segment of a call uses (None: production's 1 GiB)."""
    device.check_group(group, ARCH)
    if num_queues is not None and not 1 <= num_queues <= 8:
        raise ValueError(f"num_queues is in [1, 8], not {num_queues}")
    if bank_cap is not None and bank_cap < 1 << 20:
        raise ValueError(f"bank_cap is at least 1 MiB, not {bank_cap}")
    return CollectiveContext(group, num_queues, bank_cap)


def _check_chunks(chunks):
    if chunks is not None and not (isinstance(chunks, int) and 1 <= chunks <= MAX_CHUNKS):
        raise ValueError(f"chunks is in [1, {MAX_CHUNKS}], not {chunks!r}")


def _check(x, out, x_rows, out_rows):
    for t, name, rows in ((x, "x", x_rows), (out, "out", out_rows)):
        if not isinstance(t, torch.Tensor) or t.dim() != 2:
            raise ValueError(f"{name} is a 2-D torch tensor")
        if not t.is_cuda or t.get_device() != torch.cuda.current_device():
            raise ValueError(f"{name} is on the current GPU")
        if t.dtype not in DTYPES or t.dtype != x.dtype:
            raise ValueError(f"{name} is one of {sorted(map(str, DTYPES))}, as x")
        if not t.is_contiguous():
            raise ValueError(f"{name} is contiguous")
        if rows is not None and t.shape[0] != rows:
            raise ValueError(f"{name} has {rows} rows, not {t.shape[0]}")
    if out.shape[1] != x.shape[1]:
        raise ValueError("x and out have the same columns")


def run(ctx, x, out, *, chunks: Optional[int] = None, mode: Optional[str] = None) -> None:
    device.check_context(ctx)
    _check_chunks(chunks)
    R = ctx.group.size()
    _check(x, out, None, x.shape[0] if isinstance(x, torch.Tensor) and x.dim() == 2 else None)
    if x.shape[0] % R:
        raise ValueError(f"x has {x.shape[0]} rows, not a multiple of {R} ranks")
    zero_all_to_all(ctx, x, out=out, chunks=chunks, num_queues=ctx.num_queues, mode=mode)
