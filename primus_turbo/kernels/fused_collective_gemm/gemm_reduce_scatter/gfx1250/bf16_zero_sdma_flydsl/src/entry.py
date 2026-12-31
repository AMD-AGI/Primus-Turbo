###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of gemm_reduce_scatter/gfx1250/bf16_zero_sdma_flydsl (bound by ``src/bind.py``)::

    ctx = context(group, *, num_queues=None)      # the state of the calls on one process group
    run(ctx, a, b, out, *, chunks=None) -> None   # out [m, n] = reduce_scatter(a @ b.T)
    ctx.release()                                 # collective: frees the heap and the SDMA queues

``a`` ``[ranks * m, k]``, ``b`` ``[n, k]``, ``out`` ``[m, n]`` preallocated: rows ``[rank * m, (rank + 1) * m)`` of the sum over the ranks of ``a @ b.T``; bf16 tensors on the current GPU. Every rank of the group calls ``run`` with the same shapes, in the same order, on the current stream; once
the stream moves past the call ``out`` is complete and ``a`` may be reused. ``chunks``: copies per peer (None: production's ``default_rs_chunks``). Every call this
Cell cannot compute raises ``ValueError`` before anything is enqueued. The first call of a shape compiles the FlyDSL
launch."""

from typing import Optional

from . import zero_device as device
from .op import zero_gemm_rs
from .supports import refusal
from .zero_context import ZeroContext
from .zero_workspace import MAX_CHUNKS

KERNEL = "gemm_reduce_scatter/gfx1250/bf16_zero_sdma_flydsl"
ARCH = "gfx1250"
TILE_M = 256  # the launch's tile_m (production's default)


def context(group, *, num_queues: Optional[int] = None) -> ZeroContext:
    """The context of this Cell's calls on ``group`` (a ``torch.distributed`` process group, one gfx1250 GPU per
    rank). The workspace and the SDMA queues are made by the first call, every rank at once, and grow with the calls
    (collective). ``num_queues``: SDMA queues (None: production's default)."""
    device.check_group(group, ARCH)
    if num_queues is not None and not 1 <= num_queues <= 8:
        raise ValueError(f"num_queues is in [1, 8], not {num_queues}")
    return ZeroContext(group, num_queues)


def run(ctx, a, b, out, *, chunks: Optional[int] = None) -> None:
    device.check_context(ctx)
    ranks = ctx.group.size()
    if not hasattr(a, "shape") or len(a.shape) != 2 or not hasattr(b, "shape") or len(b.shape) != 2:
        raise ValueError("a and b are 2-D torch tensors")
    (rows, k), n = a.shape, b.shape[0]
    if rows % ranks:
        raise ValueError(f"a has {rows} rows, not a multiple of {ranks} ranks")
    m = rows // ranks
    device.check_tensor(a, "a", rows, k)
    device.check_tensor(b, "b", n, k)
    device.check_tensor(out, "out", m, n, operand=False)
    device.check_overlap(out, a, b)
    why = refusal(m, n, k, ranks)
    if why is not None:
        raise ValueError(f"{KERNEL}: {why}")
    if chunks is not None and not (isinstance(chunks, int) and 1 <= chunks <= MAX_CHUNKS):
        raise ValueError(f"chunks is in [1, {MAX_CHUNKS}], not {chunks!r}")
    if m % ((chunks or 1) * TILE_M):
        raise ValueError(f"m={m}: a multiple of chunks * {TILE_M}")
    zero_gemm_rs(ctx, a.contiguous(), b.contiguous(), out=out, chunks=chunks, num_queues=ctx.num_queues)
