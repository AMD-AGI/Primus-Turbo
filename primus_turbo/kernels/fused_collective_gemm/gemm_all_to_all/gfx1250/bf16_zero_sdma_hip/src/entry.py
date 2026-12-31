###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of gemm_all_to_all/gfx1250/bf16_zero_sdma_hip (bound by ``src/bind.py``)::

    ctx = context(group, *, num_queues=None)      # the state of the calls on one process group
    run(ctx, a, b, out, *, chunks=None) -> None   # out [ranks * m, n] = all_to_all(a @ b.T)
    ctx.release()                                 # collective: frees the heap and the SDMA queues

``a`` ``[m, k]`` this rank's rows, ``b`` ``[ranks * n, k]`` (row block ``d`` makes the columns bound for rank ``d``),
``out`` ``[ranks * m, n]`` preallocated: rank ``src``'s ``(a @ b.T)[:, rank * n:(rank + 1) * n]`` at row ``src * m``
(Ulysses: qkv_proj on this rank's sequence -> the full sequence for this rank's heads); bf16 tensors on the current
GPU. Every rank of the group calls ``run`` with the same shapes, in the same
order, on the current stream; once the stream moves past the call ``out`` is complete and ``a`` may be reused.
``chunks``: copies per peer (None: production's ``default_gemm_a2a_chunks``). Every call this Cell cannot compute raises ``ValueError`` before
anything is enqueued."""

from typing import Optional

from . import device
from .context import ZeroContext
from .gemm_tile import gemm_tiles
from .op import zero_gemm_a2a
from .workspace import MAX_CHUNKS

KERNEL = "gemm_all_to_all/gfx1250/bf16_zero_sdma_hip"
ARCH = "gfx1250"


def context(group, *, num_queues: Optional[int] = None) -> ZeroContext:
    """The context of this Cell's calls on ``group`` (a ``torch.distributed`` process group of 1 to 8 ranks, one
    GPU each, the current one this rank's). The workspace and the SDMA queues are made by the first call, every
    rank at once, and grow with the calls (collective). ``num_queues``: SDMA queues (None: one per peer, each on
    the engine of its link)."""
    device.check_group(group, ARCH)
    if num_queues is not None and not 1 <= num_queues <= 16:
        raise ValueError(f"num_queues is in [1, 16], not {num_queues}")
    return ZeroContext(group, num_queues)


def run(ctx, a, b, out, *, chunks: Optional[int] = None) -> None:
    device.check_context(ctx)
    ranks = ctx.group.size()
    if not hasattr(a, "shape") or len(a.shape) != 2 or not hasattr(b, "shape") or len(b.shape) != 2:
        raise ValueError("a and b are 2-D torch tensors")
    (m, k), rows_b = a.shape, b.shape[0]
    if rows_b % ranks:
        raise ValueError(f"b has {rows_b} rows, not a multiple of {ranks} ranks")
    n = rows_b // ranks
    device.check_tensor(a, "a", m, k)
    device.check_tensor(b, "b", rows_b, k)
    device.check_tensor(out, "out", ranks * m, n, operand=False)
    device.check_overlap(out, a, b)
    tile_m = gemm_tiles()[0][0]
    if chunks is not None and not (isinstance(chunks, int) and 1 <= chunks <= MAX_CHUNKS):
        raise ValueError(f"chunks is in [1, {MAX_CHUNKS}], not {chunks!r}")
    if min(m, n, k) < 1 or m % ((chunks or 1) * tile_m) or n % 2 or k % 8:
        raise ValueError(
            f"m a multiple of chunks * {tile_m}, n even, k a multiple of 8 (m={m}, n={n}, k={k}, chunks={chunks})"
        )
    if ranks * m >= 1 << 31 or rows_b >= 1 << 31:
        raise ValueError("too large")
    zero_gemm_a2a(ctx, a, b, out=out, chunks=chunks, num_queues=ctx.num_queues)
