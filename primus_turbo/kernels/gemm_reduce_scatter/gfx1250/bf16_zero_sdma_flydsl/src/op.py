###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""``zero_gemm_rs`` of production's primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py (cacd0a7a): the
FlyDSL gfx1250 GEMM launch of ``gemm_rs_sdma`` (the kernel files beside this one, copied from
production as gemm_reduce_scatter/gfx1250/bf16_nt_sdma_flydsl copies them) with its copies posted on the SDMA engines by the
GPU through the Zero* pusher (``zero_*.py``, ``c_api.cu``, ``zero/``: the HIP backend's), on the Cell's context instead
of the group's cached workspace and pusher. Left out: ``parts`` (benchmark splits that leave ``out`` wrong);
``assert`` raised as ``ValueError``.

Production's module docstring:

Zero* collective GEMMs for gfx1250: the collective on the SDMA copy engines, posted by the GPU.

Zero: neither a compute unit nor the host moves the collective's data. ``ag_gemm_sdma`` and
``gemm_rs_sdma`` issue their copies from the host (``hipMemcpyBatchAsync`` on a copy stream, gated
on the GEMM's tile counters by ``hipStreamWaitValue64``); here a small kernel ahead of the GEMM on
the current stream writes the SDMA packets into user-mode queues and rings their doorbells, as
ZeroEP does (``csrc/kernels/zero/collective``):

    ``zero_ag_gemm``  ``all_gather(a) @ b.T``: each of ``chunks`` pieces of ``a`` goes to every peer's
                      bank, followed by a FENCE raising the flag ``(src, piece)`` that the GEMM tiles
                      wait for. The GEMM is ``ag_gemm_sdma``'s launch.
    ``zero_gemm_rs``  ``reduce_scatter(a @ b.T)``: each row chunk of the staged peer partials goes to
                      its peer's bank, held in the engine by a POLL_REGMEM until the GEMM's tiles have
                      bumped the chunk's counter by its tile count, so the copy starts as soon as the
                      chunk is written, with no compute unit or command processor waiting. The GEMM
                      is ``gemm_rs_sdma``'s launch.

A join kernel after the GEMM waits until this rank's copies have completed, so the caller may reuse
``a`` and the staging buffer is free once the stream moves on. On every rank, issue all calls on one
group in the same stream order, as for the other fused collective GEMMs. Set ``HSA_ENABLE_SDMA=0``:
ROCr's own SDMA copies share the engines (see ``ZeroEPPool``).

The workspace, epochs and pushes are the HIP backend's (``primus_turbo.pytorch.kernels.zero``), so
the two backends may be mixed on one group.
"""

import torch

from . import ag_gemm_kernel as _ag
from . import gemm_rs_kernel as _rs
from .gemm_nt_tile import EB
from .grouped_gemm_tdm import _as_ptr
from .zero_pusher import DEFAULT_NUM_QUEUES
from .zero_workspace import MAX_CHUNKS, RS_FLAG_REGION

if (RS_FLAG_REGION, MAX_CHUNKS) != (_rs.RS_FLAG_REGION, _ag.MAX_CHUNKS):
    raise ImportError("the FlyDSL kernel and the Zero* workspace disagree on the flag regions")


def zero_gemm_rs(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    chunks: int | None = None,
    num_queues: int = DEFAULT_NUM_QUEUES,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
) -> torch.Tensor:
    """``reduce_scatter(a @ b.T)`` over ``ctx.group``: ``a`` ``[R * M, K]``, ``b`` ``[N, K]``, the result this
    rank's ``[M, N]`` rows of the sum. One launch; ``chunks`` copies per peer (``M`` a multiple of
    ``chunks * tile_m``; None picks ``default_rs_chunks``), each started by its engine as soon as the
    launch has finished that row chunk of every peer."""
    group = ctx.group
    M, N, K, tile_k, out = _rs._check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    if chunks is None:
        chunks = _rs.default_rs_chunks(M, K, tile_m)
    if not 1 <= chunks <= MAX_CHUNKS:
        raise ValueError(f"chunks={chunks} must be in [1, {MAX_CHUNKS}]")
    if M % (chunks * tile_m):
        raise ValueError(f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}")

    pusher = ctx.pusher(_rs.gemm_rs_bank_bytes(M, N, R), num_queues)
    epoch = pusher.begin()
    stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device)
    chunk_rows = M // chunks
    tiles_per_chunk = (R - 1) * (chunk_rows // tile_m) * ((N + tile_n - 1) // tile_n)
    pusher.push(
        stage.data_ptr(),
        M * N * EB,
        chunk_rows * N * EB,
        chunks,
        rank * M * N * EB,
        _rs.RS_FLAG_REGION,
        counter_add=tiles_per_chunk,
    )
    tiles = _rs._tile_constexprs(tile_m, tile_n, tile_k, m_warp, n_warp, group_m, issue_first, lds_cosched)
    # the launch bumps the counters it is given: the gated push's
    counters = pusher.counters(chunks)
    args = (
        _as_ptr(out),
        _as_ptr(stage),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        pusher.bank_addr(rank, epoch),
        pusher.flag_addr(rank, _rs.RS_FLAG_REGION),
        counters.data_ptr(),
        epoch,
        M,
        N,
        K,
        R,
        rank,
        chunks,
        1,
    ) + tiles
    _ag._launch(_rs._launch_rs_sdma, args, 7 + len(tiles))
    pusher.join()
    return out
