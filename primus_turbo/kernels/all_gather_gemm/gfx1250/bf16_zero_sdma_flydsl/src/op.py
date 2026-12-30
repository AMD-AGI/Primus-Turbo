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

"""``zero_ag_gemm`` of production's primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py (cacd0a7a): the
FlyDSL gfx1250 GEMM launch of ``ag_gemm_sdma`` (the kernel files beside this one, copied from
production as all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl copies them) with its copies posted on the SDMA engines by the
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
from .gemm_nt_tile import EB, resolve_lds_cosched
from .grouped_gemm_tdm import _as_ptr
from .zero_pusher import DEFAULT_NUM_QUEUES
from .zero_workspace import AG_FLAG_REGION, AG_HEAD_FLAG_REGION, MAX_CHUNKS

if (AG_FLAG_REGION, AG_HEAD_FLAG_REGION, MAX_CHUNKS) != (
    _ag.AG_FLAG_REGION,
    _ag.AG_HEAD_FLAG_REGION,
    _ag.MAX_CHUNKS,
):
    raise ImportError("the FlyDSL kernel and the Zero* workspace disagree on the flag regions")


def zero_ag_gemm(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    chunks: int = 2,
    num_queues: int = DEFAULT_NUM_QUEUES,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
    seg_swizzle: int = -1,
) -> torch.Tensor:
    """``all_gather(a) @ b.T`` over ``ctx.group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer (``M`` a multiple of
    ``chunks * tile_m``) over ``num_queues`` SDMA queues. The tile parameters and ``seg_swizzle`` are
    ``ag_gemm_sdma``'s."""
    group = ctx.group
    M, N, K, tile_k, out = _ag._check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    if not 1 <= chunks <= MAX_CHUNKS:
        raise ValueError(f"chunks={chunks} must be in [1, {MAX_CHUNKS}]")
    if (M // tile_m) % chunks:
        raise ValueError(f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}")

    pusher = ctx.pusher(_ag.ag_gemm_sdma_bank_bytes(M, K, R), num_queues)
    epoch = pusher.begin()
    chunk_bytes = M // chunks * K * EB
    pusher.push(a.data_ptr(), 0, chunk_bytes, chunks, rank * M * K * EB, _ag.AG_FLAG_REGION)
    constexprs = (
        M,
        N,
        K,
        R,
        rank,
        chunks,
        0,
        0,
        1,
        1,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
        int(N <= 8192) if seg_swizzle < 0 else int(seg_swizzle),
    )
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        pusher.ws.peer_ptrs.data_ptr(),
        pusher.bank_addr(rank, epoch) - pusher.heaps[rank],
        pusher.bank_addr(rank, epoch),
        pusher.flag_addr(rank, _ag.AG_FLAG_REGION),
        pusher.flag_addr(rank, _ag.AG_HEAD_FLAG_REGION),
        epoch,
    ) + constexprs
    _ag._launch(_ag._launch_ag_gemm_sdma, args, len(constexprs))
    pusher.join()
    return out
