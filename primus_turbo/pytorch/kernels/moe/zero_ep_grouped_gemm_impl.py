###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP dispatch + grouped GEMM and grouped GEMM + combine (gfx1250), without autograd.

A placed dispatch (``ZeroEPPool.dispatch(..., chunks=C)``) lands every (token, k)'s row at its row of the
expert-contiguous layout in the receiver's staging buffer and signals each of C chunks of the local experts
as it lands; the FlyDSL grouped GEMM reads that buffer as its A, each m-block once its chunk's words reach
the transfer's generation. For the combine, the GEMM bumps a counter per m-block as its tiles are stored
and the copy engines, held by a POLL on that counter, move the m-block's rows to their (token, k) slots at
the sources while the GEMM goes on; the final sums the K slots of each token.

    t = pool.dispatch(x, topk_idx, probs, chunks=8)
    h, pp = dispatch_gemm(pool, t, w1, trans_b=True)        # [rows, N]: the GEMM, then the join
    y = gemm_combine_post(pool, t, a, w2, trans_b=True)     # hold y until the final
    out = pool.placed_combine_final(t, weighted=False)
    pool.release(t)

The backward building blocks (``replay_gemm``, ``gemm_combine_post`` with ``b_nn``, ``wgrad``) are what
``primus_turbo.pytorch.ops.moe.zero_ep_grouped_gemm`` strings together.
"""

from typing import Optional

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
    GroupedGEMMVariableKFlyDSLBackend,
    grouped_gemm_variable_k_impl,
)
from primus_turbo.pytorch.kernels.moe.zero_ep_impl import (
    ZeroEPPlaced,
    ZeroEPPool,
    ZeroEPTransfer,
)

__all__ = ["dispatch_gemm", "gemm_combine_post", "grouped_gemm", "replay_gemm", "wgrad"]

TILE_N = 256
# m-blocks of <= 128 rows (expert tails) on a 128-row tile with a 3-deep k ring; 4 does not fit the LDS
SHORT_BUFFERS = 3
# gfx1250's 8 XCDs each take 32 consecutive tiles of the GEMM, which then share that XCD's L2
NUM_XCD, XCD_BAND = 8, 32
# Turbo's keyed k-loop: the next k-tile's first fragments read in the barrier window, no stall between WMMAs
HEAD_PIPE, WMMA_B2B = 32, 1


def _out_cols(b: torch.Tensor, b_nn: bool) -> int:
    return b.shape[2] if b_nn else b.shape[1]


def grouped_gemm(
    pool: ZeroEPPool,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    tiles: torch.Tensor,
    info: torch.Tensor,
    b_nn: bool,
    placed: Optional[ZeroEPPlaced] = None,
    counters: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[p] = a[p] @ b[x].T`` (``@ b[x]`` with ``b_nn``) over the m-blocks of a placed layout; with
    ``placed`` (a is its ``x``) each m-block waits for its chunk, with ``counters`` it bumps them."""
    from primus_turbo.flydsl.zero_ep.gfx1250.grouped_gemm_kernel import (
        zero_ep_grouped_gemm_gfx1250,
    )

    if b.size(0) != pool.num_local_experts:
        raise ValueError(
            f"weight of {b.size(0)} experts, the pool has {pool.num_local_experts} local experts"
        )
    gate = {}
    if placed is not None:
        gate = dict(
            chunk_words=placed.chunk_words,
            generation=placed.gen,
            num_ranks=pool.world,
            num_queues=pool.num_queues,
            rank=pool.rank,
        )
    # 2 x 2 waves of 128 x 128 (2-4% over 4 x 2 at the MoE shapes) while a lane per chunk word fits in them
    warps = (2, 2) if pool.world * pool.num_queues <= 2 * 2 * 32 else (4, 2)
    return zero_ep_grouped_gemm_gfx1250(
        a,
        b,
        out,
        tiles,
        info,
        b_nn=b_nn,
        max_chunks=pool.max_chunks,
        max_queues=pool.max_queues,
        counters=counters,
        tile_n=TILE_N,
        m_warp=warps[0],
        n_warp=warps[1],
        short_buffers=SHORT_BUFFERS,
        issue_first=1,
        lds_cosched=-1,
        num_xcd=NUM_XCD,
        xcd_band=XCD_BAND,
        head_pipe=HEAD_PIPE,
        wmma_b2b=WMMA_B2B,
        **gate,
    )


def replay_gemm(pool: ZeroEPPool, transfer: ZeroEPTransfer, b: torch.Tensor, b_nn: bool):
    """The grouped GEMM over the rows of a placed dispatch or replay as they land, then its join, keeping
    the staging buffer (``pool.release_staging(transfer)`` once done with the rows). Returns (out [rows,
    N], permuted probs of a dispatch else None, the placed rows)."""
    placed = pool.placed_recv(transfer)
    out = torch.empty(placed.x.size(0), _out_cols(b, b_nn), dtype=placed.x.dtype, device=placed.x.device)
    grouped_gemm(pool, placed.x, b, out, placed.tiles, placed.info, b_nn, placed=placed)
    pp = pool.placed_join(transfer, release_staging=False)
    return out, pp, placed


def dispatch_gemm(pool: ZeroEPPool, transfer: ZeroEPTransfer, w: torch.Tensor, trans_b: bool = True):
    """Forward of dispatch + grouped GEMM over a placed dispatch: (h [rows, N], permuted probs fp32
    [rows]); the staging buffer goes back after the GEMM."""
    h, pp, _ = replay_gemm(pool, transfer, w, b_nn=not trans_b)
    pool.release_staging(transfer)
    return h, pp


def gemm_combine_post(
    pool: ZeroEPPool,
    transfer: ZeroEPTransfer,
    a: torch.Tensor,
    b: torch.Tensor,
    b_nn: bool,
    grad_permuted_probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """First half of grouped GEMM + combine over the routing of ``transfer`` (its placed dispatch
    joined): queue the counter-gated combine of y, then the GEMM ``y = a @ b`` that bumps the counters.
    Returns y [rows, N], which the pool keeps until ``pool.placed_combine_final(transfer, ...)``: the copy
    engines read it, and the final this rank's own rows."""
    lens, offs, tiles, info = pool.placed_layout(transfer)
    n = _out_cols(b, b_nn)
    if n != pool.hidden:
        raise ValueError(f"the combined rows have {n} columns, the pool's hidden is {pool.hidden}")
    if a.size(0) != transfer.routing.rows:
        raise ValueError(f"{a.size(0)} rows, the dispatch delivered {transfer.routing.rows}")
    y = torch.empty(a.size(0), n, dtype=pool.dtype, device=a.device)
    counters = pool.placed_counters()
    pool.placed_combine_post(
        y, transfer, counters=counters, target=-(-n // TILE_N), grad_permuted_probs=grad_permuted_probs
    )
    grouped_gemm(pool, a, b, y, tiles, info, b_nn, counters=counters)
    return y


def wgrad(
    a: torch.Tensor,
    grad_out: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool,
) -> torch.Tensor:
    """Weight gradient of ``out = a @ w[x].T`` (``trans_b``, w [G, N, K]) or ``a @ w[x]`` (w [G, K, N]) per
    expert-contiguous group: the variable-K grouped GEMM ``a^T @ grad_out`` (transposed for ``trans_b``), on
    the FlyDSL gfx1250 kernel when it takes the shape (2-3.4x the Triton one at the MoE layer's shapes, the
    most under skewed expert loads), else on Triton."""
    if a.size(0) == 0:
        shape = (grad_out.size(1), a.size(1)) if trans_b else (a.size(1), grad_out.size(1))
        return a.new_zeros(group_lens.numel(), *shape)
    kwargs = dict(
        trans_a=True, trans_b=False, trans_c=trans_b, num_cu=None, maybe_pre_sync=False, schedule="static"
    )
    flydsl = GroupedGEMMVariableKFlyDSLBackend.can_handle(a, grad_out, group_lens, group_offs, **kwargs)
    backend = BackendType.FLYDSL if flydsl else BackendType.TRITON
    return grouped_gemm_variable_k_impl(
        a, grad_out, group_lens, group_offs, **kwargs, default_backend=backend.value
    )
