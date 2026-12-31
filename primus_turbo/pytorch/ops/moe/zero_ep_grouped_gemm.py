###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP dispatch + grouped GEMM and grouped GEMM + combine with autograd (gfx1250), and their split halves.

``zero_ep_dispatch_grouped_gemm`` runs an expert MLP's first grouped GEMM on the tokens' rows as the copy
engines land them; ``zero_ep_grouped_gemm_combine`` runs the second and sends each m-block of its output
back to the tokens' ranks as soon as it is stored::

    h, pp, group_lens, group_offs, handle = zero_ep_dispatch_grouped_gemm(pool, x, topk_idx, probs, w1)
    a = act(h) * pp[:, None]                                    # the experts apply the probs (Megatron)
    out = zero_ep_grouped_gemm_combine(a, w2, handle)           # [T, hidden]

Backward, per layer: the combine's replays the output gradient as a placed transfer and runs the dgrad
GEMM ``grad_a = dY @ w2`` on its rows as they land, then the wgrad of w2 on them; the dispatch's replays
``x`` (the forward keeps no ``[rows, hidden]`` activation), runs ``grad_X = dh @ w1`` with the
gradient combine moving each m-block as it is stored, and the wgrad of w1 on the replayed rows while
the combine's copies move. The protocol is in ``primus_turbo.pytorch.kernels.moe.zero_ep_grouped_gemm_impl``.
"""

from typing import Optional

import torch

from primus_turbo.pytorch.kernels.moe.zero_ep_grouped_gemm_impl import (
    dispatch_gemm,
    gemm_combine_post,
    replay_gemm,
    wgrad,
)
from primus_turbo.pytorch.kernels.moe.zero_ep_impl import ZeroEPPool, ZeroEPTransfer

__all__ = [
    "ZeroEPGroupedGemmHandle",
    "zero_ep_dispatch_grouped_gemm",
    "zero_ep_dispatch_grouped_gemm_post",
    "zero_ep_dispatch_grouped_gemm_wait",
    "zero_ep_grouped_gemm_combine",
    "zero_ep_grouped_gemm_combine_final",
    "zero_ep_grouped_gemm_combine_post",
]

DEFAULT_CHUNKS = 8


class ZeroEPGroupedGemmHandle:
    """One placed dispatch through ``zero_ep_dispatch_grouped_gemm``, its grouped GEMM + combine, and their
    backward."""

    def __init__(self, pool: ZeroEPPool, chunks: int):
        self.pool, self.chunks = pool, chunks
        self.transfer: Optional[ZeroEPTransfer] = None  # the placed dispatch
        self.x: Optional[torch.Tensor] = None  # between the two halves of the dispatch
        self.differentiable = False
        self.token: Optional[torch.Tensor] = None  # links the two halves of a dispatch or combine
        self.permuted_probs: Optional[torch.Tensor] = (
            None  # the dispatch's, the weights of a weighted combine
        )
        self.weighted = False
        self.y: Optional[torch.Tensor] = (
            None  # the combine's GEMM output, read by the copy engines until the final
        )
        self.grad: Optional[ZeroEPTransfer] = None  # the replay of the output gradient (combine backward)
        self.replay: Optional[ZeroEPTransfer] = None  # the replay of x (dispatch backward)
        self.grad_x: Optional[torch.Tensor] = None  # the dgrad of the dispatch backward, read until the final


class _DispatchPost(torch.autograd.Function):
    """Queues the placed dispatch; its backward is the final of the gradient combine, then releases."""

    @staticmethod
    def forward(ctx, x, probs, topk_idx, handle):
        handle.transfer = handle.pool.dispatch(x, topk_idx, probs, chunks=handle.chunks)
        ctx.handle = handle
        return x.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        h = ctx.handle
        if h.grad_x is None:
            raise RuntimeError("ZeroEP grouped GEMM dispatch: its backward halves out of order")
        grad_x, grad_probs = h.pool.placed_combine_final(h.transfer)
        h.pool.release(h.replay, h.transfer)
        h.grad_x = h.replay = None
        return grad_x, grad_probs, None, None


class _DispatchWait(torch.autograd.Function):
    """The grouped GEMM over the rows as they land, then the join. Its backward replays x, queues the
    gradient combine, runs the dgrad GEMM that releases its m-blocks to it, and the wgrad on the replayed
    rows."""

    @staticmethod
    def forward(ctx, token, x, w, handle, trans_b):
        h, pp = dispatch_gemm(handle.pool, handle.transfer, w, trans_b)
        ctx.handle, ctx.trans_b, ctx.token_dtype = handle, trans_b, token.dtype
        ctx.save_for_backward(x, w)
        return h, pp

    @staticmethod
    def backward(ctx, grad_h, grad_pp):
        hd = ctx.handle
        pool, t = hd.pool, hd.transfer
        x, w = ctx.saved_tensors
        need_in, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        rows = t.routing.rows
        if grad_h is None:
            grad_h = torch.zeros(
                rows, w.shape[1] if ctx.trans_b else w.shape[2], dtype=pool.dtype, device=w.device
            )
        grad_h = grad_h.to(pool.dtype).contiguous()
        if need_w:
            # first, so the rows of x land while the dgrad GEMM runs; all on the copy engines, as
            # nothing waits on them before the wgrad
            hd.replay = pool.replay(x, t, chunks=1, cu_local=False)
        if need_in:
            if grad_pp is None:
                grad_pp = torch.zeros(rows, dtype=torch.float32, device=w.device)
            hd.grad_x = gemm_combine_post(
                pool, t, grad_h, w, b_nn=ctx.trans_b, grad_permuted_probs=grad_pp.float().contiguous()
            )
        grad_w = None
        if need_w:
            lens, offs, _, _ = pool.placed_layout(t)
            placed = pool.placed_recv(hd.replay)
            pool.placed_join(hd.replay, release_staging=False)
            grad_w = wgrad(placed.x, grad_h, lens, offs, ctx.trans_b)
            pool.release_staging(hd.replay)
        if not need_in:
            # no gradient combine, no _DispatchPost backward: the buffers go now
            pool.release(hd.replay, t)
            hd.replay = None
        token_grad = grad_h.new_empty(0, dtype=ctx.token_dtype) if need_in else None
        return token_grad, None, grad_w, None, None


class _CombinePost(torch.autograd.Function):
    """Queues the counter-gated combine and runs the grouped GEMM that releases it; its backward runs the
    dgrad GEMM on the replayed output gradient as it lands, then the wgrad."""

    @staticmethod
    def forward(ctx, a, w, pp, handle, trans_b):
        handle.y = gemm_combine_post(handle.pool, handle.transfer, a.contiguous(), w, b_nn=not trans_b)
        ctx.handle, ctx.trans_b, ctx.weighted = handle, trans_b, handle.weighted
        ctx.save_for_backward(a, w, pp)
        return a.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        hd = ctx.handle
        pool = hd.pool
        a, w, pp = ctx.saved_tensors
        if hd.grad is None:
            raise RuntimeError("ZeroEP grouped GEMM combine: its backward halves out of order")
        grad_a, _, placed = replay_gemm(pool, hd.grad, w, b_nn=ctx.trans_b)
        grad_pp, a_w = None, a
        if ctx.weighted:
            # out[t] = sum_k p[t, k] y[(t, k)]: dY = p dY', grad_a = p (dY' @ w), grad_p = <dY', y> = <dY' @ w, a>
            grad_pp = (grad_a.float() * a.float()).sum(1)
            grad_a = (grad_a.float() * pp[:, None]).to(a.dtype)
            a_w = (a.float() * pp[:, None]).to(a.dtype)
        grad_w = None
        if ctx.needs_input_grad[1]:
            lens, offs, _, _ = pool.placed_layout(hd.transfer)
            grad_w = wgrad(a_w.contiguous(), placed.x, lens, offs, ctx.trans_b)
        pool.release_staging(hd.grad)
        pool.release(hd.grad)
        hd.grad = None
        return grad_a, grad_w, grad_pp, None, None


class _CombineFinal(torch.autograd.Function):
    """Sums the K slots of each token; its backward replays the output gradient as a placed transfer."""

    @staticmethod
    def forward(ctx, token, handle):
        ctx.handle, ctx.token_dtype = handle, token.dtype
        out = handle.pool.placed_combine_final(handle.transfer, weighted=handle.weighted)
        handle.y = None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        h = ctx.handle
        h.grad = h.pool.replay(grad_out.to(h.pool.dtype).contiguous(), h.transfer, chunks=h.chunks)
        return grad_out.new_empty(0, dtype=ctx.token_dtype), None


def zero_ep_dispatch_grouped_gemm(
    pool: ZeroEPPool,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
    w1: torch.Tensor,
    trans_b: bool = True,
    chunks: int = DEFAULT_CHUNKS,
):
    """Dispatch x to the experts and run ``h = x_perm @ w1[e].T`` (``@ w1[e]`` without ``trans_b``) on
    each row as it lands (gfx1250, bf16, hidden a multiple of 128 elements).

    Args:
        pool: every call on the current stream.
        x: [T, hidden] tokens; topk_idx: int64 [T, num_topk] (-1 = no expert); probs: fp32 [T, num_topk].
        w1: [num_local_experts, N, hidden] (``trans_b``) or [num_local_experts, hidden, N], as
            ``turbo.ops.grouped_gemm``.
        chunks: the local experts are released to the GEMM in this many chunks of rows (1 .. 8).

    Returns (h, permuted_probs, group_lens, group_offs, handle): h [group_offs[-1], N] expert-contiguous (rows
    group_offs[e] .. group_offs[e + 1] belong to local expert e, the layout of ``zero_ep_dispatch``'s
    recv_x), permuted_probs fp32 the prob of each row. Pass the experts' second GEMM operand and
    ``handle`` to ``zero_ep_grouped_gemm_combine``. Each handle must be backpropagated, or run under
    no_grad, for its buffers to return.
    """
    handle = zero_ep_dispatch_grouped_gemm_post(pool, x, topk_idx, probs, chunks)
    return (*zero_ep_dispatch_grouped_gemm_wait(handle, w1, trans_b), handle)


def zero_ep_dispatch_grouped_gemm_post(
    pool: ZeroEPPool,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
    chunks: int = DEFAULT_CHUNKS,
) -> ZeroEPGroupedGemmHandle:
    """First half of ``zero_ep_dispatch_grouped_gemm``: queues the placed dispatch. Work issued before
    ``zero_ep_dispatch_grouped_gemm_wait`` runs while the rows move (it must not combine through ZeroEP);
    nothing may write ``x`` until the wait."""
    handle = ZeroEPGroupedGemmHandle(pool, chunks)
    handle.x = x
    if torch.is_grad_enabled() and (x.requires_grad or probs.requires_grad):
        handle.token = _DispatchPost.apply(x, probs, topk_idx, handle)
    else:
        handle.transfer = pool.dispatch(x, topk_idx, probs, chunks=chunks)
    return handle


def zero_ep_dispatch_grouped_gemm_wait(
    handle: ZeroEPGroupedGemmHandle, w1: torch.Tensor, trans_b: bool = True
):
    """Second half of ``zero_ep_dispatch_grouped_gemm``: returns (h, permuted_probs, group_lens, group_offs)."""
    pool = handle.pool
    x, handle.x = handle.x, None
    if torch.is_grad_enabled() and (handle.token is not None or w1.requires_grad):
        handle.differentiable = True
        token = handle.token if handle.token is not None else x.new_empty(0)
        h, pp = _DispatchWait.apply(token, x, w1, handle, trans_b)
        handle.token = None
    else:
        h, pp = dispatch_gemm(pool, handle.transfer, w1, trans_b)
    handle.permuted_probs = pp
    lens, offs, _, _ = pool.placed_layout(handle.transfer)
    return h, pp, lens, offs


def zero_ep_grouped_gemm_combine(
    a: torch.Tensor,
    w2: torch.Tensor,
    handle: ZeroEPGroupedGemmHandle,
    trans_b: bool = True,
    weighted: bool = False,
) -> torch.Tensor:
    """Run ``y = a @ w2[e].T`` (``@ w2[e]`` without ``trans_b``) over the rows of ``handle``'s dispatch and
    sum each token's rows back at its rank as their m-blocks are stored: bf16 [T, hidden], summed in fp32
    in order of k. ``weighted``: weighted by the dispatch's probs (then the probs' gradient flows through
    the combine too), else the plain sum (the experts applied the probs). w2 is [num_local_experts,
    hidden, K] (``trans_b``) or [num_local_experts, K, hidden]."""
    zero_ep_grouped_gemm_combine_post(a, w2, handle, trans_b, weighted)
    return zero_ep_grouped_gemm_combine_final(handle)


def zero_ep_grouped_gemm_combine_post(
    a: torch.Tensor,
    w2: torch.Tensor,
    handle: ZeroEPGroupedGemmHandle,
    trans_b: bool = True,
    weighted: bool = False,
) -> None:
    """First half of ``zero_ep_grouped_gemm_combine``: queues the combine and runs the GEMM. Work issued
    before ``zero_ep_grouped_gemm_combine_final(handle)`` runs while the last rows move; no other ZeroEP
    combine of the same pool may start in between."""
    pool = handle.pool
    handle.weighted = weighted
    pp = handle.permuted_probs if weighted else None
    if torch.is_grad_enabled() and (
        a.requires_grad or w2.requires_grad or (pp is not None and pp.requires_grad)
    ):
        if not handle.differentiable:
            raise RuntimeError(
                "zero_ep_grouped_gemm_combine needs grad through x, probs or w1 of its dispatch"
            )
        handle.token = _CombinePost.apply(a, w2, pp, handle, trans_b)
        return
    handle.y = gemm_combine_post(pool, handle.transfer, a.contiguous(), w2, b_nn=not trans_b)


def zero_ep_grouped_gemm_combine_final(handle: ZeroEPGroupedGemmHandle) -> torch.Tensor:
    """Second half of ``zero_ep_grouped_gemm_combine``: returns bf16 [T, hidden]."""
    pool = handle.pool
    if handle.token is not None:
        out = _CombineFinal.apply(handle.token, handle)
        handle.token = None
        return out
    out = pool.placed_combine_final(handle.transfer, weighted=handle.weighted)
    handle.y = None
    if not handle.differentiable:
        pool.release(handle.transfer)
    return out
