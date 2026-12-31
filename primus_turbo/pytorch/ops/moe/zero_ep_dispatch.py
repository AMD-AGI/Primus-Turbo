###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP ops: ``zero_ep_dispatch`` / ``zero_ep_combine`` with autograd over a ``ZeroEPPool``, and their
split halves. The protocol is described in ``primus_turbo.pytorch.kernels.moe.zero_ep_impl``."""

from typing import Optional

import torch

from primus_turbo.pytorch.kernels.moe.zero_ep_impl import (
    ZeroEPPool,
    ZeroEPRecv,
    ZeroEPTransfer,
    zero_ep_arch,
    zero_ep_available,
    zero_ep_grow_capacity,
    zero_ep_overflow_check,
)

__all__ = [
    "ZeroEPHandle",
    "ZeroEPPool",
    "ZeroEPRecv",
    "ZeroEPTransfer",
    "zero_ep_arch",
    "zero_ep_available",
    "zero_ep_combine",
    "zero_ep_combine_final",
    "zero_ep_combine_post",
    "zero_ep_dispatch",
    "zero_ep_dispatch_post",
    "zero_ep_dispatch_wait",
    "zero_ep_grow_capacity",
    "zero_ep_overflow_check",
]


class ZeroEPHandle:
    """One dispatch through ``zero_ep_dispatch`` and its ``zero_ep_combine``, and their backward."""

    def __init__(self, pool: ZeroEPPool):
        self.pool = pool
        self.transfer: Optional[ZeroEPTransfer] = None  # the dispatch
        self.grad: Optional[ZeroEPTransfer] = None  # its replay, in the backward of the combine
        self.recv: Optional[ZeroEPRecv] = None
        self.differentiable = False
        self.token: Optional[torch.Tensor] = None  # links the two halves of a dispatch or combine


class _ZeroEPDispatchPost(torch.autograd.Function):
    """Queues the dispatch; its backward is the second half of the gradient combine, then releases."""

    @staticmethod
    def forward(ctx, x, probs, topk_idx, handle):
        handle.transfer = handle.pool.dispatch(x, topk_idx, probs)
        ctx.handle = handle
        return x.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        h = ctx.handle
        grad_in, grad_probs = h.pool.combine_final(h.grad)
        h.pool.release(h.grad, h.transfer)
        h.recv = None
        return grad_in, grad_probs, None, None


class _ZeroEPDispatchWait(torch.autograd.Function):
    """Waits for the dispatch; its backward is the first half of the gradient combine."""

    @staticmethod
    def forward(ctx, token, handle):
        pool = handle.pool
        handle.recv = pool.wait(handle.transfer)
        ctx.handle = handle
        return handle.recv.x.view_as(handle.recv.x), pool.permuted_probs(handle.transfer)

    @staticmethod
    def backward(ctx, grad_x, grad_pp):
        h = ctx.handle
        pool = h.pool
        if h.grad is None:
            raise RuntimeError("ZeroEP dispatch backward before the backward of its combine")
        if grad_x is None:
            grad_x = torch.zeros_like(h.recv.x)
        if grad_pp is None:
            grad_pp = torch.zeros(grad_x.size(0), dtype=torch.float32, device=grad_x.device)
        pool.combine_post(
            grad_x.to(pool.dtype).contiguous(),
            h.grad,
            weighted=False,
            grad_permuted_probs=grad_pp.float().contiguous(),
        )
        return grad_x.new_empty(0, dtype=pool.dtype), None


class _ZeroEPCombinePost(torch.autograd.Function):
    """Queues the combine copies; its backward waits for the replayed output gradient."""

    @staticmethod
    def forward(ctx, y, handle):
        ctx.handle = handle
        handle.pool.combine_post(y, handle.transfer, weighted=False)
        return y.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        return ctx.handle.pool.wait(ctx.handle.grad).x, None


class _ZeroEPCombineFinal(torch.autograd.Function):
    """Waits for the partials; its backward replays the routing for the output gradient."""

    @staticmethod
    def forward(ctx, token, handle):
        ctx.handle, ctx.token_dtype = handle, token.dtype
        return handle.pool.combine_final(handle.transfer)

    @staticmethod
    def backward(ctx, grad_out):
        h = ctx.handle
        h.grad = h.pool.replay(grad_out.to(h.pool.dtype).contiguous(), h.transfer)
        return grad_out.new_empty(0, dtype=ctx.token_dtype), None


def zero_ep_dispatch(
    pool: ZeroEPPool,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
):
    """Differentiable dispatch for an expert MLP that applies the probs itself (Megatron style).

    Args:
        pool: every call on the current stream.
        x: [T, hidden] tokens; topk_idx: int64 [T, num_topk] (-1 = no expert); probs: fp32
            [T, num_topk].

    Returns (recv_x, permuted_probs, group_lens, group_offs, handle): recv_x [group_offs[-1], hidden]
    is expert-contiguous, permuted_probs [group_offs[-1]] the prob of each row. Pass the expert output and ``handle`` to ``zero_ep_combine``. In backward, the combine's
    gradient replays the routing and this dispatch's gradient combines the expert-input and
    permuted-prob gradients back, then releases the buffers. Any number of these may be in flight (layers,
    micro-batches); each must be backpropagated, or run under no_grad, for its buffers to return.
    """
    handle = zero_ep_dispatch_post(pool, x, topk_idx, probs)
    return (*zero_ep_dispatch_wait(handle), handle)


def zero_ep_dispatch_post(
    pool: ZeroEPPool,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
) -> ZeroEPHandle:
    """First half of ``zero_ep_dispatch``: queues the copies and returns the handle to pass to
    ``zero_ep_dispatch_wait``. Work issued on the stream in between runs while the tokens move. In
    backward, autograd takes ready nodes latest-created first, so that work's backward (if it is ready by
    then) runs between the two halves of this dispatch's gradient combine, again while the copies move;
    it must not combine through ZeroEP itself.
    """
    handle = ZeroEPHandle(pool)
    if torch.is_grad_enabled() and (x.requires_grad or probs.requires_grad):
        handle.differentiable = True
        handle.token = _ZeroEPDispatchPost.apply(x, probs, topk_idx, handle)
    else:
        handle.transfer = pool.dispatch(x, topk_idx, probs)
    return handle


def zero_ep_dispatch_wait(handle: ZeroEPHandle):
    """Second half of ``zero_ep_dispatch``: returns (recv_x, permuted_probs, group_lens, group_offs)."""
    pool = handle.pool
    if handle.differentiable:
        recv_x, permuted_probs = _ZeroEPDispatchWait.apply(handle.token, handle)
        handle.token = None
    else:
        handle.recv = pool.wait(handle.transfer)
        recv_x, permuted_probs = handle.recv.x, pool.permuted_probs(handle.transfer)
    return recv_x, permuted_probs, handle.recv.group_lens, handle.recv.group_offs


def zero_ep_combine(y: torch.Tensor, handle: ZeroEPHandle) -> torch.Tensor:
    """Sum the expert output rows y (bf16, at least group_offs[-1] rows) of ``handle``'s dispatch
    back to its tokens (unweighted: the experts applied the probs). bf16 [T, hidden]."""
    zero_ep_combine_post(y, handle)
    return zero_ep_combine_final(handle)


def zero_ep_combine_post(y: torch.Tensor, handle: ZeroEPHandle) -> None:
    """First half of ``zero_ep_combine``: reduces y per source token and queues the copies. Work
    issued on the stream before ``zero_ep_combine_final(handle)`` runs while the partials move; no
    other ZeroEP combine of the same pool may start in between. In backward, that work's backward (if it is ready by
    then) runs between the replay of the output gradient and its wait, again while the copies move.
    """
    pool = handle.pool
    if handle.differentiable and torch.is_grad_enabled() and y.requires_grad:
        handle.token = _ZeroEPCombinePost.apply(y, handle)
        return
    if not handle.differentiable and torch.is_grad_enabled() and y.requires_grad:
        raise RuntimeError("zero_ep_combine needs grad through x or probs of its dispatch")
    pool.combine_post(y, handle.transfer, weighted=False)


def zero_ep_combine_final(handle: ZeroEPHandle) -> torch.Tensor:
    """Second half of ``zero_ep_combine``: returns bf16 [T, hidden]."""
    pool = handle.pool
    if handle.token is not None:
        out = _ZeroEPCombineFinal.apply(handle.token, handle)
        handle.token = None
        return out
    out = pool.combine_final(handle.transfer)
    pool.release(handle.transfer)
    handle.recv = None
    handle.differentiable = False
    return out
