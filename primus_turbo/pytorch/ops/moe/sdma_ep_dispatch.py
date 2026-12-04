###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250).

The GPU writes one SDMA copy per (token, expert) row from the token buffer straight into the receiving
rank's expert-contiguous region, so what arrives is already the grouped-GEMM operand: no permute and no
host sync for the row counts. A token routed to several experts of one rank is sent once per expert;
with ``combine=True`` (rows a multiple of 16 bytes) it goes to each other rank once and that rank's
wait copies it into the token's other rows there. The copy engines move the rows between ranks; the
rows a rank sends to itself (16-byte aligned) and those receiver-side copies run on the CUs.

Every call is asynchronous on the current stream and the epochs pipeline::

    d = SdmaEpDispatcher(group, num_experts=256, num_topk=8, hidden=7168, max_tokens=4096)
    d.dispatch(x, topk_idx)                 # epoch 1 starts moving
    for step in ...:
        d.dispatch(x_next, topk_next)       # epoch e + 1 is queued behind nothing on the GPU
        recv = d.wait()                     # oldest unwaited epoch e: rows and group_lens/offs ready
        out = grouped_gemm(recv.x, w, recv.group_lens, recv.group_offs)
        d.consumed(recv.epoch)              # after every reader of recv.x

The receive buffer holds two epochs (by parity), so at most two epochs may be dispatched and not yet
consumed; dispatch of epoch e + 2 waits on the GPU for every rank's consumed(e).

With ``combine=True`` the dispatch also takes the routing probs, and ``combine(y, epoch)`` returns
out[t] = sum_k probs[t, k] * y[row of (t, k)] for this rank's tokens of the epoch: each rank first sums
the outputs of its own experts per source token (CUs), the SDMA engines move those partial rows back in
large blocks, and the source adds the partials of the ranks the token went to::

    e = d.dispatch(x, topk_idx, probs)
    recv = d.wait()
    y = expert_mlp(recv.x, recv.group_lens, recv.group_offs)
    out = d.combine(y, recv.epoch)
    d.consumed(recv.epoch)                  # after combine and every reader of recv.x

Backward reuses the routing of a dispatch e that is not consumed yet: ``replay(grad_out, e)`` (epoch
e + 1) sends the rows of a [T, hidden] tensor exactly where dispatch e sent the same (token, k), and
``combine(grad_y, e + 1, weighted=False, grad_permuted_probs=g)`` sums them back per token and also
returns g of each (token, k) to its source. ``sdma_ep_dispatch`` / ``sdma_ep_combine`` wrap this in
autograd; ``sdma_ep_dispatch_post`` / ``sdma_ep_dispatch_wait`` and ``sdma_ep_combine_post`` /
``sdma_ep_combine_final`` split them so that work issued in between (e.g. a shared expert) runs on the
CUs while the copy engines move the rows.
"""

import os
import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

__all__ = [
    "SdmaEpDispatcher",
    "SdmaEpHandle",
    "SdmaEpRecv",
    "sdma_ep_available",
    "sdma_ep_combine",
    "sdma_ep_combine_final",
    "sdma_ep_combine_post",
    "sdma_ep_dispatch",
    "sdma_ep_dispatch_post",
    "sdma_ep_dispatch_wait",
]


def _module():
    try:
        import primus_turbo.pytorch._C.sdma_ep as module
    except ImportError:
        return None
    return module


def sdma_ep_available() -> bool:
    """Whether this build carries the SDMA dispatch (gfx1250 builds only)."""
    return _module() is not None


@dataclass
class SdmaEpRecv:
    epoch: int
    # [recv_rows, hidden]: rows group_offs[x] .. group_offs[x + 1] belong to local expert x; rows past
    # group_offs[-1] are stale. Valid until consumed(epoch).
    x: torch.Tensor
    group_lens: torch.Tensor  # int64 [num_local_experts], on the device
    group_offs: torch.Tensor  # int64 [num_local_experts + 1], on the device


class SdmaEpDispatcher:
    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_topk: int,
        hidden: int,
        max_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
        num_queues: int = 16,
        recv_rows: Optional[int] = None,
        combine: bool = False,
        stream: bool = False,
        stream_group: int = 1,
    ):
        """
        Args:
            group: the expert-parallel group (one process per GPU, all on this node).
            num_experts: global expert count; rank r owns experts [r * E / R, (r + 1) * E / R).
            max_tokens: upper bound of the tokens of one dispatch on any rank.
            num_queues: SDMA queues of this rank; rows of every expert are split across them.
                Queue i runs on SDMA engine i % 16. Queues sharing an engine add no throughput (the
                engine serves them by priority), so more than 16 queues is slower.
            recv_rows: rows of one receive region. Default: the worst case,
                world * max_tokens * min(num_topk, num_experts / world). An epoch needing more on a
                receiver is not written and sets ``overflowed()``.
            combine: also allocate for ``combine`` (bf16 only): every rank's combine receive buffer
                (2 * world * max_tokens rows plus fp32 prob gradients, uncached) and a partial buffer
                of the same size.
            stream: the queues post the local experts in order and count, per receiver and group
                of ``stream_group`` local experts, the slices landed in ``expert_flags()``, so a
                consumer can start on a group before ``wait`` (see ``counts``). Every row then goes
                by SDMA, once per (token, expert), each queue to one receiver (``num_queues`` a
                multiple of the world size).

        The dispatchers of a process share its SDMA queues: drive all of them from one stream.
        ROCr's own SDMA copies (e.g. non-blocking host-to-device copies) run on the same engines,
        and one waiting on its stream polls its engine, slowing the queue there for as long (5x the
        dispatch time in a DeepSeek-V3 proxy training run): set HSA_ENABLE_SDMA=0 so ROCr copies
        with kernels instead.
        """
        if os.environ.get("HSA_ENABLE_SDMA") != "0":
            warnings.warn(
                "SDMA EP: HSA_ENABLE_SDMA is not 0, so ROCr's copies share the SDMA engines and can stall "
                "the dispatch; see SdmaEpDispatcher",
                stacklevel=2,
            )
        module = _module()
        if module is None:
            raise RuntimeError("primus_turbo was built without the SDMA EP dispatch (gfx1250 only)")
        world, rank = group.size(), group.rank()
        if num_experts % world:
            raise ValueError(f"num_experts {num_experts} is not a multiple of the group size {world}")
        if combine and dtype != torch.bfloat16:
            raise ValueError("combine supports bfloat16 only")
        self.group = group
        self.rank, self.world = rank, world
        self.num_experts, self.num_local_experts = num_experts, num_experts // world
        self.num_topk, self.hidden, self.dtype = num_topk, hidden, dtype
        self.max_tokens = max_tokens
        row_bytes = hidden * torch.empty((), dtype=dtype).element_size()
        if recv_rows is None:
            recv_rows = world * max_tokens * min(num_topk, self.num_local_experts)
        self.recv_rows = recv_rows

        ctrl = module.Dispatcher.ctrl_bytes(world, num_experts, max_tokens, num_topk, combine)
        self._symm = SymmetricMemory(
            group, 2 * recv_rows * row_bytes, signal_pad_size=ctrl, uncached_signal_pad=True
        )
        dev = torch.cuda.current_device()
        self._combine = combine
        self._csymm, self._part, crecv_ptrs, part_ptr = None, None, [], 0
        if combine:
            cbytes = 2 * world * max_tokens * (row_bytes + num_topk * 4)
            self._csymm = SymmetricMemory(group, cbytes, signal_pad_size=0, uncached_buffer=True)
            self._part = torch.empty(cbytes, dtype=torch.uint8, device=dev)
            crecv_ptrs, part_ptr = self._csymm.buffer_ptrs, self._part.data_ptr()
        self._impl = module.Dispatcher(
            rank,
            world,
            num_experts,
            num_topk,
            max_tokens,
            num_queues,
            row_bytes,
            recv_rows,
            self._symm.buffer_ptrs,
            self._symm.signal_pad_ptrs,
            crecv_ptrs,
            part_ptr,
        )
        self.stream, self.stream_group = stream, stream_group
        self._flags = None
        if stream:
            self._impl.set_stream(True, stream_group)
            self._flags = self._impl.expert_flags()
        recv = self._symm.get_buffer(rank, (2, recv_rows, hidden), dtype)
        self._recv = [recv[0], recv[1]]
        self._lens = [torch.zeros(self.num_local_experts, dtype=torch.int64, device=dev) for _ in range(2)]
        self._offs = [
            torch.zeros(self.num_local_experts + 1, dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._tokens = [0, 0]  # token count of the last dispatch of each parity
        self._route = [0, 0]  # routing epoch of the last epoch of each parity
        self._dispatched = 0  # last epoch, dispatch or replay
        self._routed = 0  # last dispatch
        self._waited = 0
        self._combined = 0
        self._combine_posted = None  # (epoch, with prob gradients) between combine_post and combine_final
        self._consumed = 0
        group.barrier()

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, probs: Optional[torch.Tensor] = None) -> int:
        """Queue the dispatch of x [T, hidden] by topk_idx [T, num_topk] (int64; -1 = no expert).

        probs (fp32 [T, num_topk]) are the combine weights, required with ``combine=True``.
        Returns the epoch. ``x``, ``topk_idx`` and ``probs`` must stay unchanged until that epoch's
        ``wait`` has run on the stream.
        """
        if self._dispatched - self._consumed >= 2:
            raise RuntimeError("two epochs are in flight; call consumed() first")
        if self._combine and probs is None:
            raise ValueError("combine=True needs the probs at dispatch")
        self._dispatched = self._routed = e = self._dispatched + 1
        self._tokens[e & 1], self._route[e & 1] = x.size(0), e
        self._impl.dispatch(x, topk_idx, e, probs if self._combine else None)
        return e

    def replay(self, x: torch.Tensor, route_epoch: int) -> int:
        """Queue epoch route_epoch + 1: the rows of x [T, hidden] (T of dispatch route_epoch) go
        where that dispatch sent the same (token, k), into the region of the new epoch's parity.
        route_epoch must be the last epoch, a dispatch, and not consumed. Returns the new epoch;
        ``x`` must stay unchanged until its ``wait`` has run on the stream.
        """
        if route_epoch != self._dispatched or route_epoch != self._routed:
            raise RuntimeError(
                f"replay of {route_epoch}: the last epoch {self._dispatched} is not that dispatch"
            )
        if route_epoch <= self._consumed:
            raise RuntimeError(f"replay of {route_epoch}: already consumed")
        if self._consumed < route_epoch - 1:
            raise RuntimeError(
                f"replay of {route_epoch} reuses the region of {route_epoch - 1}; consume it first"
            )
        if x.size(0) != self._tokens[route_epoch & 1]:
            raise ValueError(
                f"replay of {route_epoch} needs {self._tokens[route_epoch & 1]} rows, got {x.size(0)}"
            )
        self._dispatched = e = route_epoch + 1
        self._route[e & 1] = route_epoch
        self._impl.replay(x, e, route_epoch)
        return e

    def wait(self) -> SdmaEpRecv:
        """Make the current stream wait for the oldest dispatched epoch not yet waited for."""
        if self._waited >= self._dispatched:
            raise RuntimeError("nothing dispatched to wait for")
        self._waited += 1
        e = self._waited
        p = e & 1
        self._impl.wait(e, self._route[p], self._lens[p], self._offs[p])
        return SdmaEpRecv(e, self._recv[p], self._lens[p], self._offs[p])

    def counts(self) -> SdmaEpRecv:
        """``stream=True``: what ``wait`` returns for the oldest epoch not yet waited for, once
        every source's counts are known. The rows of local expert x are there once
        ``expert_flags()[epoch & 1, x // stream_group]`` reaches ``expert_flag_target(epoch)``;
        ``wait`` is still needed afterwards (it then returns at once)."""
        if not self.stream:
            raise RuntimeError("created without stream=True")
        if self._waited >= self._dispatched:
            raise RuntimeError("nothing dispatched to wait for")
        e = self._waited + 1
        p = e & 1
        self._impl.counts(e, self._route[p], self._lens[p], self._offs[p])
        return SdmaEpRecv(e, self._recv[p], self._lens[p], self._offs[p])

    def expert_flags(self) -> torch.Tensor:
        """``stream=True``: int64 [2, num_local_experts // stream_group] on the device, by parity
        of the epoch."""
        if not self.stream:
            raise RuntimeError("created without stream=True")
        return self._flags

    def expert_flag_target(self, epoch: int) -> int:
        """The value ``expert_flags()[epoch & 1]`` reaches once an expert's rows of epoch landed."""
        return self._impl.expert_flag_target(epoch)

    def permuted_probs(self, epoch: int) -> torch.Tensor:
        """fp32 [recv_rows]: the prob of the (token, k) received at each row of a waited dispatch
        (zero past group_offs[-1])."""
        if not self._combine:
            raise RuntimeError("created without combine=True")
        if self._route[epoch & 1] != epoch or epoch > self._waited or epoch <= self._consumed:
            raise RuntimeError(f"permuted_probs({epoch}): not a waited, unconsumed dispatch")
        out = torch.zeros(self.recv_rows, dtype=torch.float32, device=self._recv[0].device)
        self._impl.permuted_probs(epoch, out)
        return out

    def combine(
        self,
        y: torch.Tensor,
        epoch: int,
        weighted: bool = True,
        grad_permuted_probs: Optional[torch.Tensor] = None,
    ):
        """Combine epoch's rows y (bf16, one row per received row, at least group_offs[-1] rows)
        back to this rank's tokens of the epoch's routing: returns bf16 [T, hidden] (zero for a
        token without experts), the probs-weighted sum per token if ``weighted``, else the plain
        sum. With grad_permuted_probs (fp32, one per received row) returns (out, grad_probs), where
        grad_probs [T, num_topk] (fp32) holds each (token, k)'s value (zero for k = -1); every rank
        must pass it or none. Epochs are combined in order, after their ``wait``, on the same
        stream as the other calls.
        """
        self.combine_post(y, epoch, weighted, grad_permuted_probs)
        return self.combine_final(epoch)

    def combine_post(
        self,
        y: torch.Tensor,
        epoch: int,
        weighted: bool = True,
        grad_permuted_probs: Optional[torch.Tensor] = None,
    ) -> None:
        """First half of ``combine``: reduce y per source token and queue the copies. Work issued
        on the stream before ``combine_final(epoch)`` runs while they move; the dispatcher (and
        every dispatcher of this process) must not be used in between."""
        if not self._combine:
            raise RuntimeError("created without combine=True")
        if epoch != self._combined + 1 or epoch > self._waited or self._combine_posted is not None:
            raise RuntimeError(f"combine({epoch}) out of order (last combined {self._combined})")
        self._combine_posted = (epoch, grad_permuted_probs is not None)
        self._impl.combine_post(y, epoch, self._route[epoch & 1], weighted, grad_permuted_probs)

    def combine_final(self, epoch: int):
        """Second half of ``combine``: waits for every rank's partials and returns what ``combine``
        returns."""
        if self._combine_posted is None or self._combine_posted[0] != epoch:
            raise RuntimeError(f"combine_final({epoch}) without its combine_post")
        with_grad = self._combine_posted[1]
        self._combine_posted = None
        self._combined = epoch
        route = self._route[epoch & 1]
        dev = self._recv[0].device
        out = torch.empty(self._tokens[route & 1], self.hidden, dtype=self.dtype, device=dev)
        if not with_grad:
            self._impl.combine_final(epoch, route, out, None)
            return out
        grad_probs = torch.empty(out.size(0), self.num_topk, dtype=torch.float32, device=dev)
        self._impl.combine_final(epoch, route, out, grad_probs)
        return out, grad_probs

    def consumed(self, epoch: int) -> None:
        """Release the receive regions of every epoch up to ``epoch``; call on the stream of their
        last reader (with ``combine=True``, after ``combine(epoch)``)."""
        if epoch <= self._consumed or epoch > self._waited:
            raise RuntimeError(f"consumed({epoch}) out of order (last consumed {self._consumed})")
        if self._combine and epoch > self._combined:
            raise RuntimeError(f"consumed({epoch}) before combine({epoch})")
        self._consumed = epoch
        self._impl.consumed(epoch)

    def overflowed(self) -> bool:
        """Whether some epoch did not fit recv_rows (host sync)."""
        return bool(self._impl.overflow_flag().item())

    def destroy(self) -> None:
        if self._impl is not None:
            torch.cuda.synchronize()
            self.group.barrier()
            self._impl.destroy()
            self._impl = None
            self._symm.destroy(barrier=True)
            if self._csymm is not None:
                self._csymm.destroy(barrier=True)

    def __del__(self):
        if getattr(self, "_impl", None) is not None:
            try:
                self._impl.destroy()
            except Exception:
                pass


class SdmaEpHandle:
    """One dispatch through ``sdma_ep_dispatch`` and its ``sdma_ep_combine``, and their backward."""

    def __init__(self, dispatcher: SdmaEpDispatcher):
        self.dispatcher = dispatcher
        self.epoch = 0  # the dispatch
        self.grad_epoch = 0  # its replay, in the backward of the combine
        self.recv: Optional[SdmaEpRecv] = None
        self.differentiable = False
        self.token: Optional[torch.Tensor] = None  # links the two halves of a dispatch or combine


class _SdmaEpDispatchPost(torch.autograd.Function):
    """Queues the dispatch; its backward is the second half of the gradient combine."""

    @staticmethod
    def forward(ctx, x, probs, topk_idx, handle):
        handle.epoch = handle.dispatcher.dispatch(x, topk_idx, probs)
        ctx.handle = handle
        return x.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        h = ctx.handle
        d = h.dispatcher
        grad_in, grad_probs = d.combine_final(h.grad_epoch)
        d.consumed(h.grad_epoch)
        return grad_in, grad_probs, None, None


class _SdmaEpDispatchWait(torch.autograd.Function):
    """Waits for the dispatch; its backward is the first half of the gradient combine."""

    @staticmethod
    def forward(ctx, token, handle):
        d = handle.dispatcher
        handle.recv = d.wait()
        ctx.handle = handle
        return handle.recv.x.view_as(handle.recv.x), d.permuted_probs(handle.epoch)

    @staticmethod
    def backward(ctx, grad_x, grad_pp):
        h = ctx.handle
        d = h.dispatcher
        if not h.grad_epoch:
            raise RuntimeError("SDMA EP dispatch backward before the backward of its combine")
        if grad_x is None:
            grad_x = torch.zeros_like(h.recv.x)
        if grad_pp is None:
            grad_pp = torch.zeros(d.recv_rows, dtype=torch.float32, device=grad_x.device)
        d.combine_post(
            grad_x.to(d.dtype).contiguous(),
            h.grad_epoch,
            weighted=False,
            grad_permuted_probs=grad_pp.float().contiguous(),
        )
        return grad_x.new_empty(0, dtype=d.dtype), None


class _SdmaEpCombinePost(torch.autograd.Function):
    """Queues the combine copies; its backward waits for the replayed output gradient."""

    @staticmethod
    def forward(ctx, y, handle):
        ctx.handle, ctx.rows = handle, y.size(0)
        handle.dispatcher.combine_post(y, handle.epoch, weighted=False)
        return y.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        recv = ctx.handle.dispatcher.wait()
        return recv.x[: ctx.rows], None


class _SdmaEpCombineFinal(torch.autograd.Function):
    """Waits for the partials; its backward replays the routing for the output gradient."""

    @staticmethod
    def forward(ctx, token, handle):
        ctx.handle, ctx.token_dtype = handle, token.dtype
        return handle.dispatcher.combine_final(handle.epoch)

    @staticmethod
    def backward(ctx, grad_out):
        h = ctx.handle
        d = h.dispatcher
        h.grad_epoch = d.replay(grad_out.to(d.dtype).contiguous(), h.epoch)
        return grad_out.new_empty(0, dtype=ctx.token_dtype), None


def sdma_ep_dispatch(
    dispatcher: SdmaEpDispatcher,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
):
    """Differentiable dispatch for an expert MLP that applies the probs itself (Megatron style).

    Args:
        dispatcher: created with ``combine=True``; every call on the current stream.
        x: [T, hidden] tokens; topk_idx: int64 [T, num_topk] (-1 = no expert); probs: fp32
            [T, num_topk].

    Returns (recv_x, permuted_probs, group_lens, group_offs, handle): recv_x [recv_rows, hidden] is
    expert-contiguous (rows past group_offs[-1] are stale), permuted_probs [recv_rows] the prob of
    each row. Pass the expert output and ``handle`` to ``sdma_ep_combine``. In backward, the
    combine's gradient replays the routing and this dispatch's gradient combines the expert-input
    and permuted-prob gradients back, so the forward of the next dispatch on this dispatcher must
    come after this backward (pipeline parallelism with several micro-batches in flight is not
    supported).
    """
    handle = sdma_ep_dispatch_post(dispatcher, x, topk_idx, probs)
    return (*sdma_ep_dispatch_wait(handle), handle)


def sdma_ep_dispatch_post(
    dispatcher: SdmaEpDispatcher,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
) -> SdmaEpHandle:
    """First half of ``sdma_ep_dispatch``: queues the copies and returns the handle to pass to
    ``sdma_ep_dispatch_wait``. Work issued on the stream in between runs while the tokens move; no
    SDMA EP dispatcher of the process may be used in between. In backward, autograd takes ready
    nodes latest-created first, so that work's backward (if it is ready by then) runs between the
    two halves of this dispatch's gradient combine, again while the copies move.
    """
    handle = SdmaEpHandle(dispatcher)
    if torch.is_grad_enabled() and (x.requires_grad or probs.requires_grad):
        handle.differentiable = True
        handle.token = _SdmaEpDispatchPost.apply(x, probs, topk_idx, handle)
    else:
        handle.epoch = dispatcher.dispatch(x, topk_idx, probs)
    return handle


def sdma_ep_dispatch_wait(handle: SdmaEpHandle):
    """Second half of ``sdma_ep_dispatch``: returns (recv_x, permuted_probs, group_lens, group_offs)."""
    d = handle.dispatcher
    if handle.differentiable:
        recv_x, permuted_probs = _SdmaEpDispatchWait.apply(handle.token, handle)
        handle.token = None
    else:
        handle.recv = d.wait()
        recv_x, permuted_probs = handle.recv.x, d.permuted_probs(handle.epoch)
    return recv_x, permuted_probs, handle.recv.group_lens, handle.recv.group_offs


def sdma_ep_combine(y: torch.Tensor, handle: SdmaEpHandle) -> torch.Tensor:
    """Sum the expert output rows y (bf16, at least group_offs[-1] rows) of ``handle``'s dispatch
    back to its tokens (unweighted: the experts applied the probs). bf16 [T, hidden]."""
    sdma_ep_combine_post(y, handle)
    return sdma_ep_combine_final(handle)


def sdma_ep_combine_post(y: torch.Tensor, handle: SdmaEpHandle) -> None:
    """First half of ``sdma_ep_combine``: reduces y per source token and queues the copies. Work
    issued on the stream before ``sdma_ep_combine_final(handle)`` runs while the partials move; no
    SDMA EP dispatcher of the process may be used in between. In backward, that work's backward (if
    it is ready by then) runs between the replay of the output gradient and its wait, again while
    the copies move.
    """
    d = handle.dispatcher
    if handle.differentiable and torch.is_grad_enabled() and y.requires_grad:
        handle.token = _SdmaEpCombinePost.apply(y, handle)
        return
    if not handle.differentiable and torch.is_grad_enabled() and y.requires_grad:
        raise RuntimeError("sdma_ep_combine needs grad through x or probs of its dispatch")
    d.combine_post(y, handle.epoch, weighted=False)


def sdma_ep_combine_final(handle: SdmaEpHandle) -> torch.Tensor:
    """Second half of ``sdma_ep_combine``: returns bf16 [T, hidden]."""
    d = handle.dispatcher
    if handle.token is not None:
        out = _SdmaEpCombineFinal.apply(handle.token, handle)
        handle.token = None
        return out
    out = d.combine_final(handle.epoch)
    d.consumed(handle.epoch)
    handle.differentiable = False
    return out
