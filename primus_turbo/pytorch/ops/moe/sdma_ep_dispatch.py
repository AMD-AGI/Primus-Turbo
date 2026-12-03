###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250).

The GPU writes one SDMA copy per (token, expert) row from the token buffer straight into the receiving
rank's expert-contiguous region, so what arrives is already the grouped-GEMM operand: no permute, no
host sync for the row counts, and no CU moves payload bytes. A token routed to several experts of one
rank is sent once per expert.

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
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

__all__ = ["SdmaEpDispatcher", "SdmaEpRecv", "sdma_ep_available"]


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
                (2 * world * max_tokens rows, uncached) and a partial-row buffer of the same size.
        """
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
            self._csymm = SymmetricMemory(
                group, 2 * world * max_tokens * row_bytes, signal_pad_size=0, uncached_buffer=True
            )
            self._part = torch.empty(2 * world * max_tokens, hidden, dtype=dtype, device=dev)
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
        recv = self._symm.get_buffer(rank, (2, recv_rows, hidden), dtype)
        self._recv = [recv[0], recv[1]]
        self._lens = [torch.zeros(self.num_local_experts, dtype=torch.int64, device=dev) for _ in range(2)]
        self._offs = [
            torch.zeros(self.num_local_experts + 1, dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._tokens = [0, 0]  # token count of the last epoch of each parity
        self._dispatched = 0
        self._waited = 0
        self._combined = 0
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
        self._dispatched += 1
        self._tokens[self._dispatched & 1] = x.size(0)
        self._impl.dispatch(x, topk_idx, self._dispatched, probs if self._combine else None)
        return self._dispatched

    def wait(self) -> SdmaEpRecv:
        """Make the current stream wait for the oldest dispatched epoch not yet waited for."""
        if self._waited >= self._dispatched:
            raise RuntimeError("nothing dispatched to wait for")
        self._waited += 1
        e = self._waited
        p = e & 1
        self._impl.wait(e, self._lens[p], self._offs[p])
        return SdmaEpRecv(e, self._recv[p], self._lens[p], self._offs[p])

    def combine(self, y: torch.Tensor, epoch: int) -> torch.Tensor:
        """Combine epoch's expert outputs y (bf16, one row per received row, at least
        group_offs[-1] rows) back to this rank's tokens: returns bf16 [T, hidden] for the T tokens
        of that dispatch (zero for a token without experts). Epochs are combined in order, after
        their ``wait``, on the same stream as the other calls.
        """
        if not self._combine:
            raise RuntimeError("created without combine=True")
        if epoch != self._combined + 1 or epoch > self._waited:
            raise RuntimeError(f"combine({epoch}) out of order (last combined {self._combined})")
        self._combined = epoch
        out = torch.empty(self._tokens[epoch & 1], self.hidden, dtype=self.dtype, device=y.device)
        self._impl.combine(y, epoch, out)
        return out

    def consumed(self, epoch: int) -> None:
        """Release epoch's receive region; call on the stream of its last reader (with
        ``combine=True``, after ``combine(epoch)``)."""
        if epoch != self._consumed + 1 or epoch > self._waited:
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
