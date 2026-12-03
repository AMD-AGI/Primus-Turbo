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
        """
        module = _module()
        if module is None:
            raise RuntimeError("primus_turbo was built without the SDMA EP dispatch (gfx1250 only)")
        world, rank = group.size(), group.rank()
        if num_experts % world:
            raise ValueError(f"num_experts {num_experts} is not a multiple of the group size {world}")
        self.group = group
        self.rank, self.world = rank, world
        self.num_experts, self.num_local_experts = num_experts, num_experts // world
        self.num_topk, self.hidden, self.dtype = num_topk, hidden, dtype
        self.max_tokens = max_tokens
        row_bytes = hidden * torch.empty((), dtype=dtype).element_size()
        if recv_rows is None:
            recv_rows = world * max_tokens * min(num_topk, self.num_local_experts)
        self.recv_rows = recv_rows

        ctrl = module.Dispatcher.ctrl_bytes(world, num_experts)
        self._symm = SymmetricMemory(
            group, 2 * recv_rows * row_bytes, signal_pad_size=ctrl, uncached_signal_pad=True
        )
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
        )
        recv = self._symm.get_buffer(rank, (2, recv_rows, hidden), dtype)
        self._recv = [recv[0], recv[1]]
        dev = torch.cuda.current_device()
        self._lens = [torch.zeros(self.num_local_experts, dtype=torch.int64, device=dev) for _ in range(2)]
        self._offs = [
            torch.zeros(self.num_local_experts + 1, dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._dispatched = 0
        self._waited = 0
        self._consumed = 0
        group.barrier()

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor) -> int:
        """Queue the dispatch of x [T, hidden] by topk_idx [T, num_topk] (int64; -1 = no expert).

        Returns the epoch. ``x`` and ``topk_idx`` must stay unchanged until that epoch's ``wait``
        has run on the stream.
        """
        if self._dispatched - self._consumed >= 2:
            raise RuntimeError("two epochs are in flight; call consumed() first")
        self._dispatched += 1
        self._impl.dispatch(x, topk_idx, self._dispatched)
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

    def consumed(self, epoch: int) -> None:
        """Release epoch's receive region; call on the stream of its last reader."""
        if epoch != self._consumed + 1 or epoch > self._waited:
            raise RuntimeError(f"consumed({epoch}) out of order (last consumed {self._consumed})")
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

    def __del__(self):
        if getattr(self, "_impl", None) is not None:
            try:
                self._impl.destroy()
            except Exception:
                pass
