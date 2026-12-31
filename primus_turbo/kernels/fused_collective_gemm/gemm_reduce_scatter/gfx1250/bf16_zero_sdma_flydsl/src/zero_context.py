###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The state of this Cell's calls on one process group, as an explicit context (README rule 7): the group's
Zero* workspace (a symmetric heap: flag regions and two banks) and its SDMA pusher (the posters, their queues,
the call epochs, the tile counters). Production keeps them in module-level caches per group name
(``get_zero_workspace``, ``get_zero_pusher`` of primus_turbo/pytorch/kernels/zero at cacd0a7a); here the caller
creates a context, passes it to every call and releases it. ``workspace`` and ``pusher`` are production's
functions on the context, with production's rules for growing the heap and replacing the pusher.

Creating, growing and releasing are collective: every rank of the group, in the same order, outside CUDA graph
capture. Two contexts of one group are two heaps and two pushers, independent of each other."""

from typing import Optional

import torch
import torch.distributed as dist

from .zero_pusher import DEFAULT_NUM_QUEUES, ZeroPusher, _no_capture, default_num_queues
from .zero_runtime import arch as _arch
from .zero_workspace import ZeroWorkspace


class ZeroContext:
    def __init__(self, group: dist.ProcessGroup, num_queues: Optional[int] = DEFAULT_NUM_QUEUES):
        self.group = group
        # SDMA queues of the pusher (None: production's default for the architecture)
        self.num_queues = num_queues
        self._workspace: Optional[ZeroWorkspace] = None
        self._pusher: Optional[ZeroPusher] = None
        self.released = False

    def _check(self) -> None:
        if self.released:
            raise ValueError("this context has been released")

    def workspace(self, bank_bytes: int) -> ZeroWorkspace:
        """The context's workspace, regrown (collectively, outside graph capture) when a bank is too small
        (production's ``get_zero_workspace``)."""
        self._check()
        ws = self._workspace
        if ws is not None and ws.bank_bytes >= bank_bytes:
            return ws
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"the Zero* GEMM workspace needs {bank_bytes} bytes per bank but has "
                f"{0 if ws is None else ws.bank_bytes}; run one eager step before CUDA graph capture"
            )
        old = ws
        # grow geometrically; allocate before freeing, since a heap that reuses just-freed memory cannot
        # be exported over IPC
        ws = ZeroWorkspace(self.group, max(bank_bytes, 0 if old is None else 2 * old.bank_bytes))
        if old is not None:
            old.destroy()
        self._workspace = ws
        return ws

    def pusher(self, bank_bytes: int, num_queues: Optional[int] = DEFAULT_NUM_QUEUES) -> ZeroPusher:
        """The context's pusher over a workspace of at least ``bank_bytes`` per bank (production's
        ``get_zero_pusher``)."""
        self._check()
        if num_queues is None:
            num_queues = default_num_queues(self.group.size())
        ws = self.workspace(bank_bytes)
        old = self._pusher
        if old is not None and not old._destroyed and old.ws is ws and old.num_queues == num_queues:
            return old
        _no_capture("their SDMA queues")
        # gfx1250: the old queues go back first (a refused new pusher leaves the old one destroyed, its epoch
        # and counters still carried over by the next).
        if old is not None and _arch() != "gfx950":
            old.destroy()
        pusher = ZeroPusher(ws, num_queues)
        # Same heap, new queue count: keep the epoch and counter totals. A reset would make the GEMM
        # see the previous call's flags (still >= the new epoch) and consume a stale bank.
        if old is not None and old.ws is ws:
            pusher._epoch, pusher._replayable = old._epoch, old._replayable
            pusher._counters = old._counters
            old.destroy()
        self._pusher = pusher
        return pusher

    def release(self) -> None:
        """Destroy the posters (their SDMA queues) and free the heap, once every rank is past its last call on
        the context (collective). The context takes no call after it; a second release does nothing."""
        if self.released:
            return
        self.released = True
        pusher, self._pusher = self._pusher, None
        ws, self._workspace = self._workspace, None
        if pusher is not None:
            torch.cuda.synchronize()
            pusher.destroy()
        if ws is not None:
            ws.destroy()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False
