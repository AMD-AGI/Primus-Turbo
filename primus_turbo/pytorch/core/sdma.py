###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel-driven SDMA queues (``_C.runtime.SdmaQueues``, packets in ``primus_turbo.flydsl.utils.sdma``).

One KFD SDMA queue per peer device, on the even engine KFD recommends for the XGMI link to it, with a 256 KiB
uncached ring. KFD gives each engine only a few user queues across all processes, so the queues of a device are
one set per process (``SharedSdmaQueues``), shared by every user; producers reserve and commit through the two
cursors of each queue, so kernels on any stream may share them.
"""

from typing import Optional

import torch
import torch.distributed as dist

import primus_turbo.pytorch._C.runtime as runtime

# the archs the queues are validated on: gfx942 parts differ in their engines (MI308X folds its xGMI engines onto
# 0 / 2 / 4 / 6 and fits 3 queues a pair, see rocSHMEM's anvil and MORI)
SDMA_ARCHS = ("gfx950",)
# int64 words per peer of SharedSdmaQueues.table(), as primus_turbo.flydsl.utils.sdma.load_queue reads them
SDMA_QUEUE_WORDS = 6


def sdma_unavailable_reason(device: int) -> Optional[str]:
    """Why the SDMA queues cannot be used on ``device``, or None when they can."""
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch not in SDMA_ARCHS:
        return f"the SDMA queues are validated on {' / '.join(SDMA_ARCHS)} only, not {arch}"
    if not hasattr(runtime, "SdmaQueues"):
        return (
            "Turbo's C++ extension was built without the SDMA queues: they need a gfx942 / gfx950 build on a ROCm "
            "that has libhsakmt.a and include/hsakmt/hsakmt.h"
        )
    return None


class SharedSdmaQueues:
    """The SDMA queues of one device to its peers, shared by every user of the process (as rocSHMEM's anvil and
    MORI hold them). ``peer_nodes[r]`` is the KFD node of rank ``r``'s device, -1 for none (the own rank)."""

    _live = {}

    def __init__(self, device: int, peer_nodes: tuple) -> None:
        self.key = (device, peer_nodes)
        self.queues = runtime.SdmaQueues(device, list(peer_nodes))
        handles = self.queues.handles()
        cursors = self.queues.cursors()
        num_peers = len(peer_nodes)
        table = torch.zeros(num_peers, SDMA_QUEUE_WORDS, dtype=torch.int64)
        table[:, :4] = handles
        for d in range(num_peers):
            if peer_nodes[d] >= 0:
                table[d, 4] = cursors + 8 * d
                table[d, 5] = cursors + 8 * (num_peers + d)
        self._table = table.to(f"cuda:{device}")
        self.users = 0

    @classmethod
    def acquire(cls, device: int, peer_nodes: tuple) -> "SharedSdmaQueues":
        shared = cls._live.get((device, peer_nodes))
        if shared is None:
            shared = cls._live[(device, peer_nodes)] = cls(device, peer_nodes)
        shared.users += 1
        return shared

    @classmethod
    def acquire_for_group(cls, group: dist.ProcessGroup) -> "SharedSdmaQueues":
        """The queues of this rank's device to every other rank of ``group`` (one node). Collective."""
        device = torch.cuda.current_device()
        reason = sdma_unavailable_reason(device)
        if reason is not None:
            raise RuntimeError(reason)
        nodes = [None] * group.size()
        dist.all_gather_object(nodes, runtime.SdmaQueues.kfd_node(device), group=group)
        rank = group.rank()
        return cls.acquire(device, tuple(-1 if r == rank else nodes[r] for r in range(group.size())))

    def table(self) -> torch.Tensor:
        """int64 [num_peers, SDMA_QUEUE_WORDS] on the device: per peer the ring, its rptr / wptr / doorbell
        addresses and the addresses of its reserve and committed cursors (zeros for the own rank)."""
        return self._table

    def engine_ids(self):
        return self.queues.engine_ids()

    def release(self) -> None:
        self.users -= 1
        if self.users == 0:
            torch.cuda.synchronize()
            self.queues.destroy()
            del self._live[self.key]
