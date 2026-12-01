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

"""Host-issued SDMA pushes into the peers' symmetric workspace, for the gfx1250 fused collective GEMMs.

Every chunk is one ``hipMemcpyAsync`` of kind ``hipMemcpyDeviceToDeviceNoCU`` (a copy engine, no
compute unit) into a peer's bank, followed on the same stream by an 8-byte copy of the call's epoch
into the peer's flag for that chunk; a stream runs its copies in order, so the flag lands after the
chunk. The flag is a copy as well, not a kernel: the GEMM tiles waiting for it may hold every CU.
Each peer gets its own stream, so the copies to different peers run on different engines.

The epoch is a host counter (one per workspace, so every call on the workspace must be stream-ordered,
as ``workspace.py`` requires); a flag copy reads the value from a device ring of consecutive epochs.
A call's copies start after everything queued before it on the current stream and the current stream
waits for them at the end of the call (``SdmaPusher.join``): the caller may reuse its input afterwards.
Host-side epochs make these ops unsafe to capture in a CUDA graph.
"""

import torch

from primus_turbo.flydsl.fused_collective_gemm.workspace import (
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    CollectiveGemmWorkspace,
    get_collective_gemm_workspace,
)
from primus_turbo.pytorch.core.pyhip_runtime_wrapper import (
    get_hip_runtime_lib,
    hipMemcpyKindEnum,
)

EPOCH_RING = 4096
WORKSPACE_NAME = "gfx1250_sdma"


class SdmaPusher:
    def __init__(self, ws: CollectiveGemmWorkspace):
        self.ws = ws
        self.rank, self.num_ranks = ws.rank, ws.num_ranks
        self.heaps = list(ws.symm_mem.buffer_ptrs)
        self.epoch = 0
        self.epochs = torch.arange(EPOCH_RING, dtype=torch.int64, device="cuda")
        self.peers = [(self.rank + i) % self.num_ranks for i in range(1, self.num_ranks)]
        self.streams = {p: torch.cuda.Stream() for p in self.peers}
        self.start = torch.cuda.Event()
        self.done = {p: torch.cuda.Event() for p in self.peers}
        self.lib = get_hip_runtime_lib()

    def bank_addr(self, rank: int, epoch: int) -> int:
        return self.heaps[rank] + FLAG_BYTES + (epoch & 1) * self.ws.bank_bytes

    def flag_addr(self, rank: int, region: int) -> int:
        return self.heaps[rank] + region * FLAG_REGION_BYTES

    def begin(self) -> int:
        """Start a call: its epoch, with the copy streams ordered after the current stream."""
        self.epoch += 1
        slot = self.epoch % EPOCH_RING
        if slot == 0:
            self.epochs.copy_(torch.arange(self.epoch, self.epoch + EPOCH_RING, dtype=torch.int64))
        self.start.record()
        for s in self.streams.values():
            s.wait_event(self.start)
        return self.epoch

    def push(self, peer: int, dst: int, src: int, nbytes: int, flag: int) -> None:
        """Copy ``nbytes`` from local ``src`` to ``dst`` on ``peer``, then raise ``peer``'s ``flag`` to the epoch."""
        stream = self.streams[peer].cuda_stream
        kind = hipMemcpyKindEnum.hipMemcpyDeviceToDeviceNoCU
        self.lib.hipMemcpyAsync(dst, src, nbytes, kind, stream)
        epoch_src = self.epochs.data_ptr() + (self.epoch % EPOCH_RING) * 8
        self.lib.hipMemcpyAsync(flag, epoch_src, 8, kind, stream)

    def join(self) -> None:
        """The current stream waits for every copy of the call."""
        main = torch.cuda.current_stream()
        for p, s in self.streams.items():
            self.done[p].record(s)
            main.wait_event(self.done[p])


_PUSHERS: dict = {}


def get_sdma_pusher(group, bank_bytes: int) -> SdmaPusher:
    """The group's pusher over its gfx1250 SDMA workspace (a new workspace restarts the epochs at 1)."""
    ws = get_collective_gemm_workspace(group, bank_bytes, name=WORKSPACE_NAME)
    pusher = _PUSHERS.get(group.group_name)
    if pusher is None or pusher.ws is not ws:
        pusher = SdmaPusher(ws)
        _PUSHERS[group.group_name] = pusher
    return pusher
