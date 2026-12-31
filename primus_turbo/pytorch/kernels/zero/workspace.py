###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A group's Zero* workspace: one symmetric heap per rank with the flag regions and two banks, shared by
the Zero collective GEMMs, the standalone collectives and the FlyDSL backend."""

from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.symm_mem import SymmetricMemory
from primus_turbo.pytorch.kernels.zero.runtime import arch as _arch
from primus_turbo.pytorch.kernels.zero.runtime import require as _require_module

EB = 2  # bf16

# Heap layout, identical on every rank: [NUM_FLAG_REGIONS x FLAGS_PER_REGION int64 flags][bank 0][bank 1].
# Call e uses bank e & 1 and raises flags to e; waiters spin until flag >= e. A rank's call e cannot
# finish before every peer has produced its call-e data, so when a rank starts call e + 2 every peer
# has finished call e and bank e & 1 is free again. The flag of piece (src, c) is at
# src * MAX_CHUNKS + c whatever the call's chunk count: a peer one call ahead with another count must
# not raise the flag of a different piece than the one it sends.
FLAGS_PER_REGION = 1 << 15
NUM_FLAG_REGIONS = 6
FLAG_REGION_BYTES = FLAGS_PER_REGION * 8
FLAG_BYTES = NUM_FLAG_REGIONS * FLAG_REGION_BYTES
BANK_ALIGN = 1 << 16
AG_FLAG_REGION = 0
RS_FLAG_REGION = 1
AG_HEAD_FLAG_REGION = 2
A2A_GEMM_FLAG_REGION = 3
GEMM_A2A_FLAG_REGION = 4
# the standalone collectives (primus_turbo.pytorch.ops.zero_collective), in sub-regions of their own
COLLECTIVES_FLAG_REGION = 5
# gfx1250: the group's epoch on the device, the last int64 of this rank's COLLECTIVES_FLAG_REGION (no flag
# uses it; peers never read it), from the first captured call on (ZeroPusher.device; 0 before). During a
# call it holds the previous call's epoch: every kernel of the call uses it plus one (at least the host's,
# DeviceEpoch::floor), and the call's join (ZeroPusher.join) stores that, so a CUDA graph replays each call
# with the next epoch.
EPOCH_FLAG = FLAGS_PER_REGION - 1
# gfx1250: an address in bank 0 with this bit set stands for the same address in the call's bank, which
# the kernels pick by the device epoch (zero_collective.h kBanked)
BANKED = 1 << 62

WORKSPACE_NAME = "gfx1250_zero"
MAX_CHUNKS = 64


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class ZeroWorkspace:
    """A group's symmetric heap for the Zero* GEMMs: the flag regions and two banks, zeroed at creation.
    The epochs live in the group's ``ZeroPusher`` (gfx1250: and at ``epoch_addr``, which restarts with the
    workspace)."""

    def __init__(self, group: dist.ProcessGroup, bank_bytes: int):
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        self.bank_bytes = _align(bank_bytes, BANK_ALIGN)
        self.num_bytes = FLAG_BYTES + 2 * self.bank_bytes
        self.symm_mem = SymmetricMemory(group, self.num_bytes, signal_pad_size=0)
        self.heaps = list(self.symm_mem.buffer_ptrs)
        self.peer_ptrs = torch.tensor(self.heaps, dtype=torch.int64, device="cuda")
        # Every rank's KFD node, so that gfx950 can put the queues to each peer on that link's engine.
        self.kfd_nodes = None
        if _arch() == "gfx950":
            node = torch.tensor([_require_module().kfd_node(torch.cuda.current_device())], device="cuda")
            nodes = torch.empty(self.num_ranks, dtype=node.dtype, device="cuda")
            dist.all_gather_into_tensor(nodes, node, group=group)
            self.kfd_nodes = nodes.tolist()
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])

    def bank_addr(self, rank: int, epoch: int) -> int:
        return self.heaps[rank] + FLAG_BYTES + (epoch & 1) * self.bank_bytes

    def flag_addr(self, rank: int, region: int) -> int:
        return self.heaps[rank] + region * FLAG_REGION_BYTES

    def epoch_addr(self) -> int:
        """This rank's device epoch (``EPOCH_FLAG``)."""
        return self.flag_addr(self.rank, COLLECTIVES_FLAG_REGION) + EPOCH_FLAG * 8

    def bank(self, epoch: int, rows: int, cols: int) -> torch.Tensor:
        """This rank's bank ``epoch & 1`` as a bf16 ``[rows, cols]`` tensor (a staging buffer peers read)."""
        return self.symm_mem.get_buffer(
            self.rank,
            (rows, cols),
            torch.bfloat16,
            storage_offset=(FLAG_BYTES + (epoch & 1) * self.bank_bytes) // EB,
        )

    def flags(self, rank: int, region: int) -> torch.Tensor:
        """Host view of one flag region of ``rank``'s heap (tests and diagnostics)."""
        return self.symm_mem.get_buffer(
            rank, (FLAGS_PER_REGION,), torch.int64, storage_offset=region * FLAGS_PER_REGION
        )

    def banks(self) -> torch.Tensor:
        """This rank's two banks as raw bytes (tests poison them)."""
        return self.symm_mem.get_buffer(
            self.rank, (2 * self.bank_bytes,), torch.uint8, storage_offset=FLAG_BYTES
        )

    def destroy(self) -> None:
        if self.symm_mem is not None:
            # peers may still read this heap until every rank is past its last Zero* call
            torch.cuda.synchronize()
            dist.barrier(group=self.group, device_ids=[torch.cuda.current_device()])
            # gfx1250: free the heap only once every peer closed its mapping, or a later heap of the
            # group (a regrowth) may reuse memory that cannot be exported
            self.symm_mem.destroy(barrier=_arch() != "gfx950")
        self.symm_mem = None


_WORKSPACES: dict = {}


def get_zero_workspace(group: dist.ProcessGroup, bank_bytes: int) -> ZeroWorkspace:
    """The group's workspace, regrown (collectively, outside graph capture) when a bank is too small."""
    ws: Optional[ZeroWorkspace] = _WORKSPACES.get(group.group_name)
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
    ws = ZeroWorkspace(group, max(bank_bytes, 0 if old is None else 2 * old.bank_bytes))
    if old is not None:
        old.destroy()
    _WORKSPACES[group.group_name] = ws
    return ws
