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

Every chunk goes to all its peers in one ``hipMemcpyBatchAsync`` from a single source, which HIP runs
as one SDMA broadcast copy (the source is read once, no compute unit takes part), followed on the
same stream by a second batch copying the call's epoch into each peer's flag for that chunk; the
stream runs its batches in order, so the flags land after the chunk. The flag is a copy as well, not
a kernel: the GEMM tiles waiting for it may hold every CU.

One stream, not one per peer: HIP picks the engine of a plain peer ``hipMemcpyAsync`` from the
engines it sees idle, and after the first back-to-back calls it sees them all idle and puts every
stream on the same engine for the rest of the process (32 MB to three peers: ~150 -> 210-280 us).

The epoch is a host counter (one per workspace, so every call on the workspace must be stream-ordered,
as ``workspace.py`` requires); a flag copy reads the value from a device ring of consecutive epochs.
A call's copies start after everything queued before it on the current stream and the current stream
waits for them at the end of the call (``SdmaPusher.join``): the caller may reuse its input afterwards.
A kernel of the call can release copies while it runs: it bumps a device counter, and the copy
stream waits for the counter's expected total with ``hipStreamWaitValue64`` (``after_counter``),
which the command processor resolves within ~1 us, with every CU busy. Host-side epochs and counter
totals make these ops unsafe to capture in a CUDA graph.
"""

import ctypes
from functools import lru_cache

import torch

from primus_turbo.flydsl.fused_collective_gemm.workspace import (
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    CollectiveGemmWorkspace,
    get_collective_gemm_workspace,
)
from primus_turbo.pytorch.core.pyhip_runtime_wrapper import get_hip_runtime_lib

EPOCH_RING = 4096
WORKSPACE_NAME = "gfx1250_sdma"
NUM_COUNTERS = 64
_STREAM_WAIT_VALUE_GTE = 0


class _MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _MemLocation),
        ("dstLocHint", _MemLocation),
        ("flags", ctypes.c_uint),
    ]


_SRC_ACCESS_ORDER_STREAM = 1
_MEM_LOCATION_DEVICE = 1
_MEMCPY_FLAG_PREFER_CE = 0x100


@lru_cache(maxsize=1)
def _memcpy_batch_async():
    lib = get_hip_runtime_lib()
    fn = lib.lib.hipMemcpyBatchAsync
    p, sz = ctypes.c_void_p, ctypes.c_size_t
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.POINTER(p),
        ctypes.POINTER(p),
        ctypes.POINTER(sz),
        sz,
        ctypes.POINTER(_MemcpyAttributes),
        ctypes.POINTER(sz),
        sz,
        ctypes.POINTER(sz),
        p,
    ]
    wait = lib.lib.hipStreamWaitValue64
    wait.restype = ctypes.c_int
    wait.argtypes = [p, p, ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint64]
    return lib, fn


class SdmaPusher:
    def __init__(self, ws: CollectiveGemmWorkspace):
        self.ws = ws
        self.rank, self.num_ranks = ws.rank, ws.num_ranks
        self.heaps = list(ws.symm_mem.buffer_ptrs)
        self.epoch = 0
        self.epochs = torch.arange(EPOCH_RING, dtype=torch.int64, device="cuda")
        self.peers = [(self.rank + i) % self.num_ranks for i in range(1, self.num_ranks)]
        self.stream = torch.cuda.Stream()
        self.start = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.lib, self._batch_fn = _memcpy_batch_async()
        # tile counters a kernel bumps and the copy stream waits on, with the host's running total of
        # every increment queued so far (they only grow, so no call resets them)
        self.counters = torch.zeros(NUM_COUNTERS, dtype=torch.int64, device="cuda")
        self.counts = [0] * NUM_COUNTERS
        self._attrs = _MemcpyAttributes(
            _SRC_ACCESS_ORDER_STREAM,
            _MemLocation(_MEM_LOCATION_DEVICE, torch.cuda.current_device()),
            _MemLocation(),
            _MEMCPY_FLAG_PREFER_CE,
        )
        self._attrs_idx = (ctypes.c_size_t * 1)(0)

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
        self.stream.wait_event(self.start)
        return self.epoch

    def _batch(self, dsts: list[int], srcs: list[int], nbytes: int) -> None:
        n = len(dsts)
        fail = ctypes.c_size_t()
        rc = self._batch_fn(
            (ctypes.c_void_p * n)(*dsts),
            (ctypes.c_void_p * n)(*srcs),
            (ctypes.c_size_t * n)(*([nbytes] * n)),
            n,
            ctypes.byref(self._attrs),
            self._attrs_idx,
            1,
            ctypes.byref(fail),
            ctypes.c_void_p(self.stream.cuda_stream),
        )
        self.lib.HIP_CHECK(rc)

    def push(self, dsts: list[int], src: int | list[int], nbytes: int, flags: list[int]) -> None:
        """Copy ``nbytes`` from local ``src`` (one address, or one per destination) to every peer address in
        ``dsts``, then raise ``flags`` to the epoch."""
        self._batch(dsts, src if isinstance(src, list) else [src] * len(dsts), nbytes)
        self._batch(flags, [self.epochs.data_ptr() + (self.epoch % EPOCH_RING) * 8] * len(flags), 8)

    def add_counts(self, increments: list[int]) -> None:
        """Record that the kernel just queued bumps counter ``i`` by ``increments[i]``."""
        for i, n in enumerate(increments):
            self.counts[i] += n

    def after_counter(self, i: int) -> None:
        """Order the copies queued from now on after counter ``i`` reaches the total queued so far.

        The copy engines start while the kernel bumping it still runs (the stream waits in the
        command processor, on no compute unit). The kernel must make what the copies read visible
        at system scope before each bump."""
        rc = self.lib.lib.hipStreamWaitValue64(
            ctypes.c_void_p(self.stream.cuda_stream),
            ctypes.c_void_p(self.counters.data_ptr() + i * 8),
            self.counts[i],
            _STREAM_WAIT_VALUE_GTE,
            0xFFFFFFFFFFFFFFFF,
        )
        self.lib.HIP_CHECK(rc)

    def join(self) -> None:
        """The current stream waits for every copy of the call."""
        self.done.record(self.stream)
        torch.cuda.current_stream().wait_event(self.done)


_PUSHERS: dict = {}


def get_sdma_pusher(group, bank_bytes: int) -> SdmaPusher:
    """The group's pusher over its gfx1250 SDMA workspace (a new workspace restarts the epochs at 1)."""
    ws = get_collective_gemm_workspace(group, bank_bytes, name=WORKSPACE_NAME)
    pusher = _PUSHERS.get(group.group_name)
    if pusher is None or pusher.ws is not ws:
        pusher = SdmaPusher(ws)
        _PUSHERS[group.group_name] = pusher
    return pusher
