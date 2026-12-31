###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The context of the Zero* standalone collectives: ``ZeroContext`` (the group's workspace and pusher) plus what
production keeps per group in module-level state besides: the symmetric buffers that take the one-hop path
(``zero_symmetric_empty``, a list per group name there) and the bank cap of a segment (PRIMUS_TURBO_ZERO_BANK_MB
there, read from the environment). Both belong to the context here."""

from typing import Optional, Sequence

import torch
import torch.distributed as dist

from .context import ZeroContext
from .runtime import arch as _arch
from .symm_mem import SymmetricMemory

PIECE_ALIGN = 256
# a segment boundary drains the pipeline (the next segment's pushes wait for this one's reduce / copies),
# so cover reduce-scatters up to 1 GiB per rank at R = 4 in one segment; the banks grow only on demand
DEFAULT_BANK_CAP = 1 << 30


class CollectiveContext(ZeroContext):
    def __init__(
        self, group: dist.ProcessGroup, num_queues: Optional[int] = None, bank_cap: Optional[int] = None
    ):
        super().__init__(group, num_queues)
        self.bank_cap = DEFAULT_BANK_CAP if bank_cap is None else bank_cap
        # (base, end, heaps, SymmetricMemory) of every buffer of symmetric_empty
        self.symmetric: list = []

    def symmetric_empty(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        """A buffer mapped on every rank of the group (collective: every rank, same order, same shape), production's
        ``zero_symmetric_empty``. An ``out`` inside it, at the same offset on every rank, takes the one-hop path.
        It lives until the context is released."""
        self._check()
        if _arch() != "gfx1250":
            raise RuntimeError(
                f"zero_symmetric_empty: the Zero* standalone collectives run on gfx1250, not {_arch()}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "zero_symmetric_empty maps memory on every rank; call it before CUDA graph capture"
            )
        shape = tuple(shape)
        numel = 1
        for s in shape:
            numel *= s
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        sm = SymmetricMemory(self.group, max(nbytes, PIECE_ALIGN), signal_pad_size=0)
        heaps = list(sm.buffer_ptrs)
        base = heaps[self.group.rank()]
        self.symmetric.append((base, base + nbytes, heaps, sm))
        return sm.get_buffer(self.group.rank(), shape, dtype)

    def release(self) -> None:
        if self.released:
            return
        super().release()
        buffers, self.symmetric = self.symmetric, []
        if buffers:
            torch.cuda.synchronize()
            dist.barrier(group=self.group, device_ids=[torch.cuda.current_device()])
        for *_, sm in buffers:
            sm.destroy(barrier=True)
