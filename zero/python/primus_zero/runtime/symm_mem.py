###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Symmetric memory over legacy HIP IPC: each rank of a group allocates a zeroed heap and maps every
peer's, so every rank holds device pointers to all of them. IPC handles open on one OS instance only
(containers on one host share it)."""

import socket
import warnings
from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch._tensor import _dtype_to_typestr

from .hip import get_hip_runtime_lib

__all__ = ["SymmetricMemory"]

# __cuda_array_interface__ typestrs torch.as_tensor accepts for the dtypes it exports as void ("V")
_PROXY_TYPESTR: dict[torch.dtype, str] = {
    torch.bfloat16: "<u2",
    torch.float8_e4m3fn: "|u1",
    torch.float8_e5m2: "|u1",
    torch.float8_e4m3fnuz: "|u1",
    torch.float8_e5m2fnuz: "|u1",
}


class _DeviceArrayView:
    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str):
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": typestr,
            "data": (ptr, False),
            "strides": None,
        }


def _tensor_from_device_ptr(ptr: int, shape: Sequence[int], dtype: torch.dtype, device: int) -> torch.Tensor:
    """A non-owning tensor over ``ptr``."""
    typestr = _PROXY_TYPESTR.get(dtype) or _dtype_to_typestr(dtype)
    tensor = torch.as_tensor(
        _DeviceArrayView(ptr, tuple(shape), typestr), device=torch.device("cuda", device)
    )
    return tensor if tensor.dtype == dtype else tensor.view(dtype)


def _os_instance_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return socket.gethostname()


class _IpcHeap:
    """One ``hipMalloc`` allocation per rank; peers open it through legacy HIP IPC."""

    def __init__(self, lib, group: dist.ProcessGroup, size: int, uncached: bool):
        self.lib = lib
        self.rank = group.rank()
        self.ptrs: list[int] = []
        world_size = group.size()
        ptr = (lib.hipMallocUncached if uncached else lib.hipMalloc)(size)
        ptrs = [0] * world_size
        ptrs[self.rank] = SymmetricMemory._c_void_p_to_int(ptr)
        try:
            lib.hipMemset(ptr, 0, size)
            handles = [None] * world_size
            dist.all_gather_object(handles, lib.hipIpcGetMemHandle(ptr), group=group)
            for rank in range(world_size):
                if rank != self.rank:
                    ptrs[rank] = SymmetricMemory._c_void_p_to_int(lib.hipIpcOpenMemHandle(handles[rank]))
        except Exception:
            self.ptrs = ptrs
            self.close()
            raise
        self.ptrs = ptrs

    def close(self, own: Optional[bool] = None) -> None:
        """Close the peer mappings (``own`` False), free this rank's allocation (True), or both (None)."""
        for rank, ptr in enumerate(self.ptrs):
            if ptr == 0 or (own is not None and (rank == self.rank) != own):
                continue
            try:
                if rank == self.rank:
                    self.lib.hipFree(ptr)
                else:
                    self.lib.hipIpcCloseMemHandle(ptr)
            except Exception as e:
                warnings.warn(f"SymmetricMemory cleanup error for rank {rank}: {e}")
            self.ptrs[rank] = 0
        if own is not False:
            self.ptrs = []


class SymmetricMemory:
    """A buffer heap and (``signal_pad_size`` > 0) a signal-pad heap per rank of ``group``, zeroed; the
    caller must set the CUDA device (local rank) first. ``uncached_*`` allocates a heap uncached, for
    a cross-rank protocol that relies on every access to it bypassing L2."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        alloc_size: int,
        signal_pad_size: int,
        uncached_signal_pad: bool = False,
        uncached_buffer: bool = False,
    ):
        if alloc_size <= 0:
            raise ValueError(f"requested alloc size must be greater than 0, got {alloc_size}")
        if signal_pad_size < 0:
            raise ValueError(f"requested signal_pad_size must be non-negative, got {signal_pad_size}")
        if not torch.cuda.is_available():
            raise RuntimeError("SymmetricMemory requires CUDA/HIP device support.")
        self.lib = get_hip_runtime_lib()
        self.group = group
        self.rank = group.rank()
        self.world_size = group.size()
        self.buffer_size = alloc_size
        self.signal_pad_size = signal_pad_size
        self.device = torch.cuda.current_device()
        os_ids = [None] * self.world_size
        dist.all_gather_object(os_ids, _os_instance_id(), group=group)
        if len(set(os_ids)) != 1:
            raise RuntimeError(
                f"the group spans {len(set(os_ids))} OS instances, which legacy HIP IPC handles cannot cross"
            )
        self.buffer_ptrs: list[int] = []
        self.signal_pad_ptrs: list[int] = []
        self.is_destroyed = False
        self._heaps: list[_IpcHeap] = []
        try:
            self.buffer_ptrs = self._open_heap(alloc_size, uncached_buffer).ptrs
            if signal_pad_size > 0:
                self.signal_pad_ptrs = self._open_heap(signal_pad_size, uncached_signal_pad).ptrs
        except Exception:
            self._cleanup_ptrs()
            self.is_destroyed = True
            raise
        self.group.barrier()

    @staticmethod
    def _c_void_p_to_int(ptr) -> int:
        """Convert a ctypes.c_void_p to a plain int, treating NULL (value is None) as an error."""
        val = ptr.value
        if val is None or val == 0:
            raise ValueError(f"NULL device pointer: {ptr!r}")
        return val

    def _open_heap(self, size: int, uncached: bool) -> _IpcHeap:
        heap = _IpcHeap(self.lib, self.group, size, uncached)
        self._heaps.append(heap)
        return heap

    def _cleanup_ptrs(self, barrier: bool = False) -> None:
        """Close the peer mappings, then (``barrier``: once every rank has) free the own allocations."""
        for heap in self._heaps:
            heap.close(own=False)
        if barrier:
            self.group.barrier()
        for heap in reversed(self._heaps):
            heap.close()
        self._heaps = []
        self.buffer_ptrs = []
        self.signal_pad_ptrs = []

    def get_buffer(
        self, rank: int, sizes: Sequence[int], dtype: torch.dtype, storage_offset: int = 0
    ) -> torch.Tensor:
        """A zero-copy tensor view into ``rank``'s buffer (``storage_offset`` in elements)."""
        if not (0 <= rank < self.world_size):
            raise ValueError(f"Invalid peer rank: {rank}")
        element_size = dtype.itemsize
        offset_bytes = storage_offset * element_size
        numel = 1
        for s in sizes:
            numel *= s
        req_bytes = offset_bytes + numel * element_size
        if req_bytes > self.buffer_size:
            raise ValueError(
                f"SymmetricMemory.get_buffer: the requested size ({req_bytes} bytes) exceeds the allocated "
                f"size ({self.buffer_size} bytes)"
            )
        return _tensor_from_device_ptr(
            self.buffer_ptrs[rank] + offset_bytes, tuple(sizes), dtype, self.device
        )

    def destroy(self, barrier: bool = False) -> None:
        """Release all memory and IPC handles; sync GPU ops and ranks before calling.

        ``barrier=True`` (collective: every rank must call it) frees the local allocation only after
        every rank closed its mapping of it; needed before the group allocates symmetric memory again.
        """
        if self.is_destroyed:
            return
        self.is_destroyed = True
        self._cleanup_ptrs(barrier)

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass
