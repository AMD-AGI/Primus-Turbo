###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The symmetric heap of the runtime: ``SymmetricMemory`` of ``primus_turbo/pytorch/core/symm_mem.py`` and the part of
``primus_turbo/pytorch/core/pyhip_runtime_wrapper.py`` it calls (upstream revision cacd0a7a), limited to what the DeepEP
runtime uses: the allocation (uncached), the HIP-IPC rendezvous, ``get_buffer`` and ``destroy``. Left out: the Triton
barrier kernel, ``get_signal_pad``, the per-group workspace cache, the self-test, and the release on garbage collection
(the context releases it explicitly)."""

import ctypes
import functools
import warnings
from typing import Sequence

import torch
import torch.distributed as dist
from torch._tensor import _dtype_to_typestr

hipError_t = ctypes.c_int
buffer_type = ctypes.c_void_p
HIP_DEVICE_MALLOC_UNCACHED = 0x3
HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1


class hipIpcMemHandle_t(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


def _as_void_p(ptr):
    if ptr is None:
        return buffer_type()
    if isinstance(ptr, ctypes.c_void_p):
        return ptr
    return buffer_type(ptr)


class HIPRuntimeLibrary:
    """The HIP runtime functions the heap calls, through ctypes."""

    _FUNCTIONS = {
        "hipGetErrorString": (ctypes.c_char_p, [hipError_t]),
        "hipIpcGetMemHandle": (hipError_t, [ctypes.POINTER(hipIpcMemHandle_t), buffer_type]),
        "hipIpcOpenMemHandle": (hipError_t, [ctypes.POINTER(buffer_type), hipIpcMemHandle_t, ctypes.c_uint]),
        "hipMalloc": (hipError_t, [ctypes.POINTER(buffer_type), ctypes.c_size_t]),
        "hipExtMallocWithFlags": (hipError_t, [ctypes.POINTER(buffer_type), ctypes.c_size_t, ctypes.c_uint]),
        "hipFree": (hipError_t, [buffer_type]),
        "hipMemset": (hipError_t, [buffer_type, ctypes.c_int, ctypes.c_size_t]),
        "hipIpcCloseMemHandle": (hipError_t, [buffer_type]),
    }

    def __init__(self, so_file: str = "libamdhip64.so"):
        if torch.version.hip is None:
            raise ValueError("HIP runtime wrapper only supports ROCm backend.")
        lib = ctypes.CDLL(so_file)
        self._funcs = {}
        for name, (restype, argtypes) in self._FUNCTIONS.items():
            f = getattr(lib, name)
            f.restype, f.argtypes = restype, argtypes
            self._funcs[name] = f

    def HIP_CHECK(self, result) -> None:
        if result != 0:
            error = self._funcs["hipGetErrorString"](result)
            raise RuntimeError(f"HIP runtime error: {error.decode() if error else result}")

    def hipIpcGetMemHandle(self, ptr) -> hipIpcMemHandle_t:
        handle = hipIpcMemHandle_t()
        self.HIP_CHECK(self._funcs["hipIpcGetMemHandle"](ctypes.byref(handle), _as_void_p(ptr)))
        return handle

    def hipIpcOpenMemHandle(self, data: bytes):
        handle = hipIpcMemHandle_t()
        if len(data) != ctypes.sizeof(hipIpcMemHandle_t):
            raise ValueError(f"Expected {ctypes.sizeof(hipIpcMemHandle_t)} bytes for hipIpcMemHandle_t")
        ctypes.memmove(ctypes.byref(handle), data, ctypes.sizeof(hipIpcMemHandle_t))
        ptr = buffer_type()
        self.HIP_CHECK(
            self._funcs["hipIpcOpenMemHandle"](ctypes.byref(ptr), handle, HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
        )
        return ptr

    def hipMalloc(self, size_bytes: int):
        ptr = buffer_type()
        self.HIP_CHECK(self._funcs["hipMalloc"](ctypes.byref(ptr), size_bytes))
        return ptr

    def hipMallocUncached(self, size_bytes: int):
        ptr = buffer_type()
        self.HIP_CHECK(self._funcs["hipExtMallocWithFlags"](ctypes.byref(ptr), size_bytes, HIP_DEVICE_MALLOC_UNCACHED))
        return ptr

    def hipFree(self, ptr) -> None:
        self.HIP_CHECK(self._funcs["hipFree"](_as_void_p(ptr)))

    def hipMemset(self, ptr, value: int, size_bytes: int) -> None:
        self.HIP_CHECK(self._funcs["hipMemset"](_as_void_p(ptr), value, size_bytes))

    def hipIpcCloseMemHandle(self, ptr) -> None:
        self.HIP_CHECK(self._funcs["hipIpcCloseMemHandle"](_as_void_p(ptr)))


@functools.lru_cache(maxsize=1)
def get_hip_runtime_lib() -> HIPRuntimeLibrary:
    return HIPRuntimeLibrary()


# Zero-copy GPU tensor from a raw device pointer via __cuda_array_interface__; bfloat16 and fp8 are viewed
# through integer typestrs, which the import accepts.
_PROXY_TYPESTR = {
    torch.bfloat16: "<u2",
    torch.float8_e4m3fn: "|u1",
    torch.float8_e5m2: "|u1",
    torch.float8_e4m3fnuz: "|u1",
    torch.float8_e5m2fnuz: "|u1",
}


class _DeviceArrayView:
    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr: int, shape: tuple, typestr: str):
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": typestr,
            "data": (ptr, False),
            "strides": None,
        }


def _tensor_from_device_ptr(ptr_int: int, shape: Sequence[int], dtype: torch.dtype, device_id: int) -> torch.Tensor:
    typestr = _PROXY_TYPESTR.get(dtype) or _dtype_to_typestr(dtype)
    tensor = torch.as_tensor(_DeviceArrayView(ptr_int, tuple(shape), typestr), device=torch.device("cuda", device_id))
    return tensor.view(dtype) if tensor.dtype != dtype else tensor


class SymmetricMemory:
    """GPU symmetric memory backed by HIP IPC; the caller has set the device (local rank) first. Collective."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        alloc_size: int,
        signal_pad_size: int,
        uncached_signal_pad: bool = False,
        uncached_buffer: bool = False,
    ):
        if alloc_size <= 0 or signal_pad_size <= 0:
            raise ValueError(f"alloc size and signal pad size are positive, got {alloc_size}, {signal_pad_size}")
        self.lib = get_hip_runtime_lib()
        self.group = group
        self.rank = group.rank()
        self.world_size = group.size()
        self.buffer_size = alloc_size
        self.signal_pad_size = signal_pad_size
        self.device = torch.cuda.current_device()
        self.buffer_ptrs: list = []
        self.signal_pad_ptrs: list = []
        self.is_destroyed = False
        buffer_ptr = signal_pad_ptr = None
        try:
            alloc_buffer = self.lib.hipMallocUncached if uncached_buffer else self.lib.hipMalloc
            buffer_ptr = alloc_buffer(alloc_size)
            self.lib.hipMemset(buffer_ptr, 0, alloc_size)
            self.buffer_ptrs = self._rendezvous(buffer_ptr)
            alloc_pad = self.lib.hipMallocUncached if uncached_signal_pad else self.lib.hipMalloc
            signal_pad_ptr = alloc_pad(self.signal_pad_size)
            self.lib.hipMemset(signal_pad_ptr, 0, self.signal_pad_size)
            self.signal_pad_ptrs = self._rendezvous(signal_pad_ptr)
        except Exception:
            if not self.buffer_ptrs and buffer_ptr is not None:
                self._try_free(buffer_ptr)
            if not self.signal_pad_ptrs and signal_pad_ptr is not None:
                self._try_free(signal_pad_ptr)
            self._cleanup_ptrs()
            self.is_destroyed = True
            raise
        self.buffer_ptrs_dev = torch.tensor(self.buffer_ptrs, dtype=torch.int64, device="cuda")
        self.signal_pad_ptrs_dev = torch.tensor(self.signal_pad_ptrs, dtype=torch.int64, device="cuda")
        self.group.barrier()

    @staticmethod
    def _c_void_p_to_int(ptr) -> int:
        if ptr.value is None or ptr.value == 0:
            raise ValueError(f"NULL device pointer: {ptr!r}")
        return ptr.value

    def _rendezvous(self, ptr) -> list:
        """Exchange IPC handles across ranks and open the peers' memory; a device pointer per rank."""
        handle = bytes(self.lib.hipIpcGetMemHandle(ptr).reserved)
        handles = [None] * self.world_size
        dist.all_gather_object(handles, handle, group=self.group)
        ptr_list, opened = [0] * self.world_size, []
        try:
            for rank in range(self.world_size):
                if rank == self.rank:
                    ptr_list[rank] = self._c_void_p_to_int(ptr)
                else:
                    ptr_list[rank] = self._c_void_p_to_int(self.lib.hipIpcOpenMemHandle(handles[rank]))
                    opened.append(rank)
        except Exception:
            for r in opened:
                try:
                    self.lib.hipIpcCloseMemHandle(ptr_list[r])
                except Exception:
                    pass
            raise
        return ptr_list

    def _try_free(self, ptr):
        try:
            self.lib.hipFree(ptr)
        except Exception as e:
            warnings.warn(f"hipFree failed during cleanup: {e}")

    def _cleanup_ptrs(self, barrier: bool = False):
        """Close the peers' mappings, then (after a group barrier with ``barrier``) free the local memory."""
        for own in (False, True):
            if own and barrier:
                self.group.barrier()
            for ptrs in (self.buffer_ptrs, self.signal_pad_ptrs):
                for rank in range(min(self.world_size, len(ptrs))):
                    if ptrs[rank] == 0 or (rank == self.rank) != own:
                        continue
                    try:
                        if own:
                            self.lib.hipFree(ptrs[rank])
                        else:
                            self.lib.hipIpcCloseMemHandle(ptrs[rank])
                    except Exception as e:
                        warnings.warn(f"SymmetricMemory cleanup error for rank {rank}: {e}")
        self.buffer_ptrs = []
        self.signal_pad_ptrs = []

    def get_buffer(self, rank: int, sizes: Sequence[int], dtype: torch.dtype, storage_offset: int = 0) -> torch.Tensor:
        """A zero-copy tensor view into ``rank``'s buffer (``storage_offset`` in elements)."""
        if not (0 <= rank < self.world_size):
            raise ValueError(f"Invalid peer rank: {rank}")
        numel = 1
        for s in sizes:
            numel *= s
        offset_bytes = storage_offset * dtype.itemsize
        if offset_bytes + numel * dtype.itemsize > self.buffer_size:
            raise ValueError("SymmetricMemory.get_buffer: the requested size exceeds the allocated size")
        return _tensor_from_device_ptr(self.buffer_ptrs[rank] + offset_bytes, tuple(sizes), dtype, self.device)

    def destroy(self, barrier: bool = False):
        """Release all memory and IPC handles; sync the GPU work and the ranks before calling."""
        if self.is_destroyed:
            return
        self.is_destroyed = True
        self._cleanup_ptrs(barrier)
        self.buffer_ptrs_dev = None
        self.signal_pad_ptrs_dev = None
