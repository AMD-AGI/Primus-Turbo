###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The HIP runtime calls Zero makes from Python (allocation and legacy IPC), through ctypes."""

import ctypes
from functools import lru_cache

__all__ = ["HIPRuntimeLibrary", "get_hip_runtime_lib"]

hipError_t = ctypes.c_int
buffer_type = ctypes.c_void_p

hipDeviceMallocUncached = 0x3
hipIpcMemLazyEnablePeerAccess = 1


class hipIpcMemHandle_t(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


_FUNCTIONS = {
    # const char* hipGetErrorString(hipError_t hip_error)
    "hipGetErrorString": (ctypes.c_char_p, [hipError_t]),
    # hipError_t hipMalloc(void** ptr, size_t size)
    "hipMalloc": (hipError_t, [ctypes.POINTER(buffer_type), ctypes.c_size_t]),
    # hipError_t hipExtMallocWithFlags(void** ptr, size_t size, unsigned int flags)
    "hipExtMallocWithFlags": (hipError_t, [ctypes.POINTER(buffer_type), ctypes.c_size_t, ctypes.c_uint]),
    # hipError_t hipFree(void* ptr)
    "hipFree": (hipError_t, [buffer_type]),
    # hipError_t hipMemset(void* ptr, int value, size_t sizeBytes)
    "hipMemset": (hipError_t, [buffer_type, ctypes.c_int, ctypes.c_size_t]),
    # hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* dev_ptr)
    "hipIpcGetMemHandle": (hipError_t, [ctypes.POINTER(hipIpcMemHandle_t), buffer_type]),
    # hipError_t hipIpcOpenMemHandle(void** dev_ptr, hipIpcMemHandle_t handle, unsigned int flags)
    "hipIpcOpenMemHandle": (hipError_t, [ctypes.POINTER(buffer_type), hipIpcMemHandle_t, ctypes.c_uint]),
    # hipError_t hipIpcCloseMemHandle(void* dev_ptr)
    "hipIpcCloseMemHandle": (hipError_t, [buffer_type]),
}


def _as_void_p(ptr) -> buffer_type:
    return ptr if isinstance(ptr, ctypes.c_void_p) else buffer_type(ptr)


class HIPRuntimeLibrary:
    def __init__(self, so_file: str = "libamdhip64.so"):
        lib = ctypes.CDLL(so_file)
        self._funcs = {}
        for name, (restype, argtypes) in _FUNCTIONS.items():
            f = getattr(lib, name)
            f.restype, f.argtypes = restype, argtypes
            self._funcs[name] = f

    def HIP_CHECK(self, result) -> None:
        if result != 0:
            error = self._funcs["hipGetErrorString"](result)
            error_str = (
                f"Unknown HIP runtime error code: {result}" if error is None else error.decode("utf-8")
            )
            raise RuntimeError(f"HIP runtime error: {error_str}")

    def hipMalloc(self, size_bytes: int) -> buffer_type:
        ptr = buffer_type()
        self.HIP_CHECK(self._funcs["hipMalloc"](ctypes.byref(ptr), size_bytes))
        return ptr

    def hipMallocUncached(self, size_bytes: int) -> buffer_type:
        ptr = buffer_type()
        self.HIP_CHECK(
            self._funcs["hipExtMallocWithFlags"](ctypes.byref(ptr), size_bytes, hipDeviceMallocUncached)
        )
        return ptr

    def hipFree(self, ptr) -> None:
        self.HIP_CHECK(self._funcs["hipFree"](_as_void_p(ptr)))

    def hipMemset(self, ptr, value: int, size_bytes: int) -> None:
        self.HIP_CHECK(self._funcs["hipMemset"](_as_void_p(ptr), value, size_bytes))

    def hipIpcGetMemHandle(self, ptr) -> bytes:
        handle = hipIpcMemHandle_t()
        self.HIP_CHECK(self._funcs["hipIpcGetMemHandle"](ctypes.byref(handle), _as_void_p(ptr)))
        return bytes(handle.reserved)

    def hipIpcOpenMemHandle(self, data: bytes) -> buffer_type:
        handle = hipIpcMemHandle_t.from_buffer_copy(data)
        ptr = buffer_type()
        self.HIP_CHECK(
            self._funcs["hipIpcOpenMemHandle"](ctypes.byref(ptr), handle, hipIpcMemLazyEnablePeerAccess)
        )
        return ptr

    def hipIpcCloseMemHandle(self, ptr) -> None:
        self.HIP_CHECK(self._funcs["hipIpcCloseMemHandle"](_as_void_p(ptr)))


@lru_cache(maxsize=1)
def get_hip_runtime_lib() -> HIPRuntimeLibrary:
    return HIPRuntimeLibrary()
