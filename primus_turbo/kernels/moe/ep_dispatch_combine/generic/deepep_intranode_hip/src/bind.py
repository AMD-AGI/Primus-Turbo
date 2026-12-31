###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)`` for the entry ``context``: ``function`` is ``deepep_intranode_hip_api`` of ``capi.cu``,
which returns the Cell's function table (``struct Api``: a version, the IPC handle size, then the C functions of
the context and of the launches). ``bind`` returns
``context(group, num_nvl_bytes, *, comm_stream=None, force_current_stream=False)``, which makes a
``runtime.Context`` (collective). Each C function returns 0, or a status with a message: 1 and 2 become
``ValueError``, others ``RuntimeError``.
"""

import ctypes


from .runtime import KERNEL, Context

API_VERSION = 3
ERROR_SIZE = 1024
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2

P, I32, I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
ERR = [ctypes.c_char_p, I64]
# the C signatures, in the order of struct Api
SIGNATURES = {
    "create": [I64, P, ctypes.POINTER(P), ctypes.c_char_p] + ERR,
    "open": [P, I32, I32, ctypes.c_char_p] + ERR,
    "destroy": [P, P] + ERR,
    # ..., stream, the stream to fork from and whether to, wait, the two count outputs
    "notify_dispatch": [P, P, P, I32, I32, P, P, P, I32, I32, I32, P, P, I32, I32, P, P] + ERR,
    # ..., stream, the stream to fork from and whether to, the stream to join and whether to
    "dispatch": [P, P, I32] + [P] * 10 + [I32] + [P] * 3 + [I32] * 11 + [P, P, I32, P, I32] + ERR,
    "combine": [P, I32] + [P] * 10 + [I32] * 7 + [P, P, I32, P, I32] + ERR,
}


class _Table(ctypes.Structure):
    _fields_ = [("version", I32), ("ipc_handle_size", I32)] + [(name, P) for name in SIGNATURES]


class Api:
    """The C functions of the table as Python callables that raise on a nonzero status. Pointers, streams
    (``cuda_stream``) and sizes are passed as Python integers."""

    def __init__(self, table: _Table) -> None:
        if table.version != API_VERSION:
            raise RuntimeError(f"{KERNEL}: the library has API version {table.version}, the binding {API_VERSION}")
        self.ipc_handle_size = table.ipc_handle_size
        self._fns = {name: ctypes.CFUNCTYPE(I32, *argtypes)(getattr(table, name)) for name, argtypes in SIGNATURES.items()}
        self._error = ctypes.create_string_buffer(ERROR_SIZE)  # a call fills it only when it fails
        self._counts = (I32 * (1 + 1024))()  # the receive counts of notify_dispatch's wait

    def _raise(self, name, status):
        message = f"{KERNEL}: {name}: status {status}: {self._error.value.decode(errors='replace')}"
        raise ValueError(message) if status in (BAD_ARGUMENT, OUT_OF_CONTRACT) else RuntimeError(message)

    def create(self, num_nvl_bytes, stream):
        handle, ipc = P(), ctypes.create_string_buffer(self.ipc_handle_size)
        status = self._fns["create"](num_nvl_bytes, stream, ctypes.byref(handle), ipc, self._error, ERROR_SIZE)
        if status:
            self._raise("create", status)
        return handle.value, ipc.raw

    def open(self, handle, rank, num_ranks, handles: bytes):
        if len(handles) != num_ranks * self.ipc_handle_size:
            raise ValueError(f"{KERNEL}: {num_ranks} IPC handles of {self.ipc_handle_size} bytes")
        status = self._fns["open"](handle, rank, num_ranks, handles, self._error, ERROR_SIZE)
        if status:
            self._raise("open", status)

    def destroy(self, handle, stream):
        status = self._fns["destroy"](handle, stream, self._error, ERROR_SIZE)
        if status:
            self._raise("destroy", status)

    def notify_dispatch(self, *args, wait, num_local_experts):
        """The launch; with ``wait``, ``(num_recv_tokens, [count per local expert])`` once they arrived."""
        counts = ctypes.addressof(self._counts)
        status = self._fns["notify_dispatch"](
            *args, int(wait), counts, counts + 4, self._error, ERROR_SIZE
        )
        if status:
            self._raise("notify_dispatch", status)
        if wait:
            return self._counts[0], self._counts[1 : 1 + num_local_experts]
        return None

    def dispatch(self, *args):
        status = self._fns["dispatch"](*args, self._error, ERROR_SIZE)
        if status:
            self._raise("dispatch", status)

    def combine(self, *args):
        status = self._fns["combine"](*args, self._error, ERROR_SIZE)
        if status:
            self._raise("combine", status)


def bind(function, name):
    if name != "context":
        raise ValueError(f"{KERNEL}: entry {name!r} is not native (only 'context' is)")
    function.restype = ctypes.POINTER(_Table)
    function.argtypes = []
    api = Api(function().contents)

    def context(group, num_nvl_bytes, *, comm_stream=None, force_current_stream=False):
        """A ``runtime.Context`` of ``group`` with an NVL buffer of ``num_nvl_bytes`` (collective)."""
        return Context(api, group, num_nvl_bytes, comm_stream=comm_stream, force_current_stream=force_current_stream)

    return context
