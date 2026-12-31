###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The native ZeroEP engine of this Cell for PyTorch: ``Native`` holds the C function table of ``libzero_ep.so``
(``zero_ep_api`` of src/c_api.cu) and ``Native.Engine`` is the engine of one rank, with the methods and checks of
main's pybind class ``primus_turbo.pytorch._C.zero_ep.Engine`` (csrc/pytorch/zero_ep/zero_ep.cpp, cacd0a7a). A
tensor the engine cannot take is a ``ValueError`` here, before any work; what the engine itself refuses or fails
at (a buffer generation out of order, a HIP or KFD error) a ``RuntimeError``. Nothing is loaded, allocated or
initialized at import."""

import ctypes
from typing import Optional, Sequence

import torch

from .symm_mem import _tensor_from_device_ptr

ERROR_SIZE = 1024
BAD_ARGUMENT = 1

_i32, _i64, _u64, _vp = ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_void_p
_p64, _pu64, _err = ctypes.POINTER(_i64), ctypes.POINTER(_u64), (ctypes.c_char_p, _i64)


def _fn(*args):
    return ctypes.CFUNCTYPE(_i32, *args, *_err)


# The fields of struct ZeroEpApi (src/c_api.cu), in order.
API_FIELDS = (
    ("version", _i32),
    ("create", _fn(_i64, _i64, _i64, _i64, _i64, _i64, _i64, _i64, _pu64, _pu64, _u64, _p64, ctypes.c_char_p,
                   ctypes.POINTER(_vp))),
    ("destroy", _fn(_vp)),
    ("add_routing_buffers", _fn(_vp, _i64, _pu64)),
    ("add_staging_buffers", _fn(_vp, _i64, _pu64, _pu64)),
    ("reset_staging_buffers", _fn(_vp, _i64)),
    ("num_buffers", _fn(_vp, _p64, _p64)),
    ("dispatch", _fn(_vp, _i64, _i64, _i64, _i64, _vp, _vp, _vp, _i64, _i64, _vp)),
    ("replay", _fn(_vp, _i64, _i64, _i64, _i64, _vp, _i64, _i64, _i64, _vp)),
    ("wait", _fn(_vp, _i64, _i64, _i64, _i64, _i64, _i64, _vp, _vp, _vp, _vp, _vp)),
    ("received_rows", _fn(_vp, _i64, _i64, _i64, _p64)),
    ("permuted_probs", _fn(_vp, _i64, _i64, _i64, _vp, _vp)),
    ("combine_post", _fn(_vp, _i64, _i64, _i64, _i64, _vp, _i32, _vp, _vp)),
    ("combine_final", _fn(_vp, _i64, _i64, _i64, _i64, _i64, _vp, _vp, _vp)),
    ("release", _fn(_vp, _p64, _p64, _i64, _p64, _p64, _i64, _vp)),
    ("overflow_flag", _fn(_vp, ctypes.POINTER(ctypes.POINTER(_i32)))),
    ("sizes", _fn(_i64, _i64, _i64, _i64, _p64, _p64, _p64)),
    ("device_info", _fn(_p64, ctypes.POINTER(_i32), _p64, ctypes.c_char_p, _i64)),
)
API_VERSION = 1


class ZeroEpApi(ctypes.Structure):
    _fields_ = list(API_FIELDS)


def _u64s(values: Sequence[int]):
    return (_u64 * max(1, len(values)))(*[int(v) for v in values])


def _i64s(values: Sequence[int]):
    return (_i64 * max(1, len(values)))(*[int(v) for v in values])


def _ptr(t: Optional[torch.Tensor]):
    return None if t is None else t.data_ptr()


class Native:
    """The function table of one build of the Cell, and the engine class over it."""

    def __init__(self, api: ZeroEpApi, label: str):
        if api.version != API_VERSION:
            raise RuntimeError(f"{label}: the library's API table is version {api.version}, not {API_VERSION}")
        self.api, self.label = api, label
        native = self

        class Engine(_Engine):
            _native = native

        self.Engine = Engine

    def call(self, name: str, *args) -> None:
        error = ctypes.create_string_buffer(ERROR_SIZE)
        status = getattr(self.api, name)(*args, error, ERROR_SIZE)
        if status:
            message = f"{self.label}: {name}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status == BAD_ARGUMENT else RuntimeError(message)

    # the static functions of main's Engine
    def routing_buffer_bytes(self, num_ranks, num_experts, max_tokens, num_topk) -> int:
        out = [_i64(), _i64(), _i64()]
        self.call("sizes", num_ranks, num_experts, max_tokens, num_topk, *map(ctypes.byref, out))
        return out[0].value

    def staging_signal_bytes(self) -> int:
        out = [_i64(), _i64(), _i64()]
        self.call("sizes", 1, 1, 1, 1, *map(ctypes.byref, out))
        return out[1].value

    def combine_ctrl_bytes(self) -> int:
        out = [_i64(), _i64(), _i64()]
        self.call("sizes", 1, 1, 1, 1, *map(ctypes.byref, out))
        return out[2].value

    def _device_info(self):
        node, uncached, queues = _i64(), _i32(), _i64()
        arch = ctypes.create_string_buffer(64)
        self.call("device_info", ctypes.byref(node), ctypes.byref(uncached), ctypes.byref(queues), arch, 64)
        return node.value, bool(uncached.value), queues.value, arch.value.decode()

    def kfd_node(self) -> int:
        """The KFD node of the current device."""
        return self._device_info()[0]

    def rows_uncached(self) -> bool:
        return self._device_info()[1]

    def lane_queues(self) -> int:
        return self._device_info()[2]

    def arch(self) -> str:
        return self._device_info()[3]


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


class _Engine:
    """One rank's engine (main's ``Engine``): the same constructor arguments and methods, on the calling thread's
    current device, which must be the one it was created on; work goes to torch's current stream there."""

    _native: Native

    def __init__(
        self,
        rank: int,
        num_ranks: int,
        num_experts: int,
        num_topk: int,
        max_tokens: int,
        num_queues: int,
        row_bytes: int,
        capacity: int,
        crecv_ptrs: Sequence[int],
        cctrl_ptrs: Sequence[int],
        part_ptr: int,
        kfd_nodes: Sequence[int],
        group: str,
    ):
        _check(
            len(crecv_ptrs) == num_ranks and len(cctrl_ptrs) == num_ranks and part_ptr != 0
            and len(kfd_nodes) == num_ranks,
            "needs every rank's combine receive buffer, control words and KFD node and a partial buffer",
        )
        self.num_ranks, self.num_experts, self.num_topk = num_ranks, num_experts, num_topk
        self.row_bytes, self.capacity = row_bytes, capacity
        self.device = torch.cuda.current_device()
        handle = _vp()
        self._native.call(
            "create", rank, num_ranks, num_experts, num_topk, max_tokens, num_queues, row_bytes, capacity,
            _u64s(crecv_ptrs), _u64s(cctrl_ptrs), part_ptr, _i64s(kfd_nodes), group.encode(), ctypes.byref(handle),
        )
        self._handle = handle.value

    def _engine(self):
        if self._handle is None:
            raise RuntimeError("ZeroEP engine destroyed")
        if torch.cuda.current_device() != self.device:
            raise ValueError(f"the engine is on device {self.device}, the current device is {torch.cuda.current_device()}")
        return self._handle

    def _stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    def _rows(self, t: torch.Tensor, name: str) -> None:
        _check(
            isinstance(t, torch.Tensor) and t.is_cuda and t.device.index == self.device and t.dim() == 2
            and t.is_contiguous() and t.size(1) * t.element_size() == self.row_bytes,
            f"{name}: contiguous [rows, hidden] on device {self.device}, rows of {self.row_bytes} bytes",
        )

    def destroy(self) -> None:
        if self._handle is not None:
            handle, self._handle = self._handle, None
            self._native.call("destroy", handle)

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass

    def add_routing_buffers(self, count: int, ctrl_ptrs: Sequence[int]) -> None:
        engine = self._engine()
        _check(len(ctrl_ptrs) == self.num_ranks, "one block per rank")
        self._native.call("add_routing_buffers", engine, count, _u64s(ctrl_ptrs))

    def add_staging_buffers(self, count: int, rows_ptrs: Sequence[int], signal_ptrs: Sequence[int]) -> None:
        engine = self._engine()
        _check(len(rows_ptrs) == self.num_ranks and len(signal_ptrs) == self.num_ranks,
               "one staging block and one signal block per rank")
        self._native.call("add_staging_buffers", engine, count, _u64s(rows_ptrs), _u64s(signal_ptrs))

    def reset_staging_buffers(self, capacity: int) -> None:
        self._native.call("reset_staging_buffers", self._engine(), capacity)
        self.capacity = capacity

    def _num_buffers(self):
        routing, staging = _i64(), _i64()
        self._native.call("num_buffers", self._engine(), ctypes.byref(routing), ctypes.byref(staging))
        return routing.value, staging.value

    def num_routing_buffers(self) -> int:
        return self._num_buffers()[0]

    def num_staging_buffers(self) -> int:
        return self._num_buffers()[1]

    def dispatch(self, x, topk_idx, probs, epoch, rbuf, rgen, sbuf, sgen) -> None:
        engine = self._engine()
        self._rows(x, "x")
        _check(
            isinstance(topk_idx, torch.Tensor) and topk_idx.device == x.device and topk_idx.dtype == torch.int64
            and topk_idx.dim() == 2 and topk_idx.is_contiguous() and topk_idx.size(0) == x.size(0)
            and topk_idx.size(1) == self.num_topk,
            "topk_idx: contiguous int64 [T, num_topk]",
        )
        _check(
            isinstance(probs, torch.Tensor) and probs.device == x.device and probs.dtype == torch.float32
            and probs.is_contiguous() and probs.shape == topk_idx.shape,
            "probs: contiguous fp32 [T, num_topk]",
        )
        self._native.call(
            "dispatch", engine, rbuf, rgen, sbuf, sgen, topk_idx.data_ptr(), probs.data_ptr(), x.data_ptr(),
            x.size(0), epoch, self._stream(),
        )

    def replay(self, x, epoch, route_epoch, rbuf, rgen, sbuf, sgen) -> None:
        engine = self._engine()
        self._rows(x, "x")
        self._native.call(
            "replay", engine, rbuf, rgen, sbuf, sgen, x.data_ptr(), x.size(0), epoch, route_epoch, self._stream()
        )

    def _counts(self, group_lens, group_offs) -> None:
        local = self.num_experts // self.num_ranks
        for t, n, name in ((group_lens, local, "group_lens"), (group_offs, local + 1, "group_offs")):
            _check(
                isinstance(t, torch.Tensor) and t.is_cuda and t.device.index == self.device
                and t.dtype == torch.int64 and t.numel() == n and t.is_contiguous(),
                f"{name}: contiguous int64 [{n}]",
            )

    def wait(self, epoch, route_epoch, rbuf, rgen, sbuf, sgen, group_lens, group_offs, out, x) -> None:
        engine = self._engine()
        self._counts(group_lens, group_offs)
        self._rows(out, "out")
        self._rows(x, "x")
        self._native.call(
            "wait", engine, rbuf, rgen, sbuf, sgen, epoch, route_epoch, group_lens.data_ptr(),
            group_offs.data_ptr(), out.data_ptr(), x.data_ptr(), self._stream(),
        )

    def received_rows(self, route_epoch, rbuf, rgen) -> int:
        rows = _i64()
        self._native.call("received_rows", self._engine(), rbuf, rgen, route_epoch, ctypes.byref(rows))
        return rows.value

    def permuted_probs(self, route_epoch, rbuf, rgen, out) -> None:
        engine = self._engine()
        _check(
            isinstance(out, torch.Tensor) and out.is_cuda and out.device.index == self.device
            and out.dtype == torch.float32 and out.is_contiguous() and out.numel() >= self.capacity,
            "out: contiguous fp32 [capacity]",
        )
        self._native.call("permuted_probs", engine, rbuf, rgen, route_epoch, out.data_ptr(), self._stream())

    def combine_post(self, y, route_epoch, rbuf, rgen, seq, weighted, grad_permuted_probs) -> None:
        engine = self._engine()
        hidden = self.row_bytes // 2
        _check(
            isinstance(y, torch.Tensor) and y.is_cuda and y.device.index == self.device and y.dtype == torch.bfloat16
            and y.dim() == 2 and y.size(1) == hidden and y.is_contiguous(),
            "y: contiguous bf16 [received rows, hidden]",
        )
        gpp = grad_permuted_probs
        _check(
            gpp is None or (
                isinstance(gpp, torch.Tensor) and gpp.device == y.device and gpp.dtype == torch.float32
                and gpp.is_contiguous() and gpp.size(0) >= y.size(0)
            ),
            "grad_permuted_probs: contiguous fp32, one per received row",
        )
        self._native.call(
            "combine_post", engine, rbuf, rgen, route_epoch, seq, y.data_ptr(), int(bool(weighted)), _ptr(gpp),
            self._stream(),
        )

    def combine_final(self, route_epoch, rbuf, rgen, seq, out, grad_probs) -> None:
        engine = self._engine()
        hidden = self.row_bytes // 2
        _check(
            isinstance(out, torch.Tensor) and out.is_cuda and out.device.index == self.device
            and out.dtype == torch.bfloat16 and out.dim() == 2 and out.size(1) == hidden and out.is_contiguous(),
            "out: contiguous bf16 [T, hidden]",
        )
        gp = grad_probs
        _check(
            gp is None or (
                isinstance(gp, torch.Tensor) and gp.device == out.device and gp.dtype == torch.float32
                and gp.is_contiguous() and gp.dim() == 2 and gp.size(0) == out.size(0)
                and gp.size(1) == self.num_topk
            ),
            "grad_probs: contiguous fp32 [T, num_topk]",
        )
        self._native.call(
            "combine_final", engine, rbuf, rgen, route_epoch, seq, out.size(0), out.data_ptr(), _ptr(gp),
            self._stream(),
        )

    def release(self, routing_buffers, routing_gens, staging_buffers, staging_gens) -> None:
        engine = self._engine()
        _check(
            len(routing_buffers) == len(routing_gens) and len(staging_buffers) == len(staging_gens),
            "one generation per buffer",
        )
        self._native.call(
            "release", engine, _i64s(routing_buffers), _i64s(routing_gens), len(routing_buffers),
            _i64s(staging_buffers), _i64s(staging_gens), len(staging_buffers), self._stream(),
        )

    def overflow_flag(self) -> torch.Tensor:
        flag = ctypes.POINTER(_i32)()
        self._native.call("overflow_flag", self._engine(), ctypes.byref(flag))
        address = ctypes.cast(flag, _vp).value
        return _tensor_from_device_ptr(address, (1,), torch.int32, self.device)
