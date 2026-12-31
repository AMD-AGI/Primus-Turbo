###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Cell's library (``src/c_api.cu``) bound with ctypes, with the Python interface of production's
``primus_turbo.pytorch._C.zero_collective`` and ``.zero_collective_gemm`` (csrc/pytorch/zero_collective,
zero_collective_gemm at cacd0a7a): ``Poster``, the queries and the collective GEMMs, with the same arguments,
defaults and tensor checks. The copied host code (``workspace``, ``pusher``, ``plan``, ``op``) calls it where
production calls the extension.

``Native(zero_symbol)`` takes the library's one exported function, ``zero_symbol(name)``, which gives the address of
each C function by name. A status of 1 raises ``ValueError``, any other nonzero one ``RuntimeError``; both carry the
library's message. Every launch goes to torch's current stream of the current device.
"""

import ctypes

import torch

ERROR_SIZE = 1024
BAD_ARGUMENT = 1

_I64, _I32, _P = ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p
_I64P = ctypes.POINTER(ctypes.c_int64)
_ERR = [ctypes.c_char_p, _I64]
# name -> argument types (the error buffer and its size last); every function returns int32
_SIGNATURES = {
    "poster_create": [ctypes.c_char_p, _I64, _I64, _I64P, _I64, ctypes.POINTER(_P)] + _ERR,
    "poster_destroy": [_P] + _ERR,
    "poster_post_pieces": [
        _P,
        _I64,
        _I64,
        _I64P,
        _I64P,
        _I64P,
        _I64P,
        _I64,
        _I64,
        _I32,
        _I64,
        _I64,
        _I64P,
        _I64,
    ]
    + [_I32, _P, _I32, _I32, _I64, _I64, _I64, _P]
    + _ERR,
    "poster_post_xfers": [_P, _I64, _I64P, _I64P, _I64, _I64, _I32, _I64, _I32, _P, _I64, _I64, _I64, _P]
    + _ERR,
    "poster_join": [_P, _P] + _ERR,
    "poster_num_queues": [_P, _I64P] + _ERR,
    "poster_queue_state": [_P, _I64P, _I64, _I64P] + _ERR,
    "join_call": [ctypes.POINTER(_P), _I64, _I64, _I64, _I64P, _I64P, _I64, _P] + _ERR,
    "query": [_I64, _I64, _I64, ctypes.c_char_p, _I64P] + _ERR,
    "gemm_tile": [_I64P] + _ERR,
    "ag_gemm": [
        _P,
        _P,
        _P,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I32,
        _I64P,
        _I64,
        _I64,
        _I64,
        _P,
    ]
    + _ERR,
    "gemm_rs": [_P, _P, _P, _P, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64P, _I64, _I64]
    + [_I64, _I64, _I64, _P]
    + _ERR,
    "a2a_gemm": [
        _P,
        _P,
        _P,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I64,
        _I32,
        _I64P,
        _I64,
        _I64,
        _I64,
        _P,
    ]
    + _ERR,
    "gemm_a2a": [_P, _P, _P, _P, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64P, _I64, _I64, _I64, _P]
    + _ERR,
}


def _array(values):
    values = [int(v) for v in values]
    return (ctypes.c_int64 * max(1, len(values)))(*values)


def _stream():
    return torch._C._cuda_getCurrentRawStream(torch.cuda.current_device())


class Native:
    """The library's functions under production's names. ``zero_symbol``: the ctypes function of the library's
    exported ``zero_symbol``."""

    def __init__(self, zero_symbol):
        zero_symbol.restype = ctypes.c_void_p
        zero_symbol.argtypes = [ctypes.c_char_p]
        self._fn = {}
        for name, argtypes in _SIGNATURES.items():
            address = zero_symbol(name.encode())
            if address:  # a library without the collective GEMMs (the standalone collectives) has fewer
                self._fn[name] = ctypes.CFUNCTYPE(ctypes.c_int32, *argtypes)(address)
        native = self

        class Poster(_Poster):
            _native = native

        self.Poster = Poster
        # what does not change in a process, asked once (production's runtime caches them too)
        self._arch = "gfx1250" if self._query(5) == 1250 else "gfx950"
        self._max_copy_bytes = self._query(0)
        self._tiles = []
        if "gemm_tile" in self._fn:
            tile = (ctypes.c_int64 * 5)()
            self.call("gemm_tile", tile)
            self._tiles = [list(tile)]

    def call(self, name, *arguments):
        if name not in self._fn:
            raise RuntimeError(f"the Cell's library has no function {name}")
        error = ctypes.create_string_buffer(ERROR_SIZE)
        status = self._fn[name](*arguments, error, ERROR_SIZE)
        if status:
            message = f"zero {name}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status == BAD_ARGUMENT else RuntimeError(message)

    def _query(self, what, a=0, b=0, owner=None):
        out = ctypes.c_int64()
        self.call("query", what, a, b, owner, ctypes.byref(out))
        return out.value

    # ---- production's zero_collective module ----

    def arch(self):
        return self._arch

    def max_copy_bytes(self):
        return self._max_copy_bytes

    def kfd_node(self, device):
        return self._query(1, device)

    def link_engine(self, node, peer):
        return self._query(2, node, peer)

    def num_engines(self, node):
        return self._query(3, node)

    def lane_queues(self, owner):
        return self._query(4, owner=owner.encode())

    def join_call(self, posters, epoch_word, epoch_floor, counters, counts):
        handles = (ctypes.c_void_p * max(1, len(posters)))(*[p._handle() for p in posters])
        self.call(
            "join_call",
            handles,
            len(posters),
            epoch_word,
            epoch_floor,
            _array(counters),
            _array(counts),
            len(counters),
            _stream(),
        )

    def reduce(
        self, own, bank, out, flags, epoch, slot_bytes, num_ranks, rank, chunks, num_blocks,
        epoch_word=0, bank_bytes=0, epoch_floor=0, done=0, tiles=0,
    ):  # fmt: skip
        if not (
            isinstance(out, torch.Tensor)
            and out.is_cuda
            and out.get_device() == torch.cuda.current_device()
            and out.is_contiguous()
            and out.dtype in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "zero reduce: out must be a contiguous bf16 or fp32 tensor on the current device"
            )
        self.call(
            "reduce", own, bank, out.data_ptr(), out.numel(), 0 if out.dtype == torch.bfloat16 else 1, flags, epoch,
            slot_bytes, num_ranks, rank, chunks, num_blocks, epoch_word, bank_bytes, epoch_floor, done, tiles,
            _stream(),
        )  # fmt: skip

    # ---- production's zero_gemm module (the tile geometry only) ----

    def gemm_tiles(self):
        return [list(t) for t in self._tiles]

    # ---- production's zero_collective_gemm module ----

    def ag_gemm(
        self, a, b, out, bank, flags, epoch, num_ranks, rank, chunks, seg_swizzle, tile,
        epoch_word=0, bank_bytes=0, epoch_floor=0,
    ):  # fmt: skip
        M, N, K = _check_operands(a, b)
        _check_matrix(out, "out", num_ranks * M, N)
        self.call(
            "ag_gemm", a.data_ptr(), b.data_ptr(), out.data_ptr(), M, N, K, bank, flags, epoch, num_ranks, rank,
            chunks, int(bool(seg_swizzle)), _array(tile), epoch_word, bank_bytes, epoch_floor, _stream(),
        )  # fmt: skip

    def gemm_rs(
        self, a, b, out, stage, bank, flags, counters, epoch, num_ranks, rank, chunks, tile,
        first_tile=0, num_tiles=0, epoch_word=0, bank_bytes=0, epoch_floor=0,
    ):  # fmt: skip
        rows, N, K = _check_operands(a, b)
        if not 1 <= num_ranks or rows % num_ranks:
            raise ValueError(f"a has {rows} rows, not a multiple of {num_ranks} ranks")
        M = rows // num_ranks
        _check_matrix(out, "out", M, N)
        stage_ptr = None
        if num_ranks > 1:
            if stage is None:
                raise ValueError("zero_gemm_rs: no staging buffer")
            _check_matrix(stage, "stage", (num_ranks - 1) * M, N)
            stage_ptr = stage.data_ptr()
        self.call(
            "gemm_rs", a.data_ptr(), b.data_ptr(), out.data_ptr(), stage_ptr, M, N, K, bank, flags, counters, epoch,
            num_ranks, rank, chunks, _array(tile), first_tile, num_tiles, epoch_word, bank_bytes, epoch_floor,
            _stream(),
        )  # fmt: skip

    def a2a_gemm(
        self, a, b, out, bank, flags, epoch, num_ranks, rank, chunks, stagger, tile,
        epoch_word=0, bank_bytes=0, epoch_floor=0,
    ):  # fmt: skip
        if a.dim() != 2 or b.dim() != 2:
            raise ValueError("a and b must be matrices")
        rows, K = a.shape
        N = b.shape[0]
        if not 1 <= num_ranks or rows % num_ranks:
            raise ValueError(f"a has {rows} rows, not a multiple of {num_ranks} ranks")
        M = rows // num_ranks
        _check_matrix(a, "a", rows, K)
        _check_matrix(b, "b", N, num_ranks * K)
        _check_matrix(out, "out", M, N)
        self.call(
            "a2a_gemm", a.data_ptr(), b.data_ptr(), out.data_ptr(), M, N, K, bank, flags, epoch, num_ranks, rank,
            chunks, int(bool(stagger)), _array(tile), epoch_word, bank_bytes, epoch_floor, _stream(),
        )  # fmt: skip

    def gemm_a2a(
        self, a, b, out, stage, counters, num_ranks, rank, chunks, tile, epoch_word=0, bank_bytes=0, epoch_floor=0,
    ):  # fmt: skip
        M, NR, K = _check_operands(a, b)
        if not 1 <= num_ranks or NR % num_ranks:
            raise ValueError(f"b has {NR} rows, not a multiple of {num_ranks} ranks")
        N = NR // num_ranks
        _check_matrix(out, "out", num_ranks * M, N)
        stage_ptr = None
        if num_ranks > 1:
            if stage is None:
                raise ValueError("zero_gemm_a2a: no staging buffer")
            _check_matrix(stage, "stage", (num_ranks - 1) * M, N)
            stage_ptr = stage.data_ptr()
        self.call(
            "gemm_a2a", a.data_ptr(), b.data_ptr(), out.data_ptr(), stage_ptr, M, N, K, counters, num_ranks, rank,
            chunks, _array(tile), epoch_word, bank_bytes, epoch_floor, _stream(),
        )  # fmt: skip


class _Poster:
    """production's ``zero_collective.Poster``: ``Poster(owner, num_queues, first_engine=0)`` or ``Poster(owner,
    engines)`` (a list: queue i on SDMA engine engines[i])."""

    _native = None

    def __init__(self, owner, num_queues_or_engines, first_engine=0):
        handle = ctypes.c_void_p()
        if isinstance(num_queues_or_engines, (list, tuple)):
            engines = list(num_queues_or_engines)
            self._native.call(
                "poster_create", owner.encode(), 0, 0, _array(engines), len(engines), ctypes.byref(handle)
            )
        else:
            self._native.call(
                "poster_create",
                owner.encode(),
                num_queues_or_engines,
                first_engine,
                None,
                0,
                ctypes.byref(handle),
            )
        self._ptr = handle.value

    def _handle(self):
        if not self._ptr:
            raise ValueError("poster destroyed")
        return self._ptr

    def post_pieces(
        self, chunks, chunk_bytes, srcs, dsts, flags, polls, poll_ref, poll_ge, flag_value, blocks=0,
        order_rot=(), defer=False, pair=None, chain=False, signal=True, epoch_word=0, bank_bytes=0, epoch_floor=0,
    ):  # fmt: skip
        n = len(dsts)
        if not (len(srcs) == len(flags) == len(polls) == n):
            raise ValueError("one source, destination, flag and poll per peer")
        order_rot = list(order_rot)
        self._native.call(
            "poster_post_pieces", self._handle(), chunks, chunk_bytes, _array(srcs), _array(dsts), _array(flags),
            _array(polls), n, poll_ref, int(bool(poll_ge)), flag_value, blocks, _array(order_rot), len(order_rot),
            int(bool(defer)), None if pair is None else pair._handle(), int(bool(chain)), int(bool(signal)),
            epoch_word, bank_bytes, epoch_floor, _stream(),
        )  # fmt: skip

    def post_xfers(
        self, chunks, xfers, poll_ref, poll_ge, flag_value, defer=False, pair=None, epoch_word=0, bank_bytes=0,
        epoch_floor=0,
    ):  # fmt: skip
        values = [v for x in xfers for v in x]
        self._native.call(
            "poster_post_xfers", self._handle(), chunks, _array(values), _array([len(x) for x in xfers]),
            len(xfers), poll_ref, int(bool(poll_ge)), flag_value, int(bool(defer)),
            None if pair is None else pair._handle(), epoch_word, bank_bytes, epoch_floor, _stream(),
        )  # fmt: skip

    def join(self):
        self._native.call("poster_join", self._handle(), _stream())

    def num_queues(self):
        out = ctypes.c_int64()
        self._native.call("poster_num_queues", self._handle(), ctypes.byref(out))
        return out.value

    def queue_state(self):
        out, count = (ctypes.c_int64 * 48)(), ctypes.c_int64()
        self._native.call("poster_queue_state", self._handle(), out, 16, ctypes.byref(count))
        return [list(out[3 * i : 3 * i + 3]) for i in range(min(16, count.value))]

    def destroy(self):
        if self._ptr:
            ptr, self._ptr = self._ptr, None
            self._native.call("poster_destroy", ptr)

    def __del__(self):  # production's pybind Poster destroys its queues with the object
        try:
            self.destroy()
        except Exception:
            pass


# ---- production's tensor checks (csrc/pytorch/zero_collective/common.hpp) ----


def _check_matrix(t, name, rows, cols):
    if not (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.get_device() == torch.cuda.current_device()
        and t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.is_contiguous()
    ):
        raise ValueError(f"{name}: contiguous bf16 matrix on the current device expected")
    if tuple(t.shape) != (rows, cols):
        raise ValueError(f"{name} is [{t.shape[0]}, {t.shape[1]}], expected [{rows}, {cols}]")
    if t.data_ptr() % 16:
        raise ValueError(f"{name}: not 16-byte aligned")


def _check_operands(a, b):
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dim() == 2 and b.dim() == 2):
        raise ValueError("a and b must be matrices")
    (rows, K), N = a.shape, b.shape[0]
    _check_matrix(a, "a", rows, K)
    _check_matrix(b, "b", N, K)
    if max(rows, N, K) >= 1 << 31:
        raise ValueError(f"a [{rows}, {K}], b [{N}, {K}]: dimensions must be below 2^31")
    return rows, N, K
