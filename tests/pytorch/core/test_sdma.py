###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel-driven SDMA queues (primus_turbo.pytorch.core.sdma, primus_turbo.flydsl.utils.sdma): a kernel stores
rows with system scope, then copies them to GPU 1 through the queue with a FENCE after, in the same kernel."""

import ctypes

import flydsl.compiler as flyc
import flydsl.expr as fx
import primus_turbo.pytorch._C.runtime as runtime
import pytest
import torch
from flydsl._mlir.dialects import vector
from flydsl.compiler.ast_rewriter import ASTRewriter

from primus_turbo.flydsl.utils import sdma
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
)
from primus_turbo.pytorch.core.sdma import SharedSdmaQueues, sdma_unavailable_reason

_ROW_BYTES = 7168 * 2
_THREADS = 256
# sc0 | sc1 | nt: the engine reads memory, not the L2
_SYS_STORE = 19


def _skip_reason():
    if torch.cuda.device_count() < 2:
        return "needs 2 GPUs"
    return sdma_unavailable_reason(0)


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))


@ASTRewriter.transform
def _send_rows(table_res, src, dst, flag, rows, value):
    ring, rptr, wptr, doorbell, reserved, committed = sdma.load_queue(table_res, fx.Int32(1))
    nbytes = rows * fx.Int32(sdma.SDMA_COPY_BYTES) + fx.Int32(sdma.SDMA_FENCE_BYTES)
    start, at = sdma.reserve(ring, reserved, rptr, sdma._i64(nbytes))
    k = fx.Int32(0)
    while k < rows:
        off = sdma._i64(k) * fx.Int64(_ROW_BYTES)
        sdma.write_words(
            ring,
            at + sdma._i64(k * fx.Int32(sdma.SDMA_COPY_BYTES)),
            sdma.copy_packet(src + off, dst + off, fx.Int32(_ROW_BYTES)),
            7,
        )
        k = k + fx.Int32(1)
    sdma.write_words(
        ring, at + sdma._i64(rows * fx.Int32(sdma.SDMA_COPY_BYTES)), sdma.fence_packet(flag, value), 4
    )
    sdma.commit(wptr, doorbell, committed, start, at + sdma._i64(nbytes), reserved, fx.Int32(1))
    # resident until the copy lands: a kernel's end writes its L2 back, which would hide a stale read
    sdma.wait_value(flag, fx.Int32(0), value, fx.Int32(1), fx.Int32(0))


@flyc.kernel(name="test_sdma_store_then_copy", known_block_size=[_THREADS, 1, 1])
def _store_then_copy(
    SRC: fx.Tensor, TABLE: fx.Tensor, ARGS: fx.Tensor, value: fx.Int32, nvec: fx.Int32, rows: fx.Int32
):
    tid = fx.thread_idx.x
    src_res = create_buffer_resource(SRC, max_size=True)
    vec = vector.from_elements(fx.T.vec(4, fx.T.i32), [fx.as_ir_value(value)] * 4)
    i = tid
    while i < nvec:
        buffer_store(vec, src_res, i * fx.Int32(4), cache_modifier=_SYS_STORE)
        i = i + fx.Int32(_THREADS)
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    if tid == fx.Int32(0):
        args_res = create_buffer_resource(ARGS, max_size=True)
        src = buffer_load(args_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64)
        dst = buffer_load(args_res, fx.Int32(1), vec_width=1, dtype=fx.T.i64)
        flag = buffer_load(args_res, fx.Int32(2), vec_width=1, dtype=fx.T.i64)
        _send_rows(create_buffer_resource(TABLE, max_size=True), src, dst, flag, rows, value)


@flyc.jit
def _launch(src, table, args, value: fx.Int32, nvec: fx.Int32, rows: fx.Int32, stream: fx.Stream):
    _store_then_copy(src, table, args, value, nvec, rows).launch(
        grid=(1, 1, 1), block=(_THREADS, 1, 1), stream=stream
    )


@pytest.fixture(scope="module")
def queues():
    # the engine of GPU 0 writes GPU 1's memory: map it into GPU 0's address space
    hip = ctypes.CDLL("libamdhip64.so")
    for a, b in ((0, 1), (1, 0)):
        hip.hipSetDevice(a)
        hip.hipDeviceEnablePeerAccess(b, 0)
    hip.hipSetDevice(0)
    torch.cuda.set_device(0)
    shared = SharedSdmaQueues.acquire(0, (-1, runtime.SdmaQueues.kfd_node(1)))
    yield shared
    shared.release()


@pytest.mark.parametrize("rows", [1, 64])
def test_store_then_copy_lands(queues, rows):
    """Rows a kernel stores with system scope reach GPU 1 through the queue; enough launches to wrap the ring."""
    src = torch.zeros(rows * _ROW_BYTES // 4, dtype=torch.int32, device="cuda:0")
    dst = torch.zeros(rows * _ROW_BYTES // 4, dtype=torch.int32, device="cuda:1")
    flag = torch.zeros(4, dtype=torch.int32, device="cuda:1")
    args = torch.tensor([src.data_ptr(), dst.data_ptr(), flag.data_ptr()], dtype=torch.int64, device="cuda:0")
    # each launch reserves rows * 28 + 16 bytes; go round the 256 KiB ring at least once
    launches = max(8, sdma.SDMA_RING_BYTES // (rows * sdma.SDMA_COPY_BYTES + sdma.SDMA_FENCE_BYTES) + 2)
    for value in range(1, launches + 1):
        src.fill_(-value)
        torch.cuda.synchronize(0)
        _launch(src, queues.table(), args, value, src.numel() // 4, rows, torch.cuda.current_stream())
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        assert int(flag[0].item()) == value
        assert bool((dst == value).all()), f"launch {value}: GPU 1 did not get the rows"
