###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``context(group, ...)``, ``run(ctx, a, b, out, ...)`` and ``ctx.release()``: async TP's pipelined GEMM +
reduce-scatter.

``out [m, n]`` = rows ``[rank * m, (rank + 1) * m)`` of the sum over the R ranks of ``a @ op(b)``: ``a`` ``[R * m, k]``
this rank's operand, ``b`` ``[n, k]`` (``layout="NT"``, ``op(b) = b.T``) or ``[k, n]`` (``layout="NN"``). The partial
products are ``torch.mm`` (``aten.mm.out``) on ``num_splits`` row chunks; ``hipMemcpyAsync`` scatters them into the
peers' slots of a symmetric buffer; a Triton kernel sums this rank's slots (see ``pipeline.py``).

The context is the state between calls: the symmetric workspace (HIP IPC memory and signal pads, mapped on every
rank), the comm and gemm streams, the local output buffers, events and row indices per shape. Creating it and releasing
it are collective over the group; so is a call that grows the workspace (the first call of a larger shape). Calls on
one context are issued in the same order on every rank of the group.
"""

import torch
import torch.distributed as dist

from .hip_runtime import HIPRuntimeLibrary
from .pipeline import pipeline_matmul_scatter_out
from .symm_mem import _DEFAULT_SIGNAL_PAD_SIZE, SymmetricMemory

LAYOUTS = ("NT", "NN")
DTYPES = (torch.bfloat16, torch.float16)
REDUCE_OPS = ("sum", "avg")
MAX_SPLITS = 8
MAX_DIM = 1 << 31


class Context:
    """What a group's calls share (see the module). ``comm_streams`` the streams that copy to the peers (default one
    per rank, as main's tests), ``gemm_streams`` the number of streams the GEMMs run on: 1 (default) runs them on the
    caller's current stream, more on that many streams of the context."""

    def __init__(self, group, comm_streams=None, gemm_streams=1):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must be a torch.distributed ProcessGroup")
        size = group.size()
        comm_streams = size if comm_streams is None else comm_streams
        for name, value in (("comm_streams", comm_streams), ("gemm_streams", gemm_streams)):
            if type(value) is not int or not 1 <= value <= 16:
                raise ValueError(f"{name} must be an int in [1, 16], not {value!r}")
        self.group = group
        self.rank = group.rank()
        self.num_ranks = size
        self.device = torch.cuda.current_device()
        self.lib = HIPRuntimeLibrary()
        self.comm_streams = [torch.cuda.Stream() for _ in range(comm_streams)]
        self.gemm_streams = [] if gemm_streams == 1 else [torch.cuda.Stream() for _ in range(gemm_streams)]
        self.symm_mem = None
        self.local_bufs = {}
        self.events = {}
        self.row_indices = {}
        self.released = False

    def workspace(self, min_size, min_signal_pad_size=0):
        """The symmetric memory, regrown (collectively, outside graph capture) when it is too small, as main's
        ``get_symm_mem_workspace`` does for a group."""
        sm = self.symm_mem
        buf_size = sm.buffer_size if sm is not None else 0
        sig_size = sm.signal_pad_size if sm is not None else 0
        if sm is None or buf_size < min_size or sig_size < min_signal_pad_size:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"the async TP workspace needs {min_size} bytes but has {buf_size}; run one eager call of "
                    "the largest shape before CUDA graph capture"
                )
            new = SymmetricMemory(
                self.group,
                max(buf_size, min_size),
                signal_pad_size=max(sig_size, min_signal_pad_size, _DEFAULT_SIGNAL_PAD_SIZE),
            )
            if sm is not None:
                sm.destroy()
            self.symm_mem = new
        return self.symm_mem

    def release(self):
        """Collective: wait for this device's work, then free the symmetric memory once every rank has closed its
        mappings, the buffers and the streams. The context cannot be used afterwards."""
        if self.released:
            return
        self.released = True
        torch.cuda.synchronize(self.device)
        if self.symm_mem is not None:
            self.group.barrier()
            self.symm_mem.destroy(barrier=True)
        self.symm_mem = None
        self.local_bufs.clear()
        self.events.clear()
        self.row_indices.clear()
        self.comm_streams = self.gemm_streams = []


def context(group, *, comm_streams=None, gemm_streams=1):
    """Create the context of ``group`` (collective). Allocates nothing on the GPU but streams; the workspace is
    allocated by the first call that needs it."""
    return Context(group, comm_streams, gemm_streams)


def _check(ctx, a, b, out, layout, reduce_op, num_splits, sdma):
    if not isinstance(ctx, Context) or ctx.released:
        raise ValueError("ctx must be a live context of this Cell (context(group))")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    if reduce_op not in REDUCE_OPS:
        raise ValueError(f"reduce_op must be one of {REDUCE_OPS}, not {reduce_op!r}")
    if type(num_splits) is not int or not 1 <= num_splits <= MAX_SPLITS:
        raise ValueError(f"num_splits must be an int in [1, {MAX_SPLITS}], not {num_splits!r}")
    if type(sdma) is not bool:
        raise ValueError("sdma is a bool")
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.dim() != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_cuda or t.device.index != ctx.device:
            raise ValueError(f"{name} must be on the context's GPU (cuda:{ctx.device})")
        if t.dtype != a.dtype:
            raise ValueError(f"{name} is {t.dtype}; a, b and out have one dtype")
    if a.dtype not in DTYPES:
        raise ValueError(f"a is {a.dtype}; the Cell takes {DTYPES}")
    # the reduce kernel stores out by flat index
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    if min(a.stride()) < 1 or min(b.stride()) < 1:
        raise ValueError("a and b must have positive strides")
    R = ctx.num_ranks
    rows, k = a.shape
    n = b.shape[0] if layout == "NT" else b.shape[1]
    if tuple(b.shape) != ((n, k) if layout == "NT" else (k, n)):
        raise ValueError(f"b is {tuple(b.shape)}, not of a [R * m, k] = {tuple(a.shape)} in layout {layout}")
    if R < 2:
        raise ValueError("the group has one rank: nothing to scatter")
    if rows % R:
        raise ValueError(f"a has {rows} rows, not a multiple of {R} ranks")
    m = rows // R
    if min(m, n, k) < 1 or max(rows, n, k) >= MAX_DIM or rows * n >= MAX_DIM:
        raise ValueError(f"m={m}, n={n}, k={k}: each at least 1, R * m * n below 2^31")
    if m % num_splits:
        raise ValueError(f"m={m} is not a multiple of num_splits={num_splits}: main's chunks would drop rows")
    if tuple(out.shape) != (m, n):
        raise ValueError(f"out is {tuple(out.shape)}, not [m, n] = [{m}, {n}]")
    if out.data_ptr() in (a.data_ptr(), b.data_ptr()):
        raise ValueError("out overlaps an operand")


def run(ctx, a, b, out, *, layout="NT", reduce_op="sum", num_splits=2, sdma=False):
    """``out = reduce_scatter(a @ op(b))`` (``reduce_op`` ``"sum"`` or ``"avg"``), enqueued after the work on torch's
    current stream; the reduce runs on the current stream. ``num_splits`` row chunks (``m`` a multiple of it);
    ``sdma`` moves the pieces with ``hipMemcpyDeviceToDeviceNoCU`` (the copy engines). Raises ValueError, enqueuing
    nothing, for any call it does not take."""
    _check(ctx, a, b, out, layout, reduce_op, num_splits, sdma)
    pipeline_matmul_scatter_out(
        ctx,
        torch.ops.aten.mm.out,
        input=a,
        weight=b.T if layout == "NT" else b,
        reduce_op=reduce_op,
        num_splits=num_splits,
        enable_sdma=sdma,
        gemm_stream_pool=ctx.gemm_streams or [torch.cuda.current_stream()],
        comm_stream_pool=ctx.comm_streams,
        rs_output=out,
        out_dtype=a.dtype,
    )
