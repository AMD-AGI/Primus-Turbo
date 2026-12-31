###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``context(group, ...)``, ``run(ctx, a, b, out, ...)`` and ``ctx.release()``: async TP's all-gather + GEMM.

``out [R * m, n] = all_gather(a) @ b.T`` over a process group of R ranks: ``a`` ``[m, k]`` this rank's rows, rank
``r``'s rows at ``r * m`` of the gathered operand; ``b`` ``[n, k]`` (``layout="NT"``) or ``[k, n]``
(``layout="NN"``). The GEMMs are ``torch.mm`` (``aten.mm.out``) on the pieces as they land: this rank's rows first,
then ``num_splits`` pieces of the peers' rows, which ``hipMemcpyAsync`` moves into this rank's bank of a symmetric
workspace (see ``pipeline.py``).

The context is the state between calls: the symmetric workspace (HIP IPC memory and signal pads, mapped on every
rank), the comm, copy and gemm streams, a comm event and the views of the bank per shape. Creating it and releasing it
are collective over the group; so is a call that grows the workspace (the first call of a larger shape). Calls on one
context are issued in the same order on every rank of the group.
"""

import torch
import torch.distributed as dist

from .hip_runtime import HIPRuntimeLibrary
from .pipeline import pipelined_multi_all_gather_and_consume
from .symm_mem import _DEFAULT_SIGNAL_PAD_SIZE, SymmetricMemory

LAYOUTS = ("NT", "NN")
DTYPES = (torch.bfloat16, torch.float16)
MAX_SPLITS = 8
MAX_DIM = 1 << 31


class Context:
    """What a group's calls share (see the module). ``comm_streams`` the streams that copy to the peers (default one
    per peer), ``copy_streams`` those that place the output rows (default 1), ``gemm_streams`` the number of streams the
    GEMMs run on: 1 (default) runs them on the caller's current stream, more on that many streams of the context."""

    def __init__(self, group, comm_streams=None, copy_streams=1, gemm_streams=1):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must be a torch.distributed ProcessGroup")
        size = group.size()
        comm_streams = max(1, size - 1) if comm_streams is None else comm_streams
        for name, value in (("comm_streams", comm_streams), ("copy_streams", copy_streams), ("gemm_streams", gemm_streams)):
            if type(value) is not int or not 1 <= value <= 16:
                raise ValueError(f"{name} must be an int in [1, 16], not {value!r}")
        self.group = group
        self.rank = group.rank()
        self.num_ranks = size
        self.device = torch.cuda.current_device()
        self.lib = HIPRuntimeLibrary()
        self.comm_streams = [torch.cuda.Stream() for _ in range(comm_streams)]
        self.copy_streams = [torch.cuda.Stream() for _ in range(copy_streams)]
        self.gemm_streams = [] if gemm_streams == 1 else [torch.cuda.Stream() for _ in range(gemm_streams)]
        self.comm_event = torch.cuda.Event()
        self.symm_mem = None
        self.shard_bufs = {}
        self.calls = 0  # the calls run, whose parity picks the bank
        self.split_indices = {}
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
        mappings, and the streams. The context cannot be used afterwards."""
        if self.released:
            return
        self.released = True
        torch.cuda.synchronize(self.device)
        if self.symm_mem is not None:
            self.group.barrier()
            self.symm_mem.destroy(barrier=True)
        self.symm_mem = None
        self.shard_bufs.clear()
        self.comm_streams = self.copy_streams = self.gemm_streams = []


def context(group, *, comm_streams=None, copy_streams=1, gemm_streams=1):
    """Create the context of ``group`` (collective). Allocates nothing on the GPU but streams; the workspace is
    allocated by the first call that needs it."""
    return Context(group, comm_streams, copy_streams, gemm_streams)


def _check(ctx, a, b, out, layout, num_splits, sdma, a_out):
    if not isinstance(ctx, Context) or ctx.released:
        raise ValueError("ctx must be a live context of this Cell (context(group))")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    if type(num_splits) is not int or not 1 <= num_splits <= MAX_SPLITS:
        raise ValueError(f"num_splits must be an int in [1, {MAX_SPLITS}], not {num_splits!r}")
    if type(sdma) is not bool:
        raise ValueError("sdma is a bool")
    tensors = [("a", a), ("b", b), ("out", out)] + ([("a_out", a_out)] if a_out is not None else [])
    for name, t in tensors:
        if not isinstance(t, torch.Tensor) or t.dim() != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_cuda or t.device.index != ctx.device:
            raise ValueError(f"{name} must be on the context's GPU (cuda:{ctx.device})")
        if t.dtype != a.dtype:
            raise ValueError(f"{name} is {t.dtype}; a, b, out and a_out have one dtype")
    if a.dtype not in DTYPES:
        raise ValueError(f"a is {a.dtype}; the Cell takes {DTYPES}")
    # main sends a's bytes as they are: a view that is not contiguous would reach the peers scrambled
    if not a.is_contiguous() or not out.is_contiguous() or (a_out is not None and not a_out.is_contiguous()):
        raise ValueError("a, out and a_out must be contiguous")
    if min(b.stride()) < 1:
        raise ValueError("b must have positive strides")
    R = ctx.num_ranks
    m, k = a.shape
    n = b.shape[0] if layout == "NT" else b.shape[1]
    if tuple(b.shape) != ((n, k) if layout == "NT" else (k, n)):
        raise ValueError(f"b is {tuple(b.shape)}, not of a [m, k] = {tuple(a.shape)} in layout {layout}")
    if R < 2:
        raise ValueError("the group has one rank: nothing to gather")
    if min(m, n, k) < 1 or max(R * m, n, k) >= MAX_DIM:
        raise ValueError(f"m={m}, n={n}, k={k}: each at least 1, R * m, n and k below 2^31")
    if m % num_splits:
        raise ValueError(f"m={m} is not a multiple of num_splits={num_splits}: main's pieces would cut rows")
    if tuple(out.shape) != (R * m, n):
        raise ValueError(f"out is {tuple(out.shape)}, not [R * m, n] = [{R * m}, {n}]")
    if a_out is not None and tuple(a_out.shape) != (R * m, k):
        raise ValueError(f"a_out is {tuple(a_out.shape)}, not [R * m, k] = [{R * m}, {k}]")
    if out.data_ptr() == a.data_ptr() or (a_out is not None and a_out.data_ptr() in (a.data_ptr(), out.data_ptr())):
        raise ValueError("out and a_out overlap no other operand")


def run(ctx, a, b, out, *, layout="NT", num_splits=2, sdma=False, a_out=None):
    """``out = all_gather(a) @ op(b)`` (``op(b) = b.T`` for NT), enqueued after the work on torch's current stream;
    the current stream waits for all of it before it goes on. ``num_splits`` pieces per peer (``m`` a multiple of it);
    ``sdma`` moves the pieces with ``hipMemcpyDeviceToDeviceNoCU`` (the copy engines); ``a_out``, if given, receives
    the gathered ``a`` ``[R * m, k]``. Raises ValueError, enqueuing nothing, for any call it does not take."""
    _check(ctx, a, b, out, layout, num_splits, sdma, a_out)
    B = b.T if layout == "NT" else b
    A_out = a_out if a_out is not None else a.new_empty(0, a.shape[1])

    def default_consumer(shard, out=None):
        if out is None:
            out = [A_out.new_empty((shard[0].shape[0], B.shape[1]), dtype=a.dtype)]
        for o in out:
            torch.ops.aten.mm.out(shard[0], B, out=o)
        return out

    pipelined_multi_all_gather_and_consume(
        ctx,
        [a],
        default_consumer,
        [A_out],
        [out],
        ctx.comm_streams,
        ctx.copy_streams,
        ctx.gemm_streams or [torch.cuda.current_stream()],
        ag_out_needed=a_out is not None,
        num_splits=num_splits,
        enable_sdma=sdma,
    )
