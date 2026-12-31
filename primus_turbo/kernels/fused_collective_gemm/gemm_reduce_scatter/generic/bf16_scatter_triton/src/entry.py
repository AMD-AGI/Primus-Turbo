###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``context(group)``, ``run(ctx, a, b, out, ...)`` and ``ctx.release()``: async TP's tiled GEMM + reduce-scatter
("tile").

``out [m, n]`` = rows ``[rank * m, (rank + 1) * m)`` of the sum over the R ranks of ``a @ op(b)``: ``a`` ``[R * m, k]``
this rank's operand, ``b`` ``[n, k]`` (``layout="NT"``, ``op(b) = b.T``) or ``[k, n]`` (``layout="NN"``). One Triton
GEMM stores its tiles straight into the peers' slots of a symmetric buffer; a Triton kernel sums this rank's slots
(see ``scatter.py``). The first call of a shape (R * m, n, k) runs triton.autotune over 16 configurations.

The context is the state between calls: the symmetric workspace (HIP IPC memory and signal pads, mapped on every
rank) and the device table of its buffers. Creating it and releasing
it are collective over the group; so is a call that grows the workspace (the first call of a larger shape). Calls on
one context are issued in the same order on every rank of the group.
"""

import torch
import torch.distributed as dist

from .scatter import tiled_fused_matmul_scatter_out
from .symm_mem import _DEFAULT_SIGNAL_PAD_SIZE, SymmetricMemory

LAYOUTS = ("NT", "NN")
DTYPES = (torch.bfloat16, torch.float16)
REDUCE_OPS = ("sum", "avg")
M_MULTIPLE = 1024
MAX_DIM = 1 << 31


class Context:
    """What a group's calls share (see the module)."""

    def __init__(self, group):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must be a torch.distributed ProcessGroup")
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        self.device = torch.cuda.current_device()
        self.symm_mem = None
        self.buf_ptrs = {}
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
        mappings. The context cannot be used afterwards."""
        if self.released:
            return
        self.released = True
        torch.cuda.synchronize(self.device)
        if self.symm_mem is not None:
            self.group.barrier()
            self.symm_mem.destroy(barrier=True)
        self.symm_mem = None
        self.buf_ptrs.clear()


def context(group):
    """Create the context of ``group`` (collective). Allocates nothing on the GPU; the workspace is allocated by the
    first call that needs it."""
    return Context(group)


def _check(ctx, a, b, out, layout, reduce_op):
    if not isinstance(ctx, Context) or ctx.released:
        raise ValueError("ctx must be a live context of this Cell (context(group))")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    if reduce_op not in REDUCE_OPS:
        raise ValueError(f"reduce_op must be one of {REDUCE_OPS}, not {reduce_op!r}")
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.dim() != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_cuda or t.device.index != ctx.device:
            raise ValueError(f"{name} must be on the context's GPU (cuda:{ctx.device})")
        if t.dtype != a.dtype:
            raise ValueError(f"{name} is {t.dtype}; a, b and out have one dtype")
    if a.dtype not in DTYPES:
        raise ValueError(f"a is {a.dtype}; the Cell takes {DTYPES}")
    # the GEMM reads a with its strides but asserts it contiguous; the reduce kernel stores out by flat index; the GEMM
    # declares every stride of b positive (tl.assume)
    if not a.is_contiguous() or not out.is_contiguous():
        raise ValueError("a and out must be contiguous")
    if min(b.stride()) < 1:
        raise ValueError("b must have positive strides")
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
    # main asks n, k and R * m to be multiples of 256 and m at least 256; the GEMM's rank swizzle maps the row tiles
    # right only when m is a multiple of the row chunk of every configuration it may take (M_PER_COPY_CHUNK, up to
    # 1024): else some tiles are computed twice into one place and others never
    if m % M_MULTIPLE or n % 256 or k % 256:
        raise ValueError(f"m={m}, n={n}, k={k}: m must be a multiple of {M_MULTIPLE}, n and k of 256")
    if tuple(out.shape) != (m, n):
        raise ValueError(f"out is {tuple(out.shape)}, not [m, n] = [{m}, {n}]")
    if out.data_ptr() in (a.data_ptr(), b.data_ptr()):
        raise ValueError("out overlaps an operand")


def run(ctx, a, b, out, *, layout="NT", reduce_op="sum"):
    """``out = reduce_scatter(a @ op(b))`` (``reduce_op`` ``"sum"`` or ``"avg"``), enqueued on torch's current
    stream. Raises ValueError, enqueuing nothing, for any call it does not take."""
    _check(ctx, a, b, out, layout, reduce_op)
    tiled_fused_matmul_scatter_out(
        ctx,
        input=a,
        weight=b if layout == "NT" else b.T,
        reduce_op=reduce_op,
        rs_output=out,
        out_dtype=a.dtype,
        stream=torch.cuda.current_stream(),
    )
