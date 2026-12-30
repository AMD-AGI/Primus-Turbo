###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_reduce_scatter`` on gfx1250 (``gemm_rs_kernel.gemm_rs_sdma``): out = rows [rank * m, (rank + 1) * m) of the sum over ranks of a @ b.T: a [ranks * m, k], b [n, k], out [m, n].

    ctx = context(group)            # every rank of the group, in the same order
    run(ctx, a, b, out)             # collective, on torch's current stream
    ctx.release()                   # collective

The context is the state main keeps per process group: the symmetric workspace (flag regions, two banks)
and the copy stream, events, epoch ring and counters of the SDMA pusher, made by the
first ``run`` and regrown by a larger one (collectively, outside graph capture).
"""

import torch
import torch.distributed as dist

from .supports import refusal

KERNEL = "gemm_reduce_scatter/gfx1250/bf16_nt_sdma_flydsl"


class Context:
    """The state of the Cell's calls over one process group; the kernel code takes it where main takes the group
    (``size``, ``rank``, ``group_name``) and keeps its workspaces, pusher and epochs in it."""

    def __init__(self, group):
        self.group, self.group_name = group, group.group_name
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.workspaces, self.pushers, self.cu_epochs = {}, {}, {}
        self.released = False

    def size(self):
        return self.group.size()

    def rank(self):
        return self.group.rank()

    def release(self):
        """Free the workspaces (collective: every rank of the group). The context cannot be used after it."""
        if not self.released:
            for ws in self.workspaces.values():
                ws.destroy()
            self.workspaces, self.pushers, self.cu_epochs = {}, {}, {}
            self.released = True


def context(group):
    """A context for ``run`` over ``group`` (a ``torch.distributed`` process group with a GPU per rank, the current
    device this rank's)."""
    if not isinstance(group, dist.ProcessGroup):
        raise ValueError(f"{KERNEL}: group must be a torch.distributed ProcessGroup")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{KERNEL}: needs a GPU")
    return Context(group)


def _overlap(x, y):
    return x.data_ptr() < y.data_ptr() + y.numel() * 2 and y.data_ptr() < x.data_ptr() + x.numel() * 2


def _check(ctx, a, b, out):
    if not isinstance(ctx, Context) or ctx.released:
        raise ValueError(f"{KERNEL}: ctx must be a context of this Cell that is not released")
    if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are 2-D torch tensors")
    if not all(t.dtype == torch.bfloat16 and t.device == ctx.device for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are bf16 on the context's GPU {ctx.device}")
    if not all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are contiguous and 16-byte aligned")
    R = ctx.size()
    m, n, k = (out.shape[0], b.shape[0], a.shape[1])
    if {"a": tuple(a.shape), "b": tuple(b.shape), "out": tuple(out.shape)} != dict(a=(R * m, k), b=(n, k), out=(m, n)):
        raise ValueError(f"{KERNEL}: the shapes of a {tuple(a.shape)}, b {tuple(b.shape)}, out {tuple(out.shape)} do not agree")
    if _overlap(out, a) or _overlap(out, b):
        raise ValueError(f"{KERNEL}: out overlaps an operand")
    reason = refusal(m, n, k, R)
    if reason is not None:
        raise ValueError(f"{KERNEL}: {reason}")


def run(ctx, a, b, out):
    """``gemm_reduce_scatter`` over the context's group (see the module). Enqueued on torch's current stream; ``a`` may be
    reused, and ``out`` is complete, once the stream moves past it."""
    _check(ctx, a, b, out)
    from .gemm_rs_kernel import gemm_rs_sdma

    gemm_rs_sdma(a, b, ctx, out=out)
