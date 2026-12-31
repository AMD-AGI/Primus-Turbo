###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``all_to_all_gemm`` on gfx950: the all-to-all of ``a``'s row blocks fused into the GEMM that consumes them,
the collective moved by compute units over XGMI into a symmetric heap (``a2a_gemm_kernel.a2a_gemm``).

    ctx = context(group)            # collective: every rank of the group, in the same order
    run(ctx, a, b, out)             # collective, on torch's current stream
    ctx.release()                   # collective

``a`` ``[ranks * m, k]`` per rank, row block ``d`` bound for rank ``d``; ``b`` ``[n, ranks * k]``, rank ``s``'s
columns at ``s * k``; ``out`` ``[m, n]`` = ``A @ b.T``, ``A[:, s * k:(s + 1) * k]`` being rank ``s``'s rows
``[rank * m, (rank + 1) * m)``. The context holds the group's symmetric heap (flag region and two banks of the
fused kernel, its epoch); ``run`` regrows the banks for a larger shape, collectively, outside graph capture.
"""

import torch
import torch.distributed as dist

from .supports import BM_MAX, refusal

KERNEL = "all_to_all_gemm/gfx950/bf16_cu_flydsl"
# the context's heap is its own: one call site, one flag region
FLAG_REGION = 0


class Context:
    """The symmetric workspace of one group for this Cell (``workspace.CollectiveGemmWorkspace``). Every call on it
    must be stream-ordered on every rank (calls ``e`` and ``e + 2`` share a bank)."""

    def __init__(self, group, bank_bytes):
        from .workspace import BANK_ALIGN, CollectiveGemmWorkspace

        self.group = group
        self.rank, self.ranks = group.rank(), group.size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.workspace = CollectiveGemmWorkspace(group, max(bank_bytes, BANK_ALIGN))

    def _bank(self, bank_bytes):
        """The workspace, regrown (collectively: every rank calls the same shape) when a bank is too small."""
        ws = self.workspace
        if ws.bank_bytes >= bank_bytes:
            return ws
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{KERNEL}: the workspace needs {bank_bytes} bytes per bank but has {ws.bank_bytes}; "
                "run one eager call of the largest shape before CUDA graph capture"
            )
        from .workspace import CollectiveGemmWorkspace

        # allocate before freeing: a heap that reuses just-freed memory cannot be exported over IPC
        new = CollectiveGemmWorkspace(self.group, max(bank_bytes, 2 * ws.bank_bytes))
        ws.destroy()
        self.workspace = new
        return new

    @property
    def released(self):
        return self.workspace is None

    def release(self):
        """Free the heap (collective: every rank of the group). The context cannot be used after it."""
        if self.workspace is not None:
            self.workspace.destroy()
            self.workspace = None


def context(group, *, bank_bytes=0):
    """A context for ``run`` over ``group`` (a ``torch.distributed`` process group with a GPU per rank, the
    current device this rank's), with banks of ``bank_bytes`` to start with. Collective."""
    if not isinstance(group, dist.ProcessGroup):
        raise ValueError(f"{KERNEL}: group must be a torch.distributed ProcessGroup")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{KERNEL}: needs a GPU")
    return Context(group, int(bank_bytes))


def _overlap(x, y):
    return x.data_ptr() < y.data_ptr() + y.numel() * 2 and y.data_ptr() < x.data_ptr() + x.numel() * 2


def _check(ctx, a, b, out):
    if not isinstance(ctx, Context) or ctx.released:
        raise ValueError(f"{KERNEL}: ctx must be a context of this Cell that is not released")
    if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are 2-D torch tensors")
    if not all(t.dtype == torch.bfloat16 for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are bf16")
    if not all(t.device == ctx.device for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are on the context's GPU {ctx.device}")
    if not all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (a, b, out)):
        raise ValueError(f"{KERNEL}: a, b and out are contiguous and 16-byte aligned")
    R = ctx.ranks
    (rows, k), (n, bk), (m, on) = a.shape, b.shape, out.shape
    if rows != R * m or bk != R * k or on != n:
        raise ValueError(
            f"{KERNEL}: a [{R} * m, k], b [n, {R} * k], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)}"
        )
    if _overlap(out, a) or _overlap(out, b):
        raise ValueError(f"{KERNEL}: out overlaps an operand")
    reason = refusal(m, n, k, R)
    if reason is not None:
        raise ValueError(f"{KERNEL}: {reason}")
    return m, n, k


def run(ctx, a, b, out):
    """``out = all_to_all(a) @ b.T`` over the context's group (see the module). Enqueued on torch's current
    stream; ``a`` may be reused, and ``out`` is complete, once the stream moves past it."""
    m, n, k = _check(ctx, a, b, out)
    from .a2a_gemm_kernel import a2a_gemm, a2a_gemm_bank_bytes

    workspace = ctx._bank(a2a_gemm_bank_bytes(m, ctx.ranks * k, BM_MAX))
    a2a_gemm(a, b, None, out, None, workspace, seq_local=m, qkv_format="sbhd", flag_region=FLAG_REGION)
