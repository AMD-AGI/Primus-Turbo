###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_all_to_all`` on gfx950: a GEMM whose output columns are sharded over the group, scattered into the
all-to-all layout by compute units that pull the tiles over XGMI from the producers' symmetric heaps
(``gemm_a2a_kernel.gemm_a2a``).

    ctx = context(group)            # collective: every rank of the group, in the same order
    run(ctx, a, b, out)             # collective, on torch's current stream
    ctx.release()                   # collective

``a`` ``[m, k]`` per rank; ``b`` ``[ranks * n, k]``, row block ``d`` making the columns bound for rank ``d``;
``out`` ``[ranks * m, n]``, rows ``[s * m, (s + 1) * m)`` = ``(a_s @ b_s.T)[:, rank * n:(rank + 1) * n]`` of rank
``s``. The context holds the group's symmetric heap (flag region and two banks of the fused kernel, its epoch);
``run`` regrows the banks for a larger shape, collectively, outside graph capture.
"""

import torch
import torch.distributed as dist

from .supports import BM, head_dim, refusal

KERNEL = "gemm_all_to_all/gfx950/bf16_cu_flydsl"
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
    (m, k), (bn, bk), (rows, n) = a.shape, b.shape, out.shape
    if bk != k or bn != R * n or rows != R * m:
        raise ValueError(
            f"{KERNEL}: a [m, k], b [{R} * n, k], out [{R} * m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)}"
        )
    if _overlap(out, a) or _overlap(out, b):
        raise ValueError(f"{KERNEL}: out overlaps an operand")
    reason = refusal(m, n, k, R)
    if reason is not None:
        raise ValueError(f"{KERNEL}: {reason}")
    return m, n, k


def run(ctx, a, b, out):
    """``out = all_to_all(a @ b.T)`` over the context's group (see the module). Enqueued on torch's current
    stream; ``a`` may be reused, and ``out`` is complete, once the stream moves past it."""
    m, n, k = _check(ctx, a, b, out)
    from .gemm_a2a_kernel import gemm_a2a, gemm_a2a_bank_bytes

    R, d = ctx.ranks, head_dim(n)
    workspace = ctx._bank(gemm_a2a_bank_bytes(m, R * n, BM))
    q = out.view(R * m, n // d, d)
    gemm_a2a(
        a,
        b,
        (q, q, q),
        workspace,
        layout="nt",
        head_dim=d,
        groups=1,
        nq=n // d,
        nk=0,
        nv=0,
        seq_local=m,
        qkv_format="sbhd",
        flag_region=FLAG_REGION,
        BM=BM,
    )
