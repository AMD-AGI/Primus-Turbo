###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``mla_latent_gemm_reduce_scatter`` on gfx950: the latent-gradient GEMMs of MLA's up-projections for this rank's
heads, fused with the reduce-scatter of their partials over the sequence; peers' compute units pull the partials
of their rows over XGMI from a symmetric heap and sum them (``gemm_rs_kernel.gemm_rs``).

    ctx = context(group)                                                         # collective
    run(ctx, gq, gk, gv, wq_t, wk_t, wv_t, d_q_latent, d_kv_latent, dn=, dr=, dv=)  # collective, current stream
    ctx.release()                                                                # collective

Per rank, over the gathered sequence (``ranks * t`` rows, rank-major): ``gq`` and ``gk`` ``[ranks * t, heads * (dn +
dr)]``, ``gv`` ``[ranks * t, heads * dv]`` the gradients of the rank's heads; ``wq_t`` ``[cq, heads * (dn + dr)]``
(``Wq`` rows of the heads, transposed), ``wk_t`` ``[ckv + dr, heads * (dn + dr)]`` (``B'`` transposed: every head's
``Wk_nope`` over zero rows for ``k_pe``; its last ``dr`` rows are not read) and ``wv_t`` ``[ckv, heads * dv]``. The
rank's partials, each rounded to bf16, ``P = [gq @ wq_t.T | gk @ wk_t[:ckv].T + gv @ wv_t.T | sum over heads of
gk[..., dn:]]``, are summed over the ranks in fp32 in a fixed order; rank ``r`` gets rows ``[r * t, (r + 1) * t)``:
``d_q_latent`` ``[t, cq]`` and ``d_kv_latent`` ``[t, ckv + dr]``.
"""

import torch
import torch.distributed as dist

from .supports import BM_MAX, refusal

KERNEL = "mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl"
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


def _bad(message):
    raise ValueError(f"{KERNEL}: {message}")


def _check(ctx, gq, gk, gv, wq_t, wk_t, wv_t, dq, dkv, dn, dr, dv):
    if not isinstance(ctx, Context) or ctx.released:
        _bad("ctx must be a context of this Cell that is not released")
    tensors = (gq, gk, gv, wq_t, wk_t, wv_t, dq, dkv)
    if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
        _bad("the operands are 2-D torch tensors")
    if not all(t.dtype == torch.bfloat16 and t.device == ctx.device for t in tensors):
        _bad(f"the operands are bf16 on the context's GPU {ctx.device}")
    if not all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors):
        _bad("the operands are contiguous and 16-byte aligned")
    if not all(isinstance(x, int) and x > 0 for x in (dn, dr, dv)):
        _bad("dn, dr and dv are positive integers")
    R = ctx.ranks
    (t, cq), ckv = dq.shape, dkv.shape[1] - dr
    if gv.shape[1] % dv:
        _bad(f"gv has {gv.shape[1]} columns, not heads * dv")
    heads = gv.shape[1] // dv
    nk = heads * (dn + dr)
    want = {
        "gq": ((R * t, nk), gq),
        "gk": ((R * t, nk), gk),
        "gv": ((R * t, heads * dv), gv),
        "wq_t": ((cq, nk), wq_t),
        "wk_t": ((ckv + dr, nk), wk_t),
        "wv_t": ((ckv, heads * dv), wv_t),
        "d_kv_latent": ((t, ckv + dr), dkv),
    }
    for name, (shape, tensor) in want.items():
        if tuple(tensor.shape) != shape:
            _bad(f"{name} is {tuple(tensor.shape)}, not {shape}")
    for i, o in enumerate((dq, dkv)):
        for other in tensors[: 6 + i] + tensors[7 + i :]:
            if o.data_ptr() < other.data_ptr() + other.numel() * 2 and other.data_ptr() < o.data_ptr() + o.numel() * 2:
                _bad("an output overlaps another operand")
    reason = refusal(t, cq, ckv, heads, dn, dr, dv, R)
    if reason is not None:
        _bad(reason)
    return t, cq, ckv


def run(ctx, gq, gk, gv, wq_t, wk_t, wv_t, d_q_latent, d_kv_latent, *, dn, dr, dv):
    """The summed latent gradients of this rank's rows (see the module). Enqueued on torch's current stream; the
    inputs may be reused, and the outputs are complete, once the stream moves past it."""
    t, cq, ckv = _check(ctx, gq, gk, gv, wq_t, wk_t, wv_t, d_q_latent, d_kv_latent, dn, dr, dv)
    from .gemm_rs_kernel import gemm_rs, gemm_rs_bank_bytes

    workspace = ctx._bank(gemm_rs_bank_bytes(ctx.ranks * t, cq, ckv, dr, BM_MAX))
    gemm_rs(
        gq, gk, gv, wq_t, wk_t, wv_t, d_q_latent, d_kv_latent, workspace, dn=dn, dr=dr, dv=dv, flag_region=FLAG_REGION
    )
