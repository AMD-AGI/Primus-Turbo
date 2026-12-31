###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``mla_latent_all_gather_gemm`` on gfx950: the all-gather of MLA's latent rows fused into the q, k and v
up-projections of this rank's heads, the gather moved by compute units over XGMI into a symmetric heap
(``ag_gemm_kernel.ag_gemm``).

    ctx = context(group)                                             # collective
    run(ctx, xq, xkv, wq, wkv, q, k, v, lq, lc, dn=, dr=, dv=)       # collective, on torch's current stream
    ctx.release()                                                    # collective

Per rank: ``xq`` ``[t, cq]`` (q latent) and ``xkv`` ``[t, ckv + dr]`` (``[c_kv | k_pe]``), the rank's rows of the
sequence; ``wq`` ``[heads * (dn + dr), cq]`` and ``wkv`` ``[heads * (dn + dv), ckv]`` (rows: k_nope of every head,
then v of every head) the up-projection rows of the rank's heads. With ``G`` the rows of every rank stacked
rank-major (``[ranks * t, ...]``): ``q = Gq @ wq.T`` ``[ranks * t, heads, dn + dr]``; ``k[..., :dn] = Gc @ wk.T``
and ``k[..., dn:] = Gpe`` (shared by the heads) ``[ranks * t, heads, dn + dr]``; ``v = Gc @ wv.T``
``[ranks * t, heads, dv]``; ``lq = Gq`` ``[ranks * t, cq]`` and ``lc = Gc`` ``[ranks * t, ckv]`` unless both are None.
"""

import torch
import torch.distributed as dist

from .supports import BM_MAX, refusal

KERNEL = "mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl"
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


def _check(ctx, xq, xkv, wq, wkv, q, k, v, lq, lc, dn, dr, dv):
    if not isinstance(ctx, Context) or ctx.released:
        _bad("ctx must be a context of this Cell that is not released")
    if (lq is None) != (lc is None):
        _bad("lq and lc are both given or both None")
    tensors = [t for t in (xq, xkv, wq, wkv, q, k, v, lq, lc) if t is not None]
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        _bad("the operands are torch tensors")
    if not all(t.dtype == torch.bfloat16 and t.device == ctx.device for t in tensors):
        _bad(f"the operands are bf16 on the context's GPU {ctx.device}")
    if not all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors):
        _bad("the operands are contiguous and 16-byte aligned")
    if not all(isinstance(x, int) and x > 0 for x in (dn, dr, dv)):
        _bad("dn, dr and dv are positive integers")
    if xq.dim() != 2 or xkv.dim() != 2 or wq.dim() != 2 or wkv.dim() != 2 or q.dim() != 3:
        _bad("xq, xkv, wq and wkv are 2-D, q, k and v 3-D")
    R = ctx.ranks
    (t, cq), ckv, heads = xq.shape, xkv.shape[1] - dr, q.shape[1]
    want = {
        "xkv": ((t, ckv + dr), xkv),
        "wq": ((heads * (dn + dr), cq), wq),
        "wkv": ((heads * (dn + dv), ckv), wkv),
        "q": ((R * t, heads, dn + dr), q),
        "k": ((R * t, heads, dn + dr), k),
        "v": ((R * t, heads, dv), v),
    }
    if lq is not None:
        want.update(lq=((R * t, cq), lq), lc=((R * t, ckv), lc))
    for name, (shape, tensor) in want.items():
        if tuple(tensor.shape) != shape:
            _bad(f"{name} is {tuple(tensor.shape)}, not {shape}")
    outs, ins = [q, k, v] + ([lq, lc] if lq is not None else []), [xq, xkv, wq, wkv]
    for i, o in enumerate(outs):
        for other in ins + outs[i + 1 :]:
            if o.data_ptr() < other.data_ptr() + other.numel() * 2 and other.data_ptr() < o.data_ptr() + o.numel() * 2:
                _bad("an output overlaps another operand")
    reason = refusal(t, cq, ckv, heads, dn, dr, dv, R)
    if reason is not None:
        _bad(reason)
    return t, cq, ckv


def run(ctx, xq, xkv, wq, wkv, q, k, v, lq=None, lc=None, *, dn, dr, dv):
    """The MLA up-projections of the gathered latents (see the module). Enqueued on torch's current stream; the
    inputs may be reused, and the outputs are complete, once the stream moves past it."""
    t, cq, ckv = _check(ctx, xq, xkv, wq, wkv, q, k, v, lq, lc, dn, dr, dv)
    from .ag_gemm_kernel import ag_gemm, ag_gemm_bank_bytes

    workspace = ctx._bank(ag_gemm_bank_bytes(ctx.ranks * t, cq, ckv, dr, BM_MAX))
    ag_gemm(xq, xkv, wq, wkv, q, k, v, lq, lc, workspace, dn=dn, dr=dr, dv=dv, flag_region=FLAG_REGION)
