###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers and ``torch.library`` operators (fake implementations, autograd formula) of the gated-residual FFN down-projection
``ffn_down_gated_residual``; the public wrapper with input validation is ``primus_turbo.pytorch.ops.gated_residual``."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton

    from primus_turbo.triton.gated_residual.ffn_down_gated_residual_kernel import (
        ffn_down_dy_kernel,
        ffn_down_reduce_acc_kernel,
        ffn_down_reduce_kernel,
        ffn_down_residual_kernel,
    )

    HAS_TRITON = True
except ImportError:  # CPU-only environments (tests use the torch path)
    HAS_TRITON = False

BR, BD = 32, 256  # dy kernel tile (rows x channels)
RESIDUAL_BLOCK = 8192  # channels per program of the forward residual kernel (wider rows use more programs)
P_CHUNK_BATCHES = (
    8  # batches whose P_b are live at once (8 x D x F x 4 B in fp32); any local batch size works (chunked)
)
# Per-batch weight-gradient product format: "fp32" (bmm out_dtype=float32, the default and the more accurate) or
# "bf16" (bf16 bmm output, a smaller intermediate; dW and dgate stay within the error of a BF16 GEMM's output).


def _gate2d(gate: torch.Tensor, B: int, D: int) -> torch.Tensor:
    return gate.reshape(B, D).to(torch.float32).contiguous()


def _forward_impl(a, weight, bias, resid, gate):
    B, S, D = resid.shape
    # the residual kernel addresses resid, y and out as contiguous [B * S, D] rows
    resid = resid.contiguous()
    y = F.linear(a, weight, bias).contiguous()
    gate2 = _gate2d(gate, B, D)
    if a.is_cuda and HAS_TRITON:
        out = torch.empty((B, S, D), dtype=resid.dtype, device=resid.device)
        block = min(RESIDUAL_BLOCK, triton.next_power_of_2(D))
        ffn_down_residual_kernel[(B * S, triton.cdiv(D, block))](
            resid, y, gate2, out, S, D, BLOCK=block, num_warps=8
        )
        return out
    return (resid.float() + y.float() * gate2[:, None, :]).to(resid.dtype)


_BMM_HAS_OUT_DTYPE = True  # cleared on the first torch without torch.bmm(..., out_dtype=)


def _p_bmm(g, a, b0, b1, wgrad_dtype):
    """P_b = g_b^T a_b for b in [b0, b1): [nb, D, F] in ``wgrad_dtype``."""
    global _BMM_HAS_OUT_DTYPE
    gt, ab = g[b0:b1].transpose(1, 2), a[b0:b1]
    if wgrad_dtype != torch.float32:
        return torch.bmm(gt, ab)
    if _BMM_HAS_OUT_DTYPE:
        try:
            return torch.bmm(gt, ab, out_dtype=torch.float32)
        except TypeError:  # this torch has no out_dtype argument
            _BMM_HAS_OUT_DTYPE = False
    return torch.bmm(gt.float(), ab.float())


def _backward_impl(g, a, weight, bias, gate, wgrad_dtype=torch.float32):
    """dy -> P bmm -> reduce -> free P -> da = dy @ W.  P (D*F*4 B per batch element) is dropped before the dgrad GEMM
    allocates da, so the transient peak is max(P chunk, da) instead of their sum."""
    B, S, D = g.shape
    Fdim = a.shape[-1]
    gate2 = _gate2d(gate, B, D)
    cuda = g.is_cuda and HAS_TRITON
    if cuda:
        dy = torch.empty_like(g)
        nsb = triton.cdiv(S, BR)
        sg_part = torch.empty(B, nsb, D, dtype=torch.float32, device=g.device)
        sdy_part = torch.empty(B, nsb, D, dtype=torch.float32, device=g.device)
        ffn_down_dy_kernel[(nsb, B, triton.cdiv(D, BD))](
            g, gate2, dy, sg_part, sdy_part, S, D, nsb, BR=BR, BD=BD, num_warps=4
        )
        sg = sg_part.sum(1)
        db = sdy_part.sum((0, 1))
        del sg_part, sdy_part
    else:
        gf = g.float()
        dy = (gf * gate2[:, None, :]).to(g.dtype)
        sg = gf.sum(1)
        db = dy.float().sum((0, 1))
    dgate_w = torch.empty(B, D, dtype=torch.float32, device=g.device)
    chunk = max(1, int(P_CHUNK_BATCHES))
    single = B <= chunk
    dw_acc = None
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        nb = b1 - b0
        if cuda:
            P = _p_bmm(g, a, b0, b1, wgrad_dtype)
            if single:
                dw_acc = torch.empty(D, Fdim, dtype=torch.bfloat16, device=g.device)
                ffn_down_reduce_kernel[(D,)](
                    P,
                    weight,
                    gate2,
                    dw_acc,
                    dgate_w,
                    B=nb,
                    D=D,
                    Fdim=Fdim,
                    BLOCK_K=triton.next_power_of_2(Fdim),
                    num_warps=8,
                )
            else:
                if dw_acc is None:
                    dw_acc = torch.empty(D, Fdim, dtype=torch.float32, device=g.device)
                ffn_down_reduce_acc_kernel[(D,)](
                    P,
                    weight,
                    gate2[b0:b1],
                    dw_acc,
                    dgate_w[b0:b1],
                    B=nb,
                    D=D,
                    Fdim=Fdim,
                    FIRST=(b0 == 0),
                    BLOCK_K=triton.next_power_of_2(Fdim),
                    num_warps=8,
                )
            del P
        else:
            P = torch.einsum("bsd,bsf->bdf", g[b0:b1].float(), a[b0:b1].float())
            dgate_w[b0:b1] = (weight.float()[None] * P).sum(-1)
            term = (gate2[b0:b1, :, None] * P).sum(0)
            dw_acc = term if dw_acc is None else dw_acc + term
            del P
    dw = dw_acc.to(weight.dtype)
    da = torch.matmul(dy, weight)
    dgate = dgate_w + (bias.float()[None, :] * sg if bias is not None else 0.0)
    db_out = db.to(bias.dtype) if bias is not None else None
    return da, dw, db_out, dgate.reshape(B, 1, D).to(gate.dtype)


@torch.library.custom_op("primus_turbo::ffn_down_gated_residual", mutates_args=())
def ffn_down_gated_residual_op(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    resid: torch.Tensor,
    gate: torch.Tensor,
    wgrad_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    # wgrad_dtype is used by the backward only (it reaches it through the saved context)
    return _forward_impl(a, weight, bias, resid, gate)


@ffn_down_gated_residual_op.register_fake
def _(a, weight, bias, resid, gate, wgrad_dtype=torch.float32):
    return resid.new_empty(resid.shape)  # contiguous, like the real output


@torch.library.custom_op("primus_turbo::ffn_down_gated_residual_bwd", mutates_args=())
def ffn_down_gated_residual_bwd_op(
    g: torch.Tensor,
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    gate: torch.Tensor,
    wgrad_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    da, dw, db, dgate = _backward_impl(g.contiguous(), a, weight.contiguous(), bias, gate, wgrad_dtype)
    if db is None:
        db = g.new_empty(0)
    return da, dw, db, dgate


@ffn_down_gated_residual_bwd_op.register_fake
def _(g, a, weight, bias, gate, wgrad_dtype=torch.float32):
    B, S, D = g.shape
    return (
        a.new_empty(a.shape),
        weight.new_empty(weight.shape),
        (bias.new_empty(bias.shape) if bias is not None else g.new_empty(0)),
        gate.new_empty((B, 1, D)),
    )


def _setup_context(ctx, inputs, output):
    a, weight, bias, resid, gate, wgrad_dtype = inputs
    ctx.save_for_backward(a, weight, bias, gate)
    ctx.wgrad_dtype = wgrad_dtype


def _backward(ctx, grad):
    a, weight, bias, gate = ctx.saved_tensors
    da, dw, db, dgate = torch.ops.primus_turbo.ffn_down_gated_residual_bwd(
        grad, a, weight, bias, gate, ctx.wgrad_dtype
    )
    return da, dw, (db if bias is not None else None), grad, dgate, None


ffn_down_gated_residual_op.register_autograd(_backward, setup_context=_setup_context)
