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


def _gated_residual(resid, y, gate):
    """(resid.float() + y.float() * gate).to(resid.dtype) for resid and y [B, S, D], gate [B, 1, D] (or [B, D])."""
    B, S, D = resid.shape
    # the residual kernel addresses resid, y and out as contiguous [B * S, D] rows
    resid = resid.contiguous()
    y = y.contiguous()
    gate2 = _gate2d(gate, B, D)
    if resid.is_cuda and HAS_TRITON:
        out = torch.empty((B, S, D), dtype=resid.dtype, device=resid.device)
        block = min(RESIDUAL_BLOCK, triton.next_power_of_2(D))
        ffn_down_residual_kernel[(B * S, triton.cdiv(D, block))](
            resid, y, gate2, out, S, D, BLOCK=block, num_warps=8
        )
        return out
    return (resid.float() + y.float() * gate2[:, None, :]).to(resid.dtype)


def _forward_impl(a, weight, bias, resid, gate):
    return _gated_residual(resid, F.linear(a, weight, bias), gate)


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


# FP8 mode (``ffn_down_gated_residual(..., config=)``): the same identities with tensorwise FP8 GEMMs, those of
# ``linear_fp8`` (dynamic scales, forward operands in the config's forward format, gradients in its backward format).
# y = linear_fp8(a, W, b); the per-batch products P_b = g_b^T a_b are TN FP8 GEMMs with a bf16 output (the FP8 GEMMs
# write no fp32), combined in fp32 by the reduce kernels; da = bf16(gate * g) @ W is the FP8 dgrad GEMM of the unfused
# block, NT against the transposed FP8 weight or NN (``grad_a_nt``, resolved where the operator is called, as
# ``linear_fp8``'s layouts are). The products stay TN on every device: their K is a batch element's token count, and
# against transposed rows the NT GEMM plus the transposes was not faster at most DiT sizes.
# a and W are cast again in the backward: a kept op does not run in the recompute. The backward runs only what the
# needed gradients ask for: the per-batch products and their reduce when the weight or the gate needs a gradient, the
# dgrad GEMM when a does.


def _forward_fp8_impl(a, weight, bias, resid, gate, fwd_dtype, default_backend):
    from primus_turbo.pytorch.kernels.gemm.linear_fp8_impl import linear_fp8_forward

    y = linear_fp8_forward(a, weight, bias, None, None, fwd_dtype, default_backend)
    return _gated_residual(resid, y, gate)


def _backward_fp8_impl(
    g, a, weight, bias, gate, fwd_dtype, bwd_dtype, default_backend, grad_a_nt, need_a, need_wgate
):
    """(da, dW, db, dgate); da is None unless ``need_a``, dW and dgate are None unless ``need_wgate``."""
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl
    from primus_turbo.pytorch.kernels.gemm.linear_fp8_impl import (
        _transposed,
        linear_fp8_cast,
    )

    B, S, D = g.shape
    Fdim = a.shape[-1]
    gate2 = _gate2d(gate, B, D)
    opts = dict(granularity=ScalingGranularity.TENSORWISE.value, default_backend=default_backend)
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
    da = dw = dgate = None
    if need_wgate:
        # one tensorwise scale for each of g and a; one GEMM per batch element, reduced before the next one runs
        g8, g_scale_inv = linear_fp8_cast(g, bwd_dtype, None)
        a8, a_scale_inv = linear_fp8_cast(a, fwd_dtype, None)
        dgate_w = torch.empty(B, D, dtype=torch.float32, device=g.device)
        dw_acc = None
        block_k = triton.next_power_of_2(Fdim)
        for b in range(B):
            rows = slice(b * S, (b + 1) * S)
            # ([S, F]^T @ [S, D])^T: the TN weight-gradient GEMM of gemm_fp8 and linear_fp8
            P = gemm_fp8_impl(
                a8[rows], a_scale_inv, True, g8[rows], g_scale_inv, False, torch.bfloat16, True, **opts
            )
            if B == 1:
                dw_acc = torch.empty(D, Fdim, dtype=torch.bfloat16, device=g.device)
                ffn_down_reduce_kernel[(D,)](
                    P, weight, gate2, dw_acc, dgate_w, B=1, D=D, Fdim=Fdim, BLOCK_K=block_k, num_warps=8
                )
            else:
                if dw_acc is None:
                    dw_acc = torch.empty(D, Fdim, dtype=torch.float32, device=g.device)
                ffn_down_reduce_acc_kernel[(D,)](
                    P,
                    weight,
                    gate2[b : b + 1],
                    dw_acc,
                    dgate_w[b : b + 1],
                    B=1,
                    D=D,
                    Fdim=Fdim,
                    FIRST=(b == 0),
                    BLOCK_K=block_k,
                    num_warps=8,
                )
            del P
        del g8, a8
        dw = dw_acc.to(weight.dtype)
        dgate = dgate_w + (bias.float()[None, :] * sg if bias is not None else 0.0)
        dgate = dgate.reshape(B, 1, D).to(gate.dtype)
    if need_a:
        dy8, dy_scale_inv = linear_fp8_cast(dy, bwd_dtype, None)
        w8, w_scale_inv = linear_fp8_cast(weight, fwd_dtype, None)
        # NT: [B * S, D] @ ([F, D])^T against the transposed FP8 weight; NN: [B * S, D] @ [D, F]
        w_op = _transposed(w8, plain_ops=False) if grad_a_nt else w8
        da = gemm_fp8_impl(dy8, dy_scale_inv, False, w_op, w_scale_inv, grad_a_nt, a.dtype, False, **opts)
        da = da.reshape(a.shape)
    db_out = db.to(bias.dtype) if bias is not None else None
    return da, dw, db_out, dgate


@torch.library.custom_op("primus_turbo::ffn_down_gated_residual_fp8", mutates_args=(), device_types="cuda")
def ffn_down_gated_residual_fp8_op(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    resid: torch.Tensor,
    gate: torch.Tensor,
    fwd_dtype: torch.dtype,
    bwd_dtype: torch.dtype,
    default_backend: int,
    grad_a_nt: bool,
) -> torch.Tensor:
    # bwd_dtype and grad_a_nt (the input-gradient GEMM as NT or NN) are used by the backward only
    return _forward_fp8_impl(a, weight, bias, resid, gate, fwd_dtype, default_backend)


@ffn_down_gated_residual_fp8_op.register_fake
def _(a, weight, bias, resid, gate, fwd_dtype, bwd_dtype, default_backend, grad_a_nt):
    return resid.new_empty(resid.shape)


@torch.library.custom_op(
    "primus_turbo::ffn_down_gated_residual_fp8_bwd", mutates_args=(), device_types="cuda"
)
def ffn_down_gated_residual_fp8_bwd_op(
    g: torch.Tensor,
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    gate: torch.Tensor,
    fwd_dtype: torch.dtype,
    bwd_dtype: torch.dtype,
    default_backend: int,
    grad_a_nt: bool,
    need_a: bool,
    need_wgate: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(da, dW, db, dgate); a gradient that is not computed (``need_a``, ``need_wgate``, no bias) is an empty
    tensor."""
    da, dw, db, dgate = _backward_fp8_impl(
        g.contiguous(),
        a,
        weight.contiguous(),
        bias,
        gate,
        fwd_dtype,
        bwd_dtype,
        default_backend,
        grad_a_nt,
        need_a,
        need_wgate,
    )
    return (
        da if da is not None else a.new_empty(0),
        dw if dw is not None else weight.new_empty(0),
        db if db is not None else g.new_empty(0),
        dgate if dgate is not None else gate.new_empty(0),
    )


@ffn_down_gated_residual_fp8_bwd_op.register_fake
def _(g, a, weight, bias, gate, fwd_dtype, bwd_dtype, default_backend, grad_a_nt, need_a, need_wgate):
    B, S, D = g.shape
    return (
        a.new_empty(a.shape if need_a else (0,)),
        weight.new_empty(weight.shape if need_wgate else (0,)),
        (bias.new_empty(bias.shape) if bias is not None else g.new_empty(0)),
        gate.new_empty((B, 1, D) if need_wgate else (0,)),
    )


def _setup_context_fp8(ctx, inputs, output):
    a, weight, bias, resid, gate = inputs[:5]
    ctx.save_for_backward(a, weight, bias, gate)
    ctx.fp8 = inputs[5:]


def _backward_fp8(ctx, grad):
    a, weight, bias, gate = ctx.saved_tensors
    need_a, need_weight, need_bias, _, need_gate = ctx.needs_input_grad[:5]
    da, dw, db, dgate = torch.ops.primus_turbo.ffn_down_gated_residual_fp8_bwd(
        grad, a, weight, bias, gate, *ctx.fp8, need_a, need_weight or need_gate
    )
    return (
        da if need_a else None,
        dw if need_weight else None,
        db if bias is not None and need_bias else None,
        grad,
        dgate if need_gate else None,
    ) + (None,) * 4


ffn_down_gated_residual_fp8_op.register_autograd(_backward_fp8, setup_context=_setup_context_fp8)
