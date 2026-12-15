###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Two-stage MegaMoE stage2 (gate-down) FlyDSL kernel composition."""

from typing import Optional

import torch

from primus_turbo.flydsl.mega import (
    dispatch_grouped_gemm_bf16_flydsl_kernel,
    grouped_gemm_combine_bf16_flydsl_kernel,
)
from primus_turbo.flydsl.mega.bf16.dispatch_prologue_kernel import DispatchHandle
from primus_turbo.flydsl.mega.bf16.grouped_gemm_bf16_kernel import (
    grouped_gemm_bf16_variable_k_flydsl_kernel,
)
from primus_turbo.flydsl.utils.glu_activation import GLUActivation
from primus_turbo.flydsl.utils.swiglu_kernel import (
    swiglu_backward_flydsl_kernel,
    swiglu_flydsl_kernel,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_bias_impl import (
    fc1_bias_backward,
    fc2_bias_backward,
)


def fused_mega_moe_stage2_forward_impl(
    l1_out: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    dispatch_weights: torch.Tensor,
    activation: Optional[GLUActivation] = None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SwiGLU (routing-weighted) + grouped L2 GEMM + combine (nt). Returns y.

    ``fc1_bias`` [E_local, 2I] is added to ``l1_out`` inside the activation, ``fc2_bias`` [E_local, H]
    to each row's L2 output scaled by its routing weight, inside the combine push."""
    if is_gfx1250():
        from primus_turbo.pytorch.kernels.fused_mega_moe import (
            fused_mega_moe_gfx1250_impl as gfx1250,
        )

        return gfx1250.stage2_forward(
            l1_out, w2, handle, topk_idx, dispatch_weights, activation, fc1_bias, fc2_bias
        )
    # bound swiglu by THIS handle's tile count (per-forward, not shared symm)
    act = swiglu_flydsl_kernel(
        l1_out,
        num_tile_blocks=handle.num_tile_blocks,
        scale=dispatch_weights,
        activation=activation,
        bias=fc1_bias,
        tile_to_expert=handle.tile_to_expert,
    )

    # fused grouped L2 GEMM + combine PUSH + topk reduce
    y, _ = grouped_gemm_combine_bf16_flydsl_kernel(
        act,
        w2,
        handle,
        topk_indices=topk_idx.contiguous().view(-1),
        layout="nt",
        bias=fc2_bias,
        bias_scale=dispatch_weights,
    )
    return y


def fused_mega_moe_stage2_backward_impl(
    grad_y: torch.Tensor,
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    group,
    activation: Optional[GLUActivation] = None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    dw2_out: Optional[torch.Tensor] = None,
):
    """L2 dgrad (nn) + SwiGLU^T + dW2 (+ the bias grads).

    Returns ``(grad_l1, grad_gate, dW2, d_fc1_bias, d_fc2_bias)``; a bias grad is None without its bias.
    With ``dw2_out``, dW2 is added into it and returned as None."""
    if is_gfx1250():
        from primus_turbo.pytorch.kernels.fused_mega_moe import (
            fused_mega_moe_gfx1250_impl as gfx1250,
        )

        return gfx1250.stage2_backward(
            grad_y, l1_out, dispatch_weights, w2, handle, activation, fc1_bias, fc2_bias, dw2_out=dw2_out
        )
    dy = grad_y.contiguous().to(torch.bfloat16)

    # L2 dgrad: cross-rank dispatch PUSH + grouped GEMM (nn)
    grad_swiglu, dispatch_l2_grad, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(
        dy,
        w2,
        group,
        handle=handle,
        layout="nn",
    )

    # SwiGLU^T (re-inject routing weight) -> grad wrt l1_out + gate grad + weighted act
    grad_l1, grad_gate, act_weighted = swiglu_backward_flydsl_kernel(
        grad_swiglu,
        l1_out,
        scale=dispatch_weights,
        return_gate=True,
        return_act_w=True,
        num_tile_blocks=handle.num_tile_blocks,
        activation=activation,
        bias=fc1_bias,
        tile_to_expert=handle.tile_to_expert,
    )

    # dW2 = dispatched(dy)^ @ act_weighted (variable-K)
    dW2 = grouped_gemm_bf16_variable_k_flydsl_kernel(
        dispatch_l2_grad,
        act_weighted,
        handle.num_tokens_per_expert_prefix,
        masked_k=handle.num_tokens_per_expert,
        trans_c=False,
        a_row_idx=handle.pool_row_to_recv_token,
    )
    # the dispatched dy lives in the symm buffer, which stage1's backward re-dispatches x into
    d_fc2_bias = (
        None
        if fc2_bias is None
        else fc2_bias_backward(dispatch_l2_grad, handle, dispatch_weights, fc2_bias, grad_gate)
    )
    d_fc1_bias = None if fc1_bias is None else fc1_bias_backward(grad_l1, handle, fc1_bias.dtype)
    if dw2_out is not None:
        dw2_out.add_(dW2)
        dW2 = None
    return grad_l1, grad_gate, dW2, d_fc1_bias, d_fc2_bias


def _pool_groups(handle: DispatchHandle):
    """``(group_lens, group_offs)`` of the pool in whole 256-row blocks per expert: grouped GEMM groups that cover
    every pool row (the padding rows compute on zeros or on nothing that is read)."""
    prefix = handle.num_tokens_per_expert_prefix
    return prefix[1:] - prefix[:-1], prefix


def stage2_post_norm_forward_gfx950(
    l1_out: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    dispatch_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    activation: Optional[GLUActivation] = None,
):
    """Unweighted activation + the fused L2 GEMM + combine, the post norm with the routing weight applied per row
    in the combine's fold (``post_norm`` of ``grouped_gemm_combine_bf16_flydsl_kernel``).

    Returns ``(y, l2, rstd)``: the MoE output, and for the backward the L2 output (pool rows) and the norm's
    ``rstd`` per routed row. The activation is not kept: the backward recomputes it in the activation backward."""
    act = swiglu_flydsl_kernel(
        l1_out, num_tile_blocks=handle.num_tile_blocks, scale=None, activation=activation
    )
    y, l2, rstd = grouped_gemm_combine_bf16_flydsl_kernel(
        act,
        w2,
        handle,
        topk_indices=topk_idx.contiguous().view(-1),
        layout="nt",
        post_norm=(norm_weight, dispatch_weights, eps),
    )
    return y[: topk_idx.shape[0]], l2, rstd


# up to this many pool rows per balanced share the post norm's dgrad runs fused with the dispatch (measured: the
# fused launch wins on even routing, ~1x, and loses on skewed pools, ~7x, where its in-tile norm is the slower part)
_POST_NORM_FUSED_DGRAD_MAX_ROWS_RATIO = 1.5


def stage2_post_norm_backward_gfx950(
    grad_y: torch.Tensor,
    l1_out: torch.Tensor,
    l2: Optional[torch.Tensor],
    rstd: torch.Tensor,
    dispatch_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    activation: Optional[GLUActivation] = None,
    need_norm_weight_grad: bool = True,
    dw2_out: Optional[torch.Tensor] = None,
):
    """dy dispatch + post-norm backward + L2 dgrad + activation backward + dW2. On a balanced pool the dispatch,
    the norm's backward (in the dgrad tiles) and the dgrad run as one launch, so the dispatch hides behind the
    dgrad as in the standard path; on a skewed one (many more pool rows than an even split gives) the norm runs
    as its own kernel between the dispatch and the dgrad, which is faster there. The activation backward also
    returns the activation dW2 reads (bit-identical to the forward's). ``l2`` None recomputes it: the activation
    first, then the L2 output with Turbo's grouped GEMM. With ``dw2_out`` dW2 is added into it and returned as
    None."""
    from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel import (
        grouped_gemm_bf16_nn_flydsl_kernel,
    )
    from primus_turbo.flydsl.mega.bf16.dispatch_grouped_gemm_bf16_kernel import (
        dispatch_only_bf16_flydsl_kernel,
        dispatch_post_norm_dgrad_bf16_flydsl_kernel,
    )
    from primus_turbo.flydsl.mega.bf16.symm_buffer import get_symm_buffer_for_mega_moe
    from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_post_norm_impl import (
        post_norm_backward_rows,
    )
    from primus_turbo.pytorch.ops.grouped_gemm import grouped_gemm

    dy = grad_y.contiguous().to(torch.bfloat16)
    group_lens, group_offs = _pool_groups(handle)
    act = None
    if l2 is None:
        act = swiglu_flydsl_kernel(
            l1_out, num_tile_blocks=handle.num_tile_blocks, scale=None, activation=activation
        )
        l2 = grouped_gemm(act, w2, group_lens, group_offs, trans_b=True)
    # the pool's row count is on the host already (the prologue read it back): an even split gives each rank
    # its tokens x topk routes plus up to a block of padding per expert
    balanced_rows = dy.shape[0] * int(get_symm_buffer_for_mega_moe().num_topk) + w2.shape[0] * 256
    if l2.shape[0] <= _POST_NORM_FUSED_DGRAD_MAX_ROWS_RATIO * balanced_rows:
        grad_act, dl2, grad_gate, d_norm_weight = dispatch_post_norm_dgrad_bf16_flydsl_kernel(
            dy, handle, l2, rstd, dispatch_weights, norm_weight, w2, need_norm_weight_grad
        )
    else:
        token_buffer = dispatch_only_bf16_flydsl_kernel(dy, handle)
        dl2, grad_gate, d_norm_weight = post_norm_backward_rows(
            token_buffer, l2, rstd, dispatch_weights, norm_weight, handle, need_norm_weight_grad
        )
        # dl2 [pool rows, hidden] @ w2[e] [hidden, inter], on the gfx950 FlyDSL grouped NN GEMM
        grad_act = grouped_gemm_bf16_nn_flydsl_kernel(dl2, w2, group_offs)
    if act is None:
        grad_l1, act = swiglu_backward_flydsl_kernel(
            grad_act, l1_out, handle.num_tile_blocks, scale=None, return_act_w=True, activation=activation
        )
    else:
        grad_l1 = swiglu_backward_flydsl_kernel(
            grad_act, l1_out, handle.num_tile_blocks, scale=None, activation=activation
        )
    # dW2[e] = dl2[e].T @ act[e] -> [E, hidden, inter], over expert e's routed rows only
    dW2 = grouped_gemm_bf16_variable_k_flydsl_kernel(
        dl2,
        act,
        group_offs,
        masked_k=handle.num_tokens_per_expert,
        trans_c=False,
    )
    if dw2_out is not None:
        dw2_out.add_(dW2)
        return grad_l1, grad_gate, None, d_norm_weight
    return grad_l1, grad_gate, dW2.to(w2.dtype), d_norm_weight
