###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Two-stage MegaMoE stage1 (gate-up) FlyDSL kernel composition."""

from typing import Optional

import torch

from primus_turbo.flydsl.mega import (
    dispatch_grouped_gemm_bf16_flydsl_kernel,
    grouped_gemm_combine_bf16_flydsl_kernel,
)
from primus_turbo.flydsl.mega.bf16.dispatch_prologue_kernel import (
    DispatchHandle,
    run_dispatch_prologue,
)
from primus_turbo.flydsl.mega.bf16.grouped_gemm_bf16_kernel import (
    grouped_gemm_bf16_variable_k_flydsl_kernel,
)
from primus_turbo.pytorch.core.utils import is_gfx1250


def fused_mega_moe_stage1_forward_impl(
    x: torch.Tensor,
    w1: torch.Tensor,
    group,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    save_dispatched_x: bool = False,
):
    """dispatch + grouped L1 GEMM (nt). Returns ``(l1_out, dispatch_weights, handle)``.

    With ``save_dispatched_x`` a fourth value follows: a copy of the x rows this rank received, which
    lets the backward compute dW1 without sending x again."""
    if is_gfx1250():
        from primus_turbo.pytorch.kernels.fused_mega_moe import (
            fused_mega_moe_gfx1250_impl as gfx1250,
        )

        out = gfx1250.stage1_forward(x, w1, group, topk_idx, topk_weights)
        return (*out, None) if save_dispatched_x else out
    handle, dispatch_weights = run_dispatch_prologue(x, w1, group, topk_idx, topk_weights)
    l1_out, token_buffer, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(
        x, w1, group, handle=handle, layout="nt"
    )
    if not save_dispatched_x:
        return l1_out, dispatch_weights, handle
    # the shared token buffer is overwritten by the next dispatch (any layer's), so keep a copy
    return l1_out, dispatch_weights, handle, token_buffer.clone()


def fused_mega_moe_stage1_backward_impl(
    grad_l1: torch.Tensor,
    saved_x: torch.Tensor,
    w1: torch.Tensor,
    handle: DispatchHandle,
    group,
    topk_idx: torch.Tensor,
    grad_gate: torch.Tensor,
    num_tokens: int,
    num_topk: int,
    dw1_out: Optional[torch.Tensor] = None,
    dispatched_x: Optional[torch.Tensor] = None,
):
    """L1 dgrad combine + dW1 (variable-K tn wgrad).

    ``dispatched_x`` is the forward's copy of the received x rows; without it x is dispatched again.

    Returns ``(dx, grad_topk_weights, dW1)``. ``grad_gate`` (from stage2's
    SwiGLU^T) is scattered into ``grad_topk_weights`` by the combine kernel.
    With ``dw1_out``, dW1 is added into it and returned as None.
    """
    if is_gfx1250():
        from primus_turbo.pytorch.kernels.fused_mega_moe import (
            fused_mega_moe_gfx1250_impl as gfx1250,
        )

        return gfx1250.stage1_backward(grad_l1, saved_x, w1, handle, topk_idx, grad_gate, dw1_out=dw1_out)
    topk_indices_flat = topk_idx.contiguous().view(-1)

    # L1 dgrad (grad_l1 @ w1, nn) + combine PUSH + dx reduce + grad_gate scatter
    dx, grad_topk_weights_flat = grouped_gemm_combine_bf16_flydsl_kernel(
        grad_l1,
        w1,
        handle,
        topk_indices=topk_indices_flat,
        grad_gate=grad_gate,
        layout="nn",
    )

    if dispatched_x is not None and dispatched_x.shape[0] > 0:
        # dW1 = grad_l1^T @ pool(x), the pool gathered from the rows the forward received
        dW1 = grouped_gemm_bf16_variable_k_flydsl_kernel(
            grad_l1,
            dispatched_x,
            handle.num_tokens_per_expert_prefix,
            masked_k=handle.num_tokens_per_expert,
            trans_c=False,
            b_row_idx=handle.pool_row_to_recv_token,
        )
    else:
        # dW1 = pool(x)^T @ grad_l1 (variable-K tn wgrad; re-dispatch saved x)
        dW1, _, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(
            saved_x,
            grad_l1,
            group,
            handle=handle,
            layout="tn",
            trans_c=True,
        )

    if dw1_out is not None:
        dw1_out.add_(dW1)
        dW1 = None
    return dx, grad_topk_weights_flat.view(num_tokens, num_topk), dW1
