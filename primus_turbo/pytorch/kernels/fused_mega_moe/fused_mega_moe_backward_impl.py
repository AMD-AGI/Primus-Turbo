###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused mega MoE backward custom op: conjugate of forward via Dispatch<->Combine duality (FlyDSL)."""

from typing import List, Optional, Tuple

import torch
from torch.distributed.distributed_c10d import _resolve_process_group

from primus_turbo.flydsl.mega import (
    dispatch_grouped_gemm_bf16_flydsl_kernel,
    grouped_gemm_combine_bf16_flydsl_kernel,
)
from primus_turbo.flydsl.mega.bf16.dispatch_prologue_kernel import DispatchHandle
from primus_turbo.flydsl.mega.bf16.grouped_gemm_bf16_kernel import (
    grouped_gemm_bf16_variable_k_flydsl_kernel,
)
from primus_turbo.flydsl.utils.glu_activation import (
    GLUActivation,
    activation_constexpr,
)
from primus_turbo.flydsl.utils.swiglu_kernel import swiglu_backward_flydsl_kernel
from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    KernelBackend,
    TuneCache,
)
from primus_turbo.pytorch.core.utils import is_gfx1250

_SUPPORTED_DTYPES = (torch.bfloat16,)


class FusedMegaMoEBackwardFlyDSLBackend(KernelBackend):
    """FlyDSL fused MoE backward: L2 dgrad (nn) + SwiGLU^T + dW2 + L1 dgrad combine (nn) + dW1 (tn)."""

    @staticmethod
    def can_handle(
        grad_y: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= grad_y.dim() == 2 and w1.dim() == 3 and w2.dim() == 3
        supported &= grad_y.dtype in _SUPPORTED_DTYPES
        supported &= w1.dtype in _SUPPORTED_DTYPES and w2.dtype in _SUPPORTED_DTYPES
        return supported

    @staticmethod
    def execute(
        grad_y: torch.Tensor,
        saved_x: torch.Tensor,
        l1_out: torch.Tensor,
        dispatch_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_idx: torch.Tensor,
        handle: list,
        group,
        num_tokens: int,
        num_topk: int,
        activation: Optional[List[float]] = None,
        dispatched_x: Optional[torch.Tensor] = None,
        kept_act: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        handle = DispatchHandle(*handle)
        dy = grad_y.contiguous().to(torch.bfloat16)
        if is_gfx1250():
            return _backward_gfx1250(
                dy, saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, handle, activation
            )

        has_kept_x = dispatched_x is not None and dispatched_x.shape[0] > 0
        if has_kept_x and kept_act is not None and kept_act.shape[0] > 0:
            # L2 dgrad: cross-rank dispatch PUSH + grouped GEMM (nn), and in the same grid dW2 =
            # pool(dy)^T @ act (the forward's weighted activation): the dgrad alone leaves CUs waiting
            # for the rows the push lands
            grad_swiglu, _, _, dW2 = dispatch_grouped_gemm_bf16_flydsl_kernel(
                dy,
                w2,
                group,
                handle=handle,
                layout="nn",
                wgrad_act=kept_act,
            )
            # SwiGLU^T (re-inject routing weight) + gate grad
            grad_l1, grad_gate = swiglu_backward_flydsl_kernel(
                grad_swiglu,
                l1_out,
                scale=dispatch_weights,
                return_gate=True,
                # bound by THIS handle's tile count (per-forward, not shared symm)
                num_tile_blocks=handle.num_tile_blocks,
                activation=activation,
            )
        else:
            # L2 dgrad: cross-rank dispatch PUSH + grouped GEMM (nn)
            grad_swiglu, dispatch_l2_grad, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(
                dy,
                w2,
                group,
                handle=handle,
                layout="nn",
            )

            # SwiGLU^T (re-inject routing weight) + gate grad
            grad_l1, grad_gate, act_weighted = swiglu_backward_flydsl_kernel(
                grad_swiglu,
                l1_out,
                scale=dispatch_weights,
                return_gate=True,
                return_act_w=True,
                # bound by THIS handle's tile count (per-forward, not shared symm)
                num_tile_blocks=handle.num_tile_blocks,
                activation=activation,
            )

            dW2 = grouped_gemm_bf16_variable_k_flydsl_kernel(
                dispatch_l2_grad,
                act_weighted,
                handle.num_tokens_per_expert_prefix,
                masked_k=handle.num_tokens_per_expert,
                trans_c=False,
                a_row_idx=handle.pool_row_to_recv_token,
            )

        if has_kept_x:
            # L1 dgrad (grad_l1 @ w1, nn) + combine PUSH + dx reduce + grad_gate scatter, and in the same
            # grid dW1 = grad_l1^T @ pool(x), the pool gathered from the rows the forward received: its
            # tiles run on the CUs the push would otherwise leave idle after the dgrad tiles
            dx, grad_topk_weights_flat, dW1 = grouped_gemm_combine_bf16_flydsl_kernel(
                grad_l1,
                w1,
                handle,
                topk_indices=topk_idx.contiguous().view(-1),
                grad_gate=grad_gate,
                layout="nn",
                wgrad_x=dispatched_x,
            )
        else:
            # L1 dgrad (grad_l1 @ w1, nn) + combine PUSH + dx reduce + grad_gate scatter
            dx, grad_topk_weights_flat = grouped_gemm_combine_bf16_flydsl_kernel(
                grad_l1,
                w1,
                handle,
                topk_indices=topk_idx.contiguous().view(-1),
                grad_gate=grad_gate,
                layout="nn",
            )
            # dW1 = pool(x)^T @ grad_l1 (variable-K tn wgrad; re-dispatch saved x)
            dW1, _, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(
                saved_x,
                grad_l1,
                group,
                handle=handle,
                layout="tn",
                trans_c=True,
            )

        # reshape the combine-reduce gate output to [num_tokens, num_topk]
        grad_topk_weights = grad_topk_weights_flat.view(num_tokens, num_topk)
        return dx, grad_topk_weights, dW1.to(w1.dtype), dW2.to(w2.dtype)


def _backward_gfx1250(dy, saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, handle, activation):
    from primus_turbo.pytorch.kernels.fused_mega_moe import (
        fused_mega_moe_gfx1250_impl as gfx1250,
    )

    grad_l1, grad_gate, dW2, _, _ = gfx1250.stage2_backward(
        dy, l1_out, dispatch_weights, w2, handle, activation
    )
    dx, grad_topk_weights, dW1 = gfx1250.stage1_backward(grad_l1, saved_x, w1, handle, topk_idx, grad_gate)
    return dx, grad_topk_weights, dW1, dW2


_FUSED_MEGA_MOE_BACKWARD_BACKENDS = {
    # autotune is kernel-internal; skip framework-level backend profiling
    BackendType.FLYDSL: BackendEntry(FusedMegaMoEBackwardFlyDSLBackend, autotune=False),
}


class FusedMegaMoEBackwardKernelDispatcher(AutoKernelDispatcher):
    _backends = _FUSED_MEGA_MOE_BACKWARD_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, grad_y, w1, w2, num_tokens, num_topk, **kwargs):
        G = w1.shape[0]
        # w1: [G, 2I, K], w2: [G, N, I]
        N1, K1 = w1.shape[1], w1.shape[2]
        N2 = w2.shape[1]
        return (G, N1, K1, N2, num_tokens, num_topk, grad_y.dtype)


_torch_custom_op_wrapper = torch.library.custom_op

# Kernel writes only the active symm workspace via raw pointers (untracked, not args); outputs are fresh


@_torch_custom_op_wrapper(
    "primus_turbo::fused_mega_moe_backward",
    mutates_args=(),
    device_types="cuda",
)
def _fused_mega_moe_backward(
    grad_y: torch.Tensor,
    saved_x: torch.Tensor,
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_idx: torch.Tensor,
    handle: List[torch.Tensor],
    group_name: str,
    num_tokens: int,
    num_topk: int,
    default_backend: int,
    activation: Optional[List[float]] = None,
    dispatched_x: Optional[torch.Tensor] = None,
    kept_act: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    group = _resolve_process_group(group_name)
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))

    kwargs = dict(
        grad_y=grad_y,
        saved_x=saved_x,
        l1_out=l1_out,
        dispatch_weights=dispatch_weights,
        w1=w1,
        w2=w2,
        topk_idx=topk_idx,
        handle=handle,
        group=group,
        num_tokens=num_tokens,
        num_topk=num_topk,
        activation=activation,
        dispatched_x=dispatched_x,
        kept_act=kept_act,
    )
    return FusedMegaMoEBackwardKernelDispatcher.dispatch(default_backend_choice, None, **kwargs)


@_fused_mega_moe_backward.register_fake
def _fused_mega_moe_backward_meta(
    grad_y: torch.Tensor,
    saved_x: torch.Tensor,
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_idx: torch.Tensor,
    handle: List[torch.Tensor],
    group_name: str,
    num_tokens: int,
    num_topk: int,
    default_backend: int,
    activation: Optional[List[float]] = None,
    dispatched_x: Optional[torch.Tensor] = None,
    kept_act: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # eager-only path (EP rendezvous can't be traced); approximate meta for completeness.
    hidden = grad_y.shape[1]
    dx = grad_y.new_empty((num_tokens, hidden), dtype=torch.bfloat16)
    grad_topk_weights = grad_y.new_empty((num_tokens, num_topk), dtype=torch.float32)
    dW1 = w1.new_empty(w1.shape, dtype=w1.dtype)
    dW2 = w2.new_empty(w2.shape, dtype=w2.dtype)
    return dx, grad_topk_weights, dW1, dW2


def fused_mega_moe_backward_impl(
    grad_y: torch.Tensor,
    saved_x: torch.Tensor,
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_idx: torch.Tensor,
    handle: DispatchHandle,
    group: torch.distributed.group,
    num_tokens: int,
    num_topk: int,
    default_backend: int,
    activation: Optional[GLUActivation] = None,
    dispatched_x: Optional[torch.Tensor] = None,
    kept_act: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused MoE backward (conjugate of forward via Dispatch<->Combine duality).

    Returns (dx, grad_topk_weights, dW1, dW2). ``dispatched_x`` is the forward's copy of the received
    x rows; without it (None or no rows) x is dispatched again for dW1. ``kept_act`` is the forward's
    weighted SwiGLU output; without it SwiGLU^T rebuilds it and dW2 runs after it.
    """
    return _fused_mega_moe_backward(
        grad_y,
        saved_x,
        l1_out,
        dispatch_weights,
        w1,
        w2,
        topk_idx,
        list(handle),
        group.group_name,
        num_tokens,
        num_topk,
        default_backend,
        None if activation is None else list(activation_constexpr(activation)),
        dispatched_x,
        kept_act,
    )
