###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused mega MoE forward custom op: dispatch grouped GEMM + SwiGLU + grouped GEMM combine (FlyDSL)."""

from typing import List, Optional, Tuple

import torch
from torch.distributed.distributed_c10d import _resolve_process_group

from primus_turbo.flydsl.mega import (
    dispatch_grouped_gemm_bf16_flydsl_kernel,
    grouped_gemm_combine_bf16_flydsl_kernel,
)
from primus_turbo.flydsl.mega.bf16.dispatch_prologue_kernel import (
    DISPATCH_HANDLE_DTYPES,
    DispatchHandle,
    run_dispatch_prologue,
)
from primus_turbo.flydsl.utils.glu_activation import (
    GLUActivation,
    activation_constexpr,
)
from primus_turbo.flydsl.utils.swiglu_kernel import swiglu_flydsl_kernel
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


class FusedMegaMoEForwardFlyDSLBackend(KernelBackend):
    """FlyDSL fused MoE forward: dispatch grouped GEMM (nt) + SwiGLU + grouped GEMM combine (nt)."""

    @staticmethod
    def can_handle(
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= x.dim() == 2 and w1.dim() == 3 and w2.dim() == 3
        supported &= x.dtype in _SUPPORTED_DTYPES
        supported &= w1.dtype in _SUPPORTED_DTYPES and w2.dtype in _SUPPORTED_DTYPES
        if is_gfx1250():
            from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl import (
                gfx1250_supports,
            )

            supported &= gfx1250_supports(w1, w2, kwargs.get("layout"))
        return supported

    @staticmethod
    def execute(
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        group,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        layout: str,
        activation: Optional[List[float]] = None,
        save_dispatched_x: bool = False,
        save_act: bool = False,
        **kwargs,
    ):

        if is_gfx1250():
            from primus_turbo.pytorch.kernels.fused_mega_moe import (
                fused_mega_moe_gfx1250_impl as gfx1250,
            )

            l1_out, dispatch_weights, handle = gfx1250.stage1_forward(x, w1, group, topk_idx, topk_weights)
            y = gfx1250.stage2_forward(l1_out, w2, handle, topk_idx, dispatch_weights, activation)
            no_rows = x.new_empty((0, x.shape[1]))
            return y, l1_out, dispatch_weights, list(handle), no_rows, no_rows
        handle, dispatch_weights = run_dispatch_prologue(x, w1, group, topk_idx, topk_weights)
        l1_out, token_buffer, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(
            x, w1, group, handle=handle, layout=layout
        )
        # the shared token buffer is overwritten by the next dispatch (any layer's), so the rows the
        # backward's dW1 reads are copied out here; an empty tensor tells it to dispatch x again
        # (copied out in the combine kernel's grid, while its push holds the kernel open)

        # routing weight is applied to act here: sum_k w_k * W2(a_k) == sum_k W2(w_k * a_k)
        act = swiglu_flydsl_kernel(
            l1_out, num_tile_blocks=handle.num_tile_blocks, scale=dispatch_weights, activation=activation
        )

        # fused grouped L2 GEMM + combine PUSH + topk reduce
        topk_flat = topk_idx.contiguous().view(-1)
        if save_dispatched_x:
            y, _, dispatched_x = grouped_gemm_combine_bf16_flydsl_kernel(
                act, w2, handle, topk_indices=topk_flat, layout=layout, keep_dispatched_x=True
            )
        else:
            y, _ = grouped_gemm_combine_bf16_flydsl_kernel(
                act, w2, handle, topk_indices=topk_flat, layout=layout
            )
            dispatched_x = x.new_empty((0, x.shape[1]))
        # the weighted activation is dW2's operand: kept with the dispatched rows, the backward runs
        # dW2 in the grid of its L2 dgrad, on the CUs that wait for the pushed rows; an empty tensor
        # tells it to rebuild the activation in SwiGLU^T. With one local expert dW2 needs every pushed
        # row, so nothing of it could run early and the activation is not kept.
        keep_act = save_act and save_dispatched_x and w2.shape[0] > 1
        kept_act = act if keep_act else act.new_empty((0, act.shape[1]))
        return y, l1_out, dispatch_weights, list(handle), dispatched_x, kept_act


_FUSED_MEGA_MOE_FORWARD_BACKENDS = {
    # autotune is kernel-internal; skip framework-level backend profiling
    BackendType.FLYDSL: BackendEntry(FusedMegaMoEForwardFlyDSLBackend, autotune=False),
}


class FusedMegaMoEForwardKernelDispatcher(AutoKernelDispatcher):
    _backends = _FUSED_MEGA_MOE_FORWARD_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, x, w1, w2, layout, **kwargs):
        num_tokens = x.shape[0]
        num_topk = kwargs["topk_idx"].shape[-1]
        G = w1.shape[0]
        # w1: [G, 2I, K], w2: [G, N, I] for nt layout
        n1_idx, k1_idx = (1, 2) if layout == "nt" else (2, 1)
        N1, K1 = w1.shape[n1_idx], w1.shape[k1_idx]
        n2_idx = 1 if layout == "nt" else 2
        N2 = w2.shape[n2_idx]
        return (G, N1, K1, N2, num_tokens, num_topk, layout, x.dtype)


_torch_custom_op_wrapper = torch.library.custom_op

# Kernel writes only the active symm workspace via raw pointers (untracked, not args); outputs are fresh


@_torch_custom_op_wrapper(
    "primus_turbo::fused_mega_moe_forward",
    mutates_args=(),
    device_types="cuda",
)
def _fused_mega_moe_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    group_name: str,
    default_backend: int,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    layout: str,
    activation: Optional[List[float]] = None,
    save_dispatched_x: bool = False,
    save_act: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor]:
    group = _resolve_process_group(group_name)
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))

    kwargs = dict(
        x=x,
        w1=w1,
        w2=w2,
        group=group,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        layout=layout,
        activation=activation,
        save_dispatched_x=save_dispatched_x,
        save_act=save_act,
    )
    return FusedMegaMoEForwardKernelDispatcher.dispatch(default_backend_choice, None, **kwargs)


@_fused_mega_moe_forward.register_fake
def _fused_mega_moe_forward_meta(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    group_name: str,
    default_backend: int,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    layout: str,
    activation: Optional[List[float]] = None,
    save_dispatched_x: bool = False,
    save_act: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor]:
    # Pool and routing-table lengths depend on the routing, so they are unbacked sizes; inductor
    # checks every real output against these shapes.
    ctx = torch.library.get_ctx()
    N2 = w2.shape[1] if layout == "nt" else w2.shape[2]
    two_I = w1.shape[1] if layout == "nt" else w1.shape[2]
    num_tokens = x.shape[0]
    num_pool_rows = ctx.new_dynamic_size()
    y = x.new_empty((num_tokens, N2), dtype=torch.bfloat16)
    l1_out = x.new_empty((num_pool_rows, two_I), dtype=torch.bfloat16)
    dispatch_weights = x.new_empty((num_pool_rows,), dtype=torch.float32)
    # save_for_backward(*handle) fixes the handle length at trace time, so the fake needs every field.
    handle = DispatchHandle(
        *(x.new_empty((ctx.new_dynamic_size(),), dtype=dtype) for dtype in DISPATCH_HANDLE_DTYPES)
    )
    handle = handle._replace(
        pool_row_to_route=x.new_empty((num_pool_rows,), dtype=DISPATCH_HANDLE_DTYPES.pool_row_to_route),
        recv_token_to_pool_rows=x.new_empty(
            (ctx.new_dynamic_size(), topk_idx.shape[-1]), dtype=DISPATCH_HANDLE_DTYPES.recv_token_to_pool_rows
        ),
    )
    # all received rows when kept, no row otherwise
    dispatched_x = x.new_empty((ctx.new_dynamic_size(), x.shape[1]), dtype=torch.bfloat16)
    # all pool rows when kept, no row otherwise
    kept_act = x.new_empty((ctx.new_dynamic_size(), two_I // 2), dtype=torch.bfloat16)
    return y, l1_out, dispatch_weights, list(handle), dispatched_x, kept_act


def fused_mega_moe_forward_impl(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    group: torch.distributed.group,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    layout: str,
    default_backend: int,
    activation: Optional[GLUActivation] = None,
    save_dispatched_x: bool = False,
    save_act: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, DispatchHandle, torch.Tensor, torch.Tensor]:
    """Fused MoE forward; returns ``(y, l1_out, dispatch_weights, handle, dispatched_x, kept_act)``.

    ``dispatched_x`` is a copy of the x rows this rank received when ``save_dispatched_x`` is set (the
    backward computes dW1 from it), and has no rows otherwise (the backward dispatches x again).
    ``kept_act`` is the weighted SwiGLU output when ``save_act`` is set together with it (the backward
    computes dW2 from it), and has no rows otherwise (the backward rebuilds it)."""
    y, l1_out, dispatch_weights, handle, dispatched_x, kept_act = _fused_mega_moe_forward(
        x,
        w1,
        w2,
        group.group_name,
        default_backend,
        topk_idx,
        topk_weights,
        layout,
        None if activation is None else list(activation_constexpr(activation)),
        save_dispatched_x,
        save_act,
    )
    return y, l1_out, dispatch_weights, DispatchHandle(*handle), dispatched_x, kept_act
