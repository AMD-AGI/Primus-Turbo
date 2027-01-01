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
_BALANCE_INTS = 7


def _has_gradient(w):
    """Whether ``w`` already holds a gradient: a ``.grad``, or a ``main_grad`` that is not all zero."""
    main_grad = getattr(w, "main_grad", None)
    return w.grad is not None or (main_grad is not None and bool(main_grad.any()))


def _with_balance(x, w1, w2, group, topk_idx, packed):
    """Relabel this micro-batch and hand the GEMMs the physical routes plus the slot weights.

    The slot tensors are the heap's own storage. The returned push tells the first micro-batch of a
    weight generation to fill them; a later micro-batch only waits. ``balance is None`` does not call this.
    """
    if not isinstance(packed, list) or len(packed) != _BALANCE_INTS:
        raise ValueError(f"balance: expected {_BALANCE_INTS} ints, got {packed!r}")
    from primus_turbo.flydsl.mega.gfx1250.balance_heap import get_balance_heap
    from primus_turbo.flydsl.mega.gfx1250.balance_kernel import BalanceConfig, BalancePush, run_balance
    from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_fp8_weights import weight_generation

    cfg = BalanceConfig(*[int(v) for v in packed])
    if w1.dim() != 3 or w2.dim() != 3 or w1.shape[1] % 2 != 0:
        raise ValueError(
            f"balance: w1 {tuple(w1.shape)} w2 {tuple(w2.shape)} must be [experts, 2I, H] and [experts, H, I]"
        )
    local = w1.shape[0]
    heap = get_balance_heap(
        group,
        layer=cfg.layer,
        num_experts=local * group.size(),
        slots=cfg.slots,
        hidden=x.shape[1],
        intermediate=w1.shape[1] // 2,
        w1=w1,
        w2=w2,
    )
    gen = weight_generation()
    is_first = gen != heap.planned_gen
    if is_first and gen == 0 and _has_gradient(w1):
        raise RuntimeError(
            f"balance: layer {cfg.layer} starts at weight generation 0 with a gradient already on w1; "
            "call advance_weight_generation() after each optimizer step"
        )
    if is_first:
        heap.planned_gen = gen
        heap.push_seq += 1
    call = run_balance(topk_idx, group, cfg, heap, is_first, heap.push_seq)
    if is_first:
        heap.snapshot_plan(gen)
    slots = heap.views()
    push = BalancePush(bool(is_first), int(heap.push_seq), int(cfg.slots), w2, heap)
    return call.phys_topk, [w1, slots["w1_slots"]], [w2, slots["w2_slots"]], push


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
        **kwargs,
    ):

        if is_gfx1250():
            from primus_turbo.pytorch.kernels.fused_mega_moe import (
                fused_mega_moe_gfx1250_impl as gfx1250,
            )

            route, w1_run, w2_run, push = topk_idx, w1, w2, None
            if kwargs.get("balance") is not None:
                route, w1_run, w2_run, push = _with_balance(x, w1, w2, group, topk_idx, kwargs["balance"])
            l1_out, dispatch_weights, handle = gfx1250.stage1_forward(
                x, w1_run, group, route, topk_weights, balance_push=push
            )
            y = gfx1250.stage2_forward(
                l1_out, w2_run, handle, route, dispatch_weights, activation, balance_push=push
            )
            # a balanced forward also hands back the routes it ran on: the backward combines over them
            return y, l1_out, dispatch_weights, list(handle) + ([route] if push is not None else [])
        handle, dispatch_weights = run_dispatch_prologue(x, w1, group, topk_idx, topk_weights)
        l1_out, _, _ = dispatch_grouped_gemm_bf16_flydsl_kernel(x, w1, group, handle=handle, layout=layout)

        # routing weight is applied to act here: sum_k w_k * W2(a_k) == sum_k W2(w_k * a_k)
        act = swiglu_flydsl_kernel(
            l1_out, num_tile_blocks=handle.num_tile_blocks, scale=dispatch_weights, activation=activation
        )

        # fused grouped L2 GEMM + combine PUSH + topk reduce
        y, _ = grouped_gemm_combine_bf16_flydsl_kernel(
            act, w2, handle, topk_indices=topk_idx.contiguous().view(-1), layout=layout
        )
        return y, l1_out, dispatch_weights, list(handle)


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
    balance: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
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
        balance=balance,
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
    balance: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    # Pool and routing-table lengths depend on the routing, so they are unbacked sizes; inductor
    # checks every real output against these shapes.
    has_plan = balance is not None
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
    return (
        y,
        l1_out,
        dispatch_weights,
        list(handle) + ([topk_idx.new_empty(topk_idx.shape)] if has_plan else []),
    )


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
    balance: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, DispatchHandle, torch.Tensor]:
    """Fused MoE forward; returns ``(y, l1_out, dispatch_weights, handle, route)``, ``route`` the expert ids
    the GEMMs ran on: ``topk_idx``, or with ``balance`` the relabeled physical ones."""
    y, l1_out, dispatch_weights, handle = _fused_mega_moe_forward(
        x,
        w1,
        w2,
        group.group_name,
        default_backend,
        topk_idx,
        topk_weights,
        layout,
        None if activation is None else list(activation_constexpr(activation)),
        balance,
    )
    n = len(DispatchHandle._fields)
    return (
        y,
        l1_out,
        dispatch_weights,
        DispatchHandle(*handle[:n]),
        handle[n] if len(handle) > n else topk_idx,
    )
