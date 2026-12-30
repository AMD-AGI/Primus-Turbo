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
        balance: Optional[List[int]] = None,
        **kwargs,
    ):
        handle = DispatchHandle(*handle)
        dy = grad_y.contiguous().to(torch.bfloat16)
        if is_gfx1250():
            return _backward_gfx1250(
                dy, saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, handle, activation, group, balance
            )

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


def _with_balance_backward(group, w1, w2, packed, handle):
    """The backward's view of the forward's balance: the slot weights, a push that only waits, and where
    the slot experts' dW goes. The first backward of a weight generation overwrites the fp32 gradient
    slots, a later one adds into them; ``gather_balance_grads`` then moves them to the owners."""
    from primus_turbo.flydsl.mega.gfx1250.balance_heap import get_balance_heap, host_gather
    from primus_turbo.flydsl.mega.gfx1250.balance_kernel import BalanceConfig, BalancePush
    from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_fp8_weights import weight_generation

    cfg = BalanceConfig(*[int(v) for v in packed])
    heap = get_balance_heap(
        group,
        layer=cfg.layer,
        num_experts=w1.shape[0] * group.size(),
        slots=cfg.slots,
        hidden=w1.shape[2],
        intermediate=w1.shape[1] // 2,
        w1=w1,
        w2=w2,
    )
    gen = weight_generation()
    if heap.grad_gen != gen:
        heap.device_gather = not host_gather()
        heap.direct_share = _fp32_main_grads(w1, w2)
    accumulate = heap.grad_gen == gen
    heap.grad_gen = gen
    heap.grads_pending = True
    slots = heap.views()
    push = BalancePush(False, int(heap.push_seq), int(cfg.slots), w2, heap)
    local, rank = w1.shape[0], group.rank()
    # With the plan on the host: a rank whose slots are empty launches no slot wgrad, and one that lends no
    # expert keeps all its tokens in the own wgrad. Without it, every slot and every own expert is launched.
    # A rank with any slot in use launches all of them: the group count is a compile-time constant of the
    # variable-K kernel, so a launch per used-slot count would compile on each rank at a different time.
    plan = heap.plan_summary(gen)
    used = plan is None or plan.slots_used > 0
    dw1_slots, dw2_slots = (slots["dw1_slots"], slots["dw2_slots"]) if used else (None, None)
    if plan is not None and not plan.lends:
        if not heap.direct_share:
            heap.own_share(cfg.max_lend)  # the gathers take the buffers as arguments; no row of them is read
        share = (None, None, handle.num_tokens_per_expert[:local])
        outs = (None, None)
        share_accumulate = False
    elif heap.direct_share:
        share = _direct_share_tables(slots["slot_expert"], handle, local, rank, cfg.max_lend)
        outs = (w1.main_grad, w2.main_grad)
        share_accumulate = True
    else:
        share1, share2, share_row = heap.own_share(cfg.max_lend)
        share = _own_share_tables(
            slots["slot_expert"], handle, share_row, min(cfg.max_lend, local), local, rank
        )
        outs = (share1, share2)
        share_accumulate = accumulate
    return (
        [w1, slots["w1_slots"]],
        [w2, slots["w2_slots"]],
        push,
        (dw1_slots, accumulate, (outs[0], *share, share_accumulate)),
        (dw2_slots, accumulate, (outs[1], *share, share_accumulate)),
    )


def _fp32_main_grads(w1, w2) -> bool:
    """Whether both weights have an fp32 ``main_grad``, where the own share of a lent expert can accumulate
    without a rounding in between."""
    grads = (getattr(w, "main_grad", None) for w in (w1, w2))
    return all(g is not None and g.dtype == torch.float32 and g.is_contiguous() for g in grads)


def _lent_experts(slot_expert, local, rank):
    """Which of this rank's experts sit in some rank's slot, from the plan on the device."""
    experts = slot_expert.reshape(-1).long()
    mine = (experts >= 0) & (experts // local == rank)
    lent = torch.zeros(local, dtype=torch.int32, device=slot_expert.device)
    lent.index_add_(0, experts % local, mine.to(torch.int32))
    return lent > 0


def _direct_share_tables(slot_expert, handle, local, rank, max_lend):
    """The own tokens of a lent expert accumulate into its row of ``main_grad``: variable-K tables over all
    own experts (the pool's absolute row offsets) that count only the lent ones, and the counts the own
    launch keeps (zero for a lent expert)."""
    prefix, counts = handle.num_tokens_per_expert_prefix, handle.num_tokens_per_expert[:local]
    if max_lend == 0:
        return None, None, counts
    lent = _lent_experts(slot_expert, local, rank)
    return prefix[: local + 1], torch.where(lent, counts, 0), torch.where(lent, 0, counts)


def _own_share_tables(slot_expert, handle, share_row, rows, local, rank):
    """Where the own tokens of this rank's lent experts go, from the plan on the device and without a sync.

    The lent experts of this rank, in expert order, take the ``rows`` rows of the share buffers. Returns the
    variable-K tables of those rows (starts with the end entry, token counts) and the counts the own
    experts keep (zero for a lent expert); ``share_row`` gets each lent expert's row, -1 for the others."""
    if rows == 0:
        return None, None, handle.num_tokens_per_expert[:local]
    lent = _lent_experts(slot_expert, local, rank)
    first = torch.sort(lent.to(torch.int8), descending=True, stable=True).indices[:rows]
    valid = lent[first]
    prefix, counts = handle.num_tokens_per_expert_prefix, handle.num_tokens_per_expert
    starts, taken = prefix[first], torch.where(valid, counts[first], 0)
    share_row.fill_(-1)
    share_row.scatter_(
        0, first, torch.where(valid, torch.arange(rows, device=valid.device), -1).to(torch.int32)
    )
    return torch.cat([starts, starts[-1:] + taken[-1:]]), taken, torch.where(lent, 0, counts[:local])


def _backward_gfx1250(
    dy, saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, handle, activation, group, balance
):
    from primus_turbo.pytorch.kernels.fused_mega_moe import (
        fused_mega_moe_gfx1250_impl as gfx1250,
    )

    w1_run, w2_run, push, grad1, grad2 = w1, w2, None, None, None
    if balance is not None:
        w1_run, w2_run, push, grad1, grad2 = _with_balance_backward(group, w1, w2, balance, handle)
    # the first backward of a generation overwrites the slots it launches, once the owners took the last share
    if push is not None and push.heap.device_gather and not grad2[1] and grad2[0] is not None:
        from primus_turbo.triton.moe.balance_grad_kernel import wait_grad_received

        wait_grad_received(push.heap)
    grad_l1, grad_gate, dW2, _, _ = gfx1250.stage2_backward(
        dy, l1_out, dispatch_weights, w2_run, handle, activation, balance=push, slot_grad=grad2
    )
    dx, grad_topk_weights, dW1 = gfx1250.stage1_backward(
        grad_l1, saved_x, w1_run, handle, topk_idx, grad_gate, balance=push, slot_grad=grad1
    )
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
    balance: Optional[List[int]] = None,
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
        balance=balance,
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
    balance: Optional[List[int]] = None,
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
    balance: Optional[List[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused MoE backward (conjugate of forward via Dispatch<->Combine duality).

    Returns (dx, grad_topk_weights, dW1, dW2).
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
        balance,
    )
