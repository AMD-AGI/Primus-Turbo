###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mega MoE forward/backward autograd ops over a single symmetric buffer.

Two entry points share the same kernel sequence (all FlyDSL composition lives in
``primus_turbo.pytorch.kernels.fused_mega_moe``; this module holds only autograd):

  * ``fused_mega_moe`` -- one fully fused op (dispatch+GEMM1+SwiGLU+GEMM2+combine).
  * ``fused_mega_moe_stage1`` / ``fused_mega_moe_stage2`` -- the same math split
    into two autograd edges so the module tree can mirror Megatron's native
    ``experts.linear_fc1`` (owns w1) / ``experts.linear_fc2`` (owns w2), which
    restores the DDP comm/compute overlap granularity. Boundary is at ``l1_out``
    (pre-SwiGLU). State is threaded via the ops' args/returns -- no shared
    context object: stage1 returns ``(l1_out, dispatch_weights, handle)``; ``grad_gate``
    (stage2's SwiGLU^T -> stage1's combine) rides back on the gradient slot of
    ``dispatch_weights`` (a differentiable stage1 output / stage2 input), so stage2.backward
    returns it as d/d(dispatch_weights) and autograd delivers it to stage1.backward.

The gated activation defaults to SiLU-SwiGLU; pass a :class:`GLUActivation` (e.g.
``GLUActivation.swigluoai()``) to the op that owns it -- ``fused_mega_moe`` or stage2.

Each forward reads the rows dispatched to this rank back once (a D2H) and sizes every per-layer
tensor to them, so neither entry point is CUDA-graph capturable.

On gfx1250 the combine buffer is addressed with 32-bit offsets: ``align(tokens, 128) x topk x hidden``
must stay below 2**31 (37,376 tokens per rank for DeepSeek-V3's top-8 and hidden 7168), else ValueError.

The staged ops take ``fuse_wgrad_accum_pattern`` (``"megatron"`` or None), the same switch as the
grouped GEMM ops: on gfx1250 the wgrad then adds dW straight into the weight's bf16 ``main_grad``
(one rounding, no dW buffer, no separate add) and the op returns a dummy gradient, with
``grad_added_to_main_grad`` set so Megatron's DDP hook skips its own add. Weights the kernel cannot
serve keep the ordinary gradient.

That is Megatron DDP's contract: ``main_grad`` is a persistent buffer, and ``grad_added_to_main_grad``
is cleared once per step (``zero_grad_buffer``), so setting it in forward holds until the grad hook.
Megatron-FSDP clears the flag before every backward and may overwrite or swap ``main_grad``, so under
FSDP the pattern must stay None: its hook would add the dummy gradient into ``main_grad``.
"""

from typing import Optional, Tuple

import torch
from torch.distributed import ProcessGroup

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.mega.bf16.dispatch_prologue_kernel import DispatchHandle
from primus_turbo.flydsl.utils.glu_activation import GLUActivation
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.fused_mega_moe import (
    fused_mega_moe_backward_impl,
    fused_mega_moe_forward_impl,
    fused_mega_moe_stage1_backward_impl,
    fused_mega_moe_stage1_forward_impl,
    fused_mega_moe_stage2_backward_impl,
    fused_mega_moe_stage2_forward_impl,
)
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum

__all__ = [
    "FusedMegaMoEFunction",
    "GLUActivation",
    "fused_mega_moe",
    "fused_mega_moe_stage1",
    "fused_mega_moe_stage2",
]


class FusedMegaMoEFunction(torch.autograd.Function):
    """Wraps the fused mega MoE forward so its output joins the autograd graph."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        group: ProcessGroup,
        activation: Optional[GLUActivation],
    ) -> torch.Tensor:
        with torch.profiler.record_function("fused_mega_moe_forward"):
            # Validate at the op boundary so failures point here, not deep in FlyDSL.
            assert x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16, (
                f"x must be 2D bf16 CUDA, got {x.shape}/{x.dtype}"
            )
            assert w1.is_cuda and w2.is_cuda, "w1/w2 must be CUDA tensors"
            assert x.device == w1.device == w2.device == topk_idx.device == topk_weights.device, (
                "all inputs must share one device"
            )
            assert topk_idx.shape[0] == topk_weights.shape[0] == x.shape[0], (
                f"token count mismatch: x={x.shape[0]} idx={topk_idx.shape[0]} w={topk_weights.shape[0]}"
            )
            assert topk_idx.shape[-1] == topk_weights.shape[-1], (
                f"num_topk mismatch: idx={topk_idx.shape[-1]} w={topk_weights.shape[-1]}"
            )

            num_tokens = x.shape[0]
            num_topk = topk_idx.shape[-1]
            # int64 end-to-end (combine reads topk i64)
            topk_idx = topk_idx.to(torch.int64)

            ctx.set_materialize_grads(False)

            # fused MoE forward: dispatch grouped L1 GEMM (NT) + SwiGLU + grouped L2 GEMM combine (NT)
            y, l1_out, dispatch_weights, handle, dispatched_x, kept_act = fused_mega_moe_forward_impl(
                x,
                w1,
                w2,
                group,
                topk_idx,
                topk_weights,
                "nt",
                BackendType.FLYDSL.value,
                activation,
                save_dispatched_x=any(ctx.needs_input_grad) and _KEEP_DISPATCHED_X,
                save_act=any(ctx.needs_input_grad) and _KEEP_SWIGLU_ACT,
            )

            # stash everything backward needs
            if any(ctx.needs_input_grad):
                ctx.group = group
                ctx.activation = activation
                ctx.num_tokens = num_tokens
                ctx.num_topk = num_topk
                ctx.save_for_backward(
                    x,
                    l1_out,
                    dispatch_weights,
                    w1,
                    w2,
                    topk_idx,
                    dispatched_x,
                    kept_act,
                    *handle,
                )
            return y

    @staticmethod
    @torch.no_grad()
    def backward(ctx, grad_y: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        """Conjugate of forward via Dispatch<->Combine duality; grads for x / w1 / w2 / topk_w."""
        with torch.profiler.record_function("fused_mega_moe_backward"):
            # grad_y is None when the output got no grad
            if grad_y is None:
                return (None,) * 7
            (saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, dispatched_x, kept_act, *handle) = (
                ctx.saved_tensors
            )
            handle = DispatchHandle(*handle)

            # fused MoE backward: L2 dgrad (nn) + SwiGLU^T + dW2 + L1 dgrad combine (nn) + dW1 (tn)
            dx, grad_topk_weights, dW1, dW2 = fused_mega_moe_backward_impl(
                grad_y,
                saved_x,
                l1_out,
                dispatch_weights,
                w1,
                w2,
                topk_idx,
                handle,
                ctx.group,
                ctx.num_tokens,
                ctx.num_topk,
                BackendType.FLYDSL.value,
                ctx.activation,
                dispatched_x=dispatched_x,
                kept_act=kept_act,
            )

            # grads for (x, topk_idx, topk_weights, w1, w2, group, activation)
            return (
                dx,
                None,
                grad_topk_weights,
                dW1,
                dW2,
                None,
                None,
            )


def fused_mega_moe(
    group: ProcessGroup,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    activation: Optional[GLUActivation] = None,
) -> torch.Tensor:
    """One fully fused mega MoE forward; the symmetric buffer is fetched (and cached) internally.

    ``activation`` is the gated activation between the two GEMMs; ``None`` is SiLU-SwiGLU.
    """
    return FusedMegaMoEFunction.apply(x, topk_idx, topk_weights, w1, w2, group, activation)


def _wgrad_accum_target(
    w: torch.Tensor, pattern: Optional[str], needs_grad: bool, supported=None
) -> Optional[torch.Tensor]:
    """``w.main_grad`` when this op's wgrad can accumulate into it, else None (ordinary gradient).
    ``supported(w)``: whether the wgrad kernel can (default: the bf16 gfx1250 variable-K's check).

    Checked BEFORE ``_setup_fused_grad_accum``, which marks the weight as already accumulated as a
    side effect: marking a weight whose gradient then takes the ordinary path would drop it.
    """
    if pattern is None or not needs_grad or not is_gfx1250():
        return None
    main_grad = getattr(w, "main_grad", None)
    if not (
        isinstance(main_grad, torch.Tensor)
        and main_grad.dtype == w.dtype == torch.bfloat16
        and main_grad.shape == w.shape
        and main_grad.device == w.device
        and main_grad.is_contiguous()
    ):
        return None
    if supported is None:
        from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl import (
            wgrad_accum_supported as supported,
        )

    if not supported(w):
        return None
    _, main_grad = _setup_fused_grad_accum(w, pattern)
    return main_grad


def _fused_wgrad(dW: Optional[torch.Tensor], main_grad: Optional[torch.Tensor], w: torch.Tensor):
    """The gradient autograd gets for ``w``: dW itself, or with ``main_grad`` a dummy after dW went in."""
    if main_grad is None:
        return dW.to(w.dtype)
    assert dW is None, "a stage given main_grad writes dW into it and returns none"
    return _get_dummy_wgrad(list(w.shape), w.dtype)


# The backward's dW1 needs the x rows this rank received. Keeping the forward's copy of them costs
# received tokens x hidden BF16 per live forward; dispatching x again costs a cross-rank push.
_KEEP_DISPATCHED_X = envs.PT_MEGA_BF16_KEEP_DISPATCHED_X
# The backward's dW2 needs the weighted SwiGLU output. Keeping the forward's costs pool rows x
# intermediate BF16 per live forward; rebuilding it keeps dW2 behind SwiGLU^T, in a kernel of its own.
_KEEP_SWIGLU_ACT = envs.PT_MEGA_BF16_KEEP_SWIGLU_ACT


class FusedMegaMoEStage1Function(torch.autograd.Function):
    """Stage1 gate-up: dispatch + grouped GEMM1 (owns w1). Output is pre-SwiGLU l1_out."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        group: ProcessGroup,
        fuse_wgrad_accum_pattern: Optional[str],
    ):
        with torch.profiler.record_function("fused_mega_moe_stage1_forward"):
            assert x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16, (
                f"x must be 2D bf16 CUDA, got {tuple(x.shape)}/{x.dtype}"
            )
            assert w1.is_cuda and w1.dim() == 3, "w1 must be a 3D CUDA tensor"
            topk_idx = topk_idx.to(torch.int64)

            save_dispatched_x = any(ctx.needs_input_grad) and _KEEP_DISPATCHED_X
            l1_out, dispatch_weights, handle, *dispatched_x = fused_mega_moe_stage1_forward_impl(
                x, w1, group, topk_idx, topk_weights, save_dispatched_x=save_dispatched_x
            )

            ctx.set_materialize_grads(False)
            if any(ctx.needs_input_grad):
                ctx.dispatched_x = dispatched_x[0] if dispatched_x else None
                ctx.group = group
                ctx.handle = handle
                ctx.num_tokens = x.shape[0]
                ctx.num_topk = topk_idx.shape[-1]
                ctx.topk_idx = topk_idx
                ctx.w1_main_grad = _wgrad_accum_target(w1, fuse_wgrad_accum_pattern, ctx.needs_input_grad[3])
                ctx.save_for_backward(x, w1)
            # handle tensors are non-differentiable index/table tensors
            ctx.mark_non_differentiable(*handle)
            return (l1_out, dispatch_weights, *handle)

    @staticmethod
    @torch.no_grad()
    def backward(
        ctx, grad_l1: Optional[torch.Tensor], grad_dispatch_weights: Optional[torch.Tensor], *grad_handle
    ):
        """dx / grad_topk_weights + dW1. ``grad_dispatch_weights`` couriers ``grad_gate`` from stage2."""
        with torch.profiler.record_function("fused_mega_moe_stage1_backward"):
            if grad_l1 is None:
                return (None,) * len(ctx.needs_input_grad)
            x, w1 = ctx.saved_tensors
            dx, grad_topk_weights, dW1 = fused_mega_moe_stage1_backward_impl(
                grad_l1,
                x,
                w1,
                ctx.handle,
                ctx.group,
                ctx.topk_idx,
                grad_dispatch_weights,  # courier: grad w.r.t. dispatch_weights slot == grad_gate
                ctx.num_tokens,
                ctx.num_topk,
                dw1_out=ctx.w1_main_grad,
                dispatched_x=ctx.dispatched_x,
            )
            # grads for (x, topk_idx, topk_weights, w1, group, fuse_wgrad_accum_pattern)
            return dx, None, grad_topk_weights, _fused_wgrad(dW1, ctx.w1_main_grad, w1), None, None


class FusedMegaMoEStage2Function(torch.autograd.Function):
    """Stage2 gate-down: SwiGLU + grouped GEMM2 + combine (owns w2). Output is the MoE result y.

    Stage2 also applies both expert biases (fc1's sits in front of the activation it owns)."""

    @staticmethod
    def forward(
        ctx,
        l1_out: torch.Tensor,
        dispatch_weights: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        w2: torch.Tensor,
        fc1_bias: Optional[torch.Tensor],
        fc2_bias: Optional[torch.Tensor],
        group: ProcessGroup,
        activation: Optional[GLUActivation],
        fuse_wgrad_accum_pattern: Optional[str],
        *handle,
    ) -> torch.Tensor:
        with torch.profiler.record_function("fused_mega_moe_stage2_forward"):
            assert w2.is_cuda and w2.dim() == 3, "w2 must be a 3D CUDA tensor"
            topk_idx = topk_idx.to(torch.int64)
            handle = DispatchHandle(*handle)

            y = fused_mega_moe_stage2_forward_impl(
                l1_out, w2, handle, topk_idx, dispatch_weights, activation, fc1_bias, fc2_bias
            )

            ctx.set_materialize_grads(False)
            if any(ctx.needs_input_grad):
                ctx.group = group
                ctx.activation = activation
                ctx.handle = handle
                ctx.w2_main_grad = _wgrad_accum_target(w2, fuse_wgrad_accum_pattern, ctx.needs_input_grad[4])
                # dispatch_weights scales the SwiGLU output in forward and is its SwiGLU^T scale in backward
                ctx.save_for_backward(l1_out, dispatch_weights, w2, fc1_bias, fc2_bias)
            return y

    @staticmethod
    @torch.no_grad()
    def backward(ctx, grad_y: Optional[torch.Tensor]):
        """grad l1_out (via L2 dgrad + SwiGLU^T) + dW2; grad_gate rides the dispatch_weights slot."""
        with torch.profiler.record_function("fused_mega_moe_stage2_backward"):
            if grad_y is None:
                return (None,) * len(ctx.needs_input_grad)
            handle = ctx.handle
            l1_out, dispatch_weights, w2, fc1_bias, fc2_bias = ctx.saved_tensors

            grad_l1, grad_gate, dW2, d_fc1_bias, d_fc2_bias = fused_mega_moe_stage2_backward_impl(
                grad_y,
                l1_out,
                dispatch_weights,
                w2,
                handle,
                ctx.group,
                ctx.activation,
                fc1_bias,
                fc2_bias,
                dw2_out=ctx.w2_main_grad,
            )

            # grads for (l1_out, dispatch_weights, topk_idx, topk_weights, w2, fc1_bias, fc2_bias, group,
            # activation, fuse_wgrad_accum_pattern, *handle). The dispatch_weights slot carries grad_gate
            # back to stage1.backward.
            return (
                grad_l1,
                grad_gate,
                None,
                None,
                _fused_wgrad(dW2, ctx.w2_main_grad, w2),
                d_fc1_bias,
                d_fc2_bias,
                None,
                None,
                None,
                *((None,) * len(handle)),
            )


def fused_mega_moe_stage1(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    group: ProcessGroup,
    fuse_wgrad_accum_pattern: Optional[str] = None,
):
    """Stage1 gate-up. Returns ``(l1_out, dispatch_weights, handle)`` to feed stage2.

    ``dispatch_weights`` and ``handle`` are opaque forward state; pass them straight into
    :func:`fused_mega_moe_stage2`. ``fuse_wgrad_accum_pattern="megatron"`` accumulates dW1 into
    ``w1.main_grad`` (see the module docstring).
    """
    l1_out, dispatch_weights, *handle = FusedMegaMoEStage1Function.apply(
        x, topk_idx, topk_weights, w1, group, fuse_wgrad_accum_pattern
    )
    return l1_out, dispatch_weights, DispatchHandle(*handle)


def fused_mega_moe_stage2(
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w2: torch.Tensor,
    group: ProcessGroup,
    activation: Optional[GLUActivation] = None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    fuse_wgrad_accum_pattern: Optional[str] = None,
) -> torch.Tensor:
    """Stage2 gate-down. Consumes stage1's ``(l1_out, dispatch_weights, handle)``; returns y.

    Stage2 owns the gated activation, so ``activation`` (``None`` = SiLU-SwiGLU) is given here only.
    The optional expert biases follow Megatron's TEGroupedMLP: ``fc1_bias`` [E_local, 2I] is added to
    the fc1 output before the activation (and its clamp), ``fc2_bias`` [E_local, H] to each expert's
    fc2 output scaled by the routing weight, i.e. ``y = sum_k p_k (act_k @ w2^T + fc2_bias)``.
    ``fuse_wgrad_accum_pattern="megatron"`` accumulates dW2 into ``w2.main_grad`` (see the module
    docstring).
    """
    # topk_weights stays for API compatibility; stage2 gets the routing weights through dispatch_weights
    return FusedMegaMoEStage2Function.apply(
        l1_out,
        dispatch_weights,
        topk_idx,
        topk_weights,
        w2,
        fc1_bias,
        fc2_bias,
        group,
        activation,
        fuse_wgrad_accum_pattern,
        *handle,
    )
