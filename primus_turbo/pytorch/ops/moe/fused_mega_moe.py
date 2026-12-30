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

Stage2 also takes a per-expert post norm (``post_norm_weight``, gfx1250 bf16): each routed row becomes
``p * RMSNorm(round((act @ w2^T) * (1 + w)))`` with the routing weight ``p`` applied after the norm (Muse Spark's latent
MoE), instead of inside the activation.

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

On gfx1250 the staged ops also take ``w1`` / ``w2`` as a sequence of up to four weight segments holding
consecutive experts, e.g. this rank's own experts and its replica slots: every GEMM reads them in place,
each segment gets its own gradient, and the wgrad accumulates into the segments' ``main_grad`` only when
every segment's can take it.
"""

from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch.distributed import ProcessGroup

from primus_turbo.flydsl.mega.balance_config import BalanceConfig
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
from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_fp8_weights import (
    weight_generation,
)
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum


def gather_balance_grads(
    group: Optional[ProcessGroup] = None, layers: Optional[Sequence[int]] = None
) -> None:
    """Adds the lent experts' gradient shares to their owners; see ``balance_heap.gather_balance_grads``.
    The balance runs only on gfx1250, so its module loads on first use."""
    from primus_turbo.flydsl.mega.gfx1250.balance_heap import (
        gather_balance_grads as _gather,
    )

    _gather(group, layers)


def pack_balance(balance: Optional[BalanceConfig]) -> Optional[List[int]]:
    """The custom op takes plain ints. ``None`` leaves the forward on its existing path."""
    if balance is None:
        return None
    return [
        int(balance.layer),
        int(balance.slots),
        int(balance.max_lend),
        int(balance.min_rows),
        int(balance.block),
        int(balance.min_gain_permille),
        int(balance.replica_cost),
    ]


__all__ = [
    "BalanceConfig",
    "FusedMegaMoEFunction",
    "GLUActivation",
    "fused_mega_moe",
    "gather_balance_grads",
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
        balance: Optional[List[int]] = None,
        gather: bool = False,
    ) -> torch.Tensor:
        with torch.profiler.record_function("fused_mega_moe_forward"):
            # Validate at the op boundary so failures point here, not deep in FlyDSL.
            assert x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16, (
                f"x must be 2D bf16 CUDA, got {x.shape}/{x.dtype}"
            )
            if balance is not None:
                if not is_gfx1250():
                    raise NotImplementedError("balance: only the gfx1250 forward")
                if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
                    raise ValueError("balance: w1 and w2 must each be one tensor")
                if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
                    raise NotImplementedError("balance: MXFP8 and FP8 land later")
            assert isinstance(w1, torch.Tensor) and isinstance(w2, torch.Tensor), (
                "fused_mega_moe takes one tensor per weight; weight segments go through the staged ops"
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
            y, l1_out, dispatch_weights, handle, route = fused_mega_moe_forward_impl(
                x,
                w1,
                w2,
                group,
                topk_idx,
                topk_weights,
                "nt",
                BackendType.FLYDSL.value,
                activation,
                balance,
            )

            # stash everything backward needs
            if any(ctx.needs_input_grad):
                ctx.group = group
                ctx.activation = activation
                ctx.num_tokens = num_tokens
                ctx.num_topk = num_topk
                ctx.balance = balance
                ctx.gather = gather and balance is not None
                ctx.weight_generation = weight_generation()
                ctx.save_for_backward(
                    x,
                    l1_out,
                    dispatch_weights,
                    w1,
                    w2,
                    route,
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
                return (None,) * 9
            saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, *handle = ctx.saved_tensors
            handle = DispatchHandle(*handle)
            if ctx.balance is not None and ctx.weight_generation != weight_generation():
                raise RuntimeError(
                    f"balance: the forward ran in weight generation {ctx.weight_generation} but the backward "
                    f"in {weight_generation()}; the lent weights in the helper slots are stale"
                )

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
                ctx.balance,
            )
            if ctx.gather:
                # the step's last micro-batch: its wgrad is on this stream, so the owners' gradients are
                # complete before the autograd engine hands dW to the optimizer's hooks
                gather_balance_grads(ctx.group, (ctx.balance[0],))

            # grads for (x, topk_idx, topk_weights, w1, w2, group, activation, balance, gather)
            return (
                dx,
                None,
                grad_topk_weights,
                dW1,
                dW2,
                None,
                None,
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
    balance: Optional[BalanceConfig] = None,
    gather: bool = False,
) -> torch.Tensor:
    """One fully fused mega MoE forward; the symmetric buffer is fetched (and cached) internally.

    ``activation`` is the gated activation between the two GEMMs; ``None`` is SiLU-SwiGLU.
    ``balance`` None is the existing forward. This op has no bias argument; a biased or quantized
    forward does not take ``balance``. ``gather`` marks the step's last micro-batch: its backward then
    gathers this layer's gradient slots to the owners, before it returns dW (``gather_balance_grads`` does
    the same for callers that cannot mark the micro-batch).
    """
    return FusedMegaMoEFunction.apply(
        x, topk_idx, topk_weights, w1, w2, group, activation, pack_balance(balance), gather
    )


def _wgrad_accum_ok(
    w: torch.Tensor, pattern: Optional[str], needs_grad: bool, supported=None, allow_fp32=False
) -> bool:
    """Whether this op's wgrad can accumulate straight into ``w.main_grad``. ``supported(w)``: whether
    the wgrad kernel can (default: the bf16 gfx1250 variable-K's check)."""
    if pattern is None or not needs_grad or not is_gfx1250():
        return False
    main_grad = getattr(w, "main_grad", None)
    if not (
        isinstance(main_grad, torch.Tensor)
        and w.dtype == torch.bfloat16
        and main_grad.shape == w.shape
        and main_grad.device == w.device
        and main_grad.is_contiguous()
    ):
        return False
    if main_grad.dtype == torch.float32 and allow_fp32:
        if supported is not None:  # the caller's wgrad kernel (e.g. the MX variable-K, fp32 out too)
            return supported(w)
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_variable_k_supported,
        )

        return grouped_gemm_bf16_variable_k_supported(w.shape[1], w.shape[2])
    if main_grad.dtype != torch.bfloat16:
        return False
    if supported is None:
        from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl import (
            wgrad_accum_supported as supported,
        )

    return supported(w)


def _wgrad_accum_target(segs, pattern: Optional[str], needs_grad, supported=None, allow_fp32=False):
    """The ``main_grad`` this op's wgrad accumulates into: one tensor, or one per weight segment, or None
    (ordinary gradients) unless every segment can take it.

    Checked BEFORE ``_setup_fused_grad_accum``, which marks the weight as already accumulated as a
    side effect: marking a weight whose gradient then takes the ordinary path would drop it.
    """
    if not all(
        _wgrad_accum_ok(w, pattern, n, supported, allow_fp32 and len(segs) == 1)
        for w, n in zip(segs, needs_grad)
    ):
        return None
    main_grads = [_setup_fused_grad_accum(w, pattern)[1] for w in segs]
    return main_grads[0] if len(segs) == 1 else main_grads


def _fused_wgrad(dW, main_grad, segs):
    """The gradients autograd gets for the weight segments: dW (one tensor, or one per segment), or
    with ``main_grad`` dummies after dW went in."""
    if main_grad is None:
        return [dW.to(segs[0].dtype)] if len(segs) == 1 else list(dW)
    assert dW is None, "a stage given main_grad writes dW into it and returns none"
    return [_get_dummy_wgrad(list(w.shape), w.dtype) for w in segs]


def _weight_segments(w: Union[torch.Tensor, Sequence[torch.Tensor]], name: str):
    """``w`` as its list of segments; each a 3D CUDA tensor."""
    segs = [w] if isinstance(w, torch.Tensor) else list(w)
    assert segs and all(s.is_cuda and s.dim() == 3 for s in segs), f"{name} must be 3D CUDA tensors"
    return segs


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
        wgrad_accum_fp32: bool = False,
        prologue=None,
        *w1_rest: torch.Tensor,
    ):
        with torch.profiler.record_function("fused_mega_moe_stage1_forward"):
            assert x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16, (
                f"x must be 2D bf16 CUDA, got {tuple(x.shape)}/{x.dtype}"
            )
            segs = _weight_segments([w1, *w1_rest], "w1")
            w = segs if w1_rest else w1
            topk_idx = topk_idx.to(torch.int64)

            l1_out, dispatch_weights, handle = fused_mega_moe_stage1_forward_impl(
                x, w, group, topk_idx, topk_weights, prologue=prologue
            )

            ctx.set_materialize_grads(False)
            if any(ctx.needs_input_grad):
                ctx.group = group
                ctx.handle = handle
                ctx.num_tokens = x.shape[0]
                ctx.num_topk = topk_idx.shape[-1]
                ctx.topk_idx = topk_idx
                needs = (ctx.needs_input_grad[3], *ctx.needs_input_grad[8:])
                ctx.w1_main_grad = _wgrad_accum_target(
                    segs, fuse_wgrad_accum_pattern, needs, allow_fp32=wgrad_accum_fp32
                )
                ctx.save_for_backward(x, *segs)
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
            x, *segs = ctx.saved_tensors
            w1 = segs[0] if len(segs) == 1 else segs
            if len(segs) == 1 and ctx.w1_main_grad is not None and ctx.w1_main_grad.dtype == torch.float32:
                from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl import (
                    stage1_backward_fp32_accum,
                )

                dx, grad_topk_weights = stage1_backward_fp32_accum(
                    grad_l1, x, w1, ctx.handle, ctx.topk_idx, grad_dispatch_weights, ctx.w1_main_grad
                )
                dW1 = None
            else:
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
                )
            # grads for (x, topk_idx, topk_weights, w1, group, fuse_wgrad_accum_pattern, wgrad_accum_fp32, prologue, *w1_rest)
            grad_w1, *grad_w1_rest = _fused_wgrad(dW1, ctx.w1_main_grad, segs)
            return dx, None, grad_topk_weights, grad_w1, None, None, None, None, *grad_w1_rest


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
        num_w2_rest: int,
        *w2_rest_and_handle,
    ) -> torch.Tensor:
        with torch.profiler.record_function("fused_mega_moe_stage2_forward"):
            segs = _weight_segments([w2, *w2_rest_and_handle[:num_w2_rest]], "w2")
            w = segs if num_w2_rest else w2
            topk_idx = topk_idx.to(torch.int64)
            handle = DispatchHandle(*w2_rest_and_handle[num_w2_rest:])

            y = fused_mega_moe_stage2_forward_impl(
                l1_out, w, handle, topk_idx, dispatch_weights, activation, fc1_bias, fc2_bias
            )

            ctx.set_materialize_grads(False)
            if any(ctx.needs_input_grad):
                ctx.group = group
                ctx.activation = activation
                ctx.handle = handle
                needs = (ctx.needs_input_grad[4], *ctx.needs_input_grad[11 : 11 + num_w2_rest])
                ctx.w2_main_grad = _wgrad_accum_target(segs, fuse_wgrad_accum_pattern, needs)
                # dispatch_weights scales the SwiGLU output in forward and is its SwiGLU^T scale in backward
                ctx.save_for_backward(l1_out, dispatch_weights, fc1_bias, fc2_bias, *segs)
            return y

    @staticmethod
    @torch.no_grad()
    def backward(ctx, grad_y: Optional[torch.Tensor]):
        """grad l1_out (via L2 dgrad + SwiGLU^T) + dW2; grad_gate rides the dispatch_weights slot."""
        with torch.profiler.record_function("fused_mega_moe_stage2_backward"):
            if grad_y is None:
                return (None,) * len(ctx.needs_input_grad)
            handle = ctx.handle
            l1_out, dispatch_weights, fc1_bias, fc2_bias, *segs = ctx.saved_tensors

            grad_l1, grad_gate, dW2, d_fc1_bias, d_fc2_bias = fused_mega_moe_stage2_backward_impl(
                grad_y,
                l1_out,
                dispatch_weights,
                segs[0] if len(segs) == 1 else segs,
                handle,
                ctx.group,
                ctx.activation,
                fc1_bias,
                fc2_bias,
                dw2_out=ctx.w2_main_grad,
            )

            # grads for (l1_out, dispatch_weights, topk_idx, topk_weights, w2, fc1_bias, fc2_bias, group,
            # activation, fuse_wgrad_accum_pattern, num_w2_rest, *w2_rest, *handle). The dispatch_weights
            # slot carries grad_gate back to stage1.backward.
            grad_w2, *grad_w2_rest = _fused_wgrad(dW2, ctx.w2_main_grad, segs)
            return (
                grad_l1,
                grad_gate,
                None,
                None,
                grad_w2,
                d_fc1_bias,
                d_fc2_bias,
                None,
                None,
                None,
                None,
                *grad_w2_rest,
                *((None,) * len(handle)),
            )


class _FusedMegaMoEStage2PostNormFunction(torch.autograd.Function):
    """Stage2 with a per-expert post norm (gfx1250 bf16): activation + grouped GEMM2 + norm with the routing
    weight + combine (owns w2 and the norm weight). Output is the MoE result y."""

    @staticmethod
    def forward(
        ctx,
        l1_out: torch.Tensor,
        dispatch_weights: torch.Tensor,
        topk_idx: torch.Tensor,
        w2: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        group: ProcessGroup,
        activation: Optional[GLUActivation],
        fuse_wgrad_accum_pattern: Optional[str],
        wgrad_accum_fp32: bool,
        overlap: bool,
        *handle,
    ) -> torch.Tensor:
        from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl import (
            stage2_post_norm_forward,
        )

        with torch.profiler.record_function("fused_mega_moe_stage2_post_norm_forward"):
            assert is_gfx1250(), "the post-norm Mega MoE stage2 runs on gfx1250 only"
            assert w2.is_cuda and w2.dim() == 3 and w2.dtype == torch.bfloat16, (
                "w2 must be a 3D bf16 CUDA tensor"
            )
            assert norm_weight.shape == (w2.shape[1],), f"norm_weight must be [{w2.shape[1]}]"
            handle = DispatchHandle(*handle)
            y, act, l2, rstd = stage2_post_norm_forward(
                l1_out,
                w2,
                handle,
                topk_idx.to(torch.int64),
                dispatch_weights,
                norm_weight,
                eps,
                activation,
                overlap=overlap,
            )
            ctx.set_materialize_grads(False)
            if any(ctx.needs_input_grad):
                ctx.activation = activation
                ctx.handle = handle
                ctx.overlap = overlap
                ctx.w2_main_grad = _wgrad_accum_target(
                    [w2], fuse_wgrad_accum_pattern, [ctx.needs_input_grad[3]], allow_fp32=wgrad_accum_fp32
                )
                ctx.save_for_backward(l1_out, act, l2, rstd, dispatch_weights, norm_weight, w2)
            return y

    @staticmethod
    @torch.no_grad()
    def backward(ctx, grad_y: Optional[torch.Tensor]):
        """grad l1_out + dW2 + d norm_weight; grad_gate (the norm's routing-weight gradient) rides the
        dispatch_weights slot to stage1.backward."""
        from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl import (
            stage2_post_norm_backward,
        )

        with torch.profiler.record_function("fused_mega_moe_stage2_post_norm_backward"):
            if grad_y is None:
                return (None,) * len(ctx.needs_input_grad)
            l1_out, act, l2, rstd, dispatch_weights, norm_weight, w2 = ctx.saved_tensors
            grad_l1, grad_gate, dW2, d_norm_weight = stage2_post_norm_backward(
                grad_y,
                l1_out,
                act,
                l2,
                rstd,
                dispatch_weights,
                norm_weight,
                w2,
                ctx.handle,
                ctx.activation,
                need_norm_weight_grad=ctx.needs_input_grad[4],
                dw2_out=ctx.w2_main_grad,
                overlap=ctx.overlap,
            )
            # grads for (l1_out, dispatch_weights, topk_idx, w2, norm_weight, eps, group, activation,
            # fuse_wgrad_accum_pattern, wgrad_accum_fp32, overlap, *handle)
            return (
                grad_l1,
                grad_gate,
                None,
                _fused_wgrad(dW2, ctx.w2_main_grad, [w2])[0],
                d_norm_weight,
                None,
                None,
                None,
                None,
                None,
                None,
                *((None,) * len(ctx.handle)),
            )


def fused_mega_moe_dispatch_prologue(
    num_tokens: int,
    hidden: int,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    group: ProcessGroup,
):
    """Launch the dispatch prologue of :func:`fused_mega_moe_stage1` ahead of it (gfx1250, bf16): it needs the
    routing and the shapes of stage1's ``x`` ([num_tokens, hidden]), not ``x``. Its host step (the wait for the
    pool row count) then waits for the prologue only, not for the work queued between the two calls (e.g. the
    projection and norm that make ``x``), which keeps running. Pass the result as stage1's ``prologue``; nothing
    else may run a Mega MoE op on the group in between. The outputs are the same as without it."""
    if not is_gfx1250():
        raise NotImplementedError("fused_mega_moe_dispatch_prologue needs gfx1250")
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
        launch_run_dispatch_prologue,
    )

    with torch.no_grad():
        return launch_run_dispatch_prologue(
            num_tokens, hidden, w1, group, topk_idx.to(torch.int64), topk_weights
        )


def fused_mega_moe_stage1(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: Union[torch.Tensor, Sequence[torch.Tensor]],
    group: ProcessGroup,
    fuse_wgrad_accum_pattern: Optional[str] = None,
    wgrad_accum_fp32: bool = False,
    prologue=None,
):
    """Stage1 gate-up. Returns ``(l1_out, dispatch_weights, handle)`` to feed stage2.

    ``dispatch_weights`` and ``handle`` are opaque forward state; pass them straight into
    :func:`fused_mega_moe_stage2`. ``fuse_wgrad_accum_pattern="megatron"`` accumulates dW1 into
    ``w1.main_grad`` (see the module docstring): a bf16 one, or with ``wgrad_accum_fp32`` also an fp32 one
    (gfx1250, through the generic variable-K grouped GEMM). ``prologue``: the
    :func:`fused_mega_moe_dispatch_prologue` of the same ``topk_idx`` / ``topk_weights``, launched ahead.
    On gfx1250, w1 may also hold consecutive weight segments (bf16 accumulation only).
    """
    segs = _weight_segments(w1, "w1")
    l1_out, dispatch_weights, *handle = FusedMegaMoEStage1Function.apply(
        x,
        topk_idx,
        topk_weights,
        segs[0],
        group,
        fuse_wgrad_accum_pattern,
        wgrad_accum_fp32,
        prologue,
        *segs[1:],
    )
    return l1_out, dispatch_weights, DispatchHandle(*handle)


def fused_mega_moe_stage2(
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w2: Union[torch.Tensor, Sequence[torch.Tensor]],
    group: ProcessGroup,
    activation: Optional[GLUActivation] = None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    fuse_wgrad_accum_pattern: Optional[str] = None,
    post_norm_weight: Optional[torch.Tensor] = None,
    post_norm_eps: float = 1e-5,
    wgrad_accum_fp32: bool = False,
    post_norm_overlap: bool = True,
) -> torch.Tensor:
    """Stage2 gate-down. Consumes stage1's ``(l1_out, dispatch_weights, handle)``; returns y.

    Stage2 owns the gated activation, so ``activation`` (``None`` = SiLU-SwiGLU) is given here only.
    The optional expert biases follow Megatron's TEGroupedMLP: ``fc1_bias`` [E_local, 2I] is added to
    the fc1 output before the activation (and its clamp), ``fc2_bias`` [E_local, H] to each expert's
    fc2 output scaled by the routing weight, i.e. ``y = sum_k p_k (act_k @ w2^T + fc2_bias)``.
    ``fuse_wgrad_accum_pattern="megatron"`` accumulates dW2 into ``w2.main_grad`` (see the module
    docstring).

    ``post_norm_weight`` [H] (gfx1250, bf16, no biases): a per-expert post norm with the routing weight applied after
    it, ``y = sum_k round(n_k * p_k)`` with ``n = round(RMSNorm(round((act @ w2^T) * (1 + post_norm_weight)),
    post_norm_eps))`` and ``act`` unweighted; the norm weight gets its gradient. ``wgrad_accum_fp32`` (post norm
    only, as for :func:`fused_mega_moe_stage1`) lets dW2 accumulate into an fp32 ``main_grad`` too.
    ``post_norm_overlap`` (default) hides the communication behind the L2 GEMMs as the standard stage2 does: the
    forward's combine shares the L2 GEMM's launch, and on a balanced pool the backward's dy dispatch shares the
    dgrad's, with the norm's backward in the dgrad tiles. ``False`` runs each step on its own (the standalone
    grouped GEMM, then the combine; the dispatch, the norm's backward, then the dgrad).
    """
    segs = _weight_segments(w2, "w2")
    if post_norm_weight is not None:
        if len(segs) != 1:
            raise ValueError("post norm requires one weight tensor")
        w2 = segs[0]
        if fc1_bias is not None or fc2_bias is not None:
            raise ValueError("fused_mega_moe_stage2: post_norm_weight takes no expert biases")
        return _FusedMegaMoEStage2PostNormFunction.apply(
            l1_out,
            dispatch_weights,
            topk_idx,
            w2,
            post_norm_weight,
            post_norm_eps,
            group,
            activation,
            fuse_wgrad_accum_pattern,
            wgrad_accum_fp32,
            post_norm_overlap,
            *handle,
        )
    if wgrad_accum_fp32:
        raise ValueError("fused_mega_moe_stage2: wgrad_accum_fp32 needs post_norm_weight")
    # the biases are [E_local, ...]: the activation would read fc1_bias for the slots' experts too
    assert len(segs) == 1 or (fc1_bias is None and fc2_bias is None), "weight segments take no expert bias"
    # topk_weights stays for API compatibility; stage2 gets the routing weights through dispatch_weights
    return FusedMegaMoEStage2Function.apply(
        l1_out,
        dispatch_weights,
        topk_idx,
        topk_weights,
        segs[0],
        fc1_bias,
        fc2_bias,
        group,
        activation,
        fuse_wgrad_accum_pattern,
        len(segs) - 1,
        *segs[1:],
        *handle,
    )
