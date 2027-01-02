###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A linear whose last output columns are an activation it leaves pending, ``linear_act_fp6``, with autograd.

``linear_act_fp6`` is ``linear(x, weight, bias)`` split into ``(head, act)``: ``head`` is the first ``N - act_features`` output
columns, a plain tensor for whatever sits between this linear and the next (attention, in a transformer single block), and
``act`` is the last ``act_features`` columns as a :class:`PendingActivation`, the pre-activation with the activation
(``gelu_tanh``) not applied. ``mlp_proj_fp6`` takes it as its ``x`` and applies the activation inside its input pack, over
``cat([o, act])``, so the activation is never written as a bf16 tensor, and in backward the gradient it returns for the
activation reaches this op, whose gradient pack applies the activation's derivative. One GEMM over all ``N`` replaces the separate
linears that produce the head and the pre-activation (one input pack, one GEMM; one gradient pack, one dgrad over the whole width).

``weight`` is ONE ``[N, K]`` weight, in every recipe and every form: a bf16 ``[N, K]`` tensor (a ``torch.nn.Linear`` weight, or a
gathered copy of one), or a pre-quantized weight (``MXFP6PrequantizedWeight`` under A6W6, ``MXFP6A6W4PrequantizedWeight`` under
A6W4: the packs a framework gathered instead of the bf16 weight). A framework that keeps a block's QKV rows and its MLP's input
rows as separate parameters holds them as one ``[N, K]`` parameter for this op (a transformer single block's ``linear1``); the
activation is the last ``act_features`` of the ``N`` outputs. The gradient comes back as one ``[N, K]`` tensor.

The recipe is ``config``'s. ``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2,
wgrad_format=Format.E2M1_X2)`` runs the A6W4 recipe (an E2M3 activation by an E2M1 weight on the 16-point Hadamard along K,
MXFP4 backward; ``kernels/gemm/linear_act_fp6_a6w4_impl.py`` has its composition, numerics and operand rules); any other
MXFP6 config runs the A6W6 recipe (``kernels/gemm/linear_act_fp6_a6w6_impl.py``: composition, numerics, operand rules). In short,
under A6W4:

* the bias is the activation's ``[act_features]``, as under A6W6, and is added in the GEMM's epilogue (the head's columns get
  zeros: a framework adds its head's bias outside the op), so the pending activation's pre-activation is the biased bf16 output
  ``bf16(bf16(x @ w.T) + bias)``, the tensor the backward differentiates, and the consumer's pack applies the GELU to it;
* in backward the head's gradient and the activation's gradient (any strides: a column view of the consumer's input gradient,
  read in place) are two sources of ONE gradient pack, which applies ``gelu_tanh'(pre)`` to the second, followed by one dgrad
  over all ``N`` and one wgrad; the pack's column sums (f32 atomics: not run-to-run deterministic) are the bias gradient;
* the weight gradient is returned, so ``fuse_bgrad_accum_pattern``, ``wgrad_overwrite`` and ``bgrad_into_main_grad``
  (accepted by the signature for the recipes that write ``main_grad``) are refused under it; ``triton_colsum`` is accepted and
  changes nothing (the pack's column sums are the bias gradient, and nothing finishes them with a Triton kernel).

Under A6W6 the GEMM has no bias epilogue, as in ``mlp_proj_fp6``'s A6W6 forms: the output is bias-free, the head's columns take no
bias (a framework adds its head bias, an attention's QKV bias, outside the op) and the activation's bias ``b1`` ``[act_features]``
rides in the ``PendingActivation``, to be added, with the GELU, by the consumer's pack and again by the dGELU pack of this op's
backward. The backward is the same two-source pack, ONE dgrad over all ``N`` (the head's and the activation's contraction
accumulate in fp32 and round once, where the separate linears' two dgrads round and add in bf16: the one numerics change against
them) and ONE wgrad, and ``b1``'s gradient is the packer's fp32 column sums (``triton_colsum`` finishes them with one Triton column
sum). The weight and bias gradients go to ``main_grad`` as the Megatron pattern of ``mlp_proj_fp6`` does
(``fuse_bgrad_accum_pattern="megatron"``, ``wgrad_overwrite``, ``bgrad_into_main_grad``): ``weight.main_grad`` is the ``[N, K]``
buffer (a view of a flat gradient buffer, what a flat data-parallel bucket gives), bf16 and contiguous. One wgrad GEMM writes it,
stored or accumulated as for ``mlp_proj_fp6``, with ``mxfp6_wgrad_into_`` and its one declared buffer.

``act`` is returned only: it handles ``detach`` and the consumer op, and raises on any other op (it never silently materialises); ``act.materialize()``
is the explicit escape (``core/pending_activation.py``). An output whose ``requires_grad`` is false (``no_grad``, or no input
needs a gradient) is returned the same way, with no backward saved. The pending activation keeps the producer's whole
``[M, N]`` output alive (``pre`` is a view of it), as the head does.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    ScalingGranularity,
    mxfp6_fprop_is_a6w4,
)
from primus_turbo.pytorch.core.pending_activation import ActKind, PendingActivation
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import (
    A6W6KernelSet,
    grad_joined_pack_error,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    mxfp6_a6w4_plan,
    mxfp6_linear_plan,
)
from primus_turbo.pytorch.kernels.gemm.linear_act_fp6_a6w4_impl import (
    linear_act_fp6_a6w4_bwd_impl,
    linear_act_fp6_a6w4_fwd_impl,
    linear_act_fp6_a6w4_shape_error,
)
from primus_turbo.pytorch.kernels.gemm.linear_act_fp6_a6w6_impl import (
    linear_act_fp6_a6w6_bwd_impl,
    linear_act_fp6_a6w6_fwd_impl,
    linear_act_fp6_a6w6_shape_error,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import (
    join_mlp_fp6_layouts,
    mlp_fp6_bgrad_into_,
    mxfp6_wgrad_into_,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
)
from primus_turbo.pytorch.ops.utils import (
    _default_wgrad_overwrite,
    _main_grad_placeholder,
    _release_main_grad_claims,
    _setup_fused_grad_accum,
)

__all__ = ["linear_act_fp6"]

_ACTIVATIONS = {"gelu_tanh": ActKind.GELU_TANH}


class A6W4LinearActFunction(torch.autograd.Function):
    """``(head, PendingActivation)`` of ``x @ weight.T + bias`` in the A6W4 recipe, on ``linear_act_fp6_a6w4_{fwd,bwd}_impl``.
    Saves the output ``[M, N]`` (``pre`` and ``head`` are views of it), the column pack of ``x`` and the weight itself (the
    caller's tensor: no copy for a live parameter, a gathered bf16 weight or a pre-quantized one). ``bias`` is the whole-width ``[N]``
    bias of the GEMM's epilogue (the activation's, padded with zeros for the head) or None. Backward takes the head's gradient and the activation's (a plain tensor or the consumer's gradient carrier,
    any strides) and returns the gradients of ``x``, of the weight and of the bias (the GEMMs of a gradient nothing asks for
    still run)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, act_features: int, weight: torch.Tensor, bias: Optional[torch.Tensor]):
        out, x_col, x_col_s = linear_act_fp6_a6w4_fwd_impl(x, weight, bias, True)
        ctx.save_for_backward(out, x_col, x_col_s, weight)
        ctx.act_features = act_features
        n_head = out.shape[1] - act_features
        return out[:, :n_head], PendingActivation(
            out[:, n_head:], ActKind.GELU_TANH, None, A6W4KernelSet.name
        )

    @staticmethod
    def backward(ctx, grad_head: torch.Tensor, grad_act: torch.Tensor):
        out, x_col, x_col_s, weight = ctx.saved_tensors
        if isinstance(
            grad_act, PendingActivation
        ):  # the consumer's gradient carrier (core/pending_activation.py)
            grad_act = grad_act.pre_view()
        # No read of grad_head's strides here (``stride``, ``is_contiguous`` and ``storage_offset`` of a gradient): torch.compile cannot
        # know a gradient's strides while it traces this backward, so on such a read it traces it again with ``.contiguous()`` on every
        # gradient, a copy of a head gradient that arrives strided (the q/k/v gradient of an attention in front of this op is a column
        # view of a wider buffer). The op takes any strides; its body reads a source in place when it can and copies it only when it
        # cannot (``_packer_operand``).
        grad_x, grad_w, grad_b = linear_act_fp6_a6w4_bwd_impl(
            grad_head, grad_act, out, x_col, x_col_s, weight, ctx.act_features
        )
        needs = ctx.needs_input_grad
        return (
            grad_x if needs[0] else None,
            None,
            grad_w if needs[2] else None,
            grad_b if needs[3] else None,
        )


class A6W6LinearActFunction(torch.autograd.Function):
    """``(head, PendingActivation)`` of ``x @ weight.T`` in the A6W6 recipe, on ``linear_act_fp6_a6w6_{fwd,bwd}_impl``.
    Saves the output ``[M, N]`` (``pre`` and ``head`` are views of it), the column packs of ``x`` and of the weight and the
    activation's bias ``b1`` (``[act_features]`` or None). Backward takes the head's gradient and the activation's (a plain tensor
    or the consumer's gradient carrier, any strides) and returns the gradients of ``x``, of the weight and of the bias.

    With ``fuse_bgrad_accum_pattern="megatron"`` the weight's gradient goes to its ``main_grad``, the ``[N, K]`` buffer: ONE wgrad
    GEMM writes it (``mxfp6_wgrad_into_``: stored with beta = 0 or added, as ``wgrad_overwrite`` says, reported to
    ``core.grad_ownership`` at ``main_grad``'s own address) and autograd gets a placeholder; the bias's gradient goes to its
    ``main_grad`` with ``bgrad_into_main_grad``. The weight (and the bias) are then saved to reach their ``main_grad``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        act_features: int,
        layouts: str,
        default_backend: Optional[int],
        triton_colsum: bool,
        fuse_bgrad_accum_pattern: Optional[str],
        wgrad_overwrite,
        bgrad_into_main_grad: bool,
        weight: torch.Tensor,
        b1: Optional[torch.Tensor],
    ):
        out, x_col, x_col_s, w_col, w_col_s = linear_act_fp6_a6w6_fwd_impl(
            x, weight, layouts, True, default_backend
        )
        fuse = fuse_bgrad_accum_pattern is not None
        ctx.fuse_w = fuse and weight.requires_grad
        ctx.fuse_b = fuse and bgrad_into_main_grad and b1 is not None and b1.requires_grad
        ctx.save_for_backward(out, x_col, x_col_s, w_col, w_col_s, b1, *((weight,) if ctx.fuse_w else ()))
        ctx.act_features = act_features
        ctx.layouts, ctx.k = layouts, x.shape[1]  # the blobs carry no shape
        ctx.default_backend, ctx.triton_colsum = default_backend, triton_colsum
        ctx.wgrad_overwrite = wgrad_overwrite
        n_head = out.shape[1] - act_features
        return out[:, :n_head], PendingActivation(out[:, n_head:], ActKind.GELU_TANH, b1, A6W6KernelSet.name)

    @staticmethod
    def backward(ctx, grad_head: torch.Tensor, grad_act: torch.Tensor):
        out, x_col, x_col_s, w_col, w_col_s, b1, *fused = ctx.saved_tensors
        weight = fused[0] if ctx.fuse_w else None
        if isinstance(
            grad_act, PendingActivation
        ):  # the consumer's gradient carrier (core/pending_activation.py)
            grad_act = grad_act.pre_view()
        # No read of grad_head's strides here (``stride``, ``is_contiguous`` and ``storage_offset`` of a gradient): torch.compile cannot know a
        # gradient's strides while it traces this backward, so on such a read it traces it again with ``.contiguous()`` on every gradient, a copy
        # of a head gradient that arrives strided (the q/k/v gradient of an attention in front of this op is a column view of a wider buffer).
        # The op takes any strides; its body reads a source in place when it can and copies it only when it cannot (``_packer_operand``).
        needs = ctx.needs_input_grad
        w_needed, b_needed = needs[_N_FIXED], needs[_N_FIXED + 1]
        want_b1_grad = b1 is not None and b_needed
        m, n = out.shape
        k = ctx.k
        # the buffer the weight gradient goes to (None: returned), and the overwrite flags of the stores
        w_main_grad = weight.main_grad if ctx.fuse_w else None
        if ctx.wgrad_overwrite is None:
            w_overwrite = b_overwrite = _default_wgrad_overwrite()
        else:
            w_overwrite = ctx.wgrad_overwrite[0]
            b_overwrite = ctx.wgrad_overwrite[1] if len(ctx.wgrad_overwrite) > 1 else False
        grad_x, grad_w, grad_b1, g_col, g_col_s = linear_act_fp6_a6w6_bwd_impl(
            grad_head,
            grad_act,
            out,
            x_col,
            x_col_s,
            w_col,
            w_col_s,
            b1,
            ctx.layouts,
            k,
            ctx.act_features,
            want_b1_grad,
            ctx.default_backend,
            ctx.triton_colsum,
            w_main_grad is not None,
        )
        if w_main_grad is not None:
            # the weight's main_grad, the one buffer the op writes and declares mutated: ONE GEMM over [N, K]
            mxfp6_wgrad_into_(
                g_col,
                g_col_s,
                x_col,
                x_col_s,
                w_main_grad,
                n,
                k,
                m,
                ctx.layouts.split(",")[2],
                ctx.default_backend,
                w_overwrite,
            )
            grad_w = _main_grad_placeholder(weight)
        elif not w_needed:
            grad_w = None
        if ctx.fuse_b:
            mlp_fp6_bgrad_into_(grad_b1, b1.main_grad, b_overwrite)
            grad_b = _main_grad_placeholder(b1)
        else:
            grad_b = grad_b1 if want_b1_grad else None
        return (grad_x if needs[0] else None, None, None, None, None, None, None, None, grad_w, grad_b)


# the arguments of A6W6LinearActFunction.forward before the weight: x, act_features, layouts, default_backend, triton_colsum,
# fuse_bgrad_accum_pattern, wgrad_overwrite, bgrad_into_main_grad
_N_FIXED = 8


def _check_main_grad(w: torch.Tensor) -> None:
    """The weight's ``main_grad`` is a bf16 contiguous buffer (``gemm_fp6_out_impl`` writes bf16, and one wgrad GEMM writes the
    whole ``[N, K]`` block; its shape is ``_claim_main_grads``'s check). An fp32 ``main_grad`` (Megatron's usual one) is refused: this
    op takes a bf16 gradient buffer, as Primus's flat gradient buffer is."""
    grad = w.main_grad
    if grad.dtype != torch.bfloat16 or not grad.is_contiguous():
        raise ValueError(
            "linear_act_fp6: weight.main_grad must be a bf16 contiguous buffer (one wgrad GEMM writes the [N, K] gradient), "
            f"got {grad.dtype} {'contiguous' if grad.is_contiguous() else 'non-contiguous'}."
        )


def _check_one_weight(weight) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(
            "linear_act_fp6: weight must be ONE [N, K] tensor (bf16, or a pre-quantized weight), got "
            f"{type(weight).__name__}: a block's QKV rows and its MLP's input rows are held as one parameter for this op."
        )


def _check_bias(b: torch.Tensor, x: torch.Tensor, rows: Tuple[int, ...]) -> None:
    """``b`` is a bf16 contiguous tensor of one of the shapes ``(rows,)`` on x's device."""
    if not isinstance(b, torch.Tensor):
        raise TypeError(
            f"linear_act_fp6: bias must be a tensor or None (one bias for the one weight), got {type(b).__name__}."
        )
    if b.dtype != torch.bfloat16:
        raise TypeError(f"linear_act_fp6 operands must be bf16, got bias={b.dtype}.")
    if b.device != x.device:
        raise ValueError(
            f"linear_act_fp6 operands must share one device, got x on {x.device} and bias on {b.device}."
        )
    if b.ndim != 1 or b.shape[0] not in rows or not b.is_contiguous():
        raise ValueError(
            f"linear_act_fp6: bias must be a contiguous tensor of shape {' or '.join(f'({r},)' for r in rows)}, "
            f"got {tuple(b.shape)}."
        )


def _act_bias(bias: Optional[torch.Tensor], x: torch.Tensor, n: int, act_features: int, recipe: str):
    """The activation's bias ``[act_features]`` (or None), the one bias form of both recipes: the op adds no bias to the head, so the
    whole-width ``[N]`` form is refused with a message that says where the head's bias goes."""
    if bias is None:
        return None
    if isinstance(bias, torch.Tensor) and tuple(bias.shape) == (n,) and act_features != n:
        raise ValueError(
            f"linear_act_fp6: under the {recipe} recipe bias is the activation's, [act_features] = [{act_features}], not the whole "
            f"width [{n}] (the head's columns take no bias: add the head's bias outside the op)"
        )
    _check_bias(bias, x, (act_features,))
    return bias


def _check_a6w6_operands(x, weight, act_features) -> None:
    problem = linear_act_fp6_a6w6_shape_error(x, weight, act_features)
    if problem is not None:
        raise ValueError(f"linear_act_fp6: A6W6 (Float6QuantConfig MXFP6 forward): {problem}.")


def _claim_main_grads(named, fuse_bgrad_accum_pattern: Optional[str]) -> list:
    """For ``fuse_bgrad_accum_pattern="megatron"``: check that each ``(name, parameter)`` that requires a gradient carries a
    ``main_grad`` of its own shape on its own device (``_setup_fused_grad_accum``, the check ``gemm_fp6`` makes) and mark it
    ``grad_added_to_main_grad``, so the framework's hook does not add the placeholder. A parameter the caller has already marked
    is checked the same way and not written again. A parameter that fails leaves none of the ones marked before it claimed.
    Returns the parameters this call marked, for the caller to release (``_release_main_grad_claims``) if a later check or the
    forward raises."""
    if fuse_bgrad_accum_pattern is None:
        return []
    marked = []
    try:
        for name, param in named:
            if not param.requires_grad:
                continue
            if getattr(param, "grad_added_to_main_grad", False):
                assert hasattr(param, "main_grad"), f"{name}.main_grad must be set up before the call."
                assert isinstance(param.main_grad, torch.Tensor) and (param.main_grad.shape == param.shape), (
                    f"{name}.main_grad must be a tensor with the same shape as {name}"
                )
            else:
                _setup_fused_grad_accum(param, fuse_bgrad_accum_pattern)
                marked.append(param)
            if param.main_grad.device != param.device:
                raise ValueError(
                    f"linear_act_fp6: {name}.main_grad must be on {name}'s device {param.device}, got {param.main_grad.device}."
                )
    except Exception:
        _release_main_grad_claims(marked)
        raise
    return marked


def _check_a6w6_main_grad_arguments(
    wgrad_overwrite, fuse_bgrad_accum_pattern: Optional[str], bgrad_into_main_grad, n_b: int
):
    """``bgrad_into_main_grad`` is a bool (``False`` is a mode of the Megatron pattern, refused without it); ``wgrad_overwrite``
    is a tuple of bools, one for the weight (the Megatron pattern takes one) then one for the bias when there is one, or None,
    refused without the Megatron pattern and with a ``True`` for a bias whose gradient is not sent to ``main_grad``. Returns the
    tuple or None."""
    if not isinstance(bgrad_into_main_grad, bool):
        raise ValueError(
            f"linear_act_fp6: bgrad_into_main_grad must be a bool, got {bgrad_into_main_grad!r}."
        )
    if not bgrad_into_main_grad and fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "linear_act_fp6: bgrad_into_main_grad=False chooses how the bias gradients are handled by the Megatron pattern: it "
            "needs fuse_bgrad_accum_pattern='megatron'."
        )
    if wgrad_overwrite is None:
        return None
    if fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "linear_act_fp6: wgrad_overwrite chooses, per parameter, how the gradients go to main_grad: it needs "
            "fuse_bgrad_accum_pattern='megatron'."
        )
    flags = tuple(wgrad_overwrite) if isinstance(wgrad_overwrite, (tuple, list)) else None
    if flags is None or len(flags) != 1 + n_b or not all(isinstance(flag, bool) for flag in flags):
        raise ValueError(
            f"linear_act_fp6: wgrad_overwrite must be a tuple of {1 + n_b} bools (one for the weight, then one for the bias "
            f"when there is one), got {wgrad_overwrite!r}."
        )
    if any(flags[1:]) and not bgrad_into_main_grad:
        raise ValueError(
            "linear_act_fp6: wgrad_overwrite has a True for the bias but bgrad_into_main_grad=False: its gradient is returned "
            "through autograd, not stored into main_grad (pass False for it)."
        )
    return flags


def _check_a6w6_overwrite_buffers(flags, weight, b1, layouts: str) -> None:
    """Each ``True`` of ``wgrad_overwrite`` stores into a ``main_grad``: a bf16 contiguous buffer (``gemm_fp6_out_impl`` writes bf16
    only), 16-byte aligned for a wgrad GEMM off AITER's layout. The address is not read while compiling."""
    if flags[0]:
        if not weight.requires_grad:
            raise ValueError(
                "linear_act_fp6: wgrad_overwrite is True but the weight does not require a gradient to store."
            )
        main_grad = weight.main_grad
        if main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous():
            raise ValueError(
                f"linear_act_fp6: wgrad_overwrite is True but weight.main_grad is a {main_grad.dtype} "
                f"{'contiguous' if main_grad.is_contiguous() else 'non-contiguous'} buffer: a store needs a bf16 contiguous "
                "one (accumulate into any other)."
            )
        if (
            layouts.split(",")[2] != "aiter"
            and not torch.compiler.is_compiling()
            and weight.main_grad.data_ptr() % 16
        ):
            raise ValueError(
                "linear_act_fp6: wgrad_overwrite is True but weight.main_grad is not 16-byte aligned, which the "
                f"{layouts.split(',')[2]!r} wgrad layout needs for a store (accumulate into it instead)."
            )
    if (
        len(flags) > 1
        and flags[1]
        and (
            b1 is None
            or not b1.requires_grad
            or b1.main_grad.dtype != torch.bfloat16
            or not b1.main_grad.is_contiguous()
        )
    ):
        raise ValueError(
            "linear_act_fp6: wgrad_overwrite[1] is True but the bias has no bf16 contiguous main_grad gradient to store."
        )


def _linear_act_fp6_a6w6(
    x,
    weight,
    bias,
    config: Float6QuantConfig,
    act_features: int,
    fuse_bgrad_accum_pattern: Optional[str],
    wgrad_overwrite,
    bgrad_into_main_grad: bool,
    triton_colsum: bool,
):
    """``linear_act_fp6`` for the A6W6 recipe. Every refusal names the operand, the layout or the config field, before anything is
    packed or claimed."""
    _check_one_weight(weight)
    if not isinstance(act_features, int) or isinstance(act_features, bool):
        raise TypeError(f"linear_act_fp6: act_features must be an int, got {act_features!r}.")
    _check_a6w6_operands(x, weight, act_features)
    n = weight.shape[0]
    b1 = _act_bias(bias, x, n, act_features, "A6W6")
    flags = _check_a6w6_main_grad_arguments(
        wgrad_overwrite, fuse_bgrad_accum_pattern, bgrad_into_main_grad, 0 if b1 is None else 1
    )
    supported, reason = check_mxfp6_support(x.device)
    if not supported:
        raise RuntimeError(reason)
    m, k = x.shape
    plan = mxfp6_linear_plan(m, n, k, trans_a=False, trans_b=True, config=config, device=x.device)
    layouts = join_mlp_fp6_layouts(plan)
    default_backend = None if config.default_backend is None else config.default_backend.value
    problem = grad_joined_pack_error(layouts, m, n - act_features, act_features)
    if problem is not None:
        raise ValueError(
            f"linear_act_fp6: A6W6 (one dgrad over N, one joined gradient pack) is not available for this config and shape: "
            f"{problem}."
        )
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, weight, b1)):
        claimed = _claim_main_grads(
            [("weight", weight), *((("bias", b1),) if b1 is not None and bgrad_into_main_grad else ())],
            fuse_bgrad_accum_pattern,
        )
        try:
            if fuse_bgrad_accum_pattern is not None and weight.requires_grad:
                _check_main_grad(weight)
            if flags is not None:
                _check_a6w6_overwrite_buffers(flags, weight, b1, layouts)
            return A6W6LinearActFunction.apply(
                x,
                act_features,
                layouts,
                default_backend,
                triton_colsum,
                fuse_bgrad_accum_pattern,
                flags,
                bgrad_into_main_grad,
                weight,
                b1,
            )
        except Exception:
            # a refused call leaves nothing marked: the caller may fall back to another path with these parameters
            _release_main_grad_claims(claimed)
            raise
    out = linear_act_fp6_a6w6_fwd_impl(x, weight, layouts, False, default_backend)[0]
    n_head = out.shape[1] - act_features
    return out[:, :n_head], PendingActivation(out[:, n_head:], ActKind.GELU_TANH, b1, A6W6KernelSet.name)


def _refuse_a6w4_main_grad_arguments(
    fuse_bgrad_accum_pattern: Optional[str], wgrad_overwrite, bgrad_into_main_grad
) -> None:
    """``fuse_bgrad_accum_pattern``, ``wgrad_overwrite`` and ``bgrad_into_main_grad=False`` choose how the weight gradients go
    to ``main_grad``; the A6W4 branch returns them, so a caller that passes any gets an error naming it, before anything is
    checked."""
    if not isinstance(bgrad_into_main_grad, bool):
        raise ValueError(
            f"linear_act_fp6: bgrad_into_main_grad must be a bool, got {bgrad_into_main_grad!r}."
        )
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"linear_act_fp6: fuse_bgrad_accum_pattern={fuse_bgrad_accum_pattern!r} is not supported by the A6W4 recipe "
            "(Float6QuantConfig fprop_weight_format=E2M1_X2): its weight gradients are returned, not accumulated into "
            "main_grad."
        )
    if wgrad_overwrite is not None:
        raise ValueError(
            "linear_act_fp6: wgrad_overwrite is not supported by the A6W4 recipe (Float6QuantConfig "
            "fprop_weight_format=E2M1_X2): it chooses how a weight gradient goes to main_grad, and the A6W4 branch returns "
            "its weight gradients."
        )
    if not bgrad_into_main_grad:
        raise ValueError(
            "linear_act_fp6: bgrad_into_main_grad=False chooses how the bias gradients are handled by the Megatron "
            "pattern: it needs fuse_bgrad_accum_pattern='megatron', which the A6W4 recipe does not support."
        )


def _a6w4_bias(bias: Optional[torch.Tensor], x: torch.Tensor, n: int, act_features: int):
    """The whole-width bias ``[N]`` of the A6W4 GEMM's epilogue (or None) from the activation's ``[act_features]`` bias: the head's
    columns get zeros (``F.pad``, so autograd returns the activation's gradient)."""
    bias = _act_bias(bias, x, n, act_features, "A6W4")
    return None if bias is None else F.pad(bias, (n - act_features, 0))


def linear_act_fp6(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    config: Optional[Float6QuantConfig] = None,
    *,
    act_features: int,
    activation: str = "gelu_tanh",
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[Tuple[bool, ...]] = None,
    bgrad_into_main_grad: bool = True,
    triton_colsum: bool = False,
) -> Tuple[torch.Tensor, PendingActivation]:
    """``(head, act)`` of ``x @ weight.T + bias`` with MXFP6 GEMMs, supporting autograd: ``head`` is the first
    ``N - act_features`` output columns and ``act`` the last ``act_features`` as a :class:`PendingActivation` (the
    pre-activation, ``activation`` not applied), for ``mlp_proj_fp6`` to consume.

    Args:
        x: Input, ``[M, K]``, bf16.
        weight: ONE weight ``[N, K]`` (a ``torch.nn.Linear`` weight), bf16, or a pre-quantized weight
            (``MXFP6PrequantizedWeight`` under the A6W6 recipe, ``MXFP6A6W4PrequantizedWeight`` under A6W4) built for that
            ``[N, K]``. The activation is the last ``act_features`` outputs. The gradient comes back as one ``[N, K]`` tensor.
        bias: ``None``, or the activation's ``[act_features]`` bias, bf16, in both recipes; the head takes no bias (add the head's
            bias outside the op). Under the A6W4 recipe it is added in the GEMM's epilogue (the head's columns get zeros); under the
            A6W6 recipe (no bias epilogue in its GEMM) it rides in the ``PendingActivation`` for the consumer's pack.
        config: :class:`Float6QuantConfig`; ``None`` means the default. ``fprop_weight_format=Format.E2M1_X2`` (with
            ``dgrad_format`` and ``wgrad_format`` ``E2M1_X2``) runs the A6W4 recipe, any other config the A6W6 recipe
            (module docstring).
        act_features: The width of the activation: the last ``act_features`` of the ``N`` outputs.
        activation: ``"gelu_tanh"`` (the only one).
        fuse_bgrad_accum_pattern: ``None``, or ``"megatron"`` for the A6W6 recipe, which sends the weight gradient to
            ``main_grad``: ``weight.main_grad`` is the ``[N, K]`` gradient buffer, which ONE wgrad GEMM writes. ``main_grad`` must
            be bf16 and contiguous (an fp32 one, Megatron's usual dtype, is refused), and the bias's too when its gradient goes
            there (``bgrad_into_main_grad``). Refused under the A6W4 recipe.
        wgrad_overwrite: For the weight, then for the bias when there is one, how the gradient goes to ``main_grad`` (only with
            the Megatron pattern). Refused under the A6W4 recipe.
        bgrad_into_main_grad: Whether the bias gradient goes to ``main_grad`` too (only with the Megatron pattern; ``False`` is
            refused without it). Refused under the A6W4 recipe.
        triton_colsum: A6W6: finish the activation bias's gradient with one Triton column sum (another fp32 order). The A6W4
            recipe accepts it and changes nothing (its dGELU pack's column sums are the bias gradient), as ``mlp_fp6`` and
            ``mlp_proj_fp6`` do, so a caller can pass one setting to all of them.

    M must be a multiple of 256, N and ``act_features`` of 256 and K of 1024 for the A6W4 recipe (256 for the A6W6 one), with
    contiguous operands; the consumer (``mlp_proj_fp6``) needs ``act_features`` and its other leg a multiple of 1024 under the
    A6W4 recipe and of 256 under the A6W6 one.

    The A6W6 recipe also needs tilescale layouts, since its joined gradient pack (``grad_joined_pack_error``) reads no other, and
    the default config plans AITER's, which a ``ValueError`` refuses. Only the FLYDSL_HYBRID backend reads the tilescale layouts,
    so pass a ``Float6QuantConfig`` with ``default_backend=BackendType.FLYDSL_HYBRID`` and pin no other backend
    (``set_gemm_backend``, ``PRIMUS_TURBO_GEMM_BACKEND``), with autotune off (``set_auto_tune``,
    ``PRIMUS_TURBO_AUTO_TUNE``, an MXFP6 autotune request): under autotune the plan takes the tilescale layouts only where the hybrid wins its race.

    Returns:
        ``(head [M, N - act_features] bf16, act PendingActivation [M, act_features])``; ``head`` is a column view of the
        op's output (row stride ``N``), not contiguous: ``mlp_proj_fp6`` takes a contiguous ``o``, which is what an
        attention over ``head`` returns (else pass ``head.contiguous()``).

    Example::

        >>> x = torch.randn(16384, 3072, device="cuda", dtype=torch.bfloat16)
        >>> w_linear1 = torch.randn(21504, 3072, device="cuda", dtype=torch.bfloat16)  # QKV rows 9216, then the MLP's 12288
        >>> head, act = linear_act_fp6(x, w_linear1, config=config, act_features=12288)
        >>> out = mlp_proj_fp6(act, None, None, attn(head), w_proj, None, config=config)  # [16384, 3072]
    """
    if config is None:
        config = Float6QuantConfig()
    if not isinstance(config, Float6QuantConfig):
        raise TypeError(f"config must be a Float6QuantConfig, got {type(config).__name__}")
    if config.granularity != ScalingGranularity.MX_BLOCKWISE:
        raise ValueError(f"Unsupported MXFP6 ScalingGranularity: {config.granularity}")
    if activation not in _ACTIVATIONS:
        raise ValueError(
            f"linear_act_fp6: activation must be one of {sorted(_ACTIVATIONS)}, got {activation!r}."
        )
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )
    if not mxfp6_fprop_is_a6w4(config):
        return _linear_act_fp6_a6w6(
            x,
            weight,
            bias,
            config,
            act_features,
            fuse_bgrad_accum_pattern,
            wgrad_overwrite,
            bgrad_into_main_grad,
            triton_colsum,
        )
    _refuse_a6w4_main_grad_arguments(fuse_bgrad_accum_pattern, wgrad_overwrite, bgrad_into_main_grad)
    _check_one_weight(weight)
    if not isinstance(act_features, int) or isinstance(act_features, bool):
        raise TypeError(f"linear_act_fp6: act_features must be an int, got {act_features!r}.")
    problem = linear_act_fp6_a6w4_shape_error(x, weight, None, act_features)
    if problem is not None:
        raise ValueError(f"linear_act_fp6: A6W4 (Float6QuantConfig fprop_weight_format=E2M1_X2): {problem}.")
    n = weight.shape[0]
    full_bias = _a6w4_bias(bias, x, n, act_features)
    # gfx950 only (the FlyDSL A6W4 kernels)
    if not is_gfx950_device(x.device):
        raise RuntimeError(
            f"the A6W4 linear with a pending activation requires a gfx950 device (the FlyDSL A6W4 kernels), got {x.device}."
        )
    # no layout to plan: the plan checks the config and backend settings and records one dispatch-report row for the GEMM
    mxfp6_a6w4_plan(x.shape[0], n, x.shape[1], config=config)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, weight, full_bias)):
        return A6W4LinearActFunction.apply(x, act_features, weight, full_bias)
    out = linear_act_fp6_a6w4_fwd_impl(x, weight, full_bias, False)[0]
    n_head = out.shape[1] - act_features
    return out[:, :n_head], PendingActivation(out[:, n_head:], ActKind.GELU_TANH, None, A6W4KernelSet.name)
