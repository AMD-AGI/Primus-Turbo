###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 dense MLP ``fc2(gelu_tanh(fc1(x) + b1)) + b2`` with autograd.

``mlp_fp6`` is the two ``gemm_fp6`` linears of a transformer feed-forward block with the bias and the tanh GELU
between them folded into the packer that writes fc2's operand (the ``BIAS_GELU`` prologue of
``quantize_mxfp6_fused_dual``), so the activation never exists as a bf16 tensor: forward reads fc1's output once and
writes fc2's packed operands; backward reads it once more with the incoming gradient (``BIAS_GELU_BACKWARD``) and
writes fc1's packed output gradient and fc1's bias gradient. The GEMMs, the packers and their layouts are those of
``gemm_fp6`` (``mxfp6_linear_plan`` for each linear), so every ``Float6QuantConfig`` setting applies as it does to
two ``gemm_fp6`` calls: the backward GEMMs' MXFP4 formats (``dgrad_format`` / ``wgrad_format``), ``operand_layout``,
``default_backend``; the op takes the GEMM layouts from the plans alone. FLYDSL_HYBRID, and the tilescale layout only
it reads, are opt-in as for ``gemm_fp6``: the op runs them only where the MXFP6 setting names the hybrid
(``default_backend=BackendType.FLYDSL_HYBRID``, a pin, or an MXFP6 autotune request ``fp6:autotune``). By default, and
with ``PRIMUS_TURBO_AUTO_TUNE=1`` alone, every GEMM is the native FLYDSL kernel on AITER's layout.
``kernels/gemm/mlp_fp6_impl.py`` has the composition.

Where it differs from ``gemm_fp6(...)`` -> bias -> GELU -> ``gemm_fp6(...)``:

* the activation is evaluated in the packer, which writes ``1 + tanh(u)`` as ``2 / (1 + exp(-2u))``: a different
  rounding than ATen's that changes a few packed codes per million by one step;
* fc1's bias gradient is the packer's fp32 column-sum partials finished with ``.sum(0)`` rather than an eager
  reduction of the output gradient: a different summation order;
* fc2's bias ``b2`` is added to the output outside the autograd function (as ``gemm_fp6``'s callers add a linear's
  bias), so a compiler keeps fusing it with the consumer of the output.

With ``fuse_bgrad_accum_pattern="megatron"`` (as for ``gemm_fp6``) the gradients of ``w1``, ``w2`` and ``b1`` go to
their ``main_grad`` (the buffer Megatron's distributed optimizer reduces) instead of being returned, and autograd gets
a placeholder for each. They are added into ``main_grad`` (beta = 1; the A6W6 GEMM has no accumulate epilogue, so the
bf16 gradient is added afterwards). With ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1`` -- the switch ``gemm_fp6`` and
the grouped MXFP4 wgrad use -- and a bf16 ``main_grad`` the GEMMs store straight into it (beta = 0) and the slice is
reported to ``core.grad_ownership`` as overwritten. That replaces whatever ``main_grad`` held, so enable it only when
every optimizer step makes a single contribution to each weight's ``main_grad``. ``b2``'s gradient is not fused: it is
the gradient of the ``out + b2`` add outside the function, which autograd returns as usual (Megatron's hook adds it).

``bgrad_into_main_grad=False`` takes ``b1`` out of the pattern, for a framework that routes the small (bias) gradients
to ``main_grad`` only when it is configured to (Megatron's small-grads option, whose setting the caller passes straight
through): ``b1``'s gradient is then returned through autograd as its normal bf16 ``.grad`` (the column sum of fc1's output
gradient, as the default path computes it), for the framework's hook to add. ``b1`` needs no ``main_grad`` and no claim,
nothing is reported to ``core.grad_ownership`` for it, and ``w1`` and ``w2`` behave as before. The default (``True``)
sends ``b1``'s gradient to ``main_grad`` with the weights'.

A framework that picks the mode per weight on every forward (Megatron's: store into a bf16 contiguous buffer when the
step has one microbatch, add otherwise) passes it as ``wgrad_overwrite=(w1, b1, w2)``: each ``True`` stores that
gradient with beta = 0, each ``False`` adds it, whatever the switch says. The decision is the caller's, so the op does
not look at the switch and checks only the buffer (a store needs a bf16 contiguous one, 16-byte aligned off AITER's
layout). The ``grad_added_to_main_grad`` claim is the caller's to make: the op marks a parameter only if it is not
marked yet, so a caller that compiles the call can mark the parameters before it and the op then only checks them.
The op cannot see how often a weight is used in a step, so detecting a weight used twice in one step -- where a store
would erase the first use's gradient -- is the caller's job too. The tuple is a compile-time constant:
``torch.compile`` guards on it and compiles once per distinct value (at most eight). With
``bgrad_into_main_grad=False`` its ``b1`` entry must be ``False``: b1 is not written to ``main_grad``, so a ``True`` is
refused.

``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)`` runs
the A6W4 recipe instead (MXFP6 activations by MXFP4 weights, both on the 16-point Hadamard along K, MXFP4 backward; the
one config field that ``gemm_fp6`` reads for it). The two linears run the A6W4 GEMMs, and fc1's GEMM writes the packs of
the activation from its epilogue (``kernels/gemm/mlp_fp6_a6w4_impl.py`` has the composition and its numerics); no
``mxfp6_linear_plan`` is made for it. Where that differs from the A6W6 branch:

* the pre-activation saved for backward is the biased one, ``bf16(bf16(x @ w1.T) + b1)``, not ``y1``: the dGELU pack that
  makes fc1's output gradient takes no bias input. The GELU starts from the f32 sum before that rounding, so the activation
  can differ from ``gemm_fp6`` -> bias -> GELU -> ``gemm_fp6`` in the last bf16 place (one rounding);
* fc1's bias gradient is the dGELU pack's column sum, accumulated with f32 atomics: not deterministic run to run (a few
  elements differ in the last bf16 place between two calls); ``triton_colsum`` is accepted and changes nothing, the pack
  already finishes the sum;
* ``fuse_bgrad_accum_pattern`` and ``wgrad_overwrite`` are refused: the A6W4 branch returns the weight gradients, as
  ``gemm_fp6`` does under this recipe;
* ``M`` (a multiple of 256), ``K`` and ``F`` (multiples of 1024) and ``H`` (a multiple of 256) as the A6W4 linears need;
* ``w1`` and ``w2`` may be pre-quantized weights (``MXFP6A6W4PrequantizedWeight``: the packs of an FSDP2 gather or of the planes
  of a flat bucket, ``ops/mxfp6_prequant.py``), both or neither: the op then packs no weight and returns the bytes it returns for the
  bf16 weights the packs were made from (a mix of one pre-quantized and one bf16 weight raises ``NotImplementedError``).
"""

from typing import Optional, Tuple

import torch

from primus_turbo.common import envs
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    ScalingGranularity,
    mxfp6_fprop_is_a6w4,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    mxfp6_a6w4_plan,
    mxfp6_linear_plan,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_a6w4_impl import (
    mlp_fp6_a6w4_bwd_impl,
    mlp_fp6_a6w4_fwd_impl,
    mlp_fp6_a6w4_shape_error,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import (
    join_mlp_fp6_layouts,
    mlp_fp6_bgrad_into_,
    mlp_fp6_bwd_impl,
    mlp_fp6_fwd_impl,
    mlp_fp6_shape_error,
    mxfp6_wgrad_into_,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
)
from primus_turbo.pytorch.ops.utils import (
    _main_grad_placeholder,
    _release_main_grad_claims,
    _setup_fused_grad_accum,
)

__all__ = ["mlp_fp6"]


class FP6MLPMXFunction(torch.autograd.Function):
    """``fc2(gelu_tanh(fc1(x) + b1))`` on MXFP6 operands. Saves ``y1`` (fc1's output, no bias) and the packs the
    backward GEMMs read; backward returns all of ``x``, ``w1``, ``b1`` and ``w2``'s gradients (the GEMMs for a
    gradient nothing asks for still run).

    With ``fuse_bgrad_accum_pattern="megatron"`` the gradient of each of ``w1``, ``w2`` and ``b1`` that requires one
    goes to its ``main_grad`` and autograd gets a placeholder for it (module docstring); with
    ``bgrad_into_main_grad=False`` ``b1``'s is returned as usual instead. The weights are then saved
    for backward to reach their ``main_grad``: that is a view of a shared gradient buffer, and saving the view itself
    would trip the version check when another view accumulates."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: Optional[torch.Tensor],
        w2: torch.Tensor,
        fc1_layouts: str,
        fc2_layouts: str,
        default_backend: Optional[int],
        triton_colsum: bool = False,
        fuse_bgrad_accum_pattern: Optional[str] = None,
        wgrad_overwrite: Optional[Tuple[bool, bool, bool]] = None,
        bgrad_into_main_grad: bool = True,
    ):
        out, *saved = mlp_fp6_fwd_impl(x, w1, b1, w2, fc1_layouts, fc2_layouts, True, default_backend)
        fuse = fuse_bgrad_accum_pattern is not None
        ctx.fuse_w1 = fuse and w1.requires_grad
        ctx.fuse_w2 = fuse and w2.requires_grad
        ctx.fuse_b1 = fuse and bgrad_into_main_grad and b1 is not None and b1.requires_grad
        ctx.save_for_backward(*saved, b1, w1 if ctx.fuse_w1 else None, w2 if ctx.fuse_w2 else None)
        ctx.layouts = (fc1_layouts, fc2_layouts)
        ctx.k = x.shape[1]  # the blobs carry no shape
        ctx.default_backend = default_backend
        ctx.triton_colsum = triton_colsum
        ctx.wgrad_overwrite = wgrad_overwrite
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        *saved, b1, w1, w2 = ctx.saved_tensors
        fc1_layouts, fc2_layouts = ctx.layouts
        if grad_out.dtype != torch.bfloat16:
            grad_out = grad_out.to(torch.bfloat16)
        want_b1_grad = b1 is not None and ctx.needs_input_grad[2]
        # The buffers the gradients go to (None: returned), and per buffer whether the store replaces it (beta = 0)
        w1_main_grad = w1.main_grad if ctx.fuse_w1 else None
        w2_main_grad = w2.main_grad if ctx.fuse_w2 else None
        b1_main_grad = b1.main_grad if ctx.fuse_b1 and want_b1_grad else None
        # No tuple: the switch decides, and with it on the op body asks each buffer (None) at runtime
        if ctx.wgrad_overwrite is None:
            w1_overwrite = b1_overwrite = w2_overwrite = (
                None if envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT else False
            )
        else:  # the caller decided (mlp_fp6 checked it against the buffers)
            w1_overwrite, b1_overwrite, w2_overwrite = ctx.wgrad_overwrite
        y1, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s = saved
        grad_x, grad_w1, grad_b1, grad_w2, g1_col, g1_col_s, g2_col, g2_col_s = mlp_fp6_bwd_impl(
            grad_out.contiguous(),
            *saved,
            b1,
            fc1_layouts,
            fc2_layouts,
            ctx.k,
            want_b1_grad,
            ctx.default_backend,
            w1_main_grad is not None,
            w2_main_grad is not None,
            ctx.triton_colsum,
        )
        # One op per buffer: the buffers are views of one gradient buffer, and the compiler clones the storage of
        # every mutated argument of an op after the first on a storage (impl module docstring)
        m, f, h = grad_out.shape[0], saved[0].shape[1], grad_out.shape[1]
        if w2_main_grad is not None:
            mxfp6_wgrad_into_(
                g2_col,
                g2_col_s,
                a_col,
                a_col_s,
                w2_main_grad,
                h,
                f,
                m,
                fc2_layouts.split(",")[2],
                ctx.default_backend,
                w2_overwrite,
            )
        if w1_main_grad is not None:
            mxfp6_wgrad_into_(
                g1_col,
                g1_col_s,
                x_col,
                x_col_s,
                w1_main_grad,
                f,
                ctx.k,
                m,
                fc1_layouts.split(",")[2],
                ctx.default_backend,
                w1_overwrite,
            )
        if b1_main_grad is not None:
            mlp_fp6_bgrad_into_(grad_b1, b1_main_grad, b1_overwrite)
        # A parameter whose gradient went to main_grad still gets one, which Megatron's hook drops unread
        if w1_main_grad is not None:
            grad_w1 = _main_grad_placeholder(w1)
        if w2_main_grad is not None:
            grad_w2 = _main_grad_placeholder(w2)
        if b1_main_grad is not None:
            grad_b1 = _main_grad_placeholder(b1)
        return (
            grad_x,
            grad_w1,
            grad_b1 if want_b1_grad else None,
            grad_w2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class A6W4MLPFunction(torch.autograd.Function):
    """``gelu_tanh(x @ w1.T + b1) @ w2.T`` in the A6W4 recipe, on ``mlp_fp6_a6w4_{fwd,bwd}_impl``. Saves fc1's biased
    pre-activation, the column packs of ``x`` and of the activation, and the weights themselves (the caller's tensors:
    no copy for a live parameter or a gathered bf16 weight); backward returns the gradients of ``x``, ``w1``, ``b1``
    and ``w2`` (the GEMM of a gradient nothing asks for still runs, as in the A6W6 branch)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], w2: torch.Tensor):
        out, preact, x_col, x_col_s, a_col, a_col_s = mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)
        ctx.save_for_backward(preact, x_col, x_col_s, a_col, a_col_s, w1, w2)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        preact, x_col, x_col_s, a_col, a_col_s, w1, w2 = ctx.saved_tensors
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        grad_x, grad_w1, grad_b1, grad_w2 = mlp_fp6_a6w4_bwd_impl(
            grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1, w2
        )
        return grad_x, grad_w1, grad_b1 if ctx.needs_input_grad[2] else None, grad_w2


def _refuse_a6w4_main_grad_arguments(fuse_bgrad_accum_pattern: Optional[str], wgrad_overwrite) -> None:
    """``fuse_bgrad_accum_pattern`` and ``wgrad_overwrite`` send the weight gradients to ``main_grad``; the A6W4 branch
    returns them, so a caller that passes either gets an error naming it, before anything is checked or claimed."""
    if wgrad_overwrite is not None:
        raise ValueError(
            "mlp_fp6: wgrad_overwrite is not supported by the A6W4 recipe (Float6QuantConfig "
            "fprop_weight_format=E2M1_X2): it chooses how a weight gradient goes to main_grad, and the A6W4 branch "
            "returns its weight gradients."
        )
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"mlp_fp6: fuse_bgrad_accum_pattern={fuse_bgrad_accum_pattern!r} is not supported by the A6W4 recipe "
            "(Float6QuantConfig fprop_weight_format=E2M1_X2): its weight gradients are returned, not accumulated "
            "into main_grad."
        )


def _mlp_fp6_a6w4(x, w1, b1, w2, b2, config: Float6QuantConfig) -> torch.Tensor:
    """``mlp_fp6`` for ``fprop_weight_format=E2M1_X2``. Every refusal names the operand or the config field, before anything
    is packed or planned."""
    _check_operands(x, w1, b1, w2, b2)
    # gfx950 only (the FlyDSL A6W4 GEMM and packers); the A6W6 packers and aiter's a6w6 are not needed.
    if not is_gfx950_device(x.device):
        raise RuntimeError(
            f"the A6W4 MLP requires a gfx950 device (the FlyDSL A6W4 kernels), got {x.device}."
        )
    err = mlp_fp6_a6w4_shape_error(x, w1, b1, w2)
    if err is not None:
        raise ValueError(f"mlp_fp6: A6W4 (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}.")
    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    # no layout to plan (the A6W4 GEMMs read the one layout their packers write): the plan checks the config and
    # backend settings and records one dispatch-report row per linear
    mxfp6_a6w4_plan(m, f, k, config=config)
    mxfp6_a6w4_plan(m, h, f, config=config)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, w1, b1, w2)):
        out = A6W4MLPFunction.apply(x, w1, b1, w2)
    else:
        out = mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, False)[0]
    return out if b2 is None else out + b2


def _claim_main_grads(w1, b1, w2, fuse_bgrad_accum_pattern: Optional[str], claim_b1: bool = True) -> list:
    """For ``fuse_bgrad_accum_pattern="megatron"``: check that each of ``w1``, ``b1`` and ``w2`` that requires a
    gradient carries a ``main_grad`` of its own shape on its own device (``_setup_fused_grad_accum``, the check
    ``gemm_fp6`` makes) and mark it ``grad_added_to_main_grad``, so the framework's hook does not add the placeholder
    (``b1`` is left out with ``claim_b1=False``: its gradient is returned, not sent to ``main_grad``).
    A parameter the caller has already marked is checked the same way and not written again, so a caller that
    compiles the call can mark the parameters before it. A parameter that fails the check leaves none of the ones
    marked before it claimed. Returns the parameters this call marked, for the caller to release
    (``_release_main_grad_claims``) if a later check or the forward raises."""
    if fuse_bgrad_accum_pattern is None:
        return []
    marked = []
    try:
        for name, param in (("w1", w1), ("b1", b1), ("w2", w2)):
            if param is None or not param.requires_grad or (name == "b1" and not claim_b1):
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
                    f"mlp_fp6: {name}.main_grad must be on {name}'s device {param.device}, got {param.main_grad.device}."
                )
    except Exception:
        _release_main_grad_claims(marked)
        raise
    return marked


def _check_bgrad_into_main_grad(bgrad_into_main_grad, fuse_bgrad_accum_pattern: Optional[str]) -> None:
    """``bgrad_into_main_grad`` is a bool, and ``False`` (b1's gradient returned, not sent to ``main_grad``) is a mode of
    the Megatron pattern: refused without it."""
    if not isinstance(bgrad_into_main_grad, bool):
        raise ValueError(f"mlp_fp6: bgrad_into_main_grad must be a bool, got {bgrad_into_main_grad!r}.")
    if not bgrad_into_main_grad and fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "mlp_fp6: bgrad_into_main_grad=False chooses how b1's gradient is handled by the Megatron pattern: it "
            "needs fuse_bgrad_accum_pattern='megatron'."
        )


def _check_wgrad_overwrite(
    wgrad_overwrite, fuse_bgrad_accum_pattern: Optional[str], bgrad_into_main_grad: bool = True
):
    """``wgrad_overwrite`` as a tuple of three bools, or None; refused without the Megatron pattern or in any other
    form, and with a ``True`` for b1 when b1's gradient is not sent to ``main_grad`` (``False`` is accepted: nothing is
    stored). (What a ``True`` needs of the buffer is checked once the operands are known:
    ``_check_overwrite_buffers``.)"""
    if wgrad_overwrite is None:
        return None
    if fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "mlp_fp6: wgrad_overwrite chooses, per parameter, how the gradients go to main_grad: it needs "
            "fuse_bgrad_accum_pattern='megatron'."
        )
    flags = tuple(wgrad_overwrite) if isinstance(wgrad_overwrite, (tuple, list)) else None
    if flags is None or len(flags) != 3 or not all(isinstance(flag, bool) for flag in flags):
        raise ValueError(
            f"mlp_fp6: wgrad_overwrite must be a (w1, b1, w2) tuple of three bools, got {wgrad_overwrite!r}."
        )
    if flags[1] and not bgrad_into_main_grad:
        raise ValueError(
            "mlp_fp6: wgrad_overwrite[1] (b1) is True but bgrad_into_main_grad=False: b1's gradient is returned "
            "through autograd, not stored into main_grad (pass False for b1)."
        )
    return flags


def _check_overwrite_buffers(flags, w1, b1, w2, fc1_layouts: str, fc2_layouts: str) -> None:
    """Each ``True`` of ``wgrad_overwrite`` stores into the ``main_grad`` of a parameter whose gradient goes there: a
    bf16 contiguous buffer (``gemm_fp6_out_impl`` writes bf16 only), 16-byte aligned for a weight whose wgrad GEMM is
    planned off AITER's layout (the readers there store with 16-byte accesses; the switch's path adds instead). The
    address is not read while compiling (``data_ptr()`` is not available on a traced tensor); the GEMM raises at runtime."""
    wgrad_layouts = (fc1_layouts.split(",")[2], "aiter", fc2_layouts.split(",")[2])
    for index, (name, param) in enumerate((("w1", w1), ("b1", b1), ("w2", w2))):
        if not flags[index]:
            continue
        if param is None or not param.requires_grad:
            raise ValueError(
                f"mlp_fp6: wgrad_overwrite[{index}] is True but {name} has no gradient to store "
                f"({'it is None' if param is None else 'it does not require one'})."
            )
        main_grad = param.main_grad
        if main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous():
            raise ValueError(
                f"mlp_fp6: wgrad_overwrite[{index}] is True but {name}.main_grad is a {main_grad.dtype} "
                f"{'contiguous' if main_grad.is_contiguous() else 'non-contiguous'} buffer: a store needs a bf16 "
                "contiguous one (accumulate into any other)."
            )
        if (
            wgrad_layouts[index] != "aiter"
            and not torch.compiler.is_compiling()
            and main_grad.data_ptr() % 16
        ):
            raise ValueError(
                f"mlp_fp6: wgrad_overwrite[{index}] is True but {name}.main_grad is not 16-byte aligned, which the "
                f"{wgrad_layouts[index]!r} wgrad layout needs for a store (accumulate into it instead)."
            )


def _check_operands(x, w1, b1, w2, b2) -> None:
    for name, tensor in (("x", x), ("w1", w1), ("w2", w2), ("b1", b1), ("b2", b2)):
        if tensor is None:
            continue
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"mlp_fp6 operands must be bf16, got {name}={tensor.dtype}.")
        if tensor.device != x.device:
            raise ValueError(
                f"mlp_fp6 operands must share one device, got x on {x.device} and {name} on {tensor.device}."
            )
    problem = mlp_fp6_shape_error(x, w1, w2)
    if problem is not None:
        raise ValueError(f"mlp_fp6: {problem}.")
    for name, bias, width in (("b1", b1, w1.shape[0]), ("b2", b2, w2.shape[0])):
        if bias is not None and tuple(bias.shape) != (width,):
            raise ValueError(f"mlp_fp6: {name} must have shape ({width},), got {tuple(bias.shape)}.")


def mlp_fp6(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    b2: Optional[torch.Tensor] = None,
    config: Optional[Float6QuantConfig] = None,
    *,
    triton_colsum: bool = False,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[Tuple[bool, bool, bool]] = None,
    bgrad_into_main_grad: bool = True,
) -> torch.Tensor:
    """MLP ``gelu_tanh(x @ w1.T + b1) @ w2.T + b2`` with MXFP6 GEMMs, supporting autograd.

    Both linears run as ``gemm_fp6`` does (MXFP6 E2M3 operands, per-1x32 E8M0 scales, a 32-point Hadamard rotation
    along each GEMM's contraction axis; the backward GEMMs in the formats ``config`` gives them), with the bias and
    the tanh GELU between them applied inside the packer that writes fc2's operand (module docstring). gfx950 only.

    Every option after ``config`` is keyword-only, so an option added later cannot rebind a positional caller.

    Args:
        x: Input, ``[M, K]``, bf16.
        w1: fc1 weight, ``[F, K]`` (a ``torch.nn.Linear`` weight), bf16.
        b1: fc1 bias, ``[F]``, bf16, or ``None``.
        w2: fc2 weight, ``[H, F]``, bf16.
        b2: fc2 bias, ``[H]``, bf16, or ``None``; added to the result outside the fused kernels.
        config: :class:`Float6QuantConfig` of both linears; ``None`` means the default. Its ``default_backend`` set to
            ``BackendType.FLYDSL_HYBRID`` runs the MXFP6 GEMMs on the hybrid backend, in the tilescale layout where it
            reads one (an MXFP4 dgrad / wgrad GEMM is not an MXFP6 one: it has its own layout). Its
            ``fprop_weight_format=Format.E2M1_X2`` (with ``dgrad_format`` and ``wgrad_format`` ``E2M1_X2``) runs the
            A6W4 recipe (module docstring); the options below that name ``main_grad`` are refused for it.
        triton_colsum: finish fc1's bias gradient with one Triton column sum of the packer's partials instead of
            ``.sum(0).to(bf16)`` (two eager kernels); the same fp32 sums in another order. The A6W4 branch accepts it
            and changes nothing: its dGELU pack already finishes the bias gradient.
        fuse_bgrad_accum_pattern: ``"megatron"`` sends the gradients of ``w1``, ``w2`` and ``b1`` (each that requires
            one) to their ``main_grad`` (each must carry ``main_grad`` and ``grad_added_to_main_grad``) and returns a
            placeholder for it; see the module docstring for the accumulate and the overwrite modes. ``None`` (the
            default) returns the gradients normally. Refused under the A6W4 recipe.
        wgrad_overwrite: ``(w1, b1, w2)``, only with ``fuse_bgrad_accum_pattern="megatron"``: per parameter, ``True``
            stores its gradient into ``main_grad`` with beta = 0 (a bf16 contiguous buffer, replaced), ``False`` adds
            it. ``None`` (the default) lets ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` and the buffer decide, as for
            ``gemm_fp6``. The caller may set ``grad_added_to_main_grad`` before the call (the op then only checks it), and
            detects a weight used twice in one step; each distinct tuple compiles once under ``torch.compile``. With
            ``bgrad_into_main_grad=False`` the ``b1`` entry must be ``False`` (a ``True`` is refused).
        bgrad_into_main_grad: only with ``fuse_bgrad_accum_pattern="megatron"`` (``False`` is refused without it).
            ``True`` (the default) sends ``b1``'s gradient to ``b1.main_grad`` with the weights'. ``False`` returns it
            through autograd as ``b1``'s normal bf16 ``.grad``, for the framework's hook to add: ``b1`` then needs no
            ``main_grad`` and no ``grad_added_to_main_grad``, nothing is reported to ``core.grad_ownership`` for it, and
            ``w1`` and ``w2`` behave as before. A framework that routes small gradients to ``main_grad`` only when
            configured to (Megatron's small-grads option) passes its setting straight through.

    M, K, F and H must each be a multiple of 256: each is an output dimension of one of the six GEMMs. The A6W4
    recipe needs M, F and H multiples of 256 and K and F multiples of 1024, contiguous operands, and does not pad M.

    Returns:
        ``[M, H]`` tensor in bf16.

    Example::

        >>> x = torch.randn(8192, 3072, device="cuda", dtype=torch.bfloat16)
        >>> w1 = torch.randn(12288, 3072, device="cuda", dtype=torch.bfloat16)
        >>> b1 = torch.zeros(12288, device="cuda", dtype=torch.bfloat16)
        >>> w2 = torch.randn(3072, 12288, device="cuda", dtype=torch.bfloat16)
        >>> out = mlp_fp6(x, w1, b1, w2)  # [8192, 3072]
    """
    if config is None:
        config = Float6QuantConfig()
    if not isinstance(config, Float6QuantConfig):
        raise TypeError(f"config must be a Float6QuantConfig, got {type(config).__name__}")
    if config.granularity != ScalingGranularity.MX_BLOCKWISE:
        raise ValueError(f"Unsupported MXFP6 ScalingGranularity: {config.granularity}")
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )
    a6w4 = mxfp6_fprop_is_a6w4(config)
    if a6w4:
        _refuse_a6w4_main_grad_arguments(fuse_bgrad_accum_pattern, wgrad_overwrite)
    _check_bgrad_into_main_grad(bgrad_into_main_grad, fuse_bgrad_accum_pattern)
    wgrad_overwrite = _check_wgrad_overwrite(wgrad_overwrite, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
    if a6w4:
        return _mlp_fp6_a6w4(x, w1, b1, w2, b2, config)
    _check_operands(x, w1, b1, w2, b2)
    supported, reason = check_mxfp6_support(x.device)
    if not supported:
        raise RuntimeError(reason)

    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    fc1 = mxfp6_linear_plan(m, f, k, trans_a=False, trans_b=True, config=config, device=x.device)
    fc2 = mxfp6_linear_plan(m, h, f, trans_a=False, trans_b=True, config=config, device=x.device)
    fc1_layouts, fc2_layouts = join_mlp_fp6_layouts(fc1), join_mlp_fp6_layouts(fc2)
    default_backend = None if config.default_backend is None else config.default_backend.value

    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, w1, b1, w2)):
        claimed = _claim_main_grads(w1, b1, w2, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
        try:
            if wgrad_overwrite is not None:
                _check_overwrite_buffers(wgrad_overwrite, w1, b1, w2, fc1_layouts, fc2_layouts)
            out = FP6MLPMXFunction.apply(
                x,
                w1,
                b1,
                w2,
                fc1_layouts,
                fc2_layouts,
                default_backend,
                triton_colsum,
                fuse_bgrad_accum_pattern,
                wgrad_overwrite,
                bgrad_into_main_grad,
            )
        except Exception:
            # a refused call leaves nothing marked: the caller may fall back to another path with these parameters
            _release_main_grad_claims(claimed)
            raise
    else:
        out = mlp_fp6_fwd_impl(x, w1, b1, w2, fc1_layouts, fc2_layouts, False, default_backend)[0]
    return out if b2 is None else out + b2
