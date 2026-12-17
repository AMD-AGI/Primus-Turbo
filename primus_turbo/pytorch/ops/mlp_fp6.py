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
``default_backend``; the op takes the GEMM layouts from the plans alone. ``kernels/gemm/mlp_fp6_impl.py`` has the
composition.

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
"""

from typing import Optional

import torch

from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    ScalingGranularity,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_linear_plan
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import (
    join_mlp_fp6_layouts,
    mlp_fp6_bwd_impl,
    mlp_fp6_fwd_impl,
    mlp_fp6_shape_error,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
)
from primus_turbo.pytorch.ops.gemm_fp6 import _wgrad_overwrite_enabled
from primus_turbo.pytorch.ops.utils import _setup_fused_grad_accum

__all__ = ["mlp_fp6"]


class FP6MLPMXFunction(torch.autograd.Function):
    """``fc2(gelu_tanh(fc1(x) + b1))`` on MXFP6 operands. Saves ``y1`` (fc1's output, no bias) and the packs the
    backward GEMMs read; backward returns all of ``x``, ``w1``, ``b1`` and ``w2``'s gradients (the GEMMs for a
    gradient nothing asks for still run).

    With ``fuse_bgrad_accum_pattern="megatron"`` the gradient of each of ``w1``, ``w2`` and ``b1`` that requires one
    goes to its ``main_grad`` and autograd gets a placeholder for it (module docstring). The weights are then saved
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
        fuse_bgrad_accum_pattern: Optional[str] = None,
    ):
        out, *saved = mlp_fp6_fwd_impl(x, w1, b1, w2, fc1_layouts, fc2_layouts, True, default_backend)
        fuse = fuse_bgrad_accum_pattern is not None
        ctx.fuse_w1 = fuse and w1.requires_grad
        ctx.fuse_w2 = fuse and w2.requires_grad
        ctx.fuse_b1 = fuse and b1 is not None and b1.requires_grad
        ctx.save_for_backward(*saved, b1, w1 if ctx.fuse_w1 else None, w2 if ctx.fuse_w2 else None)
        ctx.layouts = (fc1_layouts, fc2_layouts)
        ctx.k = x.shape[1]  # the blobs carry no shape
        ctx.default_backend = default_backend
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
        grad_x, grad_w1, grad_b1, grad_w2 = mlp_fp6_bwd_impl(
            grad_out.contiguous(),
            *saved,
            b1,
            fc1_layouts,
            fc2_layouts,
            ctx.k,
            want_b1_grad,
            ctx.default_backend,
            w1_main_grad,
            w2_main_grad,
            b1_main_grad,
            w1_main_grad is not None and _wgrad_overwrite_enabled(w1_main_grad, fc1_layouts.split(",")[2]),
            w2_main_grad is not None and _wgrad_overwrite_enabled(w2_main_grad, fc2_layouts.split(",")[2]),
            b1_main_grad is not None and _wgrad_overwrite_enabled(b1_main_grad),
        )
        # A parameter whose gradient went to main_grad still gets one, which Megatron's hook drops unread
        if w1_main_grad is not None:
            grad_w1 = torch.empty_like(w1)
        if w2_main_grad is not None:
            grad_w2 = torch.empty_like(w2)
        if b1_main_grad is not None:
            grad_b1 = torch.empty_like(b1)
        return grad_x, grad_w1, grad_b1 if want_b1_grad else None, grad_w2, None, None, None, None


def _claim_main_grads(w1, b1, w2, fuse_bgrad_accum_pattern: Optional[str]) -> None:
    """For ``fuse_bgrad_accum_pattern="megatron"``: check that each of ``w1``, ``b1`` and ``w2`` that requires a
    gradient carries a ``main_grad`` of its own shape on its own device (``_setup_fused_grad_accum``, the check
    ``gemm_fp6`` makes) and mark it ``grad_added_to_main_grad``, so the framework's hook does not add the placeholder."""
    if fuse_bgrad_accum_pattern is None:
        return
    for name, param in (("w1", w1), ("b1", b1), ("w2", w2)):
        if param is None or not param.requires_grad:
            continue
        _setup_fused_grad_accum(param, fuse_bgrad_accum_pattern)
        if param.main_grad.device != param.device:
            raise ValueError(
                f"mlp_fp6: {name}.main_grad must be on {name}'s device {param.device}, got {param.main_grad.device}."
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
    fuse_bgrad_accum_pattern: Optional[str] = None,
) -> torch.Tensor:
    """MLP ``gelu_tanh(x @ w1.T + b1) @ w2.T + b2`` with MXFP6 GEMMs, supporting autograd.

    Both linears run as ``gemm_fp6`` does (MXFP6 E2M3 operands, per-1x32 E8M0 scales, a 32-point Hadamard rotation
    along each GEMM's contraction axis; the backward GEMMs in the formats ``config`` gives them), with the bias and
    the tanh GELU between them applied inside the packer that writes fc2's operand (module docstring). gfx950 only.

    Args:
        x: Input, ``[M, K]``, bf16.
        w1: fc1 weight, ``[F, K]`` (a ``torch.nn.Linear`` weight), bf16.
        b1: fc1 bias, ``[F]``, bf16, or ``None``.
        w2: fc2 weight, ``[H, F]``, bf16.
        b2: fc2 bias, ``[H]``, bf16, or ``None``; added to the result outside the fused kernels.
        config: :class:`Float6QuantConfig` of both linears; ``None`` means the default.
        fuse_bgrad_accum_pattern: ``"megatron"`` sends the gradients of ``w1``, ``w2`` and ``b1`` (each that requires
            one) to their ``main_grad`` (each must carry ``main_grad`` and ``grad_added_to_main_grad``) and returns a
            placeholder for it; see the module docstring for the accumulate and the overwrite modes. ``None`` (the
            default) returns the gradients normally.

    M, K, F and H must each be a multiple of 256: each is an output dimension of one of the six GEMMs.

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
        _claim_main_grads(w1, b1, w2, fuse_bgrad_accum_pattern)
        out = FP6MLPMXFunction.apply(
            x, w1, b1, w2, fc1_layouts, fc2_layouts, default_backend, fuse_bgrad_accum_pattern
        )
    else:
        out = mlp_fp6_fwd_impl(x, w1, b1, w2, fc1_layouts, fc2_layouts, False, default_backend)[0]
    return out if b2 is None else out + b2
