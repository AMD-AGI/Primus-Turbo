###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 MLP with the attention half of a single block's out-projection, ``mlp_proj_fp6``, with autograd.

``mlp_proj_fp6`` is ``linear(cat([o, gelu_tanh(linear(x, w1, b1))]), cat([w_o, w_2], 1), b_out)`` -- a transformer single
block's MLP and the out-projection over the attention output next to the MLP's activation -- without either
concatenation. The out-projection's weight is taken as its two column blocks: ``w_o`` multiplies ``o`` and ``w_2``
multiplies the activation, so the projection is the sum of two MXFP6 GEMMs. The bias and the tanh GELU between fc1 and the projection
are folded into the packer that writes the activation's operand (the ``BIAS_GELU`` prologue of
``quantize_mxfp6_fused_dual``), as in ``mlp_fp6``, so the activation never exists as a bf16 tensor, and the
concatenated ``[o | act]`` never exists either: the full-width pack it would need is replaced by one pack of ``o`` and the
fused pack of the activation. ``x`` is packed outside the op's custom-op body, with the packer calls ``gemm_fp6`` makes,
so that a compiler shares the pack with another linear of ``x`` (the fused q/k/v projection of a single block) instead of
packing it twice. Backward reads fc1's output once with the incoming gradient (``BIAS_GELU_BACKWARD``), packs
the gradient of the output once for the dgrad and wgrad of both halves, and returns fc1's bias gradient from the packer's
column sums. The GEMMs, the packers and their layouts are those of ``gemm_fp6`` (``mxfp6_linear_plan`` for each of the
three linears), so every ``Float6QuantConfig`` setting applies as it does to the unfused chain. ``kernels/gemm/
mlp_proj_fp6_impl.py`` has the composition.

Where it differs from ``gemm_fp6`` -> bias -> GELU -> cat -> ``gemm_fp6``:

* everything ``mlp_fp6`` differs in (the packer's GELU rounding, the summation order of fc1's bias gradient);
* the K split: the projection's contraction over ``Ko + F`` is two GEMMs each rounded to bf16 and summed, not one
  accumulation, so the output is not bit-identical to the unfused chain's; the two weight gradients come back as two
  tensors (the column blocks of the unfused chain's one gradient), so neither a copy of a weight half nor a
  concatenation of gradients is needed;
* ``b_out`` is added to the result outside the autograd function (as ``gemm_fp6``'s callers add a linear's bias), so
  a compiler keeps fusing it with the consumer of the output.

What equals the unfused chain bit for bit: the gradients of ``o``, ``w_o`` and ``b_out``, which are computed from
operands both chains share (``o``, ``w_o`` and the incoming gradient). What does not have to: the output (the K split),
the gradient of ``w_2`` (it is computed from the activation the packer evaluates, as in the first bullet), the gradient
of ``b1`` (its summation order) and, through fc1's output gradient, those of ``x`` and ``w1``. Their error against an
fp32 reference is at most 1.10 times the unfused chain's (checked on gfx950 in ``tests/pytorch/ops/test_mlp_proj_fp6.py``);
the host tests, whose packers are the reference ones, compare the gradients for equality (``b1``'s up to its summation
order).
"""

from typing import Optional

import torch

from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    ScalingGranularity,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_linear_plan
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import join_mlp_fp6_layouts
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl import (
    mlp_proj_fp6_bwd_impl,
    mlp_proj_fp6_fwd_impl,
    mlp_proj_fp6_pack_x,
    mlp_proj_fp6_pair_pack_error,
    mlp_proj_fp6_shape_error,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
)

__all__ = ["mlp_proj_fp6"]


class FP6MLPProjMXFunction(torch.autograd.Function):
    """``out_m + out_o`` of ``mlp_proj_fp6_fwd_impl``: the single block's out-projection of ``cat([o, act])``. The
    sum is the function's one output, so its gradient is both halves' output gradient. ``x`` is packed here, not inside
    the op (``mlp_proj_fp6_pack_x``), so that a compiler can share the pack with another linear of ``x``. Saves ``y1``
    (fc1's output, no bias) and the packs the backward GEMMs read; backward returns all of ``x``, ``w1``, ``b1``, ``o``,
    ``w_o`` and ``w_2``'s gradients (the GEMMs for a gradient nothing asks for still run)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: Optional[torch.Tensor],
        o: torch.Tensor,
        w_o: torch.Tensor,
        w_2: torch.Tensor,
        fc1_layouts: str,
        fc2_layouts: str,
        proj_layouts: str,
        default_backend: Optional[int],
        merged_act_pack: bool,
        triton_colsum: bool = False,
    ):
        x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, fc1_layouts, True)
        out_m, out_o, y1, *saved = mlp_proj_fp6_fwd_impl(
            x_row,
            x_row_s,
            w1,
            b1,
            w_2,
            o,
            w_o,
            fc1_layouts,
            fc2_layouts,
            proj_layouts,
            True,
            default_backend,
            merged_act_pack,
        )
        ctx.save_for_backward(y1, x_col, x_col_s, *saved, b1)
        ctx.layouts = (fc1_layouts, fc2_layouts, proj_layouts)
        ctx.k, ctx.ko = x.shape[1], o.shape[1]  # the blobs carry no shape
        ctx.default_backend = default_backend
        ctx.triton_colsum = triton_colsum
        return out_m + out_o

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        y1, x_col, x_col_s, *saved, b1 = ctx.saved_tensors
        fc1_layouts, fc2_layouts, proj_layouts = ctx.layouts
        if grad_out.dtype != torch.bfloat16:
            grad_out = grad_out.to(torch.bfloat16)
        want_b1_grad = b1 is not None and ctx.needs_input_grad[2]
        grad_x, grad_w1, grad_b1, grad_o, grad_w_o, grad_w_2 = mlp_proj_fp6_bwd_impl(
            grad_out.contiguous(),
            y1,
            x_col,
            x_col_s,
            *saved,
            b1,
            fc1_layouts,
            fc2_layouts,
            proj_layouts,
            ctx.k,
            ctx.ko,
            want_b1_grad,
            ctx.default_backend,
            ctx.triton_colsum,
        )
        return (
            grad_x,
            grad_w1,
            grad_b1 if want_b1_grad else None,
            grad_o,
            grad_w_o,
            grad_w_2,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _check_operands(x, w1, b1, o, w_o, w_2, b_out) -> None:
    for name, tensor in (
        ("x", x),
        ("w1", w1),
        ("o", o),
        ("w_o", w_o),
        ("w_2", w_2),
        ("b1", b1),
        ("b_out", b_out),
    ):
        if tensor is None:
            continue
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"mlp_proj_fp6 operands must be bf16, got {name}={tensor.dtype}.")
        if tensor.device != x.device:
            raise ValueError(
                f"mlp_proj_fp6 operands must share one device, got x on {x.device} and {name} on {tensor.device}."
            )
    problem = mlp_proj_fp6_shape_error(x, w1, o, w_o, w_2)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6: {problem}.")
    for name, bias, width in (("b1", b1, w1.shape[0]), ("b_out", b_out, w_o.shape[0])):
        if bias is not None and tuple(bias.shape) != (width,):
            raise ValueError(f"mlp_proj_fp6: {name} must have shape ({width},), got {tuple(bias.shape)}.")


def mlp_proj_fp6(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    w_2: torch.Tensor,
    b_out: Optional[torch.Tensor] = None,
    config: Optional[Float6QuantConfig] = None,
    *,
    merged_act_pack: bool = False,
    triton_colsum: bool = False,
) -> torch.Tensor:
    """``o @ w_o.T + gelu_tanh(x @ w1.T + b1) @ w_2.T + b_out`` with MXFP6 GEMMs, supporting autograd: the linear of
    ``cat([o, gelu_tanh(x @ w1.T + b1)], dim=1)`` over ``cat([w_o, w_2], dim=1)``, without either concatenation.

    All three linears run as ``gemm_fp6`` does (MXFP6 E2M3 operands, per-1x32 E8M0 scales, a 32-point Hadamard rotation
    along each GEMM's contraction axis; the backward GEMMs in the formats ``config`` gives them), with the bias and the
    tanh GELU applied inside the packer that writes the activation's operand (module docstring). gfx950 only.

    Args:
        x: Input of the MLP, ``[M, K]``, bf16.
        w1: fc1 weight, ``[F, K]`` (a ``torch.nn.Linear`` weight), bf16.
        b1: fc1 bias, ``[F]``, bf16, or ``None``.
        o: The second input of the projection (a single block's attention output), ``[M, Ko]``, bf16.
        w_o: The out-projection's weight over ``o``, ``[H, Ko]``, bf16 (the first ``Ko`` columns of a ``torch.nn.Linear``
            weight over the concatenated width).
        w_2: The out-projection's weight over the MLP's activation, ``[H, F]``, bf16 (its last ``F`` columns). Both
            weights are read in place, so hold them as two parameters: no copy of either is made.
        b_out: Out-projection bias, ``[H]``, bf16, or ``None``; added to the result outside the fused kernels.
        config: :class:`Float6QuantConfig` of all three linears; ``None`` means the default.
        merged_act_pack: Pack ``o`` in the launch that packs the activation (``quantize_mxfp6_pair_dual``, one FlyDSL
            kernel reading ``o`` and fc1's output once, writing the blobs of the two packers it replaces, equal byte for
            byte except the row-pack code bytes of a group that holds several infinities) instead of in
            a launch of its own. Applies to the training forward only: a call that needs no backward (grad disabled, or
            nothing requires grad) packs ``o`` and the activation separately, as without the option, and is never
            refused for it. For the training forward it needs the attention half and fc2 to read their activation
            operand in the layouts that packer writes (an MXFP6 tilescale forward with an MXFP4 backward: the
            ``flydsl_hybrid`` plan with ``dgrad_format`` and ``wgrad_format`` set to ``Format.E2M1_X2``, the MXFP4
            format) and M / 256 even and at least 4; refused with an error otherwise.
        triton_colsum: finish fc1's bias gradient with one Triton column sum of the packer's partials instead of
            ``.sum(0).to(bf16)`` (two eager kernels); the same fp32 sums in another order.

    Every option after ``config`` is keyword-only. M, K, F, H and Ko must each be a multiple of 256: each is an output
    dimension of one of the GEMMs.

    Returns:
        ``[M, H]`` tensor in bf16.

    Example::

        >>> x = torch.randn(8192, 3072, device="cuda", dtype=torch.bfloat16)
        >>> o = torch.randn(8192, 3072, device="cuda", dtype=torch.bfloat16)
        >>> w1 = torch.randn(12288, 3072, device="cuda", dtype=torch.bfloat16)
        >>> b1 = torch.zeros(12288, device="cuda", dtype=torch.bfloat16)
        >>> w_o = torch.randn(3072, 3072, device="cuda", dtype=torch.bfloat16)
        >>> w_2 = torch.randn(3072, 12288, device="cuda", dtype=torch.bfloat16)
        >>> out = mlp_proj_fp6(x, w1, b1, o, w_o, w_2)  # [8192, 3072]
    """
    if config is None:
        config = Float6QuantConfig()
    if not isinstance(config, Float6QuantConfig):
        raise TypeError(f"config must be a Float6QuantConfig, got {type(config).__name__}")
    if config.granularity != ScalingGranularity.MX_BLOCKWISE:
        raise ValueError(f"Unsupported MXFP6 ScalingGranularity: {config.granularity}")
    _check_operands(x, w1, b1, o, w_o, w_2, b_out)
    supported, reason = check_mxfp6_support(x.device)
    if not supported:
        raise RuntimeError(reason)

    m, k = x.shape
    f, h, ko = w1.shape[0], w_o.shape[0], o.shape[1]
    fc1 = mxfp6_linear_plan(m, f, k, trans_a=False, trans_b=True, config=config, device=x.device)
    fc2 = mxfp6_linear_plan(m, h, f, trans_a=False, trans_b=True, config=config, device=x.device)
    proj = mxfp6_linear_plan(m, h, ko, trans_a=False, trans_b=True, config=config, device=x.device)
    fc1_layouts, fc2_layouts, proj_layouts = (join_mlp_fp6_layouts(p) for p in (fc1, fc2, proj))
    default_backend = None if config.default_backend is None else config.default_backend.value

    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, w1, b1, o, w_o, w_2)):
        if merged_act_pack:  # only the training forward merges the packs, so only it can be refused for it
            problem = mlp_proj_fp6_pair_pack_error(m, f, ko, fc2_layouts, proj_layouts)
            if problem is not None:
                raise ValueError(f"mlp_proj_fp6: merged_act_pack is not available: {problem}.")
        out = FP6MLPProjMXFunction.apply(
            x,
            w1,
            b1,
            o,
            w_o,
            w_2,
            fc1_layouts,
            fc2_layouts,
            proj_layouts,
            default_backend,
            merged_act_pack,
            triton_colsum,
        )
    else:
        x_row, x_row_s, _, _ = mlp_proj_fp6_pack_x(x, fc1_layouts, False)
        out_m, out_o = mlp_proj_fp6_fwd_impl(
            x_row,
            x_row_s,
            w1,
            b1,
            w_2,
            o,
            w_o,
            fc1_layouts,
            fc2_layouts,
            proj_layouts,
            False,
            default_backend,
            merged_act_pack,
        )[:2]
        out = out_m + out_o
    return out if b_out is None else out + b_out
