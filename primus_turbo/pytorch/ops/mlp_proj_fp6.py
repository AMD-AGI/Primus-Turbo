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

Gradient accumulation into ``main_grad``: with ``fuse_bgrad_accum_pattern="megatron"`` the gradients of ``w1``,
``w_o``, ``w_2`` and ``b1`` (each that requires one) are written into the parameter's ``main_grad`` -- the buffer a
framework such as Megatron accumulates into, usually a view of one flat gradient buffer -- instead of being returned, and
autograd gets a placeholder for each. This is ``mlp_fp6``'s path (``ops/mlp_fp6.py`` has the full account: the
accumulate and overwrite modes, ``wgrad_overwrite``, ``bgrad_into_main_grad``, the claim) with the attention half's
weight added; ``wgrad_overwrite`` is ``(w1, b1, w_o, w_2)``. ``x``'s and ``o``'s gradients are returned as usual, and
so is ``b_out``'s (the gradient of the add outside the function). The backward op returns the packs the wgrad GEMMs
read instead of the weight gradients, and one ``mxfp6_wgrad_into_`` call per weight writes each (one mutated
buffer per op, so that a compiler reinplaces each without cloning the flat buffer), ``mlp_fp6_bgrad_into_`` writes ``b1``'s.

``w_2=None`` is the unsplit form: ``w_o`` is then the out-projection's whole weight ``[H, Ko + F]``, ``cat([w_o, w_2], 1)``
itself, and the projection is one GEMM over Ko + F instead of two over Ko and F. The A6W4 recipe
(``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)``) takes
only this form; the A6W6 recipe takes both, the split one by default and this one as the opt-in joined form (below).
``kernels/gemm/mlp_proj_fp6_a6w4_impl.py`` has the A6W4 composition, its numerics and its operand rules. Where its branch
differs from the A6W6 one:

* ``w_2`` must be ``None`` and ``w_o`` is ``[H, Ko + F]``; the weight gradient comes back as one ``[H, Ko + F]`` tensor (its
  first ``Ko`` columns are the attention half's) and ``grad_o`` is a column view of the projection's input gradient;
* the pre-activation saved for backward is the biased one, ``bf16(bf16(x @ w1.T) + b1)``, not ``y1``: the dGELU pack that
  makes fc1's output gradient takes no bias input;
* fc1's bias gradient is the dGELU pack's column sum, accumulated with f32 atomics: not deterministic run to run (a few
  elements differ in the last bf16 place between two calls); ``triton_colsum`` is accepted and changes nothing;
* ``merged_act_pack=True`` packs ``[o | activation]`` in one launch, ``False`` in one launch per leg (the same bytes);
* ``fuse_bgrad_accum_pattern`` and ``wgrad_overwrite`` are refused: the A6W4 branch returns the weight gradients, as
  ``gemm_fp6`` does under this recipe;
* M and H must be multiples of 256 and K, F and Ko multiples of 1024; no ``mxfp6_linear_plan`` is made for it;
* ``w1`` and ``w_o`` may be pre-quantized weights (``MXFP6A6W4PrequantizedWeight``: the packs of an FSDP2 gather or of the planes
  of a flat bucket, ``ops/mxfp6_prequant.py``), both or neither: the op then packs no weight and returns the bytes it returns for the
  bf16 weights the packs were made from (a mix of one pre-quantized and one bf16 weight raises ``NotImplementedError``).

The A6W6 recipe's unsplit form (``w_2=None``, ``kernels/gemm/mlp_proj_fp6_joined_impl.py``: composition, numerics, operand
rules) is the joined consumer of the A6W6 kernel set (``A6W6KernelSet(merged_legs=True)``): ``[o | gelu_tanh(y1 + b1)]`` is
packed as ONE operand (one launch of ``quantize_mxfp6_pair_dual(joined=True)`` when the projection's plan reads its activation
in ``MXFP6_PAIR_LAYOUTS`` and the shape fits that packer, else the joined packer's two launches, tilescale layouts) and the
projection is one GEMM over K = Ko + F. The split form (``w_2`` given) is unchanged and stays the default. Where the unsplit
A6W6 form differs from the split one:

* the forward output is one fp32 accumulation over Ko + F rounded once to bf16, where the split form rounds its two partial
  sums to bf16 and adds them; nothing else of the forward differs (the same quantization of every operand);
* the weight gradient is one ``[H, Ko + F]`` tensor (its first ``Ko`` columns are the attention half's) and ``grad_o`` is a
  column view of the projection's input gradient, as in the A6W4 branch;
* ``fuse_bgrad_accum_pattern`` / ``wgrad_overwrite`` / ``bgrad_into_main_grad`` work as for the split form (``wgrad_overwrite`` is
  ``(w1, b1, w_o, w_2)`` with ``False`` for the ``w_2`` that does not exist): the gradients of ``w1``, ``w_o`` and ``b1`` go to their
  ``main_grad``; a pre-quantized weight (``MXFP6PrequantizedWeight``) is taken for ``w1`` (``[F, K]`` planes) and for ``w_o`` (the
  whole ``[H, Ko + F]`` planes);
* the projection's plan must have tilescale layouts and M, K, F, H and Ko multiples of 256 (a ``ValueError`` names the layout
  or the shape otherwise: the aiter layout has no joined pack). Only the FLYDSL_HYBRID backend reads the tilescale layouts,
  and the default config plans AITER's layout, so the unsplit A6W6 form needs ``Float6QuantConfig(default_backend=
  BackendType.FLYDSL_HYBRID)`` and no other backend pinned (``set_gemm_backend``, ``PRIMUS_TURBO_GEMM_BACKEND``; the MXFP4
  backward is not needed: it only lets the pack take one launch), with autotune off (``set_auto_tune``,
  ``PRIMUS_TURBO_AUTO_TUNE``, an MXFP6 autotune request), because under autotune the plan takes the tilescale layouts only
  where the hybrid wins its race;
  ``merged_act_pack`` has no effect (that form does not read
  it, and already packs ``[o | act]`` in one launch whenever the plan has the pair layouts and the shape fits, in two
  launches otherwise).

**``x`` as a ``PendingActivation``** (``linear_act_fp6``'s ``act``): ``linear_act_fp6`` returns ``(head, act)`` with the first linear's
pre-activation pending, and ``mlp_proj_fp6(act, None, None, o, w_o, None)`` is the projection over ``cat([o, gelu_tanh(act)])``
with the producer somewhere else: ``w1`` and ``b1`` must be ``None`` (the producer applied them), ``w_2`` is ``None`` and
``w_o`` is the whole ``[H, Ko + F]`` weight. The activation is applied inside this op's input pack, so it is never written,
and the gradient this op returns for ``act`` (a column view of its input gradient, wrapped as the activation's gradient
carrier) goes to the producer, whose gradient pack applies the GELU's derivative. Under the A6W4 recipe the ops of this branch are
the consumer half of the one above (``mlp_proj_fp6_a6w4_act_{fwd,bwd}_impl``); every refusal of the A6W4 branch applies, and ``w_o`` may be a
pre-quantized weight (``MXFP6A6W4PrequantizedWeight``: the op then packs no weight and returns the bytes it returns for the bf16 weight the
packs were made from; ``mlp_proj_fp6_a6w4_act_planes_{fwd,bwd}_impl``). Under
the A6W6 recipe it is the joined consumer (``mlp_proj_fp6_joined_act_{fwd,bwd}_impl``): the producer's GEMM adds no bias, so the
``PendingActivation`` carries ``b1`` and this op's joined pack adds it with the GELU (the call's ``b1`` stays ``None``), the
pre-activation is read in place from the producer's output at its row stride, and ``fuse_bgrad_accum_pattern`` /
``wgrad_overwrite`` (``w_o`` only) and a pre-quantized ``w_o`` work as in the unsplit form, where ``merged_act_pack`` also has no
effect (that form does not read it, and already packs ``[o | act]`` in one launch whenever the plan has the pair layouts and the
shape fits, in two launches otherwise). A pending activation of another recipe,
of another kind or with a bias the recipe does not take is refused (``core/pending_activation.py``).
"""

from typing import Optional, Tuple, Union

import torch

from primus_turbo.common import envs
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    ScalingGranularity,
    mxfp6_fprop_is_a6w4,
)
from primus_turbo.pytorch.core.pending_activation import PendingActivation
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import (
    A6W6KernelSet,
    joined_pack_error,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    mxfp6_a6w4_plan,
    mxfp6_linear_plan,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import (
    join_mlp_fp6_layouts,
    mlp_fp6_bgrad_into_,
    mxfp6_wgrad_into_,
)
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl import (
    mlp_proj_fp6_a6w4_act_bwd_impl,
    mlp_proj_fp6_a6w4_act_fwd_impl,
    mlp_proj_fp6_a6w4_act_shape_error,
    mlp_proj_fp6_a6w4_bwd_impl,
    mlp_proj_fp6_a6w4_fwd_impl,
    mlp_proj_fp6_a6w4_shape_error,
)
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl import (
    mlp_proj_fp6_bwd_impl,
    mlp_proj_fp6_fwd_impl,
    mlp_proj_fp6_pack_x,
    mlp_proj_fp6_pair_pack_error,
    mlp_proj_fp6_shape_error,
    mlp_proj_fp6_shares_grad_pack,
)
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_joined_impl import (
    mlp_proj_fp6_joined_act_bwd_impl,
    mlp_proj_fp6_joined_act_fwd_impl,
    mlp_proj_fp6_joined_act_shape_error,
    mlp_proj_fp6_joined_bwd_impl,
    mlp_proj_fp6_joined_fwd_impl,
    mlp_proj_fp6_joined_shape_error,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
)
from primus_turbo.pytorch.ops.utils import (
    _main_grad_placeholder,
    _release_main_grad_claims,
    _setup_fused_grad_accum,
)

__all__ = ["mlp_proj_fp6"]


class FP6MLPProjMXFunction(torch.autograd.Function):
    """``out_m + out_o`` of ``mlp_proj_fp6_fwd_impl``: the single block's out-projection of ``cat([o, act])``. The
    sum is the function's one output, so its gradient is both halves' output gradient. ``x`` is packed here, not inside
    the op (``mlp_proj_fp6_pack_x``), so that a compiler can share the pack with another linear of ``x``. Saves ``y1``
    (fc1's output, no bias) and the packs the backward GEMMs read; backward returns all of ``x``, ``w1``, ``b1``, ``o``,
    ``w_o`` and ``w_2``'s gradients (the GEMMs for a gradient nothing asks for still run).

    With ``fuse_bgrad_accum_pattern="megatron"`` the gradient of each of ``w1``, ``w_o``, ``w_2`` and ``b1`` that
    requires one goes to its ``main_grad`` and autograd gets a placeholder for it (module docstring); with
    ``bgrad_into_main_grad=False`` ``b1``'s is returned as usual instead. The weights are then saved for backward to
    reach their ``main_grad``: that is a view of a shared gradient buffer, and saving the view itself would trip the
    version check when another view accumulates."""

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
        fuse_bgrad_accum_pattern: Optional[str] = None,
        wgrad_overwrite: Optional[Tuple[bool, bool, bool, bool]] = None,
        bgrad_into_main_grad: bool = True,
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
        fuse = fuse_bgrad_accum_pattern is not None
        ctx.fuse_w1 = fuse and w1.requires_grad
        ctx.fuse_w_o = fuse and w_o.requires_grad
        ctx.fuse_w_2 = fuse and w_2.requires_grad
        ctx.fuse_b1 = fuse and bgrad_into_main_grad and b1 is not None and b1.requires_grad
        ctx.save_for_backward(
            y1,
            x_col,
            x_col_s,
            *saved,
            b1,
            w1 if ctx.fuse_w1 else None,
            w_o if ctx.fuse_w_o else None,
            w_2 if ctx.fuse_w_2 else None,
        )
        ctx.layouts = (fc1_layouts, fc2_layouts, proj_layouts)
        ctx.k, ctx.ko = x.shape[1], o.shape[1]  # the blobs carry no shape
        ctx.default_backend = default_backend
        ctx.triton_colsum = triton_colsum
        ctx.wgrad_overwrite = wgrad_overwrite
        return out_m + out_o

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        y1, x_col, x_col_s, *saved, b1, w1, w_o, w_2 = ctx.saved_tensors
        fc1_layouts, fc2_layouts, proj_layouts = ctx.layouts
        if grad_out.dtype != torch.bfloat16:
            grad_out = grad_out.to(torch.bfloat16)
        want_b1_grad = b1 is not None and ctx.needs_input_grad[2]
        # The buffers the gradients go to (None: returned), and per buffer whether the store replaces it (beta = 0)
        w1_main_grad = w1.main_grad if ctx.fuse_w1 else None
        w_o_main_grad = w_o.main_grad if ctx.fuse_w_o else None
        w_2_main_grad = w_2.main_grad if ctx.fuse_w_2 else None
        b1_main_grad = b1.main_grad if ctx.fuse_b1 and want_b1_grad else None
        # No tuple: the switch decides, and with it on the op body asks each buffer (None) at runtime
        if ctx.wgrad_overwrite is None:
            w1_overwrite = b1_overwrite = w_o_overwrite = w_2_overwrite = (
                None if envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT else False
            )
        else:  # the caller decided (mlp_proj_fp6 checked it against the buffers)
            w1_overwrite, b1_overwrite, w_o_overwrite, w_2_overwrite = ctx.wgrad_overwrite
        a_col, a_col_s, o_col, o_col_s = saved[:4]
        (
            grad_x,
            grad_w1,
            grad_b1,
            grad_o,
            grad_w_o,
            grad_w_2,
            g1_col,
            g1_col_s,
            gp_col,
            gp_col_s,
            g2_col,
            g2_col_s,
        ) = mlp_proj_fp6_bwd_impl(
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
            w1_main_grad is not None,
            w_o_main_grad is not None,
            w_2_main_grad is not None,
        )
        if mlp_proj_fp6_shares_grad_pack(fc2_layouts, proj_layouts):
            gp_col, gp_col_s = g2_col, g2_col_s  # one pack of grad_out, returned in fc2's slot
        # One op per buffer: the buffers are views of one gradient buffer, and the compiler clones the storage of
        # every mutated argument of an op after the first on a storage (mlp_fp6_impl module docstring)
        m, f, h = grad_out.shape[0], y1.shape[1], grad_out.shape[1]
        if w_2_main_grad is not None:
            mxfp6_wgrad_into_(
                g2_col,
                g2_col_s,
                a_col,
                a_col_s,
                w_2_main_grad,
                h,
                f,
                m,
                fc2_layouts.split(",")[2],
                ctx.default_backend,
                w_2_overwrite,
            )
        if w_o_main_grad is not None:
            mxfp6_wgrad_into_(
                gp_col,
                gp_col_s,
                o_col,
                o_col_s,
                w_o_main_grad,
                h,
                ctx.ko,
                m,
                proj_layouts.split(",")[2],
                ctx.default_backend,
                w_o_overwrite,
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
        if w_o_main_grad is not None:
            grad_w_o = _main_grad_placeholder(w_o)
        if w_2_main_grad is not None:
            grad_w_2 = _main_grad_placeholder(w_2)
        if b1_main_grad is not None:
            grad_b1 = _main_grad_placeholder(b1)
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
            None,
            None,
            None,
        )


class A6W4MLPProjFunction(torch.autograd.Function):
    """``cat([o, gelu_tanh(x @ w1.T + b1)], 1) @ w_o.T`` in the A6W4 recipe, on ``mlp_proj_fp6_a6w4_{fwd,bwd}_impl``, with
    ``w_o`` the whole ``[H, Ko + F]`` out-projection weight. Saves fc1's biased pre-activation, the column packs of ``x`` and
    of ``[o | activation]``, and the two weights themselves (the caller's tensors: no copy for a live parameter or a gathered
    bf16 weight); backward returns the gradients of ``x``, ``w1``, ``b1``, ``o`` and ``w_o`` (the GEMM of a gradient nothing
    asks for still runs, as in the A6W6 branch)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: Optional[torch.Tensor],
        o: torch.Tensor,
        w_o: torch.Tensor,
        merged_act_pack: bool,
    ):
        out, preact, x_col, x_col_s, cat_col, cat_col_s = mlp_proj_fp6_a6w4_fwd_impl(
            x, w1, b1, o, w_o, merged_act_pack, True
        )
        ctx.save_for_backward(preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o = ctx.saved_tensors
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        grad_x, grad_w1, grad_b1, grad_o, grad_w_o = mlp_proj_fp6_a6w4_bwd_impl(
            grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o
        )
        return grad_x, grad_w1, grad_b1 if ctx.needs_input_grad[2] else None, grad_o, grad_w_o, None


class A6W4MLPProjActFunction(torch.autograd.Function):
    """``cat([o, gelu_tanh(act)], 1) @ w_o.T`` in the A6W4 recipe for a pending activation ``act`` (a ``PendingActivation``,
    or its pre-activation as a plain tensor), on ``mlp_proj_fp6_a6w4_act_{fwd,bwd}_impl``, with ``w_o`` the whole ``[H, Ko + F]``
    out-projection weight. Saves the column pack of ``[o | activation]`` and the weight itself (the caller's tensor: no copy);
    backward returns the gradients of ``o`` and ``w_o``, and for ``act`` the gradient carrier of its column view of the input
    gradient (``PendingActivation.carrier``: the type of the output it is the gradient of, which ``torch.compile`` needs)."""

    @staticmethod
    def forward(ctx, o: torch.Tensor, act: torch.Tensor, w_o: torch.Tensor, merged_act_pack: bool, tag: str):
        out, cat_col, cat_col_s = mlp_proj_fp6_a6w4_act_fwd_impl(o, act, w_o, merged_act_pack, True)
        ctx.save_for_backward(cat_col, cat_col_s, w_o)
        ctx.ko, ctx.tag = o.shape[1], tag
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cat_col, cat_col_s, w_o = ctx.saved_tensors
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        grad_cat, grad_w_o = mlp_proj_fp6_a6w4_act_bwd_impl(grad_out, cat_col, cat_col_s, w_o)
        ko = ctx.ko
        return (
            grad_cat[:, :ko],
            PendingActivation.carrier(grad_cat[:, ko:], ctx.tag),
            grad_w_o,
            None,
            None,
        )


def _refuse_a6w4_main_grad_arguments(fuse_bgrad_accum_pattern: Optional[str], wgrad_overwrite) -> None:
    """``fuse_bgrad_accum_pattern`` and ``wgrad_overwrite`` send the weight gradients to ``main_grad``; the A6W4 branch
    returns them, so a caller that passes either gets an error naming it, before anything is checked or claimed."""
    if wgrad_overwrite is not None:
        raise ValueError(
            "mlp_proj_fp6: wgrad_overwrite is not supported by the A6W4 recipe (Float6QuantConfig "
            "fprop_weight_format=E2M1_X2): it chooses how a weight gradient goes to main_grad, and the A6W4 branch "
            "returns its weight gradients."
        )
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"mlp_proj_fp6: fuse_bgrad_accum_pattern={fuse_bgrad_accum_pattern!r} is not supported by the A6W4 recipe "
            "(Float6QuantConfig fprop_weight_format=E2M1_X2): its weight gradients are returned, not accumulated "
            "into main_grad."
        )


def _check_a6w4_operands(x, w1, b1, o, w_o, w_2, b_out) -> None:
    """The A6W4 branch's operand rules, before anything is packed or planned: ``w_2`` is ``None`` (``w_o`` is the whole
    ``[H, Ko + F]`` weight), every operand bf16 on ``x``'s device, the shapes of ``mlp_proj_fp6_a6w4_shape_error``."""
    if w_2 is not None:
        raise ValueError(
            "mlp_proj_fp6: the A6W4 recipe (Float6QuantConfig fprop_weight_format=E2M1_X2) takes the out-projection as "
            "one weight: pass w_2=None and w_o as the whole [H, Ko + F] weight (the columns that see o, then the "
            "columns that see the activation), not the two column blocks."
        )
    for name, tensor in (("x", x), ("w1", w1), ("o", o), ("w_o", w_o), ("b1", b1), ("b_out", b_out)):
        if tensor is None:
            continue
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"mlp_proj_fp6 operands must be bf16, got {name}={tensor.dtype}.")
        if tensor.device != x.device:
            raise ValueError(
                f"mlp_proj_fp6 operands must share one device, got x on {x.device} and {name} on {tensor.device}."
            )
    problem = mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, w_o)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6: A6W4 (Float6QuantConfig fprop_weight_format=E2M1_X2): {problem}.")
    if b_out is not None and tuple(b_out.shape) != (w_o.shape[0],):
        raise ValueError(f"mlp_proj_fp6: b_out must have shape ({w_o.shape[0]},), got {tuple(b_out.shape)}.")


def _check_a6w4_pending_operands(act, w1, b1, o, w_o, w_2, b_out) -> None:
    """The A6W4 consumer of a pending activation's operand rules, before anything is packed or planned: ``w1``, ``b1`` and
    ``w_2`` are ``None`` (the producer applied the first linear; ``w_o`` is the whole ``[H, Ko + F]`` weight), every operand
    bf16 on ``o``'s device, the shapes of ``mlp_proj_fp6_a6w4_act_shape_error``. The activation's kind, recipe and bias are
    checked where the consumer op takes it (``PendingActivation``'s dispatch)."""
    for name, value in (("w1", w1), ("b1", b1), ("w_2", w_2)):
        if value is not None:
            raise ValueError(
                f"mlp_proj_fp6: x is a PendingActivation, so the first linear is the producer's and {name} must be None "
                f"(got a tensor of shape {tuple(value.shape)}); w_o is the whole [H, Ko + F] weight."
            )
    for name, tensor in (("x", act), ("o", o), ("w_o", w_o), ("b_out", b_out)):
        if tensor is None:
            continue
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"mlp_proj_fp6 operands must be bf16, got {name}={tensor.dtype}.")
        if tensor.device != o.device:
            raise ValueError(
                f"mlp_proj_fp6 operands must share one device, got o on {o.device} and {name} on {tensor.device}."
            )
    problem = mlp_proj_fp6_a6w4_act_shape_error(o, act, w_o)
    if problem is not None:
        raise ValueError(
            f"mlp_proj_fp6: A6W4 (Float6QuantConfig fprop_weight_format=E2M1_X2) pending activation: {problem}."
        )
    if b_out is not None and tuple(b_out.shape) != (w_o.shape[0],):
        raise ValueError(f"mlp_proj_fp6: b_out must have shape ({w_o.shape[0]},), got {tuple(b_out.shape)}.")


def _mlp_proj_fp6_a6w4_pending(act, o, w_o, b_out, config: Float6QuantConfig, merged_act_pack: bool):
    """``mlp_proj_fp6`` for ``fprop_weight_format=E2M1_X2`` over a pending activation. Every refusal names the operand or the
    config field, before anything is packed or planned."""
    if not is_gfx950_device(o.device):
        raise RuntimeError(
            f"the A6W4 MLP with out-projection requires a gfx950 device (the FlyDSL A6W4 kernels), got {o.device}."
        )
    m, kp, h = o.shape[0], w_o.shape[1], w_o.shape[0]
    mxfp6_a6w4_plan(m, h, kp, config=config)  # the out-projection's GEMM (the first linear is the producer's)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (act, o, w_o)):
        out = A6W4MLPProjActFunction.apply(o, act, w_o, merged_act_pack, A6W4KernelSet.name)
    else:
        out = mlp_proj_fp6_a6w4_act_fwd_impl(o, act, w_o, merged_act_pack, False)[0]
    return out if b_out is None else out + b_out


def _mlp_proj_fp6_a6w4(x, w1, b1, o, w_o, w_2, b_out, config: Float6QuantConfig, merged_act_pack: bool):
    """``mlp_proj_fp6`` for ``fprop_weight_format=E2M1_X2``. Every refusal names the operand or the config field, before
    anything is packed or planned."""
    _check_a6w4_operands(x, w1, b1, o, w_o, w_2, b_out)
    # gfx950 only (the FlyDSL A6W4 GEMM and packers); the A6W6 packers and aiter's a6w6 are not needed.
    if not is_gfx950_device(x.device):
        raise RuntimeError(
            f"the A6W4 MLP with out-projection requires a gfx950 device (the FlyDSL A6W4 kernels), got {x.device}."
        )
    m, k = x.shape
    f, h, kp = w1.shape[0], w_o.shape[0], w_o.shape[1]
    # no layout to plan (the A6W4 GEMMs read the one layout their packers write): the plan checks the config and
    # backend settings and records one dispatch-report row per GEMM of the forward (fc1 and the out-projection)
    mxfp6_a6w4_plan(m, f, k, config=config)
    mxfp6_a6w4_plan(m, h, kp, config=config)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, w1, b1, o, w_o)):
        out = A6W4MLPProjFunction.apply(x, w1, b1, o, w_o, merged_act_pack)
    else:
        out = mlp_proj_fp6_a6w4_fwd_impl(x, w1, b1, o, w_o, merged_act_pack, False)[0]
    return out if b_out is None else out + b_out


class FP6MLPProjJoinedMXFunction(torch.autograd.Function):
    """``cat([o, gelu_tanh(x @ w1.T + b1)], 1) @ w_o.T`` in the A6W6 recipe with ``w_o`` the whole ``[H, Ko + F]`` weight: the
    projection is ONE GEMM over Ko + F, on ``mlp_proj_fp6_joined_{fwd,bwd}_impl``. ``x`` is packed here, as for the split form.
    Saves ``y1`` (fc1's output, no bias), the column packs the backward GEMMs read and ``b1``; backward returns the gradients
    of ``x``, ``w1``, ``b1``, ``o`` and ``w_o`` (the GEMMs for a gradient nothing asks for still run; ``grad_o`` is a column
    view of the projection's input gradient).

    With ``fuse_bgrad_accum_pattern="megatron"`` the gradient of each of ``w1``, ``w_o`` and ``b1`` that requires one goes to
    its ``main_grad`` and autograd gets a placeholder for it, as for ``FP6MLPProjMXFunction`` (module docstring): the backward op
    returns the packs the wgrad GEMMs read and one ``mxfp6_wgrad_into_`` call per weight writes each. The weights are then saved
    to reach their ``main_grad``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: Optional[torch.Tensor],
        o: torch.Tensor,
        w_o: torch.Tensor,
        fc1_layouts: str,
        proj_layouts: str,
        default_backend: Optional[int],
        triton_colsum: bool,
        fuse_bgrad_accum_pattern: Optional[str] = None,
        wgrad_overwrite: Optional[Tuple[bool, bool, bool, bool]] = None,
        bgrad_into_main_grad: bool = True,
    ):
        x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, fc1_layouts, True)
        out, y1, *saved = mlp_proj_fp6_joined_fwd_impl(
            x_row, x_row_s, w1, b1, o, w_o, fc1_layouts, proj_layouts, True, default_backend
        )
        fuse = fuse_bgrad_accum_pattern is not None
        ctx.fuse_w1 = fuse and w1.requires_grad
        ctx.fuse_w_o = fuse and w_o.requires_grad
        ctx.fuse_b1 = fuse and bgrad_into_main_grad and b1 is not None and b1.requires_grad
        ctx.save_for_backward(
            y1,
            x_col,
            x_col_s,
            *saved,
            b1,
            w1 if ctx.fuse_w1 else None,
            w_o if ctx.fuse_w_o else None,
        )
        ctx.layouts = (fc1_layouts, proj_layouts)
        ctx.k, ctx.ko = x.shape[1], o.shape[1]  # the blobs carry no shape
        ctx.default_backend = default_backend
        ctx.triton_colsum = triton_colsum
        ctx.wgrad_overwrite = wgrad_overwrite
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        y1, x_col, x_col_s, *saved, b1, w1, w_o = ctx.saved_tensors
        fc1_layouts, proj_layouts = ctx.layouts
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        want_b1_grad = b1 is not None and ctx.needs_input_grad[2]
        # The buffers the gradients go to (None: returned), and per buffer whether the store replaces it (beta = 0)
        w1_main_grad = w1.main_grad if ctx.fuse_w1 else None
        w_o_main_grad = w_o.main_grad if ctx.fuse_w_o else None
        b1_main_grad = b1.main_grad if ctx.fuse_b1 and want_b1_grad else None
        if (
            ctx.wgrad_overwrite is None
        ):  # no tuple: the switch decides, and the op body asks each buffer (None) at runtime
            w1_overwrite = b1_overwrite = w_o_overwrite = (
                None if envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT else False
            )
        else:  # the caller decided (mlp_proj_fp6 checked it against the buffers)
            w1_overwrite, b1_overwrite, w_o_overwrite, _ = ctx.wgrad_overwrite
        cat_col, cat_col_s = saved[0], saved[1]
        grad_x, grad_w1, grad_b1, grad_o, grad_w_o, g1_col, g1_col_s, gj_col, gj_col_s = (
            mlp_proj_fp6_joined_bwd_impl(
                grad_out,
                y1,
                x_col,
                x_col_s,
                *saved,
                b1,
                fc1_layouts,
                proj_layouts,
                ctx.k,
                ctx.ko,
                want_b1_grad,
                ctx.default_backend,
                ctx.triton_colsum,
                w1_main_grad is not None,
                w_o_main_grad is not None,
            )
        )
        # One op per buffer: the buffers are views of one gradient buffer, and the compiler clones the storage of every
        # mutated argument of an op after the first on a storage (mlp_fp6_impl module docstring)
        m, f, h = grad_out.shape[0], y1.shape[1], grad_out.shape[1]
        if w_o_main_grad is not None:
            mxfp6_wgrad_into_(
                gj_col,
                gj_col_s,
                cat_col,
                cat_col_s,
                w_o_main_grad,
                h,
                ctx.ko + f,
                m,
                proj_layouts.split(",")[2],
                ctx.default_backend,
                w_o_overwrite,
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
        if w_o_main_grad is not None:
            grad_w_o = _main_grad_placeholder(w_o)
        if b1_main_grad is not None:
            grad_b1 = _main_grad_placeholder(b1)
        return (
            grad_x,
            grad_w1,
            grad_b1 if want_b1_grad else None,
            grad_o,
            grad_w_o,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class A6W6MLPProjActFunction(torch.autograd.Function):
    """``cat([o, gelu_tanh(act + b1)], 1) @ w_o.T`` in the A6W6 recipe for a pending activation ``act`` (a ``PendingActivation`` of
    ``linear_act_fp6``, which carries ``b1``), on ``mlp_proj_fp6_joined_act_{fwd,bwd}_impl``, with ``w_o`` the whole ``[H, Ko + F]``
    out-projection weight. Saves the column packs of ``[o | activation]`` and of ``w_o``; backward returns the gradients of ``o``
    and ``w_o``, and for ``act`` the gradient carrier of its column view of the input gradient (``PendingActivation.carrier``: the
    type of the output it is the gradient of, which ``torch.compile`` needs). With ``fuse_bgrad_accum_pattern="megatron"`` the
    weight gradient goes to ``w_o.main_grad`` (``mxfp6_wgrad_into_``) and autograd gets a placeholder; ``w_o`` is then saved to
    reach it."""

    @staticmethod
    def forward(
        ctx,
        o: torch.Tensor,
        act: torch.Tensor,
        w_o: torch.Tensor,
        proj_layouts: str,
        default_backend: Optional[int],
        fuse_bgrad_accum_pattern: Optional[str],
        wgrad_overwrite: Optional[bool],
        tag: str,
    ):
        out, cat_col, cat_col_s, wo_col, wo_col_s = mlp_proj_fp6_joined_act_fwd_impl(
            o, act, None, w_o, proj_layouts, True, default_backend
        )
        ctx.fuse_w_o = fuse_bgrad_accum_pattern is not None and w_o.requires_grad
        ctx.save_for_backward(cat_col, cat_col_s, wo_col, wo_col_s, w_o if ctx.fuse_w_o else None)
        ctx.proj_layouts, ctx.default_backend, ctx.wgrad_overwrite, ctx.tag = (
            proj_layouts,
            default_backend,
            wgrad_overwrite,
            tag,
        )
        ctx.ko, ctx.f = o.shape[1], act.shape[1]
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cat_col, cat_col_s, wo_col, wo_col_s, w_o = ctx.saved_tensors
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        w_o_main_grad = w_o.main_grad if ctx.fuse_w_o else None
        if ctx.wgrad_overwrite is None:
            w_o_overwrite = None if envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT else False
        else:
            w_o_overwrite = ctx.wgrad_overwrite
        ko, f = ctx.ko, ctx.f
        grad_cat, grad_w_o, g_col, g_col_s = mlp_proj_fp6_joined_act_bwd_impl(
            grad_out,
            cat_col,
            cat_col_s,
            wo_col,
            wo_col_s,
            ctx.proj_layouts,
            ko,
            f,
            ctx.default_backend,
            w_o_main_grad is not None,
        )
        if w_o_main_grad is not None:
            mxfp6_wgrad_into_(
                g_col,
                g_col_s,
                cat_col,
                cat_col_s,
                w_o_main_grad,
                grad_out.shape[1],
                ko + f,
                grad_out.shape[0],
                ctx.proj_layouts.split(",")[2],
                ctx.default_backend,
                w_o_overwrite,
            )
            grad_w_o = _main_grad_placeholder(w_o)
        return (
            grad_cat[:, :ko],
            PendingActivation.carrier(grad_cat[:, ko:], ctx.tag),
            grad_w_o,
            None,
            None,
            None,
            None,
            None,
        )


def _check_joined_operands(x, w1, b1, o, w_o, b_out) -> None:
    """The unsplit A6W6 form's operand rules, before anything is packed or planned: every operand bf16 on ``x``'s device and
    the shapes of ``mlp_proj_fp6_joined_shape_error``. ``w1`` and ``w_o`` may be pre-quantized weights
    (``MXFP6PrequantizedWeight``: ``w1`` of ``[F, K]`` and ``w_o`` of ``[H, Ko + F]`` planes, the whole weight each)."""
    for name, tensor in (("x", x), ("w1", w1), ("o", o), ("w_o", w_o), ("b1", b1), ("b_out", b_out)):
        if tensor is None:
            continue
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"mlp_proj_fp6 operands must be bf16, got {name}={tensor.dtype}.")
        if tensor.device != x.device:
            raise ValueError(
                f"mlp_proj_fp6 operands must share one device, got x on {x.device} and {name} on {tensor.device}."
            )
    problem = mlp_proj_fp6_joined_shape_error(x.shape, w1.shape, o.shape, w_o.shape)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6: {problem}.")
    for name, bias, width in (("b1", b1, w1.shape[0]), ("b_out", b_out, w_o.shape[0])):
        if bias is not None and tuple(bias.shape) != (width,):
            raise ValueError(f"mlp_proj_fp6: {name} must have shape ({width},), got {tuple(bias.shape)}.")


def _mlp_proj_fp6_joined(
    x,
    w1,
    b1,
    o,
    w_o,
    b_out,
    config: Float6QuantConfig,
    triton_colsum: bool,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite=None,
    bgrad_into_main_grad: bool = True,
):
    """``mlp_proj_fp6`` for ``w_2=None`` in the A6W6 recipe: the out-projection as one GEMM over Ko + F. Every refusal
    names the operand or the layout, before anything is packed."""
    _check_joined_operands(x, w1, b1, o, w_o, b_out)
    supported, reason = check_mxfp6_support(x.device)
    if not supported:
        raise RuntimeError(reason)
    m, k = x.shape
    f, h, ko = w1.shape[0], w_o.shape[0], o.shape[1]
    fc1 = mxfp6_linear_plan(m, f, k, trans_a=False, trans_b=True, config=config, device=x.device)
    proj = mxfp6_linear_plan(m, h, ko + f, trans_a=False, trans_b=True, config=config, device=x.device)
    fc1_layouts, proj_layouts = join_mlp_fp6_layouts(fc1), join_mlp_fp6_layouts(proj)
    default_backend = None if config.default_backend is None else config.default_backend.value
    problem = joined_pack_error(proj_layouts, m, ko, f)
    if problem is not None:
        raise ValueError(
            f"mlp_proj_fp6: w_2=None (one GEMM over Ko + F) is not available for this config and shape: {problem}."
        )
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, w1, b1, o, w_o)):
        claimed = _claim_main_grads(w1, b1, w_o, None, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
        try:
            if wgrad_overwrite is not None:
                _check_overwrite_buffers(
                    wgrad_overwrite, w1, b1, w_o, None, fc1_layouts, proj_layouts, proj_layouts
                )
            out = FP6MLPProjJoinedMXFunction.apply(
                x,
                w1,
                b1,
                o,
                w_o,
                fc1_layouts,
                proj_layouts,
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
        x_row, x_row_s, _, _ = mlp_proj_fp6_pack_x(x, fc1_layouts, False)
        out = mlp_proj_fp6_joined_fwd_impl(
            x_row, x_row_s, w1, b1, o, w_o, fc1_layouts, proj_layouts, False, default_backend
        )[0]
    return out if b_out is None else out + b_out


def _check_a6w6_pending_operands(act, w1, b1, o, w_o, w_2, b_out) -> None:
    """The A6W6 consumer of a pending activation's operand rules, before anything is packed or planned: ``w1``, ``b1`` and ``w_2``
    are ``None`` (the producer applied the first linear and carries ``b1``; ``w_o`` is the whole ``[H, Ko + F]`` weight), every
    operand bf16 on ``o``'s device, the shapes of ``mlp_proj_fp6_joined_act_shape_error``. The activation's kind, recipe and bias
    are checked where the consumer op takes it (``PendingActivation``'s dispatch)."""
    for name, value in (("w1", w1), ("b1", b1), ("w_2", w_2)):
        if value is not None:
            raise ValueError(
                f"mlp_proj_fp6: x is a PendingActivation, so the first linear is the producer's and {name} must be None "
                f"(got a tensor of shape {tuple(value.shape)}); w_o is the whole [H, Ko + F] weight."
            )
    for name, tensor in (("x", act), ("o", o), ("w_o", w_o), ("b_out", b_out)):
        if tensor is None:
            continue
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"mlp_proj_fp6 operands must be bf16, got {name}={tensor.dtype}.")
        if tensor.device != o.device:
            raise ValueError(
                f"mlp_proj_fp6 operands must share one device, got o on {o.device} and {name} on {tensor.device}."
            )
    problem = mlp_proj_fp6_joined_act_shape_error(o.shape, act.shape, w_o.shape)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6: A6W6 pending activation: {problem}.")
    if b_out is not None and tuple(b_out.shape) != (w_o.shape[0],):
        raise ValueError(f"mlp_proj_fp6: b_out must have shape ({w_o.shape[0]},), got {tuple(b_out.shape)}.")


def _mlp_proj_fp6_joined_pending(
    act,
    o,
    w_o,
    b_out,
    config: Float6QuantConfig,
    fuse_bgrad_accum_pattern: Optional[str],
    wgrad_overwrite,
):
    """``mlp_proj_fp6`` for the A6W6 recipe over a pending activation: the out-projection of ``cat([o, gelu_tanh(act + b1)])`` as
    one GEMM over Ko + F (the first linear is the producer's). Every refusal names the operand or the layout, before anything is
    packed or planned."""
    supported, reason = check_mxfp6_support(o.device)
    if not supported:
        raise RuntimeError(reason)
    m, ko, f, h = o.shape[0], o.shape[1], act.shape[1], w_o.shape[0]
    proj = mxfp6_linear_plan(m, h, ko + f, trans_a=False, trans_b=True, config=config, device=o.device)
    proj_layouts = join_mlp_fp6_layouts(proj)
    default_backend = None if config.default_backend is None else config.default_backend.value
    problem = joined_pack_error(proj_layouts, m, ko, f)
    if problem is not None:
        raise ValueError(
            f"mlp_proj_fp6: a pending activation (one GEMM over Ko + F) is not available for this config and shape: {problem}."
        )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (act, o, w_o)):
        claimed = _claim_main_grads(None, None, w_o, None, fuse_bgrad_accum_pattern, False)
        try:
            if wgrad_overwrite is not None:
                _check_overwrite_buffers(
                    wgrad_overwrite, None, None, w_o, None, proj_layouts, proj_layouts, proj_layouts
                )
            out = A6W6MLPProjActFunction.apply(
                o,
                act,
                w_o,
                proj_layouts,
                default_backend,
                fuse_bgrad_accum_pattern,
                None if wgrad_overwrite is None else wgrad_overwrite[2],
                A6W6KernelSet.name,
            )
        except Exception:
            _release_main_grad_claims(claimed)
            raise
    else:
        out = mlp_proj_fp6_joined_act_fwd_impl(o, act, None, w_o, proj_layouts, False, default_backend)[0]
    return out if b_out is None else out + b_out


def _claim_main_grads(
    w1, b1, w_o, w_2, fuse_bgrad_accum_pattern: Optional[str], claim_b1: bool = True
) -> list:
    """For ``fuse_bgrad_accum_pattern="megatron"``: check that each of ``w1``, ``b1``, ``w_o`` and ``w_2`` that requires
    a gradient carries a ``main_grad`` of its own shape on its own device (``_setup_fused_grad_accum``, the check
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
        for name, param in (("w1", w1), ("b1", b1), ("w_o", w_o), ("w_2", w_2)):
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
                    f"mlp_proj_fp6: {name}.main_grad must be on {name}'s device {param.device}, got {param.main_grad.device}."
                )
    except Exception:
        _release_main_grad_claims(marked)
        raise
    return marked


def _check_bgrad_into_main_grad(bgrad_into_main_grad, fuse_bgrad_accum_pattern: Optional[str]) -> None:
    """``bgrad_into_main_grad`` is a bool, and ``False`` (b1's gradient returned, not sent to ``main_grad``) is a mode of
    the Megatron pattern: refused without it."""
    if not isinstance(bgrad_into_main_grad, bool):
        raise ValueError(f"mlp_proj_fp6: bgrad_into_main_grad must be a bool, got {bgrad_into_main_grad!r}.")
    if not bgrad_into_main_grad and fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "mlp_proj_fp6: bgrad_into_main_grad=False chooses how b1's gradient is handled by the Megatron pattern: "
            "it needs fuse_bgrad_accum_pattern='megatron'."
        )


def _check_wgrad_overwrite(
    wgrad_overwrite, fuse_bgrad_accum_pattern: Optional[str], bgrad_into_main_grad: bool = True
):
    """``wgrad_overwrite`` as a tuple of four bools ``(w1, b1, w_o, w_2)``, or None; refused without the Megatron
    pattern or in any other form, and with a ``True`` for b1 when b1's gradient is not sent to ``main_grad`` (``False``
    is accepted: nothing is stored). (What a ``True`` needs of the buffer is checked once the operands are known:
    ``_check_overwrite_buffers``.)"""
    if wgrad_overwrite is None:
        return None
    if fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "mlp_proj_fp6: wgrad_overwrite chooses, per parameter, how the gradients go to main_grad: it needs "
            "fuse_bgrad_accum_pattern='megatron'."
        )
    flags = tuple(wgrad_overwrite) if isinstance(wgrad_overwrite, (tuple, list)) else None
    if flags is None or len(flags) != 4 or not all(isinstance(flag, bool) for flag in flags):
        raise ValueError(
            "mlp_proj_fp6: wgrad_overwrite must be a (w1, b1, w_o, w_2) tuple of four bools, got "
            f"{wgrad_overwrite!r}."
        )
    if flags[1] and not bgrad_into_main_grad:
        raise ValueError(
            "mlp_proj_fp6: wgrad_overwrite[1] (b1) is True but bgrad_into_main_grad=False: b1's gradient is returned "
            "through autograd, not stored into main_grad (pass False for b1)."
        )
    return flags


def _check_overwrite_buffers(
    flags, w1, b1, w_o, w_2, fc1_layouts: str, fc2_layouts: str, proj_layouts: str
) -> None:
    """Each ``True`` of ``wgrad_overwrite`` stores into the ``main_grad`` of a parameter whose gradient goes there: a
    bf16 contiguous buffer (``gemm_fp6_out_impl`` writes bf16 only), 16-byte aligned for a weight whose wgrad GEMM is
    planned off AITER's layout (the readers there store with 16-byte accesses; the switch's path adds instead). The
    address is not read while compiling (``data_ptr()`` is not available on a traced tensor); the GEMM raises at runtime."""
    wgrad_layouts = (
        fc1_layouts.split(",")[2],
        "aiter",
        proj_layouts.split(",")[2],
        fc2_layouts.split(",")[2],
    )
    for index, (name, param) in enumerate((("w1", w1), ("b1", b1), ("w_o", w_o), ("w_2", w_2))):
        if not flags[index]:
            continue
        if param is None or not param.requires_grad:
            raise ValueError(
                f"mlp_proj_fp6: wgrad_overwrite[{index}] is True but {name} has no gradient to store "
                f"({'it is None' if param is None else 'it does not require one'})."
            )
        main_grad = param.main_grad
        if main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous():
            raise ValueError(
                f"mlp_proj_fp6: wgrad_overwrite[{index}] is True but {name}.main_grad is a {main_grad.dtype} "
                f"{'contiguous' if main_grad.is_contiguous() else 'non-contiguous'} buffer: a store needs a bf16 "
                "contiguous one (accumulate into any other)."
            )
        if (
            wgrad_layouts[index] != "aiter"
            and not torch.compiler.is_compiling()
            and main_grad.data_ptr() % 16
        ):
            raise ValueError(
                f"mlp_proj_fp6: wgrad_overwrite[{index}] is True but {name}.main_grad is not 16-byte aligned, which the "
                f"{wgrad_layouts[index]!r} wgrad layout needs for a store (accumulate into it instead)."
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
    x: Union[torch.Tensor, PendingActivation],
    w1: Optional[torch.Tensor],
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    w_2: Optional[torch.Tensor],
    b_out: Optional[torch.Tensor] = None,
    config: Optional[Float6QuantConfig] = None,
    *,
    merged_act_pack: bool = False,
    triton_colsum: bool = False,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[Tuple[bool, bool, bool, bool]] = None,
    bgrad_into_main_grad: bool = True,
) -> torch.Tensor:
    """``o @ w_o.T + gelu_tanh(x @ w1.T + b1) @ w_2.T + b_out`` with MXFP6 GEMMs, supporting autograd: the linear of
    ``cat([o, gelu_tanh(x @ w1.T + b1)], dim=1)`` over ``cat([w_o, w_2], dim=1)``, without either concatenation.

    All three linears run as ``gemm_fp6`` does (MXFP6 E2M3 operands, per-1x32 E8M0 scales, a 32-point Hadamard rotation
    along each GEMM's contraction axis; the backward GEMMs in the formats ``config`` gives them), with the bias and the
    tanh GELU applied inside the packer that writes the activation's operand (module docstring). gfx950 only.

    Args:
        x: Input of the MLP, ``[M, K]``, bf16. Or the :class:`PendingActivation` that
            ``linear_act_fp6`` returned (the pre-activation of the first linear, ``[M, F]``): the projection is then over
            ``cat([o, gelu_tanh(x)])`` and ``w1``, ``b1`` and ``w_2`` must be ``None`` (module docstring).
        w1: fc1 weight, ``[F, K]`` (a ``torch.nn.Linear`` weight), bf16; ``None`` when ``x`` is a pending activation.
        b1: fc1 bias, ``[F]``, bf16, or ``None``.
        o: The second input of the projection (a single block's attention output), ``[M, Ko]``, bf16.
        w_o: The out-projection's weight over ``o``, ``[H, Ko]``, bf16 (the first ``Ko`` columns of a ``torch.nn.Linear``
            weight over the concatenated width); with ``w_2=None``, the whole weight ``[H, Ko + F]``.
        w_2: The out-projection's weight over the MLP's activation, ``[H, F]``, bf16 (its last ``F`` columns). Both
            weights are read in place, so hold them as two parameters: no copy of either is made. ``None`` is the
            unsplit form: ``w_o`` is the whole ``[H, Ko + F]`` weight and the projection is one GEMM over Ko + F; the
            A6W4 recipe takes only this form, the A6W6 recipe both (the unsplit A6W6 form is the opt-in joined one:
            module docstring).
        b_out: Out-projection bias, ``[H]``, bf16, or ``None``; added to the result outside the fused kernels.
        config: :class:`Float6QuantConfig` of all three linears; ``None`` means the default. Its
            ``fprop_weight_format=Format.E2M1_X2`` (with ``dgrad_format`` and ``wgrad_format`` ``E2M1_X2``) runs the A6W4
            recipe (module docstring); the options below that name ``main_grad`` are refused for it.
        merged_act_pack: Pack ``o`` in the launch that packs the activation (``quantize_mxfp6_pair_dual``, one FlyDSL
            kernel reading ``o`` and fc1's output once, writing the blobs of the two packers it replaces, equal byte for
            byte except the row-pack code bytes of a group that holds several infinities) instead of in
            a launch of its own. Applies to the training forward only: a call that needs no backward (grad disabled, or
            nothing requires grad) packs ``o`` and the activation separately, as without the option, and is never
            refused for it. For the training forward it needs the attention half and fc2 to read their activation
            operand in the layouts that packer writes (an MXFP6 tilescale forward with an MXFP4 backward: the
            ``flydsl_hybrid`` plan with ``dgrad_format`` and ``wgrad_format`` set to ``Format.E2M1_X2``, the MXFP4
            format) and M / 256 even and at least 4; refused with an error otherwise. Under the A6W4 recipe it picks the
            launch of the ``[o | activation]`` pack for every forward: one launch for both legs (``True``) or one per leg
            (``False``), the same bytes; never refused. With ``w_2=None``
            under the A6W6 recipe it has no effect (nor for a pending activation of ``linear_act_fp6``, which takes
            ``w_2=None``): that form does not read it, and already packs ``[o | act]`` in one launch whenever the plan has
            the pair layouts and the shape fits, in two launches otherwise.
        triton_colsum: finish fc1's bias gradient with one Triton column sum of the packer's partials instead of
            ``.sum(0).to(bf16)`` (two eager kernels); the same fp32 sums in another order. The A6W4 branch accepts it
            and changes nothing: its dGELU pack already finishes the bias gradient. With a pending activation of the A6W6
            ``linear_act_fp6`` it is accepted and not forwarded: that bias gradient is the producer's, and the
            producer's ``triton_colsum`` decides.
        fuse_bgrad_accum_pattern: ``"megatron"`` sends the gradients of ``w1``, ``w_o``, ``w_2`` and ``b1`` (each that
            requires one) to their ``main_grad`` (each must carry ``main_grad`` and ``grad_added_to_main_grad``) and
            returns a placeholder for it; see the module docstring and ``mlp_fp6`` for the accumulate and the overwrite
            modes. ``None`` (the default) returns the gradients normally. Refused under the A6W4 recipe.
        wgrad_overwrite: ``(w1, b1, w_o, w_2)``, only with ``fuse_bgrad_accum_pattern="megatron"``: per parameter,
            ``True`` stores its gradient into ``main_grad`` with beta = 0 (a bf16 contiguous buffer, replaced),
            ``False`` adds it. ``None`` (the default) lets ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` and the buffer
            decide, as for ``gemm_fp6``. The caller may set ``grad_added_to_main_grad`` before the call (the op then
            only checks it), and detects a weight used twice in one step; each distinct tuple compiles once under
            ``torch.compile``. With ``bgrad_into_main_grad=False`` the ``b1`` entry must be ``False``. Refused under the
            A6W4 recipe.
        bgrad_into_main_grad: only with ``fuse_bgrad_accum_pattern="megatron"`` (``False`` is refused without it).
            ``True`` (the default) sends ``b1``'s gradient to ``b1.main_grad`` with the weights'. ``False`` returns it
            through autograd as ``b1``'s normal bf16 ``.grad``, for the framework's hook to add (``b1`` then needs no
            ``main_grad`` and no ``grad_added_to_main_grad``). With a pending activation of the A6W6 ``linear_act_fp6``
            it is checked against ``wgrad_overwrite`` as above and not forwarded: ``b1`` is the producer's, and the
            producer's ``bgrad_into_main_grad`` decides where its gradient goes.

    Every option after ``config`` is keyword-only. M, K, F, H and Ko must each be a multiple of 256: each is an output
    dimension of one of the GEMMs. The A6W4 recipe needs M and H multiples of 256 and K, F and Ko multiples of 1024,
    contiguous operands, and does not pad M.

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
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )
    a6w4 = mxfp6_fprop_is_a6w4(config)
    pending = isinstance(x, PendingActivation)
    if not pending and w1 is None:
        raise ValueError(
            "mlp_proj_fp6: w1 is None, which only a PendingActivation x allows (the first linear is then the producer's)."
        )
    if a6w4:
        _refuse_a6w4_main_grad_arguments(fuse_bgrad_accum_pattern, wgrad_overwrite)
    _check_bgrad_into_main_grad(bgrad_into_main_grad, fuse_bgrad_accum_pattern)
    wgrad_overwrite = _check_wgrad_overwrite(wgrad_overwrite, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
    if pending:
        if a6w4:
            _check_a6w4_pending_operands(x, w1, b1, o, w_o, w_2, b_out)
            return _mlp_proj_fp6_a6w4_pending(x, o, w_o, b_out, config, merged_act_pack)
        _check_a6w6_pending_operands(x, w1, b1, o, w_o, w_2, b_out)
        return _mlp_proj_fp6_joined_pending(
            x, o, w_o, b_out, config, fuse_bgrad_accum_pattern, wgrad_overwrite
        )
    if a6w4:
        return _mlp_proj_fp6_a6w4(x, w1, b1, o, w_o, w_2, b_out, config, merged_act_pack)
    if w_2 is None:
        return _mlp_proj_fp6_joined(
            x,
            w1,
            b1,
            o,
            w_o,
            b_out,
            config,
            triton_colsum,
            fuse_bgrad_accum_pattern,
            wgrad_overwrite,
            bgrad_into_main_grad,
        )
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
        claimed = _claim_main_grads(w1, b1, w_o, w_2, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
        try:
            if wgrad_overwrite is not None:
                _check_overwrite_buffers(
                    wgrad_overwrite, w1, b1, w_o, w_2, fc1_layouts, fc2_layouts, proj_layouts
                )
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
                fuse_bgrad_accum_pattern,
                wgrad_overwrite,
                bgrad_into_main_grad,
            )
        except Exception:
            # a refused call leaves nothing marked: the caller may fall back to another path with these parameters
            _release_main_grad_claims(claimed)
            raise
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
