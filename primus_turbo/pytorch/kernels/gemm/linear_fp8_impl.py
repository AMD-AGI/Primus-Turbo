###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tensorwise FP8 linear of ``linear_fp8`` as a registered operator, its backward, and its input check.

``primus_turbo::linear_fp8_impl`` is ``x @ weight.T + bias`` with both GEMM operands cast to FP8 with tensorwise
scales. It is an operator of its own, so a compiled block calls it through the dispatcher and a selective
activation-checkpoint policy can keep its output (``LINEAR_FP8_KEPT_OPS``); the backward's recompute then runs neither
its casts nor its GEMM. Two choices follow from that:

* The bias is added inside the operator, so the kept output is the linear's output. A bias added after a kept GEMM
  leaves the GEMM output as an intermediate of the compiled forward, which Inductor's in-place and buffer reuse may
  overwrite while the policy still holds it. Reproducer: the ``undeclared_biasless_up`` case of AMD-AGI/Primus#1699's
  ``tests/unit_tests/backends/automodel/test_keep_policy_inductor_reuse.py``; upstream issue:
  https://github.com/pytorch/pytorch/issues/201158. That alone does not make every block safe: Inductor leaves the
  kept output alone only where the block's backward saves it (a GELU after the linear does) or the block returns it.
  After a consumer that saves nothing, such as an add or RoPE's multiply by fixed tables, it is an intermediate like
  the GEMM output above. The same test file checks this per block, on the graph Inductor compiles.
* The backward casts the input and the weight again, from the high-precision tensors it saves, rather than saving the
  FP8 operands: a kept operator is not run in the recompute, so no FP8 operand made by it would exist there.

By default the backward GEMMs take the layouts ``gemm_fp8``'s tensorwise backward takes on the same device
(``_deter_use_nt_layout_gemm_in_bwd``): NT input- and weight-gradient GEMMs against transposed FP8 operands where that
helper asks for them, NN and TN otherwise. With the same scales the gradients are those of ``gemm_fp8`` followed by
the bias. A caller can choose either layout itself: the product is the same, but another layout is another kernel,
which may round differently and take a different time. Either way the layouts are resolved where the operator is called
and are its arguments (``grad_x_nt``, ``grad_w_nt``), not looked up by the backward: ``torch.compile`` caches a graph
and its traced backward on disk under the forward graph, so a choice only the backward makes would not be in the key,
and a cache filled on one device could run its layouts on another.

Its autograd formula is plain Python over the public ``quantize_fp8`` and the ``gemm_fp8_impl`` operator, so
``torch.compile`` traces the backward into the graph.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl
from primus_turbo.pytorch.ops.quantization import quantize_fp8

_TENSORWISE = ScalingGranularity.TENSORWISE


def linear_fp8_check(x, weight, bias, scales) -> None:
    """Raises ``ValueError`` for inputs ``linear_fp8`` does not take, before any kernel runs."""
    for name, t in (("x", x), ("weight", weight)):
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"linear_fp8: {name} must be a tensor")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise ValueError("linear_fp8: bias must be a tensor or None")
    # A user tensor subclass or a traceable wrapper (DTensor, torchao) is a quantized or sharded tensor: the operator
    # casts plain high-precision tensors only. Under tracing the subclasses are the tracer's own, so the check runs
    # eagerly only.
    if not torch.compiler.is_compiling():
        for name, t in (("x", x), ("weight", weight), ("bias", bias)):
            if t is not None and (
                not type(t).__module__.startswith("torch") or hasattr(type(t), "__tensor_flatten__")
            ):
                raise ValueError(
                    f"linear_fp8: {name} is a {type(t).__name__}, not a plain tensor (pre-quantized or sharded "
                    "operands are not supported: use gemm_fp8)"
                )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"linear_fp8: x must be bfloat16 or float16, got {x.dtype}")
    if weight.dtype != x.dtype or (bias is not None and bias.dtype != x.dtype):
        raise ValueError(
            f"linear_fp8: weight and bias must have x's dtype {x.dtype}, got {weight.dtype}"
            + ("" if bias is None else f" and {bias.dtype}")
        )
    if x.dim() < 2 or weight.dim() != 2 or weight.shape[1] != x.shape[-1]:
        raise ValueError(
            f"linear_fp8: expected x [..., K] and weight [N, K], got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    if x.shape[-1] == 0:
        raise ValueError(f"linear_fp8: K = 0 (x {tuple(x.shape)}): there is nothing to multiply")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError(f"linear_fp8: bias must be [{weight.shape[0]}], got {tuple(bias.shape)}")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("linear_fp8: x, weight and bias must be on one device")
    for name, s in zip(("scale_x", "scale_w", "scale_grad"), scales):
        if s is None:
            continue
        if (
            not isinstance(s, torch.Tensor)
            or s.numel() != 1
            or s.dtype != torch.float32
            or s.device != x.device
        ):
            raise ValueError(
                f"linear_fp8: {name} must be None or a one-element float32 tensor on x's device, got "
                + (
                    f"shape={tuple(s.shape)}, dtype={s.dtype}, device={s.device}"
                    if isinstance(s, torch.Tensor)
                    else type(s).__name__
                )
            )


def linear_fp8_backward_layouts(layouts: Optional[Sequence[str]]) -> Tuple[bool, bool]:
    """``backward_layouts`` of ``linear_fp8`` as the operator's ``(grad_x_nt, grad_w_nt)``; ``None``: ``gemm_fp8``'s
    layouts for this device."""
    if layouts is None:
        device_nt = linear_fp8_use_nt_layout_in_bwd()
        return device_nt, device_nt
    choices = ({"nn": False, "nt": True}, {"tn": False, "nt": True})
    if (
        isinstance(layouts, str)
        or len(layouts) != 2
        or any(layout not in c for layout, c in zip(layouts, choices))
    ):
        raise ValueError(
            'linear_fp8: backward_layouts must be None or (input gradient: "nn" or "nt", weight gradient: "tn" or '
            f'"nt"), got {layouts!r}'
        )
    return choices[0][layouts[0]], choices[1][layouts[1]]


def linear_fp8_cast(
    t: torch.Tensor, fp8_dtype: torch.dtype, scale: Optional[torch.Tensor], plain_ops: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(t_fp8, scale_inv)``: ``t`` as a 2-D ``[-1, t.shape[-1]]`` tensorwise FP8 GEMM operand, the cast of
    ``linear_fp8``. Dynamic without ``scale`` (``quantize_fp8``); with ``scale``, a one-element float32 tensor, cast
    with it and no amax pass (values beyond the FP8 range saturate), ``scale_inv`` its reciprocal.

    ``plain_ops`` writes the scaled cast as plain tensor ops (the same bytes as ``quantize_fp8(scale=)``), which
    Inductor can fuse into the kernel that produced ``t``; it applies only where the cast is traced.
    """
    t_2d = t.reshape(-1, t.shape[-1])
    if scale is None:
        return quantize_fp8(t_2d, fp8_dtype, _TENSORWISE)
    if plain_ops:
        fp8_max = torch.finfo(fp8_dtype).max
        t_fp8 = (t_2d.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
        return t_fp8, torch.reciprocal(scale)
    return quantize_fp8(t_2d, fp8_dtype, _TENSORWISE, scale=scale)


def _transposed(t_fp8: torch.Tensor, plain_ops: bool) -> torch.Tensor:
    """The transpose of a 2-D tensorwise FP8 operand (exact: one scale for the whole tensor); as a plain copy where
    the casts are plain ops, so Inductor can write it from the cast's kernel."""
    if plain_ops:
        return t_fp8.t().contiguous()
    from primus_turbo.pytorch.ops.gemm_fp8 import _transpose_tensorwise

    return _transpose_tensorwise(t_fp8)


def linear_fp8_use_nt_layout_in_bwd() -> bool:
    """Whether the backward runs NT GEMMs against transposed FP8 operands: the layout ``gemm_fp8``'s tensorwise
    backward takes for ``x @ weight.T`` on this device (``_deter_use_nt_layout_gemm_in_bwd``), looked up at each call
    so both follow the same choice."""
    from primus_turbo.pytorch.ops.gemm_fp8 import _deter_use_nt_layout_gemm_in_bwd

    return _deter_use_nt_layout_gemm_in_bwd(False, True)


def linear_fp8_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    scale_x: Optional[torch.Tensor],
    scale_w: Optional[torch.Tensor],
    fwd_dtype: torch.dtype,
    default_backend: int,
) -> torch.Tensor:
    """The forward of ``linear_fp8_impl`` as a plain function, for operators that run the linear inside their own
    forward (``ffn_down_gated_residual`` in FP8)."""
    x_fp8, x_scale_inv = linear_fp8_cast(x, fwd_dtype, scale_x)
    w_fp8, w_scale_inv = linear_fp8_cast(weight, fwd_dtype, scale_w)
    out = gemm_fp8_impl(
        x_fp8,
        x_scale_inv,
        False,
        w_fp8,
        w_scale_inv,
        True,
        x.dtype,
        False,
        granularity=_TENSORWISE.value,
        default_backend=default_backend,
    )
    out = out.reshape(*x.shape[:-1], weight.shape[0])
    return out if bias is None else out + bias


@torch.library.custom_op("primus_turbo::linear_fp8_impl", mutates_args=(), device_types="cuda")
def linear_fp8_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    scale_x: Optional[torch.Tensor],
    scale_w: Optional[torch.Tensor],
    scale_grad: Optional[torch.Tensor],
    fwd_dtype: torch.dtype,
    bwd_dtype: torch.dtype,
    default_backend: int,
    plain_scaled_casts: bool,
    grad_x_nt: bool,
    grad_w_nt: bool,
) -> torch.Tensor:
    """``x @ weight.T + bias`` with tensorwise FP8 operands; the bias is added after the GEMM, in ``x``'s dtype.

    ``scale_x`` / ``scale_w``: cast with these scales instead of measuring the operand (``None``: dynamic).
    ``scale_grad``, ``bwd_dtype``, ``plain_scaled_casts`` and the backward GEMMs' layouts (``grad_x_nt``: NT or NN,
    ``grad_w_nt``: NT or TN) are read by the backward only.
    """
    return linear_fp8_forward(x, weight, bias, scale_x, scale_w, fwd_dtype, default_backend)


@linear_fp8_impl.register_fake
def _linear_fp8_impl_fake(
    x,
    weight,
    bias,
    scale_x,
    scale_w,
    scale_grad,
    fwd_dtype,
    bwd_dtype,
    default_backend,
    plain_scaled_casts,
    grad_x_nt,
    grad_w_nt,
):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _setup_context(ctx, inputs, output):
    x, weight, bias, scale_x, scale_w, scale_grad = inputs[:6]
    ctx.save_for_backward(x, weight, scale_x, scale_w, scale_grad)
    ctx.bias_shape = None if bias is None else bias.shape
    ctx.fwd_dtype, ctx.bwd_dtype, ctx.default_backend, ctx.plain_scaled_casts = inputs[6:10]
    ctx.grad_x_nt, ctx.grad_w_nt = inputs[10:]


def _backward(ctx, grad):
    """The input, weight and bias gradients, each only if autograd asks for it, in the layouts the operator was called
    with. The input and the weight are cast again, with the forward's scales."""
    x, weight, scale_x, scale_w, scale_grad = ctx.saved_tensors
    need_x, need_weight, need_bias = ctx.needs_input_grad[:3]
    plain = ctx.plain_scaled_casts
    opts = dict(granularity=_TENSORWISE.value, default_backend=ctx.default_backend)
    grad_x = grad_w = grad_b = None
    if need_x or need_weight:
        g_fp8, g_scale_inv = linear_fp8_cast(grad.contiguous(), ctx.bwd_dtype, scale_grad, plain)
    if need_x:
        w_fp8, w_scale_inv = linear_fp8_cast(weight, ctx.fwd_dtype, scale_w, plain)
        # NT: [M, N] @ ([K, N])^T; NN: [M, N] @ [N, K]
        w_op = _transposed(w_fp8, plain) if ctx.grad_x_nt else w_fp8
        grad_x = gemm_fp8_impl(
            g_fp8, g_scale_inv, False, w_op, w_scale_inv, ctx.grad_x_nt, x.dtype, False, **opts
        )
        grad_x = grad_x.reshape(x.shape)
    if need_weight:
        x_fp8, x_scale_inv = linear_fp8_cast(x, ctx.fwd_dtype, scale_x, plain)
        if ctx.grad_w_nt:
            # ([K, M] @ ([N, M])^T)^T
            grad_w = gemm_fp8_impl(
                _transposed(x_fp8, plain),
                x_scale_inv,
                False,
                _transposed(g_fp8, plain),
                g_scale_inv,
                True,
                x.dtype,
                True,
                **opts,
            )
        else:
            # ([M, K]^T @ [M, N])^T
            grad_w = gemm_fp8_impl(x_fp8, x_scale_inv, True, g_fp8, g_scale_inv, False, x.dtype, True, **opts)
    if need_bias and ctx.bias_shape is not None:
        # reduced as autograd reduces the broadcast ``out + bias``
        grad_b = grad.sum_to_size(ctx.bias_shape)
    return (grad_x, grad_w, grad_b) + (None,) * 9


linear_fp8_impl.register_autograd(_backward, setup_context=_setup_context)
