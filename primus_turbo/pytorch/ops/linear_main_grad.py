###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A plain (unquantized) linear whose weight gradient goes straight into ``main_grad``: ``linear_main_grad``.

``linear_main_grad(x, weight, bias)`` is ``torch.nn.functional.linear(x, weight, bias)`` with autograd, and with
``fuse_bgrad_accum_pattern="megatron"`` the weight gradient is written into ``weight.main_grad`` -- the buffer a
framework such as Megatron accumulates into, usually a view of one flat gradient buffer -- instead of being returned
for a hook to add. It is what ``mlp_fp6`` and ``gemm_fp6`` do for the MXFP6 GEMMs, for the linears left in bf16 (a
transformer's adaLN modulation linears, with M = 32 rows, which are not worth quantizing).

``gemm(..., fuse_bgrad_accum_pattern="megatron")`` is the existing route to ``main_grad`` for a bf16 GEMM and does not
serve these linears: it takes 2-D operands only (a ``[B, S, K]`` input and a bias are the caller's to reshape and add),
it accumulates only (a hipBLASLt beta = 1 epilogue: no store with beta = 0, so no ownership record for the overwrite
mode and no way to skip the zeroing of the buffer), the claim is made inside ``forward`` on every call, and which of
store and add happens is not the call's choice. ``linear_main_grad`` keeps ``F.linear``'s semantics (N-D input, bias),
takes the choice per call and leaves the claim to the caller when the caller wants to make it.

Forward is ``F.linear``; ``dx`` is ``grad @ W`` and the bias gradient ``grad.sum(0)``, the calls autograd makes for
``nn.Linear``, so each is bit-identical to it. ``dW`` is one ``linear_wgrad_into_`` call on the weight's one buffer
(``kernels/gemm/linear_wgrad_impl.py``): ``torch.mm(grad.t(), x, out=main_grad)`` (a store, beta = 0, reported to
``core.grad_ownership``) or ``main_grad.add_(torch.mm(grad.t(), x))`` (an add), the same product as the returned path's
``grad.t().mm(x)``. Autograd gets the cached dummy gradient for the weight, which the framework's hook drops unread.
The bias gradient is returned as usual (a framework routes the small gradients itself).

``wgrad_overwrite`` is the caller's choice, per call: ``True`` stores (a contiguous ``main_grad`` of the weight's
dtype; whatever the buffer held is replaced, so only when this is the step's single contribution to it), ``False``
adds, and neither reads an environment variable or a buffer address, so the call compiles (``torch.compile``,
``fullgraph=True``) with ``main_grad`` views of one flat buffer without a clone of it. ``None`` (the default) lets
``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` and the buffer decide at runtime in backward, as for ``gemm_fp6``. The weight
must carry ``main_grad`` and ``grad_added_to_main_grad``: the call marks the weight (so the framework's hook does not
add the placeholder) unless the caller has marked it already (a caller that compiles the call may mark it before it,
and the call then only checks it). A weight used twice in one step would have its first gradient erased by a store: the
op cannot see that, and detecting it is the caller's job.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from primus_turbo.common import envs
from primus_turbo.pytorch.kernels.gemm.linear_wgrad_impl import linear_wgrad_into_
from primus_turbo.pytorch.ops.utils import (
    _main_grad_placeholder,
    _release_main_grad_claims,
)

__all__ = ["linear_main_grad"]


class LinearMainGradFunction(torch.autograd.Function):
    """``F.linear`` with the weight gradient written into ``weight.main_grad`` when asked to. The weight is saved (not
    its ``main_grad`` view: saving a view of a flat gradient buffer would trip the version check when another view
    accumulates) and ``main_grad`` is read in backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        to_main_grad: bool,
        wgrad_overwrite: Optional[bool],
    ):
        ctx.to_main_grad = to_main_grad and weight.requires_grad
        ctx.wgrad_overwrite = wgrad_overwrite
        ctx.save_for_backward(x, weight)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        n, k = weight.shape
        grad = grad_out.reshape(-1, n)
        if grad.dtype != x.dtype:
            grad = grad.to(x.dtype)
        grad_x = torch.mm(grad, weight).reshape(x.shape) if ctx.needs_input_grad[0] else None
        grad_bias = grad.sum(0) if ctx.needs_input_grad[2] else None
        grad_weight = None
        if ctx.needs_input_grad[1]:
            x2 = x.reshape(-1, k)
            if ctx.to_main_grad:
                overwrite = ctx.wgrad_overwrite
                if (
                    overwrite is None
                ):  # no choice made: the switch decides, and with it on the op asks the buffer
                    overwrite = None if envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT else False
                linear_wgrad_into_(grad, x2, weight.main_grad, overwrite)
                grad_weight = _main_grad_placeholder(weight)  # never read: the gradient is in main_grad
            else:
                grad_weight = torch.mm(grad.t(), x2)
        return grad_x, grad_weight, grad_bias, None, None


def _claim_main_grad(weight: torch.Tensor, wgrad_overwrite: Optional[bool]) -> list:
    """Check that ``weight`` carries a ``main_grad`` of its own shape on its own device (``_setup_fused_grad_accum``'s
    checks, plus a contiguous buffer of the weight's dtype for a store: ``torch.mm(out=)`` writes only that) and mark it
    ``grad_added_to_main_grad``, so the framework's hook does not add the placeholder. A weight the caller has already
    marked is checked the same way and not written again, so a caller that compiles the call can mark it before it; one
    that fails a check is left unmarked. Shapes, dtypes and strides only: the buffer's address is not read. Returns
    ``[weight]`` if this call marked it and ``[]`` if the caller had, for the call to release
    (``_release_main_grad_claims``) if the forward raises."""
    marked = getattr(weight, "grad_added_to_main_grad", None)
    assert marked is not None, "weight.grad_added_to_main_grad must be set up before the call."
    assert hasattr(weight, "main_grad"), "weight.main_grad must be set up before the call."
    main_grad = weight.main_grad
    assert isinstance(main_grad, torch.Tensor) and main_grad.shape == weight.shape, (
        "weight.main_grad must be a tensor with the same shape as weight"
    )
    if main_grad.device != weight.device:
        raise ValueError(
            f"linear_main_grad: weight.main_grad must be on the weight's device {weight.device}, got {main_grad.device}."
        )
    if wgrad_overwrite and (main_grad.dtype != weight.dtype or not main_grad.is_contiguous()):
        raise ValueError(
            f"linear_main_grad: wgrad_overwrite=True but weight.main_grad is a {main_grad.dtype} "
            f"{'contiguous' if main_grad.is_contiguous() else 'non-contiguous'} buffer: a store needs a contiguous "
            f"{weight.dtype} one (accumulate into any other with wgrad_overwrite=False)."
        )
    if marked:
        return []
    weight.grad_added_to_main_grad = True
    return [weight]


def _check_operands(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> None:
    if weight.ndim != 2:
        raise ValueError(f"linear_main_grad: weight must be 2D [N, K], got {weight.ndim}D.")
    if x.ndim < 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"linear_main_grad: x must be at least 2D with K = {weight.shape[1]} as its last dimension, got "
            f"{tuple(x.shape)}."
        )
    for name, tensor in (("x", x), ("weight", weight), ("bias", bias)):
        if tensor is None:
            continue
        if not tensor.is_floating_point() or tensor.dtype != x.dtype:
            raise TypeError(
                f"linear_main_grad operands must share one floating-point dtype, got x={x.dtype} and "
                f"{name}={tensor.dtype}."
            )
        if tensor.device != x.device:
            raise ValueError(
                f"linear_main_grad operands must share one device, got x on {x.device} and {name} on {tensor.device}."
            )
    if bias is not None and tuple(bias.shape) != (weight.shape[0],):
        raise ValueError(
            f"linear_main_grad: bias must have shape ({weight.shape[0]},), got {tuple(bias.shape)}."
        )


def linear_main_grad(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[bool] = None,
) -> torch.Tensor:
    """``x @ weight.T + bias`` (``torch.nn.functional.linear``) with autograd and, with
    ``fuse_bgrad_accum_pattern="megatron"``, the weight gradient written into ``weight.main_grad`` (module docstring).

    Args:
        x: Input, ``[..., K]``, a floating-point tensor.
        weight: ``[N, K]`` (a ``torch.nn.Linear`` weight), the dtype of ``x``.
        bias: ``[N]`` or ``None``; its gradient is returned as usual.
        fuse_bgrad_accum_pattern: ``"megatron"`` writes the weight's gradient into ``weight.main_grad`` (which, with
            ``weight.grad_added_to_main_grad``, the weight must carry) and returns a placeholder for it. ``None`` (the
            default) returns the gradient normally, as ``F.linear`` does.
        wgrad_overwrite: only with ``fuse_bgrad_accum_pattern="megatron"``: ``True`` stores the gradient with beta = 0
            (a contiguous ``main_grad`` of the weight's dtype, replaced), ``False`` adds it. ``None`` (the default)
            lets ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` and the buffer decide at runtime in backward. The caller
            may set ``grad_added_to_main_grad`` before the call (the op then only checks it), and detects a weight
            used twice in one step; each distinct value compiles once under ``torch.compile``.

    Returns:
        ``[..., N]`` tensor.

    Example::

        >>> x = torch.randn(32, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        >>> w = torch.nn.Parameter(torch.randn(18432, 3072, device="cuda", dtype=torch.bfloat16))
        >>> w.main_grad, w.grad_added_to_main_grad = torch.zeros_like(w), False
        >>> out = linear_main_grad(x, w, None, "megatron", wgrad_overwrite=False)  # [32, 18432]
    """
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )
    if wgrad_overwrite is not None:
        if not isinstance(wgrad_overwrite, bool):
            raise ValueError(
                f"linear_main_grad: wgrad_overwrite must be None or a bool, got {wgrad_overwrite!r}."
            )
        if fuse_bgrad_accum_pattern is None:
            raise ValueError(
                "linear_main_grad: wgrad_overwrite chooses how the weight gradient goes to main_grad: it needs "
                "fuse_bgrad_accum_pattern='megatron'."
            )
    _check_operands(x, weight, bias)

    to_main_grad = fuse_bgrad_accum_pattern is not None
    claimed = []
    if to_main_grad:
        if torch.is_grad_enabled() and weight.requires_grad:
            claimed = _claim_main_grad(weight, wgrad_overwrite)
        else:  # no gradient of the weight will be computed: nothing goes to main_grad, and the weight needs none
            to_main_grad, wgrad_overwrite = False, None
    try:
        return LinearMainGradFunction.apply(x, weight, bias, to_main_grad, wgrad_overwrite)
    except Exception:
        # a refused call leaves the weight unmarked: the caller may fall back to another path with it
        _release_main_grad_claims(claimed)
        raise
