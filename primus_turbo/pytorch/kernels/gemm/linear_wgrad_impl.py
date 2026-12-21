###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The weight gradient of a plain (unquantized) linear, written into a caller-owned gradient buffer:
``primus_turbo::linear_wgrad_into_``, the op behind ``linear_main_grad``.

``linear_wgrad_into_(grad, x, main_grad, overwrite)`` computes ``grad^T @ x`` with the GEMM call autograd makes for
``torch.nn.Linear`` (``grad.t().mm(x)``, ``[N, K]``) and puts it into ``main_grad``:

* ``overwrite=True``: ``torch.mm(grad.t(), x, out=main_grad)``, a store (beta = 0) that replaces what the buffer held,
  reported to ``core.grad_ownership`` at ``main_grad``'s own address (not under CUDA graph capture: the record is a Python
  side effect a replay would not repeat). Needs a contiguous ``main_grad`` of the operands' dtype; correct only when
  this is the step's single contribution to the buffer, which the caller decides.
* ``overwrite=False``: ``main_grad.add_(torch.mm(grad.t(), x))``, the returned gradient added as a framework's
  accumulation hook adds it. It is two operations on purpose: ``addmm_`` would add inside the GEMM's epilogue and round
  once, where the returned-gradient path rounds the product to the weight's dtype first, and the two would differ in
  the last bit.
* ``overwrite=None``: a store when the buffer allows it (``_can_store``, asked here at runtime), else an add.

The op mutates this one buffer and nothing else, and that is deliberate (``mlp_fp6_impl`` has the account): a
framework whose ``main_grad``s are views of one flat gradient buffer calls it once per weight, so ``torch.compile``
reinplaces each call without cloning the storage.

The GEMM is whatever ATen picks for the product of those operands: no kernel of its own, so the result is that of the
returned-gradient path (``torch.mm`` of the same operands) bit for bit.
"""

from typing import Optional

import torch

from primus_turbo.pytorch.core import grad_ownership

__all__ = ["linear_wgrad_into_"]


def _record_overwrite(main_grad: torch.Tensor) -> None:
    """Report ``main_grad`` as fully replaced (not under CUDA graph capture, which only a CUDA buffer can be in)."""
    if not (main_grad.is_cuda and torch.cuda.is_current_stream_capturing()):
        grad_ownership.record_overwrite(main_grad)


def _check_linear_wgrad_into(
    grad: torch.Tensor, x: torch.Tensor, main_grad: torch.Tensor, overwrite: Optional[bool]
) -> None:
    """The checks of ``linear_wgrad_into_`` that its fake makes as well (metadata only: ``data_ptr()`` is not readable on
    a traced tensor): 2-D ``grad [M, N]`` and ``x [M, K]`` of one floating dtype on one device, ``main_grad`` a
    floating-point ``[N, K]`` buffer on that device, and for a store a contiguous one of the operands' dtype."""
    if grad.ndim != 2 or x.ndim != 2 or grad.shape[0] != x.shape[0]:
        raise ValueError(
            f"linear_wgrad_into_: expected 2D grad [M, N] and x [M, K] with one M, got {tuple(grad.shape)} and "
            f"{tuple(x.shape)}."
        )
    if not grad.is_floating_point() or grad.dtype != x.dtype:
        raise TypeError(
            f"linear_wgrad_into_: grad and x must share one floating-point dtype, got {grad.dtype} and {x.dtype}."
        )
    n, k = grad.shape[1], x.shape[1]
    if main_grad.ndim != 2 or tuple(main_grad.shape) != (n, k):
        raise ValueError(
            f"linear_wgrad_into_: main_grad must be a [{n}, {k}] buffer, got {tuple(main_grad.shape)}."
        )
    if not main_grad.is_floating_point():
        raise TypeError(
            f"linear_wgrad_into_: main_grad must be a floating-point buffer, got {main_grad.dtype}."
        )
    if grad.device != x.device or main_grad.device != grad.device:
        raise ValueError(
            f"linear_wgrad_into_: grad, x and main_grad must share one device, got {grad.device}, {x.device} "
            f"and {main_grad.device}."
        )
    if overwrite and (main_grad.dtype != grad.dtype or not main_grad.is_contiguous()):
        raise ValueError(
            f"linear_wgrad_into_: a store (overwrite=True) needs a contiguous {grad.dtype} main_grad, got a "
            f"{main_grad.dtype} {'contiguous' if main_grad.is_contiguous() else 'non-contiguous'} one "
            "(accumulate into any other with overwrite=False)."
        )


def _can_store(grad: torch.Tensor, main_grad: torch.Tensor) -> bool:
    """Whether a store (beta = 0) into ``main_grad`` is possible: the operands' dtype, contiguous, and no CUDA graph
    capture. Asked in the op body, where it can be, for ``overwrite=None``."""
    return (
        main_grad.dtype == grad.dtype
        and main_grad.is_contiguous()
        and not (main_grad.is_cuda and torch.cuda.is_current_stream_capturing())
    )


def _linear_wgrad_into(
    grad: torch.Tensor, x: torch.Tensor, main_grad: torch.Tensor, overwrite: Optional[bool]
) -> None:
    """Body of ``linear_wgrad_into_``."""
    if overwrite is None:
        overwrite = _can_store(grad, main_grad)
    _check_linear_wgrad_into(grad, x, main_grad, overwrite)
    if overwrite:
        torch.mm(grad.t(), x, out=main_grad)
        _record_overwrite(main_grad)
    else:
        main_grad.add_(torch.mm(grad.t(), x))


@torch.library.custom_op("primus_turbo::linear_wgrad_into_", mutates_args=("main_grad",))
def linear_wgrad_into_(
    grad: torch.Tensor,
    x: torch.Tensor,
    main_grad: torch.Tensor,
    overwrite: Optional[bool] = False,
) -> None:
    """``main_grad[N, K] = grad[M, N]^T @ x[M, K]``: the weight gradient of ``y = x @ W^T`` (``W [N, K]``) written into a
    caller-owned gradient buffer (module docstring): with ``overwrite`` stored with beta = 0 and reported to
    ``core.grad_ownership`` at ``main_grad``'s own address (what the buffer held is replaced, so the caller sets it only
    for a contiguous buffer of the operands' dtype that has no other contribution this step), otherwise added into it.
    ``overwrite=None`` stores when the buffer allows it and adds otherwise. It mutates this one buffer and nothing
    else."""
    _linear_wgrad_into(grad, x, main_grad, overwrite)


@linear_wgrad_into_.register_fake
def _linear_wgrad_into_fake(
    grad: torch.Tensor,
    x: torch.Tensor,
    main_grad: torch.Tensor,
    overwrite: Optional[bool] = False,
) -> None:
    _check_linear_wgrad_into(grad, x, main_grad, overwrite)
    return None
