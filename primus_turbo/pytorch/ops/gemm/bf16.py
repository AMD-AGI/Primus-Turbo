###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM for bf16, fp16 and fp32 with autograd.

This file says what a training step computes: which products, what is saved for the backward, and
where a gradient goes. Which kernel computes a product is decided in ``primus_turbo/pytorch/ops/gemm/dispatch/api.py``.
"""

from typing import Union

import torch

from primus_turbo.pytorch.ops.gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum

__all__ = ["gemm"]

_torch_custom_op_wrapper = torch.library.custom_op


# The products as operators of the "primus_turbo" library: torch.compile traces a call as one node, by the
# shape its fake function returns, and the choice of a kernel is made when the node runs.


@_torch_custom_op_wrapper("primus_turbo::gemm_impl", mutates_args=(), device_types="cuda")
def gemm_impl(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
) -> torch.Tensor:
    """``op(a) @ op(b)``, transposed when ``trans_c``."""
    return dispatch.gemm(a, trans_a, b, trans_b, out_dtype, trans_c)


@gemm_impl.register_fake
def gemm_impl_meta(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
) -> torch.Tensor:
    return torch.empty(*_out_shape(a, trans_a, b, trans_b, trans_c), dtype=out_dtype, device=a.device)


@_torch_custom_op_wrapper("primus_turbo::gemm_accum_impl", mutates_args={"out"}, device_types="cuda")
def gemm_accum_impl(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    out: torch.Tensor,
) -> None:
    """``out += op(a) @ op(b)``, transposed when ``trans_c``."""
    dispatch.gemm_add(a, trans_a, b, trans_b, out_dtype, trans_c, out)


@gemm_accum_impl.register_fake
def gemm_accum_impl_meta(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    out: torch.Tensor,
) -> None:
    shape = _out_shape(a, trans_a, b, trans_b, trans_c)
    assert tuple(out.shape) == shape, f"out shape {tuple(out.shape)} must equal {shape}"


def _out_shape(a, trans_a, b, trans_b, trans_c):
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    (m, k), (kb, n) = a.shape[::-1] if trans_a else a.shape, b.shape[::-1] if trans_b else b.shape
    assert k == kb, f"GEMM K mismatch: a has K={k}, b has K={kb}"
    return (n, m) if trans_c else (m, n)


class GemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
    ):
        assert a.dim() == 2 and b.dim() == 2, "Only 2D GEMM is supported"
        _, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        # FWD
        # out    = a * b
        # [M, N] = [M, K] * [K, N]
        out = gemm_impl(a, trans_a, b, trans_b, out_dtype, False)
        # Save for bwd
        if a.requires_grad or b.requires_grad:
            ctx.save_for_backward(a, b)
            ctx.trans_a = trans_a
            ctx.trans_b = trans_b
            ctx.main_grad = main_grad  # None: the weight gradient is returned
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors

        # AGrad
        # grad_a = grad_out * b^T
        grad_a = gemm_impl(grad_out, False, b, not ctx.trans_b, a.dtype, ctx.trans_a)

        # BGrad
        # grad_b = a^T * grad_out
        wgrad = (a, not ctx.trans_a, grad_out, False, b.dtype, ctx.trans_b)
        if ctx.main_grad is None:
            grad_b = gemm_impl(*wgrad)
        else:
            # Straight into main_grad: forward already flagged the weight, so the training framework's own
            # accumulation step stands down.
            gemm_accum_impl(*wgrad, ctx.main_grad)
            grad_b = _get_dummy_wgrad(ctx.main_grad.shape, b.dtype)

        return grad_a, grad_b, None, None, None, None


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: torch.dtype | None = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
) -> torch.Tensor:
    """General matrix multiplication (GEMM) for BF16/FP16/FP32, supporting autograd.

    Args:
        a: Input matrix A with shape (M, K), must be 2D tensor
        b: Input matrix B with shape (K, N) or (N, K), must be 2D tensor
        trans_a: Whether to transpose matrix A
        trans_b: Whether to transpose matrix B, if True B shape is (N, K)
        out_dtype: Output data type, defaults to None (auto-inferred)
        fuse_bgrad_accum_pattern: Enables fusing the weight-gradient accumulation
            into the wgrad GEMM epilogue, so backward writes ``b.main_grad``
            directly instead of returning a gradient the framework then adds.
            ``"megatron"`` is the only supported pattern; ``b`` must carry
            ``main_grad`` / ``grad_added_to_main_grad``. Defaults to None (no fusion).

    Returns:
        torch.Tensor: Output matrix with shape (M, N)
    """
    if out_dtype is None:
        out_dtype = torch.promote_types(a.dtype, b.dtype)
    return GemmFunction.apply(a, b, trans_a, trans_b, out_dtype, fuse_bgrad_accum_pattern)
