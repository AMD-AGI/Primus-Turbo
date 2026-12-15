###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from functools import partial
from typing import Optional, Union

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.deferred_wgrad import WgradDefer, prepare_wgrad_sink
from primus_turbo.pytorch.kernels.gemm.gemm_impl import gemm_accum_impl, gemm_impl
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum

__all__ = ["gemm"]


def _bgrad_gemm_impl_wrapper(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    default_backend: int,
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the wgrad GEMM, accumulating into ``out`` when asked to.

    Returns the weight gradient for autograd, or a dummy buffer when the wgrad went
    straight into ``out``: forward already flagged the weight, so the training
    framework's own accumulation step stands down. Megatron still expects a tensor
    rather than None there, so its backward hooks stay on the main thread; the
    contents are never read. It is handed back in the weight's own dtype, since a
    mismatch would make autograd allocate and cast a full-size copy.
    """
    inputs = (a, trans_a, b, trans_b, out_dtype, trans_c)

    if not inplace_add_to_out:
        return gemm_impl(*inputs, default_backend=default_backend)

    assert out is not None, "out should not be None when inplace_add_to_out is True"
    # The wgrad keeps the caller's default backend: hipBLASLt and Triton both carry the
    # beta=1 epilogue. Backends without it report `inplace_add_to_out` as unsupported,
    # which keeps an explicitly pinned backend or auto-tune from silently landing
    # somewhere that ignores `out`.
    gemm_accum_impl(*inputs, out=out, default_backend=default_backend)

    return _get_dummy_wgrad(out.shape, out_dtype)


def _gemm_wgrad(
    a: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    trans_a: bool,
    trans_b: bool,
    b_dtype: torch.dtype,
    fuse_bgrad_accum: bool = False,
    main_grad: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The wgrad GEMM of ``GemmFunction``: grad_b = a^T * grad_out. The immediate backward and a deferred
    ``WgradTask`` both call this, with the same operands."""
    return _bgrad_gemm_impl_wrapper(
        a,
        not trans_a,
        grad_out,
        False,
        b_dtype,
        trans_b,
        default_backend=BackendType.HIPBLASLT.value,
        inplace_add_to_out=fuse_bgrad_accum,
        out=main_grad,
    )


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
        defer: Optional[WgradDefer] = None,
    ):
        assert a.dim() == 2 and b.dim() == 2, "Only 2D GEMM is supported"
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        # FWD
        # out    = a * b
        # [M, N] = [M, K] * [K, N]
        out = gemm_impl(a, trans_a, b, trans_b, out_dtype, False, default_backend=BackendType.HIPBLASLT.value)
        # Save for bwd
        if a.requires_grad or b.requires_grad:
            ctx.save_for_backward(a, b)
            ctx.trans_a = trans_a
            ctx.trans_b = trans_b
            ctx.fuse_bgrad_accum = fuse_bgrad_accum
            ctx.main_grad = main_grad
            ctx.defer = defer  # set: dW is handed to defer.sink as a task, not computed in backward
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        if ctx.defer is not None:
            ctx.defer.check_alias(b)

        # AGrad
        # grad_a = grad_out * b^T
        grad_a = gemm_impl(
            grad_out,
            False,
            b,
            not ctx.trans_b,
            a.dtype,
            ctx.trans_a,
            default_backend=BackendType.HIPBLASLT.value,
        )

        # BGrad
        # grad_b = a^T * grad_out
        wgrad = partial(_gemm_wgrad, trans_a=ctx.trans_a, trans_b=ctx.trans_b, b_dtype=b.dtype)
        if ctx.defer is not None:
            ctx.defer.push(wgrad, (a, grad_out), f"gemm a{tuple(a.shape)} grad_out{tuple(grad_out.shape)}")
            grad_b = None
        else:
            grad_b = wgrad(a, grad_out, fuse_bgrad_accum=ctx.fuse_bgrad_accum, main_grad=ctx.main_grad)

        return grad_a, grad_b, None, None, None, None, None


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: torch.dtype | None = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
    *,
    wgrad_sink=None,
) -> torch.Tensor:
    """General matrix multiplication (GEMM) for BF16/FP16, supporting autograd.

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
        wgrad_sink: Defers the weight gradient (keyword-only). An object with ``push(task)``: backward then
            computes dX as usual but, instead of dW, pushes a :class:`~primus_turbo.pytorch.core.deferred_wgrad.WgradTask`
            and returns no gradient for ``b``; the task's ``compute()`` runs the same wgrad GEMM later and the
            caller hands the result to ``b``. ``b`` must be a leaf ``Parameter``; not combinable with
            ``fuse_bgrad_accum_pattern``. The call runs outside ``torch.compile`` (a graph break). Defaults to
            None: the ordinary autograd path, unchanged.

    Returns:
        torch.Tensor: Output matrix with shape (M, N)
    """
    assert a.ndim == 2 and b.ndim == 2, "Only 2D tensors are supported"
    if out_dtype is None:
        out_dtype = torch.promote_types(a.dtype, b.dtype)
    if wgrad_sink is not None:
        return _gemm_deferred(a, b, trans_a, trans_b, out_dtype, fuse_bgrad_accum_pattern, wgrad_sink)
    return GemmFunction.apply(a, b, trans_a, trans_b, out_dtype, fuse_bgrad_accum_pattern, None)


@torch._dynamo.disable(
    recursive=True,
    reason="a deferred weight gradient pushes a task from the backward, which a traced backward cannot do.",
)
def _gemm_deferred(a, b, trans_a, trans_b, out_dtype, fuse_bgrad_accum_pattern, wgrad_sink) -> torch.Tensor:
    b_in, defer = prepare_wgrad_sink(
        wgrad_sink, b, op="gemm", fuse_bgrad_accum_pattern=fuse_bgrad_accum_pattern
    )
    return GemmFunction.apply(a, b_in, trans_a, trans_b, out_dtype, None, defer)
