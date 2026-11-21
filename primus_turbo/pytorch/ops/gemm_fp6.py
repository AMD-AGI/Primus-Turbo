###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 (E2M3) GEMM with autograd.

Forward, dgrad and wgrad all run A6W6 on one backend of the dispatcher: Turbo's native FlyDSL GEMM by default, AITER's
``gemm_a6w6`` as the other (``Float6QuantConfig.default_backend``, ``set_gemm_backend``). Each operand is packed once
per pass by the dual packer, which returns it packed along both of its axes; any operand
layout is then a matter of which of the two packs each GEMM reads:

    a: [M, K] (trans_a=False) or [K, M] (trans_a=True)
    b: [K, N] (trans_b=False) or [N, K] (trans_b=True)

    forward  out[M, N] = A @ B        contracts K
    dgrad    grad_A    = grad_out @ B.T   contracts N
    wgrad    grad_B    = A.T @ grad_out   contracts M

Forward saves only the packs backward reads (the operands contracted along M and N).

With ``fuse_bgrad_accum_pattern="megatron"`` the weight gradient goes to ``b.main_grad``
instead of being returned. The A6W6 GEMM has no accumulate (beta=1) epilogue, so by default
wgrad is computed and then added into ``main_grad``. With
``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1`` -- the switch the grouped MXFP4 wgrad uses for the
same contract -- and a bf16 ``main_grad``, wgrad is instead stored straight into ``main_grad``
(beta=0, no separate add) and the slice is reported to ``core.grad_ownership`` as overwritten.
That replaces whatever ``main_grad`` held, so enable it only when every optimizer step makes a
single contribution to each weight's ``main_grad``.
"""

from typing import Optional

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_TILE_SIZE,
    Float6QuantConfig,
    ScalingGranularity,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    gemm_fp6_impl,
    gemm_fp6_out_impl,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
    quantize_mxfp6_dual,
)
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum

__all__ = ["gemm_fp6"]


def _default_backend(config: Float6QuantConfig) -> Optional[int]:
    """``config.default_backend`` as the ``BackendType`` value the GEMM ops take (``None``: FLYDSL)."""
    return None if config.default_backend is None else config.default_backend.value


def _wgrad_overwrite_enabled(main_grad: torch.Tensor) -> bool:
    """Whether wgrad may be stored straight into ``main_grad`` (beta=0) rather than added.

    Needs the opt-in, a buffer the bf16-only GEMM can write, and no CUDA graph capture (the
    ownership record is a Python side effect a replay would not repeat).
    """
    return (
        envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT
        and main_grad.dtype == torch.bfloat16
        and main_grad.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
    )


class FP6GemmMXFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float6QuantConfig,
        fuse_bgrad_accum_pattern: Optional[str],
    ):
        supported, reason = check_mxfp6_support(a.device)
        if not supported:
            raise RuntimeError(reason)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
        n = b.shape[0] if trans_b else b.shape[1]
        granularity = config.granularity.value

        a_row, a_row_s, a_col, a_col_s = quantize_mxfp6_dual(a)
        b_row, b_row_s, b_col, b_col_s = quantize_mxfp6_dual(b)
        # Packs of A and B contracting K (forward), and contracting M / N (backward). A row
        # pack contracts the tensor's last axis, a column pack its first.
        a_k, a_m = ((a_col, a_col_s), (a_row, a_row_s)) if trans_a else ((a_row, a_row_s), (a_col, a_col_s))
        b_k, b_n = ((b_row, b_row_s), (b_col, b_col_s)) if trans_b else ((b_col, b_col_s), (b_row, b_row_s))

        default_backend = _default_backend(config)
        out = gemm_fp6_impl(*a_k, *b_k, m, n, k, out_dtype, granularity, default_backend=default_backend)

        ctx.save_for_backward(*a_m, *b_n)
        ctx.mnk = (m, n, k)  # the blobs carry no shape
        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.granularity = granularity
        ctx.default_backend = default_backend
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.b_shape, ctx.b_dtype = b.shape, b.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_m, a_m_s, b_n, b_n_s = ctx.saved_tensors
        m, n, k = ctx.mnk
        out_dtype, granularity, default_backend = ctx.out_dtype, ctx.granularity, ctx.default_backend

        if grad_out.dtype not in (torch.bfloat16, torch.float16):
            grad_out = grad_out.to(out_dtype)
        grad_out = grad_out.contiguous()
        g_n, g_n_s, g_m, g_m_s = quantize_mxfp6_dual(grad_out)  # contract N, contract M

        # dgrad contracts N: [M, K] = g @ B^T, or its transpose [K, M] by swapping operands.
        if ctx.trans_a:
            grad_a = gemm_fp6_impl(
                b_n, b_n_s, g_n, g_n_s, k, m, n, out_dtype, granularity, default_backend=default_backend
            )
        else:
            grad_a = gemm_fp6_impl(
                g_n, g_n_s, b_n, b_n_s, m, k, n, out_dtype, granularity, default_backend=default_backend
            )

        # wgrad contracts M: [N, K] = g^T @ A, or [K, N] by swapping operands. Either way the
        # result has b's own shape.
        wgrad_operands = (g_m, g_m_s, a_m, a_m_s, n, k) if ctx.trans_b else (a_m, a_m_s, g_m, g_m_s, k, n)
        if not ctx.fuse_bgrad_accum:
            grad_b = gemm_fp6_impl(
                *wgrad_operands, m, out_dtype, granularity, default_backend=default_backend
            )
        else:
            main_grad = ctx.main_grad
            if _wgrad_overwrite_enabled(main_grad):
                gemm_fp6_out_impl(
                    *wgrad_operands[:4],
                    main_grad,
                    *wgrad_operands[4:],
                    m,
                    granularity,
                    record_ownership=True,
                    default_backend=default_backend,
                )
            else:
                main_grad.add_(
                    gemm_fp6_impl(*wgrad_operands, m, out_dtype, granularity, default_backend=default_backend)
                )
            # Megatron still expects a tensor here (its hooks stay on the main thread); the
            # contents are never read.
            grad_b = _get_dummy_wgrad(ctx.b_shape, ctx.b_dtype)

        return grad_a, grad_b, None, None, None, None, None


def gemm_fp6(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    config: Optional[Float6QuantConfig] = None,
    fuse_bgrad_accum_pattern: Optional[str] = None,
) -> torch.Tensor:
    """GEMM with MXFP6 (E2M3) quantization of both operands, supporting autograd.

    Computes ``op(a) @ op(b)`` with ``op(x) = x.T`` when the matching ``trans_*`` is set.
    Both operands, and ``grad_out`` in backward, are quantized to MXFP6 with per-1x32 E8M0
    scales and a 32-point Hadamard rotation along each GEMM's contraction axis; forward,
    dgrad and wgrad all run the A6W6 GEMM of one backend (FLYDSL by default, or AITER). gfx950 only.

    Args:
        a: Activation, 2D, ``[M, K]`` (or ``[K, M]`` with ``trans_a``). bf16 or fp16.
        b: Weight, 2D, ``[K, N]`` (or ``[N, K]`` with ``trans_b``). Same dtype and device as ``a``.
        trans_a: Whether ``a`` is stored transposed.
        trans_b: Whether ``b`` is stored transposed (``True`` for a ``torch.nn.Linear`` weight).
        out_dtype: Output dtype; bf16 only (the A6W6 GEMM writes bf16). ``None`` means bf16.
        config: :class:`Float6QuantConfig`; ``None`` means the default.
        fuse_bgrad_accum_pattern: ``"megatron"`` sends the weight gradient to ``b.main_grad``
            (``b`` must carry ``main_grad`` and ``grad_added_to_main_grad``) and returns a dummy
            gradient for ``b``; see the module docstring for the overwrite mode. ``None`` (the
            default) returns the weight gradient normally.

    M, N and K must each be a multiple of 256: each of them is an output dimension of one of
    the three GEMMs (dgrad writes ``[M, K]``, wgrad ``[N, K]``).

    Returns:
        ``[M, N]`` tensor in bf16.

    Example::

        >>> a = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
        >>> w = torch.randn(1024, 3072, device="cuda", dtype=torch.bfloat16)
        >>> out = gemm_fp6(a, w, trans_b=True)  # [4096, 1024]
    """
    if config is None:
        config = Float6QuantConfig()
    if not isinstance(config, Float6QuantConfig):
        raise TypeError(f"config must be a Float6QuantConfig, got {type(config).__name__}")
    if config.granularity != ScalingGranularity.MX_BLOCKWISE:
        raise ValueError(f"Unsupported MXFP6 ScalingGranularity: {config.granularity}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Only 2D tensors are supported, got a={a.ndim}D and b={b.ndim}D")
    if a.device != b.device:
        raise ValueError(
            f"MXFP6 GEMM operands must share one device, got a on {a.device} and b on {b.device}."
        )
    if a.dtype != b.dtype or a.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            f"MXFP6 GEMM operands must both be bf16 or both fp16, got a={a.dtype} and b={b.dtype}."
        )

    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    k_b, n = (b.shape[1], b.shape[0]) if trans_b else (b.shape[0], b.shape[1])
    if k != k_b:
        raise ValueError(
            f"K mismatch: a is {tuple(a.shape)} (trans_a={trans_a}) and b is {tuple(b.shape)} (trans_b={trans_b})."
        )
    misaligned = {name: dim for name, dim in (("M", m), ("N", n), ("K", k)) if dim % MXFP6_TILE_SIZE}
    if misaligned:
        raise ValueError(
            f"MXFP6 GEMM with autograd needs M, N and K to be multiples of {MXFP6_TILE_SIZE}, got "
            f"{', '.join(f'{name}={dim}' for name, dim in misaligned.items())}. K is included "
            "because dgrad and wgrad write it as an output dimension."
        )
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )

    if out_dtype is None:
        out_dtype = torch.bfloat16
    if out_dtype != torch.bfloat16:
        raise ValueError(f"MXFP6 GEMM only supports a bf16 output, got {out_dtype}.")

    return FP6GemmMXFunction.apply(a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern)
