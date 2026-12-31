###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP4 backward of the "h16_all" recipe, for a forward that saves its own column packs.

Every backward operand is rotated with the block-diagonal 16-point Hadamard along its own contraction axis and quantized
per 32 values with an E8M0 scale (round to nearest)::

    g_row, g_col (+ g_bias) = pack4(g), pack4(g^T) (+ column sums)    both from the H16 dual packer of g
    grad_x [M, K] = gemm_fp4(g_row, w_col)                            contract N; w_col = pack4(w^T) [K, N/2]
    grad_w [N, K] = gemm_fp4(g_col, x_col)                            contract M; x_col = pack4(x^T) [K, M/2]

The forward saves ``x_col`` (and a forward that packs the weight saves ``w_col``). ``gemm_mxfp4_h16_bwd_impl`` is the op the
backward of the tensorwise FP8 forward of ``gemm_fp8`` calls (``Float8QuantConfig`` TENSORWISE, DELAYED, with an ``E2M1_X2``
backward), on packs that are already made. ``_mxfp4_h16_bwd_core`` is its body: it takes the weight's pack as a callable, so
a forward that holds a pre-quantized weight can hand it views of its planes. The two GEMMs are the FlyDSL MXFP4 kernels,
called through the stock MXFP4 dispatcher with FLYDSL pinned, so neither the process-wide autotune nor an MXFP4 backend
setting can send them to another backend. The packers load when an op first runs: importing this module loads no kernel, and
no environment variable selects one.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.backend import BackendChoice, BackendType
from primus_turbo.pytorch.core.low_precision import (
    ScalingGranularity,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock import (
    GEMMFP4KernelDispatcher,
)

__all__ = [
    "MXFP4_H16_K_ALIGN",
    "MXFP4_H16_M_ALIGN",
    "MXFP4_H16_N_ALIGN",
    "gemm_mxfp4_h16_bwd_impl",
    "mxfp4_h16_bwd_shape_error",
]

#: Rows are zero-padded to a multiple of this (the GEMM's M tile and the packers' row blocks).
MXFP4_H16_M_ALIGN = 256
#: Output features of the forward (the dgrad GEMM's contraction) must be a multiple of this.
MXFP4_H16_N_ALIGN = 256
#: Input features of the forward must be a multiple of this (the packers' column tile).
MXFP4_H16_K_ALIGN = 256

# The backend of the backward GEMMs, as a user choice: it outranks autotune and any other setting in the dispatcher.
_FLYDSL_PIN = BackendChoice(backend=BackendType.FLYDSL)


def _padded_rows(m: int) -> int:
    return -(-m // MXFP4_H16_M_ALIGN) * MXFP4_H16_M_ALIGN


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    return t if t.shape[0] == rows else torch.nn.functional.pad(t, (0, 0, 0, rows - t.shape[0]))


def _mxfp4_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor) -> torch.Tensor:
    """``out[rows, cols] = A[rows, c] @ B[cols, c]^T`` on MXFP4 packs with canonical scales, bf16 out: the stock MXFP4
    GEMM dispatcher (the arguments ``primus_turbo::gemm_fp4_impl`` passes it for these operands) with FLYDSL pinned as
    the user backend. A pin is the one setting the dispatcher ranks above autotune, so the process-wide autotune
    (``PRIMUS_TURBO_AUTO_TUNE``) cannot race another backend here, and an MXFP4 backend setting cannot replace it (the
    plan refuses one that is not FLYDSL). The dispatch report counts it as ``user``. A shape FLYDSL cannot take raises."""
    return GEMMFP4KernelDispatcher.dispatch(
        _FLYDSL_PIN,
        _FLYDSL_PIN,
        a=a,
        b=b,
        a_scale_inv=a_s,
        b_scale_inv=b_s,
        out_dtype=torch.bfloat16,
        trans_a=False,
        trans_b=True,
        trans_c=False,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        preshuffled=False,
        allow_narrow_n_tile=True,
    )


def _mxfp4_h16_bwd_core(
    grad_out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    mp: int,
    w_col_pack,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The backward from the checked operands; ``w_col_pack()`` returns the weight's dgrad pack ``(w_col [K, N/2],
    w_col_s [K, N/32])`` (``flydsl_quant_mxfp4_h16_col`` of the weight, or views of a pre-quantized weight's planes), called
    after the pack of ``grad_out`` as the weight's pack always was, and only for ``want_dgrad``."""
    if not (want_dgrad or want_wgrad):
        # Only the bias gradient (a frozen weight and an input that needs none): the column sum of grad_out, which is all
        # it is. No pack and no GEMM, and the saved packs are not read.
        empty = grad_out.new_empty((0,), dtype=torch.bfloat16)
        return empty, empty.clone(), grad_out.sum(dim=0, dtype=torch.float32).to(torch.bfloat16)
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    m = grad_out.shape[0]
    g = _pad_rows(grad_out, mp)
    fp4 = float4_e2m1fn_x2
    # One read of g gives both packs (and the bias gradient), so a gradient that only one GEMM needs still packs both.
    if want_bias_grad:
        g_row, g_row_s, g_col, g_col_s, grad_bias = h16.flydsl_quant_mxfp4_h16_dual_bias(
            g, fp4, bias_fold=True
        )
    else:
        g_row, g_row_s, g_col, g_col_s = h16.flydsl_quant_mxfp4_h16_dual(g, fp4)
        grad_bias = grad_out.new_empty((0,), dtype=torch.bfloat16)
    # dgrad contracts N: [M, K] = g @ w; wgrad contracts M: [N, K] = g^T @ x. Both are A[rows, c] x B[cols, c]^T.
    grad_x = grad_out.new_empty((0,), dtype=torch.bfloat16)
    grad_w = grad_out.new_empty((0,), dtype=torch.bfloat16)
    if want_dgrad:
        w_col, w_col_s = w_col_pack()
        grad_x = _mxfp4_gemm(g_row, g_row_s, w_col, w_col_s)
        if mp != m:
            grad_x = grad_x[:m]
    if want_wgrad:
        grad_w = _mxfp4_gemm(g_col, g_col_s, x_col.view(fp4), x_col_s.view(torch.float8_e8m0fnu))
    return grad_x, grad_w, grad_bias


# ---------------------------------------------------------------------------------------------------------------------
# the op the tensorwise FP8 forward's backward calls: the weight's and the activation's packs are already made
# ---------------------------------------------------------------------------------------------------------------------


def mxfp4_h16_bwd_shape_error(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Optional[str]:
    """Why ``grad_out [M, N]`` (bf16), the weight's dgrad pack (``w_col`` uint8 ``[K, N/2]``, ``w_col_s`` uint8
    ``[K, N/32]``) and, for the weight gradient, the saved ``x_col`` uint8 ``[K, Mp/2]`` and ``x_col_s`` uint8
    ``[K, Mp/32]`` (``Mp``: M rounded up to 256) do not fit the backward, or None. Without ``want_wgrad`` the two saved
    packs are empty and not read; without ``want_dgrad`` the weight's are empty and not read."""
    if not (want_dgrad or want_wgrad):
        return "want_dgrad and want_wgrad are both False, so there is nothing to compute"
    if grad_out.ndim != 2:
        return f"grad_out must be 2D [M, N], got {grad_out.ndim}D"
    if grad_out.dtype != torch.bfloat16 or not grad_out.is_contiguous():
        return f"grad_out must be a contiguous bf16 tensor, got {grad_out.dtype} (contiguous: {grad_out.is_contiguous()})"
    m, n = grad_out.shape
    if m <= 0 or n % MXFP4_H16_N_ALIGN:
        return f"M must be positive and N a multiple of {MXFP4_H16_N_ALIGN}, got M={m} N={n}"
    if n <= 0:
        return (
            f"N must be a positive multiple of {MXFP4_H16_N_ALIGN} (the dgrad GEMM's contraction), got N={n}"
        )
    mp = _padded_rows(m)
    k = None
    if want_dgrad:
        if w_col.ndim != 2 or w_col_s.ndim != 2:
            return f"w_col [K, N/2] and w_col_s [K, N/32] must be 2D, got {w_col.ndim}D and {w_col_s.ndim}D"
        if w_col.dtype != torch.uint8 or w_col_s.dtype != torch.uint8:
            return f"w_col and w_col_s are the weight's uint8 packs, got {w_col.dtype} and {w_col_s.dtype}"
        k = w_col.shape[0]
        if tuple(w_col.shape) != (k, n // 2) or tuple(w_col_s.shape) != (k, n // 32):
            return (
                f"w_col must be [K, N/2] = {(k, n // 2)} and w_col_s [K, N/32] = {(k, n // 32)} for grad_out "
                f"{tuple(grad_out.shape)}, got {tuple(w_col.shape)} and {tuple(w_col_s.shape)}"
            )
        if not (w_col.is_contiguous() and w_col_s.is_contiguous()):
            return "w_col and w_col_s must be contiguous"
    if want_wgrad:
        if x_col.ndim != 2 or x_col_s.ndim != 2:
            return f"x_col [K, Mp/2] and x_col_s [K, Mp/32] must be 2D, got {x_col.ndim}D and {x_col_s.ndim}D"
        if x_col.dtype != torch.uint8 or x_col_s.dtype != torch.uint8:
            return f"x_col and x_col_s are the forward's uint8 packs, got {x_col.dtype} and {x_col_s.dtype}"
        if k is not None and x_col.shape[0] != k:
            return f"x_col has K={x_col.shape[0]} rows but the weight's pack has K={k}"
        k = x_col.shape[0]
        if tuple(x_col.shape) != (k, mp // 2) or tuple(x_col_s.shape) != (k, mp // 32):
            return (
                f"x_col must be [K, Mp/2] = {(k, mp // 2)} and x_col_s [K, Mp/32] = {(k, mp // 32)} (M={m} padded to "
                f"{mp}), got {tuple(x_col.shape)} and {tuple(x_col_s.shape)}"
            )
        if not (x_col.is_contiguous() and x_col_s.is_contiguous()):
            return "x_col and x_col_s must be contiguous"
    if k <= 0:
        return f"K must be a positive multiple of {MXFP4_H16_K_ALIGN} (the packers' column tile), got K={k}"
    if k % MXFP4_H16_K_ALIGN:
        return f"K must be a multiple of {MXFP4_H16_K_ALIGN}, got K={k}"
    return None


def _check_bwd(*args) -> None:
    err = mxfp4_h16_bwd_shape_error(*args)
    if err is not None:
        raise ValueError(f"MXFP4 H16 backward: {err}")


@torch.library.custom_op("primus_turbo::gemm_mxfp4_h16_bwd_impl", mutates_args=(), device_types="cuda")
def gemm_mxfp4_h16_bwd_impl(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The MXFP4 H16 backward of a forward that saved its packs: ``(grad_x [M, K], grad_w [N, K])`` in bf16 from
    ``grad_out [M, N]`` (bf16), the weight's dgrad pack (``w_col`` uint8 ``[K, N/2]``, ``w_col_s`` uint8 ``[K, N/32]``: the
    bytes of ``flydsl_quant_mxfp4_h16_col(w)``) and the activation's wgrad pack (``x_col`` uint8 ``[K, Mp/2]``,
    ``x_col_s`` uint8 ``[K, Mp/32]``, ``Mp`` = M rounded up to 256, packed from the zero-padded activation). One H16 dual
    pack of ``grad_out`` (zero-padded to ``Mp`` rows) then the two FlyDSL MXFP4 GEMMs; ``grad_x`` is empty (its GEMM
    skipped, ``w_col`` not read) unless ``want_dgrad``, ``grad_w`` empty (its GEMM skipped, ``x_col`` not read) unless
    ``want_wgrad``. With neither wanted the call has nothing to compute and raises."""
    _check_bwd(grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad)
    fp4 = float4_e2m1fn_x2
    grad_x, grad_w, _ = _mxfp4_h16_bwd_core(
        grad_out,
        x_col,
        x_col_s,
        False,
        _padded_rows(grad_out.shape[0]),
        lambda: (w_col.view(fp4), w_col_s.view(torch.float8_e8m0fnu)),
        want_dgrad,
        want_wgrad,
    )
    return grad_x, grad_w


@gemm_mxfp4_h16_bwd_impl.register_fake
def _gemm_mxfp4_h16_bwd_impl_fake(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
):
    _check_bwd(grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad)
    m, n = grad_out.shape
    k = w_col.shape[0] if want_dgrad else x_col.shape[0]
    return (
        grad_out.new_empty((m, k) if want_dgrad else (0,), dtype=torch.bfloat16),
        grad_out.new_empty((n, k) if want_wgrad else (0,), dtype=torch.bfloat16),
    )
