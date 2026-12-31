###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 forward of ``gemm_fp6``: MXFP6 (E2M3) activations x MXFP4 (E2M1) weights, MXFP4 backward.

``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)``
names this recipe and ``gemm_fp6`` runs it on the two custom ops below; nothing else calls them. Every operand is rotated
with the block-diagonal 16-point Hadamard along its contraction axis, which cancels in the product, and quantized per 32
values with an E8M0 scale. The forward reads the activation as E2M3 (scale ``floor(log2 amax) - 2``) and the weight as E2M1
(the amax mantissa rounded at ``2**21`` first). The backward packs the output gradient and the weight along their own
contraction axes in E2M1::

    fwd    out    [M, N] = gemm_a6w4(pack6(x), pack4(w) (+ bias))                   contract K
           x_col  [K, M/2] fp4, x_col_s [K, M/32]  = pack4(x^T)                     (one read of x with pack6: the act dual)
    bwd    g_row, g_col (+ g_bias) = pack4(g), pack4(g^T) (+ column sums)           (the dual-bias pack: one read of g)
           grad_x [M, K] = gemm_fp4(g_row, pack4(w^T))                             contract N (skipped if x needs no grad)
           grad_w [N, K] = gemm_fp4(g_col, x_col)                                  contract M (skipped if w needs no grad)

The H16 packs are the packers of ``mxfp4_h16_quant_kernel``, called with their switches passed explicitly (the dual-bias
pack with ``bias_fold=True``); the forward operand packers are ``a6w4_quant`` and the activation dual of the same module;
the forward GEMM is ``gemm_a6w4_kernel_tuned``. They are imported by module name when an op first runs, so importing this
module loads no FlyDSL kernel, and no environment variable selects a kernel on this path: the kernel modules import their
helpers directly (``tests/pytorch/ops/test_a6w4_kernel_env_isolation.py``). The backward GEMMs are FlyDSL kernels like the
rest: the stock MXFP4 GEMM dispatcher (``GEMMFP4KernelDispatcher`` of ``gemm_fp4_impl_stock``) on canonical scales, with
FLYDSL pinned, so neither the process-wide autotune nor an MXFP4 backend setting can send them to another backend (the
dispatch report counts the pin as ``user``; an explicit setting other than FLYDSL raises in ``mxfp6_a6w4_plan``). They are
called directly rather than through ``primus_turbo::gemm_fp4_impl``, whose registration depends on which FP4 module was
imported first.

A weight that arrives pre-quantized (``gemm_fp6_a6w4_prequant_impl``: the planes of a flat bucket's gather) is not packed here:
its packs are the bytes the two packers above write, held as views of the gathered planes, and ``gemm_fp6_a6w4_planes_fwd_impl`` /
``gemm_fp6_a6w4_planes_bwd_impl`` run the same GEMMs on them in place of ``w`` (the plain bodies below with the weight's pack
step left out; two thin custom ops so that ``torch.compile`` traces them).

Operands: ``x [M, K]`` and ``w [N, K]`` bf16, contiguous, on one CUDA device, ``bias [N]`` optional (bf16); N a multiple of
256 and K of 1024 (the packers' and the GEMM's tiles). M may be anything: it is zero-padded to ``A6W4_M_ALIGN`` (256) rows,
which the GEMMs and both packs then cover, and the output rows are sliced back. The two custom ops are thin wrappers (with
fakes) around the plain functions ``_a6w4_fwd`` / ``_a6w4_bwd``, which the CPU tests call with the packers and the GEMMs
stubbed. ``gemm_fp6`` passes no bias (it has none); the ops carry one for the fused MLP ops built on them.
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
    "A6W4_K_ALIGN",
    "A6W4_M_ALIGN",
    "A6W4_N_ALIGN",
    "a6w4_planes_shape_error",
    "a6w4_shape_error",
    "gemm_fp6_a6w4_bwd_impl",
    "gemm_fp6_a6w4_fwd_impl",
    "gemm_fp6_a6w4_planes_bwd_impl",
    "gemm_fp6_a6w4_planes_fwd_impl",
]

#: Output features must be a multiple of this (the GEMM's N tile and the packers' row blocks).
A6W4_N_ALIGN = 256
#: Input features must be a multiple of this (the forward operand packers' K chunk).
A6W4_K_ALIGN = 1024
#: Rows are zero-padded to a multiple of this (the GEMM's M tile); equal to ``gemm_a6w4_kernel_tuned.M_ALIGN``.
A6W4_M_ALIGN = 256

# The backend of the backward GEMMs, as a user choice: it outranks autotune and any other setting in the dispatcher.
_FLYDSL_PIN = BackendChoice(backend=BackendType.FLYDSL)


def a6w4_shape_error(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None) -> Optional[str]:
    """Why ``x [M, K]``, ``w [N, K]`` and ``bias [N]`` do not fit the A6W4 forward, or None."""
    if x.ndim != 2 or w.ndim != 2:
        return f"expected 2D x [M, K] and w [N, K], got {x.ndim}D and {w.ndim}D"
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return f"operands must be bf16, got x={x.dtype} and w={w.dtype}"
    if x.device != w.device:
        return f"operands must share one device, got x on {x.device} and w on {w.device}"
    if not (x.is_contiguous() and w.is_contiguous()):
        return "x and w must be contiguous"
    if x.shape[1] != w.shape[1]:
        return f"K mismatch: x is {tuple(x.shape)} and w is {tuple(w.shape)} (expected [N, K])"
    m, k = x.shape
    n = w.shape[0]
    if m <= 0:
        return f"M must be positive, got M={m}"
    if n <= 0 or k <= 0:
        return (
            f"N and K must be positive multiples of {A6W4_N_ALIGN} and {A6W4_K_ALIGN} (the A6W4 packers' and GEMM's tiles), "
            f"got N={n} K={k}"
        )
    if n % A6W4_N_ALIGN or k % A6W4_K_ALIGN:
        return (
            f"N must be a multiple of {A6W4_N_ALIGN} and K of {A6W4_K_ALIGN} (the A6W4 packers' and GEMM's tiles), "
            f"got N={n} K={k}"
        )
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != n:
            return f"bias must be [N] = [{n}], got {tuple(bias.shape)}"
        if bias.dtype != torch.bfloat16 or bias.device != x.device or not bias.is_contiguous():
            return f"bias must be a contiguous bf16 tensor on the operands' device, got {bias.dtype} on {bias.device}"
    return None


def a6w4_planes_shape_error(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> Optional[str]:
    """Why ``x [M, K]`` and a pre-quantized weight's forward pack (``wq`` uint8 ``[N, K/2]``, ``sb`` uint8 ``[N*K/32]``: the
    two outputs of ``a6w4_quant.quant_w_a6w4``) do not fit the A6W4 forward, or None."""
    if x.ndim != 2 or wq.ndim != 2:
        return f"expected 2D x [M, K] and wq [N, K/2], got {x.ndim}D and {wq.ndim}D"
    if x.dtype != torch.bfloat16:
        return f"x must be bf16, got {x.dtype}"
    if wq.dtype != torch.uint8 or sb.dtype != torch.uint8:
        return f"the weight's packs must be uint8, got wq={wq.dtype} and sb={sb.dtype}"
    if not (x.device == wq.device == sb.device):
        return f"operands must share one device, got x on {x.device}, wq on {wq.device} and sb on {sb.device}"
    if not (x.is_contiguous() and wq.is_contiguous() and sb.is_contiguous()):
        return "x, wq and sb must be contiguous"
    m, k = x.shape
    n = wq.shape[0]
    if m <= 0:
        return f"M must be positive, got M={m}"
    if n <= 0 or k <= 0:
        return (
            f"N and K must be positive multiples of {A6W4_N_ALIGN} and {A6W4_K_ALIGN} (the A6W4 packers' and GEMM's tiles), "
            f"got N={n} K={k}"
        )
    if n % A6W4_N_ALIGN or k % A6W4_K_ALIGN:
        return (
            f"N must be a multiple of {A6W4_N_ALIGN} and K of {A6W4_K_ALIGN} (the A6W4 packers' and GEMM's tiles), "
            f"got N={n} K={k}"
        )
    if tuple(wq.shape) != (n, k // 2) or sb.numel() != n * k // 32:
        return (
            f"the weight's packs must be wq [N, K/2] = {(n, k // 2)} and sb with N*K/32 = {n * k // 32} elements, "
            f"got wq {tuple(wq.shape)} and sb with {sb.numel()}"
        )
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != n:
            return f"bias must be [N] = [{n}], got {tuple(bias.shape)}"
        if bias.dtype != torch.bfloat16 or bias.device != x.device or not bias.is_contiguous():
            return f"bias must be a contiguous bf16 tensor on the operands' device, got {bias.dtype} on {bias.device}"
    return None


def _check(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
    err = a6w4_shape_error(x, w, bias)
    if err is not None:
        raise ValueError(f"A6W4 forward (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}")


def _check_planes(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> None:
    err = a6w4_planes_shape_error(x, wq, sb, bias)
    if err is not None:
        raise ValueError(
            f"A6W4 forward on a pre-quantized weight (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}"
        )


def _padded_rows(m: int) -> int:
    return -(-m // A6W4_M_ALIGN) * A6W4_M_ALIGN


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    return t if t.shape[0] == rows else torch.nn.functional.pad(t, (0, 0, 0, rows - t.shape[0]))


def _a6w4_fwd(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], want_wgrad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check(x, w, bias)
    from primus_turbo.flydsl.quantization import a6w4_quant

    wq, sb = a6w4_quant.quant_w_a6w4(w)
    return _a6w4_fwd_packed(x, wq, sb, w.shape[0], bias, want_wgrad)


def _a6w4_fwd_packed(
    x: torch.Tensor,
    wq: torch.Tensor,
    sb: torch.Tensor,
    n: int,
    bias: Optional[torch.Tensor],
    want_wgrad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The forward from the weight's packs (``wq``, ``sb``: ``quant_w_a6w4``'s outputs or views of their bytes)."""
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned
    from primus_turbo.flydsl.quantization import a6w4_quant, mxfp4_h16_quant_kernel

    m, k = x.shape
    mp = _padded_rows(m)
    xp = _pad_rows(x, mp)
    if want_wgrad:
        # One read of x for the forward pack and the wgrad col pack.
        aq, sa, x_col, x_col_s = mxfp4_h16_quant_kernel.flydsl_quant_a6w4_act_dual(xp)
    else:
        aq, sa = a6w4_quant.quant_act_a6w4(xp)
    out = gemm_a6w4_kernel_tuned.gemm_a6w4(aq, wq, sa, sb, n, k, bias)
    if mp != m:
        out = out[:m]
    if not want_wgrad:
        return out, x.new_empty((0,), dtype=torch.uint8), x.new_empty((0,), dtype=torch.uint8)
    return out, x_col.view(torch.uint8), x_col_s.view(torch.uint8)


def _check_bwd(
    grad_out: torch.Tensor,
    w: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
    want_bias_grad: bool = False,
) -> int:
    """Raise ``ValueError`` unless ``grad_out [M, N]``, ``w [N, K]`` and, for the weight gradient, the saved ``x_col [K, Mp/2]``
    and ``x_col_s [K, Mp/32]`` fit; returns ``Mp``. Without ``want_wgrad`` the two saved packs are empty and not read.
    A call that wants no gradient at all has nothing to compute and raises; the bias gradient alone is a call."""
    if not (want_dgrad or want_wgrad or want_bias_grad):
        raise ValueError(
            "A6W4 backward: want_dgrad, want_wgrad and want_bias_grad are all False, so there is nothing to compute"
        )
    if grad_out.ndim != 2 or w.ndim != 2 or (want_wgrad and x_col.ndim != 2):
        raise ValueError(
            "A6W4 backward: grad_out [M, N], w [N, K] and x_col [K, Mp/2] must be 2D, got "
            f"{grad_out.ndim}D, {w.ndim}D and {x_col.ndim}D"
        )
    if grad_out.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError(f"A6W4 backward: grad_out and w must be bf16, got {grad_out.dtype} and {w.dtype}")
    if not (grad_out.is_contiguous() and w.is_contiguous()):
        raise ValueError("A6W4 backward: grad_out and w must be contiguous")
    return _check_bwd_saved(grad_out, w.shape[0], w.shape[1], x_col, x_col_s, want_wgrad)


def _check_bwd_saved(
    grad_out: torch.Tensor,
    n: int,
    k: int,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_wgrad: bool = True,
) -> int:
    """The part of the backward's checks that does not read the weight: ``grad_out [M, N]`` and the saved ``x_col`` /
    ``x_col_s`` against ``N`` and ``K``; returns ``Mp``. Without ``want_wgrad`` the two saved packs are empty and not read."""
    m = grad_out.shape[0]
    if n <= 0 or k <= 0:
        raise ValueError(
            f"A6W4 backward: N and K must be positive multiples of {A6W4_N_ALIGN} and {A6W4_K_ALIGN} "
            f"(the A6W4 packers' and GEMM's tiles), got N={n} K={k}"
        )
    if m <= 0 or n % A6W4_N_ALIGN or k % A6W4_K_ALIGN:
        raise ValueError(
            f"A6W4 backward: M must be positive, N a multiple of {A6W4_N_ALIGN} and K of {A6W4_K_ALIGN}, "
            f"got M={m} N={n} K={k}"
        )
    if not want_wgrad:
        if grad_out.shape[1] != n:
            raise ValueError(f"A6W4 backward: grad_out is {tuple(grad_out.shape)} but w is {(n, k)} (N={n})")
        return _padded_rows(m)
    mp = x_col.shape[1] * 2
    if grad_out.shape[1] != n or x_col.shape[0] != k or _padded_rows(m) != mp:
        raise ValueError(
            f"A6W4 backward: grad_out is {tuple(grad_out.shape)} and x_col {tuple(x_col.shape)}, but the forward "
            f"saved packs of a [M, {k}] activation with M padded to {mp} for N={n}"
        )
    if x_col.dtype != torch.uint8 or x_col_s.dtype != torch.uint8:
        raise ValueError(
            f"A6W4 backward: x_col and x_col_s are the forward's uint8 packs, got {x_col.dtype} and {x_col_s.dtype}"
        )
    if tuple(x_col_s.shape) != (k, mp // 32):
        raise ValueError(
            f"A6W4 backward: x_col_s must be [K, Mp/32] = {(k, mp // 32)}, got {tuple(x_col_s.shape)}"
        )
    if not (x_col.is_contiguous() and x_col_s.is_contiguous()):
        raise ValueError("A6W4 backward: x_col and x_col_s must be contiguous")
    return mp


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


def _a6w4_bwd(
    grad_out: torch.Tensor,
    w: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mp = _check_bwd(grad_out, w, x_col, x_col_s, want_dgrad, want_wgrad, want_bias_grad)

    def w_col_pack():
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        return h16.flydsl_quant_mxfp4_h16_col(w, float4_e2m1fn_x2)

    return _a6w4_bwd_core(grad_out, x_col, x_col_s, want_bias_grad, mp, w_col_pack, want_dgrad, want_wgrad)


def _a6w4_bwd_core(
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


@torch.library.custom_op("primus_turbo::gemm_fp6_a6w4_fwd_impl", mutates_args=(), device_types="cuda")
def gemm_fp6_a6w4_fwd_impl(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], want_wgrad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, N] = x @ w.T (+ bias)`` with ``x [M, K]`` in E2M3 and ``w [N, K]`` in E2M1 (all bf16; module docstring).

    Returns ``(out, x_col, x_col_s)``: the output, then what the backward reads, the MXFP4 col pack of the (zero-padded)
    activation as bytes, ``x_col [K, Mp/2]`` and ``x_col_s [K, Mp/32]`` for ``Mp`` = M rounded up to 256, which only the
    weight gradient reads. With ``want_wgrad=False`` those two are empty."""
    return _a6w4_fwd(x, w, bias, want_wgrad)


@gemm_fp6_a6w4_fwd_impl.register_fake
def _gemm_fp6_a6w4_fwd_impl_fake(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], want_wgrad: bool
):
    _check(x, w, bias)
    m, k = x.shape
    mp = _padded_rows(m)
    out = x.new_empty((m, w.shape[0]))
    if not want_wgrad:
        return out, x.new_empty((0,), dtype=torch.uint8), x.new_empty((0,), dtype=torch.uint8)
    return (
        out,
        x.new_empty((k, mp // 2), dtype=torch.uint8),
        x.new_empty((k, mp // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::gemm_fp6_a6w4_bwd_impl", mutates_args=(), device_types="cuda")
def gemm_fp6_a6w4_bwd_impl(
    grad_out: torch.Tensor,
    w: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``gemm_fp6_a6w4_fwd_impl`` from ``grad_out [M, N]`` (bf16), the weight ``w [N, K]`` and what the forward
    saved. Returns ``(grad_x [M, K], grad_w [N, K], grad_bias [N])`` in bf16; ``grad_bias`` (the column sum of
    ``grad_out``, from the fused pack: a different summation order than an eager reduction) is empty unless
    ``want_bias_grad``. ``grad_x`` is empty (and its GEMM and the weight's column pack are skipped) unless ``want_dgrad``;
    ``grad_w`` is empty (and its GEMM skipped, ``x_col`` not read) unless ``want_wgrad``. With neither, only the bias
    gradient is wanted and it is the plain column sum of ``grad_out`` (no pack, no GEMM); with none of the three the call
    has nothing to compute and raises."""
    return _a6w4_bwd(grad_out, w, x_col, x_col_s, want_bias_grad, want_dgrad, want_wgrad)


@gemm_fp6_a6w4_bwd_impl.register_fake
def _gemm_fp6_a6w4_bwd_impl_fake(
    grad_out: torch.Tensor,
    w: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
):
    _check_bwd(grad_out, w, x_col, x_col_s, want_dgrad, want_wgrad, want_bias_grad)
    n, k = w.shape
    return (
        grad_out.new_empty((grad_out.shape[0], k) if want_dgrad else (0,), dtype=torch.bfloat16),
        grad_out.new_empty((n, k) if want_wgrad else (0,), dtype=torch.bfloat16),
        grad_out.new_empty((n,) if want_bias_grad else (0,), dtype=torch.bfloat16),
    )


# ---------------------------------------------------------------------------------------------------------------------
# a pre-quantized weight: the same bodies on the weight's packs as views of the gathered planes
# ---------------------------------------------------------------------------------------------------------------------


def _check_bwd_planes(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
    want_bias_grad: bool = False,
) -> Tuple[int, int, int]:
    """Raise ``ValueError`` unless ``grad_out [M, N]``, the weight's dgrad pack (``w_col`` uint8 ``[K, N/2]``, ``w_col_s``
    uint8 ``[K, N/32]``) and, for the weight gradient, the saved ``x_col`` / ``x_col_s`` fit; returns ``(Mp, N, K)``. As
    ``_check_bwd``: without ``want_wgrad`` the saved packs are empty and not read, and a call that wants no gradient raises."""
    if not (want_dgrad or want_wgrad or want_bias_grad):
        raise ValueError(
            "A6W4 backward: want_dgrad, want_wgrad and want_bias_grad are all False, so there is nothing to compute"
        )
    if grad_out.ndim != 2 or w_col.ndim != 2 or (want_wgrad and x_col.ndim != 2):
        raise ValueError(
            "A6W4 backward on a pre-quantized weight: grad_out [M, N], w_col [K, N/2] and x_col [K, Mp/2] must be 2D, "
            f"got {grad_out.ndim}D, {w_col.ndim}D and {x_col.ndim}D"
        )
    if grad_out.dtype != torch.bfloat16:
        raise ValueError(f"A6W4 backward: grad_out must be bf16, got {grad_out.dtype}")
    if not grad_out.is_contiguous():
        raise ValueError("A6W4 backward: grad_out must be contiguous")
    k, n = w_col.shape[0], w_col.shape[1] * 2
    if (
        w_col.dtype != torch.uint8
        or w_col_s.dtype != torch.uint8
        or tuple(w_col_s.shape) != (k, n // 32)
        or not (w_col.is_contiguous() and w_col_s.is_contiguous())
    ):
        raise ValueError(
            "A6W4 backward on a pre-quantized weight: the dgrad pack must be contiguous uint8 w_col [K, N/2] and "
            f"w_col_s [K, N/32], got {w_col.dtype} {tuple(w_col.shape)} and {w_col_s.dtype} {tuple(w_col_s.shape)}"
        )
    return _check_bwd_saved(grad_out, n, k, x_col, x_col_s, want_wgrad), n, k


def _a6w4_fwd_planes(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor], want_wgrad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_planes(x, wq, sb, bias)
    return _a6w4_fwd_packed(x, wq, sb, wq.shape[0], bias, want_wgrad)


def _a6w4_bwd_planes(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mp, _, _ = _check_bwd_planes(
        grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad, want_bias_grad
    )
    fp4 = float4_e2m1fn_x2
    return _a6w4_bwd_core(
        grad_out,
        x_col,
        x_col_s,
        want_bias_grad,
        mp,
        lambda: (w_col.view(fp4), w_col_s.view(torch.float8_e8m0fnu)),
        want_dgrad,
        want_wgrad,
    )


@torch.library.custom_op("primus_turbo::gemm_fp6_a6w4_planes_fwd_impl", mutates_args=(), device_types="cuda")
def gemm_fp6_a6w4_planes_fwd_impl(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor], want_wgrad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``gemm_fp6_a6w4_fwd_impl`` on a weight that is already packed: ``wq`` (uint8 ``[N, K/2]``) and ``sb`` (uint8
    ``[N*K/32]``) are the bytes of ``a6w4_quant.quant_w_a6w4(w)``, typically views of the gathered planes of a pre-quantized
    weight. The same GEMM and the same activation packs; the result is bitwise ``gemm_fp6_a6w4_fwd_impl(x, w, ...)``."""
    return _a6w4_fwd_planes(x, wq, sb, bias, want_wgrad)


@gemm_fp6_a6w4_planes_fwd_impl.register_fake
def _gemm_fp6_a6w4_planes_fwd_impl_fake(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor], want_wgrad: bool
):
    _check_planes(x, wq, sb, bias)
    m, k = x.shape
    mp = _padded_rows(m)
    out = x.new_empty((m, wq.shape[0]))
    if not want_wgrad:
        return out, x.new_empty((0,), dtype=torch.uint8), x.new_empty((0,), dtype=torch.uint8)
    return (
        out,
        x.new_empty((k, mp // 2), dtype=torch.uint8),
        x.new_empty((k, mp // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::gemm_fp6_a6w4_planes_bwd_impl", mutates_args=(), device_types="cuda")
def gemm_fp6_a6w4_planes_bwd_impl(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``gemm_fp6_a6w4_bwd_impl`` on a weight that is already packed: ``w_col`` (uint8 ``[K, N/2]``) and ``w_col_s`` (uint8
    ``[K, N/32]``) are the bytes of ``flydsl_quant_mxfp4_h16_col(w)``, typically views of the gathered planes of a
    pre-quantized weight. Bitwise ``gemm_fp6_a6w4_bwd_impl(grad_out, w, ...)``, with its ``want_dgrad`` / ``want_wgrad``
    (what is skipped, and what is empty); the weight gradient does not read the weight, so it is the same GEMM of the
    same packs."""
    return _a6w4_bwd_planes(grad_out, w_col, w_col_s, x_col, x_col_s, want_bias_grad, want_dgrad, want_wgrad)


@gemm_fp6_a6w4_planes_bwd_impl.register_fake
def _gemm_fp6_a6w4_planes_bwd_impl_fake(
    grad_out: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_bias_grad: bool,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
):
    _, n, k = _check_bwd_planes(
        grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad, want_bias_grad
    )
    return (
        grad_out.new_empty((grad_out.shape[0], k) if want_dgrad else (0,), dtype=torch.bfloat16),
        grad_out.new_empty((n, k) if want_wgrad else (0,), dtype=torch.bfloat16),
        grad_out.new_empty((n,) if want_bias_grad else (0,), dtype=torch.bfloat16),
    )
