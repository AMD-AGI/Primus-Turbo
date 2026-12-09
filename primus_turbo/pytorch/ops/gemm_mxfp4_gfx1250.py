###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 dense GEMM (OCP MX: 1x32 E8M0 blocks, E2M1 data) on gfx1250: fwd, dgrad and wgrad all MXFP4.

Same recipe as Turbo's FP4GemmMXFunction (the MI355X MLPerf MXFP4 recipe), on the gfx1250 Gluon MXFP4 GEMM
(gluon/gemm/gemm_mxfp4_kernel.py, wmma_scaled e2m1 x e2m1) and a fused dual quant
(triton/quantization/quant_mxfp4_dual_kernel.py) that writes the packed scales the GEMM reads:

  fwd   Y[M,N]  = X[M,K]   . W[N,K]^T       X 1x32 along K; W 32x32 2D blocks
  dgrad dX[M,K] = dY[M,N]  . (W^T)[K,N]^T   dY 1x32 along N; W^T = transpose of the 2D-block W copy
  wgrad dW[N,K] = dY^T[N,M] . X^T[K,M]^T     both 1x32 along tokens with a 16-point Hadamard (RHT) along tokens;
                                             optional beta-1 epilogue straight into main_grad

PRIMUS_TURBO_MXFP4_RHT=0 drops the wgrad Hadamard, PRIMUS_TURBO_MXFP4_2D=0 quantizes W 1x32 per direction.
PRIMUS_TURBO_MXFP4_WGRAD_FP8=1 runs the wgrad in MXFP8 instead (dsv4up), PRIMUS_TURBO_MXFP4_DGRAD_FP8=1 the dgrad.
Weights are quantized once per forward (W and W^T in one launch); PRIMUS_TURBO_MXFP4_WCACHE=1 reuses them while the
weight's storage and autograd version are unchanged.

On by default on gfx1250 (PRIMUS_TURBO_MXFP4_GFX1250=0 turns it off): gemm_fp4 routes MX_BLOCKWISE here when the
three GEMM shapes are supported (M, N % 1024, K % 1024, K >= 2048), otherwise it keeps the stock path.
"""

import os
from typing import Optional

import torch

from primus_turbo.pytorch.ops.utils import (
    _get_dummy_wgrad,
    _setup_fused_grad_accum,
    main_grad_first_write,
)

_ENABLED = None


def _flag(name, default):
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "")


def enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        ok = _flag("PRIMUS_TURBO_MXFP4_GFX1250", "1")
        if ok:
            try:
                from primus_turbo.gluon.gate import gluon_ok

                ok = gluon_ok()
                if ok:
                    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
                    ok = arch.startswith("gfx1250")
                if ok:
                    from primus_turbo.gluon.gemm import gemm_mxfp4_kernel  # noqa: F401
            except Exception:
                ok = False
        _ENABLED = ok
    return _ENABLED


def supported(a, b, trans_a, trans_b) -> bool:
    if not (enabled() and not trans_a and trans_b and a.dim() == 2 and b.dim() == 2):
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import shape_supported

    M, K = a.shape
    N = b.shape[0]
    return shape_supported(M, N, K) and shape_supported(M, K, N) and shape_supported(N, K, M)


def quant_weight(b: torch.Tensor):
    """(w [N,K/2], w_sc, wt [K,N/2], wt_sc) MXFP4 copies of weight b (2D 32x32 blocks), cached per weight version."""
    from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

    key = (b.data_ptr(), tuple(b.shape), b._version)
    cache = _flag("PRIMUS_TURBO_MXFP4_WCACHE", "0")
    if cache:
        c = getattr(b, "_primus_mxfp4_cache", None)
        if c is not None and c[0] == key:
            return c[1]
    out = mxfp4_quant_dual(b.detach(), twod=_flag("PRIMUS_TURBO_MXFP4_2D", "1"))
    if cache:
        try:
            b._primus_mxfp4_cache = (key, out)
        except (AttributeError, RuntimeError):
            pass
    return out


class MXFP4GemmGfx1250Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, out_dtype, fuse_bgrad_accum_pattern: Optional[str] = None):
        from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import mxfp4_gemm
        from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

        ctx.fuse_bgrad_accum, ctx.main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        ctx.wparam = b if ctx.fuse_bgrad_accum else None
        ctx.rht = _flag("PRIMUS_TURBO_MXFP4_RHT", "1")
        ctx.wgrad_fp8 = _flag("PRIMUS_TURBO_MXFP4_WGRAD_FP8", "0")
        ctx.dgrad_fp8 = _flag("PRIMUS_TURBO_MXFP4_DGRAD_FP8", "0")
        a = a.contiguous()
        if ctx.wgrad_fp8:
            from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual

            a_row, a_sc, _, _ = mxfp4_quant_dual(a, col=False)
            _, _, a_t, a_tsc = mx_quant_dual(a, torch.float8_e4m3fn, row=False)
        else:
            a_row, a_sc, a_t, a_tsc = mxfp4_quant_dual(a, col_rht=ctx.rht)
        w, w_sc, wt, wt_sc = quant_weight(b)
        if ctx.dgrad_fp8:
            from primus_turbo.pytorch.ops.gemm_mxfp8_gfx1250 import quant_weight as qw8

            _, _, wt, wt_sc = qw8(b, torch.float8_e4m3fn)
        out = mxfp4_gemm(a_row, w, a_sc, w_sc, out_dtype=out_dtype)
        ctx.save_for_backward(a_t, a_tsc, wt, wt_sc)
        ctx.out_dtype = out_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import mxfp4_gemm
        from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

        a_t, a_tsc, wt, wt_sc = ctx.saved_tensors
        g = grad_out.contiguous()
        fp8 = ctx.wgrad_fp8 or ctx.dgrad_fp8
        if fp8:
            from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import dsv4up_gemm
            from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual

            g8_row, g8_sc, g8_t, g8_tsc = mx_quant_dual(g, torch.float8_e4m3fn, row=ctx.dgrad_fp8, col=ctx.wgrad_fp8)
        g_row, g_sc, g_t, g_tsc = mxfp4_quant_dual(
            g, row=not ctx.dgrad_fp8, col=not ctx.wgrad_fp8, col_rht=ctx.rht
        )
        if ctx.dgrad_fp8:
            grad_a = dsv4up_gemm(g8_row, wt, g8_sc, wt_sc, out_dtype=ctx.out_dtype)
        else:
            grad_a = mxfp4_gemm(g_row, wt, g_sc, wt_sc, out_dtype=ctx.out_dtype)
        if ctx.wgrad_fp8:
            gemm = lambda o, acc, dt=None: dsv4up_gemm(  # noqa: E731
                g8_t, a_t, g8_tsc, a_tsc, out=o, out_dtype=dt or ctx.out_dtype, accumulate=acc
            )
        else:
            gemm = lambda o, acc, dt=None: mxfp4_gemm(  # noqa: E731
                g_t, a_t, g_tsc, a_tsc, out=o, out_dtype=dt or ctx.out_dtype, accumulate=acc
            )
        if ctx.fuse_bgrad_accum:
            mg = ctx.main_grad
            overwrite = main_grad_first_write(ctx.wparam)
            gemm(mg, not overwrite)
            ctx.main_grad = ctx.wparam = None
            grad_b = _get_dummy_wgrad(list(mg.shape), ctx.out_dtype)
        else:
            grad_b = gemm(None, False)
        return grad_a, grad_b, None, None


def gemm_mxfp4_gfx1250(a, b, out_dtype, fuse_bgrad_accum_pattern=None):
    return MXFP4GemmGfx1250Function.apply(a, b, out_dtype, fuse_bgrad_accum_pattern)


# ---------------------------------------------------------------------------------------------------------------------
# Dense SwiGLU MLP (ops.mlp_fp4 on gfx1250): fc1 -> SwiGLU -> fc2 with the SwiGLU fused into the MXFP4 quants of the fc2
# input (forward) and of the fc1 output gradient (backward), so neither the bf16 SwiGLU output nor the bf16 fc1 output
# gradient goes through HBM. Same recipe and GEMMs as MXFP4GemmGfx1250Function.
# ---------------------------------------------------------------------------------------------------------------------


def _shapes_ok(M, N, K):
    from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import shape_supported

    return shape_supported(M, N, K) and shape_supported(M, K, N) and shape_supported(N, K, M)


def mlp_supported(x, w1, w2) -> bool:
    if not enabled() or _flag("PRIMUS_TURBO_MXFP4_WGRAD_FP8", "0") or _flag("PRIMUS_TURBO_MXFP4_DGRAD_FP8", "0"):
        return False
    if any(t.dtype != torch.bfloat16 or t.dim() != 2 for t in (x, w1, w2)):
        return False
    M, K = x.shape
    I2, K1 = w1.shape
    N2, I = w2.shape
    return K1 == K and I2 == 2 * I and I % 128 == 0 and _shapes_ok(M, I2, K) and _shapes_ok(M, N2, I)


def _wgrad_out(fused, main_grad, wparam, gemm, dtype):
    if fused:
        gemm(main_grad, not main_grad_first_write(wparam))
        return _get_dummy_wgrad(list(main_grad.shape), dtype)
    return gemm(None, False)


class MXFP4MlpGfx1250Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, out_dtype, fuse_wgrad_accum_pattern: Optional[str] = None):
        from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import mxfp4_gemm
        from primus_turbo.gluon.quantization.swiglu_mxfp4_gluon import swiglu_mxfp4_fwd
        from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

        ctx.f1, ctx.mg1 = _setup_fused_grad_accum(w1, fuse_wgrad_accum_pattern)
        ctx.f2, ctx.mg2 = _setup_fused_grad_accum(w2, fuse_wgrad_accum_pattern)
        ctx.w1p = w1 if ctx.f1 else None
        ctx.w2p = w2 if ctx.f2 else None
        ctx.rht = _flag("PRIMUS_TURBO_MXFP4_RHT", "1")
        x = x.contiguous()
        x_row, x_sc, x_t, x_tsc = mxfp4_quant_dual(x, col_rht=ctx.rht)
        w1q, w1s, w1t, w1ts = quant_weight(w1)
        w2q, w2s, w2t, w2ts = quant_weight(w2)
        h = mxfp4_gemm(x_row, w1q, x_sc, w1s, out_dtype=torch.bfloat16)
        del x_row, x_sc
        a_row, a_sc, a_t, a_tsc = swiglu_mxfp4_fwd(h, col_rht=ctx.rht)
        out = mxfp4_gemm(a_row, w2q, a_sc, w2s, out_dtype=out_dtype)
        ctx.save_for_backward(x_t, x_tsc, w1t, w1ts, h, a_t, a_tsc, w2t, w2ts)
        ctx.out_dtype = out_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import mxfp4_gemm
        from primus_turbo.gluon.quantization.swiglu_mxfp4_gluon import swiglu_mxfp4_bwd
        from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

        x_t, x_tsc, w1t, w1ts, h, a_t, a_tsc, w2t, w2ts = ctx.saved_tensors
        dt = ctx.out_dtype
        g = grad_out.contiguous()
        g_row, g_sc, g_t, g_tsc = mxfp4_quant_dual(g, col_rht=ctx.rht)
        g_a = mxfp4_gemm(g_row, w2t, g_sc, w2ts, out_dtype=torch.bfloat16)
        gw2 = _wgrad_out(ctx.f2, ctx.mg2, ctx.w2p,
                         lambda o, acc: mxfp4_gemm(g_t, a_t, g_tsc, a_tsc, out=o, out_dtype=dt, accumulate=acc), dt)
        del g_row, g_sc, g_t, g_tsc
        d_row, d_sc, d_t, d_tsc = swiglu_mxfp4_bwd(g_a, h, col_rht=ctx.rht)
        del g_a
        grad_x = mxfp4_gemm(d_row, w1t, d_sc, w1ts, out_dtype=dt)
        gw1 = _wgrad_out(ctx.f1, ctx.mg1, ctx.w1p,
                         lambda o, acc: mxfp4_gemm(d_t, x_t, d_tsc, x_tsc, out=o, out_dtype=dt, accumulate=acc), dt)
        ctx.mg1 = ctx.mg2 = ctx.w1p = ctx.w2p = None
        return grad_x, gw1, gw2, None, None


def mlp_mxfp4_gfx1250(x, w1, w2, out_dtype, fuse_wgrad_accum_pattern=None):
    """fc2(silu(x W1[:I]^T) * (x W1[I:]^T)) for x [M, K], w1 [2I, K] (gate rows first), w2 [N, I]."""
    return MXFP4MlpGfx1250Function.apply(x, w1, w2, out_dtype, fuse_wgrad_accum_pattern)


# ---------------------------------------------------------------------------------------------------------------------
# PRIMUS_TURBO_MXFP4_PAD=1: Linears whose features the Gluon GEMM cannot take as they are (e.g. GPT-OSS hidden 2880) run
# zero-padded to multiples of 1024: Y = ([X | 0] . W_p^T)[:, :N], dX = ([dY | 0] . W_p)[:, :K], and the wgrad is one
# grouped-kernel launch whose TDM store is clipped to [N, K] (straight into main_grad when fused). Zero padding leaves
# every product unchanged.
# ---------------------------------------------------------------------------------------------------------------------

_PAD = None


def _rup(x, a=1024):
    return (x + a - 1) // a * a


def pad_wanted(a, b, trans_a, trans_b) -> bool:
    global _PAD
    if _PAD is None:
        _PAD = _flag("PRIMUS_TURBO_MXFP4_PAD", "0")
    if not (_PAD and enabled() and not trans_a and trans_b and a.dim() == 2 and b.dim() == 2):
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or type(a) is not torch.Tensor:
        return False
    M, K = a.shape
    N = b.shape[0]
    return M % 1024 == 0 and M >= 2048 and _shapes_ok(M, _rup(N), _rup(K))


def _quant_weight_padded(b, Np, Kp):
    from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

    key = (b.data_ptr(), tuple(b.shape), b._version, Np, Kp)
    cache = _flag("PRIMUS_TURBO_MXFP4_WCACHE", "0")
    if cache:
        c = getattr(b, "_primus_mxfp4_pad_cache", None)
        if c is not None and c[0] == key:
            return c[1]
    N, K = b.shape
    wp = torch.zeros((Np, Kp), dtype=torch.bfloat16, device=b.device)
    wp[:N, :K] = b.detach()
    out = mxfp4_quant_dual(wp, twod=_flag("PRIMUS_TURBO_MXFP4_2D", "1"))
    if cache:
        try:
            b._primus_mxfp4_pad_cache = (key, out)
        except (AttributeError, RuntimeError):
            pass
    return out


def _pad_cols(x, cp):
    x = x.contiguous()
    return x if x.shape[1] == cp else torch.nn.functional.pad(x, (0, cp - x.shape[1]))


class PaddedMXFP4GemmGfx1250Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, out_dtype, fuse_bgrad_accum_pattern: Optional[str] = None):
        from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import mxfp4_gemm
        from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

        M, K = a.shape
        N = b.shape[0]
        Np, Kp = _rup(N), _rup(K)
        ctx.fuse_bgrad_accum, ctx.main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        ctx.wparam = b if ctx.fuse_bgrad_accum else None
        a_row, a_sc, a_t, a_tsc = mxfp4_quant_dual(a.contiguous(), n_pad=Kp, col_rht=_flag("PRIMUS_TURBO_MXFP4_RHT", "1"))
        w, w_sc, wt, wt_sc = _quant_weight_padded(b, Np, Kp)
        out = mxfp4_gemm(a_row, w, a_sc, w_sc, out_dtype=out_dtype)
        ctx.save_for_backward(a_t, a_tsc, wt, wt_sc)
        ctx.dims, ctx.out_dtype, ctx.wdtype = (M, N, K, Np, Kp), out_dtype, b.dtype
        return out if Np == N else out[:, :N]

    @staticmethod
    def backward(ctx, grad_out):
        from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import mxfp4_gemm
        from primus_turbo.gluon.gemm.grouped_gemm_mxfp4_kernel import ggemm_wgrad
        from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual

        M, N, K, Np, Kp = ctx.dims
        a_t, a_tsc, wt, wt_sc = ctx.saved_tensors
        g_row, g_sc, g_t, g_tsc = mxfp4_quant_dual(grad_out.contiguous(), n_pad=Np,
                                                   col_rht=_flag("PRIMUS_TURBO_MXFP4_RHT", "1"))
        grad_a = mxfp4_gemm(g_row, wt, g_sc, wt_sc, out_dtype=ctx.out_dtype)
        if Kp != K:
            grad_a = grad_a[:, :K]
        del g_row, g_sc
        if ctx.fuse_bgrad_accum:
            mg = ctx.main_grad
            ggemm_wgrad(g_t, g_tsc, a_t, a_tsc, 1, mg, N, K, mg.stride(0), 0, not main_grad_first_write(ctx.wparam))
            ctx.main_grad = ctx.wparam = None
            grad_b = _get_dummy_wgrad(list(mg.shape), ctx.out_dtype)
        else:
            grad_b = torch.empty((N, K), dtype=ctx.out_dtype, device=grad_out.device)
            ggemm_wgrad(g_t, g_tsc, a_t, a_tsc, 1, grad_b, N, K, K, 0, False)
            grad_b = grad_b.to(ctx.wdtype)
        return grad_a, grad_b, None, None


def gemm_mxfp4_gfx1250_padded(a, b, out_dtype, fuse_bgrad_accum_pattern=None):
    return PaddedMXFP4GemmGfx1250Function.apply(a, b, out_dtype, fuse_bgrad_accum_pattern)
