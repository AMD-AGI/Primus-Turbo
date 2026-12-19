###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 dense GEMM (OCP MX: 1x32 E8M0 blocks, E4M3 data) on gfx1250 through the dsv4up Gluon kernel.

dsv4up already issues wmma_scaled with one E8M0 scale per 32-element K block (the block-FP8 recipe feeds it the
128-block scale replicated 4x). Here the scales are true per-32 MX scales, written by the MX dual quant
(gluon/quantization/quant_mxfp8_dual_kernel.py) straight in the packed layout, so the GEMM runs unchanged.

  fwd   Y[M,N]  = X[M,K]   . W[N,K]^T       X 1x32 along K, W 1x32 along K
  dgrad dX[M,K] = dY[M,N]  . (W^T)[K,N]^T   dY 1x32 along N, W^T 1x32 along N
  wgrad dW[N,K] = dY^T[N,M] . X^T[K,M]^T     both 1x32 along tokens; optional beta-1 epilogue into main_grad

Weights are MX-quantized (W and W^T, one dual-quant launch) in each forward; W^T is saved for the dgrad, so with one
micro-batch per step that is one weight quant per step. PRIMUS_TURBO_MXFP8_WCACHE=1 reuses the copies while the
weight's storage pointer and autograd version are unchanged (only safe if the optimizer bumps the version).

Enabled when PRIMUS_TURBO_MXFP8_GFX1250 != 0, the Gluon gate is open and the device is gfx1250; the MX_BLOCKWISE
branch of gemm_fp8 routes here, everything else (block / tensorwise paths) is untouched.

Experiment knobs (ops/mxq_knobs.py, all default off; unset = the code below without them, bit-identical):
PRIMUS_TURBO_MXQ_SHRINK_FIX=1 (per-copy rescale c folded into each GEMM output), PRIMUS_TURBO_MXQ_SR=1 (stochastic
rounding in the MX quant), PRIMUS_TURBO_MXFP8_BWD_BF16=1 (MXFP8 forward, BF16 dgrad / wgrad).
"""

import os
from typing import Optional

import torch

from primus_turbo.pytorch.ops import mxq_knobs as _K
from primus_turbo.pytorch.ops.utils import (
    _get_dummy_wgrad,
    _get_fp8_dtype,
    _setup_fused_grad_accum,
    main_grad_first_write,
)

_ENABLED = None


def enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        ok = os.environ.get("PRIMUS_TURBO_MXFP8_GFX1250", "1").strip().lower() not in ("0", "false")
        if ok:
            try:
                from primus_turbo.gluon.gate import gluon_ok
                from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

                ok = gluon_ok() and g.available()
                if ok:
                    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
                    ok = arch.startswith("gfx1250")
            except Exception:
                ok = False
        _ENABLED = ok
    return _ENABLED


def supported(a, b, trans_a, trans_b) -> bool:
    if not (enabled() and not trans_a and trans_b and a.dim() == 2 and b.dim() == 2):
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_gluon_gfx1250_impl import shape_supported

    M, K = a.shape
    N = b.shape[0]
    return shape_supported(M, N, K) and shape_supported(M, K, N) and shape_supported(N, K, M)


def _wcache_on() -> bool:
    return os.environ.get("PRIMUS_TURBO_MXFP8_WCACHE", "0").strip().lower() in ("1", "true")


def quant_weight(b: torch.Tensor, dtype, nb=None, sr=None, col=True):
    """(w [N,K], w_sc, wt [K,N], wt_sc) MX copies of weight b, cached per weight version (and sign arguments nb).
    sr (stochastic-rounding keys) / col=False (no W^T copy): experiment knobs, never cached."""
    from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual

    if sr is not None or not col:
        return mx_quant_dual(b.detach(), dtype, col=col, nb=nb, sr=sr)
    key = (b.data_ptr(), tuple(b.shape), b._version, dtype, tuple(sorted(nb.items())) if nb else None)
    if _wcache_on():
        c = getattr(b, "_primus_mxfp8_cache", None)
        if c is not None and c[0] == key:
            return c[1]
    out = mx_quant_dual(b.detach(), dtype, nb=nb)
    if _wcache_on():
        try:
            b._primus_mxfp8_cache = (key, out)
        except (AttributeError, RuntimeError):
            pass
    return out


class MXFP8GemmGfx1250Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, out_dtype, config, fuse_bgrad_accum_pattern: Optional[str] = None):
        from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

        fp8_dtype = _get_fp8_dtype(config.format, True)
        ctx.fuse_bgrad_accum, ctx.main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        ctx.wparam = b if ctx.fuse_bgrad_accum else None
        a = a.contiguous()
        from primus_turbo.pytorch.ops import scheme2 as _s2

        _s2.set_type("fwd", "dense_mx")
        _nba = _nbw = _nbt = None
        if _s2.producer() and (_s2.DENSE_ROWS or _s2.DENSE_ALT):  # sign-scheme fused S3: signs written by the quantizers
            _R, _A = _s2.DENSE_ROWS, _s2.DENSE_ALT
            _s2.dense_mb_fwd()
            _c = _s2.peek_call()
            _pr = _s2.dense_bwd_calls(_c)  # predicted (dgrad, wgrad) calls of this GEMM
            _ka = _s2.key(_c, "A")
            _kw = _s2.key(_pr[1], "B") if _pr else None  # a^T = wgrad B operand
            _kb = _s2.fwd_bkeys(_c, _pr, _R)[0]  # W = fwd B operand
            _kd = _s2.key(_pr[0], "B", weight=True) if _pr else None  # W^T = dgrad B operand
            _th = bool(_R and _pr)
            _nba = _s2.mxq_nb(_ka, _R, _A, _kw, _th, False)
            _nbw = _s2.mxq_nb(_kb, _R, False, _kd, _th, False)
            _nbt = ((_s2.tag(_ka, _R, _A), _s2.tag(_kb, _R, False)),
                    (_s2.tag(_kw, _th, False), _s2.tag(_kd, _th, False)))
        if _K.any_on():
            return _forward_knobs(ctx, a, b, out_dtype, config, fp8_dtype, _nba, _nbw, _nbt)
        a_row, a_sc, a_t, a_tsc = mx_quant_dual(a, fp8_dtype, nb=_nba)
        w, w_sc, wt, wt_sc = quant_weight(b, fp8_dtype, nb=_nbw)
        if _nbt is not None:
            _s2.PRESIGNED[0] = _nbt[0]
        out = g.gemm_nt(a_row, w, a_sc, w_sc, out_dtype)
        if _s2.PRESIGNED[0] is not None:
            raise RuntimeError("numbug fused S3: fwd presigned operands not consumed")
        ctx.nb_tags = _nbt[1] if _nbt is not None else None
        ctx.save_for_backward(a_t, a_tsc, wt, wt_sc)
        ctx.out_dtype, ctx.config = out_dtype, config
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        from primus_turbo.pytorch.kernels.gemm.gemm_fp8_flydsl_gfx1250_impl import accum_supported

        if getattr(ctx, "knobs", None) is not None:
            return _backward_knobs(ctx, grad_out)
        a_t, a_tsc, wt, wt_sc = ctx.saved_tensors
        g_dtype = _get_fp8_dtype(ctx.config.format, False)
        from primus_turbo.pytorch.ops import scheme2 as _s2

        _nbg = _pre_d = _pre_w = None
        if getattr(ctx, "nb_tags", None) is not None:  # sign-scheme fused S3 (dgrad call cd, wgrad call cd + 1)
            _R, _A = _s2.DENSE_ROWS, _s2.DENSE_ALT
            _s2.dense_mb_bwd()
            _cd = _s2.peek_call()
            _kgd, _kgw = _s2.key(_cd, "A"), _s2.key(_cd + 1, "A")
            _nbg = _s2.mxq_nb(_kgd, _R, _A, _kgw, _R, _A)
            _pre_d = (_s2.tag(_kgd, _R, _A), ctx.nb_tags[1])
            _pre_w = (_s2.tag(_kgw, _R, _A), ctx.nb_tags[0])
        g_row, g_sc, g_t, g_tsc = mx_quant_dual(grad_out.contiguous(), g_dtype, nb=_nbg)

        _s2.set_type("dgrad", "dense_mx")
        _s2.PRESIGNED[0] = _pre_d
        grad_a = g.gemm_nt(g_row, wt, g_sc, wt_sc, ctx.out_dtype)
        if _s2.PRESIGNED[0] is not None:
            raise RuntimeError("numbug fused S3: dgrad presigned operands not consumed")
        _s2.set_type("wgrad", "dense_mx")
        _s2.PRESIGNED[0] = _pre_w  # consumed by the one wgrad gemm_nt below
        if ctx.fuse_bgrad_accum:
            mg = ctx.main_grad
            overwrite = main_grad_first_write(ctx.wparam)
            if accum_supported(mg, g_t.shape[0], a_t.shape[0]) and not (overwrite and mg.dtype != ctx.out_dtype):
                g.gemm_nt(g_t, a_t, g_tsc, a_tsc, mg.dtype, out=mg, accumulate=not overwrite)
            else:
                gb = g.gemm_nt(g_t, a_t, g_tsc, a_tsc, ctx.out_dtype)
                mg.copy_(gb) if overwrite else mg.add_(gb)
            ctx.main_grad = ctx.wparam = None
            grad_b = _get_dummy_wgrad(list(mg.shape), ctx.out_dtype)
        else:
            grad_b = g.gemm_nt(g_t, a_t, g_tsc, a_tsc, ctx.out_dtype)
        if _s2.PRESIGNED[0] is not None:
            raise RuntimeError("numbug fused S3: wgrad presigned operands not consumed")
        return grad_a, grad_b, None, None, None


# ------------------------------------------------------------------ experiment knobs (ops/mxq_knobs.py, default off)
def _write_wgrad(ctx, gb):
    """Hand the wgrad gb to autograd, or into main_grad when the fused accumulate is armed (gb already scaled)."""
    if ctx.fuse_bgrad_accum:
        mg = ctx.main_grad
        overwrite = main_grad_first_write(ctx.wparam)
        mg.copy_(gb) if overwrite else mg.add_(gb)
        ctx.main_grad = ctx.wparam = None
        return _get_dummy_wgrad(list(mg.shape), ctx.out_dtype)
    return gb


def _forward_knobs(ctx, a, b, out_dtype, config, fp8_dtype, nba, nbw, nbt):
    """MXFP8GemmGfx1250Function.forward under PRIMUS_TURBO_MXQ_SHRINK_FIX / PRIMUS_TURBO_MXQ_SR /
    PRIMUS_TURBO_MXFP8_BWD_BF16. Sign schemes: Scheme 4 / plain only (the fused S1-S3 producer signs are not wired)."""
    from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
    from primus_turbo.pytorch.ops import scheme2 as _s2

    if nbt is not None:
        raise NotImplementedError("PRIMUS_TURBO_MXQ_SHRINK_FIX / _MXQ_SR / _MXFP8_BWD_BF16: not wired for the fused "
                                  "S1-S3 producer signs (NUMBUG_S3_FUSED); use plain or Scheme 4")
    bf16_bwd, shrink = _K.BWD_BF16, _K.SHRINK_FIX
    col = not bf16_bwd
    sra = _K.sr_keys("a") if _K.SR else None
    srw = _K.sr_keys("w") if _K.SR else None
    a_row, a_sc, a_t, a_tsc = mx_quant_dual(a, fp8_dtype, col=col, nb=nba, sr=sra)
    w, w_sc, wt, wt_sc = quant_weight(b, fp8_dtype, nb=nbw, sr=srw, col=col)
    out = g.gemm_nt(a_row, w, a_sc, w_sc, torch.float32 if shrink else out_dtype)
    if _s2.PRESIGNED[0] is not None:
        raise RuntimeError("numbug fused S3: fwd presigned operands not consumed")
    kn = {"bf16_bwd": bf16_bwd, "shrink": shrink}
    if shrink:  # fp32 GEMM output, scaled, one rounding (c - 1 is below half a bf16 ulp)
        out = _K.scale_to(out, _K.shrink_c_packed(a, a_row, a_sc) * _K.shrink_c_packed(b.detach(), w, w_sc), out_dtype)
        if col:  # transposed copies: wgrad B operand (a^T) and dgrad B operand (W^T)
            kn["c_at"] = _K.shrink_c_packed(a.t(), a_t, a_tsc)
            kn["c_wt"] = _K.shrink_c_packed(b.detach().t(), wt, wt_sc)
    ctx.knobs = kn
    ctx.nb_tags = None
    if bf16_bwd:
        ctx.save_for_backward(a, b)
    else:
        ctx.save_for_backward(a_t, a_tsc, wt, wt_sc)
    ctx.out_dtype, ctx.config = out_dtype, config
    return out


def _backward_knobs(ctx, grad_out):
    from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

    kn = ctx.knobs
    grad_out = grad_out.contiguous()
    if kn["bf16_bwd"]:  # BF16 dgrad / wgrad on the saved BF16 X and W (torch's linear backward calls)
        a, w = ctx.saved_tensors
        go = grad_out.to(a.dtype)
        grad_a, gb = _K.bf16_backward(go, a, w)
        return grad_a.to(ctx.out_dtype), _write_wgrad(ctx, gb.to(ctx.out_dtype)), None, None, None
    a_t, a_tsc, wt, wt_sc = ctx.saved_tensors
    g_dtype = _get_fp8_dtype(ctx.config.format, False)
    srg = _K.sr_keys("g") if _K.SR else None
    g_row, g_sc, g_t, g_tsc = mx_quant_dual(grad_out, g_dtype, sr=srg)
    from primus_turbo.pytorch.ops import scheme2 as _s2

    odt = torch.float32 if kn["shrink"] else ctx.out_dtype
    _s2.set_type("dgrad", "dense_mx")
    grad_a = g.gemm_nt(g_row, wt, g_sc, wt_sc, odt)
    _s2.set_type("wgrad", "dense_mx")
    gb = g.gemm_nt(g_t, a_t, g_tsc, a_tsc, odt)
    if kn["shrink"]:
        grad_a = _K.scale_to(grad_a, _K.shrink_c_packed(grad_out, g_row, g_sc) * kn["c_wt"], ctx.out_dtype)
        gb = _K.scale_to(gb, _K.shrink_c_packed(grad_out.t(), g_t, g_tsc) * kn["c_at"], ctx.out_dtype)
    return grad_a, _write_wgrad(ctx, gb), None, None, None
