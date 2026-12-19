###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
"""Zero-padded dense FP8 Linear on the dsv4up Gluon GEMM (gfx1250) for dims the kernel cannot take as they are.

dsv4up needs M, N % 256 and K % 512 (K >= 1024) in all three passes (fwd M.N.K, dgrad M.K.N, wgrad N.K.M), so a
Linear with in/out features like GPT-OSS's hidden 2880 falls back to the slow hipBLASLt/g90 FP8 paths. With
PRIMUS_TURBO_FP8_PAD=1 such a Linear runs padded: in/out features are rounded up to a multiple of 512
(2880 -> 3072) with zeros, which leaves every product unchanged. The zero padding happens inside the quant
kernels (tw_quant_dual / mx_quant_dual ``pad_to``: masked / out-of-bounds loads read 0), so there is no padded
bf16 copy; the N-padded output and the K-padded dgrad are returned as strided views (PRIMUS_TURBO_FP8_PAD_VIEW=0:
contiguous copies):

  fwd   Y = X_p . W_p^T          X_p = [X | 0] (K pad), W_p = [[W, 0], [0, 0]];  Y = Y_p[:, :N]
  dgrad dX = (dY_p . W_p)[:, :K] dY_p = [dY | 0] (N pad)
  wgrad dW = (dY_p^T . X_p)[:N, :K]  (into main_grad: copy / add of the slice)

Tokens (M) must already fit (multiple of 512, >= 1024). Recipes: TENSORWISE (current or delayed scaling,
PRIMUS_TURBO_TW_DELAYED, same amax history keys as tw_gemm) and MX_BLOCKWISE (1x32 E8M0).

Split epilogue (``split=True``; ``lm_head_fp8`` and PRIMUS_TURBO_FP8_PAD_SPLIT=1): a padded output whose padding is
along one dim is written by dsv4up_gemm_split -- columns / rows [0, s0) (s0 = the largest multiple of 512 <= the true
size) straight into the destination (main_grad, or a contiguous dgrad), the remaining < 1 KiB-wide tail into a small
temporary whose valid part is then copied. No [Np, Kp] temporary, no full-size slice copy, contiguous dgrad.
"""

import os

import torch

from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.ops.utils import (
    _get_dummy_wgrad,
    _get_fp8_dtype,
    _setup_fused_grad_accum,
    main_grad_first_write,
)

_ON = os.environ.get("PRIMUS_TURBO_FP8_PAD", "0") == "1"
_VIEW = os.environ.get("PRIMUS_TURBO_FP8_PAD_VIEW", "1") == "1"
_ALIGN = 512
_SPLIT = os.environ.get("PRIMUS_TURBO_FP8_PAD_SPLIT", "0") == "1"
_logged = set()


def _rup(x, a=_ALIGN):
    return (x + a - 1) // a * a


def _mode(config):
    if config.granularity == ScalingGranularity.TENSORWISE:
        return "tw"
    if config.granularity == ScalingGranularity.MX_BLOCKWISE:
        return "mx"
    return None


def wanted(a, b, a_t, b_t, trans_a, trans_b, config, force=False) -> bool:
    if not (_ON or force) or a_t is not None or b_t is not None or trans_a or not trans_b:
        return False
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or type(a) is not torch.Tensor:
        return False
    if a.dim() != 2 or b.dim() != 2 or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    mode = _mode(config)
    if mode is None:
        return False
    if _get_fp8_dtype(config.format, True) != torch.float8_e4m3fn or _get_fp8_dtype(config.format, False) != torch.float8_e4m3fn:
        return False
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

    if not g.enabled():
        return False
    ss = g.shape_supported
    M, K = a.shape
    N = b.shape[0]
    if ss(M, N, K) and ss(M, K, N) and ss(N, K, M):
        return False  # the unpadded paths take it
    Np, Kp = _rup(N), _rup(K)
    ok = ss(M, Np, Kp) and ss(M, Kp, Np) and ss(Np, Kp, M)
    if ok and (mode, M, N, K) not in _logged:
        _logged.add((mode, M, N, K))
        print(f"[primus_turbo] FP8 pad ({mode}): {M}x{N}x{K} -> N {Np}, K {Kp} on dsv4up", flush=True)
    return ok


def _gemm_into(g, A, B, sa, sb, rows, cols, out_dtype, out=None, accumulate=False):
    """C = (A . B^T)[:rows, :cols] for a padded GEMM [Mp, Np] whose padding lies along one dim. Writes into ``out``
    ([rows, cols], stride(1) == 1, any row stride; beta 1 when ``accumulate``) or a new contiguous tensor. Returns
    None when the split epilogue cannot take it (caller falls back to the full GEMM + slice)."""
    Mp, Np = A.shape[0], B.shape[0]
    if out is None:
        out = torch.empty((rows, cols), dtype=out_dtype, device=A.device)
    elif out.stride(1) != 1 or out.dtype != torch.bfloat16 or (out.stride(0) * out.element_size()) % 16:
        return None
    if (rows, cols) == (Mp, Np):
        g.gemm_nt(A, B, sa, sb, out.dtype, out=out, accumulate=accumulate)
        return out
    if rows == Mp:
        axis, size, full = "n", cols, Np
    elif cols == Np:
        axis, size, full = "m", rows, Mp
    else:
        return None
    s0 = size // _ALIGN * _ALIGN
    if s0 == 0:
        return None
    if axis == "n":
        o0, tail = out[:, :s0], torch.empty((Mp, full - s0), dtype=out.dtype, device=A.device)
        dst, src = out[:, s0:], tail[:, : size - s0]
    else:
        o0, tail = out[:s0], torch.empty((full - s0, Np), dtype=out.dtype, device=A.device)
        dst, src = out[s0:], tail[: size - s0]
    if accumulate:
        src.copy_(dst)
    g.gemm_nt_split(A, B, sa, sb, o0, tail, axis, accumulate=accumulate)
    dst.copy_(src)
    return out


class PaddedFP8GemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, out_dtype, config, fuse_bgrad_accum_pattern, split=False):
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        from primus_turbo.pytorch.ops import scheme2 as _s2

        _s2.set_type("fwd", "dense_pad")

        mode = _mode(config)
        from primus_turbo.pytorch.ops import mxq_knobs as _K

        if _K.any_on():  # fail closed: the experiment knobs are wired on the unpadded MX path only
            raise NotImplementedError(
                f"PRIMUS_TURBO_MXQ_SHRINK_FIX / _MXQ_SR / _MXFP8_BWD_BF16 are not wired on the padded FP8 path "
                f"({mode} {tuple(a.shape)} x {tuple(b.shape)}); unset them or use shapes the unpadded path takes")
        M, K = a.shape
        N = b.shape[0]
        Np, Kp = _rup(N), _rup(K)
        ctx.fuse_bgrad_accum, ctx.main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        ctx.wparam = b if ctx.fuse_bgrad_accum else None
        a = a.contiguous()
        w = b.detach().contiguous()
        fp8 = _get_fp8_dtype(config.format, True)
        _nbt = _nba = _nbw = None
        if _s2.producer() and (_s2.DENSE_ROWS or _s2.DENSE_ALT):  # sign-scheme fused S3: signs written by the quantizers
            _R, _A = _s2.DENSE_ROWS, _s2.DENSE_ALT
            _c = _s2.peek_call()
            _pr = _s2.bwd_calls(_c)
            _kw = _s2.key(_pr[1], "B") if _pr else None  # a^T = wgrad B operand
            _th = bool(_R and _pr)
            _kb, _kd, _thd = _s2.fwd_bkeys(_c, _pr, _R)  # W (fwd B) / W^T (dgrad B) keys
            _nba = _s2.mxq_nb(_s2.key(_c, "A"), _R, _A, _kw, _th, False)
            _nbw = _s2.mxq_nb(_kb, _R, False, _kd, _thd, False)
            _nbt = ((_s2.tag(_s2.key(_c, "A"), _R, _A), _s2.tag(_kb, _R, False)),
                    (_s2.tag(_kw, _th, False), _s2.tag(_kd, _thd, False)))
        if mode == "tw":
            from primus_turbo.pytorch.ops import tw_gemm as _tw
            from primus_turbo.triton.quantization.quant_tw_dsv4up import tw_quant_dual

            a_row, a_t, a_sc, a_tsc, _ = _tw.quant(a, b, "x", pad_to=(M, Kp), nb=_nba)
            wq, wt, w_sc, wt_sc, _ = tw_quant_dual(w, pad_to=(Np, Kp), nb=_nbw)
            ctx.tw_owner = b
        else:
            from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual

            a_row, a_sc, a_t, a_tsc = mx_quant_dual(a, fp8, pad_to=(M, Kp), nb=_nba)
            wq, w_sc, wt, wt_sc = mx_quant_dual(w, fp8, pad_to=(Np, Kp), nb=_nbw)
        if _nbt is not None:
            _s2.PRESIGNED[0] = _nbt[0]
        out_p = g.gemm_nt(a_row, wq, a_sc, w_sc, out_dtype)
        ctx.nb_wpos = _s2._state.get("last_wpos")  # forward position (weight-key policy)
        if _s2.PRESIGNED[0] is not None:
            raise RuntimeError("numbug fused S3: fwd presigned operands not consumed")
        ctx.nb_tags = _nbt[1] if _nbt is not None else None
        ctx.save_for_backward(a_t, a_tsc, wt, wt_sc)
        ctx.mode, ctx.dims, ctx.out_dtype, ctx.config = mode, (M, N, K, Np, Kp), out_dtype, config
        ctx.split = bool(split or _SPLIT)
        if Np == N:
            return out_p
        return out_p[:, :N] if _VIEW else out_p[:, :N].contiguous()

    @staticmethod
    def backward(ctx, grad_out):
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        from primus_turbo.pytorch.ops import scheme2 as _s2

        _s2.set_type("dgrad", "dense_pad")
        M, N, K, Np, Kp = ctx.dims
        g_p = grad_out.contiguous()
        _pre_d = _pre_w = _nbg = None
        _s2.note_backward()
        a_t, a_tsc, wt, wt_sc = ctx.saved_tensors
        if getattr(ctx, "nb_tags", None) is not None:  # sign-scheme fused S3 (dgrad call cd, wgrad call cd + 1)
            _R, _A = _s2.DENSE_ROWS, _s2.DENSE_ALT
            _cd = _s2.peek_call()
            _nbg = _s2.mxq_nb(_s2.key(_cd, "A"), _R, _A, _s2.key(_cd + 1, "A"), _R, _A)
            _pre_d = (_s2.tag(_s2.key(_cd, "A"), _R, _A), ctx.nb_tags[1])
            _pre_w = (_s2.tag(_s2.key(_cd + 1, "A"), _R, _A), ctx.nb_tags[0])
        if ctx.mode == "tw":
            from primus_turbo.pytorch.ops import tw_gemm as _tw

            g_row, g_t, g_sc, g_tsc, _ = _tw.quant(g_p, ctx.tw_owner, "g", pad_to=(M, Np), nb=_nbg)
            ctx.tw_owner = None
        else:
            from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual

            g_row, g_sc, g_t, g_tsc = mx_quant_dual(g_p, _get_fp8_dtype(ctx.config.format, False), pad_to=(M, Np),
                                                    nb=_nbg)
            _s2.nanchk_quant("dense/grad_out", g_p, g_row, g_sc)
        dg = (g_row, wt, g_sc, wt_sc)
        wg = (g_t, a_t, g_tsc, a_tsc)
        del g_row
        _s2.set_dgrad_wpos(getattr(ctx, "nb_wpos", None))  # weight-key policy of the dgrad call (split or not)
        _s2.PRESIGNED[0] = _pre_d  # consumed by the one dgrad GEMM below (split or full)
        grad_a = _gemm_into(g, *dg, M, K, ctx.out_dtype) if (ctx.split and Kp != K) else None
        if grad_a is None:
            grad_a = g.gemm_nt(*dg, ctx.out_dtype)
            if Kp != K:
                grad_a = grad_a[:, :K] if (_VIEW and not ctx.split) else grad_a[:, :K].contiguous()
        if _s2.PRESIGNED[0] is not None:
            raise RuntimeError("numbug fused S3: dgrad presigned operands not consumed")
        del dg  # the row-quantized grad (M x Np fp8) is dead before the wgrad GEMM
        padded_w = (Np, Kp) != (N, K)
        _s2.set_type("wgrad", "dense_pad")
        _s2.PRESIGNED[0] = _pre_w  # sign-scheme fused S3: consumed by the one wgrad gemm_nt below
        if ctx.fuse_bgrad_accum:
            mg = ctx.main_grad
            overwrite = main_grad_first_write(ctx.wparam)
            if not padded_w:
                from primus_turbo.pytorch.kernels.gemm.gemm_fp8_flydsl_gfx1250_impl import accum_supported

                if accum_supported(mg, mg.shape[0], mg.shape[1]) and not (overwrite and mg.dtype != ctx.out_dtype):
                    g.gemm_nt(*wg[:2], *wg[2:], mg.dtype, out=mg, accumulate=not overwrite)
                else:
                    gb = g.gemm_nt(*wg, ctx.out_dtype)
                    mg.copy_(gb) if overwrite else mg.add_(gb)
            elif not (ctx.split and _gemm_into(g, *wg, N, K, mg.dtype, out=mg, accumulate=not overwrite) is not None):
                gb = g.gemm_nt(*wg, ctx.out_dtype)[:N, :K]
                mg.copy_(gb) if overwrite else mg.add_(gb)
            ctx.main_grad = ctx.wparam = None
            grad_b = _get_dummy_wgrad(list(mg.shape), ctx.out_dtype)
        else:
            grad_b = g.gemm_nt(*wg, ctx.out_dtype)
            if padded_w:
                grad_b = grad_b[:N, :K].contiguous()
        if _s2.PRESIGNED[0] is not None:
            raise RuntimeError("numbug fused S3: wgrad presigned operands not consumed")
        return grad_a, grad_b, None, None, None, None


def lm_head_fp8(a, b, out_dtype, config, fuse_bgrad_accum_pattern=None):
    """Y = a . b^T for an LM head (b [vocab, hidden]) on padded dsv4up FP8 (TENSORWISE or MX_BLOCKWISE) with the split
    epilogue, independent of PRIMUS_TURBO_FP8_PAD. Returns None when the shapes / recipe do not fit (caller keeps BF16)."""
    if not wanted(a, b, None, None, False, True, config, force=True):
        return None
    return PaddedFP8GemmFunction.apply(a, b, out_dtype, config, fuse_bgrad_accum_pattern, True)
