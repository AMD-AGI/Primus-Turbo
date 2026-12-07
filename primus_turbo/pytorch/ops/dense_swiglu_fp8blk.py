###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
"""Dense SwiGLU + fc2 on block FP8 (gfx1250 dsv4up), with the activation quant fused into the SwiGLU kernels.

``swiglu_fc2_fp8blk(l1, w2)``: l1 = fc1 output [T, 2I] bf16 (gate | up, Megatron's chunk order), w2 [H, I].
  forward:  one kernel computes act = silu(gate) * up and writes its 1x128 / 128x1 FP8 copies with the scales in
            the dsv4up packed layout (no bf16 activation in HBM), then Y = act . w2^T on dsv4up.
  backward: dY dual quant; dact = dY . w2 (dsv4up); dW2 = dY^T . act^T straight into main_grad; then one kernel
            computes the SwiGLU backward and writes the 1x128 / 128x1 FP8 copies of dL1 (no bf16 dL1, no concat).
            Those copies are handed to the fc1 FP8GemmBlockFunction backward through ``take_pending_grad``; autograd
            itself carries a stride-0 placeholder for dL1.
The kernels are Turbo's MegaMoE SwiGLU dual-quant kernels with a unit routing weight (exact: x * 1.0).
"""

import math
import os

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core import fp8blk_weight_cache
from primus_turbo.pytorch.ops.utils import (
    _get_dummy_wgrad,
    _setup_fused_grad_accum,
    main_grad_first_write,
)

_ACT = (1.0, 0.0, None, None, None)  # plain SwiGLU: alpha 1, no offset, no clamps
_ACT_GL = (1.0, 0.0, -math.inf, math.inf, math.inf)  # the same, in the kernels' constexpr form
_E4M3 = torch.float8_e4m3fn
_ONES = {}
_PENDING = []


def _ones(T, dev):
    k = (T, dev)
    t = _ONES.get(k)
    if t is None:
        t = _ONES[k] = torch.ones(T, dtype=torch.float32, device=dev)
    return t


_PREAL = {}


def _preal(T, dev):
    k = (T, dev)
    t = _PREAL.get(k)
    if t is None:
        t = _PREAL[k] = torch.full((1,), T, dtype=torch.int32, device=dev)
    return t


def _use_gluon() -> bool:
    if os.environ.get("PRIMUS_DENSE_SWIGLU_GLUON", "1") == "0":
        return False
    from primus_turbo.gluon.gate import gluon_ok

    return gluon_ok()


def _swiglu_fwd(l1):
    """act = silu(gate) * up of l1 [T, 2I] -> (q [T, I], s, qT [I, T], sT) with dsv4up packed scales."""
    T, I2 = l1.shape
    I = I2 // 2
    if _use_gluon():
        # persistent Gluon MegaMoE kernel (x4 / compact scale layouts; byte-identical to the Triton kernel) + one pack
        from primus_turbo.gluon.activation.swiglu_fp8blk_fwd_kernel import swf_gl
        from primus_turbo.gluon.gemm.gemm_fp8blk_utils import pack_scales
        from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import _dual_alloc

        q, s, qT, sT = _dual_alloc(T, I, _E4M3, 0, True, l1.device)
        swf_gl(l1, _ones(T, l1.device), _preal(T, l1.device), _ACT_GL, q, s, qT, sT)
        _, ps, psT, _ = pack_scales([None, (s[:, ::4], 1, T, I), (sT, 1, I, T), None])
        return q, ps, qT, psT
    from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import swiglu_fwd_dual_blk

    return swiglu_fwd_dual_blk(l1, _ones(T, l1.device), _ACT, _E4M3, scale_layout="packed")


def _swiglu_bwd(d_act, l1):
    """dL1 [T, 2I] of the SwiGLU -> (q, s, qT, sT) with dsv4up packed scales."""
    T, I = d_act.shape
    if _use_gluon():
        from primus_turbo.gluon.activation.swiglu_fp8blk_bwd_kernel import swb_gl
        from primus_turbo.gluon.gemm.gemm_fp8blk_utils import pack_scales
        from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import _dual_alloc

        q, s, qT, sT = _dual_alloc(T, 2 * I, _E4M3, 0, True, l1.device)
        gw = torch.empty((T, I // 128), device=l1.device, dtype=torch.float32)
        swb_gl(d_act.contiguous(), l1, _ones(T, l1.device), q, s, qT, sT, gw, _preal(T, l1.device), *_ACT_GL)
        _, ps, psT, _ = pack_scales([None, (s[:, ::4], 1, T, 2 * I), (sT, 1, 2 * I, T), None])
        return q, ps, qT, psT
    from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import swiglu_bwd_dual_blk

    return swiglu_bwd_dual_blk(d_act, l1, _ones(T, l1.device), _ACT, _E4M3, scale_layout="packed", raw_dw=True)[:4]


def usable(l1: torch.Tensor, w2: torch.Tensor) -> bool:
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

    if not (g.enabled() and envs.PRIMUS_TURBO_FP8_BLOCK_UE8M0):
        return False
    if l1.dim() != 2 or w2.dim() != 2 or l1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return False
    T, I2 = l1.shape
    I, H = I2 // 2, w2.shape[0]
    if I2 % 2 or w2.shape[1] != I or I % 128:
        return False
    ss = g.shape_supported
    # fc2 fwd / dgrad / wgrad, and the fc1 dgrad / wgrad that consume the fused dL1 copies
    return ss(T, H, I) and ss(T, I, H) and ss(H, I, T) and ss(T, H, I2) and ss(I2, H, T)


def take_pending_grad(grad_out: torch.Tensor):
    """The quantized dL1 for the fc1 backward whose grad_out is our placeholder, else None."""
    if not _PENDING or grad_out.dim() != 2 or grad_out.stride() != (0, 0):
        return None
    shape, payload = _PENDING[-1]
    if tuple(grad_out.shape) != shape:
        return None
    _PENDING.pop()
    return payload


def _weight_planes(w):
    """FP8 W [N, K], W^T [K, N] and their dsv4up packed scales (from the optimizer-written cache when ready)."""
    from primus_turbo.gluon.gemm.gemm_fp8blk_utils import pack_scales

    N, K = w.shape
    wc = fp8blk_weight_cache.lookup(w, _E4M3)
    if wc is not None:
        b_row, b_e, b_t, b_te = wc.w, wc.e8m0, wc.wt, wc.e8m0_t
    else:
        from primus_turbo.pytorch.core.low_precision import ScalingGranularity, ScalingRecipe
        from primus_turbo.pytorch.ops.quantization import quantize_fp8
        from primus_turbo.triton.quantization.quantization_fp8blk_dual_kernel import e8m0_of

        b_row, s = quantize_fp8(
            w, _E4M3, ScalingGranularity.BLOCKWISE, block_size=128, scaling_recipe=ScalingRecipe(use_2d_block=True)
        )
        b_e = e8m0_of(s)
        b_t = b_row.t().contiguous()
    _, pb, pbt, _ = pack_scales([None, (b_e, 128, N, K), (b_e.t(), 128, K, N), None])
    return b_row, pb, b_t, pbt


class SwiGLUFC2BlockFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, l1, w2, fuse_bgrad_accum_pattern=None):
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        ctx.fuse_bgrad_accum, ctx.main_grad = _setup_fused_grad_accum(w2, fuse_bgrad_accum_pattern)
        ctx.wparam = w2 if ctx.fuse_bgrad_accum else None
        l1 = l1.contiguous()
        T = l1.shape[0]
        q, s, qT, sT = _swiglu_fwd(l1)
        w_row, pb, w_t, pbt = _weight_planes(w2)
        out = g.gemm_nt(q, w_row, s, pb, torch.bfloat16)
        ctx.save_for_backward(l1, qT, sT, w_t, pbt)
        ctx.w_shape = tuple(w2.shape)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        from primus_turbo.pytorch.kernels.gemm.gemm_fp8_flydsl_gfx1250_impl import accum_supported
        from primus_turbo.triton.quantization.quantization_fp8blk_dual_kernel import quant_dual_t_e8m0_v2

        l1, qT, sT, w_t, pbt = ctx.saved_tensors
        g_row, _, g_re, g_t, g_te = quant_dual_t_e8m0_v2(
            grad_out.contiguous(), _E4M3, row_layout="packed", t_layout="packed", site="b"
        )
        # dact [T, I] = dY [T, H] . (W2^T)[I, H]^T
        d_act = g.gemm_nt(g_row, w_t, g_re, pbt, torch.bfloat16)
        # dW2 [H, I] = (dY^T)[H, T] . (act^T)[I, T]^T
        if ctx.fuse_bgrad_accum:
            mg = ctx.main_grad
            overwrite = main_grad_first_write(ctx.wparam)
            if accum_supported(mg, *ctx.w_shape) and not (overwrite and mg.dtype != torch.bfloat16):
                g.gemm_nt(g_t, qT, g_te, sT, mg.dtype, out=mg, accumulate=not overwrite)
            else:
                gb = g.gemm_nt(g_t, qT, g_te, sT, torch.bfloat16)
                mg.copy_(gb) if overwrite else mg.add_(gb)
            ctx.main_grad = ctx.wparam = None
            grad_w = _get_dummy_wgrad(list(ctx.w_shape), torch.bfloat16)
        else:
            grad_w = g.gemm_nt(g_t, qT, g_te, sT, torch.bfloat16)
        del g_row, g_re, g_t, g_te
        T = l1.shape[0]
        q1, s1, q1T, s1T = _swiglu_bwd(d_act, l1)
        _PENDING.append((tuple(l1.shape), (q1, s1, q1T, s1T)))
        grad_l1 = torch.zeros((), dtype=l1.dtype, device=l1.device).expand(l1.shape)
        return grad_l1, grad_w, None


def swiglu_fc2_fp8blk(l1, w2, fuse_bgrad_accum_pattern=None):
    return SwiGLUFC2BlockFunction.apply(l1, w2, fuse_bgrad_accum_pattern)
