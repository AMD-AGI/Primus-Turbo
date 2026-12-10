###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 experts for the padded MegaMoE (GPT-OSS: H = I = 2880 padded to 3072), gfx1250 (PRIMUS_OSS_MOE_MX4=1).

Recipe as the dense gfx1250 MXFP4 path (gemm_mxfp4_gfx1250): activations / gradients 1x32 E8M0 + E2M1, weights
32x32 2D blocks (W^T for the dgrads is the transpose of the same blocks), wgrad operands with a 16-point Hadamard
along tokens. All expert GEMMs are single launches of the grouped Gluon kernel (gluon/gemm/grouped_gemm_mxfp4_kernel):

  fwd   l1 = pool(x) . W1_e^T,  act = w_route * swiglu(l1),  l2 = act . W2_e^T,  y = combine(l2)
  bwd   d act = pool(dy) . W2_e,  d l1 = swiglu'(...),  dx = combine(d l1 . W1_e),
        dW2_e = d l2^T . act,  dW1_e = d l1^T . pool(x)   (stored straight into the unpadded main_grad)

Needs balanced routing: every expert gets exactly T K / E pool rows, a multiple of 1024 (Primus' forced-even router;
checked on device).
"""

import os

import torch
import triton
import triton.language as tl

import primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk as _B
from primus_turbo.gluon.gemm.grouped_gemm_mxfp4_kernel import ggemm_rows, ggemm_rows_tw, ggemm_wgrad
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, main_grad_first_write
from primus_turbo.triton.quantization.quant_mxfp4_dual_kernel import mxfp4_quant_dual
from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import build_routing_blk, route_dw, swiglu_act_w

__all__ = ["mx4_refresh", "mx4_moe_padded"]

# PRIMUS_OSS_MOE_MX4_FUSE=1: the SwiGLU fwd / bwd are fused with the MXFP4 quants (gluon swiglu_mxfp4_moe_gluon),
# no bf16 act / d l1 in HBM
_FUSE = __import__("os").environ.get("PRIMUS_OSS_MOE_MX4_FUSE", "0") == "1"


@triton.jit
def _wpad_bf16_kernel(W, OUT, N, K, NP, KP, HALF, HALFP, SPLIT: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """OUT [E, NP, KP] = zero-padded W [E, N, K] (SPLIT = 2: two row halves of HALF rows, each padded to HALFP).
    grid (cdiv(E * NP, BR), cdiv(KP, BC))."""
    rp = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    e = rp // NP
    n = rp - e * NP
    if SPLIT == 2:
        h = n // HALFP
        j = n - h * HALFP
        rv = j < HALF
        rs = h * HALF + j
    else:
        rv = n < N
        rs = n
    m = rv[:, None] & (c < K)[None, :]
    v = tl.load(W + (e.to(tl.int64) * N + rs)[:, None] * K + c[None, :], mask=m, other=0.0)
    tl.store(OUT + rp.to(tl.int64)[:, None] * KP + c[None, :], v, mask=(c < KP)[None, :])


@torch.no_grad()
def mx4_refresh(cache):
    """MXFP4 copies of the cache's expert weight, zero-padded to [E, NP, KP] (split = 2: gate / up halves padded
    separately): (q [E*NP, KP/2], s, qT [KP, E*NP/2], sT)."""
    _B._materialize(cache.weight)
    w = cache.weight.detach()
    assert w.is_contiguous()
    E, N, K = w.shape
    NP, KP = cache.NP, cache.KP
    if _WSEG and w.data_ptr() % 16 == 0 and (K * 2) % 16 == 0:
        # plain TDM tile loads of the [gate | up] (split = 2) / whole row segments, zero padding by descriptor bounds
        from primus_turbo.gluon.quantization.quant_mxfp4_dual_gluon import mxfp4_quant_dual_seg_gluon

        half, halfp = (N // 2, NP // 2) if cache.split == 2 else (N, NP)
        cache.m4 = mxfp4_quant_dual_seg_gluon(w.view(E * N, K), half, halfp, E * NP, n_pad=KP, twod=True)
        cache.valid = True
        return
    if _GQ and w.data_ptr() % 16 == 0 and (K * 2) % 16 == 0:
        # TDM gather of the source rows (-1 = zero padding row) + K zero fill, straight into the quant
        rm = getattr(cache, "_mx4_rowmap", None)
        if rm is None:
            n = torch.arange(NP, device=w.device)
            if cache.split == 2:
                h, hp = N // 2, NP // 2
                src = torch.where(n % hp < h, (n // hp) * h + n % hp, -1)
            else:
                src = torch.where(n < N, n, -1)
            e = torch.arange(E, device=w.device)[:, None]
            rm = torch.where(src[None] >= 0, e * N + src[None], -1).to(torch.int32).reshape(-1).contiguous()
            cache._mx4_rowmap = rm
        from primus_turbo.gluon.quantization.quant_mxfp4_dual_gluon import mxfp4_quant_dual_gather_gluon

        cache.m4 = mxfp4_quant_dual_gather_gluon(w.view(E * N, K), rm, E * NP, n_pad=KP, twod=True)
        cache.valid = True
        return
    wp = torch.empty((E * NP, KP), dtype=torch.bfloat16, device=w.device)
    half, halfp = (N // 2, NP // 2) if cache.split == 2 else (N, NP)
    BR, BC = 16, 512
    _wpad_bf16_kernel[(E * NP // BR, triton.cdiv(KP, BC))](w, wp, N, K, NP, KP, half, halfp, SPLIT=cache.split,
                                                           BR=BR, BC=BC, num_warps=4)
    cache.m4 = mxfp4_quant_dual(wp, twod=True)
    cache.valid = True


@triton.jit
def _gather_pad_kernel(X, ROWMAP, OUT, H, HP, BH: tl.constexpr):
    """OUT[p, :HP] = X[ROWMAP[p], :H] (zero columns past H, zero rows where ROWMAP < 0). grid (P, cdiv(HP, BH))."""
    p = tl.program_id(0)
    c = tl.program_id(1) * BH + tl.arange(0, BH)
    r = tl.load(ROWMAP + p)
    m = (c < H) & (r >= 0)
    v = tl.load(X + r.to(tl.int64) * H + c, mask=m, other=0.0)
    tl.store(OUT + p.to(tl.int64) * HP + c, v, mask=c < HP)


_GQ = os.environ.get("PRIMUS_OSS_MOE_MX4_GATHERQ", "1") == "1"
# PRIMUS_OSS_MOE_MX4_WSEG=1: weight refresh by segment tile loads instead of the TDM row gather (same outputs)
_WSEG = os.environ.get("PRIMUS_OSS_MOE_MX4_WSEG", "0") == "1"


def _gather_quant(x, rowmap, P, HP):
    """MXFP4 dual quant (wgrad RHT) of x[rowmap] zero-padded to [P, HP]: one Gluon TDM-gather kernel, else
    _gather_pad + mxfp4_quant_dual."""
    if _GQ and x.data_ptr() % 16 == 0 and (x.shape[1] * 2) % 16 == 0:
        from primus_turbo.gluon.quantization.quant_mxfp4_dual_gluon import mxfp4_quant_dual_gather_gluon

        return mxfp4_quant_dual_gather_gluon(x, rowmap.to(torch.int32), P, n_pad=HP, col_rht=True)
    return mxfp4_quant_dual(_gather_pad(x, rowmap, P, HP), col_rht=True)


def _gather_pad(x, rowmap, P, HP):
    T, H = x.shape
    out = torch.empty((P, HP), dtype=torch.bfloat16, device=x.device)
    _gather_pad_kernel[(P, triton.cdiv(HP, 1024))](x, rowmap, out, H, HP, BH=1024, num_warps=4)
    return out


@triton.jit
def _swiglu_fwd_kernel(L1, W, OUT, I, ALPHA: tl.constexpr, OFF: tl.constexpr, GLO: tl.constexpr, GHI: tl.constexpr,
                       UCL: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    p = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    rowp = L1 + p[:, None].to(tl.int64) * (2 * I)
    g = tl.load(rowp + c[None, :]).to(tl.float32)
    u = tl.load(rowp + I + c[None, :]).to(tl.float32)
    w = tl.load(W + p)
    act = swiglu_act_w(g, u, w, ALPHA, OFF, GLO, GHI, UCL)
    tl.store(OUT + p[:, None].to(tl.int64) * I + c[None, :], act.to(tl.bfloat16))


@triton.jit
def _swiglu_bwd_kernel(DA, L1, W, OUT, GW, I, ALPHA: tl.constexpr, OFF: tl.constexpr, GLO: tl.constexpr,
                       GHI: tl.constexpr, UCL: tl.constexpr, BR: tl.constexpr):
    """d act_w [P, I] -> d l1 [P, 2I] bf16 and GW [P, I/128] partials of d w (the fp8 kernel's math). BC = 128."""
    p = tl.program_id(0) * BR + tl.arange(0, BR)
    pc = tl.program_id(1)
    c = pc * 128 + tl.arange(0, 128)
    rowp = L1 + p[:, None].to(tl.int64) * (2 * I)
    g0 = tl.load(rowp + c[None, :]).to(tl.float32)
    u0 = tl.load(rowp + I + c[None, :]).to(tl.float32)
    d = tl.load(DA + p[:, None].to(tl.int64) * I + c[None, :]).to(tl.float32)
    w = tl.load(W + p)
    g = tl.minimum(tl.maximum(g0, GLO), GHI)
    u = tl.minimum(tl.maximum(u0, -UCL), UCL)
    sg = tl.sigmoid(ALPHA * g)
    silu = g * sg
    up = u + OFF
    tl.store(GW + p.to(tl.int64) * (I // 128) + pc, tl.sum(d * silu * up, axis=1))
    dw = d * w[:, None]
    gin = (g0 >= GLO) & (g0 <= GHI)
    uin = (u0 >= -UCL) & (u0 <= UCL)
    d_up = tl.where(uin, dw * silu, 0.0)
    d_gate = tl.where(gin, dw * up * (sg + ALPHA * g * sg * (1.0 - sg)), 0.0)
    o = OUT + p[:, None].to(tl.int64) * (2 * I) + c[None, :]
    tl.store(o, d_gate.to(tl.bfloat16))
    tl.store(o + I, d_up.to(tl.bfloat16))


def _act(activation):
    from primus_turbo.flydsl.utils.glu_activation import activation_constexpr

    alpha, off, glo, ghi, ucl = activation_constexpr(activation)
    return dict(ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl)


def _wgrad(w, accumulate, run):
    """run(out, beta1) writes the expert wgrad into out [E, N, K]; main_grad directly when fused."""
    mg = _B._setup_accum(w, accumulate)
    if mg is not None:
        run(mg, not main_grad_first_write(w))
        w._primus_main_grad_sumsq_fresh = False
        w.grad_added_to_main_grad = True
        return _get_dummy_wgrad(w.shape, w.dtype)
    out = torch.empty(w.shape, dtype=torch.bfloat16, device=w.device)
    run(out, False)
    return out.to(w.dtype)


class _MXFP4MoEPadded(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, topk_idx, topk_w, w1, w2, c1, c2, activation, accumulate):
        T, H = x.shape
        K = topk_idx.shape[1]
        E, I2, _ = w1.shape
        I = I2 // 2
        HP, IP = c2.NP, c2.KP
        R = T * K
        assert R % E == 0 and (R // E) % 1024 == 0 and R // E >= 2048, f"MXFP4 MegaMoE needs T*K/E % 1024 == 0, >= 2048: {R}/{E}"
        Me = R // E
        P = E * Me
        if not (c1.valid and c2.valid):
            mx4_refresh(c1)
            mx4_refresh(c2)
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk_pad import _route_block

        rowmap, route_w, inv, poffs, _ = build_routing_blk(
            topk_idx, topk_w.float(), E, R + E * _B._ALIGN, align=_B._ALIGN, block=_route_block(R)
        )
        from primus_turbo.pytorch.ops.moe import fused_mega_moe_fp8blk_pad as _P

        if _P._ASSERT_LITE:  # same condition in 2 launches instead of 5
            _P.assert_even_windows(poffs, Me)
        else:
            torch._assert_async((poffs == torch.arange(E + 1, device=x.device, dtype=poffs.dtype) * Me).all())
        xq, xs, xT, xTs = _gather_quant(x.contiguous(), rowmap, P, HP)
        l1 = ggemm_rows(xq, xs, c1.m4[0], c1.m4[1], E)  # [P, 2IP]
        del xq, xs
        a = _act(activation)
        if _FUSE:
            from primus_turbo.gluon.quantization.swiglu_mxfp4_moe_gluon import moe_swiglu_mxfp4_fwd

            aq, as_, aT, aTs = moe_swiglu_mxfp4_fwd(l1, route_w, a)
        else:
            act = torch.empty((P, IP), dtype=torch.bfloat16, device=x.device)
            _swiglu_fwd_kernel[(P // 64, IP // 128)](l1, route_w, act, IP, BR=64, BC=128, num_warps=4, **a)
            aq, as_, aT, aTs = mxfp4_quant_dual(act, col_rht=True)
            del act
        l2 = ggemm_rows(aq, as_, c2.m4[0], c2.m4[1], E)  # [P, HP]
        del aq, as_
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk_pad import _combine_pad

        y = _combine_pad(l2, inv, T, K, H)
        ctx.save_for_backward(xT, xTs, aT, aTs, l1, route_w, rowmap, inv)
        ctx.c1, ctx.c2, ctx.w1, ctx.w2 = c1, c2, w1, w2
        ctx.activation, ctx.accumulate, ctx.dims = activation, accumulate, (T, H, K, E, I, P, HP, IP)
        ctx.topk_dtype = topk_w.dtype
        return y

    @staticmethod
    def backward(ctx, dy):
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk_pad import _combine_pad

        xT, xTs, aT, aTs, l1, route_w, rowmap, inv = ctx.saved_tensors
        T, H, K, E, I, P, HP, IP = ctx.dims
        c1, c2, w1, w2 = ctx.c1, ctx.c2, ctx.w1, ctx.w2
        dq, ds, dT, dTs = _gather_quant(dy.to(torch.bfloat16).contiguous(), rowmap, P, HP)
        dact = ggemm_rows_tw(dq, ds, c2.m4[2], c2.m4[3], E)  # [P, IP]
        del dq, ds
        if _FUSE:
            from primus_turbo.gluon.quantization.swiglu_mxfp4_moe_gluon import moe_swiglu_mxfp4_bwd

            gq, gs, gT, gTs, gw = moe_swiglu_mxfp4_bwd(dact, l1, route_w, _act(ctx.activation))
            del dact
        else:
            dl1 = torch.empty((P, 2 * IP), dtype=torch.bfloat16, device=dy.device)
            gw = torch.empty((P, IP // 128), dtype=torch.float32, device=dy.device)
            _swiglu_bwd_kernel[(P // 64, IP // 128)](dact, l1, route_w, dl1, gw, IP, BR=64, num_warps=4,
                                                     **_act(ctx.activation))
            del dact
            gq, gs, gT, gTs = mxfp4_quant_dual(dl1, col_rht=True)
            del dl1
        dtw = route_dw(inv, gw, ctx.topk_dtype).view(T, K)
        dW2 = _wgrad(w2, ctx.accumulate,
                     lambda out, acc: ggemm_wgrad(dT, dTs, aT, aTs, E, out, H, I, I, H * I, acc))
        del dT, dTs

        def w1run(out, acc):
            ggemm_wgrad(gT[:IP], gTs[: IP // 128], xT, xTs, E, out, I, H, H, 2 * I * H, acc)
            ggemm_wgrad(gT[IP:], gTs[IP // 128:], xT, xTs, E, out[:, I:], I, H, H, 2 * I * H, acc)

        dW1 = _wgrad(w1, ctx.accumulate, w1run)
        del gT, gTs
        dxp = ggemm_rows_tw(gq, gs, c1.m4[2], c1.m4[3], E)  # [P, HP], K = 2 IP
        dx = _combine_pad(dxp, inv, T, K, H)
        return dx, None, dtw, dW1, dW2, None, None, None, None


def mx4_moe_padded(x, topk_idx, topk_weights, w1, w2, cache1, cache2, activation=None, accumulate_wgrad=False):
    return _MXFP4MoEPadded.apply(x.contiguous(), topk_idx.to(torch.int64).contiguous(), topk_weights, w1, w2, cache1,
                                 cache2, activation, accumulate_wgrad)
