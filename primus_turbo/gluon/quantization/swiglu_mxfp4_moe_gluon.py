###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Clamped, routing-weighted SwiGLU fused with the MXFP4 dual quant (gfx1250 Gluon), for the MXFP4 MegaMoE experts
(pytorch/ops/moe/fused_mega_moe_mxfp4_pad). The swiglu_mxfp4_gluon pipeline with the MegaMoE activation
(quantization_fp8blk_moe_kernel.swiglu_act_w): g = clamp(gate, lo, hi), u = clamp(up, -ucl, ucl),
act = w[p] * g * sigmoid(alpha g) * (u + off).

  fwd: l1 [P, 2I], w [P]          -> MXFP4 row copy of act [P, I/2] + transposed copy [I, P/2]
  bwd: d act [P, I], l1, w        -> MXFP4 row copy of d l1 [P, I] + transposed copy [2I, P/2],
                                     GW [P, I/128] partial sums of d act * act / w (the routing-weight gradient)
"""

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon.quantization.quant_mxfp4_dual_gluon import _HWCVT, _STV, _mx4_tile
from primus_turbo.gluon.quantization.quantization_fp8blk_dual_kernel import _ncu
from primus_turbo.gluon.quantization.swiglu_mxfp4_gluon import _lr_load, _sig


@gluon.jit
def _moe_swiglu_mx4_fwd_kernel(H, W, QR, ER, QT, ET, M, F, M2, F2, stride_h, ALPHA: gl.constexpr,
                               OFF: gl.constexpr, GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr,
                               NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    LR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    bufs = gl.allocate_shared_memory(gl.bfloat16, [2 * NS, 128, 128], SH)
    hd = tdm.make_tensor_descriptor(base=H, shape=(M, 2 * F), strides=(stride_h, 1), block_shape=(128, 128),
                                    layout=SH)
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (F // 128)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        t = gl.minimum(pid + s * NPROG, ntiles - 1)
        tdm.async_load(hd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(2 * s))
        tdm.async_load(hd, [(t % nbm) * 128, F + (t // nbm) * 128], bufs.index(2 * s + 1))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        r = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LR))
        w = gl.load(W + r)
        tn_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
        tdm.async_wait(2 * (NS - 2))
        gl.barrier()
        sl = ((it + NS - 1) % NS) * 2
        tdm.async_load(hd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl))
        tdm.async_load(hd, [(tn_ % nbm) * 128, F + (tn_ // nbm) * 128], bufs.index(sl + 1))
        cur = (it % NS) * 2
        g = gl.minimum(gl.maximum(_lr_load(bufs.index(cur)), GLO), GHI)
        u = gl.minimum(gl.maximum(_lr_load(bufs.index(cur + 1)), -UCL), UCL)
        o = (g * _sig(ALPHA * g) * (u + OFF) * w[:, None]).to(gl.bfloat16)
        gl.barrier()
        bufs.index(cur).store(o)
        gl.barrier()
        _mx4_tile(bufs.index(cur), tm, t // nbm, QR, ER, QT, ET, M, F, M2, F2, True, True, False, True, False, HWCVT,
                  STV)
        gl.barrier()
    tdm.async_wait(0)


@gluon.jit
def _moe_swiglu_mx4_fwd_h_kernel(H, W, QR, ER, QT, ET, M, F, M2, F2, stride_h, ALPHA: gl.constexpr,
                                 OFF: gl.constexpr, GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr,
                                 NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    """_moe_swiglu_mx4_fwd_kernel with the activation computed in two 64-column halves (fewer registers -> more
    programs per CU); NS = 1: no prefetch ring (the other programs of the CU hide the loads)."""
    LH: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]],
        lane_bases=[[0, 32], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 64],
    )
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    bufs = gl.allocate_shared_memory(gl.bfloat16, [2 * NS, 128, 128], SH)
    hd = tdm.make_tensor_descriptor(base=H, shape=(M, 2 * F), strides=(stride_h, 1), block_shape=(128, 128),
                                    layout=SH)
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (F // 128)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        t = gl.minimum(pid + s * NPROG, ntiles - 1)
        tdm.async_load(hd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(2 * s))
        tdm.async_load(hd, [(t % nbm) * 128, F + (t // nbm) * 128], bufs.index(2 * s + 1))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        r = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LH))
        w = gl.load(W + r)
        if NS == 1:
            cur = 0
            tdm.async_load(hd, [tm * 128, (t // nbm) * 128], bufs.index(0))
            tdm.async_load(hd, [tm * 128, F + (t // nbm) * 128], bufs.index(1))
            tdm.async_wait(0)
            gl.barrier()
        else:
            tn_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait(2 * (NS - 2))
            gl.barrier()
            sl = ((it + NS - 1) % NS) * 2
            tdm.async_load(hd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl))
            tdm.async_load(hd, [(tn_ % nbm) * 128, F + (tn_ // nbm) * 128], bufs.index(sl + 1))
            cur = (it % NS) * 2
        for hh in gl.static_range(2):
            gb = bufs.index(cur).slice(hh * 64, 64, 1)
            g = gl.minimum(gl.maximum(gb.load(LH).to(gl.float32), GLO), GHI)
            u = gl.minimum(gl.maximum(bufs.index(cur + 1).slice(hh * 64, 64, 1).load(LH).to(gl.float32), -UCL), UCL)
            o = (g * _sig(ALPHA * g) * (u + OFF) * w[:, None]).to(gl.bfloat16)
            gl.barrier()
            gb.store(o)
        gl.barrier()
        _mx4_tile(bufs.index(cur), tm, t // nbm, QR, ER, QT, ET, M, F, M2, F2, True, True, False, True, False, HWCVT,
                  STV)
        gl.barrier()
    tdm.async_wait(0)


@gluon.jit
def _moe_swiglu_mx4_bwd_kernel(G, H, W, GW, QR, ER, QT, ET, M, F, M2, stride_g, stride_h, ALPHA: gl.constexpr,
                               OFF: gl.constexpr, GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr,
                               NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    LR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    bufs = gl.allocate_shared_memory(gl.bfloat16, [3 * NS, 128, 128], SH)
    hd = tdm.make_tensor_descriptor(base=H, shape=(M, 2 * F), strides=(stride_h, 1), block_shape=(128, 128),
                                    layout=SH)
    gd = tdm.make_tensor_descriptor(base=G, shape=(M, F), strides=(stride_g, 1), block_shape=(128, 128), layout=SH)
    pid = gl.program_id(0)
    nbm = M // 128
    nbf = F // 128
    ntiles = nbm * nbf
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        t = gl.minimum(pid + s * NPROG, ntiles - 1)
        tdm.async_load(hd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(3 * s))
        tdm.async_load(hd, [(t % nbm) * 128, F + (t // nbm) * 128], bufs.index(3 * s + 1))
        tdm.async_load(gd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(3 * s + 2))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        tn = t // nbm
        r = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LR))
        w = gl.load(W + r)
        tn_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
        tdm.async_wait(3 * (NS - 2))
        gl.barrier()
        sl = ((it + NS - 1) % NS) * 3
        tdm.async_load(hd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl))
        tdm.async_load(hd, [(tn_ % nbm) * 128, F + (tn_ // nbm) * 128], bufs.index(sl + 1))
        tdm.async_load(gd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl + 2))
        cur = (it % NS) * 3
        g0 = _lr_load(bufs.index(cur))
        u0 = _lr_load(bufs.index(cur + 1))
        d = _lr_load(bufs.index(cur + 2))
        g = gl.minimum(gl.maximum(g0, GLO), GHI)
        u = gl.minimum(gl.maximum(u0, -UCL), UCL)
        sg = _sig(ALPHA * g)
        silu = g * sg
        up = u + OFF
        gl.store(GW + r.to(gl.int64) * nbf + tn, gl.sum(d * silu * up, axis=1))
        dw = d * w[:, None]
        d_up = gl.where((u0 >= -UCL) & (u0 <= UCL), dw * silu, 0.0)
        d_gate = gl.where((g0 >= GLO) & (g0 <= GHI), dw * up * (sg + ALPHA * g * sg * (1.0 - sg)), 0.0)
        gl.barrier()
        bufs.index(cur).store(d_gate.to(gl.bfloat16))
        bufs.index(cur + 1).store(d_up.to(gl.bfloat16))
        gl.barrier()
        _mx4_tile(bufs.index(cur), tm, tn, QR, ER, QT, ET, M, 2 * F, M2, F, True, True, False, True, False, HWCVT,
                  STV)
        _mx4_tile(bufs.index(cur + 1), tm, tn + nbf, QR, ER, QT, ET, M, 2 * F, M2, F, True, True, False, True,
                  False, HWCVT, STV)
        gl.barrier()
    tdm.async_wait(0)


@gluon.jit
def _moe_swiglu_mx4_bwd_h_kernel(G, H, W, GW, QR, ER, QT, ET, M, F, M2, stride_g, stride_h, ALPHA: gl.constexpr,
                                 OFF: gl.constexpr, GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr,
                                 NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr,
                                 NPART: gl.constexpr = 2, DGL: gl.constexpr = False):
    """_moe_swiglu_mx4_bwd_kernel with the elementwise part done in NPART column parts of the tile (a lane holds
    64 / NPART values per operand instead of 64: fewer registers). DGL: d act is read with global loads (2 LDS tiles
    per stage instead of 3 -> more programs per CU)."""
    NB: gl.constexpr = 2 if DGL else 3
    PW: gl.constexpr = 128 // NPART
    if NPART == 2:
        LH: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]],
            lane_bases=[[0, 32], [1, 0], [2, 0], [4, 0], [8, 0]],
            warp_bases=[[16, 0], [32, 0], [64, 0]],
            block_bases=[],
            shape=[128, 64],
        )
    else:
        gl.static_assert(NPART == 4)
        LH: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8]],
            lane_bases=[[0, 16], [1, 0], [2, 0], [4, 0], [8, 0]],
            warp_bases=[[16, 0], [32, 0], [64, 0]],
            block_bases=[],
            shape=[128, 32],
        )
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NB * NS, 128, 128], SH)
    hd = tdm.make_tensor_descriptor(base=H, shape=(M, 2 * F), strides=(stride_h, 1), block_shape=(128, 128),
                                    layout=SH)
    gd = tdm.make_tensor_descriptor(base=G, shape=(M, F), strides=(stride_g, 1), block_shape=(128, 128), layout=SH)
    pid = gl.program_id(0)
    nbm = M // 128
    nbf = F // 128
    ntiles = nbm * nbf
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        t = gl.minimum(pid + s * NPROG, ntiles - 1)
        tdm.async_load(hd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(3 * s))
        tdm.async_load(hd, [(t % nbm) * 128, F + (t // nbm) * 128], bufs.index(3 * s + 1))
        tdm.async_load(gd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(3 * s + 2))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        tn = t // nbm
        r = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LH))
        w = gl.load(W + r)
        if NS == 1:
            cur = 0
            tdm.async_load(hd, [tm * 128, tn * 128], bufs.index(0))
            tdm.async_load(hd, [tm * 128, F + tn * 128], bufs.index(1))
            if not DGL:
                tdm.async_load(gd, [tm * 128, tn * 128], bufs.index(2))
            tdm.async_wait(0)
            gl.barrier()
        else:
            tn_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait(3 * (NS - 2))
            gl.barrier()
            sl = ((it + NS - 1) % NS) * 3
            tdm.async_load(hd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl))
            tdm.async_load(hd, [(tn_ % nbm) * 128, F + (tn_ // nbm) * 128], bufs.index(sl + 1))
            tdm.async_load(gd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl + 2))
            cur = (it % NS) * 3
        gws = gl.zeros([128], gl.float32, layout=gl.SliceLayout(1, LH))
        for hh in gl.static_range(NPART):
            gb = bufs.index(cur).slice(hh * PW, PW, 1)
            ub = bufs.index(cur + 1).slice(hh * PW, PW, 1)
            g0 = gb.load(LH).to(gl.float32)
            u0 = ub.load(LH).to(gl.float32)
            if DGL:
                cc = tn * 128 + hh * PW + gl.arange(0, PW, layout=gl.SliceLayout(0, LH))
                d = gl.load(G + r.to(gl.int64)[:, None] * stride_g + cc[None, :]).to(gl.float32)
            else:
                d = bufs.index(cur + 2).slice(hh * PW, PW, 1).load(LH).to(gl.float32)
            g = gl.minimum(gl.maximum(g0, GLO), GHI)
            u = gl.minimum(gl.maximum(u0, -UCL), UCL)
            sg = _sig(ALPHA * g)
            silu = g * sg
            up = u + OFF
            gws = gws + gl.sum(d * silu * up, axis=1)
            dw = d * w[:, None]
            d_up = gl.where((u0 >= -UCL) & (u0 <= UCL), dw * silu, 0.0)
            d_gate = gl.where((g0 >= GLO) & (g0 <= GHI), dw * up * (sg + ALPHA * g * sg * (1.0 - sg)), 0.0)
            gl.barrier()
            gb.store(d_gate.to(gl.bfloat16))
            ub.store(d_up.to(gl.bfloat16))
        gl.store(GW + r.to(gl.int64) * nbf + tn, gws)
        gl.barrier()
        _mx4_tile(bufs.index(cur), tm, tn, QR, ER, QT, ET, M, 2 * F, M2, F, True, True, False, True, False, HWCVT,
                  STV)
        _mx4_tile(bufs.index(cur + 1), tm, tn + nbf, QR, ER, QT, ET, M, 2 * F, M2, F, True, True, False, True,
                  False, HWCVT, STV)
        gl.barrier()
    tdm.async_wait(0)


def _out(R, K, dev):
    return (torch.empty((R, K // 2), dtype=torch.uint8, device=dev),
            torch.empty((R // 128, K // 32 * 128), dtype=torch.uint8, device=dev))


# PRIMUS_OSS_MOE_MX4_SWF_H=1: half-tile activation variant (_moe_swiglu_mx4_fwd_h_kernel); its programs per CU / ring
# depth / waves-per-EU hint: PRIMUS_OSS_MOE_MX4_SWF_{WPC,NS,WPE}
_FWD_H = __import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWF_H", "0") == "1"
_FWD_WPC = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWF_WPC", "4"))
_FWD_NS = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWF_NS", "1"))
_FWD_WPE = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWF_WPE", "0"))


def moe_swiglu_mxfp4_fwd(l1, w, act, wpc=None, ns=None, half=None, wpe=None):
    """l1 bf16 [P, 2I], w fp32 [P] -> (qr [P, I/2], er, qt [I, P/2], et) of the weighted activation (wgrad RHT)."""
    P, I2 = l1.shape
    I = I2 // 2
    assert P % 128 == 0 and I % 128 == 0 and l1.stride(1) == 1 and w.dtype == torch.float32
    dev = l1.device
    qr, er = _out(P, I, dev)
    qt, et = _out(I, P, dev)
    ntiles = (P // 128) * (I // 128)
    half = _FWD_H if half is None else half
    if half:
        wpc = _FWD_WPC if wpc is None else wpc
        ns = _FWD_NS if ns is None else ns
        wpe = _FWD_WPE if wpe is None else wpe
        nprog = min(ntiles, _ncu(dev) * wpc)
        _moe_swiglu_mx4_fwd_h_kernel[(nprog,)](l1, w, qr, er, qt, et, P, I, P // 2, I // 2, l1.stride(0),
                                               NPROG=nprog, NS=ns, HWCVT=_HWCVT, STV=_STV, num_warps=8, **act,
                                               **({"waves_per_eu": wpe} if wpe else {}))
        return qr, er, qt, et
    wpc = 2 if wpc is None else wpc
    ns = 2 if ns is None else ns
    nprog = min(ntiles, _ncu(dev) * wpc)
    _moe_swiglu_mx4_fwd_kernel[(nprog,)](l1, w, qr, er, qt, et, P, I, P // 2, I // 2, l1.stride(0), NPROG=nprog,
                                         NS=ns, HWCVT=_HWCVT, STV=_STV, num_warps=8, **act)
    return qr, er, qt, et


# PRIMUS_OSS_MOE_MX4_SWB_H=1: half-tile elementwise variant (_moe_swiglu_mx4_bwd_h_kernel, ~300 VGPRs instead of 512)
_BWD_H = __import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWB_H", "0") == "1"
# (H defaults, measured at P = 98304, I = 3072: 431 -> 283 us: 4 column parts, d act by global loads, no ring,
# 3 programs per CU at <= 170 VGPRs)
_BWD_NS = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWB_NS", "1" if _BWD_H else "2"))
_BWD_WPC = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWB_WPC", "3" if _BWD_H else "1"))


_BWD_WPE = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWB_WPE", "6" if _BWD_H else "0"))


_BWD_NPART = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWB_NPART", "4"))


_BWD_DGL = __import__("os").environ.get("PRIMUS_OSS_MOE_MX4_SWB_DGL", "1") == "1"


def moe_swiglu_mxfp4_bwd(dact, l1, w, act, wpc=None, ns=None, half=None, wpe=None, npart=None, dgl=None):
    """dact bf16 [P, I], l1 bf16 [P, 2I], w fp32 [P] -> (qr [P, I], er, qt [2I, P/2], et) of d l1, GW [P, I/128]."""
    P, I2 = l1.shape
    I = I2 // 2
    assert dact.shape == (P, I) and dact.stride(1) == 1 and P % 128 == 0 and I % 128 == 0
    dev = l1.device
    qr, er = _out(P, 2 * I, dev)
    qt, et = _out(2 * I, P, dev)
    gw = torch.empty((P, I // 128), dtype=torch.float32, device=dev)
    wpc = _BWD_WPC if wpc is None else wpc
    ns = _BWD_NS if ns is None else ns
    ntiles = (P // 128) * (I // 128)
    nprog = min(ntiles, _ncu(dev) * wpc)
    half = _BWD_H if half is None else half
    kern = _moe_swiglu_mx4_bwd_h_kernel if half else _moe_swiglu_mx4_bwd_kernel
    if half:
        act = dict(act, NPART=_BWD_NPART if npart is None else npart, DGL=_BWD_DGL if dgl is None else dgl)
    kern[(nprog,)](dact, l1, w, gw, qr, er, qt, et, P, I, P // 2, dact.stride(0), l1.stride(0),
                   NPROG=nprog, NS=ns, HWCVT=_HWCVT, STV=_STV, num_warps=8, **act,
                   **({"waves_per_eu": wpe} if (wpe := (_BWD_WPE if wpe is None else wpe)) else {}))
    return qr, er, qt, et, gw
