###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SwiGLU fused with the MXFP4 dual quant (gfx1250 Gluon), for the dense MXFP4 MLP (pytorch/ops/gemm_mxfp4_gfx1250).

  fwd: h [M, 2F] (gate | up)          -> a = silu(gate) * up, MXFP4 row copy [M, F/2] + transposed copy [F, M/2]
  bwd: g [M, F] = dL/da, h [M, 2F]    -> d = dL/dh [M, 2F], MXFP4 row copy [M, F] + transposed copy [2F, M/2]

Same fp32 expressions as primus/backends/megatron/core/fusions/swiglu_triton.py (sigmoid via the hardware
reciprocal), rounded to bf16 before the quant, so the outputs equal swiglu_{fwd,bwd} + mxfp4_quant_dual without the
bf16 intermediate in HBM. Each 128x128 tile is computed in registers, staged in LDS and quantized by the dual quant's
tile code (quant_mxfp4_dual_gluon._mx4_tile): row pass + transposed pass (optional 16-point Hadamard).
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon.quantization.quant_mxfp4_dual_gluon import _HWCVT, _STV, _mx4_tile
from primus_turbo.gluon.quantization.quantization_fp8blk_dual_kernel import _ncu


@gluon.jit
def _sig(x):
    e = gl.exp2(x * -1.4426950408889634)
    return gl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [1.0 + e], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _lr_load(buf):
    LR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    return buf.load(LR).to(gl.float32)


@gluon.jit
def _swiglu_mx4_fwd_kernel(H, QR, ER, QT, ET, M, F, M2, F2, stride_h, COL_RHT: gl.constexpr, NPROG: gl.constexpr,
                           NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    """TDM ring of (gate, up) tile pairs; a is written over the gate slot and quantized from there."""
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
        tn_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
        tdm.async_wait(2 * (NS - 2))
        gl.barrier()
        sl = ((it + NS - 1) % NS) * 2
        tdm.async_load(hd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl))
        tdm.async_load(hd, [(tn_ % nbm) * 128, F + (tn_ // nbm) * 128], bufs.index(sl + 1))
        cur = (it % NS) * 2
        a = _lr_load(bufs.index(cur))
        b = _lr_load(bufs.index(cur + 1))
        o = ((a * _sig(a)) * b).to(gl.bfloat16)
        gl.barrier()
        bufs.index(cur).store(o)
        gl.barrier()
        _mx4_tile(bufs.index(cur), t % nbm, t // nbm, QR, ER, QT, ET, M, F, M2, F2, True, True, False, COL_RHT,
                  False, HWCVT, STV)
        gl.barrier()
    tdm.async_wait(0)


@gluon.jit
def _swiglu_mx4_bwd_kernel(G, H, QR, ER, QT, ET, M, F, M2, stride_g, stride_h, COL_RHT: gl.constexpr,
                           NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr,
                           GDIRECT: gl.constexpr):
    """TDM ring of (gate, up[, grad]) tiles; d1 / d2 are written over the gate / up slots. GDIRECT: the grad tile is
    read straight from HBM into registers (2 LDS tiles per ring slot instead of 3 -> twice the programs per CU)."""
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    LR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    PER: gl.constexpr = 2 if GDIRECT else 3
    bufs = gl.allocate_shared_memory(gl.bfloat16, [PER * NS, 128, 128], SH)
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
        tdm.async_load(hd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(PER * s))
        tdm.async_load(hd, [(t % nbm) * 128, F + (t // nbm) * 128], bufs.index(PER * s + 1))
        if not GDIRECT:
            tdm.async_load(gd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(3 * s + 2))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        tn = t // nbm
        if GDIRECT:
            r = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LR))
            c = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LR))
            g = gl.load(G + r[:, None].to(gl.int64) * stride_g + c[None, :]).to(gl.float32)
        tn_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
        tdm.async_wait(PER * (NS - 2))
        gl.barrier()
        sl = ((it + NS - 1) % NS) * PER
        tdm.async_load(hd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl))
        tdm.async_load(hd, [(tn_ % nbm) * 128, F + (tn_ // nbm) * 128], bufs.index(sl + 1))
        if not GDIRECT:
            tdm.async_load(gd, [(tn_ % nbm) * 128, (tn_ // nbm) * 128], bufs.index(sl + 2))
        cur = (it % NS) * PER
        a = _lr_load(bufs.index(cur))
        b = _lr_load(bufs.index(cur + 1))
        if not GDIRECT:
            g = _lr_load(bufs.index(cur + 2))
        s_ = _sig(a)
        d1 = g * s_ * (1.0 + a * (1.0 - s_)) * b
        d2 = g * (a * s_)
        gl.barrier()
        bufs.index(cur).store(d1.to(gl.bfloat16))
        bufs.index(cur + 1).store(d2.to(gl.bfloat16))
        gl.barrier()
        # d = [d1 | d2] has width 2F: row copy stride F bytes, gate tile at column block tn, up tile at tn + F/128
        _mx4_tile(bufs.index(cur), tm, tn, QR, ER, QT, ET, M, 2 * F, M2, F, True, True, False, COL_RHT,
                  False, HWCVT, STV)
        _mx4_tile(bufs.index(cur + 1), tm, tn + nbf, QR, ER, QT, ET, M, 2 * F, M2, F, True, True, False,
                  COL_RHT, False, HWCVT, STV)
        gl.barrier()
    tdm.async_wait(0)


_WPC_F = int(os.environ.get("PRIMUS_TURBO_MXFP4_SWIGLU_WPC", "2"))
_NS_F = int(os.environ.get("PRIMUS_TURBO_MXFP4_SWIGLU_NS", "2"))
_GDIRECT = int(os.environ.get("PRIMUS_TURBO_MXFP4_SWIGLU_GDIRECT", "0"))
_WPC_B = int(os.environ.get("PRIMUS_TURBO_MXFP4_SWIGLU_WPC_BWD", "2"))


def _out(R, K, dev):
    return (torch.empty((R, K // 2), dtype=torch.uint8, device=dev),
            torch.empty((R // 128, K // 32 * 128), dtype=torch.uint8, device=dev))


def swiglu_mxfp4_fwd(h, col_rht=True, wpc=None, ns=None):
    """h bf16 [M, 2F] -> (qr [M, F/2], er, qt [F, M/2], et) of a = silu(h[:, :F]) * h[:, F:]."""
    assert h.dim() == 2 and h.dtype == torch.bfloat16 and h.stride(1) == 1 and h.data_ptr() % 16 == 0
    M, F2x = h.shape
    F = F2x // 2
    assert M % 128 == 0 and F % 128 == 0, (M, F)
    dev = h.device
    qr, er = _out(M, F, dev)
    qt, et = _out(F, M, dev)
    ntiles = (M // 128) * (F // 128)
    nprog = min(ntiles, _ncu(dev) * (wpc or _WPC_F))
    _swiglu_mx4_fwd_kernel[(nprog,)](h, qr, er, qt, et, M, F, M // 2, F // 2, h.stride(0), COL_RHT=bool(col_rht),
                                     NPROG=nprog, NS=ns or _NS_F, HWCVT=_HWCVT, STV=_STV, num_warps=8)
    return qr, er, qt, et


def swiglu_mxfp4_bwd(g, h, col_rht=True, wpc=None, ns=None, gdirect=None):
    """g bf16 [M, F] (grad of a), h bf16 [M, 2F] -> (qr [M, F], er, qt [2F, M/2], et) of d = dL/dh."""
    assert h.dim() == 2 and h.dtype == torch.bfloat16 and h.stride(1) == 1 and h.data_ptr() % 16 == 0
    g = g.reshape(-1, g.shape[-1])
    assert g.dtype == torch.bfloat16 and g.stride(1) == 1 and (g.stride(0) * 2) % 16 == 0 and g.data_ptr() % 16 == 0
    M, F2x = h.shape
    F = F2x // 2
    assert g.shape == (M, F) and M % 128 == 0 and F % 128 == 0, (g.shape, h.shape)
    dev = h.device
    qr, er = _out(M, 2 * F, dev)
    qt, et = _out(2 * F, M, dev)
    ntiles = (M // 128) * (F // 128)
    gdirect = _GDIRECT if gdirect is None else int(gdirect)
    nprog = min(ntiles, _ncu(dev) * (wpc or (_WPC_B if gdirect else 1)))
    _swiglu_mx4_bwd_kernel[(nprog,)](g, h, qr, er, qt, et, M, F, M // 2, g.stride(0), h.stride(0),
                                     COL_RHT=bool(col_rht), NPROG=nprog, NS=ns or _NS_F, HWCVT=_HWCVT, STV=_STV,
                                     GDIRECT=bool(gdirect), num_warps=8)
    return qr, er, qt, et
