###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Two MXFP6 / MXFP4 dual packs in one launch: ``quantize_mxfp6_dual(x)`` and ``quantize_mxfp6_fused_dual(y, bias, BIAS_GELU)``.

A Flux single block hands the packers two bf16 activations of the same ``[M, .]`` rows: the attention output ``x [M, W0]``
(packed as it is) and the MLP's pre-activation ``y [M, W1]`` (packed after ``gelu_tanh(y + bias)``). This kernel packs
both, row and column direction, in one launch with one grid, the way the Flux packers
(``mxfp4_quant_kernel_flux._a6w4_dual_legs_merged_kernel``) pack two legs: the tile staging, the block order and the
GELU leg are theirs; the arithmetic and the layouts are those of the MXFP6 packer of
``csrc/kernels/quantization/quantization_mxfp6_gfx950.cu``, operation for operation:

* the row direction (contracting the leg's width ``W``) is MXFP6 E2M3 in the tilescale layout of a GEMM's A operand
  (``"ts_a"``): 32-point Hadamard (``h = 1, 2, 4, 8, 16`` butterfly, then one multiply by fp32 ``1/sqrt(32)``), E8M0
  scale ``floor(log2(amax)) - 2``, the gfx950 scaled convert, and AITER's overflow-safe redo of a group whose rotated
  amax is not below 2^120;
* the column direction (contracting the M rows) is MXFP4 E2M1 in the tilescale layout of a GEMM's B operand with the
  scale interleave of ``tilescale.ts_b_ilv(M)`` (``"fp4_b"``): the 1/sqrt(32) folded into the butterfly's first stage as
  fused multiply-adds, the rotated values rounded to bf16, an RCEIL E8M0 scale, round to nearest;
* the GELU leg applies the packer's ``BIAS_GELU`` prologue: ``x = bf16(y + bias)``, then ``gelu_tanh(x)`` as
  ``x / (1 + exp2(-2 log2(e) u))`` (one hardware ``v_exp_f32`` and ``v_rcp_f32``, zero below u = -9.02), rounded to bf16
  before the pack.

So the eight outputs are those of the two kernels they replace, byte for byte except the row-pack code bytes of a group
that holds several infinities: the NaN the butterfly makes of two infinities has a sign that depends on the instruction
that adds them, so such a group can pack to other code bytes (the scales and the column pack are equal). The pair of
launches reads each input once and writes blobs of the same layouts. The kernel is shape-specialised (the compiled
kernel bakes M, both widths and both input row strides in) and refuses what it does not take: M and both widths
multiples of 256, M / 256 even and at least 4, outputs below 2 GiB, input rows 16-byte aligned.

``joined=True`` writes the two legs as the two K segments of ONE operand instead of two: the row pack of the
``[M, W0 + W1]`` matrix ``[x | gelu_tanh(y + bias)]`` in the tilescale A layout (contracting ``W0 + W1``) and its column
pack in the ``"fp4_b"`` layout (rows ``W0 + W1``, contracting M), four blobs, those of
``quantize_mxfp6_dual([x | gelu_tanh(y + bias)], "ts_a", "fp4_b")``, byte for byte except the row-pack code bytes of a
group that holds several infinities (as above). Each 32-wide group of the row direction and each
column of the column direction is packed from its own values only, so a leg's arithmetic is the one above; only the
addresses change: the row groups of the second leg are group ``W0 / 32 + g`` of the joined operand, its columns are
columns ``W0 + c``, and the tilescale address functions take the joined contraction extent. One GEMM over K = W0 + W1 then
reads the operand where two K-segment GEMMs and a sum read two.
"""

import functools
import struct
from typing import Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, math, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from primus_turbo.flydsl.quantization.mxfp4_quant_kernel_flux import (
    BLK,
    _bf16_pair_to_f32,
    _cvt_microblock_to_fp6,
    _imax,
    _lds_load1,
    _lds_load_vec4,
    _lds_store_vec4,
    _pick_block_order,
    _srd_at,
    _static_layout,
    _store_words_vec4,
)
from primus_turbo.flydsl.utils import buffer_ops

__all__ = ["quant_mxfp6_pair_dual", "pair_dual_supported"]

# Tile: 64 rows x 256 columns staged in LDS as 64 x 128 i32 words, 256 threads.
_TR = 64
_TC = 256
_TCW = _TC // 2
_NW = _TR * _TCW
_NLOAD = _NW // (BLK * 4)  # vec4 loads per thread
_RMBC = _TC // 32  # row micro-blocks per staged row
_RROWTASK = (_TR * _RMBC) // BLK  # row micro-blocks per thread
_RMB = _TR // 32  # column micro-blocks per tile column

_TILE = 256  # the tilescale row tile and K quantum
_MAX_BYTES = 1 << 31


def _f32(value: float) -> float:
    """``value`` rounded to f32, as a Python float the DSL takes as an f32 constant."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


# The constants of the HIP packer.
_NORM = _f32(1.0 / 32.0**0.5)  # kHadamard32Norm
_GUARD_AMAX = _f32(
    2.0**120
)  # a plain-path rotated amax below this proves no overflow-safe redo (kPlainPathAmaxLimit)
_SAFE_THRESHOLD = _f32(2.0**123)  # kHadamardSafetyThreshold
_SAFE_SHIFT = 3
_SAFE_PRESCALE = _f32(1.0 / (32 << _SAFE_SHIFT))
_SAFE_POST_NORM = _f32(_NORM * 32.0)
_INV_MAX_FP4 = _f32(1.0 / 6.0)  # kFp4InvMaxPos
_GELU_BETA = _f32(0.7978845608028654)
_GELU_KAPPA = _f32(0.044715)
_GELU_NEG_TWO_LOG2E = _f32(-2.0 * _f32(1.4426950408889634))
_GELU_SATURATE = _f32(-9.02)


# --------------------------------------------------------------------------------------------------------------------
# Tilescale addresses (primus_turbo/pytorch/core/tilescale.py: ts_scale_byte), on Python ints or DSL i32 values
# --------------------------------------------------------------------------------------------------------------------
def ts_scale_byte_a(row, kblk, k: int):
    """Byte of (``row``, 32-wide block ``kblk``) in the scale slab of a role-A operand contracting ``k`` (interleave
    0). ``k`` is a Python int; ``row`` / ``kblk`` are ints or DSL i32 values."""
    kk = k // 256
    ku_shift = 1 if kk % 2 == 0 else 0
    nw_shift = ku_shift + 1
    kdw = kblk >> 2
    g = kblk & 3
    kh = kdw >> nw_shift
    rem = kdw & ((1 << nw_shift) - 1)
    u = rem >> 1
    lo = rem & 1
    grp = row >> 6
    loc = row & 63
    wi = grp >> 1
    r_region = grp & 1
    last = r_region * 2 + lo
    r = loc & 15
    t = loc >> 4
    base = ((wi * kk + (kh << ku_shift)) * 64 + r) * 4
    return (base + u * 256 + g * 64 + last) * 4 + t


def ts_scale_byte_b4(row, kblk, k: int):
    """:func:`ts_scale_byte_a` for role B at scale interleave 4 (``tilescale.ts_b_ilv``)."""
    kk = k // 256
    ku_shift = 1 if kk % 2 == 0 else 0
    nw_shift = ku_shift + 1
    kdw = kblk >> 2
    g = kblk & 3
    kh = kdw >> nw_shift
    rem = kdw & ((1 << nw_shift) - 1)
    u = rem >> 1
    lo = rem & 1
    grp = row >> 6
    loc = row & 63
    wi = (grp >> 2) * 2 + (grp & 1)
    r_region = (grp & 3) >> 1
    last = r_region * 2 + lo
    r = loc >> 2
    t = loc & 3
    base = ((wi * kk + (kh << ku_shift)) * 64 + r) * 4
    return (base + u * 256 + g * 64 + last) * 4 + t


def ts_row_code_words(out_row, group, k: int, rows_padded: int):
    """Word (i32) offsets of the two code pieces of 32-wide group ``group`` of row ``out_row`` of an MXFP6 tilescale
    operand contracting ``k`` (rows padded to ``rows_padded``): ``(c0, c1)``, the C0 piece (4 words) and the C1 piece
    (2 words). Python ints or DSL i32 values."""
    k128 = k // 128
    step = group >> 2
    kg = group & 3
    c0 = ((out_row >> 4) * k128 + step) * 256 + (out_row & 15) * 16 + kg * 4
    c1 = (rows_padded * (k // 2)) // 4 + ((out_row >> 5) * k128 + step) * 256 + (out_row & 31) * 8 + kg * 2
    return c0, c1


def ts_b_ilv(k: int) -> int:
    kb = -(-k // _TILE)
    return 4 if kb >= 4 and kb % 2 == 0 else 0


def pair_dual_supported(m: int, w0: int, w1: int, joined: bool = False) -> Tuple[bool, str]:
    """Whether the kernel serves ``[m, w0]`` (plain) next to ``[m, w1]`` (the GELU leg), and why not. ``joined``: the
    two legs are written as one ``[m, w0 + w1]`` operand, whose row pack must stay below 2 GiB."""
    for name, dim in (("M", m), ("first width", w0), ("second width", w1)):
        if dim <= 0 or dim % _TILE:
            return False, f"{name} must be a positive multiple of {_TILE}, got {dim}"
    for w in (w0 + w1,) if joined else (w0, w1):
        if m * w * 3 // 4 >= _MAX_BYTES:
            return False, f"the packed row operand of a [{m}, {w}] activation must stay below 2 GiB"
    if ts_b_ilv(m) != 4:
        # the column pack's scale interleave is 0 for the other M; not built here
        return (
            False,
            f"the column pack's scale interleave is built for M / {_TILE} even and at least 4, got M={m}",
        )
    return True, ""


def input_stride_error(width: int, row_stride: int, col_stride: int) -> str:
    """Why an input of ``width`` columns with these element strides cannot be read in place, or ``""``: the kernel loads
    16 bytes at a time along a row, so columns must be adjacent and every row must start on a 16-byte boundary
    (``row_stride`` a multiple of 8 elements, at least ``width``)."""
    if col_stride != 1:
        return f"columns must be adjacent (stride 1), got column stride {col_stride}"
    if row_stride < width or row_stride % 8:
        return f"the row stride must be a multiple of 8 elements and at least the width {width}, got {row_stride}"
    return ""


# --------------------------------------------------------------------------------------------------------------------
# Arithmetic of one 32-value group
# --------------------------------------------------------------------------------------------------------------------
def _f32_list(bits):
    return [Vec.from_elements([b], fx.Int32).bitcast(fx.Float32)[0] for b in bits]


def _f32_bits(v):
    return Vec.from_elements([v], fx.Float32).bitcast(fx.Int32)[0]


def _asm_add(a, b):
    """``a + b`` as the scalar ``v_add_f32``. Inline, so the compiler cannot pack the MXFP4 butterfly into
    ``v_pk_add_f32`` with negate modifiers, whose result for a NaN operand has another sign than the scalar
    instruction's, which the HIP packer's code uses: a group with NaNs would be packed in other signs."""
    return fx.Float32(
        _llvm.inline_asm(T.f32, [_raw(a), _raw(b)], "v_add_f32 $0, $1, $2", "=v,v,v", has_side_effects=False)
    )


def _asm_sub(a, b):
    """``a - b`` as the scalar ``v_sub_f32`` (see ``_asm_add``)."""
    return fx.Float32(
        _llvm.inline_asm(T.f32, [_raw(a), _raw(b)], "v_sub_f32 $0, $1, $2", "=v,v,v", has_side_effects=False)
    )


def _butterfly32(v):
    """The unnormalised +-1 butterfly over 32 values, h = 1, 2, 4, 8, 16, in place on a list (the HIP packer's order)."""
    for stage in range_constexpr(5):
        h = 1 << stage
        for pair in range_constexpr(16):
            i0 = (pair // h) * (2 * h) + pair % h
            i1 = i0 + h
            x0 = v[i0]
            x1 = v[i1]
            v[i0] = x0 + x1
            v[i1] = x0 - x1
    return v


def _absmax_nan_propagating(v):
    cur = math.absf(v[0])
    for i in range_constexpr(1, 32):
        cur = cur.maximumf(math.absf(v[i]))
    return cur


def _absmax_drop_nan(v, start):
    """``fmaxf`` chain over ``|v|`` from ``start``: a NaN operand never wins."""
    cur = start
    for i in range_constexpr(32):
        cur = fx.Float32(arith.maxnumf(_raw(cur), _raw(math.absf(v[i]))))
    return cur


def _fp6_scale_byte(amax_bits):
    """E8M0 byte of a group of the MXFP6 packer from the bits of its rotated amax (not NaN, not infinite):
    ``floor(log2(amax)) - 2 + 127`` clamped to a byte, 127 (2^0) for an all-zero group."""
    e = (amax_bits >> 23) & 0xFF
    byte = _imax(e - 2, fx.Int32(0))
    return arith.select(amax_bits == 0, fx.Int32(127), byte)


def _i8(value):
    """The low byte of an i32 value (a DSL value or a raw one) as an i8, for a scale store."""
    return arith.trunci(T.i8, _raw(value & 0xFF))


def _scale_f32(byte):
    """The f32 the convert divides by for E8M0 byte ``byte``: 2^(byte - 127); byte 0 is the subnormal 2^-127."""
    bits = arith.select(byte == 0, fx.Int32(0x00400000), byte << 23)
    return arith.bitcast(T.f32, bits)


def _fp6_group(rbits):
    """A group of 32 bf16-widened f32 bit patterns -> (6 fp6 words, scale byte, rotated amax) of the packer's plain
    path (``mxfp6_emit_group``)."""
    v = _butterfly32(_f32_list(rbits))
    v = [x * _NORM for x in v]
    amax = _absmax_nan_propagating(v)
    amax_bits = _f32_bits(amax)
    byte = _fp6_scale_byte(amax_bits)
    words = _cvt_microblock_to_fp6(v, _scale_f32(byte))
    zero = amax_bits == 0
    words = [arith.select(zero, fx.Int32(0), w) for w in words]
    return words, byte, amax


def _fp6_group_checked(rbits):
    """``mxfp6_emit_group_checked``: the group on the overflow-safe path when an input is at or above 2^123 (also the
    path of a group with a NaN or an infinity), else the plain one through the same operations. -> (words, byte)."""
    vf = _f32_list(rbits)
    in_amax = _absmax_drop_nan(vf, fx.Float32(0.0))
    safe = in_amax >= fx.Float32(_SAFE_THRESHOLD)
    prescale = arith.select(safe, fx.Float32(_SAFE_PRESCALE), fx.Float32(1.0))
    shift = arith.select(safe, fx.Int32(_SAFE_SHIFT), fx.Int32(0))
    norm = arith.select(safe, fx.Float32(_SAFE_POST_NORM), fx.Float32(_NORM))
    v = [x * prescale for x in vf]
    v = _butterfly32(v)
    v = [x * norm for x in v]
    amax = _absmax_drop_nan(v, fx.Float32(0.0))
    bits = _f32_bits(amax)
    e = (bits >> 23) & 0xFF
    work = arith.select(e == 0, fx.Int32(-127), arith.select(e == 0xFF, fx.Int32(127), e - 129))
    work = _imax(work, fx.Int32(-127))
    work = arith.select(work < 127, work, fx.Int32(127))
    scale = work + shift
    scale = _imax(scale, fx.Int32(-127))
    scale = arith.select(scale < 127, scale, fx.Int32(127))
    scale = arith.select(bits == 0, fx.Int32(0), scale)
    scale_exp = (scale + 127) & 0xFF
    conv_exp = (scale - shift + 127) & 0xFF
    words = _cvt_microblock_to_fp6(v, _scale_f32(conv_exp))
    zero = bits == 0
    words = [arith.select(zero, fx.Int32(0), w) for w in words]
    return words, scale_exp


def _fp4_group(cbits):
    """A group of 32 column values (f32 bit patterns of bf16) -> (4 fp4 words, E8M0 byte): ``mxfp4_emit_group``."""
    v = _f32_list(cbits)
    # the normalised H32 in the MXFP4 order: the first stage's adds take the 1/sqrt(32) as fused multiply-adds
    for i in range_constexpr(0, 32, 2):
        a = v[i]
        b = v[i + 1] * _NORM
        v[i] = math.fma(a, fx.Float32(_NORM), b)
        v[i + 1] = math.fma(a, fx.Float32(_NORM), -b)
    for stage in range_constexpr(1, 5):
        h = 1 << stage
        for pair in range_constexpr(16):
            i0 = (pair // h) * (2 * h) + pair % h
            i1 = i0 + h
            x0 = v[i0]
            x1 = v[i1]
            v[i0] = _asm_add(x0, x1)
            v[i1] = _asm_sub(x0, x1)
    # the group as bf16 pairs; the amax is taken from the rounded values, floored at 1e-10
    pairs = [fx.Int32(rocdl.cvt_pk_bf16_f32(_raw(v[2 * i]), _raw(v[2 * i + 1]))) for i in range_constexpr(16)]
    amax = fx.Float32(1.0e-10)
    for i in range_constexpr(16):
        w = pairs[i]
        lo = Vec.from_elements([w << 16], fx.Int32).bitcast(fx.Float32)[0]
        hi = Vec.from_elements([w & fx.Int32(-65536)], fx.Int32).bitcast(fx.Float32)[0]
        amax = fx.Float32(arith.maxnumf(_raw(amax), _raw(math.absf(lo))))
        amax = fx.Float32(arith.maxnumf(_raw(amax), _raw(math.absf(hi))))
    scaled = _f32_bits(amax * _INV_MAX_FP4)
    exponent = (scaled >> 23) & 0xFF
    bump = arith.select(
        exponent < 0xFF, arith.select((scaled & 0x7FFFFF) != 0, fx.Int32(1), fx.Int32(0)), fx.Int32(0)
    )
    scale_exp = exponent + bump
    conv = arith.bitcast(T.f32, arith.select(scale_exp == 0, fx.Int32(0x00400000), scale_exp << 23))
    words = []
    for w in range_constexpr(4):
        acc = fx.Int32(0)
        for k in range_constexpr(4):
            pk = Vec.from_elements([pairs[4 * w + k]], fx.Int32).bitcast(fx.BFloat16)
            acc = fx.Int32(rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, _raw(acc), _raw(pk), _raw(conv), k))
        words.append(acc)
    return words, scale_exp


def _gelu_tanh_hip(x):
    """The packer's ``gelu_tanh(x)`` for an f32 ``x``: ``x / (1 + exp2(inner * -2 log2(e)))``, 0 below the saturation."""
    inner = math.fma(fx.Float32(_GELU_KAPPA), (x * x) * x, x) * _GELU_BETA
    e = fx.Float32(rocdl.exp2(T.f32, _raw(inner * _GELU_NEG_TWO_LOG2E)))
    g = x * fx.Float32(rocdl.rcp(T.f32, _raw(e + 1.0)))
    return arith.select(inner < fx.Float32(_GELU_SATURATE), fx.Float32(0.0), g)


# --------------------------------------------------------------------------------------------------------------------
# The kernel
# --------------------------------------------------------------------------------------------------------------------
def _build_launch(m: int, w0: int, w1: int, order0, order1, has_bias: bool, joined: bool, sx: int, sy: int):
    """The ``@flyc.jit`` launcher for ``[m, w0]`` (row stride ``sx`` elements) next to ``gelu([m, w1] + bias)`` (row
    stride ``sy``); ``order*`` are ``(col_locality, xcd_remap)`` per leg. ``joined``: the second leg's outputs are the
    first leg's (the caller passes the same four blobs twice) and it writes at K offset ``w0`` of an operand
    contracting ``w0 + w1``."""
    nblk0 = (m // _TR) * (w0 // _TC)
    nblk1 = (m // _TR) * (w1 // _TC)
    grid = nblk0 + nblk1
    ktot = w0 + w1  # the contraction extent of a joined operand

    @fx.struct
    class _Tile:
        buf: fx.Array[fx.Int32, _NW, 16]

    @flyc.kernel(known_block_size=[BLK, 1, 1])
    def _pair_kernel(
        X0: fx.Tensor,  # [m, w0] bf16
        X1: fx.Tensor,  # [m, w1] bf16, before the bias and the GELU
        BIAS: fx.Tensor,  # [w1] bf16 (unread without has_bias)
        ROW0: fx.Tensor,  # leg 0's MXFP6 codes (ts_a, contracting w0), bytes
        RSC0: fx.Tensor,  # their scale slab
        COL0: fx.Tensor,  # leg 0's MXFP4 codes (fp4_b, rows w0, contracting m), bytes
        CSC0: fx.Tensor,  # their scale slab (role B, interleave 4)
        ROW1: fx.Tensor,
        RSC1: fx.Tensor,
        COL1: fx.Tensor,
        CSC1: fx.Tensor,
    ):
        lds = fx.SharedAllocator().allocate(_Tile).peek()
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        def body(X, xstride, bid_leg, width, koff, ktot_leg, gelu, order, ROW, RSC, COL, CSC):
            # ``koff``: this leg's K offset in the operand it writes, ``ktot_leg`` that operand's contraction extent
            # (the leg's own width unless joined)
            col_locality, xcd_remap = order
            ncblk = width // _TC
            nrblk = m // _TR
            if const_expr(xcd_remap):
                _per = nrblk * ncblk // 8
                bid_leg = (bid_leg % 8) * _per + (bid_leg // 8)
            if const_expr(col_locality):
                cblk = bid_leg // nrblk
                rblk = bid_leg % nrblk
            else:
                rblk = bid_leg // ncblk
                cblk = bid_leg % ncblk
            r0 = rblk * _TR
            c0w = cblk * _TCW  # i32-word base along the leg's columns

            orsrc = _srd_at(ROW, arith.index(0), 1, fx.Int32(m * ktot_leg * 3 // 4))
            rscrsrc = _srd_at(RSC, arith.index(0), 1, fx.Int32(m * ktot_leg // 32))
            corsrc = _srd_at(COL, arith.index(0), 1, fx.Int32(ktot_leg * m // 2))
            cscrsrc = _srd_at(CSC, arith.index(0), 1, fx.Int32(ktot_leg * m // 32))
            rsrc = _srd_at(
                X,
                arith.index_cast(T.index, r0) * arith.index(xstride // 2),
                4,
                fx.Int32(((_TR - 1) * xstride + width) * 2),
            )
            if const_expr(gelu):
                if const_expr(has_bias):
                    bsrc = _srd_at(BIAS, arith.index(0), 4, fx.Int32((width >> 1) * 4))
                    bvec = buffer_ops.buffer_load(bsrc, c0w + (tid * 4) % _TCW, vec_width=4, dtype=T.i32)
            # ---- coalesced tile load (+ bias and GELU on the second leg) -> LDS ----
            for chunk in range_constexpr(_NLOAD):
                tw = chunk * (BLK * 4) + tid * 4
                tr = tw // _TCW
                wc = tw % _TCW
                vec = buffer_ops.buffer_load(rsrc, tr * (xstride // 2) + c0w + wc, vec_width=4, dtype=T.i32)
                if const_expr(gelu):
                    words = []
                    for q in range_constexpr(4):
                        v2 = _bf16_pair_to_f32(vec[q])
                        g0, g1 = fx.Float32(v2[0]), fx.Float32(v2[1])
                        if const_expr(has_bias):
                            b2 = _bf16_pair_to_f32(bvec[q])
                            s = fx.Int32(
                                rocdl.cvt_pk_bf16_f32(
                                    _raw(g0 + fx.Float32(b2[0])), _raw(g1 + fx.Float32(b2[1]))
                                )
                            )
                            sv = _bf16_pair_to_f32(s)
                            g0, g1 = fx.Float32(sv[0]), fx.Float32(sv[1])
                        words.append(
                            rocdl.cvt_pk_bf16_f32(_raw(_gelu_tanh_hip(g0)), _raw(_gelu_tanh_hip(g1)))
                        )
                    vec = Vec.from_elements(words, fx.Int32)
                _lds_store_vec4(lds.buf.ptr, tw, vec)
            fx.barrier()

            # ---- ROW phase: MXFP6, 32-element groups along the columns, contiguous in LDS ----
            for k in range_constexpr(_RROWTASK):
                task = k * BLK + tid
                r_row = task // _RMBC
                cmb = task % _RMBC
                base_w = r_row * _TCW + cmb * 16
                rbits = []
                for q in range_constexpr(4):
                    v4 = _lds_load_vec4(lds.buf.ptr, base_w + q * 4)
                    for j in range_constexpr(4):
                        word = v4[j]
                        rbits.append(word << 16)
                        rbits.append(word & 0xFFFF0000)
                words, byte, amax = _fp6_group(rbits)
                out_row = r0 + r_row
                group = cblk * _RMBC + cmb
                if const_expr(koff):
                    group = group + koff // 32  # the leg's first group in the joined operand
                c0, c1 = ts_row_code_words(out_row, group, ktot_leg, m)
                sc = ts_scale_byte_a(out_row, group, ktot_leg)
                if amax < fx.Float32(_GUARD_AMAX):
                    _store_words_vec4(orsrc, c0, words[0:4])
                    buffer_ops.buffer_store(Vec.from_elements([words[4], words[5]], fx.Int32), orsrc, c1)
                    buffer_ops.buffer_store(_i8(byte), rscrsrc, sc)
                else:
                    words2, byte2 = _fp6_group_checked(rbits)
                    _store_words_vec4(orsrc, c0, words2[0:4])
                    buffer_ops.buffer_store(Vec.from_elements([words2[4], words2[5]], fx.Int32), orsrc, c1)
                    buffer_ops.buffer_store(_i8(byte2), rscrsrc, sc)

            # ---- COL phase: MXFP4, 32-element groups down the columns, one lane per LDS word (two columns) ----
            pl_g = tid & 1
            cw = tid >> 1  # i32 word (column pair) of the tile
            row0 = pl_g * 32
            col_words = [_lds_load1(lds.buf.ptr, (row0 + row) * _TCW + cw) for row in range_constexpr(32)]
            group = rblk * _RMB + pl_g
            for half in range_constexpr(2):
                if const_expr(half == 0):
                    cbits = [w << 16 for w in col_words]
                else:
                    cbits = [w & fx.Int32(-65536) for w in col_words]
                cwords, cbyte = _fp4_group(cbits)
                out_col = cblk * _TC + cw * 2 + half
                if const_expr(koff):
                    out_col = out_col + koff  # the leg's first row in the joined column pack
                _store_words_vec4(corsrc, out_col * (m // 8) + group * 4, cwords)
                buffer_ops.buffer_store(_i8(cbyte), cscrsrc, ts_scale_byte_b4(out_col, group, m))

        if bid < nblk0:
            body(X0, sx, bid, w0, 0, ktot if joined else w0, False, order0, ROW0, RSC0, COL0, CSC0)
        else:
            body(
                X1,
                sy,
                bid - nblk0,
                w1,
                w0 if joined else 0,
                ktot if joined else w1,
                True,
                order1,
                ROW1,
                RSC1,
                COL1,
                CSC1,
            )

    @flyc.jit
    def _pair_launch(
        X0: fx.Tensor,
        X1: fx.Tensor,
        BIAS: fx.Tensor,
        ROW0: fx.Tensor,
        RSC0: fx.Tensor,
        COL0: fx.Tensor,
        CSC0: fx.Tensor,
        ROW1: fx.Tensor,
        RSC1: fx.Tensor,
        COL1: fx.Tensor,
        CSC1: fx.Tensor,
        stream: fx.Stream,
    ):
        _pair_kernel(X0, X1, BIAS, ROW0, RSC0, COL0, CSC0, ROW1, RSC1, COL1, CSC1).launch(
            grid=(grid, 1, 1), block=(BLK, 1, 1), stream=stream
        )

    return _pair_launch


@functools.lru_cache(maxsize=None)
def _compiled(m: int, w0: int, w1: int, has_bias: bool, device_index: int, joined: bool, sx: int, sy: int):
    import torch

    ok, why = pair_dual_supported(m, w0, w1, joined)
    if not ok:
        raise ValueError(why)
    for name, w, stride in (("x", w0, sx), ("y", w1, sy)):
        why = input_stride_error(w, stride, 1)
        if why:
            raise ValueError(f"{name}: {why}")
    order0 = _pick_block_order(m, w0, True, True, False, False)
    order1 = _pick_block_order(m, w1, True, True, False, False)
    raw = _build_launch(m, w0, w1, order0, order1, has_bias, joined, sx, sy)
    z = functools.partial(torch.zeros, device=torch.device("cuda", device_index), dtype=torch.uint8)
    # a joined operand is one blob set contracting w0 + w1, passed for both legs
    k0, k1 = (w0 + w1, w0 + w1) if joined else (w0, w1)
    return flyc.compile(
        raw,
        *_static_layout(
            z((m, sx * 2)),
            z((m, sy * 2)),
            z((w1 * 2,)),
            z((m * k0 * 3 // 4,)),
            z((m * k0 // 32,)),
            z((k0 * m // 2,)),
            z((k0 * m // 32,)),
            z((m * k1 * 3 // 4,)),
            z((m * k1 // 32,)),
            z((k1 * m // 2,)),
            z((k1 * m // 32,)),
        ),
        torch.cuda.current_stream(),
    )


def quant_mxfp6_pair_dual(x, y, bias, outs0, outs1=None, joined=False):
    """Pack ``x`` (plain) and ``gelu_tanh(y + bias)`` into the given uint8 blobs (module docstring).

    ``x [M, W0]`` and ``y [M, W1]`` are bf16 with adjacent columns and rows 16-byte aligned (a row stride that is a
    multiple of 8 elements; a column slice of a wider matrix is read in place), ``bias [W1]`` bf16 or ``None``.
    ``outs0`` / ``outs1`` are ``(row_codes, row_scale, col_codes, col_scale)`` uint8 blobs of ``x`` / ``y``'s packs (row
    ``"ts_a"``, column ``"fp4_b"``), sized as ``mxfp6_pack_sizes`` gives them; every byte of the eight is written.

    ``joined``: ``outs0`` is the one set of blobs of the ``[M, W0 + W1]`` operand ``[x | gelu_tanh(y + bias)]`` (sized for
    contraction ``W0 + W1``), ``outs1`` is not used; every byte of the four is written."""
    import torch

    m, w0 = x.shape
    w1 = y.shape[1]
    has_bias = bias is not None
    if joined:
        outs1 = outs0
    elif outs1 is None:
        raise ValueError("outs1 (the second activation's blobs) is required unless joined")
    fn = _compiled(m, w0, w1, has_bias, x.device.index, bool(joined), x.stride(0), y.stride(0))
    st = torch._C._cuda_getCurrentRawStream(x.device.index)
    fn(x, y, bias if has_bias else y, *outs0, *outs1, st)
