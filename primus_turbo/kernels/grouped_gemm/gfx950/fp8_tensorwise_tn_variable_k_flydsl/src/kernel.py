###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The device code of the variable-K FP8 GEMM, ``out[g] = a[rows of g].T @ b[rows of g]`` with per-tensor scales: two
kernels and their launches.

``compile_grouped_tn_wgrad_4wave``: 4 waves (occupancy 1) per tile of 256 x 256, a whole-loop body in bare assembly
over a K loop whose length is read on the GPU, deep groups cut into pieces at fixed token chunks whose partials a
second kernel (the reduce, same launch) folds back, empty groups zero-filled by that kernel. The tiles take the
groups longest first. ``compile_grouped_tn_wgrad_masked``: the fallback, 8 waves per tile and a chunked K loop.

Group ``g`` is the ``group_lens[g]`` rows from ``group_offs[g]``: every kernel reads its end as that sum, so rows
between the end of one group and the start of the next (padding) are never read.
"""

from collections import namedtuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import (
    _readfirstlane_i32,
    _readlane_i32,
    _sload_i32,
    _wave_count_le_i32,
    ceildiv,
    ceildiv_pow2,
    udiv,
)

from .helpers import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoaderTr,
    StoreCPerTensor,
    StoreCPerTensorCShuffle,
    StoreCPerTensorRowN,
    _lane_tbl_load,
    _lane_tbl_scan,
    _store_quadrants,
    asm_mma_do,
    compute_global_swizzle_nn,
    make_fp8_buffer_tensor_rebased,
    make_row_band_resource,
    make_value_attrs,
    spin_flag_eq,
    wait_barrier,
    wave_lane_with_rank,
    xcd_remap_pid,
)

# Band-cyclic group interleave (skew load-balance, keeps B-stripe L2 reuse); always on.
_WG_INTERLEAVE = True


def _load_i32(div, idx):
    """Read one int32 scalar from an i32 buffer view at i32-element idx (per-lane,
    uniform across the WG since idx is uniform)."""
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(div, (None, fx.Int32(idx))), reg)
    return Vec(fx.memref_load_vec(reg))[0]


def _load_go(div, idx):
    """Read group_offs[idx] from an i32-view of the int64 [G+1] tensor. The dispatch
    passes group_offs.view(int32) (free reinterpret), so element idx's low 32 bits live
    at i32 index 2*idx; token offsets are < 2^31 so the high word is 0."""
    return _load_i32(div, idx * 2)


def _build_mfma(N_TILES_A, N_TILES_B, cbsz, blgp, asm_mode=None):
    """Mfma16x16x128 with the e5m2/hybrid atom applied when cbsz|blgp, and (when asm_mode
    is given) an inline-asm _do_mma at that mode ("2"=AGPR in-place, "3"=VGPR in-place).
    asm_mode=None keeps the intrinsic MMA (VGPR accs)."""
    mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
    if cbsz or blgp:
        _ea = fx.Float8E5M2 if cbsz else fx.Float8E4M3FN
        _eb = fx.Float8E5M2 if blgp else fx.Float8E4M3FN
        mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))
    if asm_mode is not None:
        mfma._do_mma = lambda _a, _b, _c: asm_mma_do(_a, _b, _c, mode=asm_mode, cbsz=cbsz, blgp=blgp)
    return mfma


def _wgrad_accum(mfma, a_frags, b_frags, acc_regs):
    """One quadrant's mma accumulate on rmem accumulators in place, so the value survives
    the scf.for iteration boundary. A free function, so obj.method() is allowed."""
    c = [Vec(fx.memref_load_vec(r)) for r in acc_regs]
    c = mfma.call(a_frags, b_frags, c)
    for idx in range_constexpr(len(acc_regs)):
        fx.memref_store_vec(c[idx], acc_regs[idx])


def _wgrad_body_4buf(
    k,
    a_g2s,
    b_g2s,
    a_s2r,
    b_s2r,
    mfma,
    a_cur0,
    a_cur1,
    b_cur0,
    b_cur1,
    a_next0,
    a_next1,
    b_next0,
    b_next1,
    acc00,
    acc01,
    acc10,
    acc11,
    A0_off,
    A1_off,
    B0_off,
    B1_off,
    AM,
    BNs,
    NA,
    NB,
):
    """One K-tile of the masked 4-buffer distance-2 pipeline, as a free function so it can
    run inside a runtime chunk scf.for. Reads tile k, completes tile k+1's A half into
    a_next1 and prefetches tile k+2 into cur (the caller swaps cur/next after). Accumulates
    via memref (_wgrad_accum). Reads past the group's tokens are SRD-clamped to 0. The
    graded wait_barrier(2*NA+NB) is the only per-iter drain; the inline ds_read drain can be
    skipped because the chunk is straight-line."""
    # Cast the i32 K-step to index before scaling so the product stays i64 (no overflow at large mg*OUT).
    k1 = arith.index_cast(T.index, k + 1)
    k2 = arith.index_cast(T.index, k + 2)
    b0 = b_s2r.load(b_cur0, drain=False)
    a0 = a_s2r.load(a_cur0)
    a_g2s.load(a_next1, A1_off + k1 * AM)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    _wgrad_accum(mfma, a0, b0, acc00)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    b1 = b_s2r.load(b_cur1)
    b_g2s.load(b_cur0, B0_off + k2 * BNs)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    _wgrad_accum(mfma, a0, b1, acc01)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    a1 = a_s2r.load(a_cur1)
    a_g2s.load(a_cur0, A0_off + k2 * AM)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    _wgrad_accum(mfma, a1, b0, acc10)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    b_g2s.load(b_cur1, B1_off + k2 * BNs)
    wait_barrier(2 * NA + NB)
    rocdl.s_setprio(1)
    _wgrad_accum(mfma, a1, b1, acc11)
    rocdl.s_setprio(0)
    rocdl.s_barrier()


def _band_block_mn(pid, num_pid_m, n_blocks, GM, GN):
    """2D super-block (band) tile swizzle: N split into width-GN bands, GM inside each, so the
    (GM A-slab + GN B-slab) working set stays L2-resident. Bijection over num_pid_m*n_blocks."""
    band_tiles = num_pid_m * GN
    band = pid // band_tiles
    pid_in_band = pid % band_tiles
    band_n0 = band * GN
    rem_n = fx.Int32(n_blocks) - band_n0
    band_w = arith.select(rem_n < fx.Int32(GN), rem_n, fx.Int32(GN))
    nig = fx.Int32(GM) * band_w
    gid = pid_in_band // nig
    pig = pid_in_band % nig
    fpm = gid * fx.Int32(GM)
    rem_m = fx.Int32(num_pid_m) - fpm
    gsm = arith.select(rem_m < fx.Int32(GM), rem_m, fx.Int32(GM))
    return fpm + (pig % gsm), band_n0 + (pig // gsm)


_WGRAD_XCD_HW = 8  # gfx950 dispatcher: workgroup bid runs on XCD bid % _WGRAD_XCD_HW

_WGRAD_XCD_RCP_SHIFT = 16  # base fixed-point shift for the compile-time swizzle divisors' reciprocals


def _wgrad_xcd_aff_widths(n_blocks_m, n_blocks_n, tiles_per_group, nxcd=_WGRAD_XCD_HW):
    """Column widths for the XCD-affine rectangle, best first, as ``(w, rows)``. The rectangle's
    two sides are CONCURRENT operand streams, so its run is set by the LARGER side, not their sum."""
    sz = tiles_per_group // nxcd
    if sz < 2 or n_blocks_m < 2 or n_blocks_n < 2:
        return ()
    ranked = []
    for w in (d for d in range(1, n_blocks_n + 1) if n_blocks_n % d == 0):
        rows = min(n_blocks_m, -(-sz // w))
        cols = w * -(-sz // (n_blocks_m * w))
        ranked.append(((max(rows, cols), rows + cols, w), w, rows))
    ranked.sort()
    return tuple((w, rows) for _, w, rows in ranked)


def _wgrad_xcd_aff_geom(n_blocks_m, n_blocks_n, tiles_per_group, nxcd=_WGRAD_XCD_HW):
    """(h, w) for the XCD-affine wgrad swizzle, or None when the grid is too small. Reorders each
    XCD's residue class into a contiguous width-w column band (h>1 reuses A-slabs)."""
    ranked = _wgrad_xcd_aff_widths(n_blocks_m, n_blocks_n, tiles_per_group, nxcd)
    if not ranked:
        return None
    w, rows = ranked[0]
    return (2 if w > 1 and rows % 2 == 0 and n_blocks_m % 2 == 0 else 1), w


def _wgrad_band_is_xcd_aff(n_blocks_m, n_blocks_n, group_m, group_n, nxcd=_WGRAD_XCD_HW):
    """True when the (group_m, group_n) band already hands every XCD the minimal operand
    footprint (super-block of nxcd cells tiling the grid). Equivalent to the compact rectangle
    only while the launch is shallow, so the caller trusts this gate only then."""
    return group_m * group_n == nxcd and n_blocks_m % group_m == 0 and n_blocks_n % group_n == 0


def _wgrad_xcd_div(x, d, xmax):
    """``x // d`` for a compile-time d, as a multiply and shift by a fixed-point reciprocal
    exact over [0, xmax]: a real divide in the per-tile prologue is a latency-exposed chain at
    occ=1. Uses the smallest shift that is exact and keeps the i32 product from wrapping."""
    for s in range(_WGRAD_XCD_RCP_SHIFT, 31):
        m = -(-(1 << s) // d)
        if xmax * m < 1 << 31 and all((v * m) >> s == v // d for v in range(xmax + 1)):
            break
    else:
        raise AssertionError((d, xmax))
    return fx.Int32(fx.Int32(x * fx.Int32(m)) >> s)


def _wgrad_xcd_rot_ok(TILES_PER_GROUP, gp=1, nxcd=_WGRAD_XCD_HW):
    """True when the per-super-block class rotation of _wgrad_xcd_tile is a bijection. It permutes
    the residue classes, so every class must own the same number of tiles, i.e. nxcd | gp*TPG."""
    return (gp * TILES_PER_GROUP) % nxcd == 0


def _wgrad_xcd_tile(idx, N_BLOCKS_M, N_BLOCKS_N, h, w, gp, TILES_PER_GROUP, rot=False, nxcd=_WGRAD_XCD_HW):
    """dispatch id -> (group_idx, block_m, block_n) under the XCD-affine swizzle; (h, w) from
    _wgrad_xcd_aff_geom, gp = groups a super-block spans. De-interleaves the id by nxcd so a class
    is a contiguous run, then walks (h x w) blocks down a width-w band. rot spreads boundary load."""
    k = nxcd // gp
    SB = gp * TILES_PER_GROUP
    per, rem = divmod(SB, nxcd)
    cbs, bsz = N_BLOCKS_M * w, h * w
    sb = idx // SB
    r = idx - sb * fx.Int32(SB)
    c = r & fx.Int32(nxcd - 1)
    if const_expr(rot):
        assert _wgrad_xcd_rot_ok(TILES_PER_GROUP, gp, nxcd)
        c = (c + sb) & fx.Int32(nxcd - 1)
    # low log2(k) bits of the class pick the run inside a group, the high bits pick the group.
    j = r >> (nxcd.bit_length() - 1)
    lin = (c & fx.Int32(k - 1)) * fx.Int32(per) + j
    if const_expr(rem):
        lin = lin + arith.select(c < fx.Int32(rem), c, fx.Int32(rem))
    group_idx = sb * fx.Int32(gp) + (c >> (k.bit_length() - 1))
    cb = _wgrad_xcd_div(lin, cbs, per * k + rem)
    p = lin - cb * fx.Int32(cbs)
    blk = _wgrad_xcd_div(p, bsz, cbs - 1)
    q = p - blk * fx.Int32(bsz)
    if const_expr(h == 1):
        return group_idx, blk, cb * fx.Int32(w) + q
    col = _wgrad_xcd_div(q, h, bsz - 1)
    return group_idx, blk * fx.Int32(h) + (q - col * fx.Int32(h)), cb * fx.Int32(w) + col


def _wgrad_block_mn(
    idx,
    G,
    TILES_PER_GROUP,
    N_BLOCKS_M,
    N_BLOCKS_N,
    group_m,
    group_n,
    interleave,
    tile_rot=0,
    xcd_aff=None,
    xcd_rot=False,
):
    """idx -> (group_idx, block_m, block_n) for the wgrad output grid. interleave=True is the
    band-cyclic group interleave (skew load-balance, keeps B-stripe L2 reuse); interleave=False
    picks XCD-affine / group_n band / group_m cluster / row-major."""
    if const_expr(interleave and group_m > 0 and N_BLOCKS_M > group_m and N_BLOCKS_M % group_m == 0):
        BAND = const_expr(group_m * N_BLOCKS_N)
        bg = idx // BAND
        in_band = idx % BAND
        return bg % G, (bg // G) * group_m + (in_band % group_m), in_band // group_m
    if const_expr(interleave):
        cl = idx // N_BLOCKS_N
        return cl % G, cl // G, idx % N_BLOCKS_N
    if const_expr(xcd_aff is not None):
        return _wgrad_xcd_tile(idx, N_BLOCKS_M, N_BLOCKS_N, *xcd_aff, TILES_PER_GROUP, xcd_rot)
    group_idx = idx // TILES_PER_GROUP
    local = idx % TILES_PER_GROUP
    if const_expr(tile_rot):
        # gcd(TILES_PER_GROUP, num_xcd) pins boundary tiles to fixed XCD residues; rotating by
        # tile_rot per group spreads them (still a per-group bijection).
        local = (local + group_idx * fx.Int32(tile_rot)) % fx.Int32(TILES_PER_GROUP)
    if const_expr(group_n > 0 and group_m > 0 and N_BLOCKS_N > group_n):
        block_m, block_n = _band_block_mn(local, N_BLOCKS_M, N_BLOCKS_N, group_m, group_n)
    elif const_expr(group_m > 0 and N_BLOCKS_M > group_m):
        GM_c = fx.Int32(group_m)
        npg = group_m * N_BLOCKS_N
        first_m = (local // npg) * GM_c
        rem_m = fx.Int32(N_BLOCKS_M) - first_m
        gsize_m = arith.select(rem_m < GM_c, rem_m, GM_c)
        in_grp = local % npg
        block_m = first_m + (in_grp % gsize_m)
        block_n = in_grp // gsize_m
    else:
        block_m = local // N_BLOCKS_N
        block_n = local % N_BLOCKS_N
    return group_idx, block_m, block_n


def _wgrad_rebase(A, B, m_start, m_end, OUT_M, OUT_N, F8_IR_t):
    """Fold m_start*OUT into the i64 SRD base + per-group num_records (cumulative m_end*OUT
    overflows int32 for large-G MoE). Returns (a_div, b_div, a_rebase, b_rebase) for G2SLoader's
    i64-traverse mode; needed because the per-group span mg*OUT can pass the 32-bit soffset."""
    a_base = arith.index_cast(T.index, m_start) * arith.index(OUT_M)
    b_base = arith.index_cast(T.index, m_start) * arith.index(OUT_N)
    mg = arith.index_cast(T.index, m_end) - arith.index_cast(T.index, m_start)
    a_nrec = arith.maxsi(mg * arith.index(OUT_M), arith.index(0))
    b_nrec = arith.maxsi(mg * arith.index(OUT_N), arith.index(0))
    gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
    gB = make_fp8_buffer_tensor_rebased(B, F8_IR_t, b_base, b_nrec)
    a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
    b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
    return a_div, b_div, (A, F8_IR_t, a_base, a_nrec), (B, F8_IR_t, b_base, b_nrec)


def compile_grouped_tn_wgrad_masked(
    *,
    OUT_M: int,
    OUT_N: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,
    num_xcd: int = 8,
    acc_mode: str = "agpr",  # "vgpr"=VGPR in-place (mode 3); "agpr"=AGPR in-place (mode 2)
    s2r_inline: bool = True,  # inline-asm packed ds_read_tr8 + manual lgkmcnt (needs agpr_alloc>0)
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
    group_m: int = 0,
    store_cshuffle: bool = True,
    chunk: int = 8,  # runtime scf.for over ceildiv(k_iters, chunk) unrolled bodies; over-run is SRD-clamped
    i64_traverse: bool = False,  # A/B traversal via per-load i64 SRD re-base (lifts the mg*OUT < 2^32 cap)
    beta_is_one: bool = False,  # epilogue accumulates (C += acc) instead of overwriting
):
    """Masked grouped TN wgrad: a capacity-free chunked K-loop over the 4-buffer inline body,
    with the per-group contraction masked by the SRD num_records clamp (over-read -> 0). acc_mode
    picks the MFMA accumulator class: "vgpr"=mode 3 (in-place vacc); "agpr"=mode 2 (off-VGPR)."""
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1
    assert acc_mode in ("vgpr", "agpr")
    _agpr = acc_mode == "agpr"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = max(LDS_BLOCK_M // 64, 2)
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    _LDS_CS = 1056
    a_lds_size = max(LDS_BLOCK_M * BLOCK_K, 2 * 8 * 1024) // 1024 * _LDS_CS
    b_lds_size = (LDS_BLOCK_N * BLOCK_K) // 1024 * _LDS_CS

    N_BLOCKS_M = (OUT_M + BLOCK_M - 1) // BLOCK_M
    N_BLOCKS_N = (OUT_N + BLOCK_N - 1) // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N

    _cshuf_ty = fx.Float16 if out_fp16 else fx.BFloat16
    _cshuf_n = 8 * 16 * (N_TILES_B * 16)

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        C_lds_shuffle: fx.Array[_cshuf_ty, _cshuf_n, 16]

    @flyc.kernel(name="kernel_grouped_tn_masked", known_block_size=[512, 1, 1])
    def kernel_grouped_tn_masked(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        group_lens: fx.Tensor,  # int32 view of int64 [G]: entry g is the low word at i32[2*g]
    ):
        _ = str(fx.thread_idx.x)
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16

        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))
        gl = fx.rocdl.make_buffer_tensor(group_lens, max_size=False, num_records_bytes=G * 8)
        gl_div = fx.logical_divide(gl, fx.make_layout(1, 1))

        pid = xcd_remap_pid(fx.block_idx.x, G * TILES_PER_GROUP, num_xcd)
        group_idx, block_m, block_n = _wgrad_block_mn(
            pid, G, TILES_PER_GROUP, N_BLOCKS_M, N_BLOCKS_N, group_m, 0, _WG_INTERLEAVE
        )
        m_start = _load_go(go_div, group_idx)
        # The group's own rows: the padding after them, up to the next offset, is not read.
        m_end = m_start + _load_go(gl_div, group_idx)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_cur_0
        a_cur1 = lds.A_lds_cur_1
        a_next0 = lds.A_lds_next_0
        a_next1 = lds.A_lds_next_1
        b_cur0 = lds.B_lds_cur_0
        b_cur1 = lds.B_lds_cur_1
        b_next0 = lds.B_lds_next_0
        b_next1 = lds.B_lds_next_1

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4

        a_div, b_div, a_rb, b_rb = _wgrad_rebase(A, B, m_start, m_end, OUT_M, OUT_N, F8_IR_t)

        gl_off_a = compute_global_swizzle_nn(lane_id, wave_id, OUT_M, N_LDS_ROUNDS)
        gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, OUT_N, N_LDS_ROUNDS)

        mfma = _build_mfma(N_TILES_A, N_TILES_B, cbsz, blgp, asm_mode="2" if _agpr else "3")

        # A and B both stride the contraction (token) dim: re-base both SRDs per load in i64 mode.
        a_rebase = a_rb if i64_traverse else None
        b_rebase = b_rb if i64_traverse else None
        a_g2s = G2SLoader(
            a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id, chunk_stride=_LDS_CS, rebase=a_rebase
        )
        b_g2s = G2SLoader(
            b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id, chunk_stride=_LDS_CS, rebase=b_rebase
        )
        a_s2r = S2RLoaderTr(
            wave_m,
            N_TILES_A,
            LDS_BLOCK_M // 2,
            inline_asm=s2r_inline,
            vmcnt_hint=nt_vmcnt,
            chunk_stride=_LDS_CS,
        )
        b_s2r = S2RLoaderTr(
            wave_n, N_TILES_B, 32, inline_asm=s2r_inline, vmcnt_hint=nt_vmcnt, chunk_stride=_LDS_CS
        )
        if const_expr(store_cshuffle):
            store_c = StoreCPerTensorCShuffle(
                A_scale,
                B_scale,
                C,
                (group_idx + 1) * OUT_M,
                OUT_N,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                _out_ty,
                lds.C_lds_shuffle,
                wave_id,
                beta_is_one=beta_is_one,
            )
        else:
            store_c = StoreCPerTensor(
                A_scale,
                B_scale,
                C,
                (group_idx + 1) * OUT_M,
                OUT_N,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                _out_ty,
                beta_is_one=beta_is_one,
            )

        # i64 index: A0_off + (k+2)*AM must not truncate when mg*OUT exceeds 2^31.
        A0_off = arith.index_cast(T.index, block_m * BLOCK_M)  # relative to the m_start-folded SRD base
        A1_off = A0_off + LDS_BLOCK_M
        B0_off = arith.index_cast(T.index, block_n * BLOCK_N)
        B1_off = B0_off + LDS_BLOCK_N
        AM = arith.index(BLOCK_K * OUT_M)
        BNs = arith.index(BLOCK_K * OUT_N)

        b_g2s.load(b_cur0, B0_off + 0 * BNs)
        a_g2s.load(a_cur0, A0_off + 0 * AM)
        b_g2s.load(b_cur1, B1_off + 0 * BNs)
        a_g2s.load(a_cur1, A1_off + 0 * AM)
        if wave_m == 1:
            rocdl.s_barrier()
        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
        b_g2s.load(b_next0, B0_off + 1 * BNs)
        a_g2s.load(a_next0, A0_off + 1 * AM)
        b_g2s.load(b_next1, B1_off + 1 * BNs)
        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        # Runtime k_iters in unrolled chunks of the 4-buffer body; over-run is SRD-clamped to 0.
        acc00 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        acc01 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        acc10 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        acc11 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        for _q in (acc00, acc01, acc10, acc11):
            for _r in _q:
                fx.memref_store_vec(mfma.zero_value, _r)
        _kit = (m_end - m_start + (BLOCK_K - 1)) // BLOCK_K
        _nchunks = (_kit + (chunk - 1)) // chunk
        for _c in range(_nchunks):
            for _j in range_constexpr(chunk):
                _wgrad_body_4buf(
                    _c * chunk + _j,
                    a_g2s,
                    b_g2s,
                    a_s2r,
                    b_s2r,
                    mfma,
                    a_cur0,
                    a_cur1,
                    b_cur0,
                    b_cur1,
                    a_next0,
                    a_next1,
                    b_next0,
                    b_next1,
                    acc00,
                    acc01,
                    acc10,
                    acc11,
                    A0_off,
                    A1_off,
                    B0_off,
                    B1_off,
                    AM,
                    BNs,
                    N_LDS_STEPS_A,
                    N_LDS_STEPS_B,
                )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1
        c00_frag = [Vec(fx.memref_load_vec(_r)) for _r in acc00]
        c01_frag = [Vec(fx.memref_load_vec(_r)) for _r in acc01]
        c10_frag = [Vec(fx.memref_load_vec(_r)) for _r in acc10]
        c11_frag = [Vec(fx.memref_load_vec(_r)) for _r in acc11]

        wave_n_offset = wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = group_idx * OUT_M + block_m * BLOCK_M + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset
        _store_quadrants(
            store_c, c00_frag, c01_frag, c10_frag, c11_frag, base_row, base_col, LDS_BLOCK_M, LDS_BLOCK_N
        )

    @flyc.jit
    def launch_grouped_tn_masked(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        group_lens: fx.Tensor,
        stream: fx.Stream,
    ):
        grid_x = G * TILES_PER_GROUP
        # AGPR alloc needed for mode-2 acc AND for the inline-asm S2R packed reads.
        attrs = make_value_attrs(waves_per_eu, 128 if (_agpr or s2r_inline) else 0, "512,512")
        kernel_grouped_tn_masked(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_offs,
            group_lens,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_tn_masked


# 3-buffer whole-loop: one pool at depth 3, rest depth 2; n_phases = lcm(nbuf), statically unrolled.
# Phase drain leaves the last _WL_ELGK ds_reads in flight across the barrier; safe only because the
# next rewrite is a full global round trip away (a longer tail would race).
_WL_ELGK = 15


def _wholeloop_asm_3buf(
    *,
    nta,
    ntb,
    bases,  # [4][2*tiles] -- ONE per-lane address set per pool (its buffer 0)
    buf_off,  # [4][nbuf_p] compile-time LDS byte delta of buffer b from the pool's buffer 0
    gbases,  # [4][nbuf_p]
    gl_a,
    gl_b,
    rsrc_a,
    rsrc_b,
    soff0,  # [4] initial gmem soffset for the first in-loop write (targets K-block nbuf_p[p])
    kstep,
    kstep_b,
    nval,  # runtime trip count, must be a multiple of n_phases = lcm(nbuf_p)
    acc,
    nsa,
    nsb,
    rs,
    cs,
    nw,
    cbsz=0,
    blgp=0,
    tail_nval=None,  # SGPR i32: 0..5 extra single-block passes fused into this asm block.
    a_plain=False,  # A pools use plain (no-transpose) ds_read_b128 instead of ds_read_b64_tr_b8
    a_halves=2,  # 2 = full 256-row tile (a0,a1); 1 = a0-only (skip fully-masked a-half1 + c10/c11)
    b_halves=2,  # 2 = full 256-col tile (b0,b1); 1 = b0-only (skip fully-masked b-half1 + c01/c11)
    nval_can_be_zero=False,  # variable-K: skip the do-while main loop when nval==0 (tail only)
    ds_rate=3,  # max refill ds_reads released per MFMA slot (0 = release the whole burst)
):
    from functools import reduce
    from math import gcd

    nq = nta * ntb
    # a0-only / b0-only drop the dead half pool; the buffer select rides the ds_read immediate.
    n_pools = a_halves + b_halves
    # QUADS[qi] = (a-pool, b-pool); a0-only drops the (1,*) quads, b0-only the (*,1) ones.
    QUADS = tuple((ah, a_halves + bh) for ah in range(a_halves) for bh in range(b_halves))
    NT = len(QUADS) * nq
    PIN = 8
    tiles = tuple([nta] * a_halves + [ntb] * b_halves)
    ntmp = sum(tiles)
    nbase = [2 * tiles[p] for p in range(n_pools)]
    buf_off = tuple(tuple(o) for o in buf_off)
    nbuf_p = tuple(len(buf_off[p]) for p in range(n_pools))
    n_phases = reduce(lambda a, b: a * b // gcd(a, b), nbuf_p, 1)
    mods = f" cbsz:{cbsz} blgp:{blgp}" if (cbsz or blgp) else ""
    _vmcnt_mode = "partial"
    _has_tail = tail_nval is not None
    _cs_t = tuple(cs) if isinstance(cs, (list, tuple)) else (cs,) * n_pools
    _rs_t = tuple(rs) if isinstance(rs, (list, tuple)) else (rs,) * n_pools
    # The buffer delta rides the ds_read 16-bit immediate, so one address set feeds all of a pool's buffers.
    assert max(o for pol in buf_off for o in pol) + max(_rs_t) < 65536, "buffer delta overflows ds offset"
    o_acc = list(range(NT))
    t_pool = [NT]
    for p in range(n_pools):
        t_pool.append(t_pool[-1] + tiles[p])
    o_cnt = NT + ntmp
    o_wsoff = [o_cnt + 1 + p for p in range(n_pools)]  # per-pool running gmem write soffset
    # Tail = 5 statically-unrolled gated phases. Never add an unwritten "=&s" output here
    # (uninitialized-output hazard for regalloc).

    # Ordered input-operand schema (name, width) above the output base.
    i = o_cnt + 1 + n_pools
    _in_schema = (
        [("base", nbase[p]) for p in range(n_pools)]
        + [("gbase", nbuf_p[p]) for p in range(n_pools)]
        + [("gl_a", nsa), ("gl_b", nsb)]
        + [("rsrc_a", 1), ("rsrc_b", 1), ("kstep", 1), ("kstep_b", 1), ("nval", 1)]
        + ([("tail_nval", 1)] if _has_tail else [])
        + [("soff0", n_pools)]
    )
    _blocks = []
    for _name, _w in _in_schema:
        _blocks.append(list(range(i, i + _w)))
        i += _w
    _it = iter(_blocks)
    i_base = [next(_it) for _p in range(n_pools)]
    i_gbase = [next(_it) for _p in range(n_pools)]
    i_gla = next(_it)
    i_glb = next(_it)
    i_rsa, i_rsb = next(_it)[0], next(_it)[0]
    i_kstep, i_kstepb, i_nval = next(_it)[0], next(_it)[0], next(_it)[0]
    if _has_tail:
        i_tailval = next(_it)[0]
    i_soff0 = next(_it)
    i_ks = [i_kstep] * a_halves + [i_kstepb] * b_halves

    def pool_of(tt):
        for p in range(n_pools):
            if t_pool[p] <= tt < t_pool[p + 1]:
                return p, tt - t_pool[p]
        raise AssertionError

    def ds_line(buf_per_pool, tt):
        p, ti = pool_of(tt)
        bo = buf_off[p][buf_per_pool[p]]  # buffer select folded into the DS immediate
        rs = _rs_t[p]
        vb = PIN + (tt - NT) * 8
        p0, p1 = i_base[p][2 * ti], i_base[p][2 * ti + 1]
        if a_plain and p < a_halves:
            # plain (no-transpose) read
            return (
                f"ds_read_b128 v[{vb}:{vb + 3}], ${p0} offset:{bo}\n"
                f"ds_read_b128 v[{vb + 4}:{vb + 7}], ${p1} offset:{bo}"
            )
        return (
            f"ds_read_b64_tr_b8 v[{vb}:{vb + 1}], ${p0} offset:{bo}\n"
            f"ds_read_b64_tr_b8 v[{vb + 2}:{vb + 3}], ${p1} offset:{bo}\n"
            f"ds_read_b64_tr_b8 v[{vb + 4}:{vb + 5}], ${p0} offset:{bo + rs}\n"
            f"ds_read_b64_tr_b8 v[{vb + 6}:{vb + 7}], ${p1} offset:{bo + rs}"
        )

    def emit_g2s(write_buf_per_pool):
        r = []
        if a_plain:
            # NN dgrad: per-half (p-outer) A issue order; the step interleave below is wgrad-only.
            order = [(p, st) for p in range(a_halves) for st in range(nsa)]
        else:
            # wgrad (TN): A pools step-interleaved so the two halves of one K-row issue adjacently;
            # with a row stride off the 128B line, the second half hits the line the first pulled in.
            order = [(p, st) for st in range(nsa) for p in range(a_halves)]
        # B pools stay last -- the partial drain below counts on exactly their loads being the
        # outstanding ones. Within that block the wgrad path step-interleaves them for the same
        # adjacent-line reason as the A pools above.
        if a_plain:
            order += [(p, st) for p in range(a_halves, n_pools) for st in range(nsb)]
        else:
            order += [(p, st) for st in range(nsb) for p in range(a_halves, n_pools)]
        for p, st in order:
            rsrc = i_rsa if p < a_halves else i_rsb
            gl = i_gla if p < a_halves else i_glb
            buf = write_buf_per_pool[p]
            _m0 = f"s_add_u32 m0, ${i_gbase[p][buf]}, {st * nw * _cs_t[p]}\n"
            _ld = f"buffer_load_dwordx4 ${gl[st]}, ${rsrc}, ${o_wsoff[p]} offen lds"
            r.append(_m0 + _ld)
        return r

    def _mfma_line(qi, ii, ji):
        ap, bp = QUADS[qi]
        q = qi * nq + ii * ntb + ji
        at = t_pool[ap] + ii
        bt = t_pool[bp] + ji
        return (f"v_mfma_f32_16x16x128_f8f6f4 ${q}, ${at}, ${bt}, ${q}{mods}", at, bt)

    def _diag_cells():
        # srcA pool is the outer loop so srcA stays on one fragment per bn-run (this MFMA is
        # srcA-movement sensitive); bm x bn diagonal blocking spreads the ds_read refills.
        bm = gcd(2, nta)
        ncol = b_halves * ntb
        # A short last N-block (see _wgrad_bnd_tiles) holds fewer columns; take the widest fit.
        bn = gcd(4, ncol)
        nib, ncb = nta // bm, ncol // bn
        cells = []
        for D in range(nib + ncb - 1):
            for iib in range(nib):
                cb = D - iib
                if 0 <= cb < ncb:
                    for di in range(bm):
                        for ah in range(a_halves):
                            for dj in range(bn):
                                ii = iib * bm + di
                                col = cb * bn + dj
                                cells.append((ii, col // ntb, col % ntb, ah))
        return cells

    def emit_quadrant_mfmas():
        seq = []
        for ii, bh, ji, ah in _diag_cells():
            qi = ah * b_halves + bh
            seq.append(_mfma_line(qi, ii, ji))
        return seq

    def emit_phase(refill_bp, write_bp):
        g2sl = emit_g2s(write_bp)
        mlist = emit_quadrant_mfmas()
        last = {}
        for mi, (_ml, at, bt) in enumerate(mlist):
            last[at] = mi
            last[bt] = mi
        _gset = {}
        if g2sl:
            rfslot, rf = set(), set()
            for mi, (_ml, at, bt) in enumerate(mlist):
                for rt in (at, bt):
                    if last[rt] == mi and rt not in rf:
                        rfslot.add(mi)
                        rf.add(rt)
            free = [mi for mi in range(len(mlist)) if mi not in rfslot]
            fgap = max(len(free) // max(len(g2sl), 1), 1)
            for k, fi in enumerate(free):
                if (k % fgap == 0) and len(_gset) < len(g2sl):
                    _gset[fi] = len(_gset)
        # Release at most ds_rate queued ds_reads per MFMA slot so the LDS pipe sees a stream,
        # never moving an issue point earlier.
        out, gi, refilled, pend = [], 0, set(), []
        for mi, (ml, at, bt) in enumerate(mlist):
            out.append(ml)
            for rt in (at, bt):
                if last[rt] == mi and rt not in refilled:
                    _l = ds_line(refill_bp, rt)
                    pend.extend(_l.split("\n") if ds_rate else [_l])
                    refilled.add(rt)
            for _ in range(ds_rate or len(pend)):
                if pend:
                    out.append(pend.pop(0))
            if g2sl and mi in _gset and gi < len(g2sl):
                out.append(g2sl[gi])
                gi += 1
        out += pend
        while gi < len(g2sl):
            out.append(g2sl[gi])
            gi += 1
        for tt in range(NT, NT + ntmp):
            if tt not in refilled:
                out.append(ds_line(refill_bp, tt))
        return out

    _3buf_pools = [p for p in range(n_pools) if nbuf_p[p] == 3]
    _3buf_pool = _3buf_pools[0] if _3buf_pools else None
    if _vmcnt_mode == "partial" and _3buf_pool is not None:
        # Partial drain keeps the 3-buffered pools' writes in flight; emit order (0,1,2,3) leaves
        # exactly those outstanding.
        _n_outstanding = sum((nsa if p < a_halves else nsb) for p in _3buf_pools)
        _ipend = f"s_waitcnt vmcnt({_n_outstanding}) lgkmcnt({_WL_ELGK})\ns_barrier"
    else:
        _n_outstanding = 0
        _ipend = "s_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier"
    # Prologue drain: the 3rd-buffer primes are read at phase 1, one partial drain away.
    _pro_vm = _n_outstanding

    def _emit_phase_block(ph, drain_line):
        refill_bp = [(ph + 1) % nbuf_p[p] for p in range(n_pools)]
        write_bp = [ph % nbuf_p[p] for p in range(n_pools)]
        blk = emit_phase(refill_bp, write_bp)
        blk.append(drain_line)
        for p in range(n_pools):
            blk.append(f"s_add_u32 ${o_wsoff[p]}, ${o_wsoff[p]}, ${i_ks[p]}")
        return blk

    refill0 = [(-1 + 1) % nbuf_p[p] for p in range(n_pools)]
    L = [f"s_mov_b32 ${o_cnt}, 0"]
    for p in range(n_pools):
        L.append(f"s_mov_b32 ${o_wsoff[p]}, ${i_soff0[p]}")
    L += [ds_line(refill0, tt) for tt in range(NT, NT + ntmp)]
    # The pre-asm rendezvous covers only the buf0 primes; the buf1 primes' wait sits here to
    # overlap with the ntmp ds_read issue window.
    L.append(f"s_waitcnt vmcnt({_pro_vm}) lgkmcnt(0)")
    # lgkmcnt(0) is per-wave: without this barrier a wave could overwrite buf0 while a lagging
    # wave's prologue ds_reads are still in flight.
    L.append("s_barrier")
    if nval_can_be_zero:
        # The main loop is a do-while; without this, nval==0 still runs n_phases K-blocks.
        L.append(f"s_cmp_eq_u32 ${i_nval}, 0")
        L.append("s_cbranch_scc1 2f")
    L.append("1:")
    for ph in range(n_phases):
        L += _emit_phase_block(ph, _ipend)
    L.append(f"s_add_u32 ${o_cnt}, ${o_cnt}, {n_phases}")
    L.append(f"s_cmp_lt_u32 ${o_cnt}, ${i_nval}")
    L.append("s_cbranch_scc1 1b")
    if nval_can_be_zero:
        L.append("2:")

    if _has_tail and _vmcnt_mode == "partial" and _3buf_pool is not None:
        # Full drain before the tail reuses the loop's LDS/regs (the partial drain assumes a next
        # phase); skipped when tail_nval==0.
        L.append(f"s_cmp_eq_u32 ${i_tailval}, 0")
        L.append("s_cbranch_scc1 3f")
        L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
        L.append("s_barrier")
        L.append("3:")

    if _has_tail:
        # In-asm tail: up to 5 gated single-block phases; the trailing full drain catches the rest.
        for j in range(5):
            skip_lbl = f"{j + 4}"  # distinct numeric local labels, unused elsewhere
            L.append(f"s_cmp_le_u32 ${i_tailval}, {j}")  # tail_nval<=j -> no phase j
            L.append(f"s_cbranch_scc1 {skip_lbl}f")
            L += _emit_phase_block(j, _ipend)
            L.append(f"{skip_lbl}:")

    L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
    asm = "\n".join(L)

    vtmp = [f"=&{{v[{PIN + f * 8}:{PIN + f * 8 + 7}]}}" for f in range(ntmp)]
    _n_sout = 1 + n_pools
    cons = ",".join(
        ["=a"] * NT
        + vtmp
        + ["=&s"] * _n_sout
        + ["v"] * sum(nbase[p] for p in range(n_pools))
        + ["s"] * sum(nbuf_p)
        + ["v"] * nsa
        + ["v"] * nsb
        + (["s", "s", "s", "s", "s", "s"] if _has_tail else ["s", "s", "s", "s", "s"])
        + ["s"] * n_pools
        + [str(q) for q in o_acc]
    )
    st = (
        "!llvm.struct<("
        + ", ".join(["vector<4xf32>"] * NT + ["vector<8xi32>"] * ntmp + ["i32"] * _n_sout)
        + ")>"
    )

    n_pools = a_halves + b_halves
    n_quads = a_halves * b_halves
    ins = []
    for p in range(n_pools):
        ins += list(bases[p])
    for p in range(n_pools):
        ins += list(gbases[p])
    ins += list(gl_a) + list(gl_b)
    ins += [rsrc_a, rsrc_b, kstep, kstep_b, nval]
    if _has_tail:
        ins += [tail_nval]
    ins += list(soff0)
    for qi in range_constexpr(n_quads):
        ins += [acc[qi][q] for q in range_constexpr(nq)]
    ins = [arith._to_raw(v) for v in ins]

    r = _llvm.inline_asm(ir.Type.parse(st), ins, asm, cons, has_side_effects=True)
    o = [Vec(_llvm.extractvalue(ir.Type.parse("vector<4xf32>"), r, [q])) for q in range_constexpr(NT)]
    return [o[qi * nq : (qi + 1) * nq] for qi in range(n_quads)]


def _wholeloop_tile_3buf(
    *,
    a_g2s,
    b_g2s,
    a_s2r,
    b_s2r,
    lds,
    gl_off_a,
    gl_off_b,
    A,
    B,
    a_base,
    b_base,
    a_nrec,
    b_nrec,
    c_n,
    c_m,
    wave_id,
    mfma,
    store_c,
    nta,
    ntb,
    n_accums,
    nsa,
    nsb,
    block_k,
    cs,
    nw,
    cbsz,
    blgp,
    base_row,
    base_col,
    lds_block_m,
    lds_block_n,
    nval,
    do_store=True,  # False = return res, caller stores after the tail
    ds_rate=3,
    tail_nval=None,  # pass through to _wholeloop_asm_3buf
    a_plain=False,  # plain (no-transpose) A rows at a_row_stride
    a_row_stride=None,
    b0_extra_buf,  # pool2's (B0) 3rd buffer, so both B pools are 3-deep, not just pool3 (B1)
    a_halves=2,  # 2 = full a0+a1; 1 = a0-only (last <=128-valid M-block boundary skip)
    b_halves=2,  # 2 = full b0+b1; 1 = b0-only (last <=128-valid N-block boundary skip)
    nval_can_be_zero=False,  # see _wholeloop_asm_3buf
):
    assert not a_plain or a_row_stride is not None, "a_plain=True requires a_row_stride"
    assert a_halves in (1, 2) and b_halves in (1, 2)
    a_cur0, a_cur1 = lds.A_lds_cur_0, lds.A_lds_cur_1
    a_next0, a_next1 = lds.A_lds_next_0, lds.A_lds_next_1
    b_cur0, b_cur1 = lds.B_lds_cur_0, lds.B_lds_cur_1
    b_next0, b_next1 = lds.B_lds_next_0, lds.B_lds_next_1
    b_extra1 = lds.B_lds_extra_1  # pool3's 3rd buffer
    cm_i = arith.index_cast(T.index, c_m)
    cn_i = arith.index_cast(T.index, c_n)
    A_K_STEP = arith.index(block_k) * cm_i
    B_K_STEP = arith.index(block_k) * cn_i
    if a_plain:
        A0_gl_offset = 0
        A1_gl_offset = fx.Int32(lds_block_m) * a_row_stride
        A1_soff0 = A1_gl_offset
    else:
        A0_gl_offset, A1_gl_offset = 0, lds_block_m
        A1_soff0 = fx.Int32(lds_block_m)
    B0_gl_offset, B1_gl_offset = 0, lds_block_n
    # Prologue: A pools prime 2 K-blocks, B pools 3; a_halves/b_halves=1 skip a fully-masked half.
    a_g2s.load(a_cur0, A0_gl_offset + 0 * A_K_STEP)
    b_g2s.load(b_cur0, B0_gl_offset + 0 * B_K_STEP)
    if b_halves == 2:
        b_g2s.load(b_cur1, B1_gl_offset + 0 * B_K_STEP)
    if a_halves == 2:
        a_g2s.load(a_cur1, A1_gl_offset + 0 * A_K_STEP)
    a_g2s.load(a_next0, A0_gl_offset + 1 * A_K_STEP)
    b_g2s.load(b_next0, B0_gl_offset + 1 * B_K_STEP)
    if b_halves == 2:
        b_g2s.load(b_next1, B1_gl_offset + 1 * B_K_STEP)
    if a_halves == 2:
        a_g2s.load(a_next1, A1_gl_offset + 1 * A_K_STEP)
    if b_halves == 2:
        b_g2s.load(b_extra1, B1_gl_offset + 2 * B_K_STEP)  # pool3's 3rd prime (K-block 2)
    b_g2s.load(b0_extra_buf, B0_gl_offset + 2 * B_K_STEP)  # pool2's 3rd prime
    # Covers only the buf0 primes (read by the asm prologue); the rest are waited inside the asm.
    _n_deep_b = 1 + (1 if b_halves == 2 else 0)
    wait_barrier(a_halves * nsa + b_halves * nsb + _n_deep_b * nsb)

    # pools[p] = (buf_tuple, s2r); 3buf pools buf_tuple has 3 entries, others 2.
    pool2_bufs = (b_cur0, b_next0, b0_extra_buf)
    a_pools = [((a_cur0, a_next0), a_s2r)]
    if a_halves == 2:
        a_pools.append(((a_cur1, a_next1), a_s2r))
    pools = a_pools + [(pool2_bufs, b_s2r)]
    if b_halves == 2:
        pools.append(((b_cur1, b_next1, b_extra1), b_s2r))
    # A pool's buffers are consecutive equal-size LDS fields, so only buffer 0 needs live address
    # VGPRs; the others ride the ds_read immediate.
    bases = [[v for pair in s2r.base_addr(buf_tuple[0]) for v in pair] for buf_tuple, s2r in pools]
    _cs_p = list(cs) if isinstance(cs, (list, tuple)) else [cs] * (a_halves + b_halves)
    _a_buf_bytes = (lds_block_m * block_k) // 1024 * _cs_p[0]
    _b_buf_bytes = (lds_block_n * block_k) // 1024 * _cs_p[a_halves]
    buf_off = [
        [b * (_a_buf_bytes if p < a_halves else _b_buf_bytes) for b in range(len(buf_tuple))]
        for p, (buf_tuple, _s2r) in enumerate(pools)
    ]
    gbases = [
        [
            rocdl.readfirstlane(
                T.i32, fx.Int32(fx.ptrtoint(buf.ptr)) + fx.Int32(wave_id) * fx.Int32(_cs_p[p])
            )
            for buf in buf_tuple
        ]
        for p, (buf_tuple, _s2r) in enumerate(pools)
    ]
    gl_a6 = [fx.Int32(gl_off_a[st]) for st in range_constexpr(nsa)]
    gl_b6 = [fx.Int32(gl_off_b[st]) for st in range_constexpr(nsb)]
    rsrc_a = _buffer_ops.create_buffer_resource(
        A, max_size=False, num_records_bytes=a_nrec, base_byte_offset=a_base
    )
    rsrc_b = _buffer_ops.create_buffer_resource(
        B, max_size=False, num_records_bytes=b_nrec, base_byte_offset=b_base
    )
    kstep_a = rocdl.readfirstlane(T.i32, fx.Int32(block_k) * c_m)
    kstep_b = rocdl.readfirstlane(T.i32, fx.Int32(block_k) * c_n)
    # soff0[p] = gmem offset of the first in-loop write, which targets K-block nbuf[p].
    soff0_a = [rocdl.readfirstlane(T.i32, fx.Int32(A0_gl_offset) + fx.Int32(2) * kstep_a)]
    if a_halves == 2:
        soff0_a.append(rocdl.readfirstlane(T.i32, A1_soff0 + fx.Int32(2) * kstep_a))
    soff0_b = [rocdl.readfirstlane(T.i32, fx.Int32(B0_gl_offset) + fx.Int32(3) * kstep_b)]
    if b_halves == 2:
        soff0_b.append(rocdl.readfirstlane(T.i32, fx.Int32(B1_gl_offset) + fx.Int32(3) * kstep_b))
    acc0 = [[mfma.zero_value] * n_accums for _ in range_constexpr(a_halves * b_halves)]
    res = _wholeloop_asm_3buf(
        nta=nta,
        ntb=ntb,
        bases=bases,
        buf_off=buf_off,
        gbases=gbases,
        gl_a=gl_a6,
        gl_b=gl_b6,
        rsrc_a=rsrc_a,
        rsrc_b=rsrc_b,
        soff0=soff0_a + soff0_b,
        kstep=kstep_a,
        kstep_b=kstep_b,
        nval=nval,
        acc=acc0,
        nsa=nsa,
        nsb=nsb,
        rs=[(a_s2r.width // 16) * a_s2r.chunk_stride] * a_halves
        + [(b_s2r.width // 16) * b_s2r.chunk_stride] * b_halves,
        cs=_cs_p,
        nw=nw,
        cbsz=cbsz,
        blgp=blgp,
        tail_nval=tail_nval,
        a_plain=a_plain,
        a_halves=a_halves,
        b_halves=b_halves,
        nval_can_be_zero=nval_can_be_zero,
        ds_rate=ds_rate,
    )
    if not do_store:
        return res
    if a_halves == 2 and b_halves == 2:
        _store_quadrants(
            store_c, res[0], res[1], res[2], res[3], base_row, base_col, lds_block_m, lds_block_n
        )
    else:
        # Boundary tile: skipped rows/cols lie outside StoreC's clamp, so dropping their stores is a no-op.
        for ah in range_constexpr(a_halves):
            for bh in range_constexpr(b_halves):
                store_c.store(
                    res[ah * b_halves + bh],
                    base_row + ah * lds_block_m,
                    base_col + bh * lds_block_n,
                )
    return res


def _wgrad_pin_here(v):
    """Keep ``v``'s producers in the entry block. The rank is read only inside the plain dispatch
    branch, so the scheduler would sink the offset-table gather past the dispatch test, where a
    4-wave occ=1 workgroup has nothing in flight to hide its latency."""
    return fx.Int32(
        _llvm.inline_asm(
            ir.Type.parse("i32"),
            [arith._to_raw(v)],
            "; pin: keep the producer ahead of the dispatch branch",
            "=v,0",
            has_side_effects=True,
        )
    )


def _wave4_do_tile_tn(
    t,
    *,
    TOTAL,
    num_xcd,
    G,
    TILES_PER_GROUP,
    N_BLOCKS_M,
    N_BLOCKS_N,
    group_m,
    group_n,
    go_div,
    gl_div,
    BLOCK_K,
    BLOCK_M,
    BLOCK_N,
    OUT_M,
    OUT_N,
    F8_IR_t,
    N_TILES_A,
    N_TILES_B,
    N_ACCUMS,
    N_LDS_STEPS_A,
    N_LDS_STEPS_B,
    _CS,
    N_WAVES,
    cbsz,
    blgp,
    LDS_BLOCK_M,
    LDS_BLOCK_N,
    vmcnt_hint,
    _out_ty,
    gl_off_a,
    gl_off_b,
    A,
    B,
    C,
    A_scale,
    B_scale,
    wave_id,
    wave_m,
    wave_n,
    lds,
    _cm,
    _cn,
    tile_rot=0,
    xcd_aff=None,
    xcd_rot=False,
    a_halves=2,
    b_halves=2,
    a_width=None,
    b_width=None,
    swap_n=False,
    col_safe=False,
    split_kb0=None,
    split_kbe=None,
    band_row=None,
    fold_band=None,
    bounds=None,
    beta_is_one=False,
    tile_mn=None,
    WS=None,
    C_M=None,
    C_N=None,
    ds_rate=3,
):
    # C's extents per group, C_M x C_N: OUT_M x OUT_N unless the caller gives others.
    if C_M is None:
        C_M = OUT_M
    if C_N is None:
        C_N = OUT_N
    if tile_mn is None:
        tt = xcd_remap_pid(t, TOTAL, num_xcd)
        group_idx, block_m, block_n = _wgrad_block_mn(
            tt,
            G,
            TILES_PER_GROUP,
            N_BLOCKS_M,
            N_BLOCKS_N,
            group_m,
            group_n,
            False,
            tile_rot,
            xcd_aff,
            xcd_rot,
        )
    else:
        group_idx, block_m, block_n = tile_mn
    group_idx = _readfirstlane_i32(group_idx)
    block_m = _readfirstlane_i32(block_m)
    block_n = _readfirstlane_i32(block_n)
    if bounds is None:
        m_start = _readfirstlane_i32(_load_go(go_div, group_idx))
        m_end = _readfirstlane_i32(m_start + _load_go(gl_div, group_idx))
    else:
        # The dispatch already holds the row range in SGPRs; reuse it instead of a vector reload.
        m_start, m_end = (_readfirstlane_i32(v) for v in bounds)
    mg = _readfirstlane_i32(m_end - m_start)
    k_iters = ceildiv(mg, BLOCK_K)
    store_base = None
    assert split_kb0 is None or not swap_n, "deep-K slicing is incompatible with the swap_n body"
    assert fold_band is None or (split_kb0 is not None and not beta_is_one), "the in-GEMM fold rides a slice"
    if split_kb0 is not None:
        # Deep-K token split: this work item owns one piece of its own group. The leading piece
        # (band_row < 0) keeps C and the row origin; a later one shifts the origin by its own kb0 and
        # banks its partial in scratch band band_row, summed back by the reduce pass. Own rows only.
        m_off = fx.Int32(split_kb0) * fx.Int32(BLOCK_K)
        m_start = _readfirstlane_i32(m_start + m_off)
        mg = _readfirstlane_i32(mg - m_off)
        k_iters = fx.Int32(_readfirstlane_i32(fx.Int32(split_kbe) - fx.Int32(split_kb0)))
        # The band offset rides on the SRD base, not the row index, so row addressing matches the
        # unsliced store (no split scalar chain in front of every store address).
        _shift = _readfirstlane_i32(fx.Int32(band_row) - fx.Int32(group_idx) * fx.Int32(C_M))
        _obytes = 4 if _out_ty is fx.Float32 else 2  # WS bands match C's dtype/width (fp32 when fused)
        # band_row < 0: the leading piece (K from 0) owns C; later pieces bank into WS.
        store_base = arith.select(
            fx.Int32(band_row) >= fx.Int32(0),
            _buffer_ops.extract_base_index(WS)
            + arith.index_cast(T.index, _shift) * arith.index(C_N * _obytes),
            _buffer_ops.extract_base_index(C),
        )
    # main loop takes the largest multiple of 6; the remainder (0..5) is the in-asm fused tail.
    n6 = (k_iters // 6) * 6
    nval_main = _readfirstlane_i32(n6)
    tail_k_u = _readfirstlane_i32(k_iters - n6)  # raw 0..5, for the in-asm fused tail

    bm_off = block_m * BLOCK_M
    bn_off = block_n * BLOCK_N
    # swap_n (square half-N boundary tiles): B feeds the a-side and A the b-side so the short N
    # takes the a_halves=1 drop; the fragment is stored transposed.
    baseA = arith.index_cast(T.index, m_start) * arith.index(OUT_M) + arith.index_cast(T.index, bm_off)
    nrecA = arith.maxsi(
        arith.index_cast(T.index, mg) * arith.index(OUT_M) - arith.index_cast(T.index, bm_off),
        arith.index(0),
    )
    baseB = arith.index_cast(T.index, m_start) * arith.index(OUT_N) + arith.index_cast(T.index, bn_off)
    nrecB = arith.maxsi(
        arith.index_cast(T.index, mg) * arith.index(OUT_N) - arith.index_cast(T.index, bn_off),
        arith.index(0),
    )
    if swap_n:
        a_op, b_op = B, A
        a_base, a_nrec, b_base, b_nrec = baseB, nrecB, baseA, nrecA
        a_wave, b_wave = wave_n, wave_m
        c_m_body, c_n_body = _cn, _cm  # a-side(B) K-stride=OUT_N, b-side(A) K-stride=OUT_M
        base_row = bn_off + wave_n * (N_TILES_A * 16)  # a-side -> N origin
        base_col = group_idx * C_M + bm_off + wave_m * (N_TILES_B * 16)  # b-side -> M origin
    else:
        a_op, b_op = A, B
        a_base, a_nrec, b_base, b_nrec = baseA, nrecA, baseB, nrecB
        a_wave, b_wave = wave_m, wave_n
        c_m_body, c_n_body = _cm, _cn
        base_row = group_idx * C_M + bm_off + wave_m * (N_TILES_A * 16)  # C row origin
        base_col = bn_off + wave_n * (N_TILES_B * 16)

    gA = make_fp8_buffer_tensor_rebased(a_op, F8_IR_t, a_base, a_nrec)
    gB = make_fp8_buffer_tensor_rebased(b_op, F8_IR_t, b_base, b_nrec)
    a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
    b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

    mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
    mfma._do_mma = lambda _a, _b, _c: asm_mma_do(_a, _b, _c, mode="2", cbsz=cbsz, blgp=blgp)

    # wave bank-swizzle on (matches gl_off_a/b wswz in the kernel body).
    _wswz = True
    a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id, chunk_stride=_CS)
    b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id, chunk_stride=_CS)
    a_s2r = S2RLoaderTr(
        a_wave,
        N_TILES_A,
        N_TILES_A * 16,
        inline_asm=True,
        vmcnt_hint=vmcnt_hint,
        n_waves=N_WAVES,
        chunk_stride=_CS,
        width=LDS_BLOCK_M if a_width is None else a_width,
        wswz=_wswz,
    )
    b_s2r = S2RLoaderTr(
        b_wave,
        N_TILES_B,
        N_TILES_B * 16,
        inline_asm=True,
        vmcnt_hint=vmcnt_hint,
        n_waves=N_WAVES,
        chunk_stride=_CS,
        width=LDS_BLOCK_N if b_width is None else b_width,
        wswz=_wswz,
    )

    _c_rows = (group_idx + 1) * C_M
    _row_n = col_safe and not swap_n and _out_ty is fx.BFloat16 and N_TILES_B % 2 == 0
    if const_expr(not _row_n):
        _store_cls = StoreCPerTensor
    else:
        _store_cls = StoreCPerTensorRowN
    store_c = _store_cls(
        A_scale,
        B_scale,
        C,
        _c_rows,
        fx.Int32(C_N),
        mfma.idx,
        N_TILES_A,
        N_TILES_B,
        _out_ty,
        trans=swap_n,
        col_safe=col_safe and not swap_n,
        c_base=store_base,
        beta_is_one=beta_is_one or fold_band is not None,
        accum_mask=(fx.Int32(band_row) < fx.Int32(0)) if (beta_is_one and split_kb0 is not None) else None,
        # In-GEMM fold: the leading piece adds its group's first scratch band via the beta=1
        # read-back, so the reduce pass skips this tile. A row bound of 0 reads zero records.
        rd_base=_buffer_ops.extract_base_index(WS) if fold_band is not None else None,
        rd_shift=(
            _readfirstlane_i32(fold_band[0] - group_idx * fx.Int32(C_M)) if fold_band is not None else None
        ),
        rd_rows=fold_band[1] if fold_band is not None else None,
    )
    if const_expr(store_c.accum_mask is not None):
        # The accumulate mask is wave-uniform, so it rides the read-back descriptor (zero records read 0).
        store_c.rd_rows = arith.select(
            store_c.accum_mask,
            store_c.c_rows if store_c.rd_rows is None else store_c.rd_rows,
            fx.Int32(0),
        )
        store_c.accum_mask = None
    _common = dict(
        a_g2s=a_g2s,
        b_g2s=b_g2s,
        a_s2r=a_s2r,
        b_s2r=b_s2r,
        lds=lds,
        gl_off_a=gl_off_a,
        gl_off_b=gl_off_b,
        A=a_op,
        B=b_op,
        a_base=a_base,
        b_base=b_base,
        a_nrec=a_nrec,
        b_nrec=b_nrec,
        c_n=c_n_body,
        c_m=c_m_body,
        wave_id=wave_id,
        mfma=mfma,
        store_c=store_c,
        nta=N_TILES_A,
        ntb=N_TILES_B,
        n_accums=N_ACCUMS,
        nsa=N_LDS_STEPS_A,
        nsb=N_LDS_STEPS_B,
        block_k=BLOCK_K,
        cs=_CS,
        nw=N_WAVES,
        cbsz=cbsz,
        blgp=blgp,
        base_row=base_row,
        base_col=base_col,
        lds_block_m=LDS_BLOCK_M,
        lds_block_n=LDS_BLOCK_N,
        ds_rate=ds_rate,
    )

    _b0x = lds.B_lds_extra_0
    _wholeloop_tile_3buf(
        **_common,
        nval=nval_main,
        do_store=True,
        tail_nval=tail_k_u,
        b0_extra_buf=_b0x,
        a_halves=a_halves,
        b_halves=b_halves,
        nval_can_be_zero=True,  # variable-K: groups with k_iters<6 run tail-only
    )


def _make_wave4_smem(*, a_lds_size, b_lds_size, cshuf_ty, cshuf_n):
    """Build the 4-wave SharedStorage @fx.struct. Field ORDER fixes LDS offsets and is
    POOL-MAJOR (a pool's buffers consecutive and equal-size) so the whole-loop addresses every
    buffer off one register set plus a ds_read immediate (see _wholeloop_asm_3buf.ds_line)."""
    F8 = fx.Float8E4M3FN
    ann = {
        "A_lds_cur_0": fx.Array[F8, a_lds_size, 16],
        "A_lds_next_0": fx.Array[F8, a_lds_size, 16],
        "A_lds_cur_1": fx.Array[F8, a_lds_size, 16],
        "A_lds_next_1": fx.Array[F8, a_lds_size, 16],
        "B_lds_cur_0": fx.Array[F8, b_lds_size, 16],
        "B_lds_next_0": fx.Array[F8, b_lds_size, 16],
        "B_lds_extra_0": fx.Array[F8, b_lds_size, 16],
        "B_lds_cur_1": fx.Array[F8, b_lds_size, 16],
        "B_lds_next_1": fx.Array[F8, b_lds_size, 16],
        "B_lds_extra_1": fx.Array[F8, b_lds_size, 16],
        "C_lds_shuffle": fx.Array[cshuf_ty, cshuf_n, 16],
    }
    return fx.struct(type("SharedStorage", (), {"__annotations__": ann}))


_Wave4Geometry = namedtuple(
    "_Wave4Geometry",
    "N_WAVES N_TILES_A N_TILES_B N_ACCUMS LDS_BLOCK_M LDS_BLOCK_N "
    "N_LDS_STEPS_A N_LDS_STEPS_B N_LDS_ROUNDS a_lds_size b_lds_size EPI_PAD cshuf_n cshuf_ty",
)


def _wave4_geometry(*, block_m, block_n, block_k, cs, csa, out_fp16, out_fp32=False):
    """Derived 4-wave tile/LDS geometry shared by both grouped factories. ``csa``/``cs`` are the
    A/B LDS column strides; EPI_PAD keeps the CShuffle epilogue LDS-bank-conflict-free. fp32
    doubles the staging width, so EPI_PAD drops to 0 to keep C staging in one A buffer."""
    n_waves = 4
    n_tiles_a = block_m // 64
    n_tiles_b = block_n // 64
    lds_block_m = block_m // 2
    lds_block_n = block_n // 2
    n_lds_steps_a = (lds_block_m * block_k) // (256 * 16)
    n_lds_steps_b = (lds_block_n * block_k) // (256 * 16)
    epi_pad = 0 if out_fp32 else 4
    return _Wave4Geometry(
        N_WAVES=n_waves,
        N_TILES_A=n_tiles_a,
        N_TILES_B=n_tiles_b,
        N_ACCUMS=n_tiles_a * n_tiles_b,
        LDS_BLOCK_M=lds_block_m,
        LDS_BLOCK_N=lds_block_n,
        N_LDS_STEPS_A=n_lds_steps_a,
        N_LDS_STEPS_B=n_lds_steps_b,
        N_LDS_ROUNDS=max(n_lds_steps_a, n_lds_steps_b),
        a_lds_size=(lds_block_m * block_k) // 1024 * csa,
        b_lds_size=(lds_block_n * block_k) // 1024 * cs,
        EPI_PAD=epi_pad,
        cshuf_n=n_waves * 16 * (n_tiles_b * 16 + epi_pad),
        cshuf_ty=fx.Float32 if out_fp32 else (fx.Float16 if out_fp16 else fx.BFloat16),
    )


# Deep-K wgrad split: a group deep in its own K is cut into equal pieces, whatever the distribution.
_WGRAD_WAVE = 64  # the [G+1] offset table a head id scans must fit one wave

_WGRAD_SPLIT_NB = 8  # max token chunks the contraction length is cut into (chunk = ktot/NB K-blocks)

_WGRAD_SPLIT_NB_MIN = 2  # shallowest split that still has an interior boundary; NB=1 is the no-op

_WGRAD_SPLIT_FILL = 4  # device fills below which a launch is starved and buys the deepest split

_WGRAD_SPLIT_FIRE = 3  # cut bar (half-chunks of own K): only a group starving the CUs is cut

_WGRAD_SPLIT_HOLD = 1  # promote bar: reorder tiles to head ids without banking; kept below FIRE

_WGRAD_SPLIT_KMIN = 6  # K-blocks a chunk must keep (the whole-loop fused-tail floor)

_WGRAD_TIER_BARS = ()

_WGRAD_DEEP_FIRST = 1

_WGRAD_ORD_CAP = 1 << 24

_WGRAD_RED_JS = 2  # live groups the latency-bound fold walks in parallel

_WGRAD_RED_WPT = 8  # reduce WGs per sliced tile

_WGRAD_RED_VEC = 8  # out_ty elements (128b) each reduce lane moves per pass

_WGRAD_ZERO_JS = 4  # empty groups the zero pass walks in parallel; pow2 (the id splits by shift/mask)

_WGRAD_ZERO_PPW = 3  # contiguous 256-thread passes one zero-fill workgroup streams per empty group

_WGRAD_HAND_AUX = 1  # sc0 on the handoff flag: poll past L1, and producer/consumer share an XCD L2

_WGRAD_HEAD_HW = (2, 3)  # (h, w) rectangle a split piece's XCD class walks; None reuses the tile band

_WGRAD_HEAD_ROT = True  # rotate which run an XCD class takes by the group index (edge-tile balance)


def _wgrad_flag_rows(ntiles, out_n, elem_bytes=2):
    """Scratch rows the in-GEMM fold's i32 handoff flags occupy, one slot per (group, tile)."""
    return ceildiv(ntiles * 4, out_n * elem_bytes)


def _wgrad_split_head_ids(tiles_per_group, total, ncu, nb, nxcd=_WGRAD_XCD_HW):
    """Slice-head dispatch ids for ``nb``, matching ``compile_grouped_tn_wgrad_4wave``.
    Must be ``<= total`` so the head fits one grid-stride turn; otherwise the 4-wave
    factory asserts and the pick falls through to masked."""
    if nb <= 1:
        return 0
    sp_a = (nb - 1) * tiles_per_group
    sp_2x = ceildiv(2 * sp_a, nxcd) * nxcd
    sp_lead = sp_a if tiles_per_group < ncu and sp_2x <= total else 0
    return ceildiv(sp_a + sp_lead, nxcd) * nxcd


def _wgrad_split_geom(tiles_per_group, total, ncu):
    """Compile-time deep-K split geometry ``(NB, BANDS, FIRE, HOLD)`` shared by factory and host
    entry: NB token chunks, BANDS = NB-1 scratch bands, FIRE/HOLD the cut/promote bars. NB == 1
    disables the path. Static shape only (tiles per group vs CUs); never inspects the distribution."""
    if total <= ncu or ncu <= 0 or tiles_per_group <= 0:
        return 1, 0, 0, 0
    if total // tiles_per_group + 1 > _WGRAD_WAVE:  # offset-table scan must fit one wave
        return 1, 0, 0, 0
    starved = total < _WGRAD_SPLIT_FILL * ncu
    nb = _WGRAD_SPLIT_NB if starved else _WGRAD_SPLIT_NB_MIN
    # With few local experts (e.g. G=4) a deep NB's slice head exceeds G*tiles; halve until it fits.
    while nb > 1 and _wgrad_split_head_ids(tiles_per_group, total, ncu, nb) > total:
        nb //= 2
    if nb <= 1:
        return 1, 0, 0, 0
    return nb, nb - 1, _WGRAD_SPLIT_FIRE, _WGRAD_SPLIT_HOLD


def _wgrad_go_read(rsrc, i):
    """Entry ``i`` of the int64 [G+1] offset table (low word at i32 element 2*i) on the SCALAR path.
    s_buffer_load lands in an SGPR under lgkmcnt, which makes the deep-K rule affordable; a per-lane
    gather instead drains vmcnt or keeps a VGPR live across the MAC loop."""
    return _sload_i32(rsrc, 2 * i)


def _wgrad_chunk_geom(m_total, BLOCK_K, NB):
    """``(CHD, CHR)``: the global token-chunk grid, CHD the chunk width in K-blocks (contraction
    length over NB, floored at the fused-tail minimum) and CHR the same in rows. Derived from
    ``m_total`` (a shape), never from the token distribution."""
    ktot = ceildiv_pow2(m_total, BLOCK_K)
    ch = ceildiv_pow2(ktot, NB)
    chd = arith.select(ch > fx.Int32(_WGRAD_SPLIT_KMIN), ch, fx.Int32(_WGRAD_SPLIT_KMIN))
    return chd, fx.Int32(chd) * fx.Int32(BLOCK_K)


def _wgrad_chunk_of(off, chr_, NB, uni=True):
    """Token chunk holding global row ``off`` (``off // CHR`` saturated at the last chunk), as NB-1
    compares so GEMM and fold re-derive chunk indices identically and cheaply on the scalar path.
    ``uni=False`` keeps it per-lane for the fold's one-lane-per-group enumeration."""
    c0 = fx.Int32(0)
    for c in range_constexpr(1, NB):
        c0 = c0 + fx.Int32(arith.select(off >= fx.Int32(c) * chr_, fx.Int32(1), fx.Int32(0)))
    return _readfirstlane_i32(c0) if uni else c0


def _wgrad_fire_bar(chd, FIRE):
    """K-blocks of its own K a group must hold to be cut: FIRE half-chunks, folded at trace time."""
    return fx.Int32(FIRE // 2) * chd if FIRE % 2 == 0 else (fx.Int32(FIRE) * chd) // fx.Int32(2)


def _wgrad_split_pieces(r0, r1, chr_, NB, LEAD, uni=True):
    """``(c0, np)`` for the group spanning rows ``[r0, r1)``: the chunk it starts in and how many
    work items the head id space hands it (one per interior boundary, plus ``LEAD``). The pieces
    are its own K cut into np equal slices, so the longest atom is kg/np, not the fixed grid's."""
    c0 = _wgrad_chunk_of(r0, chr_, NB, uni=uni)
    return c0, _wgrad_chunk_of(r1 - fx.Int32(1), chr_, NB, uni=uni) - c0 + fx.Int32(LEAD)


def _wgrad_is_cut(np_, kg, chd, FIRE, HOLD, LEAD):
    """``(held, cut)`` off the piece count ``np_`` and the group's own K. HELD iff a boundary falls
    inside and it clears the promote bar (head ids own it); CUT iff it also clears the FIRE bar and
    the id space gives it more than one piece. Every side re-derives the split from these two."""
    held = arith.andi(np_ > fx.Int32(LEAD), kg >= _wgrad_fire_bar(chd, HOLD))
    return held, arith.andi(arith.andi(kg >= _wgrad_fire_bar(chd, FIRE), np_ >= fx.Int32(2)), held)


def _wgrad_bnd_tiles(rem, waves, n_tiles, quantum=1):
    """MFMA tiles per wave a boundary body needs to cover ``rem`` valid rows/cols of the last block,
    the wgrad twin of the NT kernel's ``_bnd_ntb``. Drops tiles the remainder never reaches; rem=0
    keeps the full half. ``quantum`` rounds up to that side's MFMA emit-order blocking factor."""
    if rem <= 0:
        return n_tiles
    t = -(-min(n_tiles, -(-rem // (waves * 16))) // quantum) * quantum
    return min(n_tiles, t)


def compile_grouped_tn_wgrad_4wave(
    *,
    OUT_M: int,
    OUT_N: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    num_xcd: int = 8,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
    group_m: int = 0,
    group_n: int = 0,
    xcd_aff: bool = False,
    xcd_rot: bool = True,
    vmcnt_hint: int = 2,
    cap_cu: int = -1,
    half_bnd: int = -1,
    split_k: bool = True,
    beta_is_one: bool = False,
    out_fp32: bool = False,  # C is fp32 (fused bgrad-accum target); scalar store is fp32-aware
    ds_rate: int = 3,
):
    """4-wave (occ=1) grouped TN wgrad dW[g]=A[g]^T@B[g], variable-K per group. 256x256
    whole-loop bare-asm body: runtime nval (floored to x6) + in-asm fused tail; partial
    K-blocks zeroed by per-group SRD num_records clamp. C=[G*OUT_M, OUT_N]."""

    BLOCK_K = 128
    # BLOCK_N=128 is unsupported: ds_read_b64_tr_b8 at that width gives a wrong (finite) result.
    assert BLOCK_M == 256 and BLOCK_N == 256, "4-wave grouped wgrad is 256x256-only"
    assert G >= 1
    # 2-pool (both B pools 3-buffered) + scalar store; _CS=1024 fits 10 buffers.
    _CS = 1024
    # geo.cshuf_n bakes EPI_PAD=4 (row_pad=4 at the StoreCPerTensorCShuffle call sites).
    _geo = _wave4_geometry(
        block_m=BLOCK_M,
        block_n=BLOCK_N,
        block_k=BLOCK_K,
        cs=_CS,
        csa=_CS,
        out_fp16=out_fp16,
        out_fp32=out_fp32,
    )
    N_WAVES = _geo.N_WAVES
    N_TILES_A = _geo.N_TILES_A
    N_TILES_B = _geo.N_TILES_B
    LDS_BLOCK_M = _geo.LDS_BLOCK_M
    LDS_BLOCK_N = _geo.LDS_BLOCK_N
    N_LDS_STEPS_A = _geo.N_LDS_STEPS_A
    N_LDS_STEPS_B = _geo.N_LDS_STEPS_B
    N_LDS_ROUNDS = _geo.N_LDS_ROUNDS
    a_lds_size = _geo.a_lds_size
    b_lds_size = _geo.b_lds_size
    _cshuf_ty = _geo.cshuf_ty
    _C_M, _C_N = OUT_M, OUT_N  # the extents of one group's C
    N_BLOCKS_M = (_C_M + BLOCK_M - 1) // BLOCK_M
    N_BLOCKS_N = (_C_N + BLOCK_N - 1) // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
    TOTAL = G * TILES_PER_GROUP
    _NCU = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    # (group_m, group_n) are the XCD-affine (h, w) under xcd_aff, carrying their own class rotation
    # (_XCD_ROT) instead of the band maps' tile_rot. The super-block spans ONE group so every XCD
    # holds the same fraction of every group's K -- loads stay equal under ANY token split.
    _XCD_GP, _XCD_K = 1, _WGRAD_XCD_HW
    _XCD_AFF = (group_m, group_n, _XCD_GP) if xcd_aff else None
    _XCD_ROT = _XCD_AFF is not None and xcd_rot and _wgrad_xcd_rot_ok(TILES_PER_GROUP, _XCD_GP)
    if _XCD_AFF is not None:
        assert num_xcd <= 1, "xcd_aff assumes the hardware bid % 8 XCD split, not a pid remap"
        assert (
            _wgrad_xcd_aff_geom(N_BLOCKS_M, N_BLOCKS_N, TILES_PER_GROUP, _XCD_K) is not None
            and N_BLOCKS_M % group_m == 0
            and N_BLOCKS_N % group_n == 0
            and group_m * group_n <= TILES_PER_GROUP // _XCD_K
        ), f"bad xcd_aff geometry ({group_m},{group_n}) for {N_BLOCKS_M}x{N_BLOCKS_N}"
    _TILE_ROT = 0 if _XCD_AFF is not None else (_WG_TILE_ROT if TILES_PER_GROUP > _WG_TILE_ROT else 0)
    # Split pieces run the plain map over one group (gp=1) and get their own tile->XCD rectangle;
    # the band tuned for plain tiles does not suit them.
    _HEAD_HW = _WGRAD_HEAD_HW or (group_m, group_n)
    if N_BLOCKS_M % _HEAD_HW[0] or N_BLOCKS_N % _HEAD_HW[1] or TILES_PER_GROUP % (_HEAD_HW[0] * _HEAD_HW[1]):
        _HEAD_HW = (group_m, group_n)  # the override must tile the grid; otherwise keep the band
    _HEAD_AFF = (*_HEAD_HW, 1) if _XCD_AFF is not None else None
    _HEAD_ROT = _HEAD_AFF is not None and _WGRAD_HEAD_ROT and _wgrad_xcd_rot_ok(TILES_PER_GROUP, 1)
    # The boundary bodies drop a short last block's masked MFMA, but a cheap tile frees its CU
    # early and desyncs the L2-slab phase cohorts (no resync at occ=1) -- pays off shallow, not
    # deep. M side stays behind the launch-depth gate, N behind the cost gate. half_bnd: 1=M, 2=N.
    _BND_GATED = half_bnd < 0 and TOTAL >= _WGRAD_AFF_ROUNDS * _NCU
    _BND_MASK = 3 if half_bnd < 0 else half_bnd
    _HALF_M = bool(_BND_MASK & 1) and not _BND_GATED and 0 < _C_M % BLOCK_M <= BLOCK_M // 2
    _WAVE_N = BLOCK_N // LDS_BLOCK_N
    _N_REM = _C_N % BLOCK_N if 0 < _C_N % BLOCK_N <= LDS_BLOCK_N else 0
    # The short N body drops _BND_COLS columns off one N-block, buying that fraction of MFMA
    # against a phase cost ~1/_WGRAD_BND_PHASE_INV of the wall. Enable when the MFMA saved beats
    # that cost (deep); shallow, the cost is off the wall (see _HALF_M).
    _BND_COLS = BLOCK_N - _wgrad_bnd_tiles(_N_REM, _WAVE_N, N_TILES_B) * _WAVE_N * 16
    _HALF_N = (
        bool(_BND_MASK & 2)
        and _N_REM > 0
        and (not _BND_GATED or _BND_COLS * _WGRAD_BND_PHASE_INV > N_BLOCKS_N * BLOCK_N)
    )
    _BND_NTB = _wgrad_bnd_tiles(_N_REM if _HALF_N else 0, _WAVE_N, N_TILES_B)
    _WAVE_M = BLOCK_M // LDS_BLOCK_M
    _M_REM = _C_M % BLOCK_M if 0 < _C_M % BLOCK_M <= LDS_BLOCK_M else 0
    _BND_NTA = _wgrad_bnd_tiles(_M_REM if _HALF_M else 0, _WAVE_M, N_TILES_A, quantum=2)
    _BND_WM = LDS_BLOCK_M // 2
    _BND_A_NARROW = _HALF_M and _BND_NTA * _WAVE_M * 16 <= _BND_WM and (_BND_WM * BLOCK_K) % (256 * 16) == 0
    _BND_NSA = (_BND_WM * BLOCK_K) // (256 * 16) if _BND_A_NARROW else N_LDS_STEPS_A
    _BND_WN = LDS_BLOCK_N // 2
    _BND_B_NARROW = _HALF_N and _BND_NTB * _WAVE_N * 16 <= _BND_WN and (_BND_WN * BLOCK_K) % (256 * 16) == 0
    _BND_NSB = (_BND_WN * BLOCK_K) // (256 * 16) if _BND_B_NARROW else N_LDS_STEPS_B
    # Every stored column is < _C_N at compile time, so the epilogue per-element OOB select is dead.
    _COL_SAFE = (_C_N % BLOCK_N == 0) or (_HALF_N and _BND_NTB * _WAVE_N * 16 == _C_N % BLOCK_N)
    # Deep-K split geometry, independent of the tile map and the chosen candidate: a slice brings its
    # own group index and a plain in-group block position, so the host scratch and every candidate
    # agree on bands.
    _NB, _SP_BANDS, _FIRE, _HOLD = (
        _wgrad_split_geom(TILES_PER_GROUP, TOTAL, _NCU) if split_k else (1, 0, 0, 0)
    )
    _SPLIT = _NB > 1
    # One dispatch id per (chunk boundary, in-group block), AHEAD of the plain tile ids since a chunk
    # is the longest atom; padded to the XCD count so a plain tile keeps its unsplit XCD class.
    _SP_A = (_NB - 1) * TILES_PER_GROUP if _SPLIT else 0
    _SP_2X = ceildiv(2 * _SP_A, _WGRAD_XCD_HW) * _WGRAD_XCD_HW
    _SP_LEAD = _SP_A if _SPLIT and TILES_PER_GROUP < _NCU and _SP_2X <= TOTAL else 0
    _LEAD_PC = 1 if _SP_LEAD else 0  # work items a cut group gets beyond its interior boundaries
    _SP_SPS = _SP_A + _SP_LEAD
    _SP_HEAD = ceildiv(_SP_SPS, _WGRAD_XCD_HW) * _WGRAD_XCD_HW if _SPLIT else 0
    _GRID_EXT = _SP_HEAD + TOTAL
    assert _SP_HEAD <= TOTAL, "slice head must fit one grid-stride turn"
    _PLAIN_ROT = min(_SP_2X, TOTAL) if _SPLIT else 0
    _ONE_TURN = cap_cu <= 0  # grid covers the id space: one tile id per workgroup
    # In-GEMM fold: a cut group's LEADING piece folds its first peer band into its own accumulators
    # via the beta=1 read-back, dropping that tile's HBM round trip to one band read in the epilogue.
    # Preconditions (compile time): lead ids rank ABOVE every boundary id (_SP_LEAD) so a consumer
    # never dispatches before its producer -- with _ONE_TURN that makes the spin deadlock-free; and
    # their id distance is an XCD-count multiple, so producer/consumer share an L2 (no writeback).
    _FUSE = _SPLIT and _ONE_TURN and bool(_SP_LEAD) and _SP_A % _WGRAD_XCD_HW == 0 and not beta_is_one
    _FLAG_N = TOTAL  # one slot per (group, in-group block)
    # The flags sit past the last band; the host sizes the scratch off the same C extents.
    _FLAG_OFF = _SP_BANDS * _C_M * _C_N * (4 if out_fp32 else 2)
    _TIER = bool(_WGRAD_TIER_BARS) and _SPLIT and _ONE_TURN and TOTAL % _WGRAD_XCD_HW == 0
    _PLAIN_GRID = (len(_WGRAD_TIER_BARS) + 1) * TOTAL if _TIER else TOTAL
    # Deep-first dispatch order; _ORD_ROT maps segment order to dispatch order so the seam does not
    # strand the deepest group.
    _ORD = _WGRAD_DEEP_FIRST if (_SPLIT and G > 1) else 0
    _ORD_ROT = ((TOTAL - _PLAIN_ROT) // TILES_PER_GROUP) % G if _ORD else 0
    _ORD_PIN = True
    _HEAD_TAIL = _SPLIT and _ONE_TURN and not _FUSE and TOTAL >= _WGRAD_SPLIT_FILL * _NCU
    _PL_OFF, _HD_OFF = (0, _PLAIN_GRID) if _HEAD_TAIL else (_SP_HEAD, 0)
    # Reduce: one workgroup covers BLOCK_M//_WGRAD_RED_WPT rows x BLOCK_N cols of a sliced tile. Its
    # id space is (tile, sub) only; banked chunks are walked inside the workgroup, so the grid does
    # not grow with NB.
    _RED_VEC = _WGRAD_RED_VEC // 2 if out_fp32 else _WGRAD_RED_VEC  # fp32 halves the dwordx4 store vector
    _RED_ROWS = BLOCK_M // _WGRAD_RED_WPT
    _RED_LPR = BLOCK_N // _RED_VEC  # lanes spanning one tile row
    _RED_RPP = 256 // _RED_LPR  # rows one 256-thread pass covers
    _RED_L2WPT = _WGRAD_RED_WPT.bit_length() - 1
    _RED_JS = max(1, min(_WGRAD_RED_JS, G))
    _RED_GRID = max(1, TILES_PER_GROUP * _WGRAD_RED_WPT * _RED_JS)
    # An empty group's C is zero-filled by the fold pass instead of GEMM tiles (no MFMA to hide the
    # stores under: ~0.27 vs 0.17 us/MB roofline), walking the contiguous slice flat in 1KB runs.
    # beta=1 must leave empty rows untouched, so it keeps them in-GEMM.
    _ZERO = _SPLIT and not beta_is_one
    _Z_PASS = 256 * _RED_VEC  # C elements one 256-thread pass writes, contiguous
    _ZSTRIPE = ceildiv(ceildiv(_C_M * _C_N, _Z_PASS), _WGRAD_ZERO_PPW)
    _ZJS = min(_WGRAD_ZERO_JS, 1 << (G.bit_length() - 1))
    _ZJS_L2 = _ZJS.bit_length() - 1
    _ZERO_GRID = _ZSTRIPE * _ZJS if _ZERO else 0
    # With the in-GEMM fold, the reduce ids are empty when groups split in two, so they share the
    # zero pass's workgroups via the grid-stride loop.
    _RED_LAUNCH = max(_RED_GRID, _ZERO_GRID) if (_FUSE and _ZERO) else _RED_GRID + _ZERO_GRID
    assert not _ZERO or _ZJS == 1 << _ZJS_L2, "the zero pass splits its id by shift/mask"
    assert not _SPLIT or (
        _WGRAD_RED_WPT & (_WGRAD_RED_WPT - 1) == 0 and _RED_ROWS % _RED_RPP == 0 and _C_N % _RED_VEC == 0
    ), "split-K reduce needs a pow2 WPT, row-aligned passes and a vector-aligned C_N"

    # Scalar store shrinks C_lds_shuffle to a stub so the 2nd deferred-write B buffer fits.
    SharedStorage = _make_wave4_smem(
        a_lds_size=a_lds_size,
        b_lds_size=b_lds_size,
        cshuf_ty=_cshuf_ty,
        cshuf_n=16,
    )

    @flyc.kernel(name="kernel_grouped_tn_wgrad_4wave", known_block_size=[256, 1, 1])
    def kernel_grouped_tn_wgrad_4wave(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        group_lens: fx.Tensor,  # int32 view of int64 [G]: entry g is the low word at i32[2*g]
        WS: fx.Tensor,
        m_total: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float32 if out_fp32 else (fx.Float16 if out_fp16 else fx.BFloat16)
        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))
        gl = fx.rocdl.make_buffer_tensor(group_lens, max_size=False, num_records_bytes=G * 8)
        gl_div = fx.logical_divide(gl, fx.make_layout(1, 1))
        if const_expr(_SPLIT):
            go_rs = _buffer_ops.create_buffer_resource(
                group_offs, max_size=False, num_records_bytes=(G + 1) * 8
            )
            gl_rs = _buffer_ops.create_buffer_resource(group_lens, max_size=False, num_records_bytes=G * 8)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x
        nsms = fx.grid_dim.x

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 2
        wave_n = wave_id % 2
        # wave bank-swizzle on (write side; matches S2RLoaderTr wswz).
        gl_off_a = compute_global_swizzle_nn(
            lane_id, wave_id, OUT_M, N_LDS_ROUNDS, width=LDS_BLOCK_M, wswz=True
        )
        gl_off_b = compute_global_swizzle_nn(
            lane_id, wave_id, OUT_N, N_LDS_ROUNDS, width=LDS_BLOCK_N, wswz=True
        )
        if const_expr(_BND_A_NARROW):
            gl_off_a_bnd = compute_global_swizzle_nn(
                lane_id, wave_id, OUT_M, _BND_NSA, width=_BND_WM, wswz=True
            )
        if const_expr(_BND_B_NARROW):
            gl_off_b_bnd = compute_global_swizzle_nn(
                lane_id, wave_id, OUT_N, _BND_NSB, width=_BND_WN, wswz=True
            )
        _cm = fx.Int32(OUT_M)
        _cn = fx.Int32(OUT_N)
        _gt = None

        def _do_tile_3buf(
            t,
            tile_a_halves,
            tile_b_halves,
            tile_swap_n=False,
            split_kb0=None,
            split_kbe=None,
            band_row=None,
            fold_band=None,
            bounds=None,
            tile_mn=None,
        ):
            _narrow_a = _BND_A_NARROW and tile_a_halves == 1
            _narrow_b = _BND_B_NARROW and tile_b_halves == 1
            _nta = _BND_NTA if tile_a_halves == 1 else N_TILES_A
            _ntb = _BND_NTB if tile_b_halves == 1 else N_TILES_B
            _wave4_do_tile_tn(
                t,
                beta_is_one=beta_is_one,
                TOTAL=TOTAL,
                num_xcd=num_xcd,
                G=G,
                TILES_PER_GROUP=TILES_PER_GROUP,
                N_BLOCKS_M=N_BLOCKS_M,
                N_BLOCKS_N=N_BLOCKS_N,
                group_m=group_m,
                group_n=group_n,
                go_div=go_div,
                gl_div=gl_div,
                BLOCK_K=BLOCK_K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                OUT_M=OUT_M,
                OUT_N=OUT_N,
                F8_IR_t=F8_IR_t,
                ds_rate=ds_rate,
                N_TILES_A=_nta,
                N_TILES_B=_ntb,
                N_ACCUMS=_nta * _ntb,
                N_LDS_STEPS_A=_BND_NSA if _narrow_a else N_LDS_STEPS_A,
                N_LDS_STEPS_B=_BND_NSB if _narrow_b else N_LDS_STEPS_B,
                _CS=_CS,
                N_WAVES=N_WAVES,
                cbsz=cbsz,
                blgp=blgp,
                LDS_BLOCK_M=LDS_BLOCK_M,
                LDS_BLOCK_N=LDS_BLOCK_N,
                vmcnt_hint=vmcnt_hint,
                _out_ty=_out_ty,
                gl_off_a=gl_off_a_bnd if _narrow_a else gl_off_a,
                gl_off_b=gl_off_b_bnd if _narrow_b else gl_off_b,
                a_width=_BND_WM if _narrow_a else None,
                b_width=_BND_WN if _narrow_b else None,
                A=A,
                B=B,
                C=C,
                A_scale=A_scale,
                B_scale=B_scale,
                wave_id=wave_id,
                wave_m=wave_m,
                wave_n=wave_n,
                lds=lds,
                _cm=_cm,
                _cn=_cn,
                tile_rot=_TILE_ROT,
                xcd_aff=_XCD_AFF,
                xcd_rot=_XCD_ROT,
                a_halves=tile_a_halves,
                b_halves=tile_b_halves,
                swap_n=tile_swap_n,
                col_safe=_COL_SAFE,
                split_kb0=split_kb0,
                split_kbe=split_kbe,
                band_row=band_row,
                fold_band=fold_band,
                bounds=bounds,
                tile_mn=tile_mn,
                WS=WS,
                C_M=_C_M,
                C_N=_C_N,
            )

        # The tile id travels as an ARGUMENT and every dynamic branch body holds a CALL only: a
        # dynamic if/else body is rewritten into its own function, so a variable assigned there
        # does not reach a closure called from the same branch (it only re-binds after the if).
        def _emit_tile(t, _sl, _mn=None):
            if const_expr(_HALF_M or _HALF_N):
                if const_expr(_mn is not None):
                    _blk_m, _blk_n = _mn
                else:
                    _tt = xcd_remap_pid(t, TOTAL, num_xcd)
                    _, _blk_m, _blk_n = _wgrad_block_mn(
                        _tt,
                        G,
                        TILES_PER_GROUP,
                        N_BLOCKS_M,
                        N_BLOCKS_N,
                        group_m,
                        group_n,
                        False,
                        _TILE_ROT,
                        _XCD_AFF,
                        _XCD_ROT,
                    )
                if const_expr(_HALF_M and _HALF_N):
                    if _readfirstlane_i32(_blk_m) == fx.Int32(N_BLOCKS_M - 1):
                        if _readfirstlane_i32(_blk_n) == fx.Int32(N_BLOCKS_N - 1):
                            _do_tile_3buf(t, 1, 1, **_sl)
                        else:
                            _do_tile_3buf(t, 1, 2, **_sl)
                    else:
                        if _readfirstlane_i32(_blk_n) == fx.Int32(N_BLOCKS_N - 1):
                            _do_tile_3buf(t, 2, 1, **_sl)
                        else:
                            _do_tile_3buf(t, 2, 2, **_sl)
                elif const_expr(_HALF_M):
                    if _readfirstlane_i32(_blk_m) == fx.Int32(N_BLOCKS_M - 1):
                        _do_tile_3buf(t, 1, 2, **_sl)
                    else:
                        _do_tile_3buf(t, 2, 2, **_sl)
                else:
                    if _readfirstlane_i32(_blk_n) == fx.Int32(N_BLOCKS_N - 1):
                        _do_tile_3buf(t, 2, 1, **_sl)
                    else:
                        _do_tile_3buf(t, 2, 2, **_sl)
            else:
                _do_tile_3buf(t, 2, 2, **_sl)

        if const_expr(_SPLIT):
            # The chunk grid, once on the scalar path, from the contraction length only (no
            # offset-table read).
            _chd, _chr = _wgrad_chunk_geom(m_total, BLOCK_K, _NB)
            _ktot = ceildiv_pow2(m_total, BLOCK_K)
            _tier_bar = [_readfirstlane_i32(udiv(_ktot, d)) for d in _WGRAD_TIER_BARS]
            if const_expr(_ORD):
                # Rank groups by token span in one wave; the tie term keeps equal spans in identity order.
                _span = _lane_tbl_load(gl_rs, lane_id, G, stride=2)[0]
                _span = fx.Int32(
                    arith.select(_span < fx.Int32(_WGRAD_ORD_CAP), _span, fx.Int32(_WGRAD_ORD_CAP))
                )
                _tie = lane_id
                if const_expr(_ORD_ROT):
                    _tie = _tie - fx.Int32(_ORD_ROT)
                    _tie = _tie + arith.select(_tie < fx.Int32(0), fx.Int32(G), fx.Int32(0))
                _key = _span * fx.Int32(_WGRAD_WAVE) + (fx.Int32(_WGRAD_WAVE - 1) - _tie)
                _key = fx.Int32(arith.select(lane_id < fx.Int32(G), _key, fx.Int32(-(1 << 30))))
                _ord = fx.Int32(0)
                for _j in range_constexpr(G):
                    _ord = _ord + fx.Int32(
                        arith.select(_readlane_i32(_key, _j) > _key, fx.Int32(1), fx.Int32(0))
                    )
                if const_expr(_ORD_PIN):
                    _ord = _wgrad_pin_here(_ord)

            def _emit_chunk(d):
                """A head id carries (chunk boundary, in-group block) and runs the piece that boundary
                starts, inverting to its group with a wave-wide offset-table gather. Ids past _SP_A
                form the lead class: same decode, but the piece is the group's leading segment."""
                _cls = d >= fx.Int32(_SP_A)  # lead class

                def _pick(a, b):  # a on the lead class, b on the boundary class
                    return arith.select(_cls, a, b) if const_expr(_SP_LEAD) else b

                _i = _readfirstlane_i32(d - _pick(fx.Int32(_SP_A), fx.Int32(0)))
                _cb = _readfirstlane_i32(udiv(_i, TILES_PER_GROUP))
                _q = _readfirstlane_i32(_i - _cb * fx.Int32(TILES_PER_GROUP))
                _key = _readfirstlane_i32((_cb + fx.Int32(1)) * _chr)
                _tb = _lane_tbl_load(go_rs, lane_id, G + 1, stride=2)[0]
                _tl = _lane_tbl_load(gl_rs, lane_id, G, stride=2)[0]
                _tb = fx.Int32(arith.select(lane_id <= fx.Int32(G), _tb, fx.Int32(0x7FFFFFFF)))
                _gi = _readfirstlane_i32(_wave_count_le_i32(_tb, _key) - fx.Int32(1))
                _r0 = _readfirstlane_i32(_readlane_i32(_tb, _gi))
                # A boundary in the padding after a group's rows lies past _r1: no piece of the group starts there.
                _r1 = _readfirstlane_i32(_r0 + _readlane_i32(_tl, _gi))
                _kg = ceildiv_pow2(_r1 - _r0, BLOCK_K)
                # XCD-affine swizzle over one group on the _HEAD_HW rectangle (row-major would give
                # pieces disjoint operand slabs); rotating by group index spreads edge tiles across XCDs.
                _hq = (_gi * fx.Int32(TILES_PER_GROUP) + _q) if const_expr(_HEAD_ROT) else _q
                _, _mb, _nb = _wgrad_block_mn(
                    _readfirstlane_i32(_hq),
                    1,
                    TILES_PER_GROUP,
                    N_BLOCKS_M,
                    N_BLOCKS_N,
                    group_m,
                    group_n,
                    False,
                    0,
                    _HEAD_AFF,
                    _HEAD_ROT,
                )
                _mb = _readfirstlane_i32(_mb)
                _nb = _readfirstlane_i32(_nb)
                _c0, _np = _wgrad_split_pieces(_r0, _r1, _chr, _NB, _LEAD_PC)
                _np = _readfirstlane_i32(_np)
                _lead = _cb == _c0  # chunk-index test: a group opening on a boundary starts next chunk
                _j = _pick(fx.Int32(0), _readfirstlane_i32(_cb - _c0 + fx.Int32(_LEAD_PC)))
                _held, _cut = _wgrad_is_cut(_np, _kg, _chd, _FIRE, _HOLD, _LEAD_PC)
                _w = _kg
                for _s in range_constexpr(2, _NB + 1):
                    _w = arith.select(_np == fx.Int32(_s), udiv(_kg, _s), _w)
                _w = _readfirstlane_i32(_w)
                # an uncut but held group is carried whole by piece 0; stopping short would drop K
                _kbs = arith.select(_cut, _j * _w, fx.Int32(0))
                _kbe = arith.select(arith.andi(_cut, _j + fx.Int32(1) < _np), (_j + fx.Int32(1)) * _w, _kg)
                _bnd = arith.select(arith.andi(_cut, _j > fx.Int32(0)), _readfirstlane_i32(_cb), fx.Int32(-1))
                _live = arith.andi(
                    arith.andi(_r0 < _key, _key < m_total),
                    arith.andi(arith.ori(arith.andi(_lead, _held), _cut), _j < _np),
                )
                if const_expr(_SP_LEAD):
                    _live = _pick(
                        arith.andi(arith.andi(_lead, _key < m_total), _cut),
                        _live,
                    )
                _kbe = _readfirstlane_i32(_kbe)
                _kbs = _readfirstlane_i32(_kbs)
                if const_expr(_SP_HEAD > _SP_SPS):
                    _live = arith.andi(_live, d < fx.Int32(_SP_SPS))
                _sl = dict(
                    split_kb0=_kbs,
                    split_kbe=_kbe,
                    band_row=_readfirstlane_i32(_bnd * fx.Int32(_C_M)),
                    bounds=(_r0, _r1),
                    tile_mn=(_gi, _mb, _nb),
                )
                if const_expr(_FUSE):
                    # FOLD = the lead piece of a cut group; it adds the band its j==1 peer banks.
                    # PUB = that peer. Both derive the same (group, in-group block) slot, and the
                    # peer's id is exactly _SP_A below the lead's, so they land on one XCD.
                    _fold = arith.andi(_cls, _live) if const_expr(_SP_LEAD) else _live
                    _pub = arith.andi(_live, arith.andi(_cut, _j == fx.Int32(1)))
                    _fb = _readfirstlane_i32(arith.select(_fold, _c0 + fx.Int32(1 - _LEAD_PC), fx.Int32(0)))
                    _sl["fold_band"] = (
                        _readfirstlane_i32(_fb * fx.Int32(_C_M)),
                        _readfirstlane_i32(
                            arith.select(_fold, (_fb + fx.Int32(1)) * fx.Int32(_C_M), fx.Int32(0))
                        ),
                    )
                    _slot = _readfirstlane_i32((_gi * fx.Int32(TILES_PER_GROUP) + _q) * fx.Int32(4))
                    _fl_rs = _buffer_ops.create_buffer_resource(
                        WS,
                        max_size=False,
                        num_records_bytes=arith.index(_FLAG_N * 4),
                        base_byte_offset=arith.index(_FLAG_OFF),
                    )
                    # A piece with nothing to fold polls a zero-record descriptor for zero, so the
                    # spin costs it one load and never blocks.
                    _poll_rs = _buffer_ops.create_buffer_resource(
                        WS,
                        max_size=False,
                        num_records_bytes=arith.index_cast(
                            T.index,
                            _readfirstlane_i32(arith.select(_fold, fx.Int32(_FLAG_N * 4), fx.Int32(0))),
                        ),
                        base_byte_offset=arith.index(_FLAG_OFF),
                    )
                # The poll stays OUT of the dispatch branch below: an inline-asm block inside a
                # dynamic-if body (which the rewriter lifts into its own function) faults. A dead
                # id polls a zero-record descriptor for zero and falls straight through.
                if const_expr(_FUSE):
                    spin_flag_eq(
                        _poll_rs,
                        _slot,
                        _readfirstlane_i32(arith.select(_fold, fx.Int32(1), fx.Int32(0))),
                    )
                if _readfirstlane_i32(arith.select(_live, fx.Int32(1), fx.Int32(0))) > fx.Int32(0):
                    _emit_tile(d, _sl, (_mb, _nb))
                    if const_expr(_FUSE):
                        # One store raises the peer's flag and clears the folded one: the drain
                        # ahead of it is free here, the workgroup is about to retire either way.
                        wait_barrier(0)
                        _buffer_ops.buffer_store(
                            fx.Int32(arith.select(_pub, fx.Int32(1), fx.Int32(0))),
                            _fl_rs,
                            _slot,
                            mask=arith.andi(fx.thread_idx.x == fx.Int32(0), arith.ori(_pub, _fold)),
                            cache_modifier=_WGRAD_HAND_AUX,
                            offset_is_bytes=True,
                        )

        def _emit_plain(t, cls=None):
            """A plain tile id runs the unsplit body over its group's whole K unless the head ids
            hold its group. Under the tiered dispatch it also checks its K against the depth bars
            to see whether this id class owns it."""
            _tt = xcd_remap_pid(t, TOTAL, num_xcd)
            _pg, _pm, _pn = _wgrad_block_mn(
                _tt,
                G,
                TILES_PER_GROUP,
                N_BLOCKS_M,
                N_BLOCKS_N,
                group_m,
                group_n,
                False,
                _TILE_ROT,
                _XCD_AFF,
                _XCD_ROT,
            )
            _pg = _readfirstlane_i32(_pg)
            if const_expr(_ORD):
                _slt = _pg
                if const_expr(_ORD_ROT):
                    _slt = _slt + fx.Int32(G - _ORD_ROT)
                    _slt = _slt - arith.select(_slt >= fx.Int32(G), fx.Int32(G), fx.Int32(0))
                _perm = _readfirstlane_i32(wave_lane_with_rank(_ord, _readfirstlane_i32(_slt)))
                if const_expr(_ORD > 0):
                    _pg = _perm
                else:
                    _pg = _readfirstlane_i32(arith.select(m_total < fx.Int32(0), _perm, _pg))
            _pr0 = _wgrad_go_read(go_rs, _pg)
            _pr1 = _pr0 + _wgrad_go_read(gl_rs, _pg)
            _pkg = ceildiv_pow2(_pr1 - _pr0, BLOCK_K)
            _pheld, _ = _wgrad_is_cut(
                _wgrad_split_pieces(_pr0, _pr1, _chr, _NB, _LEAD_PC)[1],
                _pkg,
                _chd,
                _FIRE,
                _HOLD,
                _LEAD_PC,
            )
            _pgo = arith.select(_pheld, fx.Int32(0), fx.Int32(1))
            if cls is not None:
                _ptier = fx.Int32(0)
                for _b in _tier_bar:
                    _ptier = _ptier + arith.select(_pkg >= _b, fx.Int32(0), fx.Int32(1))
                _pgo = arith.select(
                    arith.select(_pheld, fx.Int32(-1), _ptier) == cls, fx.Int32(1), fx.Int32(0)
                )
            if const_expr(_ZERO):
                _pgo = arith.select(_pr1 > _pr0, _pgo, fx.Int32(0))
            if _readfirstlane_i32(_pgo) > fx.Int32(0):
                _emit_tile(
                    t,
                    dict(tile_mn=(_pg, _pm, _pn), bounds=(_pr0, _pr1)),
                    (_pm, _pn),
                )

        def _plain_rot(t):
            """Plain ids ride a rotation of their own: where the tile stream wraps is a co-residency
            choice, not a consequence of how many slice ids there are. The shift is an XCD-count
            multiple, so a tile keeps its class through the wrap."""
            _p = t - fx.Int32(_PLAIN_ROT)
            return _readfirstlane_i32(_p + arith.select(_p < fx.Int32(0), fx.Int32(TOTAL), fx.Int32(0)))

        if const_expr(_SPLIT and _ONE_TURN):
            _plain_wg = pid < fx.Int32(_PLAIN_GRID) if const_expr(_HEAD_TAIL) else pid >= fx.Int32(_SP_HEAD)
            if _readfirstlane_i32(arith.select(_plain_wg, fx.Int32(1), fx.Int32(0))) > fx.Int32(0):
                _d = _readfirstlane_i32(pid - fx.Int32(_PL_OFF))
                if const_expr(_TIER):
                    _cls = _readfirstlane_i32(udiv(_d, TOTAL))
                    _emit_plain(_plain_rot(_readfirstlane_i32(_d - _cls * fx.Int32(TOTAL))), _cls)
                else:
                    _emit_plain(_plain_rot(_d))
            else:
                _emit_chunk(_readfirstlane_i32(pid - fx.Int32(_HD_OFF)))
            return
        for d in range(pid, _GRID_EXT, nsms):
            if const_expr(_SPLIT):
                # Two bodies chosen by a wave-uniform test on the id, so a plain tile reads only its
                # group's bounds; merging via selects would put the banked store's chain on every WG.
                if _readfirstlane_i32(
                    arith.select(d >= fx.Int32(_SP_HEAD), fx.Int32(1), fx.Int32(0))
                ) > fx.Int32(0):
                    _emit_plain(_plain_rot(d - fx.Int32(_SP_HEAD)))
                else:
                    _emit_chunk(d)
            else:
                _emit_tile(d, {})

    @flyc.kernel(name="kernel_grouped_tn_wgrad_reduce", known_block_size=[256, 1, 1])
    def kernel_grouped_tn_wgrad_reduce(
        C: fx.Tensor, group_offs: fx.Tensor, group_lens: fx.Tensor, WS: fx.Tensor, m_total: fx.Int32
    ):
        """Fold the deep-K scratch bands back into C: work item (tile q, sub) sums the banked groups'
        bands into its tile in ascending chunk order, in fp32 (no atomics, bit-reproducible). The
        walk is sized by a wave scan of the per-group rule, so a launch with nothing to fold exits at once."""
        _ = str(fx.thread_idx.x)
        _out_ty = fx.Float32 if out_fp32 else (fx.Float16 if out_fp16 else fx.BFloat16)
        _ir_ty = _out_ty.ir_type
        _obytes = 4 if out_fp32 else 2  # C/band element width (fp32 under fused bgrad-accum)
        f32v = fx.T.vec(_RED_VEC, fx.T.f32)
        outv = fx.T.vec(_RED_VEC, _ir_ty)
        go_rs = _buffer_ops.create_buffer_resource(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        gl_rs = _buffer_ops.create_buffer_resource(group_lens, max_size=False, num_records_bytes=G * 8)
        c_base = _buffer_ops.extract_base_index(C)
        ws_base = _buffer_ops.extract_base_index(WS)
        tid = fx.thread_idx.x
        _chd, _chr = _wgrad_chunk_geom(m_total, BLOCK_K, _NB)
        # Lane g = group g, so the cut rule runs for all G groups at once (one gather pair plus one
        # wave scan). A group ends at its offset plus its length; lanes past the groups read a length
        # of 0. The row count is clamped at zero first: a negative span would score as a huge K.
        _lane_g = tid % fx.Int32(64)
        _g0 = _lane_tbl_load(go_rs, _lane_g, G + 1, stride=2)[0]
        _g1 = _g0 + _lane_tbl_load(gl_rs, _lane_g, G, stride=2)[0]
        _lk = ceildiv_pow2(fx.Int32(arith.select(_g1 > _g0, _g1 - _g0, fx.Int32(0))), BLOCK_K)
        _lnp = _wgrad_split_pieces(_g0, _g1, _chr, _NB, _LEAD_PC, uni=False)[1]
        _, _lcut = _wgrad_is_cut(_lnp, _lk, _chd, _FIRE, _HOLD, _LEAD_PC)
        if const_expr(_FUSE):
            # The GEMM's lead piece already folded the group's FIRST band, so a group cut in two
            # has nothing left here and drops out of the walk entirely.
            _lcut = arith.andi(_lcut, _lnp >= fx.Int32(3))
        _lp = _lane_tbl_scan([fx.Int32(arith.select(_lcut, fx.Int32(1), fx.Int32(0)))])[0]
        _nlive = _readlane_i32(_lp, 63)
        if const_expr(_ZERO):
            # Lane g holds group g's row span, so one more scan enumerates the EMPTY groups the
            # same way _lp enumerates the banked ones. Lanes past G read 0 and must be masked off.
            _ep = _lane_tbl_scan(
                [
                    fx.Int32(
                        arith.select(arith.andi(_lane_g < fx.Int32(G), _g1 <= _g0), fx.Int32(1), fx.Int32(0))
                    )
                ]
            )[0]
            _nempty = _readlane_i32(_ep, 63)
        col_l = (tid % fx.Int32(_RED_LPR)) * fx.Int32(_RED_VEC)
        row_l = tid // fx.Int32(_RED_LPR)

        def _fold_slot(w0):
            """Sum every banked group's bands into this work item's (tile, sub) slice of C."""
            # Walked back to front: the GEMM stores the split pieces in ascending id order, so the
            # tiles it wrote last are the ones still hot in the LLC when the fold starts.
            w = fx.Int32(_RED_GRID - 1) - w0
            _wslot = _readfirstlane_i32(w >> _RED_L2WPT)
            sub = _readfirstlane_i32(w & fx.Int32(_WGRAD_RED_WPT - 1))
            _wj = _readfirstlane_i32(udiv(_wslot, TILES_PER_GROUP))
            _wq = _readfirstlane_i32(_wslot - _wj * fx.Int32(TILES_PER_GROUP))
            # Same block map the slice ids used (row-major inside the group), not the tile map.
            _bm = _readfirstlane_i32(udiv(_wq, N_BLOCKS_N))
            bm_off = _readfirstlane_i32(_bm * fx.Int32(BLOCK_M))
            bn_off = _readfirstlane_i32((_wq - _bm * fx.Int32(N_BLOCKS_N)) * fx.Int32(BLOCK_N))
            col = bn_off + col_l
            col_ok = col < fx.Int32(_C_N)
            off0 = (sub * fx.Int32(_RED_ROWS) + row_l) * fx.Int32(_C_N) + col
            # Zero trips when no group banked anything (every group under two token chunks).
            for _jv in range(_wj, _nlive, fx.Int32(_RED_JS)):
                # The prefix-sum is monotone, so counting the lanes at or below a value gives the
                # index of the _j-th live group directly -- one ballot, no search. Counted down for
                # the same reason the tile walk is, and still a permutation of the groups.
                gi = _wave_count_le_i32(_lp, _readfirstlane_i32(_nlive - fx.Int32(1) - _jv))
                _r0 = _readfirstlane_i32(_readlane_i32(_g0, gi))
                # The group banks chunks (first chunk, last chunk]: the same span the GEMM's slice
                # ids cover, re-derived from the same row range.
                _c0 = _wgrad_chunk_of(_r0, _chr, _NB)
                _c1 = _wgrad_chunk_of(_readfirstlane_i32(_readlane_i32(_g1, gi)) - fx.Int32(1), _chr, _NB)
                rs_c = make_row_band_resource(c_base, gi * _C_M + bm_off, (gi + 1) * _C_M, _C_N, _obytes)
                # Compile-time band sweep: unwritten bands are out of SRD (no request); the lead class
                # shifts the first band one chunk later.
                _cf = _c0 + fx.Int32(1 - _LEAD_PC + (1 if _FUSE else 0))
                _sel = [arith.andi(fx.Int32(c) > _cf, fx.Int32(c) <= _c1) for c in range_constexpr(1, _NB)]
                for p in range_constexpr(_RED_ROWS // _RED_RPP):
                    off = off0 + fx.Int32(p * _RED_RPP * _C_N)
                    parts = [
                        _buffer_ops.buffer_load(rs_c, off, vec_width=_RED_VEC, dtype=_ir_ty, mask=col_ok)
                    ]
                    for c in range_constexpr(1, _NB):
                        # Chunk c banks row band c-1, a compile-time SRD offset. A band outside the
                        # group's chunk span, or one whose boundary fell in the group's last
                        # K-block (an empty slice the GEMM never stored), reads out of bounds.
                        rs_w = make_row_band_resource(
                            ws_base, bm_off + fx.Int32((c - 1) * _C_M), c * _C_M, _C_N, _obytes
                        )
                        parts.append(
                            _buffer_ops.buffer_load(
                                rs_w,
                                arith.select(_sel[c - 1], off, fx.Int32(0x3FFFFFFF)),
                                vec_width=_RED_VEC,
                                dtype=_ir_ty,
                                mask=col_ok,
                            )
                        )
                    if const_expr(out_fp32):
                        acc = parts[0]
                        for v in parts[1:]:
                            acc = arith.addf(acc, v)
                        _buffer_ops.buffer_store(acc, rs_c, off, mask=col_ok)
                    else:
                        acc = arith.extf(f32v, parts[0])
                        for v in parts[1:]:
                            acc = arith.addf(acc, arith.extf(f32v, v))
                        _buffer_ops.buffer_store(arith.trunc_f(outv, acc), rs_c, off, mask=col_ok)

        def _zero_fill(z):
            """Zero one flat run of every empty group. As GEMM tiles, a store burst with no MFMA
            behind it streams well under the write rate at occupancy 1, so the fill rides this
            already-launched kernel. Empty groups come off the fold's [G+1] table scan."""
            # Stripe index in the LOW bits so both fields fall out of one shift/mask.
            _zj = _readfirstlane_i32(z & fx.Int32(_ZJS - 1))
            _zr = _readfirstlane_i32(z >> _ZJS_L2)
            zoff0 = _zr * fx.Int32(_WGRAD_ZERO_PPW * _Z_PASS) + tid * fx.Int32(_RED_VEC)
            # One zero vector for the whole walk, read out of a zero-record descriptor: a per-group
            # load would put a vmcnt drain of the previous group's stores in front of every batch.
            zv = _buffer_ops.buffer_load(go_rs, fx.Int32(0x3FFFFFFF), vec_width=_RED_VEC, dtype=_ir_ty)
            for _zv in range(_zj, _nempty, fx.Int32(_ZJS)):
                gi = _wave_count_le_i32(_ep, _readfirstlane_i32(_zv))
                # The group's whole slice in one SRD: the run past C's last element falls out of
                # records and needs no lane mask.
                rs_z = make_row_band_resource(c_base, gi * _C_M, (gi + 1) * _C_M, _C_N, _obytes)
                for p in range_constexpr(_WGRAD_ZERO_PPW):
                    _buffer_ops.buffer_store(zv, rs_z, zoff0 + fx.Int32(p * _Z_PASS))

        for w in range(fx.block_idx.x, fx.Int32(_RED_GRID + _ZERO_GRID), fx.grid_dim.x):
            if const_expr(_ZERO):
                if _readfirstlane_i32(w) >= fx.Int32(_RED_GRID):
                    _zero_fill(_readfirstlane_i32(w - fx.Int32(_RED_GRID)))
                else:
                    _fold_slot(w)
            else:
                _fold_slot(w)

    _GRID_X = (_SP_HEAD + _PLAIN_GRID) if cap_cu <= 0 else min(TOTAL, int(cap_cu), _NCU)
    _ATTRS = make_value_attrs(1, 0, "256,256")

    @flyc.jit
    def launch_grouped_tn_wgrad_4wave(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        group_lens: fx.Tensor,
        WS: fx.Tensor,
        m_total: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_grouped_tn_wgrad_4wave(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_offs,
            group_lens,
            WS,
            m_total,
            value_attrs=_ATTRS,
        ).launch(grid=(_GRID_X, 1, 1), block=(256, 1, 1), stream=stream)
        if const_expr(_SPLIT):
            # Same stream: the fold sees every slice partial. The grid is the compile-time tile
            # space; a launch whose groups all pick S=1 finds nothing live and exits at once.
            kernel_grouped_tn_wgrad_reduce(C, group_offs, group_lens, WS, m_total).launch(
                grid=(_RED_LAUNCH, 1, 1), block=(256, 1, 1), stream=stream
            )

    return launch_grouped_tn_wgrad_4wave


# Per-group tile rotation: odd and coprime with the 16-tile CU-residue class, spreading boundary tiles.
_WG_TILE_ROT = 5

# Dispatch rounds (G*tiles_per_group / ncu) from which the steady state, rather than the per-tile
# work, sets the wall: the XCD-affine run leads the candidate list from here, and from here the
# short last-M-block body stops paying for itself (see _HALF_M).
_WGRAD_AFF_ROUNDS = 8

# Reciprocal of the wall fraction a boundary body costs once the launch is that deep: a cheap tile
# frees its CU early and the WG that refills it runs out of L2 phase with its neighbours (_HALF_N).
_WGRAD_BND_PHASE_INV = 20
