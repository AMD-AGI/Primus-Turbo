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

"""The device code: the grouped NT tile with its distance-2 software pipeline, the kernel that resolves the group of
every tile on the GPU from ``group_offs``, and its launch (``compile_grouped_nt``).

One workgroup is 8 waves, 2 along m by 4 along n, and computes one tile of 256 x 256 of one group's output, MFMA
16x16x128 on FP8 operands (E4M3 or E5M2 each, ``cbsz`` / ``blgp``), the per-tensor scales applied in the epilogue. The
grid is launched for the most tiles the shape can have; the workgroups past the real count end at once (one tile per
workgroup), or a persistent grid of at most ``cap_cu`` workgroups strides over the tiles.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import (
    _lds_barrier,
    _readfirstlane_i32,
    _readlane_i32,
    ceildiv,
    ceildiv_pow2,
    udiv,
    uindex,
    umod,
)

from .helpers import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoader,
    StoreCPerTensor,
    StoreCPerTensorCShuffle,
    StoreCPerTensorPairCol,
    _lane_tbl_count_le,
    _lane_tbl_get,
    _lane_tbl_load,
    _lane_tbl_scan,
    _sgpr_tbl_load,
    _sgpr_tbl_pick,
    _sgpr_tbl_scan,
    _store_quadrants,
    asm_mma_do,
    compute_global_swizzle,
    compute_global_swizzle_pair,
    make_fp8_buffer_tensor_rebased,
    make_value_attrs,
    mask_a_tail,
    wait_barrier,
    xcd_remap_pid_u,
)

# Eager pre-RA schedule: max-memory-clause interleaves ds_read incremental waits with MFMA, which is what the
# feed-latency regime wants. Every launch compiles under these hints.
SCHED_HINTS = {
    "llvm_options": {
        "amdgpu-sched-strategy": "max-memory-clause",
        "enable-post-misched": True,
        "lsr-drop-solution": True,
    }
}

# Group-table read path for the NT/NN tile decode: at/below this G the whole [G+1] offs
# table stays in SGPRs (tile decode gates on lgkmcnt, not a per-lane vmcnt gather); past it
# the lane-resident gather is cheaper in SGPR pressure and O(1) in G.
_SGPR_GO_MAX_G = 8

_E_SCHED = {
    0: ((), (0, 2, 1, 3)),
    3: ((), (0, 1), (2, 3)),
    4: ((), (0,), (2,), (1,), (3,)),
}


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


def _store_split(store_c, quad, base_row, base_col, esplit):
    """Emit a body's live accumulator quadrants as the schedule's barrier-separated store batches
    instead of one burst. ``quad`` is (frag, d_row, d_col) per quadrant, frag None where a boundary
    body dropped it; esplit=0 reproduces the single burst."""
    sched = [tuple(q for q in b if quad[q][0] is not None) for b in _E_SCHED[esplit]]
    for bi in range_constexpr(len(sched)):
        if const_expr(bi == 1 or (bi > 1 and len(sched[bi]) > 0)):
            rocdl.s_barrier()
        for qi in range_constexpr(len(sched[bi])):
            frag, d_row, d_col = quad[sched[bi][qi]]
            store_c.store(frag, base_row + d_row, base_col + d_col)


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


def _grouped_block_mn(
    local, m_start, m_end, n_blocks, block_m_size, group_m, group_n, n_blocks_c=0, unsigned=False
):
    """Map a within-group linear tile index ``local`` to (block_m, block_n) under the
    L2-reuse tile swizzle: group_n band (2D super-block) -> group_m 1D super-block ->
    row-major. Runtime guards (bpr_g>group_m / n_blocks>group_n) fall back to row-major
    for small/skewed groups.

    ``n_blocks_c`` = compile-time ``n_blocks`` (0 = unknown); makes every divisor a constant
    (magic multiplies instead of v_rcp_iflag sequences).

    ``unsigned``: caller guarantees ``local`` and m_end-m_start are non-negative, dropping
    the floor-div sign fixup (see ``udiv``). Opt-in so other callers keep identical ISA."""
    _dv = udiv if unsigned else (lambda a, b: a // b)
    _md = umod if unsigned else (lambda a, b: a % b)
    _cdiv = ceildiv_pow2 if unsigned else ceildiv
    lm_r = _dv(local, n_blocks)
    bn_r = _md(local, n_blocks)
    if const_expr(group_n > 0 and group_m > 0):
        bpr_g = _cdiv(m_end - m_start, block_m_size)
        bm_b, bn_b = _band_block_mn(local, bpr_g, n_blocks, group_m, group_n)
        use_band = (bpr_g > fx.Int32(group_m)) & (fx.Int32(n_blocks) > fx.Int32(group_n))
        return arith.select(use_band, bm_b, lm_r), arith.select(use_band, bn_b, bn_r)
    elif const_expr(group_m > 0):
        GM_c = fx.Int32(group_m)
        bpr_g = _cdiv(m_end - m_start, block_m_size)
        npg = GM_c * n_blocks
        grp = _dv(local, npg)
        first_m = grp * GM_c
        rem_m = bpr_g - first_m
        in_grp = _md(local, npg)
        _part = rem_m < GM_c  # trailing band: fewer than group_m M-blocks left in this group
        if const_expr(n_blocks_c > 0):
            # Walk the trailing band row-major (divisor n_blocks) instead of band-major (divisor
            # rem_m, a runtime value): same bijection over its rem_m*n_blocks tiles, but both
            # divisors stay compile-time constants.
            NB_c = fx.Int32(n_blocks_c)
            lm_g = first_m + arith.select(_part, _dv(in_grp, NB_c), _md(in_grp, GM_c))
            bn_g = arith.select(_part, _md(in_grp, NB_c), _dv(in_grp, GM_c))
        else:
            gsize_m = arith.select(_part, rem_m, GM_c)
            lm_g = first_m + _md(in_grp, gsize_m)
            bn_g = _dv(in_grp, gsize_m)
        use_gm = bpr_g > GM_c
        return arith.select(use_gm, lm_g, lm_r), arith.select(use_gm, bn_g, bn_r)
    return lm_r, bn_r


_NT_WAVES_N = 4  # waves along N in the 2x4 wave grid (wave_n = wave_id % 4)


def compile_grouped_nt(
    *,
    K: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,
    num_xcd: int = 1,
    agpr_inplace: bool = True,
    acc_mode: str = "agpr",  # "agpr" = AGPR in-place (mma mode 2); "vgpr" = VGPR in-place (mode 3)
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
    group_m: int = 0,
    group_n: int = 0,  # >0 (with group_m): 2D swizzle in group_n-wide N bands, for big-N L2 reuse
    store_cshuffle: bool = False,  # True = LDS-staged 128b CShuffle store; False = scalar buffer_store_short
    sched_schedbar: bool = False,  # True = inner per-mfma s_barrier -> sched_barrier(0) (no runtime WG sync)
    cs_pipe=None,  # depth-2 cshuffle softpipe; needs persistent+store_cshuffle
    cstore_aux=None,  # non-temporal aux immediate for the C store (0 = default)
    nt_dist2: bool = True,  # distance-2 mainloop (A1@k+2) + half-N skip; False = A1@k+1 with a vmcnt drain
    persistent: bool = True,  # True = scf.for tile loop, fixed grid; False = one tile/WG + s_endpgm guard
    cap_cu: int = -1,  # >0: cap the grid to this many WGs (reserve CUs for comm overlap); <=0: full device
    N: int = 0,  # compile-time output width (0 = unknown); lets _col_safe drop the column OOB select
):
    """Grouped NT forward (out = a @ b^T). persistent=True: a fixed grid of WGs strides the
    tile space via scf.for; persistent=False: one tile per WG + s_endpgm over-launch guard.
    ``num_xcd`` remaps the tile id for per-XCD L2 reuse; ``group_m``/``group_n`` add the
    L2-reuse tile swizzle (see _grouped_block_mn)."""
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K
    KS = K  # addressing row stride of a and b
    _bnd_ntb = 1 if (nt_dist2 and N > 0 and 0 < N % BLOCK_N <= LDS_BLOCK_N // 2) else N_TILES_B
    # Known N leaves the scalar epilogue's per-element OOB select nothing to drop.
    _bnd_cols = _NT_WAVES_N * _bnd_ntb * 16
    _col_safe = N > 0 and (N % BLOCK_N == 0 or (nt_dist2 and N % BLOCK_N == _bnd_cols))
    _nb_c = ceildiv(N, BLOCK_N) if N > 0 else 0  # compile-time N-block count (0 = take it from c_n)
    # Group-offs table form (see _SGPR_GO_MAX_G): SGPR/s_buffer_load vs lane-resident gather.
    _sgo = G <= _SGPR_GO_MAX_G
    _b32 = N > 0 and G * N * KS < 2**31
    _B_GRP = N * KS if _b32 else 1

    _cshuf_ty = fx.Float16 if out_fp16 else fx.BFloat16
    _cshuf_n = 8 * 16 * (N_TILES_B * 16)
    _cs_pipe = persistent and store_cshuffle and bool(cs_pipe)
    _esplit = 0 if store_cshuffle else 4
    _cshuf_alloc = (2 * _cshuf_n) if _cs_pipe else _cshuf_n
    _cstore_aux = 0 if cstore_aux is None else int(cstore_aux)
    # Paired-column epilogue: B_T's rows go through the pairing involution so a lane's two
    # n-fragments leave as one dword. Needs even N.
    _nt_pairc = not store_cshuffle and N > 0 and N % 2 == 0 and N_TILES_B % 2 == 0

    _ss_anns = {
        "A_lds_cur_0": fx.Array[fx.Float8E4M3FN, a_lds_size, 16],
        "A_lds_cur_1": fx.Array[fx.Float8E4M3FN, a_lds_size, 16],
        "A_lds_next_0": fx.Array[fx.Float8E4M3FN, a_lds_size, 16],
        "A_lds_next_1": fx.Array[fx.Float8E4M3FN, a_lds_size, 16],
        "B_lds_cur_0": fx.Array[fx.Float8E4M3FN, b_lds_size, 16],
        "B_lds_cur_1": fx.Array[fx.Float8E4M3FN, b_lds_size, 16],
        "B_lds_next_0": fx.Array[fx.Float8E4M3FN, b_lds_size, 16],
        "B_lds_next_1": fx.Array[fx.Float8E4M3FN, b_lds_size, 16],
        "C_lds_shuffle": fx.Array[_cshuf_ty, _cshuf_alloc, 16],
    }
    SharedStorage = fx.struct(type("SharedStorage", (), {"__annotations__": _ss_anns}))

    @flyc.kernel(name="kernel_grouped_nt_persistent", known_block_size=[512, 1, 1])
    def kernel_grouped_nt_persistent(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 view of int64 [G+1]: entry g is the low word at i32[2*g]
        c_n: fx.Int32,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        # Compile-time N turns the tile-swizzle divisors into magic multiplies.
        n_blocks = fx.Int32(_nb_c) if _nb_c else ceildiv(c_n, BLOCK_N)

        # On-device group scan: _tcs = per-group first tile id; _g0/_g1 = group start/end.
        go_rs = _buffer_ops.create_buffer_resource(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        # int32 view of the int64 [G+1] table: entry g at i32 element 2*g (offsets < 2^31).
        if const_expr(_sgo):
            # Small G: uniform s_buffer_load -> the scan/decode is pure SALU off lgkmcnt.
            _gt = _sgpr_tbl_load(go_rs, G + 1, stride=2)
            _g0, _g1 = _gt[:G], _gt[1:]
            _nt = [ceildiv_pow2(_g1[g] - _g0[g], BLOCK_M) * n_blocks for g in range_constexpr(G)]
            _tcs_end = _sgpr_tbl_scan(_nt)  # entry g = tiles owned by groups <= g
            _tcs = [_tcs_end[g] - _nt[g] for g in range_constexpr(G)]
            total_tiles = _tcs_end[-1]
            _m_total_v = _gt[G]
        else:
            # Lane-parallel scan: tile prefix _tcs resident in lanes (one wave scan, no O(G) carry).
            lane_g = fx.thread_idx.x % 64
            _g0 = _lane_tbl_load(go_rs, lane_g, G + 1, stride=2)
            _g1 = _lane_tbl_load(go_rs, lane_g, G + 1, stride=2, first=1)
            _own = [lane_g + fx.Int32(64 * c) < fx.Int32(G) for c in range_constexpr(len(_g0))]
            _nt = [
                arith.select(_own[c], ceildiv_pow2(_g1[c] - _g0[c], BLOCK_M) * n_blocks, fx.Int32(0))
                for c in range_constexpr(len(_g0))
            ]
            _tcs_end = _lane_tbl_scan(_nt)  # entry g = tiles owned by groups <= g
            _tcs = [_tcs_end[c] - _nt[c] for c in range_constexpr(len(_nt))]
            total_tiles = _readlane_i32(_tcs_end[-1], 63)
            _m_total_v = _lane_tbl_get(_g0, G)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x
        nsms = fx.grid_dim.x  # persistent stride = number of launched WGs

        if const_expr(not persistent):
            # one tile per WG: pin total_tiles to SGPR and s_endpgm the over-launched WGs.
            if const_expr(not _sgo):
                total_tiles = _readfirstlane_i32(total_tiles)
            _llvm.inline_asm(
                None,
                [pid.ir_value(), arith._to_raw(total_tiles)],
                "s_cmp_lt_u32 $0, $1\n\ts_cbranch_scc1 1f\n\ts_endpgm\n\t1:",
                "s,s,~{scc},~{memory}",
                has_side_effects=True,
            )

        def _find_group(tt):
            """tile id -> (group B base, its first tile id, its m range), all off the same G-1
            boundary compares (no group index materialised, no per-table select chain); with
            ``_b32`` the B base is a per-group literal so the chain never rebuilds the index."""
            if const_expr(_sgo):
                _gb = [fx.Int32(g * _B_GRP) for g in range_constexpr(G)]
                return _sgpr_tbl_pick(_tcs_end[:-1], tt, (_gb, _tcs, _g0, _g1))
            gi = _lane_tbl_count_le(_tcs_end, tt)
            gb = gi if const_expr(_B_GRP == 1) else gi * fx.Int32(_B_GRP)
            return gb, _lane_tbl_get(_tcs, gi), _lane_tbl_get(_g0, gi), _lane_tbl_get(_g1, gi)

        def _do_tile(tt, group_b, tile_start, m_start, m_end):
            local = tt - tile_start
            # L2-reuse tile swizzle: group_n band -> group_m 1D -> row-major fallback.
            local_block_m, block_n = _grouped_block_mn(
                local, m_start, m_end, n_blocks, BLOCK_M, group_m, group_n, n_blocks_c=_nb_c, unsigned=True
            )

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

            m_row = m_start + local_block_m * BLOCK_M
            # Tile bases fold into the i64 SRD base; in-tile offsets stay int32. All values are
            # non-negative, so index_castui: a signed cast adds a 64-bit multiply-and-carry chain.
            m_total = _m_total_v if const_expr(_sgo) else _readfirstlane_i32(_m_total_v)
            a_base = uindex(m_row) * arith.index(KS)
            a_nrec = (uindex(m_total) - uindex(m_row)) * arith.index(KS)
            if const_expr(_b32):
                # Whole B_T fits in int32 -> base/extent are one int32 add and one int32 subtract.
                _b_off = group_b + block_n * fx.Int32(BLOCK_N * KS)
                b_base = uindex(_b_off)
                b_nrec = arith.index(G * N * KS) - b_base
            else:
                bn_i = arith.index_cast(T.index, c_n)
                b_base = (
                    arith.index_cast(T.index, group_b) * bn_i + arith.index_cast(T.index, block_n * BLOCK_N)
                ) * arith.index(KS)
                b_nrec = arith.index(G) * bn_i * arith.index(KS) - b_base
            A0_gl_offset = 0
            A1_gl_offset = LDS_BLOCK_M * KS
            B0_gl_offset = 0
            B1_gl_offset = LDS_BLOCK_N * KS

            gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
            gB = make_fp8_buffer_tensor_rebased(B_T, F8_IR_t, b_base, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, KS, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle(lane_id, wave_id, KS, N_LDS_ROUNDS, preshuffled=False)
            gl_off_bp = (
                compute_global_swizzle_pair(lane_id, wave_id, KS, N_LDS_ROUNDS) if _nt_pairc else gl_off_b
            )

            # AGPR in-place accum (mode 2) when agpr_inplace -> off the VGPR file (spill-free).
            mfma = _build_mfma(
                N_TILES_A,
                N_TILES_B,
                cbsz,
                blgp,
                asm_mode=("2" if acc_mode == "agpr" else "3") if agpr_inplace else None,
            )

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_bp, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoader(wave_n, N_TILES_B)
            if const_expr(store_cshuffle):
                store_c = StoreCPerTensorCShuffle(
                    A_scale,
                    B_scale,
                    C,
                    m_end,
                    c_n,
                    mfma.idx,
                    N_TILES_A,
                    N_TILES_B,
                    _out_ty,
                    lds.C_lds_shuffle,
                    wave_id,
                    pipe=_cs_pipe,
                    store_aux=_cstore_aux,
                )
            else:
                store_c = (StoreCPerTensorPairCol if _nt_pairc else StoreCPerTensor)(
                    A_scale,
                    B_scale,
                    C,
                    m_end,
                    c_n,
                    mfma.idx,
                    N_TILES_A,
                    N_TILES_B,
                    _out_ty,
                    col_safe=_col_safe,
                )

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS

            # Per-mfma barrier; sched_schedbar swaps it for a compile-time sched_barrier(0).
            # Prologue/cross-iter/epilogue barriers stay real.
            def _ibar():
                if const_expr(sched_schedbar):
                    rocdl.sched_barrier(0)
                else:
                    rocdl.s_barrier()

            # Extra per-iter g2s drain after c11 caps how far the next iter runs ahead (-1 = off).
            _nt_vmcnt = nt_vmcnt

            if const_expr(nt_dist2):
                # Distance-2 mainloop: A1 staged at k+2 so all four LDS pools prefetch a K-iter
                # ahead; nq==1 drops the all-padding b1 half.
                _NB_DRAIN = 2 * N_LDS_STEPS_A + N_LDS_STEPS_B
                _NB_DRAIN_HALF = 2 * N_LDS_STEPS_A
                wave_n_offset = wave_n * (N_TILES_B * 16)
                wave_m_offset = wave_m * (N_TILES_A * 16)
                _base_row = m_row + wave_m_offset
                _base_col = block_n * BLOCK_N + wave_n_offset
                if const_expr(_bnd_ntb < N_TILES_B):
                    # Narrow twin of (mfma, b_s2r, b_g2s, store_c) for the boundary body: one B
                    # column-tile per wave and one g2s load step cover the same pool rows, so the
                    # step count equals the column-tile count and the loaded rows are the ones read.
                    assert N_LDS_STEPS_B == N_TILES_B  # both BLOCK_N/128; keeps the mapping 1:1
                    mfma_b = _build_mfma(
                        N_TILES_A,
                        _bnd_ntb,
                        cbsz,
                        blgp,
                        asm_mode=("2" if acc_mode == "agpr" else "3") if agpr_inplace else None,
                    )
                    b_g2s_b = G2SLoader(b_div, gl_off_b, _bnd_ntb, F8_IR_t, wave_id)
                    b_s2r_b = S2RLoader(wave_n, _bnd_ntb)
                    store_c_b = StoreCPerTensor(
                        A_scale,
                        B_scale,
                        C,
                        m_end,
                        c_n,
                        mfma_b.idx,
                        N_TILES_A,
                        _bnd_ntb,
                        _out_ty,
                        col_safe=_col_safe,
                    )

                def _body_d2(nq, mq=2):
                    """One 256xBLOCK_N tile on the distance-2 mainloop. nq=2 full; nq=1 drops the
                    all-padding b1 half; nq=0 is the narrow boundary body. mq=1: the group's rows
                    end inside this tile, so the a1 half is dead."""
                    _full = nq == 2
                    _mfull = mq == 2
                    _bnd = nq == 0
                    _mm = mfma_b if _bnd else mfma
                    _bg2s = b_g2s_b if _bnd else b_g2s
                    _bs2r = b_s2r_b if _bnd else b_s2r
                    _st = store_c_b if _bnd else store_c
                    _bcol = block_n * BLOCK_N + wave_n * (_bnd_ntb * 16) if _bnd else _base_col
                    _nacc = N_TILES_A * (_bnd_ntb if _bnd else N_TILES_B)
                    # Same drain as the half body: the narrow body only drops ds_read/mfma/g2s
                    # work; the vmcnt+barrier sequence must not move in a boundary variant.
                    _nd = _NB_DRAIN if _full else _NB_DRAIN_HALF
                    _a1_off = A1_gl_offset if _mfull else A0_gl_offset
                    a_c0, a_c1, a_n0, a_n1 = a_cur0, a_cur1, a_next0, a_next1
                    b_c0, b_c1, b_n0, b_n1 = b_cur0, b_cur1, b_next0, b_next1

                    c00 = [_mm.zero_value] * _nacc
                    c10 = [_mm.zero_value] * _nacc if _mfull else None
                    if const_expr(_full):
                        c01 = [_mm.zero_value] * _nacc
                        c11 = [_mm.zero_value] * _nacc if _mfull else None

                    _bg2s.load(b_c0, B0_gl_offset + 0 * BLOCK_K)
                    a_g2s.load(a_c0, A0_gl_offset + 0 * BLOCK_K)
                    if const_expr(_full):
                        _bg2s.load(b_c1, B1_gl_offset + 0 * BLOCK_K)
                    a_g2s.load(a_c1, _a1_off + 0 * BLOCK_K)
                    if const_expr(persistent):
                        rocdl.s_barrier()
                    else:
                        if wave_m == 1:
                            rocdl.s_barrier()
                    # Non-persistent, wave_m 0 runs one barrier ahead and reads a_c0 after its next
                    # wait_barrier, which pairs with this one in wave_m 1: land the first stage; only a_c1
                    # may stay in flight. Persistent waves run in step, so this and the waits below that
                    # cover the lag are not needed there.
                    if const_expr(persistent):
                        wait_barrier(_nd)
                    else:
                        wait_barrier(N_LDS_STEPS_A)
                    _bg2s.load(b_n0, B0_gl_offset + 1 * BLOCK_K)
                    a_g2s.load(a_n0, A0_gl_offset + 1 * BLOCK_K)
                    if const_expr(_full):
                        _bg2s.load(b_n1, B1_gl_offset + 1 * BLOCK_K)
                    a_g2s.load(a_n1, _a1_off + 1 * BLOCK_K)
                    wait_barrier(_nd)

                    for k in range_constexpr(K_ITERS - 2):
                        b0_frag = _bs2r.load(b_c0)
                        a0_frag = a_s2r.load(a_c0)
                        if const_expr(_full):
                            b1_frag = _bs2r.load(b_c1)
                        # wave_m 0 runs one barrier ahead and refills b_c0 right after this barrier; s_barrier
                        # waits on no counter, so wave_m 1's b0 reads must retire (lgkmcnt(0)) before it.
                        if const_expr(persistent):
                            rocdl.s_barrier()
                        else:
                            _lds_barrier()
                        rocdl.s_setprio(1)
                        c00 = _mm.call(a0_frag, b0_frag, c00)
                        rocdl.s_setprio(0)
                        rocdl.s_barrier()
                        _bg2s.load(b_c0, B0_gl_offset + (k + 2) * BLOCK_K)
                        if const_expr(_full):
                            rocdl.s_barrier()
                            rocdl.s_setprio(1)
                            c01 = _mm.call(a0_frag, b1_frag, c01)
                            rocdl.s_setprio(0)
                            rocdl.s_barrier()
                        if const_expr(_mfull):
                            a1_frag = a_s2r.load(a_c1)
                        a_g2s.load(a_c0, A0_gl_offset + (k + 2) * BLOCK_K)
                        # Likewise for a_c1, which wave_m 0 refills right after this barrier: wave_m 1's a1
                        # reads must retire first.
                        if const_expr(persistent):
                            rocdl.s_barrier()
                        else:
                            _lds_barrier()
                        rocdl.s_setprio(1)
                        if const_expr(_mfull):
                            c10 = _mm.call(a1_frag, b0_frag, c10)
                        rocdl.s_setprio(0)
                        if const_expr(_full):
                            rocdl.s_barrier()
                        else:
                            # No c01/c11 phases: wave_m 0, one barrier ahead, reads the next stage's a_c0
                            # after the wait_barrier below, which pairs with this barrier in wave_m 1. Land
                            # that a_c0 here; only that stage's a_c1 and this iteration's b_c0 and a_c0 may
                            # stay in flight.
                            wait_barrier(_nd + (_bnd_ntb if _bnd else N_LDS_STEPS_B))
                        if const_expr(_full):
                            _bg2s.load(b_c1, B1_gl_offset + (k + 2) * BLOCK_K)
                        a_g2s.load(a_c1, _a1_off + (k + 2) * BLOCK_K)
                        wait_barrier(_nd)
                        if const_expr(_full):
                            rocdl.s_setprio(1)
                            if const_expr(_mfull):
                                c11 = _mm.call(a1_frag, b1_frag, c11)
                            rocdl.s_setprio(0)
                            rocdl.s_barrier()
                        a_c0, a_n0 = a_n0, a_c0
                        a_c1, a_n1 = a_n1, a_c1
                        b_c0, b_n0 = b_n0, b_c0
                        b_c1, b_n1 = b_n1, b_c1

                    # Tail step K_ITERS-2: every stage already issued (distance 2), read only.
                    b0_frag = _bs2r.load(b_c0)
                    a0_frag = a_s2r.load(a_c0)
                    rocdl.s_barrier()
                    rocdl.s_setprio(1)
                    c00 = _mm.call(a0_frag, b0_frag, c00)
                    rocdl.s_setprio(0)
                    rocdl.s_barrier()
                    if const_expr(_full):
                        b1_frag = _bs2r.load(b_c1)
                        rocdl.s_barrier()
                        rocdl.s_setprio(1)
                        c01 = _mm.call(a0_frag, b1_frag, c01)
                        rocdl.s_setprio(0)
                        rocdl.s_barrier()
                    if const_expr(_mfull):
                        a1_frag = a_s2r.load(a_c1)
                    rocdl.s_barrier()
                    rocdl.s_setprio(1)
                    if const_expr(_mfull):
                        c10 = _mm.call(a1_frag, b0_frag, c10)
                    rocdl.s_setprio(0)
                    # wave_m 0 runs one barrier ahead: its read of the last stage after the wait_barrier(0)
                    # below pairs with wave_m 1's last barrier here, so wave_m 1 drains its refills before it.
                    if const_expr(_full or persistent):
                        rocdl.s_barrier()
                    else:
                        wait_barrier(0)
                    if const_expr(_full):
                        rocdl.s_setprio(1)
                        if const_expr(_mfull):
                            c11 = _mm.call(a1_frag, b1_frag, c11)
                        rocdl.s_setprio(0)
                        if const_expr(persistent):
                            rocdl.s_barrier()
                        else:
                            wait_barrier(0)  # wave_m 1's last barrier on the full-N path
                    a_c0, a_n0 = a_n0, a_c0
                    a_c1, a_n1 = a_n1, a_c1
                    b_c0, b_n0 = b_n0, b_c0
                    b_c1, b_n1 = b_n1, b_c1

                    # Tail step K_ITERS-1: drain, then read; the K-tail mask applies here only.
                    wait_barrier(0)
                    b0_frag = _bs2r.load(b_c0)
                    a0_frag = a_s2r.load(a_c0)
                    a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
                    rocdl.s_setprio(1)
                    c00 = _mm.call(a0_frag, b0_frag, c00)
                    rocdl.s_setprio(0)
                    rocdl.s_barrier()
                    if const_expr(_full):
                        b1_frag = _bs2r.load(b_c1)
                        rocdl.s_barrier()
                        rocdl.s_setprio(1)
                        c01 = _mm.call(a0_frag, b1_frag, c01)
                        rocdl.s_setprio(0)
                        rocdl.s_barrier()
                    if const_expr(_mfull):
                        a1_frag = a_s2r.load(a_c1)
                        a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
                    rocdl.s_barrier()
                    rocdl.s_setprio(1)
                    if const_expr(_mfull):
                        c10 = _mm.call(a1_frag, b0_frag, c10)
                        if const_expr(_full):
                            c11 = _mm.call(a1_frag, b1_frag, c11)
                    rocdl.s_setprio(0)
                    # Batched epilogue store: each quadrant behind a barrier keeps all waves inside one band.
                    _store_split(
                        _st,
                        (
                            (c00, 0, 0),
                            (c01 if _full else None, 0, LDS_BLOCK_N),
                            (c10, LDS_BLOCK_M, 0),
                            (c11 if _full and _mfull else None, LDS_BLOCK_M, LDS_BLOCK_N),
                        ),
                        _base_row,
                        _bcol,
                        _esplit,
                    )

                # Wave-uniform half-N predicate: last N-block whose valid width fits the b0 LDS half.
                _nb_last = n_blocks - fx.Int32(1)
                _lastw = c_n - _nb_last * fx.Int32(BLOCK_N)
                _is_half = arith.select(
                    block_n == _nb_last,
                    arith.select(_lastw <= fx.Int32(LDS_BLOCK_N), fx.Int32(1), fx.Int32(0)),
                    fx.Int32(0),
                )
                # _bnd_ntb<N_TILES_B narrows the SAME boundary branch instead of adding a third
                # body: c_n equals the compiled N (both come from the one autotune key), so
                # _is_half can only fire on a block whose valid width is <= the narrow span.
                _bnd_nq = 0 if _bnd_ntb < N_TILES_B else 1
                _halfm = not store_cshuffle
                _is_halfm = arith.select((m_end - m_row) <= fx.Int32(LDS_BLOCK_M), fx.Int32(1), fx.Int32(0))

                def _body_m():
                    """Full-N body, narrowed to half-M when the group's rows end inside it. Not
                    combined with half-N: one tile per group does not justify another unrolled
                    mainloop."""
                    if const_expr(_halfm):
                        if _readfirstlane_i32(_is_halfm) == fx.Int32(1):
                            _body_d2(2, 1)
                        else:
                            _body_d2(2)
                    else:
                        _body_d2(2)

                if _readfirstlane_i32(_is_half) == fx.Int32(1):
                    _body_d2(_bnd_nq)
                else:
                    _body_m()
                return

            b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K)
            a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K)
            a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)
            # Persistent needs the unconditional barrier across tiles; with one tile/WG the
            # divergent barrier is correct.
            if const_expr(persistent):
                rocdl.s_barrier()
            else:
                if wave_m == 1:
                    rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K)
            # K_ITERS == 2 skips the main loop, so nothing drains k=1's b_next0/a_next0 before
            # the tails read them. (The distance-2 body above stages and drains all four.)
            wait_barrier(0 if K_ITERS == 2 else N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            for k in range_constexpr(K_ITERS - 2):
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                _ibar()
                rocdl.s_setprio(1)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * BLOCK_K)
                _ibar()
                rocdl.s_setprio(1)
                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                _ibar()
                rocdl.s_setprio(1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * BLOCK_K)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
                rocdl.s_setprio(1)
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if _nt_vmcnt >= 0:
                    _llvm.inline_asm(
                        res=None,
                        operands_=[],
                        asm_string=f"s_waitcnt vmcnt({_nt_vmcnt})",
                        constraints="",
                        has_side_effects=True,
                    )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            k = K_ITERS - 2
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b0_frag = b_s2r.load(b_next0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            a0_frag = a_s2r.load(a_cur0)
            a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
            wait_barrier(0)
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            wave_n_offset = wave_n * (N_TILES_B * 16)
            wave_m_offset = wave_m * (N_TILES_A * 16)
            base_row = m_row + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset
            _store_quadrants(
                store_c, c00_frag, c01_frag, c10_frag, c11_frag, base_row, base_col, LDS_BLOCK_M, LDS_BLOCK_N
            )

        if const_expr(persistent):
            for t in range(pid, total_tiles, nsms):
                tt = xcd_remap_pid_u(t, total_tiles, num_xcd)
                gb, ts, ms, me = _find_group(tt)
                _do_tile(tt, gb, ts, ms, me)
        else:
            tt = xcd_remap_pid_u(pid, total_tiles, num_xcd)
            gb, ts, ms, me = _find_group(tt)
            _do_tile(tt, gb, ts, ms, me)

    def _grid_and_attrs(m_total, c_n):
        """Tile count -> grid width, plus the launch value attrs."""
        n_blocks = ceildiv(c_n, BLOCK_N)
        upper = (ceildiv(m_total, BLOCK_M) + G) * n_blocks
        ncus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        _cap = ncus if cap_cu <= 0 else min(int(cap_cu), ncus)
        # persistent: cap to _cap WGs. non-persistent: full grid, over-launched WGs s_endpgm.
        grid_x = arith.select(upper < _cap, upper, fx.Int32(_cap)) if persistent else upper
        attrs = make_value_attrs(waves_per_eu, 128 if (agpr_inplace and acc_mode == "agpr") else 0, "512,512")
        return grid_x, attrs

    @flyc.jit
    def launch_grouped_nt_persistent(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: int,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x, attrs = _grid_and_attrs(m_total, c_n)
        kernel_grouped_nt_persistent(
            A,
            B_T,
            C,
            A_scale,
            B_scale,
            group_offs,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nt_persistent
