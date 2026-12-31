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

"""The device code: the grouped NN tile (the gradient of a: ``b[g]`` is ``[k, n]``, read transposed from LDS), the
kernel that resolves the group of every tile on the GPU from ``group_offs``, and its launch (``compile_grouped_nn``).

One workgroup is 8 waves, 2 along m by 4 along n, and computes one tile of 256 (or 128) x 256 of one group's output,
MFMA 16x16x128 on FP8 operands (E4M3 or E5M2 each, ``cbsz`` / ``blgp``), the per-tensor scales applied in the
epilogue. The grid is launched for the most tiles the shape can have; the workgroups past the real count end at once
(one tile per workgroup), or a persistent grid of at most ``cap_cu`` workgroups strides over the tiles.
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
    S2RLoaderShear,
    S2RLoaderTr,
    StoreCPerTensor,
    StoreCPerTensorCShuffle,
    StoreCPerTensorRowN,
    _lane_tbl_count_le,
    _lane_tbl_get,
    _lane_tbl_load,
    _lane_tbl_scan,
    _sgpr_tbl_load,
    _sgpr_tbl_pick,
    _sgpr_tbl_scan,
    asm_mma_do,
    compute_global_swizzle,
    compute_global_swizzle_nn,
    compute_global_swizzle_shear,
    make_fp8_buffer_tensor_rebased,
    make_value_attrs,
    mask_a_tail,
    shear_mbias,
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

# Deepest K loop the row-merged store still pays for: its saving is per-tile, so a deeper tile amortises it.
_NN_ROWN_MAX_KI = 32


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


def _nn_b_tr_issue(b_s2r, lds_src, vmcnt=None):
    """Issue every B tile's transpose reads of one LDS stage and leave them in flight.
    Like S2RLoaderTr.load minus its trailing drain, so the caller places the drain where
    the operand is consumed (_nn_b_tr_mfma) or lets a later scored wait cover it."""
    return [b_s2r._issue_one(lds_src, t, None, vmcnt) for t in range_constexpr(b_s2r.n_tiles)]


def _nn_b_tr_mfma(mfma, raw, a_frag, c):
    """Consume _nn_b_tr_issue's in-flight reads one B tile at a time (wait that tile, run
    its mfma column) so LDS latency hides behind mfma. Needed because the inline-asm reads
    are unscored. Returns accumulators plus assembled b fragments for a later reusing group."""
    n_rd = len(raw[0])  # ds_read per B tile
    b_frag = []
    for j in range_constexpr(mfma.n_tiles_b):
        # lgkm retires in issue order, so the tail still outstanding is the later tiles'.
        S2RLoaderTr._wait_lgkmcnt(n_rd * (mfma.n_tiles_b - 1 - j))
        rocdl.sched_barrier(0)  # nothing may cross a hand-written wait the backend cannot see
        b_frag.append(S2RLoaderTr._assemble(raw[j]))
        for i in range_constexpr(mfma.n_tiles_a):
            c[mfma.idx(i, j)] = mfma._do_mma(a_frag[i], b_frag[j], c[mfma.idx(i, j)])
    return c, b_frag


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


def compile_grouped_nn(
    *,
    K: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,  # end-of-iter vmcnt budget: -2 derives it from the streams (below), -1 disables
    num_xcd: int = 8,
    agpr_inplace: bool = True,
    acc_mode: str = "agpr",  # "agpr" = AGPR in-place (mma mode 2); "vgpr" = VGPR in-place (mode 3)
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
    group_m: int = 0,
    group_n: int = 0,  # >0 (with group_m): 2D swizzle in group_n-wide N bands, for big-N L2 reuse
    store_cshuffle: bool = False,  # True = LDS-staged 128b CShuffle store; False = scalar buffer_store_short
    sched_schedbar: bool = False,  # True = before-mfma s_barrier -> sched_barrier(0) (no runtime WG sync)
    persistent: bool = True,  # True = scf.for tile loop, fixed grid; False = one tile/WG + s_endpgm guard
    cap_cu: int = -1,  # >0: cap the grid to this many WGs (reserve CUs for comm overlap); <=0: full device
    i64_traverse: bool = False,  # B[K,N] traversal via per-load i64 SRD re-base (lifts G*K*n < 2^32 cap)
    nn_halfn: bool = True,  # skip the all-OOB b1 half on the last N-block if c_n%BLOCK_N in (0, LDS_BLOCK_N]
    nn_halfn_noload: bool = False,  # (with nn_halfn) also drop its b1 loads; then vmcnt(0) per K-iter
    cstore_aux: int = 0,  # C-store aux bits (1 = GLC): keeps write-once dx out of L2 so B stays resident
    nn_loop_tr_vmcnt: int = -1,  # B transpose-read vmcnt hint; -1 = none (the K-iter rendezvous covers it)
    N: int = 0,  # compile-time output width (0 = unknown); lets _col_safe drop the column OOB select
    nn_b0_dist2: bool = False,  # distance-2 B0 prefetch: 3rd LDS buffer avoids the g2s WAR stall (+16 KB)
    nn_kshear: bool = True,  # K%128==64: per-row line-aligned A loads; False = raw K-block loads
    nn_elgk: bool = True,  # graded B transpose-read drain inside the mfma; False = lgkmcnt(0) per stage
    nn_esplit: int = 4,  # epilogue store batches, see _E_SCHED; 0 = one burst after the barrier
):
    """Persistent (CPU-sync-free) grouped NN dgrad: a fixed grid of WGs strides the tile
    space via scf.for. ``group_m``/``group_n`` select the L2-reuse swizzle (row-major
    fallback for small/skewed groups)."""
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K
    _rem_n = N % BLOCK_N if N > 0 else 0
    _bnd_ntb = (
        ceildiv(_rem_n, 64)  # 4 waves x 16 columns per tile
        if (nn_halfn and not nn_halfn_noload and not store_cshuffle and 0 < _rem_n <= (N_TILES_B - 1) * 64)
        else N_TILES_B
    )
    _col_safe = N > 0 and (N % BLOCK_N == 0 or (nn_halfn and _rem_n == _bnd_ntb * 64))
    # Row-merged store, full body only: fewer write requests, which a power-capped part returns as clock.
    _nn_rown = (
        _col_safe
        and not store_cshuffle
        and N_TILES_B % 2 == 0
        and not out_fp16
        and K_ITERS <= _NN_ROWN_MAX_KI
    )
    _nb_c = ceildiv(N, BLOCK_N) if N > 0 else 0  # compile-time N-block count (0 = take it from c_n)
    # Group-offs table form (see _SGPR_GO_MAX_G): SGPR/s_buffer_load vs lane-resident gather.
    _sgo = G <= _SGPR_GO_MAX_G
    _b32 = N > 0 and G * K * N < 2**31
    _B_GRP = K * N if _b32 else 1
    # A (dY) row pitch is K, so K%128!=0 straddles every other row's K-block across a cache
    # line (two L1->L2 requests). Fetching each row's enclosing line restores one request/row;
    # halves rotate over 3 LDS slots. Needs the CShuffle pool's LDS, so the two are exclusive.
    _kshear = nn_kshear and K % BLOCK_K == 64 and not store_cshuffle
    _cshuf_lds = store_cshuffle or not _kshear
    # M-axis twin of the half-N skip: a group's last M-block runs mfma whose stores the row band drops.
    _halfm = not store_cshuffle and not _kshear
    # Graded B drain only applies to the inline-asm transpose reads: the intrinsic path is
    # scored, so the backend already interleaves incremental waits with the mfma there.
    _elgk = nn_elgk and agpr_inplace and acc_mode == "agpr"
    # The split reorders the quadrants of the scalar epilogue; the LDS-staged CShuffle one
    # shares a single staging buffer across them and has to keep the emitted order.
    _esplit = 0 if store_cshuffle else nn_esplit

    _cshuf_ty = fx.Float16 if out_fp16 else fx.BFloat16
    _cshuf_n = 8 * 16 * (N_TILES_B * 16)

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        if _kshear:
            # 3rd slot per A half: holds the partner (k-1) window the splice reads.
            A_lds_prev_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
            A_lds_prev_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        if nn_b0_dist2:
            # 3rd B0 buffer (distance-2 rotate); allocated only when enabled -> default 0 LDS.
            B_lds_next2_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        if _cshuf_lds:
            C_lds_shuffle: fx.Array[_cshuf_ty, _cshuf_n, 16]

    @flyc.kernel(name="kernel_grouped_nn_persistent", known_block_size=[512, 1, 1])
    def kernel_grouped_nn_persistent(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 view of int64 [G+1]: entry g is the low word at i32[2*g]
        c_n: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)  # materialize before S2RLoaderTr (dense NN note)
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        # Compile-time N folds the tile-swizzle divisors to magic multiplies (no v_rcp_iflag
        # division ahead of the first g2s).
        n_blocks = fx.Int32(_nb_c) if _nb_c else ceildiv(c_n, BLOCK_N)

        # On-device group scan; entry g of the tile prefix _tcs is the first tile id of group g.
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
            m_total = _gt[G]
        else:
            # Lane-parallel scan: lane g holds tile prefix _tcs[g] via one wave scan (no O(G) carry).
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
            m_total = _lane_tbl_get(_g0, G)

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

        # Inlined free function so the ast-rewriter does not collect the loaders as scf.for iter_args.
        def _do_tile(t):
            # XCD remap of the tile id (bijection; identity when num_xcd<=1) for per-XCD L2 reuse of B[g].
            tt = xcd_remap_pid_u(t, total_tiles, num_xcd)
            # tt -> owning group via the tile prefix table (no per-tile O(G) rescan of group_offs).
            group_b, tile_start, m_start, m_end = _find_group(tt)
            local = tt - tile_start
            # L2-reuse tile swizzle (group_n band -> group_m 1D -> row-major fallback for small groups).
            local_block_m, block_n = _grouped_block_mn(
                local, m_start, m_end, n_blocks, BLOCK_M, group_m, group_n, n_blocks_c=_nb_c, unsigned=True
            )

            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            m_row = m_start + local_block_m * BLOCK_M
            # Tile bases fold into the i64 SRD base; in-tile offsets stay int32. All values are
            # non-negative, so index_castui: a signed cast adds a 64-bit multiply-and-carry chain.
            cn_i = arith.index(N) if const_expr(_b32) else arith.index_cast(T.index, c_n)
            # Sheared A: the line-aligned windows start up to (m_row*K)%128 bytes before the
            # tile's first row, so the SRD base drops back by that much and every A offset
            # adds it again (m_row*K == 0 => the bias is 0, so the base never goes negative).
            _mb = shear_mbias(m_row, K % BLOCK_K) if const_expr(_kshear) else None
            a_base = uindex(m_row) * arith.index(K)
            a_nrec = (uindex(m_total) - uindex(m_row)) * arith.index(K)
            if const_expr(_kshear):
                a_base = a_base - uindex(_mb)
                a_nrec = a_nrec + uindex(_mb)
            if const_expr(_b32):
                # Whole B fits in int32 -> base/extent are one int32 add and one int32 subtract.
                _b_off = group_b + block_n * fx.Int32(BLOCK_N)
                b_base = uindex(_b_off)
                b_nrec = arith.index(G * K * N) - b_base
            else:
                b_base = arith.index_cast(T.index, group_b) * arith.index(K) * cn_i + arith.index_cast(
                    T.index, block_n * BLOCK_N
                )
                b_nrec = (arith.index(G) - arith.index_cast(T.index, group_b)) * arith.index(
                    K
                ) * cn_i - arith.index_cast(T.index, block_n * BLOCK_N)
            A0_gl_offset = 0
            A1_gl_offset = LDS_BLOCK_M * K
            B0_gl_offset = 0
            B1_gl_offset = LDS_BLOCK_N

            gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
            gB = make_fp8_buffer_tensor_rebased(B, F8_IR_t, b_base, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            _nnwz = True  # wave-swizzle dgrad B
            if const_expr(_kshear):
                # LDS_BLOCK_M is even, so the A1 half's rows have the same line offset as the
                # A0 half's: one offset list and one reader serve both.
                gl_off_a = compute_global_swizzle_shear(
                    lane_id, wave_id, K, N_LDS_ROUNDS, m_row, K % BLOCK_K, up=True
                )
            else:
                gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, c_n, N_LDS_ROUNDS, wswz=_nnwz)

            # AGPR in-place accum (mode 2) when agpr_inplace -> off the VGPR file (spill-free).
            mfma = _build_mfma(
                N_TILES_A,
                N_TILES_B,
                cbsz,
                blgp,
                asm_mode=("2" if acc_mode == "agpr" else "3") if agpr_inplace else None,
            )

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            # A0's window -1 sits one K-block before the SRD base, so it rides the per-lane
            # offset (a negative soffset would underflow the buffer range check). The rows it
            # takes out of range are the even ones, which never read the partner window.
            a_pv_g2s = (
                G2SLoader(a_div, [o - fx.Int32(BLOCK_K) for o in gl_off_a], N_LDS_STEPS_A, F8_IR_t, wave_id)
                if const_expr(_kshear)
                else a_g2s
            )
            # B[K,N] is the contraction-traversal operand: i64 mode re-bases its SRD per load.
            b_rebase = (B, F8_IR_t, b_base, b_nrec) if i64_traverse else None
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id, rebase=b_rebase)
            a_s2r = (
                S2RLoaderShear(wave_m, N_TILES_A, m_row, K % BLOCK_K, up=True)
                if const_expr(_kshear)
                else S2RLoader(wave_m, N_TILES_A)
            )

            def _ld_a(cur, prev):
                """A fragment; the sheared reader splices the current and partner windows."""
                if const_expr(_kshear):
                    return a_s2r.load(cur, prev)
                return a_s2r.load(cur)

            def _rot_a(prev, cur, nxt):
                """Advance one A half by a phase: 3-slot rotate when sheared, otherwise a
                2-slot swap with ``prev`` aliased to the slot being read."""
                if const_expr(_kshear):
                    return cur, nxt, prev
                return nxt, nxt, cur

            # Inline-asm ds_read_b64_tr_b8 keeps load/mfma overlap (the intrinsic forces
            # vmcnt(0)); needs agpr_alloc>0.
            b_s2r = S2RLoaderTr(
                wave_n, N_TILES_B, 32, inline_asm=(agpr_inplace and acc_mode == "agpr"), wswz=_nnwz
            )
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
                )
            else:
                store_c = (StoreCPerTensorRowN if const_expr(_nn_rown) else StoreCPerTensor)(
                    A_scale,
                    B_scale,
                    C,
                    m_end,
                    c_n,
                    mfma.idx,
                    N_TILES_A,
                    N_TILES_B,
                    _out_ty,
                    store_aux=cstore_aux,
                    col_safe=_col_safe,
                )

            if const_expr(_bnd_ntb < N_TILES_B):
                mfma_b = _build_mfma(
                    N_TILES_A,
                    _bnd_ntb,
                    cbsz,
                    blgp,
                    asm_mode=("2" if acc_mode == "agpr" else "3") if agpr_inplace else None,
                )
                b_s2r_b = S2RLoaderTr(
                    wave_n,
                    _bnd_ntb,
                    _bnd_ntb * 16,
                    inline_asm=(agpr_inplace and acc_mode == "agpr"),
                    wswz=_nnwz,
                )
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
                    store_aux=cstore_aux,
                    col_safe=_col_safe,
                )

            # Before-mfma scheduling barrier; after-mfma barriers stay real (gfx950
            # mfma-src/ds-read VGPR-overlap race).
            def _ibar():
                if const_expr(sched_schedbar):
                    rocdl.sched_barrier(0)
                else:
                    rocdl.s_barrier()

            # wave_m 0 runs one barrier ahead and reads iteration k's A.0 fill at the top of k + 2, after the
            # barrier that pairs with wave_m 1's c11 barrier of k + 1, which the graded drains do not cover.
            # -2 lands the fill at the end of k, where at most b_cur1's N_LDS_STEPS_B loads follow it. As in
            # stock, a literal would be read against the A stream's width, which BLOCK_M halves.
            _derive_drain = nt_vmcnt == -2
            _nt_vmcnt = N_LDS_STEPS_B if _derive_drain else nt_vmcnt

            wave_n_offset = wave_n * (N_TILES_B * 16)
            wave_m_offset = wave_m * (N_TILES_A * 16)
            base_row = m_row + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset

            # Half-N skip: on the boundary block the b1 column half is all-OOB; the nq==1 body
            # drops only its mfma+stores, leaving g2s/barriers unchanged (race-free).
            def _do_body(nq, mq=2):
                _full = nq == 2  # nq==2 full; nq in {0,1} half (skip c01/c11 mfma+store)
                _mfull = mq == 2  # mq==1 half-M: skip the fully-masked a1 half (c10/c11)
                _ld_b1 = nq != 0  # nq==0 half-noload: drop the all-OOB b1 g2s too
                _bnd = not _full and _bnd_ntb < N_TILES_B
                _mm = mfma_b if _bnd else mfma
                _bs2r = b_s2r_b if _bnd else b_s2r
                _st = store_c_b if _bnd else store_c
                _nacc = N_TILES_A * (_bnd_ntb if _bnd else N_TILES_B)
                _bcol = block_n * BLOCK_N + wave_n * (_bnd_ntb * 16) if _bnd else base_col
                # Half body (nq==1): b1's g2s is re-aimed at b0, so its loads hit L2 instead of HBM past c_n.
                _b1_off = B1_gl_offset if _full else B0_gl_offset
                # Half-M body: a1 is re-aimed, not dropped, so load counts and graded drains stay full.
                _a1_off = A1_gl_offset if _mfull else A0_gl_offset
                # Lower in-flight count only over-drains; gfx950 retires vmcnt out of order, so leave slack.
                _wi = _w1 = (0) if nq == 0 else (N_LDS_STEPS_A + N_LDS_STEPS_B)
                # With the derived drain, a_next0 (K-tile 1) lands here too: it is read after the barrier that
                # pairs with wave_m 1's first c11 barrier. Only b_next1 may stay in flight.
                _w2 = (0) if nq == 0 else (N_LDS_STEPS_B if _derive_drain else N_LDS_STEPS_A + N_LDS_STEPS_B)
                # Graded drain: vmcnt rides the phase-trailing barriers that separate a fill from its
                # reader; nq==0 keeps the fully-drained rendezvous.
                _nd = 2 * (N_LDS_STEPS_A + N_LDS_STEPS_B)

                def _dbar():
                    if nq == 0:
                        rocdl.s_barrier()
                    else:
                        wait_barrier(_nd)

                a_cur0 = lds.A_lds_cur_0
                a_cur1 = lds.A_lds_cur_1
                a_next0 = lds.A_lds_next_0
                a_next1 = lds.A_lds_next_1
                # Sheared: a third slot per half carries the partner (k-1) window. A0 rotates
                # (prev, cur, next) with its distance-2 fill landing in the just-freed prev;
                # A1 keeps its distance-1 fill but aims it at the free slot instead of prev.
                a_prev0 = lds.A_lds_prev_0 if const_expr(_kshear) else a_cur0
                a_prev1 = lds.A_lds_prev_1 if const_expr(_kshear) else a_cur1
                b_cur0 = lds.B_lds_cur_0
                b_cur1 = lds.B_lds_cur_1
                b_next0 = lds.B_lds_next_0
                b_next1 = lds.B_lds_next_1
                c00 = [_mm.zero_value] * _nacc
                c01 = [_mm.zero_value] * _nacc
                c10 = [_mm.zero_value] * _nacc if _mfull else None
                c11 = [_mm.zero_value] * _nacc if _mfull else None

                b_g2s.load(b_cur0, B0_gl_offset + arith.index(0 * BLOCK_K) * cn_i)
                a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
                if const_expr(_ld_b1):
                    b_g2s.load(b_cur1, _b1_off + arith.index(0 * BLOCK_K) * cn_i)
                a_g2s.load(a_cur1, _a1_off + 0 * BLOCK_K)
                if const_expr(_kshear):
                    # Window -1 carries k-block 0's low bytes for the rows the shear displaces.
                    a_pv_g2s.load(a_prev0, A0_gl_offset + 0 * BLOCK_K)
                    a_g2s.load(a_prev1, A1_gl_offset - 1 * BLOCK_K)
                # Persistent needs the unconditional barrier across tiles; with one tile/WG the
                # divergent `if wave_m==1` barrier is correct.
                if const_expr(persistent):
                    rocdl.s_barrier()
                else:
                    if wave_m == 1:
                        rocdl.s_barrier()
                wait_barrier(_w1)
                b_g2s.load(b_next0, B0_gl_offset + arith.index(1 * BLOCK_K) * cn_i)
                a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
                if const_expr(_ld_b1):
                    b_g2s.load(b_next1, _b1_off + arith.index(1 * BLOCK_K) * cn_i)
                # K_ITERS == 2 skips the main loop, so the tail reads a_next0 before its own
                # wait_barrier(0). _w2 already lands b_next0; drain fully because the body
                # variants (_full / _mfull / _ld_b1) each issue a different load count.
                wait_barrier(0 if K_ITERS == 2 else _w2)

                for k in range_constexpr(K_ITERS - 2):
                    # b0's reads are not drained here: a0 is read after them and lgkm retires in
                    # order, so the wait the backend emits for a0 also covers b0 for this wave's
                    # mfma. That wait lands after the barrier below, and lgkmcnt counts only this
                    # wave's reads. Non-persistent, wave_m 0 runs one barrier ahead (the wave_m == 1
                    # prologue barrier) and refills b_cur0 right after its next barrier, which pairs
                    # with this one, so wave_m 1's b0 reads must retire before this barrier.
                    b0_frag = _bs2r.load(b_cur0, vmcnt=nn_loop_tr_vmcnt, drain=not _elgk)
                    a0_frag = _ld_a(a_cur0, a_prev0)
                    a_g2s.load(a_next1, _a1_off + (k + 1) * BLOCK_K)
                    if const_expr(persistent):
                        _ibar()  # every wave ran the prologue barrier: no group runs ahead
                    else:
                        _lds_barrier()  # lgkmcnt(0) + s_barrier
                    rocdl.s_setprio(1)
                    c00 = _mm.call(a0_frag, b0_frag, c00)
                    rocdl.s_setprio(0)
                    _dbar()
                    if const_expr(_full):
                        # a0 is resident here, so nothing scored follows to carry b1's wait:
                        # issue now (keeping the g2s and the barrier as latency cover) and
                        # drain per tile inside the mfma column below.
                        if const_expr(_elgk):
                            b1_raw = _nn_b_tr_issue(_bs2r, b_cur1, nn_loop_tr_vmcnt)
                        else:
                            b1_frag = _bs2r.load(b_cur1, vmcnt=nn_loop_tr_vmcnt)
                    b_g2s.load(b_cur0, B0_gl_offset + arith.index((k + 2) * BLOCK_K) * cn_i)
                    _ibar()
                    rocdl.s_setprio(1)
                    if const_expr(_full):
                        if const_expr(_elgk):
                            c01, b1_frag = _nn_b_tr_mfma(_mm, b1_raw, a0_frag, c01)
                        else:
                            c01 = _mm.call(a0_frag, b1_frag, c01)
                    rocdl.s_setprio(0)
                    _dbar()
                    if const_expr(_mfull):
                        a1_frag = _ld_a(a_cur1, a_prev1)
                    # Sheared: a_prev0 held window k-1, consumed by the c00/c01 mfma above, and
                    # is the slot this distance-2 fill reuses. Unsheared it aliases a_cur0.
                    a_g2s.load(a_prev0, A0_gl_offset + (k + 2) * BLOCK_K)
                    _ibar()
                    rocdl.s_setprio(1)
                    if const_expr(_mfull):
                        c10 = _mm.call(a1_frag, b0_frag, c10)
                    rocdl.s_setprio(0)
                    rocdl.s_barrier()
                    if const_expr(_ld_b1):
                        b_g2s.load(b_cur1, _b1_off + arith.index((k + 2) * BLOCK_K) * cn_i)
                    if nq == 0:
                        wait_barrier(_wi)
                    else:
                        _ibar()
                    rocdl.s_setprio(1)
                    if const_expr(_full and _mfull):
                        c11 = _mm.call(a1_frag, b1_frag, c11)
                    rocdl.s_setprio(0)
                    _dbar()
                    if _nt_vmcnt >= 0:
                        _llvm.inline_asm(
                            res=None,
                            operands_=[],
                            asm_string=f"s_waitcnt vmcnt({_nt_vmcnt})",
                            constraints="",
                            has_side_effects=True,
                        )
                    a_prev0, a_cur0, a_next0 = _rot_a(a_prev0, a_cur0, a_next0)
                    a_prev1, a_cur1, a_next1 = _rot_a(a_prev1, a_cur1, a_next1)
                    b_cur0, b_next0 = b_next0, b_cur0
                    b_cur1, b_next1 = b_next1, b_cur1

                k = K_ITERS - 2
                b0_frag = _bs2r.load(b_cur0, drain=not _elgk)
                a0_frag = _ld_a(a_cur0, a_prev0)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c00 = _mm.call(a0_frag, b0_frag, c00)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if const_expr(_full):
                    if const_expr(_elgk):
                        b1_raw = _nn_b_tr_issue(_bs2r, b_cur1)
                    else:
                        b1_frag = _bs2r.load(b_cur1)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                if const_expr(_full):
                    if const_expr(_elgk):
                        c01, b1_frag = _nn_b_tr_mfma(_mm, b1_raw, a0_frag, c01)
                    else:
                        c01 = _mm.call(a0_frag, b1_frag, c01)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if const_expr(_mfull):
                    a1_frag = _ld_a(a_cur1, a_prev1)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                if const_expr(_mfull):
                    c10 = _mm.call(a1_frag, b0_frag, c10)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                # This stage feeds the last phase's c00, past the c11 mfma below and the slot
                # rotate, so its reads ride the next a0 fragment's wait with a whole mfma group
                # of cover.
                b0_frag = _bs2r.load(b_next0, drain=not _elgk)
                a_g2s.load(a_next1, _a1_off + (k + 1) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                if const_expr(_full and _mfull):
                    c11 = _mm.call(a1_frag, b1_frag, c11)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a_prev0, a_cur0, a_next0 = _rot_a(a_prev0, a_cur0, a_next0)
                a_prev1, a_cur1, a_next1 = _rot_a(a_prev1, a_cur1, a_next1)
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

                a0_frag = _ld_a(a_cur0, a_prev0)
                a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
                wait_barrier(0)
                rocdl.s_setprio(1)
                c00 = _mm.call(a0_frag, b0_frag, c00)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if const_expr(_full):
                    if const_expr(_elgk):
                        b1_raw = _nn_b_tr_issue(_bs2r, b_cur1)
                    else:
                        b1_frag = _bs2r.load(b_cur1)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                if const_expr(_full):
                    if const_expr(_elgk):
                        c01, b1_frag = _nn_b_tr_mfma(_mm, b1_raw, a0_frag, c01)
                    else:
                        c01 = _mm.call(a0_frag, b1_frag, c01)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if const_expr(_mfull):
                    a1_frag = _ld_a(a_cur1, a_prev1)
                    a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                if const_expr(_mfull):
                    c10 = _mm.call(a1_frag, b0_frag, c10)
                    if const_expr(_full):
                        c11 = _mm.call(a1_frag, b1_frag, c11)
                rocdl.s_setprio(0)
                # Epilogue store schedule: batching each quadrant behind a barrier keeps all
                # waves inside one row/column band (contiguous columns) instead of one spread
                # burst. Separator must be the barrier; a vmcnt throttle drains but never aligns.
                _store_split(
                    _st,
                    (
                        (c00, 0, 0),
                        (c01 if _full else None, 0, LDS_BLOCK_N),
                        (c10, LDS_BLOCK_M, 0),
                        (c11 if _full else None, LDS_BLOCK_M, LDS_BLOCK_N),
                    ),
                    base_row,
                    _bcol,
                    _esplit,
                )

            # Wave-uniform runtime half-N predicate (block_n is uniform per tile).
            _nb_last = n_blocks - fx.Int32(1)
            _lastw = c_n - _nb_last * fx.Int32(BLOCK_N)
            _is_half = arith.select(
                block_n == _nb_last,
                arith.select(_lastw <= fx.Int32(LDS_BLOCK_N), fx.Int32(1), fx.Int32(0)),
                fx.Int32(0),
            )
            _half_nq = 0 if const_expr(nn_halfn_noload) else 1
            _is_halfm = arith.select((m_end - m_row) <= fx.Int32(LDS_BLOCK_M), fx.Int32(1), fx.Int32(0))

            def _do_body_m():
                """Full-N body, narrowed to half-M when the group's rows end inside it. Not combined
                with half-N: one tile per group does not justify a fourth unrolled mainloop."""
                if const_expr(_halfm):
                    if _readfirstlane_i32(_is_halfm) == fx.Int32(1):
                        _do_body(2, 1)
                    else:
                        _do_body(2)
                else:
                    _do_body(2)

            if const_expr(nn_halfn):
                if _readfirstlane_i32(_is_half) == fx.Int32(1):
                    _do_body(_half_nq)
                else:
                    _do_body_m()
            else:
                _do_body_m()

        if const_expr(persistent):
            for t in range(pid, total_tiles, nsms):
                _do_tile(t)
        else:
            _do_tile(pid)

    @flyc.jit
    def launch_grouped_nn_persistent(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: int,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        n_blocks = ceildiv(c_n, BLOCK_N)
        upper = (ceildiv(m_total, BLOCK_M) + G) * n_blocks
        ncus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        _cap = ncus if cap_cu <= 0 else min(int(cap_cu), ncus)
        # persistent: cap to _cap WGs; non-persistent: full grid, over-launched WGs s_endpgm.
        grid_x = arith.select(upper < _cap, upper, fx.Int32(_cap)) if persistent else upper
        # agpr_alloc=128 when accumulating in AGPR (asm-inplace mode "2").
        attrs = make_value_attrs(waves_per_eu, 128 if (agpr_inplace and acc_mode == "agpr") else 0, "512,512")
        kernel_grouped_nn_persistent(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_offs,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nn_persistent
