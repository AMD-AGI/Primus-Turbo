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

"""The dkv reduction of the 64-head DeepSeek-V4 sparse-MLA backward (sparse_mla_bwd_v2.py): the segmented
gather-reduce of the per-slot contributions per kv row, its boundary merge, and the cast to bf16."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

# Slots a gather block stages in LDS; the driver's g_tile must not exceed it.
_GATHER_LDS_SLOTS = 1024


def build_dkv_kernels(H: int, D_V: int, D_QK: int):
    """The gather-reduce, boundary-merge and cast kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK >= D_V
    D_ROPE = D_QK - D_V

    @fx.struct
    class GatherShared:
        sv: fx.Array[fx.Int32, _GATHER_LDS_SLOTS, 16]  # this block's sorted keys
        ids: fx.Array[fx.Int32, _GATHER_LDS_SLOTS, 16]  # this block's slot indices

    @flyc.kernel(known_block_size=[64, 1, 1])
    def _dkv_segmented_gather_kernel(
        Interm: fx.Tensor,
        SortedKV: fx.Tensor,
        InvData: fx.Tensor,
        dKV_f32: fx.Tensor,
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        N_total: fx.Int32,
        g_tile: fx.Int32,
        is_first_chunk: fx.Int32,
    ):
        """1-wave deterministic zero-atomic segmented gather-reduce (U16+U4 NT loads).

        Interior KV segments write directly to dKV_f32; boundary segments record partials in
        per-block BFirst/BLast buffers for deterministic ordered reduction in Pass 2.
        """
        v4f_ty = Vec.make_type(4, fx.Float32)

        bid = fx.Int32(gpu.block_idx.x)
        lane = fx.Int32(gpu.thread_idx.x)

        bf_kv_base = fx.get_iter(BFirstKV)
        bl_kv_base = fx.get_iter(BLastKV)
        if lane == 0:
            fx.ptr_store(fx.Int32(-1), bf_kv_base + fx.Int64(bid))
            fx.ptr_store(fx.Int32(-1), bl_kv_base + fx.Int64(bid))

        start = bid * g_tile
        end = start + g_tile
        if end > N_total:
            end = N_total

        if start < end:
            sv_base = fx.get_iter(SortedKV)
            id_base = fx.get_iter(InvData)
            interm_base = fx.get_iter(Interm)
            dkv_base = fx.get_iter(dKV_f32)
            bf_val_base = fx.get_iter(BFirstVal)
            bl_val_base = fx.get_iter(BLastVal)

            lds = fx.SharedAllocator().allocate(GatherShared).peek()
            sv_lds = lds.sv.ptr
            id_lds = lds.ids.ptr
            # Stage this block's sorted keys and slot indices in LDS once, so the main loop does
            # not serialize two dependent HBM loads before each batch of interm rows.
            nlocal = end - start
            it = fx.Int32(0)
            while it * 64 < nlocal:
                p_ld = it * 64 + lane
                if p_ld < nlocal:
                    gidx = fx.Int64(start + p_ld)
                    fx.ptr_store(fx.ptr_load(sv_base + gidx), sv_lds + p_ld)
                    fx.ptr_store(fx.ptr_load(id_base + gidx), id_lds + p_ld)
                it = it + 1
            gpu.barrier()

            def load_kv_global(idx_i32):
                return fx.ptr_load(sv_base + fx.Int64(idx_i32))

            def load_kv(idx_i32):
                return fx.ptr_load(sv_lds + (idx_i32 - start))

            def load_id(idx_i32):
                return fx.ptr_load(id_lds + (idx_i32 - start))

            last_kv = load_kv(end - 1)
            if last_kv >= 0:
                prev_kv = fx.Int32(-1)
                if start > 0:
                    prev_kv = load_kv_global(start - 1)
                next_kv = fx.Int32(-1)
                if end < N_total:
                    next_kv = load_kv_global(end)

                zero_f = fx.Float32(0.0)
                d_off = fx.Int64(lane * 8)

                pos = start
                cur_kv = fx.Int32(-1)
                a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f

                while pos < end:
                    kv0 = load_kv(pos)
                    if kv0 < 0:
                        pos = pos + 1
                    else:
                        if kv0 != cur_kv:
                            if cur_kv >= 0:
                                # Mid-block flush: cur_kv < kv0 <= last_kv <= next_kv, so cur_kv != next_kv.
                                if cur_kv == prev_kv:
                                    if lane == 0:
                                        fx.ptr_store(cur_kv, bf_kv_base + fx.Int64(bid))
                                    bp = bf_val_base + fx.Int64(bid) * D_V + d_off
                                    fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), bp)
                                    fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), bp + 4)
                                else:
                                    row_ptr = dkv_base + fx.Int64(cur_kv) * D_V + d_off
                                    if is_first_chunk != 0:
                                        fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                        fx.ptr_store(
                                            Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4
                                        )
                                    else:
                                        old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                        old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                        fx.ptr_store(
                                            Vec.from_elements(
                                                [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3],
                                                fx.Float32,
                                            ),
                                            row_ptr,
                                        )
                                        fx.ptr_store(
                                            Vec.from_elements(
                                                [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7],
                                                fx.Float32,
                                            ),
                                            row_ptr + 4,
                                        )
                            cur_kv = kv0
                            a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                            a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f

                        can8 = fx.Int32(0)
                        if pos + 8 <= end:
                            if load_kv(pos + 7) == cur_kv:
                                can8 = fx.Int32(1)
                        if can8 != 0:
                            # 8-row body: one coalesced 32B index load + 8 v_readlane_b32 into
                            # SGPRs and 8 independent 1KB rows in flight.
                            idv = load_id(pos + (lane & 7))
                            ss = [fx.Int32(rocdl.readlane(T.i32, idv, u)) for u in range_constexpr(8)]
                            rs = [
                                fx.generic_load(
                                    interm_base + fx.Int64(ss[u]) * D_V + d_off,
                                    dtype=fx.BFloat16,
                                    count=8,
                                    nontemporal=True,
                                )
                                for u in range_constexpr(8)
                            ]
                            for u in range_constexpr(8):
                                a0 = a0 + rs[u][0].to(fx.Float32)
                                a1 = a1 + rs[u][1].to(fx.Float32)
                                a2 = a2 + rs[u][2].to(fx.Float32)
                                a3 = a3 + rs[u][3].to(fx.Float32)
                                a4 = a4 + rs[u][4].to(fx.Float32)
                                a5 = a5 + rs[u][5].to(fx.Float32)
                                a6 = a6 + rs[u][6].to(fx.Float32)
                                a7 = a7 + rs[u][7].to(fx.Float32)
                            pos = pos + 8
                        else:
                            can4 = fx.Int32(0)
                            if pos + 4 <= end:
                                if load_kv(pos + 3) == cur_kv:
                                    can4 = fx.Int32(1)
                            if can4 != 0:
                                ss = [load_id(pos + u) for u in range_constexpr(4)]
                                rs = [
                                    fx.generic_load(
                                        interm_base + fx.Int64(ss[u]) * D_V + d_off,
                                        dtype=fx.BFloat16,
                                        count=8,
                                        nontemporal=True,
                                    )
                                    for u in range_constexpr(4)
                                ]
                                for u in range_constexpr(4):
                                    a0 = a0 + rs[u][0].to(fx.Float32)
                                    a1 = a1 + rs[u][1].to(fx.Float32)
                                    a2 = a2 + rs[u][2].to(fx.Float32)
                                    a3 = a3 + rs[u][3].to(fx.Float32)
                                    a4 = a4 + rs[u][4].to(fx.Float32)
                                    a5 = a5 + rs[u][5].to(fx.Float32)
                                    a6 = a6 + rs[u][6].to(fx.Float32)
                                    a7 = a7 + rs[u][7].to(fx.Float32)
                                pos = pos + 4
                            else:
                                s0 = load_id(pos)
                                r0 = fx.generic_load(
                                    interm_base + fx.Int64(s0) * D_V + d_off,
                                    dtype=fx.BFloat16,
                                    count=8,
                                    nontemporal=True,
                                )
                                a0 = a0 + r0[0].to(fx.Float32)
                                a1 = a1 + r0[1].to(fx.Float32)
                                a2 = a2 + r0[2].to(fx.Float32)
                                a3 = a3 + r0[3].to(fx.Float32)
                                a4 = a4 + r0[4].to(fx.Float32)
                                a5 = a5 + r0[5].to(fx.Float32)
                                a6 = a6 + r0[6].to(fx.Float32)
                                a7 = a7 + r0[7].to(fx.Float32)
                                pos = pos + 1

                if cur_kv >= 0:
                    if cur_kv == prev_kv:
                        if lane == 0:
                            fx.ptr_store(cur_kv, bf_kv_base + fx.Int64(bid))
                        bp = bf_val_base + fx.Int64(bid) * D_V + d_off
                        fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), bp)
                        fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), bp + 4)
                    else:
                        if cur_kv == next_kv:
                            if lane == 0:
                                fx.ptr_store(cur_kv, bl_kv_base + fx.Int64(bid))
                            bp = bl_val_base + fx.Int64(bid) * D_V + d_off
                            fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), bp)
                            fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), bp + 4)
                        else:
                            row_ptr = dkv_base + fx.Int64(cur_kv) * D_V + d_off
                            if is_first_chunk != 0:
                                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
                            else:
                                old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3], fx.Float32
                                    ),
                                    row_ptr,
                                )
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7], fx.Float32
                                    ),
                                    row_ptr + 4,
                                )

    @flyc.kernel(known_block_size=[64, 1, 1])
    def _dkv_boundary_merge_kernel(
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        dKV_f32: fx.Tensor,
        n_blocks: fx.Int32,
        is_first_chunk: fx.Int32,
    ):
        """Pass 2: deterministically merge contiguous cross-block KV spans in ascending block order."""
        v4f_ty = Vec.make_type(4, fx.Float32)

        bid = fx.Int32(gpu.block_idx.x)
        lane = fx.Int32(gpu.thread_idx.x)
        bl_kv_base = fx.get_iter(BLastKV)
        kv = fx.ptr_load(bl_kv_base + fx.Int64(bid))

        if kv >= 0:
            bf_kv_base = fx.get_iter(BFirstKV)
            bf_val_base = fx.get_iter(BFirstVal)
            bl_val_base = fx.get_iter(BLastVal)
            dkv_base = fx.get_iter(dKV_f32)
            d_off = fx.Int64(lane * 8)

            bl_ptr = bl_val_base + fx.Int64(bid) * D_V + d_off
            v0 = fx.ptr_load(bl_ptr, result_type=v4f_ty)
            v1 = fx.ptr_load(bl_ptr + 4, result_type=v4f_ty)
            a0, a1, a2, a3 = v0[0], v0[1], v0[2], v0[3]
            a4, a5, a6, a7 = v1[0], v1[1], v1[2], v1[3]

            b = bid + 1
            cont = fx.Int32(1)
            while cont != 0:
                if b < n_blocks:
                    fkv = fx.ptr_load(bf_kv_base + fx.Int64(b))
                    if fkv == kv:
                        bf_ptr = bf_val_base + fx.Int64(b) * D_V + d_off
                        fv0 = fx.ptr_load(bf_ptr, result_type=v4f_ty)
                        fv1 = fx.ptr_load(bf_ptr + 4, result_type=v4f_ty)
                        a0 = a0 + fv0[0]
                        a1 = a1 + fv0[1]
                        a2 = a2 + fv0[2]
                        a3 = a3 + fv0[3]
                        a4 = a4 + fv1[0]
                        a5 = a5 + fv1[1]
                        a6 = a6 + fv1[2]
                        a7 = a7 + fv1[3]
                        b = b + 1
                    else:
                        cont = fx.Int32(0)
                else:
                    cont = fx.Int32(0)

            row_ptr = dkv_base + fx.Int64(kv) * D_V + d_off
            if is_first_chunk != 0:
                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
            else:
                old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                fx.ptr_store(
                    Vec.from_elements([old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3], fx.Float32),
                    row_ptr,
                )
                fx.ptr_store(
                    Vec.from_elements([old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7], fx.Float32),
                    row_ptr + 4,
                )

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dkv_cast_zero_rope_kernel(dKV_f32: fx.Tensor, dKV_out: fx.Tensor):
        v2f_ty = Vec.make_type(2, fx.Float32)
        row = fx.Int64(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        src_ptr = fx.get_iter(dKV_f32) + row * D_V + fx.Int64(tid * 2)
        dst_ptr = fx.get_iter(dKV_out) + row * D_QK
        vf = fx.ptr_load(src_ptr, result_type=v2f_ty)
        vbf = Vec.from_elements([vf[0].to(fx.BFloat16), vf[1].to(fx.BFloat16)], fx.BFloat16)
        fx.ptr_store(vbf, dst_ptr + fx.Int64(tid * 2))
        if const_expr(D_ROPE > 0):
            if tid < (D_ROPE // 2):
                zero_v2bf = fx.full(2, 0.0, fx.BFloat16)
                fx.ptr_store(zero_v2bf, dst_ptr + fx.Int64(D_V + tid * 2))

    @flyc.jit
    def launch_gather(
        Interm: fx.Tensor,
        SortedKV: fx.Tensor,
        InvData: fx.Tensor,
        dKV_f32: fx.Tensor,
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        N_total: fx.Int32,
        g_tile: fx.Int32,
        is_first_chunk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_blocks = (N_total + g_tile - 1) // g_tile
        _dkv_segmented_gather_kernel(
            Interm,
            SortedKV,
            InvData,
            dKV_f32,
            BFirstKV,
            BFirstVal,
            BLastKV,
            BLastVal,
            N_total,
            g_tile,
            is_first_chunk,
        ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

    @flyc.jit
    def launch_bmerge(
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        dKV_f32: fx.Tensor,
        n_blocks: fx.Int32,
        is_first_chunk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_boundary_merge_kernel(
            BFirstKV, BFirstVal, BLastKV, BLastVal, dKV_f32, n_blocks, is_first_chunk
        ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

    @flyc.jit
    def launch_cast(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_cast_zero_rope_kernel(dKV_f32, dKV_out).launch(
            grid=(num_kv, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_gather, launch_bmerge, launch_cast
