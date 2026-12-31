/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2024 HazyResearch
 *
 * Adapted from HipKittens (https://github.com/HazyResearch/HipKittens).
 * Modified by the Primus-Turbo team. HipKittens' MIT license is in the LICENSE of this component.
 **************************************************************************************************/

// The K loop of the Zero* GEMM tile on gfx950: the main loop of HipKittens' CDNA4 bf16 GEMM
// (kernels/cdna4/epilogue_fusion/gemm_base.cuh at aa66af16), line for line, with these changes:
//   1. The operands are the Zero* ones (operand.cuh): every K step's half is loaded from
//      op.at(k) (the tile's own rows, of `a`, of a peer's bank, or of an a2a segment) through a
//      buffer resource of the rows left from there, so rows past op.rows read as zero; our A
//      waits (op.wait) before a K step of it is loaded.
//   2. K is any multiple of 8: in the last K step the lanes whose 8 columns lie past K load from
//      past the buffer's end (zeros), and an odd step count gets one more step of zeros (the loop
//      takes steps in pairs).
//   3. Transposed, as the gfx1250 tile: kernel A is our B, kernel B our A.
//   4. No workgroup order of its own (the Schedule's), no Epilogue call (the kernel's).
// Per K step, each of the eight waves loads its 1 / 8 of the four 128 x 64 halves (two 16-byte
// buffer loads into LDS per lane and half); two stages; the MFMAs of one step run under the loads
// of the next two.
#pragma once

#include "tile/gfx950/tile_config.cuh"

namespace primus_turbo::zero_gemm::gemm_tile {

template <class Cfg> struct Mainloop {
    using Half     = typename Cfg::Half;
    using Operands = typename Cfg::Operands;
    using Acc      = typename Cfg::Acc;

    static constexpr int kHalf  = Cfg::kHalf;
    static constexpr int kKStep = Cfg::kTileK;
    // 16-byte loads per lane and half
    static constexpr int kLoads = kHalf * kKStep * (int) sizeof(bf16) / (16 * Cfg::kThreads);
    static_assert(kLoads * 16 * Cfg::kThreads == kHalf * kKStep * (int) sizeof(bf16),
                  "a half is a whole number of loads per lane");

    __device__ __forceinline__ static uint32_t sgpr(uint32_t x) {
        x = __builtin_amdgcn_readfirstlane(x);
        asm volatile("" : "+s"(x));
        return x;
    }
    __device__ __forceinline__ static const bf16 *uniform(const bf16 *p) {
        const uint64_t v  = reinterpret_cast<uint64_t>(p);
        const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (v >> 32));
        const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) v);
        return reinterpret_cast<const bf16 *>((uint64_t) hi << 32 | lo);
    }

    // A voffset past the end of every buffer resource here (their sizes are clamped below it).
    static constexpr uint32_t kOutside = 0x80000000u;

    // This lane's byte offsets of a half within row-major rows `ld` elements apart (HipKittens'
    // prefill_swizzled_offsets for a group of the workgroup's waves, with ld given), and the first
    // of the 8 columns each one loads.
    __device__ __forceinline__ static void offsets(int64_t ld, uint32_t (&off)[kLoads],
                                                   int (&first_col)[kLoads]) {
        constexpr int kBytesPerThread = Half::underlying_subtile_bytes_per_thread;
        constexpr int kBytesPerWarp   = kBytesPerThread * kittens::WARP_THREADS;
        static_assert(kBytesPerThread == 16, "16-byte loads");
        const int lane = kittens::laneid(), warp = kittens::warpid();
#pragma unroll
        for (int i = 0; i < kLoads; i++) {
            const int lane_byte =
                lane * kBytesPerThread + warp * kBytesPerWarp + i * Cfg::kWarps * kBytesPerWarp;
            const int      sub     = lane_byte / Half::underlying_subtile_bytes;
            const int      sub_row = sub / Half::underlying_subtiles_per_row;
            const int      sub_col = sub % Half::underlying_subtiles_per_row;
            const int      in_sub  = lane_byte % Half::underlying_subtile_bytes;
            const int      row     = in_sub / Half::underlying_subtile_row_bytes;
            const int      col = (in_sub % Half::underlying_subtile_row_bytes) / (int) sizeof(bf16);
            const uint32_t sw  = Half::swizzle({row, col});
            const int      g_row = (int) (sw / Half::underlying_subtile_row_bytes) +
                              sub_row * Half::underlying_subtile_rows;
            const int g_col = (int) (sw % Half::underlying_subtile_row_bytes) / (int) sizeof(bf16) +
                              sub_col * Half::underlying_subtile_cols;
            off[i]       = (uint32_t) ((g_row * ld + g_col) * (int64_t) sizeof(bf16));
            first_col[i] = g_col;
        }
    }

    // This wave's part of LDS half `h`, as an SGPR byte address.
    __device__ __forceinline__ static uint32_t lds_of(Half &h) {
        constexpr int kElemPerWarp = 16 / (int) sizeof(bf16) * kittens::WARP_THREADS;
        return sgpr((uint32_t) reinterpret_cast<uintptr_t>(&h.data[0]) +
                    kittens::warpid() * kElemPerWarp * (int) sizeof(bf16));
    }

    // The last K step whose address an operand walk computed (load_half), per operand.
    struct StepState {
        int         t    = -1;
        const bf16 *p    = nullptr;
        int         cols = 0;
    };

    // Rows h * kHalf .. + kHalf of K step t of op into this wave's part of the LDS half at `lds`;
    // rows past op.rows read as zero. kMasked: also the columns past K (a step past K: all of it),
    // which costs the K loop a few instructions per load, so only kernels for K tails have it.
    template <bool kMasked, class Op>
    __device__ __forceinline__ static void load_half(const Op &op, StepState &ss, int h, int t,
                                                     int K, const uint32_t (&off)[kLoads],
                                                     const int (&col)[kLoads], uint32_t lds) {
        const int      k = t * kKStep;
        kittens::i32x4 srd;
        int            cols = kKStep;
        if constexpr (!std::is_same_v<Op, Operand>) {
            // a walk over segments (the a2a operands): wait / at / cols cost a division each, so
            // once per K step, at the step's first half (the loop loads a step's halves back to
            // back)
            if (t != ss.t) {
                ss.t            = t;
                const bool in_k = !kMasked || k < K;
                if (in_k)
                    op.wait(k);
                ss.cols = in_k ? op.cols(k, K) : 0;
                ss.p    = op.at(in_k ? k : 0);
            }
            cols               = ss.cols;
            const bf16   *p    = uniform(ss.p + (int64_t) h * kHalf * op.ld);
            const int     rows = op.rows - h * kHalf;
            const int64_t span =
                rows <= 0 || cols <= 0 ? 0 : ((int64_t) (rows - 1) * op.ld + cols) * 2;
            srd = kittens::make_srsrc(p, (uint32_t) (span < kOutside ? span : kOutside));
        } else if constexpr (kMasked) {
            const bool in_k = k < K;
            if (in_k)
                op.wait(k);
            cols               = in_k ? op.cols(k, K) : 0;
            const bf16   *p    = uniform(op.at(in_k ? k : 0) + (int64_t) h * kHalf * op.ld);
            const int     rows = op.rows - h * kHalf;
            const int64_t span =
                rows <= 0 || cols <= 0 ? 0 : ((int64_t) (rows - 1) * op.ld + cols) * 2;
            srd = kittens::make_srsrc(p, (uint32_t) (span < kOutside ? span : kOutside));
        } else {
            op.wait(k);
            const bf16   *p    = uniform(op.at(k) + (int64_t) h * kHalf * op.ld);
            const int     rows = op.rows - h * kHalf;
            const int64_t span = rows <= 0 ? 0 : ((int64_t) (rows - 1) * op.ld + op.cols(k, K)) * 2;
            srd = kittens::make_srsrc(p, (uint32_t) (span < 0xffffffffll ? span : 0xffffffffll));
        }
        // The LDS address goes in as the intrinsic's pointer, which sets M0 from it (an M0 written
        // by hand ahead of the call does not survive: the null LDS pointer is -1, not 0).
        uint32_t m0 = lds;
#pragma unroll
        for (int i = 0; i < kLoads; i++) {
            uint32_t voff = off[i];
            if constexpr (kMasked)
                voff = col[i] < cols ? voff : kOutside;
            kittens::llvm_amdgcn_raw_buffer_load_lds(srd, (kittens::as3_uint32_ptr) (uintptr_t) m0,
                                                     16, (int) voff, 0, 0,
                                                     (int) kittens::coherency::cache_all);
            m0 += 16 * Cfg::kThreads;
        }
    }

    // C (the accumulator) of the tile over K; `a` is our A (M rows), `b` our B (N rows). smem
    // holds Cfg::kLdsBytes. AOp / BOp: Operand or a walk of their own (operand.cuh). K is a
    // multiple of Cfg::kKMultiple (8); without kMasked, of Cfg::kKPair (whole pairs of steps).
    template <bool kMasked, class AOp, class BOp>
    __device__ __forceinline__ static void run(char *smem, const AOp &a, const BOp &b, int K,
                                               Acc &C_accum) {
        using namespace kittens;
        Operands(&As) = *reinterpret_cast<Operands *>(smem);                    // kernel A = our B
        Operands(&Bs) = *reinterpret_cast<Operands *>(smem + sizeof(Operands)); // kernel B = our A
        const BOp &ka = b;
        const AOp &kb = a;

        typename Cfg::ARegs A_tile;
        typename Cfg::BRegs B_tile_0;
        typename Cfg::BRegs B_tile_1;
        zero(C_accum[0][0]);
        zero(C_accum[0][1]);
        zero(C_accum[1][0]);
        zero(C_accum[1][1]);

        const int warp_id  = kittens::warpid();
        const int warp_row = warp_id / 4;
        const int warp_col = warp_id % 4;
        // K steps; kMasked: rounded up to whole pairs (the steps past K load zeros)
        const int num_tiles = kMasked ? ((K + kKStep - 1) / kKStep + 1) / 2 * 2 : K / kKStep;

        const uint32_t a_lds_00 = lds_of(As[0][0]), a_lds_01 = lds_of(As[0][1]);
        const uint32_t a_lds_10 = lds_of(As[1][0]), a_lds_11 = lds_of(As[1][1]);
        const uint32_t b_lds_00 = lds_of(Bs[0][0]), b_lds_01 = lds_of(Bs[0][1]);
        const uint32_t b_lds_10 = lds_of(Bs[1][0]), b_lds_11 = lds_of(Bs[1][1]);

        int      tic = 0;
        int      toc = 1;
        uint32_t swizzled_offsets_A[kLoads], swizzled_offsets_B[kLoads];
        int      cols_A[kLoads], cols_B[kLoads];
        offsets(ka.ld, swizzled_offsets_A, cols_A);
        offsets(kb.ld, swizzled_offsets_B, cols_B);
        StepState sa, sb;

        load_half<kMasked>(kb, sb, 0, 0, K, swizzled_offsets_B, cols_B, b_lds_00);
        load_half<kMasked>(ka, sa, 0, 0, K, swizzled_offsets_A, cols_A, a_lds_00);
        load_half<kMasked>(kb, sb, 1, 0, K, swizzled_offsets_B, cols_B, b_lds_01);
        load_half<kMasked>(ka, sa, 1, 0, K, swizzled_offsets_A, cols_A, a_lds_01);

        if (warp_row == 1) {
            __builtin_amdgcn_s_barrier();
        }

        asm volatile("s_waitcnt vmcnt(4)");
        __builtin_amdgcn_s_barrier();

        load_half<kMasked>(kb, sb, 0, 1, K, swizzled_offsets_B, cols_B, b_lds_10);
        load_half<kMasked>(ka, sa, 0, 1, K, swizzled_offsets_A, cols_A, a_lds_10);
        load_half<kMasked>(kb, sb, 1, 1, K, swizzled_offsets_B, cols_B, b_lds_11);

        asm volatile("s_waitcnt vmcnt(6)");
        __builtin_amdgcn_s_barrier();

#pragma unroll
        for (int tile = 0; tile < num_tiles - 2; tile += 2) {

            auto st_subtile_b = subtile_inplace<32, kKStep>(Bs[0][0], {warp_col, 0});
            load(B_tile_0, st_subtile_b);
            auto st_subtile_a = subtile_inplace<64, kKStep>(As[0][0], {warp_row, 0});
            load(A_tile, st_subtile_a);
            load_half<kMasked>(ka, sa, 1, tile + 1, K, swizzled_offsets_A, cols_A, a_lds_11);
            asm volatile("s_waitcnt lgkmcnt(8)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][0], A_tile, B_tile_0, C_accum[0][0]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            st_subtile_b = subtile_inplace<32, kKStep>(Bs[0][1], {warp_col, 0});
            load(B_tile_1, st_subtile_b);
            load_half<kMasked>(kb, sb, 0, tile + 2, K, swizzled_offsets_B, cols_B, b_lds_00);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][1], A_tile, B_tile_1, C_accum[0][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_a = subtile_inplace<64, kKStep>(As[0][1], {warp_row, 0});
            load(A_tile, st_subtile_a);
            load_half<kMasked>(ka, sa, 0, tile + 2, K, swizzled_offsets_A, cols_A, a_lds_00);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[1][0], A_tile, B_tile_0, C_accum[1][0]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            st_subtile_b = subtile_inplace<32, kKStep>(Bs[1][0], {warp_col, 0});
            load(B_tile_0, st_subtile_b);
            load_half<kMasked>(kb, sb, 1, tile + 2, K, swizzled_offsets_B, cols_B, b_lds_01);
            asm volatile("s_waitcnt vmcnt(6)");
            __builtin_amdgcn_s_barrier();

            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[1][1], A_tile, B_tile_1, C_accum[1][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_a = subtile_inplace<64, kKStep>(As[1][0], {warp_row, 0});
            load(A_tile, st_subtile_a);
            load_half<kMasked>(ka, sa, 1, tile + 2, K, swizzled_offsets_A, cols_A, a_lds_01);
            asm volatile("s_waitcnt lgkmcnt(8)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][0], A_tile, B_tile_0, C_accum[0][0]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            st_subtile_b = subtile_inplace<32, kKStep>(Bs[1][1], {warp_col, 0});
            load(B_tile_1, st_subtile_b);
            load_half<kMasked>(kb, sb, 0, tile + 3, K, swizzled_offsets_B, cols_B, b_lds_10);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][1], A_tile, B_tile_1, C_accum[0][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_a = subtile_inplace<64, kKStep>(As[1][1], {warp_row, 0});
            load(A_tile, st_subtile_a);
            load_half<kMasked>(ka, sa, 0, tile + 3, K, swizzled_offsets_A, cols_A, a_lds_10);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[1][0], A_tile, B_tile_0, C_accum[1][0]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            load_half<kMasked>(kb, sb, 1, tile + 3, K, swizzled_offsets_B, cols_B, b_lds_11);
            asm volatile("s_waitcnt vmcnt(6)");
            __builtin_amdgcn_s_barrier();

            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[1][1], A_tile, B_tile_1, C_accum[1][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
        }

        {
            const int tile = num_tiles - 2;

            auto st_subtile_b = subtile_inplace<32, kKStep>(Bs[tic][0], {warp_col, 0});
            load(B_tile_0, st_subtile_b);
            auto st_subtile_a = subtile_inplace<64, kKStep>(As[tic][0], {warp_row, 0});
            load(A_tile, st_subtile_a);
            load_half<kMasked>(ka, sa, 1, tile + 1, K, swizzled_offsets_A, cols_A, a_lds_11);
            __builtin_amdgcn_s_barrier();
            asm volatile("s_waitcnt lgkmcnt(0)");

            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][0], A_tile, B_tile_0, C_accum[0][0]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_b = subtile_inplace<32, kKStep>(Bs[tic][1], {warp_col, 0});
            load(B_tile_1, st_subtile_b);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][1], A_tile, B_tile_1, C_accum[0][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_a = subtile_inplace<64, kKStep>(As[tic][1], {warp_row, 0});
            load(A_tile, st_subtile_a);
            asm volatile("s_waitcnt vmcnt(4)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[1][0], A_tile, B_tile_0, C_accum[1][0]);
            mma_ABt(C_accum[1][1], A_tile, B_tile_1, C_accum[1][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
            tic ^= 1, toc ^= 1;
        }

        {
            auto st_subtile_b = subtile_inplace<32, kKStep>(Bs[tic][0], {warp_col, 0});
            load(B_tile_0, st_subtile_b);
            auto st_subtile_a = subtile_inplace<64, kKStep>(As[tic][0], {warp_row, 0});
            load(A_tile, st_subtile_a);
            asm volatile("s_waitcnt vmcnt(2)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][0], A_tile, B_tile_0, C_accum[0][0]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_b = subtile_inplace<32, kKStep>(Bs[tic][1], {warp_col, 0});
            load(B_tile_1, st_subtile_b);
            asm volatile("s_waitcnt vmcnt(0)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[0][1], A_tile, B_tile_1, C_accum[0][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();

            st_subtile_a = subtile_inplace<64, kKStep>(As[tic][1], {warp_row, 0});
            load(A_tile, st_subtile_a);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            __builtin_amdgcn_s_setprio(1);
            mma_ABt(C_accum[1][0], A_tile, B_tile_0, C_accum[1][0]);
            mma_ABt(C_accum[1][1], A_tile, B_tile_1, C_accum[1][1]);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_s_barrier();
        }

        if (warp_row == 0) {
            __builtin_amdgcn_s_barrier();
        }
    }
};

} // namespace primus_turbo::zero_gemm::gemm_tile
