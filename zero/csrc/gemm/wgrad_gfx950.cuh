/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The weight-gradient GEMM of the Zero* ops on gfx950: dw [M, N] = a^T @ b with a [K, M] and b [K,
// N] row-major (K the tokens: the activations and gradients as they are, no transposes), split over
// K.
//
// HipKittens' CDNA4 bf16 GEMM (the NT tile, mainloop_gfx950.cuh: 256 x 256, eight waves in two
// groups one barrier apart, K steps of 64 through two LDS stages, its schedule of reads, MFMAs,
// barriers and loads as is) with the operands K-major, as HipKittens' MXFP8 8_wave_NT kernel takes
// A [K, M] and B [K, N]: every K step loads two 64 x 128 halves of a and of b (buffer loads
// straight into LDS, st_16x32_s), the waves read them transposed into col_l register tiles
// (ds_read_b64_tr_b16) and run mma_AtB (32x32x16 MFMA). Transposed like the NT tile: the kernel
// computes dw^T = b^T a (kernel A = b, kernel B = a), so a lane holds 4 consecutive columns of a
// row of dw and the shared epilogue stores whole rows.
//
// Split K: workgroup (tile, slice) runs K steps [slice * steps / S, (slice + 1) * steps / S). With
// S > 1 every slice stores its fp32 partial (system scope: the slices of a tile run on any XCD),
// bumps the tile's counter, and the slice that arrives last sums the partials in slice order (the
// result does not depend on which one that is), resets the counter and stores dw.
#pragma once

#include "gemm/epilogue.cuh"
#include "gemm/mainloop_gfx950.cuh"
#include "gemm/schedule.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

// The pieces of a segment of `a` still on their way (zero_a2a_gemm's exchanged operand): before K
// step `step` is loaded, piece c of segment src, the K blocks [ceil(c * blocks / chunks),
// ceil((c + 1) * blocks / chunks)) of `unit_steps` K steps, must have its flag at epoch. A wave
// waits once per piece (every lane spins on the same flag, one request); between pieces the check
// is one compare. All inline: a call (sdma::spin_until_ge's report) anywhere in the kernel costs
// the main loop its registers.
struct WgradArrival {
    const uint64_t *flags = nullptr;
    uint64_t        epoch = 0;
    int             src = 0, chunks = 1, blocks = 1, unit_steps = 1;
    int             next      = 0;       // the first piece not known to be in
    int             next_step = INT_MAX; // its first K step; INT_MAX: nothing to wait for

    __device__ __forceinline__ int first_step(int c) const {
        return (c * blocks + chunks - 1) / chunks * unit_steps;
    }
    __device__ __forceinline__ void wait(int step) {
        while (step >= next_step) {
            while (sdma::load_sys(flags + flag_slot(src, next)) < epoch)
                __builtin_amdgcn_s_sleep(1);
            next++;
            next_step = next < chunks ? first_step(next) : INT_MAX;
        }
    }
};

template <class Cfg> struct Wgrad {
    static constexpr int kStep = 64;  // K rows per step
    static constexpr int kHalf = 128; // columns of one operand half
    using Half                 = kittens::st_bf<kStep, kHalf, kittens::st_16x32_s>;
    using Halves               = Half[2][2]; // [stage][half]
    // a K step of the wave's 64 columns of a kernel A half (b: dw^T rows) and 32 of a kernel B half
    // (a: dw^T columns); C part [i][j]: kernel A half i x kernel B half j, 64 x 32
    using ARegs   = kittens::rt_bf<kStep, 64, kittens::col_l, kittens::rt_16x32_s>;
    using BRegs   = kittens::rt_bf<kStep, 32, kittens::col_l, kittens::rt_16x32_s>;
    using AccPart = kittens::rt_fl<64, 32, kittens::col_l, kittens::rt_32x32_s>;
    using Acc     = AccPart[2][2];
    using CStage  = typename Cfg::CStage;

    static constexpr int kLoads = kStep * kHalf * (int) sizeof(bf16) / (16 * Cfg::kThreads);
    static_assert(kLoads * 16 * Cfg::kThreads == kStep * kHalf * (int) sizeof(bf16));
    static_assert(2 * sizeof(Halves) <= (size_t) Cfg::kLdsBytes, "the operand stages do not fit");
    static_assert(Cfg::kThreads == 512 && Cfg::kTileM == 256 && Cfg::kTileN == 256);
    // float2 registers of a lane's accumulator
    static constexpr int kPartPairs = AccPart::height * AccPart::width * 8;
    static constexpr int kAccPairs  = 4 * kPartPairs;

    // This lane's byte offsets of a half within rows `ld` elements apart (mainloop_gfx950.cuh's
    // offsets, for a K-major half).
    __device__ __forceinline__ static void offsets(int64_t ld, uint32_t (&off)[kLoads]) {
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
            off[i] = (uint32_t) ((g_row * ld + g_col) * (int64_t) sizeof(bf16));
        }
    }

    __device__ __forceinline__ static uint32_t lds_of(Half &h) {
        constexpr int kElemPerWarp = 16 / (int) sizeof(bf16) * kittens::WARP_THREADS;
        return Mainloop<Cfg>::sgpr((uint32_t) reinterpret_cast<uintptr_t>(&h.data[0]) +
                                   kittens::warpid() * kElemPerWarp * (int) sizeof(bf16));
    }

    // K rows k .. k + 63, columns col .. col + 127 of op (rows ld apart, `bytes` from op to its
    // end) into this wave's part of the half at `lds`; zeros when !valid.
    __device__ __forceinline__ static void load_half(const bf16 *op, int64_t ld, int64_t bytes,
                                                     int k, int col, const uint32_t (&off)[kLoads],
                                                     uint32_t lds, bool valid) {
        const int64_t  first = (int64_t) k * ld + col;
        const bf16    *p     = Mainloop<Cfg>::uniform(op + first);
        const int64_t  left  = valid ? bytes - first * (int64_t) sizeof(bf16) : 0;
        const uint32_t range =
            Mainloop<Cfg>::sgpr((uint32_t) (left <= 0             ? 0
                                            : left < 0xffffffffll ? left
                                                                  : 0xffffffffll));
        const kittens::i32x4 srd = kittens::make_srsrc(p, range);
        uint32_t             m0  = lds;
#pragma unroll
        for (int i = 0; i < kLoads; i++) {
            kittens::llvm_amdgcn_raw_buffer_load_lds(srd, (kittens::as3_uint32_ptr) (uintptr_t) m0,
                                                     16, (int) off[i], 0, 0,
                                                     (int) kittens::coherency::cache_all);
            m0 += 16 * Cfg::kThreads;
        }
    }

    // One ds_read_b64_tr_b16 as its own asm statement. Not the builtin: the compiler cannot tell
    // these reads from the LDS the buffer loads of the next K step are writing, and waits for those
    // loads (vmcnt(0)) before the first read, so the loads would not overlap the MFMAs. Not
    // upstream's two-instruction asm either: it has no early-clobber output, and the compiler gives
    // the second read's address register to the first read's result. The caller waits for the
    // results (lgkmcnt) before using them: the compiler does not know they arrive later.
    template <int kOffset> __device__ __forceinline__ static auto read_tr(uint32_t at) {
        using v4i16 = short __attribute__((ext_vector_type(4)));
        v4i16 v;
        asm volatile("ds_read_b64_tr_b16 %0, %1 offset:%2" : "=v"(v) : "v"(at), "n"(kOffset));
        return v;
    }

    // HipKittens' col_l load of a register tile from a shared one (shared_to_register.cuh, a base
    // tile per st_16x32 subtile, stride 8: two ds_read_b64_tr_b16 per base tile).
    template <class RT, class ST>
    __device__ __forceinline__ static void load_col(RT &dst, const ST &src) {
        using v4i16 = short __attribute__((ext_vector_type(4)));
        static_assert(RT::rows == ST::rows && RT::cols == ST::cols);
        static_assert(ST::underlying_subtile_rows == RT::base_tile_rows &&
                          ST::underlying_subtile_cols == RT::base_tile_cols,
                      "one register base tile per shared subtile");
        static_assert(RT::base_tile_stride == 8 && RT::base_tile_num_strides == 1 &&
                      std::is_same_v<typename ST::shape, kittens::st_16x32_s>);
        const int      lane = kittens::laneid();
        const int      row  = (lane % 16) / 4 + lane / RT::base_tile_cols * RT::base_tile_stride;
        const int      col  = (lane % 4) * 4 + 16 * ((lane % RT::base_tile_cols) / 16);
        const uint32_t addr =
            (uint32_t) reinterpret_cast<uintptr_t>(&src.data[0]) + src.swizzle({row, col});
#pragma unroll
        for (int ii = 0; ii < ST::subtiles_per_col; ii++)
#pragma unroll
            for (int jj = 0; jj < ST::subtiles_per_row; jj++) {
                const uint32_t at = addr + (ii * ST::underlying_subtiles_per_row + jj) *
                                               ST::underlying_subtile_bytes;
                const v4i16 lo = read_tr<0>(at);
                const v4i16 hi = read_tr<4 * ST::underlying_subtile_row_bytes>(at);
                auto       &d  = dst.tiles[ii][jj].data;
                *reinterpret_cast<v4i16 *>(&d[0]) = lo;
                *reinterpret_cast<v4i16 *>(&d[2]) = hi;
            }
    }

    // C (dw^T over the tile) of K steps first_step .. first_step + steps: Mainloop::run's schedule
    // (HipKittens' 8-wave loop, two K steps per iteration, then the last two), reading col_l tiles
    // from K-major halves. Wave (warp_row, warp_col): C part [i][j] is dw^T rows
    // n0 + 128 i + 64 warp_row .. + 64 by columns m0 + 128 j + 32 warp_col .. + 32. An odd number
    // of steps gets one more that loads zeros (the loop takes pairs).
    __device__ __forceinline__ static void run(char *smem, const bf16 *a, int64_t lda,
                                               int64_t a_bytes, const bf16 *b, int64_t ldb,
                                               int64_t b_bytes, int m0, int n0, int first_step,
                                               int steps, Acc &C_accum, WgradArrival arrival) {
        using namespace kittens;
        Halves(&As) = *reinterpret_cast<Halves *>(smem);                  // kernel A = b
        Halves(&Bs) = *reinterpret_cast<Halves *>(smem + sizeof(Halves)); // kernel B = a

        ARegs A_tile;
        BRegs B_tile_0;
        BRegs B_tile_1;
        zero(C_accum[0][0]);
        zero(C_accum[0][1]);
        zero(C_accum[1][0]);
        zero(C_accum[1][1]);

        const int warp_id   = kittens::warpid();
        const int warp_row  = warp_id / 4;
        const int warp_col  = warp_id % 4;
        const int num_tiles = (steps + 1) / 2 * 2;

        const uint32_t a_lds_00 = lds_of(As[0][0]), a_lds_01 = lds_of(As[0][1]);
        const uint32_t a_lds_10 = lds_of(As[1][0]), a_lds_11 = lds_of(As[1][1]);
        const uint32_t b_lds_00 = lds_of(Bs[0][0]), b_lds_01 = lds_of(Bs[0][1]);
        const uint32_t b_lds_10 = lds_of(Bs[1][0]), b_lds_11 = lds_of(Bs[1][1]);

        uint32_t off_a[kLoads], off_b[kLoads];
        offsets(ldb, off_a);
        offsets(lda, off_b);
        // half h of K step t of kernel A (b, columns n0 + 128 h ..) / kernel B (a, m0 + 128 h ..)
        auto load_a = [&](int h, int t, uint32_t lds) {
            load_half(b, ldb, b_bytes, (first_step + t) * kStep, n0 + h * kHalf, off_a, lds,
                      t < steps);
        };
        auto load_b = [&](int h, int t, uint32_t lds) {
            if (t < steps)
                arrival.wait(first_step + t);
            load_half(a, lda, a_bytes, (first_step + t) * kStep, m0 + h * kHalf, off_b, lds,
                      t < steps);
        };
        // the wave's register tiles of stage st
        auto read_a = [&](int st, int h) {
            load_col(A_tile, subtile_inplace<kStep, 64>(As[st][h], {0, warp_row}));
        };
        auto read_b = [&](BRegs &dst, int st, int h) {
            load_col(dst, subtile_inplace<kStep, 32>(Bs[st][h], {0, warp_col}));
        };
        // the waits are asm (the reads are), and the MFMAs must not be scheduled above them
        auto mma = [&](AccPart &c, const BRegs &bt) {
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_setprio(1);
            mma_AtB(c, A_tile, bt, c);
            __builtin_amdgcn_s_setprio(0);
            __builtin_amdgcn_sched_barrier(0);
        };

        load_b(0, 0, b_lds_00);
        load_a(0, 0, a_lds_00);
        load_b(1, 0, b_lds_01);
        load_a(1, 0, a_lds_01);

        if (warp_row == 1) {
            __builtin_amdgcn_s_barrier();
        }

        asm volatile("s_waitcnt vmcnt(4)");
        __builtin_amdgcn_s_barrier();

        load_b(0, 1, b_lds_10);
        load_a(0, 1, a_lds_10);
        load_b(1, 1, b_lds_11);

        asm volatile("s_waitcnt vmcnt(6)");
        __builtin_amdgcn_s_barrier();

        for (int tile = 0; tile < num_tiles - 2; tile += 2) {
            read_b(B_tile_0, 0, 0);
            read_a(0, 0);
            load_a(1, tile + 1, a_lds_11);
            asm volatile("s_waitcnt lgkmcnt(8)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][0], B_tile_0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            read_b(B_tile_1, 0, 1);
            load_b(0, tile + 2, b_lds_00);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][1], B_tile_1);
            __builtin_amdgcn_s_barrier();

            read_a(0, 1);
            load_a(0, tile + 2, a_lds_00);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[1][0], B_tile_0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            read_b(B_tile_0, 1, 0);
            load_b(1, tile + 2, b_lds_01);
            asm volatile("s_waitcnt vmcnt(6)");
            __builtin_amdgcn_s_barrier();

            mma(C_accum[1][1], B_tile_1);
            __builtin_amdgcn_s_barrier();

            read_a(1, 0);
            load_a(1, tile + 2, a_lds_01);
            asm volatile("s_waitcnt lgkmcnt(8)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][0], B_tile_0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            read_b(B_tile_1, 1, 1);
            load_b(0, tile + 3, b_lds_10);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][1], B_tile_1);
            __builtin_amdgcn_s_barrier();

            read_a(1, 1);
            load_a(0, tile + 3, a_lds_10);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[1][0], B_tile_0);
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);

            load_b(1, tile + 3, b_lds_11);
            asm volatile("s_waitcnt vmcnt(6)");
            __builtin_amdgcn_s_barrier();

            mma(C_accum[1][1], B_tile_1);
            __builtin_amdgcn_s_barrier();
        }

        {
            const int tile = num_tiles - 2;

            read_b(B_tile_0, 0, 0);
            read_a(0, 0);
            load_a(1, tile + 1, a_lds_11);
            __builtin_amdgcn_s_barrier();
            asm volatile("s_waitcnt lgkmcnt(0)");

            mma(C_accum[0][0], B_tile_0);
            __builtin_amdgcn_s_barrier();

            read_b(B_tile_1, 0, 1);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][1], B_tile_1);
            __builtin_amdgcn_s_barrier();

            read_a(0, 1);
            asm volatile("s_waitcnt vmcnt(4)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[1][0], B_tile_0);
            mma(C_accum[1][1], B_tile_1);
            __builtin_amdgcn_s_barrier();
        }

        {
            read_b(B_tile_0, 1, 0);
            read_a(1, 0);
            asm volatile("s_waitcnt vmcnt(2)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][0], B_tile_0);
            __builtin_amdgcn_s_barrier();

            read_b(B_tile_1, 1, 1);
            asm volatile("s_waitcnt vmcnt(0)");
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[0][1], B_tile_1);
            __builtin_amdgcn_s_barrier();

            read_a(1, 1);
            __builtin_amdgcn_s_barrier();

            asm volatile("s_waitcnt lgkmcnt(0)");
            mma(C_accum[1][0], B_tile_0);
            mma(C_accum[1][1], B_tile_1);
            __builtin_amdgcn_s_barrier();
        }

        if (warp_row == 0) {
            __builtin_amdgcn_s_barrier();
        }
        __syncthreads(); // every wave is done with the stages (the epilogue reuses the LDS)
    }

    // The accumulator into the row-major CStage as bf16: dw^T row n (dw column) .. n + 3 of dw row
    // m, one 8-byte store (32x32 col_l: lane column lane % 32, rows 8 k + 4 (lane / 32) + 0 .. 3).
    __device__ __forceinline__ static void stage(const Acc &acc, CStage &cs) {
        using u32x2     = uint32_t __attribute__((ext_vector_type(2)));
        using lds_u32x2 = u32x2 __attribute__((address_space(3)));
        const int lane = kittens::laneid(), warp = kittens::warpid();
        const int warp_row = warp / 4, warp_col = warp % 4;
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int ti = 0; ti < AccPart::height; ti++)
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const int n = i * kHalf + warp_row * 64 + 32 * ti + 8 * k + 4 * (lane / 32);
                        const int m = j * kHalf + warp_col * 32 + lane % 32;
                        const auto &d = acc[i][j].tiles[ti][0].data;
                        *reinterpret_cast<lds_u32x2 *>(
                            reinterpret_cast<uintptr_t>(&cs.data[CStage::idx(n, m)])) =
                            u32x2{pack_bf16x2(d[2 * k].x, d[2 * k].y),
                                  pack_bf16x2(d[2 * k + 1].x, d[2 * k + 1].y)};
                    }
    }

    // The lane's accumulator pair q, the same register order for every slice.
    __device__ __forceinline__ static float2 &pair(Acc &acc, int q) {
        AccPart  &c = acc[q / kPartPairs / 2][q / kPartPairs % 2];
        const int r = q % kPartPairs;
        return c.tiles[r / 8 / AccPart::width][r / 8 % AccPart::width].data[r % 8];
    }
};

constexpr int kWgradXcdChunk = 32, kWgradGroupM = 4;

// The (tile, K slice) work items of a wgrad launch.
template <class Cfg> __host__ __device__ __forceinline__ int wgrad_tiles(const WgradArgs &p) {
    const int tiles_m = p.seg_cols > 0 && p.num_segs > 0 ? p.num_segs * (p.seg_cols / Cfg::kTileM)
                                                         : p.M / Cfg::kTileM;
    return tiles_m * (p.N / Cfg::kTileN);
}

// Work item pid of a wgrad launch (p the kernel argument itself: a copy indexed by segment would go
// to scratch). Order: slice-major (the tiles in flight read the same K rows), then GROUP_M blocks
// of kWgradGroupM m-blocks (tiles near in the order share a and b columns in an L2); with segments,
// one segment after the other from first_seg on, GROUP_M inside each, so that a segment's tiles are
// consecutive items (zero_a2a_gemm puts the own segment's first). Counters and partials are per
// tile id.
template <class Cfg>
__device__ __forceinline__ void wgrad_item(const WgradArgs &p, int pid, char *smem) {
    using W = Wgrad<Cfg>;
    __shared__ uint64_t arrived;
    const int           tiles_n = p.N / Cfg::kTileN;
    const int           tiles   = wgrad_tiles<Cfg>(p);
    const int           slice = pid / tiles, tile = pid % tiles;
    int                 mb, nb;
    if (p.seg_cols > 0) {
        const int seg_blocks = p.seg_cols / Cfg::kTileM, seg_tiles = seg_blocks * tiles_n;
        const int nseg = p.M / p.seg_cols;
        group_mn(tile % seg_tiles, seg_blocks, tiles_n, kWgradGroupM, mb, nb);
        mb += (p.first_seg + tile / seg_tiles) % nseg * seg_blocks;
    } else {
        group_mn(tile, p.M / Cfg::kTileM, tiles_n, kWgradGroupM, mb, nb);
    }
    const int m0 = mb * Cfg::kTileM, n0 = nb * Cfg::kTileN;
    const int steps = p.K / W::kStep;
    const int s0    = (int) ((int64_t) slice * steps / p.split);
    const int s1    = (int) ((int64_t) (slice + 1) * steps / p.split);

    // a segmented a: the tile's columns lie in one segment (seg_cols a multiple of the tile)
    // (selects, not p.segs[i]: an index into the argument would copy it to scratch)
    const void *seg = p.a;
    if (p.seg_cols) {
        const int i = m0 / p.seg_cols;
#pragma unroll
        for (int j = 0; j <= kMaxPeers; j++)
            if (i == j)
                seg = p.segs[j];
    }
    const bf16  *a    = static_cast<const bf16 *>(seg);
    const int    am0  = p.seg_cols ? m0 % p.seg_cols : m0;
    const int    cols = p.seg_cols ? p.seg_cols : p.M;
    WgradArrival arrival;
    if (p.flags != nullptr && p.seg_cols > 0 && m0 / p.seg_cols != p.own_seg) {
        arrival.flags      = p.flags;
        arrival.epoch      = p.epoch;
        arrival.src        = m0 / p.seg_cols;
        arrival.chunks     = p.chunks;
        arrival.unit_steps = p.chunk_unit / W::kStep;
        arrival.blocks     = p.K / p.chunk_unit;
        arrival.next       = s0 / arrival.unit_steps * p.chunks / arrival.blocks;
        arrival.next_step  = s0;
    }
    typename W::Acc acc;
    W::run(smem, a, p.lda, ((int64_t) (p.K - 1) * p.lda + cols) * 2, static_cast<const bf16 *>(p.b),
           p.ldb, ((int64_t) (p.K - 1) * p.ldb + p.N) * 2, am0, n0, s0, s1 - s0, acc, arrival);

    if (p.split > 1) {
        // partial (tile, slice): pairs 2 j, 2 j + 1 of thread t, 16 bytes at
        // ((tile * split + slice) * 32 + j) * 512 + t. Written and read at system scope (sc0 sc1:
        // through to memory, past the L2s; the slices of a tile run on any XCD), as the RS staging.
        using f32x4          = float __attribute__((ext_vector_type(4)));
        constexpr int kQuads = W::kAccPairs / 2;
        constexpr int kSys   = 1 | 16;                                // sc0 | sc1
        const int64_t per    = (int64_t) kQuads * Cfg::kThreads * 16; // bytes of a partial
        char *const   tile_ws =
            reinterpret_cast<char *>(p.workspace) + (int64_t) tile * p.split * per;
        auto rsrc = [&](int sl) {
            return __builtin_amdgcn_make_buffer_rsrc(
                (void *) Mainloop<Cfg>::uniform(reinterpret_cast<const bf16 *>(tile_ws + sl * per)),
                (short) 0, (int) per, 0x00020000);
        };
        {
            const auto r = rsrc(slice);
#pragma unroll
            for (int j = 0; j < kQuads; j++) {
                const float2 lo = W::pair(acc, 2 * j), hi = W::pair(acc, 2 * j + 1);
                __builtin_amdgcn_raw_buffer_store_b128(
                    __builtin_bit_cast(u32x4, f32x4{lo.x, lo.y, hi.x, hi.y}), r,
                    (j * Cfg::kThreads + (int) threadIdx.x) * 16, 0, kSys);
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0)
            arrived = sdma::atomic_add_sys(p.counters + tile, 1);
        __syncthreads();
        if (arrived != (uint64_t) p.split - 1)
            return;
        if (threadIdx.x == 0)
            sdma::store_sys(p.counters + tile, 0);
        // the last slice: dw = partial 0 + partial 1 + ..., in slice order, its own included (read
        // back), half a partial (16 loads per thread) in flight at a time
        constexpr int kBatch = kQuads / 2;
#pragma unroll
        for (int h = 0; h < kQuads / kBatch; h++) {
            f32x4 sum[kBatch];
            for (int sl = 0; sl < p.split; sl++) {
                const auto r = rsrc(sl);
                f32x4      v[kBatch];
#pragma unroll
                for (int j = 0; j < kBatch; j++)
                    v[j] = __builtin_bit_cast(
                        f32x4, __builtin_amdgcn_raw_buffer_load_b128(
                                   r, ((h * kBatch + j) * Cfg::kThreads + (int) threadIdx.x) * 16,
                                   0, kSys));
#pragma unroll
                for (int j = 0; j < kBatch; j++)
                    sum[j] = sl == 0 ? v[j] : sum[j] + v[j];
            }
#pragma unroll
            for (int j = 0; j < kBatch; j++) {
                W::pair(acc, 2 * (h * kBatch + j))     = float2{sum[j].x, sum[j].y};
                W::pair(acc, 2 * (h * kBatch + j) + 1) = float2{sum[j].z, sum[j].w};
            }
        }
    }

    auto &cs = *reinterpret_cast<typename Cfg::CStage *>(smem);
    __syncthreads();
    W::stage(acc, cs);
    __syncthreads();
    TileWork w{};
    w.c       = static_cast<bf16 *>(p.dw) + (int64_t) m0 * p.ldd + n0;
    w.ldc     = p.ldd;
    w.n_valid = p.N - n0;
    store_tile<Cfg, false>(cs, w);
}

// dw [M, N] = a^T @ b; one workgroup per (256 x 256 tile, K slice), XCD-renumbered (kWgradXcdChunk
// consecutive items on one XCD).
template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, 2) void zero_wgrad_kernel(WgradArgs p) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    const int pid = kittens::chiplet_transform_chunked(blockIdx.x, wgrad_tiles<Cfg>(p) * p.split,
                                                       Cfg::kXcds, kWgradXcdChunk);
    wgrad_item<Cfg>(p, pid, smem);
}

} // namespace primus_turbo::zero_collective::gemm_tile
