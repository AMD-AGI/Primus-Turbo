/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The weight-gradient GEMM of the Zero* ops on gfx950: dw [M, N] = a^T @ b with a [K, M] and b [K,
// N] row-major (K the tokens: the activations and gradients as they are, no transposes), split over
// K.
//
// The tile is 256 x 256, eight waves, K steps of 64 rows through two LDS stages, as the NT tile
// (mainloop_gfx950.cuh), with the operands K-major: every K step loads two 64 x 128 halves of a and
// of b (buffer loads straight into LDS, st_16x32_s), the waves read them transposed
// (ds_read_b64_tr_b16, col_l register tiles, as HipKittens' CDNA4 attention backward does for its
// A^T B products) and run mma_AtB (32x32x16 MFMA). Transposed like the NT tile: the kernel computes
// dw^T = b^T a, so a lane holds 4 consecutive columns of a row of dw and the shared epilogue stores
// whole rows.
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

template <class Cfg> struct Wgrad {
    static constexpr int kStep = 64;  // K rows per step
    static constexpr int kHalf = 128; // columns of one operand half
    using Half                 = kittens::st_bf<kStep, kHalf, kittens::st_16x32_s>;
    using Halves               = Half[2][2]; // [stage][half]
    // per 16-row K slice of a step: b's 128 columns of this wave (dw^T rows), a's 64 (dw^T columns)
    using XRegs  = kittens::rt_bf<16, kHalf, kittens::col_l, kittens::rt_16x32_s>;
    using YRegs  = kittens::rt_bf<16, 64, kittens::col_l, kittens::rt_16x32_s>;
    using Acc    = kittens::rt_fl<kHalf, 64, kittens::col_l, kittens::rt_32x32_s>;
    using CStage = typename Cfg::CStage;

    static constexpr int kLoads = kStep * kHalf * (int) sizeof(bf16) / (16 * Cfg::kThreads);
    static_assert(kLoads * 16 * Cfg::kThreads == kStep * kHalf * (int) sizeof(bf16));
    static_assert(2 * sizeof(Halves) <= (size_t) Cfg::kLdsBytes, "the operand stages do not fit");
    static_assert(Cfg::kThreads == 512 && Cfg::kTileM == 256 && Cfg::kTileN == 256);
    // float2 registers of a lane's accumulator
    static constexpr int kAccPairs = Acc::height * Acc::width * 8;
    // LDS reads of a 16-row K slice (both operands); lgkmcnt counts up to 15
    static constexpr int kSliceReads =
        2 * (XRegs::height * XRegs::width + YRegs::height * YRegs::width);
    static_assert(kSliceReads <= 15);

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
    // end) into this wave's part of the half at `lds`.
    __device__ __forceinline__ static void load_half(const bf16 *op, int64_t ld, int64_t bytes,
                                                     int k, int col, const uint32_t (&off)[kLoads],
                                                     uint32_t lds) {
        const int64_t        first = (int64_t) k * ld + col;
        const bf16          *p     = Mainloop<Cfg>::uniform(op + first);
        const int64_t        left  = bytes - first * (int64_t) sizeof(bf16);
        const kittens::i32x4 srd =
            kittens::make_srsrc(p, (uint32_t) (left < 0xffffffffll ? left : 0xffffffffll));
        uint32_t m0 = lds;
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

    // acc = (a [k0 .. k0 + 64 steps, m0 .. m0 + 256)^T @ b [.., n0 .. n0 + 256))^T, this wave's
    // part: wave (wn, wm) holds dw^T rows n0 + wn * 128 .. + 128 by columns m0 + wm * 64 .. + 64.
    __device__ __forceinline__ static void run(char *smem, const bf16 *a, int64_t lda,
                                               int64_t a_bytes, const bf16 *b, int64_t ldb,
                                               int64_t b_bytes, int m0, int n0, int first_step,
                                               int steps, Acc &acc) {
        using namespace kittens;
        Halves(&Xs) = *reinterpret_cast<Halves *>(smem);                  // b
        Halves(&Ys) = *reinterpret_cast<Halves *>(smem + sizeof(Halves)); // a
        zero(acc);
        const int warp = warpid(), wn = warp / 4, wm = warp % 4;

        uint32_t off_x[kLoads], off_y[kLoads];
        offsets(ldb, off_x);
        offsets(lda, off_y);
        const uint32_t x_lds[2][2] = {{lds_of(Xs[0][0]), lds_of(Xs[0][1])},
                                      {lds_of(Xs[1][0]), lds_of(Xs[1][1])}};
        const uint32_t y_lds[2][2] = {{lds_of(Ys[0][0]), lds_of(Ys[0][1])},
                                      {lds_of(Ys[1][0]), lds_of(Ys[1][1])}};
        auto           issue       = [&](int t, int st) {
            const int k = (first_step + t) * kStep;
            load_half(b, ldb, b_bytes, k, n0, off_x, x_lds[st][0]);
            load_half(b, ldb, b_bytes, k, n0 + kHalf, off_x, x_lds[st][1]);
            load_half(a, lda, a_bytes, k, m0, off_y, y_lds[st][0]);
            load_half(a, lda, a_bytes, k, m0 + kHalf, off_y, y_lds[st][1]);
        };

        // One barrier per K step: once step t is in LDS (and every wave is past step t - 1), the
        // loads of step t + 1 go into the other stage and run under step t's MFMAs. Inside a step
        // the reads of 16-row slice kk + 1 are issued ahead of the MFMAs of slice kk (two register
        // sets), which wait for slice kk's reads only.
        XRegs x[2];
        YRegs y[2];
        auto  read = [&](int st, int kk, int r) {
            load_col(x[r], subtile_inplace<16, kHalf>(Xs[st][wn], {kk, 0}));
            load_col(y[r], subtile_inplace<16, 64>(Ys[st][wm / 2], {kk, wm % 2}));
        };
        issue(0, 0);
        for (int t = 0; t < steps; t++) {
            const int st = t & 1;
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (t + 1 < steps)
                issue(t + 1, st ^ 1);
            read(st, 0, 0);
#pragma unroll
            for (int kk = 0; kk < kStep / 16; kk++) {
                // all of slice kk + 1's reads ahead of slice kk's MFMAs (the scheduler would sink
                // each read to its first use, and every MFMA would wait for its operands)
                if (kk + 1 < kStep / 16) {
                    read(st, kk + 1, (kk + 1) & 1);
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(kSliceReads));
                } else {
                    asm volatile("s_waitcnt lgkmcnt(0)");
                }
                __builtin_amdgcn_sched_barrier(0);
                mma_AtB(acc, x[kk & 1], y[kk & 1], acc);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads(); // every wave is done with the stages (the epilogue reuses the LDS)
    }

    // The accumulator into the row-major CStage as bf16: dw^T row n (dw column) .. n + 3 of dw row
    // m, one 8-byte store (32x32 col_l: lane column lane % 32, rows 8 k + 4 (lane / 32) + 0 .. 3).
    __device__ __forceinline__ static void stage(const Acc &acc, CStage &cs) {
        using u32x2     = uint32_t __attribute__((ext_vector_type(2)));
        using lds_u32x2 = u32x2 __attribute__((address_space(3)));
        const int lane = kittens::laneid(), warp = kittens::warpid();
        const int wn = warp / 4, wm = warp % 4;
#pragma unroll
        for (int i = 0; i < Acc::height; i++)
#pragma unroll
            for (int j = 0; j < Acc::width; j++)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int   n = wn * kHalf + 32 * i + 8 * k + 4 * (lane / 32);
                    const int   m = wm * 64 + 32 * j + lane % 32;
                    const auto &d = acc.tiles[i][j].data;
                    *reinterpret_cast<lds_u32x2 *>(
                        reinterpret_cast<uintptr_t>(&cs.data[CStage::idx(n, m)])) =
                        u32x2{pack_bf16x2(d[2 * k].x, d[2 * k].y),
                              pack_bf16x2(d[2 * k + 1].x, d[2 * k + 1].y)};
                }
    }

    // The lane's accumulator pair q, the same register order for every slice.
    __device__ __forceinline__ static float2 &pair(Acc &acc, int q) {
        return acc.tiles[q / 8 / Acc::width][q / 8 % Acc::width].data[q % 8];
    }
};

constexpr int kWgradXcdChunk = 32, kWgradGroupM = 4;

// dw [M, N] = a^T @ b; one workgroup per (256 x 256 tile, K slice).
template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, 2) void zero_wgrad_kernel(WgradArgs p) {
    using W = Wgrad<Cfg>;
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    __shared__ uint64_t                            arrived;
    const int                                      tiles_m = p.M / Cfg::kTileM;
    const int                                      tiles_n = p.N / Cfg::kTileN;
    const int                                      tiles   = tiles_m * tiles_n;
    // Order: slice-major (the tiles in flight read the same K rows), XCD-renumbered (kWgradXcdChunk
    // consecutive ids on one XCD), GROUP_M blocks of kWgradGroupM m-blocks (an XCD's tiles share a
    // and b columns in its L2). Counters and partials are per tile id.
    const int pid =
        kittens::chiplet_transform_chunked(blockIdx.x, tiles * p.split, Cfg::kXcds, kWgradXcdChunk);
    const int slice = pid / tiles, tile = pid % tiles;
    int       mb, nb;
    group_mn(tile, tiles_m, tiles_n, kWgradGroupM, mb, nb);
    const int m0 = mb * Cfg::kTileM, n0 = nb * Cfg::kTileN;
    const int steps = p.K / W::kStep;
    const int s0    = (int) ((int64_t) slice * steps / p.split);
    const int s1    = (int) ((int64_t) (slice + 1) * steps / p.split);

    // a segmented a: the tile's columns lie in one segment (seg_cols a multiple of the tile)
    const bf16     *a    = static_cast<const bf16 *>(p.seg_cols ? p.segs[m0 / p.seg_cols] : p.a);
    const int       am0  = p.seg_cols ? m0 % p.seg_cols : m0;
    const int       cols = p.seg_cols ? p.seg_cols : p.M;
    typename W::Acc acc;
    W::run(smem, a, p.lda, ((int64_t) (p.K - 1) * p.lda + cols) * 2, static_cast<const bf16 *>(p.b),
           p.ldb, ((int64_t) (p.K - 1) * p.ldb + p.N) * 2, am0, n0, s0, s1 - s0, acc);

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

} // namespace primus_turbo::zero_collective::gemm_tile
