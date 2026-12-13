/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include "gemm/epilogue.cuh"
#include "gemm/mainloop_gfx950.cuh"
#include "gemm/schedule.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

// The accumulator into the row-major CStage as bf16. Wave (wr, wc), part (i, j), MFMA tile (ii,
// jj): a lane holds kernel rows (our columns) n .. n + 3 of kernel column (our row) m, one 8-byte
// store.
template <class Cfg>
__device__ __forceinline__ void stage_c(const typename Cfg::Acc &C, typename Cfg::CStage &cs) {
    using CStage    = typename Cfg::CStage;
    using u32x2     = uint32_t __attribute__((ext_vector_type(2)));
    using lds_u32x2 = u32x2 __attribute__((address_space(3)));
    const int lane  = kittens::laneid();
    const int warp  = kittens::warpid();
    const int wr = warp / 4, wc = warp % 4;
    const int n_lane = 4 * (lane / 16), m_lane = lane % 16;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int ii = 0; ii < 4; ii++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++) {
                    const int   n = (2 * i + wr) * 64 + 16 * ii + n_lane;
                    const int   m = (4 * j + wc) * 32 + 16 * jj + m_lane;
                    const auto &d = C[i][j].tiles[ii][jj].data;
                    *reinterpret_cast<lds_u32x2 *>(
                        reinterpret_cast<uintptr_t>(&cs.data[CStage::idx(n, m)])) =
                        u32x2{pack_bf16x2(d[0].x, d[0].y), pack_bf16x2(d[1].x, d[1].y)};
                }
}

// One workgroup per tile; b is [N, K]. The LDS is this kernel's only allocation, so it starts at
// LDS address 0. C goes through LDS (over the operand stages) as bf16, so that a wave stores whole
// rows (see epilogue.cuh). kMasked: the K loop for a K that is not whole pairs of steps.
template <class Cfg, class Schedule, class Epilogue, bool kMasked>
__global__ __launch_bounds__(Cfg::kThreads, 2) void zero_gemm_kernel(const bf16 *b, int N, int K,
                                                                     Schedule s, Epilogue e,
                                                                     int first, int count) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];

    constexpr int chunk =
        std::is_same_v<Schedule, GroupedSchedule<Cfg>> ? Cfg::kXcdChunkPlain : Cfg::kXcdChunk;
    const auto w =
        s.tile(first + kittens::chiplet_transform_chunked(blockIdx.x, count, Cfg::kXcds, chunk));
    s.wait(w);
    typename Cfg::Acc acc;
    Mainloop<Cfg>::template run<kMasked>(smem, w.a, w.a.b_for(b + (int64_t) w.n0 * K, K, N - w.n0),
                                         K, acc);

    auto &cs = *reinterpret_cast<typename Cfg::CStage *>(smem);
    __syncthreads();
    stage_c<Cfg>(acc, cs);
    __syncthreads();
    e.template apply<Cfg>(cs, w);
}

// The launch of one tile per workgroup (zero_gemm_launch.cuh): the unmasked K loop when K is whole
// pairs of steps.
template <class Cfg, class Schedule, class Epilogue>
void launch_tiles(const Schedule &s, const Epilogue &e, const bf16 *b, int N, int K,
                  hipStream_t stream, int first, int count) {
    if (K % Cfg::kKPair == 0)
        zero_gemm_kernel<Cfg, Schedule, Epilogue, false>
            <<<count, Cfg::kThreads, 0, stream>>>(b, N, K, s, e, first, count);
    else
        zero_gemm_kernel<Cfg, Schedule, Epilogue, true>
            <<<count, Cfg::kThreads, 0, stream>>>(b, N, K, s, e, first, count);
}

// Several RS GEMMs in one launch (zero_gemm_rs_group): problem i's tiles [first[i], first[i] +
// (start[i + 1] - start[i])) of its schedule at positions [start[i], start[i + 1]) of the
// XCD-renumbered order. The ops' peer tiles (or own tiles) then fill whole waves together: one
// launch per op left a partial last wave per op, which with K in the thousands cost +30% on the MLA
// dgrads (768 + 256 tiles as 576 + 192 + 192 + 64).
template <class Cfg> struct RsMulti {
    static constexpr int kMax = kMaxRsMulti;
    RsSchedule<Cfg>      s[kMax];
    RsEpilogue           e[kMax];
    const bf16          *b[kMax];
    int                  K[kMax], first[kMax], start[kMax + 1];
    int                  n;
};

// v[i] for a wave-uniform i, as selects (an indexed kernel argument would go through scratch)
template <class T, int kN> __device__ __forceinline__ T pick(const T (&v)[kN], int i) {
    T r = v[0];
#pragma unroll
    for (int j = 1; j < kN; j++)
        if (i == j)
            r = v[j];
    return r;
}

template <class Cfg, bool kMasked>
__global__ __launch_bounds__(Cfg::kThreads, 2) void zero_gemm_rs_multi_kernel(RsMulti<Cfg> m) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];

    const int pid =
        kittens::chiplet_transform_chunked(blockIdx.x, m.start[m.n], Cfg::kXcds, Cfg::kXcdChunk);
    int i = 0;
#pragma unroll
    for (int j = 1; j < RsMulti<Cfg>::kMax; j++)
        if (j < m.n && pid >= m.start[j])
            i = j;
    const RsSchedule<Cfg> s = pick(m.s, i);
    const RsEpilogue      e = pick(m.e, i);
    const bf16           *b = pick(m.b, i);
    const int             K = pick(m.K, i);
    const auto            w = s.tile(pick(m.first, i) + pid - pick(m.start, i));
    s.wait(w);
    typename Cfg::Acc acc;
    Mainloop<Cfg>::template run<kMasked>(smem, w.a,
                                         w.a.b_for(b + (int64_t) w.n0 * K, K, s.N - w.n0), K, acc);

    auto &cs = *reinterpret_cast<typename Cfg::CStage *>(smem);
    __syncthreads();
    stage_c<Cfg>(acc, cs);
    __syncthreads();
    e.template apply<Cfg>(cs, w);
}

// The grouped RS launch (zero_gemm_launch.cuh); false: not available on this architecture.
template <class Cfg>
bool launch_rs_multi(const RsSchedule<Cfg> *s, const RsEpilogue *e, const void *const *b,
                     const int *K, const int *first, const int *count, int n, hipStream_t stream) {
    RsMulti<Cfg> m{};
    m.n          = n;
    m.start[0]   = 0;
    bool aligned = true;
    for (int i = 0; i < n; i++) {
        m.s[i]         = s[i];
        m.e[i]         = e[i];
        m.b[i]         = static_cast<const bf16 *>(b[i]);
        m.K[i]         = K[i];
        m.first[i]     = first[i];
        m.start[i + 1] = m.start[i] + count[i];
        aligned        = aligned && K[i] % Cfg::kKPair == 0;
    }
    for (int i = n; i < RsMulti<Cfg>::kMax; i++) {
        m.s[i]         = s[0];
        m.e[i]         = e[0];
        m.b[i]         = m.b[0];
        m.K[i]         = K[0];
        m.first[i]     = 0;
        m.start[i + 1] = m.start[n];
    }
    if (aligned)
        zero_gemm_rs_multi_kernel<Cfg, false><<<m.start[n], Cfg::kThreads, 0, stream>>>(m);
    else
        zero_gemm_rs_multi_kernel<Cfg, true><<<m.start[n], Cfg::kThreads, 0, stream>>>(m);
    return true;
}

// zero_gemm_a2a with the peer tiles of chunk 0 split over K (GemmA2aArgs::split_ws): positions
// [0, 2 T) of the XCD-renumbered order are (half, tile) of chunk 0's T peer tiles (the schedule's
// first T), the rest its tiles T .. in order. A half runs K / 2 steps from k0 = half K / 2, stores
// its fp32 partial at system scope (the halves run on any XCD), and bumps the tile's counter; the
// half that comes second adds the other's partial (an fp32 sum of two: the same either way round),
// resets the counter and runs the epilogue (staging store, chunk counter). All of a wave's tiles
// finish together, so unsplit the first pieces are ready only after one tile time.
template <class Cfg> struct SplitPartial {
    // fp32 quads of a lane's accumulator (Cfg::Acc: 2 x 2 parts of rt_16x16 base tiles)
    using Part = typename Cfg::AccPart;
    static_assert(sizeof(std::declval<Part &>().tiles[0][0].data) == 2 * sizeof(float2),
                  "two float2 per rt_16x16 base tile");
    static constexpr int                      kPairs = 4 * Part::height * Part::width * 2;
    static constexpr int                      kQuads = kPairs / 2;
    __device__ __forceinline__ static float2 &pair(typename Cfg::Acc &acc, int q) {
        constexpr int kPartPairs = Part::height * Part::width * 2;
        Part         &c          = acc[q / kPartPairs / 2][q / kPartPairs % 2];
        const int     r          = q % kPartPairs;
        return c.tiles[r / 2 / Part::width][r / 2 % Part::width].data[r % 2];
    }
};

template <class Cfg, bool kMasked>
__global__ __launch_bounds__(Cfg::kThreads,
                             2) void zero_gemm_a2a_split0_kernel(const bf16 *b, int N, int K,
                                                                 GemmA2aSchedule<Cfg> s,
                                                                 GemmA2aEpilogue e, int split_tiles,
                                                                 float *ws, uint64_t *counters) {
    using P     = SplitPartial<Cfg>;
    using f32x4 = float __attribute__((ext_vector_type(4)));
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    __shared__ uint64_t                            arrived;

    const int         pid = kittens::chiplet_transform_chunked(blockIdx.x, s.tiles() + split_tiles,
                                                               Cfg::kXcds, Cfg::kXcdChunk);
    typename Cfg::Acc acc;
    if (pid < 2 * split_tiles) {
        const int     half = pid / split_tiles, t = pid % split_tiles;
        const auto    w  = s.tile(t);
        const int     k0 = half * (K / 2);
        const Operand a{w.a.base + k0, w.a.ld, w.a.rows};
        Mainloop<Cfg>::template run<kMasked>(
            smem, a, a.b_for(b + (int64_t) w.n0 * K + k0, K, N - w.n0), K / 2, acc);
        constexpr int kSys = 1 | 16;                                   // sc0 | sc1
        const int64_t per  = (int64_t) P::kQuads * Cfg::kThreads * 16; // bytes of a partial
        auto          rsrc = [&](int h) {
            return __builtin_amdgcn_make_buffer_rsrc(
                (void *) Mainloop<Cfg>::uniform(reinterpret_cast<const bf16 *>(
                    reinterpret_cast<char *>(ws) + (2 * t + h) * per)),
                (short) 0, (int) per, 0x00020000);
        };
        {
            const auto r = rsrc(half);
#pragma unroll
            for (int j = 0; j < P::kQuads; j++) {
                const float2 lo = P::pair(acc, 2 * j), hi = P::pair(acc, 2 * j + 1);
                __builtin_amdgcn_raw_buffer_store_b128(
                    __builtin_bit_cast(u32x4, f32x4{lo.x, lo.y, hi.x, hi.y}), r,
                    (j * Cfg::kThreads + (int) threadIdx.x) * 16, 0, kSys);
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0)
            arrived = sdma::atomic_add_sys(counters + t, 1);
        __syncthreads();
        if (arrived == 0)
            return;
        if (threadIdx.x == 0)
            sdma::store_sys(counters + t, 0);
        {
            const auto r = rsrc(half ^ 1);
#pragma unroll
            for (int j = 0; j < P::kQuads; j++) {
                const f32x4 v = __builtin_bit_cast(
                    f32x4, __builtin_amdgcn_raw_buffer_load_b128(
                               r, (j * Cfg::kThreads + (int) threadIdx.x) * 16, 0, kSys));
                float2 &lo = P::pair(acc, 2 * j), &hi = P::pair(acc, 2 * j + 1);
                lo = float2{lo.x + v.x, lo.y + v.y};
                hi = float2{hi.x + v.z, hi.y + v.w};
            }
        }
        auto &cs = *reinterpret_cast<typename Cfg::CStage *>(smem);
        __syncthreads();
        stage_c<Cfg>(acc, cs);
        __syncthreads();
        e.template apply<Cfg>(cs, w);
        return;
    }
    const auto w = s.tile(pid - split_tiles);
    Mainloop<Cfg>::template run<kMasked>(smem, w.a, w.a.b_for(b + (int64_t) w.n0 * K, K, N - w.n0),
                                         K, acc);
    auto &cs = *reinterpret_cast<typename Cfg::CStage *>(smem);
    __syncthreads();
    stage_c<Cfg>(acc, cs);
    __syncthreads();
    e.template apply<Cfg>(cs, w);
}

// The chunk-0 split launch of zero_gemm_a2a (zero_gemm_launch.cuh); false: not on this
// architecture.
template <class Cfg>
bool launch_gemm_a2a_split0(const GemmA2aSchedule<Cfg> &s, const GemmA2aEpilogue &e, const void *b,
                            int N, int K, float *ws, uint64_t *counters, hipStream_t stream) {
    const int split_tiles = (s.R - 1) * (s.M / Cfg::kTileM / s.chunks) * ceil_div(s.N, Cfg::kTileN);
    const int grid        = s.tiles() + split_tiles;
    const auto *bb        = static_cast<const bf16 *>(b);
    if ((K / 2) % Cfg::kKPair == 0)
        zero_gemm_a2a_split0_kernel<Cfg, false>
            <<<grid, Cfg::kThreads, 0, stream>>>(bb, N, K, s, e, split_tiles, ws, counters);
    else
        zero_gemm_a2a_split0_kernel<Cfg, true>
            <<<grid, Cfg::kThreads, 0, stream>>>(bb, N, K, s, e, split_tiles, ws, counters);
    return true;
}

} // namespace primus_turbo::zero_collective::gemm_tile
