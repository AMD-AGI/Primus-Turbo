/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Epilogues of the Zero* GEMM tile: what a workgroup does with its fp32 accumulator. Every one
// walks the accumulator with for_each_pair, so the register -> global path (today one packed
// bf16x2 access per pair) is changed in one place.
#pragma once

#include "gemm/tile_config.cuh"
#include "sdma/sys_sync.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

typedef float  f32x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

// RNE, as v_cvt_pk_bf16_f32.
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return __builtin_bit_cast(uint32_t, __builtin_convertvector(f32x2{lo, hi}, bf16x2));
}

__device__ __forceinline__ f32x2 unpack_bf16x2(uint32_t v) {
    return __builtin_convertvector(__builtin_bit_cast(bf16x2, v), f32x2);
}

// This wave's origin in the workgroup's tile.
template <class Cfg> __device__ __forceinline__ int warp_row0() {
    return hk::warpid() / Cfg::kWarpsN * Cfg::kWarpM;
}
template <class Cfg> __device__ __forceinline__ int warp_col0() {
    return hk::warpid() % Cfg::kWarpsN * Cfg::kWarpN;
}

// Calls f(r, c, v0, v1) for the wave's accumulator as bf16 pairs along N: v0, v1 are the values at
// (r, c) and (r, c + 1) of the wave's part of the tile, c even. Lane L holds column L % 16 of each
// 16x16 block, rows i + 8 (L / 16) for element i; neighbouring lanes swap one value of each row
// pair, so the even lane owns row 2k's pair and the odd lane row 2k + 1's.
template <class Acc, class F> __device__ __forceinline__ void for_each_pair(const Acc &acc, F &&f) {
    const int  lane = hk::laneid();
    const bool even = (lane & 1) == 0;
    const int  r0   = 8 * (lane / 16) + (even ? 0 : 1);
    const int  c0   = (lane % 16) & ~1;
#pragma unroll
    for (int i = 0; i < Acc::height; ++i)
#pragma unroll
        for (int j = 0; j < Acc::width; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x = acc.t[i][j][2 * k], y = acc.t[i][j][2 * k + 1];
                const float o = __shfl_xor(even ? y : x, 1);
                f(i * 16 + 2 * k + r0, j * 16 + c0, even ? x : o, even ? o : y);
            }
}

// The tile into C as bf16; kSystem: system-scope stores, for a buffer the copy engines read.
template <class Cfg, bool kSystem>
__device__ __forceinline__ void store_tile(const typename Cfg::Acc &acc, const TileWork &w) {
    bf16     *c  = w.c + warp_row0<Cfg>() * w.ldc;
    const int c0 = warp_col0<Cfg>();
    for_each_pair(acc, [&](int r, int col, float v0, float v1) {
        col += c0;
        if (col >= w.n_valid)
            return;
        uint32_t      *p = reinterpret_cast<uint32_t *>(c + r * w.ldc + col);
        const uint32_t v = pack_bf16x2(v0, v1);
        if constexpr (kSystem)
            sdma::store_sys(p, v);
        else
            *p = v;
    });
}

struct StoreEpilogue {
    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::Acc &acc, const TileWork &w) const {
        store_tile<Cfg, false>(acc, w);
    }
};

// GEMM + ZeroRS, a peer tile (rows reduced on another rank): into the staging buffer; once all its
// stores are visible at system scope, the tile counts towards its chunk's counter, which the copy
// engine of that chunk polls.
struct StageSignalEpilogue {
    uint64_t *counters; // [chunks]; nullptr: no counting

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::Acc &acc, const TileWork &w) const {
        store_tile<Cfg, true>(acc, w);
        sdma::wait_mem_all();
        __syncthreads();
        if (threadIdx.x == 0 && counters != nullptr)
            sdma::atomic_add_sys(counters + w.chunk, 1);
    }
};

// GEMM + ZeroRS, an own tile: waits for every peer's partial of its chunk to land in the bank, then
// stores its accumulator plus the partials (summed in fp32).
struct AddPartialsEpilogue {
    const bf16     *bank;  // [R * M, N]: rank src's partial of this rank's rows at row src * M
    const uint64_t *flags; // flag (src, chunk) at src * chunks + chunk
    uint64_t        epoch; // the call's flag value; 0: no waiting
    int             M, N, R, rank, chunks;

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::Acc &acc, const TileWork &w) const {
        const int peers = R - 1;
        if (epoch != 0 && (int) threadIdx.x < peers)
            sdma::spin_until_ge(flags, (rank + 1 + (int) threadIdx.x) % R * chunks + w.chunk, epoch,
                                "zero_gemm_rs");
        __syncthreads();
        bf16     *c    = w.c + warp_row0<Cfg>() * w.ldc;
        const int row0 = w.row + warp_row0<Cfg>();
        const int c0   = warp_col0<Cfg>();
        for_each_pair(acc, [&](int r, int col, float v0, float v1) {
            col += c0;
            if (col >= w.n_valid)
                return;
            for (int t = 0; t < peers; ++t) {
                const int64_t src = (rank + 1 + t) % R;
                const auto   *p   = reinterpret_cast<const uint32_t *>(
                    bank + (src * M + row0 + r) * (int64_t) N + w.n0 + col);
                const f32x2 v = unpack_bf16x2(sdma::load_sys(p));
                v0 += v.x;
                v1 += v.y;
            }
            *reinterpret_cast<uint32_t *>(c + r * w.ldc + col) = pack_bf16x2(v0, v1);
        });
    }
};

struct RsEpilogue {
    StageSignalEpilogue peer;
    AddPartialsEpilogue own;

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::Acc &acc, const TileWork &w) const {
        if (w.own)
            own.template apply<Cfg>(acc, w);
        else
            peer.template apply<Cfg>(acc, w);
    }
};

} // namespace primus_turbo::zero_collective::gemm_tile
