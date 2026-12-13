/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Epilogues of the Zero* GEMM tile: what a workgroup does with its C tile, staged in LDS as bf16 by
// the kernel. Every one walks the staged tile with for_each_chunk (8 columns of a row per access),
// so the LDS -> global path is changed in one place.
#pragma once

#include "gemm/operand.cuh"
#include "sdma/arch.cuh"
#include "sdma/sys_sync.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

typedef float    f32x2 __attribute__((ext_vector_type(2)));
typedef __bf16   bf16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// RNE, as v_cvt_pk_bf16_f32.
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return __builtin_bit_cast(uint32_t, __builtin_convertvector(f32x2{lo, hi}, bf16x2));
}

__device__ __forceinline__ f32x2 unpack_bf16x2(uint32_t v) {
    return __builtin_convertvector(__builtin_bit_cast(bf16x2, v), f32x2);
}

// Calls f(r, c, v) over the staged C tile: v the 8 bf16 of row r, columns c .. c + 7 (c a multiple
// of 8), as four bf16x2. Thread t takes chunks t, t + kThreads, ...; a wave covers 32 chunks of
// one row, 512 contiguous bytes.
template <class Cfg, class F>
__device__ __forceinline__ void for_each_chunk(const typename Cfg::CStage &cs, F &&f) {
    using CStage          = typename Cfg::CStage;
    using lds_u32x4       = u32x4 __attribute__((address_space(3)));
    constexpr int kPerRow = Cfg::kTileN / 8;
    constexpr int kChunks = Cfg::kTileM * kPerRow;
#pragma unroll 8
    for (int id = threadIdx.x; id < kChunks; id += Cfg::kThreads) {
        const int r = id / kPerRow, c = id % kPerRow * 8;
        // kernel coordinates: row n, column m
        const u32x4 v = *reinterpret_cast<const lds_u32x4 *>(
            reinterpret_cast<uintptr_t>(&cs.data[CStage::idx(c, r)]));
        f(r, c, v);
    }
}

// One chunk of a C row at p: 16 bytes when `vec` (p 16-byte aligned) and the 8 columns are inside
// n_left, else the bf16x2 pairs that are (n_left is even). kSystem: system-scope stores, for a
// buffer the copy engines read; kNt: non-temporal stores (an output nothing in this GEMM reads).
template <bool kSystem, bool kNt = false>
__device__ __forceinline__ void store_chunk(bf16 *p, const u32x4 &v, int n_left, bool vec) {
    if (vec && n_left >= 8) {
        if constexpr (kSystem) {
            uint64_t *q = reinterpret_cast<uint64_t *>(p);
            sdma::store_sys(q, (uint64_t) v.y << 32 | v.x);
            sdma::store_sys(q + 1, (uint64_t) v.w << 32 | v.z);
        } else if constexpr (kNt) {
            __builtin_nontemporal_store(v, reinterpret_cast<u32x4 *>(p));
        } else {
            *reinterpret_cast<u32x4 *>(p) = v;
        }
        return;
    }
    uint32_t *q = reinterpret_cast<uint32_t *>(p);
#pragma unroll
    for (int e = 0; e < 4; ++e)
        if (2 * e < n_left) {
            if constexpr (kSystem)
                sdma::store_sys(q + e, v[e]);
            else if constexpr (kNt)
                __builtin_nontemporal_store(v[e], q + e);
            else
                q[e] = v[e];
        }
}

// The chunk at p, read at system scope (memory a copy engine wrote); pairs outside n_left are 0.
__device__ __forceinline__ u32x4 load_chunk_sys(const bf16 *p, int n_left, bool vec) {
    u32x4 v = {0, 0, 0, 0};
    if (vec && n_left >= 8) {
        const uint64_t *q  = reinterpret_cast<const uint64_t *>(p);
        const uint64_t  lo = sdma::load_sys(q), hi = sdma::load_sys(q + 1);
        return u32x4{(uint32_t) lo, (uint32_t) (lo >> 32), (uint32_t) hi, (uint32_t) (hi >> 32)};
    }
    const uint32_t *q = reinterpret_cast<const uint32_t *>(p);
#pragma unroll
    for (int e = 0; e < 4; ++e)
        if (2 * e < n_left)
            v[e] = sdma::load_sys(q + e);
    return v;
}

// 16-byte accesses to rows of `ld` elements from p are aligned.
__device__ __forceinline__ bool rows_vec_aligned(const bf16 *p, int64_t ld) {
    return (ld & 7) == 0 && (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

// The tile into C; kSystem: system-scope stores, for a buffer the copy engines read; else
// non-temporal stores when Cfg::kNtStoreC.
template <class Cfg, bool kSystem, class W>
__device__ __forceinline__ void store_tile(const typename Cfg::CStage &cs, const W &w) {
    const bool vec = rows_vec_aligned(w.c, w.ldc);
    if constexpr (kSystem && zero_arch::kGfx950) {
        // whole aligned rows: 16-byte system-scope stores the compiler can batch, then their wait
        if (vec && w.n_valid >= Cfg::kTileN) {
            const zero_arch::SysRows rows(
                w.c,
                (uint32_t) (((int64_t) (Cfg::kTileM - 1) * w.ldc + Cfg::kTileN) * sizeof(bf16)));
            for_each_chunk<Cfg>(cs, [&](int r, int c, const u32x4 &v) {
                rows.store((uint32_t) ((r * w.ldc + c) * sizeof(bf16)), v);
            });
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            return;
        }
    }
    for_each_chunk<Cfg>(cs, [&](int r, int c, const u32x4 &v) {
        store_chunk<kSystem, !kSystem && Cfg::kNtStoreC>(w.c + r * w.ldc + c, v, w.n_valid - c,
                                                         vec);
    });
}

struct StoreEpilogue {
    template <class Cfg, class W>
    __device__ __forceinline__ void apply(const typename Cfg::CStage &cs, const W &w) const {
        store_tile<Cfg, false>(cs, w);
    }
};

// GEMM + ZeroRS, a peer tile (rows reduced on another rank): into the staging buffer; once all its
// stores are visible at system scope, the tile counts towards its chunk's counter, which the copy
// engine of that chunk polls.
struct StageSignalEpilogue {
    uint64_t *counters; // [chunks]; nullptr: no counting

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::CStage &cs, const TileWork &w) const {
        store_tile<Cfg, true>(cs, w);
        sdma::wait_mem_all();
        __syncthreads();
        if (threadIdx.x == 0 && counters != nullptr)
            sdma::atomic_add_sys(counters + w.chunk, 1);
    }
};

// GEMM + ZeroRS, an own tile: waits for every peer's partial of its chunk to land in the bank, then
// stores its tile plus the partials, summed in fp32. The staged tile is this rank's partial rounded
// to bf16, like the peers' partials.
struct AddPartialsEpilogue {
    const bf16     *bank;  // [R * M, N]: rank src's partial of this rank's rows at row src * M
    const uint64_t *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t        epoch; // the call's flag value; 0: no waiting
    int             M, N, R, rank;

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::CStage &cs, const TileWork &w) const {
        const int peers = R - 1;
        if (epoch != 0 && (int) threadIdx.x < peers)
            sdma::spin_until_ge(flags, flag_slot((rank + 1 + (int) threadIdx.x) % R, w.chunk),
                                epoch, "zero_gemm_rs");
        __syncthreads();
        const bool vec = rows_vec_aligned(w.c, w.ldc) && rows_vec_aligned(bank, N);
        if constexpr (zero_arch::kGfx950) {
            // whole aligned rows: every peer's chunk through a 16-byte system-scope load of its
            // rows (batched by the compiler), summed in the same order as below
            if (vec && w.n_valid >= Cfg::kTileN) {
                const uint32_t bytes =
                    (uint32_t) (((int64_t) (Cfg::kTileM - 1) * N + Cfg::kTileN) * sizeof(bf16));
                for_each_chunk<Cfg>(cs, [&](int r, int c, const u32x4 &v) {
                    f32x2 s[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        s[e] = unpack_bf16x2(v[e]);
                    for (int t = 0; t < peers; ++t) {
                        const int64_t            src = (rank + 1 + t) % R;
                        const zero_arch::SysRows rows(bank + (src * M + w.row) * (int64_t) N + w.n0,
                                                      bytes);
                        const u32x4 p = rows.load((uint32_t) ((r * N + c) * sizeof(bf16)));
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            s[e] += unpack_bf16x2(p[e]);
                    }
                    u32x4 out;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        out[e] = pack_bf16x2(s[e].x, s[e].y);
                    store_chunk<false, Cfg::kNtStoreC>(w.c + r * w.ldc + c, out, Cfg::kTileN - c,
                                                       true);
                });
                return;
            }
        }
        for_each_chunk<Cfg>(cs, [&](int r, int c, const u32x4 &v) {
            const int n_left = w.n_valid - c;
            if (n_left <= 0)
                return;
            f32x2 s[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                s[e] = unpack_bf16x2(v[e]);
            for (int t = 0; t < peers; ++t) {
                const int64_t src = (rank + 1 + t) % R;
                const u32x4   p   = load_chunk_sys(
                    bank + (src * M + w.row + r) * (int64_t) N + w.n0 + c, n_left, vec);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    s[e] += unpack_bf16x2(p[e]);
            }
            u32x4 out;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                out[e] = pack_bf16x2(s[e].x, s[e].y);
            store_chunk<false, Cfg::kNtStoreC>(w.c + r * w.ldc + c, out, n_left, vec);
        });
    }
};

struct RsEpilogue {
    StageSignalEpilogue peer;
    AddPartialsEpilogue own;

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::CStage &cs, const TileWork &w) const {
        if (w.own)
            own.template apply<Cfg>(cs, w);
        else
            peer.template apply<Cfg>(cs, w);
    }
};

// GEMM + ZeroA2A: the own columns straight into the output, the peers' into staging + signal.
struct GemmA2aEpilogue {
    StageSignalEpilogue peer;

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::CStage &cs, const TileWork &w) const {
        if (w.own)
            store_tile<Cfg, false>(cs, w);
        else
            peer.template apply<Cfg>(cs, w);
    }
};

} // namespace primus_turbo::zero_collective::gemm_tile
