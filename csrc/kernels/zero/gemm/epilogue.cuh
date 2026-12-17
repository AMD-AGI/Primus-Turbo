/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Epilogues of the Zero* GEMM tile: what a workgroup does with its C tile, staged in LDS as bf16 by
// the kernel. Every one walks the staged tile with for_each_chunk (8 columns of a row per access),
// so the LDS -> global path is changed in one place. The collective GEMMs' epilogues are
// collective_gemm/epilogue.cuh.
#pragma once

#include "kernels/zero/common/arch/arch.cuh"
#include "kernels/zero/common/sync/sys_sync.cuh"
#include "kernels/zero/gemm/operand.cuh"

namespace primus_turbo::zero_gemm::gemm_tile {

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

} // namespace primus_turbo::zero_gemm::gemm_tile
