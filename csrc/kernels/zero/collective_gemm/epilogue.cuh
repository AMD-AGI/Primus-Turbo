/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Epilogues of the collective GEMMs (see gemm/epilogue.cuh): staging plus a counter the copy
// engines poll, and the sum of the received partials.
#pragma once

#include "kernels/zero/collective_gemm/operand.cuh"
#include "kernels/zero/common/arch/arch.cuh"
#include "kernels/zero/common/sync/sys_sync.cuh"
#include "kernels/zero/gemm/epilogue.cuh"

namespace primus_turbo::zero_collective_gemm::gemm_tile {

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
    const bf16 *bank_in; // [R * M, N]: rank src's partial of this rank's rows at row src * M (with
                         // dev: in bank 0)
    const uint64_t              *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t                     epoch; // the call's flag value; 0 (and no dev): no waiting
    zero_collective::DeviceEpoch dev;   // see call_epoch
    int                          M, N, R, rank;

    template <class Cfg>
    __device__ __forceinline__ void apply(const typename Cfg::CStage &cs, const TileWork &w) const {
        const int      peers = R - 1;
        const uint64_t e     = call_epoch(epoch, dev);
        const bf16    *bank  = call_bank(bank_in, dev, e);
        if (e != 0 && (int) threadIdx.x < peers)
            sdma::spin_until_ge(flags, flag_slot((rank + 1 + (int) threadIdx.x) % R, w.chunk), e,
                                "zero_gemm_rs");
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

} // namespace primus_turbo::zero_collective_gemm::gemm_tile
