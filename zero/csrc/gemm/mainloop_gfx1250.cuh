/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The K loop of a Zero* GEMM tile, after the HipKittens gfx1250 GEMM ladder
// (3rdparty/hipkittens/kernels/udna1/gemm/bf16fp32/gfx1250: gemm_expert, gemm_tdm_arrive):
//
//   - wave 0 moves A's slabs of a K step into LDS with the Tensor Data Mover, wave 1 B's;
//   - kStages K steps in flight: the transfers of step k + kStages - 1 run under step k's WMMAs;
//   - one workgroup barrier per K step: the producers have drained their transfers of the step
//     about to be read, and every wave is done reading the stage about to be refilled;
//   - each wave loads its WMMA operands from the padded slabs and accumulates with mma_ABt
//     (wmma_f32_16x16x32_bf16) into an fp32 register tile.
#pragma once

#include "gemm/tile_config.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

template <class Cfg> struct Mainloop {
    using Acc = typename Cfg::Acc;

    static constexpr int kStages = Cfg::kStages;
    static constexpr int kSlabs  = Cfg::kSlabs;

    __device__ __forceinline__ static hk::lds_char *a_slab(hk::lds_char *lds, int stage, int slab) {
        return lds + (stage * kSlabs + slab) * Cfg::ASlab::kBytes;
    }
    __device__ __forceinline__ static hk::lds_char *b_slab(hk::lds_char *lds, int stage, int slab) {
        return lds + Cfg::kBOffset + (stage * kSlabs + slab) * Cfg::BSlab::kBytes;
    }

    // Wave 0 issues A's slabs of K step `step` into `stage`, wave 1 B's.
    __device__ __forceinline__ static void issue(hk::lds_char *lds, int stage, int step,
                                                 const Operand &a, const Operand &b, int K,
                                                 int wid) {
        const int k0 = step * Cfg::kTileK;
        if (wid == 0) {
#pragma unroll
            for (int j = 0; j < kSlabs; ++j) {
                const int k = k0 + j * Cfg::kSlabK;
                hk::tdm_load_slab<Cfg::kTileM>(a_slab(lds, stage, j), a.base + k, a.rows, K - k,
                                               a.ld);
            }
        } else if (wid == 1) {
#pragma unroll
            for (int j = 0; j < kSlabs; ++j) {
                const int k = k0 + j * Cfg::kSlabK;
                hk::tdm_load_slab<Cfg::kTileN>(b_slab(lds, stage, j), b.base + k, b.rows, K - k,
                                               b.ld);
            }
        }
    }

    // acc = A[0 .. kTileM) @ B[0 .. kTileN)^T over K (a multiple of kTileK), this wave's part of
    // the tile. Every wave of the workgroup calls it; `lds` holds Cfg::kLdsBytes.
    __device__ static void run(hk::lds_char *lds, const Operand &a, const Operand &b, int K,
                               Acc &acc) {
        const int wid   = hk::warpid();
        const int a_r0  = wid / Cfg::kWarpsN * Cfg::kWarpM;
        const int b_r0  = wid % Cfg::kWarpsN * Cfg::kWarpN;
        const int steps = K / Cfg::kTileK;

        hk::zero(acc);
#pragma unroll
        for (int p = 0; p < kStages - 1; ++p)
            if (p < steps)
                issue(lds, p, p, a, b, K, wid);

        if constexpr (Cfg::kExpert)
            hk::set_expert(true);
        for (int k = 0; k < steps; ++k) {
            // this wave's transfers of step k have landed; later steps' may stay in flight
            if (wid < 2) {
                if (k + kStages - 2 < steps)
                    hk::wait_tensorcnt<(kStages - 2) * kSlabs>();
                else
                    hk::wait_tensorcnt<0>();
            }
            hk::wg_sync();
            if (k + kStages - 1 < steps)
                issue(lds, (k + kStages - 1) % kStages, k + kStages - 1, a, b, K, wid);

            const int stage = k % kStages;
#pragma unroll
            for (int j = 0; j < kSlabs; ++j) {
                // the previous WMMAs have read their operands before these loads overwrite them
                if constexpr (Cfg::kExpert)
                    hk::wait_alu();
                typename Cfg::AFrag af;
                typename Cfg::BFrag bf;
                const hk::lds_char *as = a_slab(lds, stage, j);
                const hk::lds_char *bs = b_slab(lds, stage, j);
#pragma unroll
                for (int i = 0; i < Cfg::kWarpM / 16; ++i)
                    af.t[i] = hk::load_operand<Cfg::kTileM>(as, a_r0 + 16 * i);
#pragma unroll
                for (int i = 0; i < Cfg::kWarpN / 16; ++i)
                    bf.t[i] = hk::load_operand<Cfg::kTileN>(bs, b_r0 + 16 * i);
                // all of the slab's operand reads go out ahead of its WMMAs: left alone, the
                // scheduler sinks each B read to just before its four WMMAs, into one register,
                // and every four WMMAs wait out a full LDS round trip
                __builtin_amdgcn_sched_barrier(0);
                hk::mma_ABt<Cfg::kReuse>(acc, af, bf);
            }
        }
        if constexpr (Cfg::kExpert) {
            hk::wait_alu();
            hk::set_expert(false);
        }
    }
};

} // namespace primus_turbo::zero_collective::gemm_tile
