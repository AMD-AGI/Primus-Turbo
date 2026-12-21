/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Host side of the Zero* collective GEMMs, for every architecture: their shape checks and the
// launches of zero_gemm_kernel with each op's Schedule and Epilogue, through the Registry and
// launch of gemm/launch.cuh. An architecture's collective_gemm/<arch>/zero_collective_gemm.cu
// includes its gemm/<arch>/kernel.cuh, then this file, and forwards the entry points of
// zero_collective_gemm.h to CollectiveGemmOps<Registry<its TileConfigs>>.
#pragma once

#include "kernels/zero/collective_gemm/epilogue.cuh"
#include "kernels/zero/collective_gemm/schedule.cuh"
#include "kernels/zero/gemm/launch.cuh"
#include "primus_turbo/macros.h"
#include "primus_turbo/zero_collective_gemm.h"

namespace primus_turbo::zero_collective_gemm {

namespace {

using namespace gemm_tile;
using zero_gemm::check_shape;
using zero_gemm::launch;

void check_group(const char *op, const GemmTile &t, int M, int R, int rank, int chunks,
                 bool uneven = false) {
    PRIMUS_TURBO_CHECK(R >= 1 && R <= kMaxPeers + 1 && rank >= 0 && rank < R, op, ": rank ", rank,
                       " of ", R);
    PRIMUS_TURBO_CHECK(chunks >= 1 && chunks <= kMaxChunks, op, ": chunks=", chunks);
    if (uneven)
        PRIMUS_TURBO_CHECK(chunks <= M / t.tile_m, op, ": chunks=", chunks, " above the ",
                           M / t.tile_m, " row blocks");
    else
        PRIMUS_TURBO_CHECK((M / t.tile_m) % chunks == 0, op, ": M=", M,
                           " must be a multiple of chunks * tile_m = ", chunks * t.tile_m);
}

void check_device_epoch(const char *op, const zero_collective::DeviceEpoch &d) {
    PRIMUS_TURBO_CHECK(d.word == nullptr || !zero_arch::kGfx950, op,
                       ": the device epoch is gfx1250's");
}

// An op that waits for the epoch (or the device epoch) needs the flags.
void check_epoch(const char *op, uint64_t epoch, const zero_collective::DeviceEpoch &d,
                 const uint64_t *flags) {
    check_device_epoch(op, d);
    PRIMUS_TURBO_CHECK(d.word == nullptr || epoch == 0, op, ": an epoch and the device epoch");
    PRIMUS_TURBO_CHECK((epoch == 0 && d.word == nullptr) || flags != nullptr, op, ": no flags");
}

} // namespace

// The entry points of zero_collective_gemm.h over the compiled tile configurations Tiles.
template <class Tiles> struct CollectiveGemmOps {
    static void ag_gemm(const AgGemmArgs &g, const GemmTile &tile, hipStream_t stream) {
        check_shape("zero_ag_gemm", tile, g.M, g.N, g.K, g.R);
        check_group("zero_ag_gemm", tile, g.M, g.R, g.rank, g.chunks);
        PRIMUS_TURBO_CHECK(g.R == 1 || g.bank != nullptr, "zero_ag_gemm: no bank");
        check_epoch("zero_ag_gemm", g.epoch, g.device_epoch, g.flags);
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const AgSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                    static_cast<const bf16 *>(g.bank),
                                    g.flags,
                                    g.epoch,
                                    g.device_epoch,
                                    static_cast<bf16 *>(g.out),
                                    g.M,
                                    g.N,
                                    g.K,
                                    g.R,
                                    g.rank,
                                    g.chunks,
                                    tile.group_m,
                                    g.seg_swizzle};
            launch<Cfg>(s, StoreEpilogue{}, g.b, g.N, g.K, stream);
        });
    }

    static void gemm_rs(const RsGemmArgs &g, const GemmTile &tile, hipStream_t stream) {
        check_shape("zero_gemm_rs", tile, g.M, g.N, g.K, g.R);
        check_group("zero_gemm_rs", tile, g.M, g.R, g.rank, g.chunks);
        PRIMUS_TURBO_CHECK(g.R == 1 || (g.bank != nullptr && g.stage != nullptr),
                           "zero_gemm_rs: no bank or staging buffer");
        check_epoch("zero_gemm_rs", g.epoch, g.device_epoch, g.flags);
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const RsSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                    static_cast<bf16 *>(g.out),
                                    static_cast<bf16 *>(g.stage),
                                    g.M,
                                    g.N,
                                    g.K,
                                    g.R,
                                    g.rank,
                                    g.chunks,
                                    tile.group_m};
            const RsEpilogue      e{{g.counters},
                                    {static_cast<const bf16 *>(g.bank), g.flags, g.epoch, g.device_epoch,
                                     g.M, g.N, g.R, g.rank}};
            launch<Cfg>(s, e, g.b, g.N, g.K, stream, g.first_tile, g.num_tiles);
        });
    }

    static void a2a_gemm(const A2aGemmArgs &g, const GemmTile &tile, hipStream_t stream) {
        check_shape("zero_a2a_gemm", tile, g.M, g.N, g.R * g.K);
        check_group("zero_a2a_gemm", tile, g.M, g.R, g.rank, g.chunks, true);
        PRIMUS_TURBO_CHECK(g.K % tile.tile_k == 0, "zero_a2a_gemm: K=", g.K,
                           " (per rank) must be a multiple of tile_k=", tile.tile_k);
        PRIMUS_TURBO_CHECK(g.R == 1 || g.bank != nullptr, "zero_a2a_gemm: no bank");
        check_epoch("zero_a2a_gemm", g.epoch, g.device_epoch, g.flags);
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const A2aSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                     static_cast<const bf16 *>(g.bank),
                                     g.flags,
                                     g.epoch,
                                     g.device_epoch,
                                     static_cast<bf16 *>(g.out),
                                     g.M,
                                     g.N,
                                     g.K,
                                     g.R,
                                     g.rank,
                                     g.chunks,
                                     tile.group_m,
                                     g.stagger};
            launch<Cfg>(s, StoreEpilogue{}, g.b, g.N, g.R * g.K, stream);
        });
    }

    static void gemm_a2a(const GemmA2aArgs &g, const GemmTile &tile, hipStream_t stream) {
        check_shape("zero_gemm_a2a", tile, g.M, g.N, g.K, g.R);
        check_group("zero_gemm_a2a", tile, g.M, g.R, g.rank, g.chunks);
        PRIMUS_TURBO_CHECK(g.R == 1 || g.stage != nullptr, "zero_gemm_a2a: no staging buffer");
        check_device_epoch("zero_gemm_a2a", g.device_epoch);
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const GemmA2aSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                         static_cast<bf16 *>(g.out),
                                         static_cast<bf16 *>(g.stage),
                                         g.device_epoch,
                                         g.M,
                                         g.N,
                                         g.K,
                                         g.R,
                                         g.rank,
                                         g.chunks,
                                         tile.group_m};
            launch<Cfg>(s, GemmA2aEpilogue{{g.counters}}, g.b, g.R * g.N, g.K, stream);
        });
    }
};

} // namespace primus_turbo::zero_collective_gemm
