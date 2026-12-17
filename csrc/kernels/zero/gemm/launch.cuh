/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Host side of the Zero* GEMM tile, for every architecture: shape checks, the compiled tile
// configurations (Registry) and the launch of zero_gemm_kernel with a Schedule and an Epilogue. An
// architecture's gemm/<arch>/zero_gemm.cu includes its gemm/<arch>/kernel.cuh, then this file, and
// forwards the entry points of zero_gemm.h to GemmOps<Registry<its TileConfigs>>; the collective
// GEMMs launch through the same Registry and launch (csrc/kernels/zero/collective_gemm/launch.cuh).
#pragma once

#include <string>
#include <vector>

#include "kernels/zero/gemm/schedule.cuh"
#include "primus_turbo/macros.h"
#include "primus_turbo/zero_gemm.h"

namespace primus_turbo::zero_gemm {

namespace {

using namespace gemm_tile;

template <class Cfg> GemmTile tile_of() {
    return {Cfg::kTileM, Cfg::kTileN, Cfg::kTileK, Cfg::kWarpsM, Cfg::kWarpsN};
}

template <class Cfg> bool matches(const GemmTile &t) {
    return t.tile_m == Cfg::kTileM && t.tile_n == Cfg::kTileN && t.tile_k == Cfg::kTileK &&
           t.warps_m == Cfg::kWarpsM && t.warps_n == Cfg::kWarpsN;
}

std::string describe(const GemmTile &t) {
    return concat_strings(t.tile_m, "x", t.tile_n, "x", t.tile_k, " (", t.warps_m, "x", t.warps_n,
                          " waves)");
}

template <class... Cfgs> struct Registry {
    static std::vector<GemmTile> tiles() { return {tile_of<Cfgs>()...}; }

    // f.template operator()<Cfg>() for the compiled Cfg matching t.
    template <class F> static void dispatch(const GemmTile &t, F &&f) {
        const bool found =
            ((matches<Cfgs>(t) ? (f.template operator()<Cfgs>(), true) : false) || ...);
        if (!found) {
            std::string compiled;
            for (const GemmTile &c : tiles())
                compiled += (compiled.empty() ? "" : ", ") + describe(c);
            PRIMUS_TURBO_ERROR("no compiled Zero* GEMM tile ", describe(t),
                               "; compiled: ", compiled);
        }
    }
};

template <class Cfg, class Schedule, class Epilogue>
void launch(const Schedule &s, const Epilogue &e, const void *b, int N, int K, hipStream_t stream,
            int first = 0, int count = 0) {
    PRIMUS_TURBO_CHECK(K % Cfg::kKMultiple == 0, "zero GEMM: K=", K, " must be a multiple of ",
                       Cfg::kKMultiple);
    const int tiles = s.tiles();
    if (count == 0)
        count = tiles - first;
    PRIMUS_TURBO_CHECK(first >= 0 && count > 0 && first + count <= tiles, "zero GEMM: tiles [",
                       first, ", ", first + count, ") of ", tiles);
    launch_tiles<Cfg>(s, e, static_cast<const bf16 *>(b), N, K, stream, first, count);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

// R: the launch covers R x M rows of C.
void check_shape(const char *op, const GemmTile &t, int M, int N, int K, int R = 1) {
    PRIMUS_TURBO_CHECK(M > 0 && N > 0 && K > 0, op, ": empty shape M=", M, " N=", N, " K=", K);
    PRIMUS_TURBO_CHECK(M % t.tile_m == 0, op, ": M=", M,
                       " must be a multiple of tile_m=", t.tile_m);
    PRIMUS_TURBO_CHECK(N % 2 == 0, op, ": N=", N, " must be even");
    PRIMUS_TURBO_CHECK(t.group_m >= 1, op, ": group_m=", t.group_m);
    const int64_t tiles = (int64_t) R * (M / t.tile_m) * ((N + t.tile_n - 1) / t.tile_n);
    PRIMUS_TURBO_CHECK(tiles < ((int64_t) 1 << 31), op, ": ", tiles, " tiles");
}

} // namespace

// The entry points of zero_gemm.h over the compiled tile configurations Tiles.
template <class Tiles> struct GemmOps {
    static std::vector<GemmTile> gemm_tiles() { return Tiles::tiles(); }

    static void gemm(const void *a, const void *b, void *c, int M, int N, int K,
                     const GemmTile &tile, hipStream_t stream) {
        check_shape("zero gemm", tile, M, N, K);
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const GroupedSchedule<Cfg> s{
                static_cast<const bf16 *>(a), static_cast<bf16 *>(c), M, N, K, tile.group_m};
            launch<Cfg>(s, StoreEpilogue{}, b, N, K, stream);
        });
    }
};

} // namespace primus_turbo::zero_gemm
