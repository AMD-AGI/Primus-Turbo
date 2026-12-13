/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Host side of the Zero* GEMMs, for every architecture: shape checks and the launches of
// zero_gemm_kernel with each op's Schedule and Epilogue (zero/csrc/gemm). An architecture's
// collective/zero_gemm_<arch>.cu includes its gemm/kernel_<arch>.cuh, then this file, and forwards
// the entry points of zero_collective.h to GemmOps<Registry<its TileConfigs>>.
#pragma once

#include "collective/zero_collective.h"
#include "primus_turbo/macros.h"

#include "gemm/schedule.cuh"

namespace primus_turbo::zero_collective {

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

} // namespace

// The entry points of zero_collective.h over the compiled tile configurations Tiles.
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

    static void ag_gemm(const AgGemmArgs &g, const GemmTile &tile, hipStream_t stream) {
        check_shape("zero_ag_gemm", tile, g.M, g.N, g.K, g.R);
        check_group("zero_ag_gemm", tile, g.M, g.R, g.rank, g.chunks);
        PRIMUS_TURBO_CHECK(g.R == 1 || g.bank != nullptr, "zero_ag_gemm: no bank");
        PRIMUS_TURBO_CHECK(g.epoch == 0 || g.flags != nullptr, "zero_ag_gemm: no flags");
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const AgSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                    static_cast<const bf16 *>(g.bank),
                                    g.flags,
                                    g.epoch,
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
        PRIMUS_TURBO_CHECK(g.epoch == 0 || g.flags != nullptr, "zero_gemm_rs: no flags");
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
            const RsEpilogue      e{
                     {g.counters},
                     {static_cast<const bf16 *>(g.bank), g.flags, g.epoch, g.M, g.N, g.R, g.rank}};
            launch<Cfg>(s, e, g.b, g.N, g.K, stream, g.first_tile, g.num_tiles);
        });
    }

    static void gemm_rs_multi(const RsGemmArgs *g, int n, const GemmTile &tile,
                              hipStream_t stream) {
        PRIMUS_TURBO_CHECK(n >= 1 && n <= kMaxRsMulti, "zero_gemm_rs_multi: ", n, " ops");
        bool launched = false;
        Tiles::dispatch(tile, [&]<class Cfg>() {
            RsSchedule<Cfg> s[kMaxRsMulti];
            RsEpilogue      e[kMaxRsMulti];
            const void     *b[kMaxRsMulti];
            int             K[kMaxRsMulti], first[kMaxRsMulti], count[kMaxRsMulti];
            for (int i = 0; i < n; i++) {
                check_shape("zero_gemm_rs", tile, g[i].M, g[i].N, g[i].K, g[i].R);
                check_group("zero_gemm_rs", tile, g[i].M, g[i].R, g[i].rank, g[i].chunks);
                PRIMUS_TURBO_CHECK(g[i].R == 1 || (g[i].bank != nullptr && g[i].stage != nullptr),
                                   "zero_gemm_rs: no bank or staging buffer");
                PRIMUS_TURBO_CHECK(g[i].epoch == 0 || g[i].flags != nullptr,
                                   "zero_gemm_rs: no flags");
                PRIMUS_TURBO_CHECK(g[i].K % Cfg::kKMultiple == 0, "zero GEMM: K=", g[i].K,
                                   " must be a multiple of ", Cfg::kKMultiple);
                s[i]            = RsSchedule<Cfg>{static_cast<const bf16 *>(g[i].a),
                                                  static_cast<bf16 *>(g[i].out),
                                                  static_cast<bf16 *>(g[i].stage),
                                                  g[i].M,
                                                  g[i].N,
                                                  g[i].K,
                                                  g[i].R,
                                                  g[i].rank,
                                                  g[i].chunks,
                                                  tile.group_m};
                e[i]            = RsEpilogue{{g[i].counters},
                                             {static_cast<const bf16 *>(g[i].bank), g[i].flags, g[i].epoch,
                                              g[i].M, g[i].N, g[i].R, g[i].rank}};
                b[i]            = g[i].b;
                K[i]            = g[i].K;
                first[i]        = g[i].first_tile;
                const int tiles = s[i].tiles();
                count[i]        = g[i].num_tiles ? g[i].num_tiles : tiles - first[i];
                PRIMUS_TURBO_CHECK(first[i] >= 0 && count[i] > 0 && first[i] + count[i] <= tiles,
                                   "zero GEMM: tiles [", first[i], ", ", first[i] + count[i],
                                   ") of ", tiles);
            }
            launched = launch_rs_multi<Cfg>(s, e, b, K, first, count, n, stream);
            if (launched)
                PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
        });
        if (!launched)
            for (int i = 0; i < n; i++)
                gemm_rs(g[i], tile, stream);
    }

    static void a2a_gemm(const A2aGemmArgs &g, const GemmTile &tile, hipStream_t stream) {
        check_shape("zero_a2a_gemm", tile, g.M, g.N, g.R * g.K);
        check_group("zero_a2a_gemm", tile, g.M, g.R, g.rank, g.chunks, true);
        PRIMUS_TURBO_CHECK(g.K % tile.tile_k == 0, "zero_a2a_gemm: K=", g.K,
                           " (per rank) must be a multiple of tile_k=", tile.tile_k);
        PRIMUS_TURBO_CHECK(g.R == 1 || g.bank != nullptr, "zero_a2a_gemm: no bank");
        PRIMUS_TURBO_CHECK(g.epoch == 0 || g.flags != nullptr, "zero_a2a_gemm: no flags");
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const A2aSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                     static_cast<const bf16 *>(g.bank),
                                     g.flags,
                                     g.epoch,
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
        Tiles::dispatch(tile, [&]<class Cfg>() {
            const GemmA2aSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
                                         static_cast<bf16 *>(g.out),
                                         static_cast<bf16 *>(g.stage),
                                         g.M,
                                         g.N,
                                         g.K,
                                         g.R,
                                         g.rank,
                                         g.chunks,
                                         tile.group_m};
            if (g.split_ws != nullptr) {
                PRIMUS_TURBO_CHECK(g.split_counters != nullptr && g.K % 256 == 0,
                                   "zero_gemm_a2a: chunk-0 split needs counters and K % 256 == 0");
                const bool launched =
                    launch_gemm_a2a_split0<Cfg>(s, GemmA2aEpilogue{{g.counters}}, g.b, g.R * g.N,
                                                g.K, g.split_ws, g.split_counters, stream);
                PRIMUS_TURBO_CHECK(launched,
                                   "zero_gemm_a2a: no chunk-0 split on this architecture");
                PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
                return;
            }
            launch<Cfg>(s, GemmA2aEpilogue{{g.counters}}, g.b, g.R * g.N, g.K, stream);
        });
    }
};

} // namespace primus_turbo::zero_collective
