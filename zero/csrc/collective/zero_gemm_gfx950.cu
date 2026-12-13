/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* GEMMs on gfx950 (MI355X): HipKittens' CDNA4 bf16 GEMM (gemm/kernel_gfx950.cuh),
// launched by the shared host side (collective/zero_gemm_launch.cuh).
#include "gemm/a2a_wgrad_gfx950.cuh"
#include "gemm/kernel_gfx950.cuh"
#include "gemm/wgrad_gfx950.cuh"

#include "collective/zero_gemm_launch.cuh"

namespace primus_turbo::zero_collective {

namespace {
using Ops = GemmOps<Registry<gemm_tile::TileConfig>>;
} // namespace

std::vector<GemmTile> gemm_tiles() {
    return Ops::gemm_tiles();
}

void gemm(const void *a, const void *b, void *c, int M, int N, int K, const GemmTile &tile,
          hipStream_t stream) {
    Ops::gemm(a, b, c, M, N, K, tile, stream);
}

void ag_gemm(const AgGemmArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::ag_gemm(args, tile, stream);
}

void gemm_rs(const RsGemmArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::gemm_rs(args, tile, stream);
}

void gemm_rs_multi(const RsGemmArgs *args, int n, const GemmTile &tile, hipStream_t stream) {
    Ops::gemm_rs_multi(args, n, tile, stream);
}

void a2a_gemm(const A2aGemmArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::a2a_gemm(args, tile, stream);
}

void gemm_a2a(const GemmA2aArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::gemm_a2a(args, tile, stream);
}

namespace {

// gemm_wgrad's argument checks; the launch's work items.
int64_t check_wgrad(const WgradArgs &p) {
    using Cfg = gemm_tile::TileConfig;
    PRIMUS_TURBO_CHECK(p.M > 0 && p.N > 0 && p.K > 0 && p.M % Cfg::kTileM == 0 &&
                           p.N % Cfg::kTileN == 0 && p.K % 64 == 0,
                       "zero wgrad: M=", p.M, " N=", p.N, " K=", p.K,
                       " (M, N multiples of 256, K of 64)");
    PRIMUS_TURBO_CHECK(p.lda >= (p.seg_cols ? p.seg_cols : p.M) && p.ldb >= p.N && p.ldd >= p.N &&
                           p.lda % 8 == 0 && p.ldb % 8 == 0 && p.ldd % 8 == 0,
                       "zero wgrad: row strides ", p.lda, " ", p.ldb, " ", p.ldd);
    const int64_t m_blocks = p.seg_cols > 0 && p.num_segs > 0
                                 ? (int64_t) p.num_segs * (p.seg_cols / Cfg::kTileM)
                                 : p.M / Cfg::kTileM;
    const int64_t tiles    = m_blocks * (p.N / Cfg::kTileN);
    PRIMUS_TURBO_CHECK(p.split >= 1 && p.split <= p.K / 64 && tiles * p.split < (1ll << 31),
                       "zero wgrad: split=", p.split);
    PRIMUS_TURBO_CHECK(p.split == 1 || (p.workspace != nullptr && p.counters != nullptr),
                       "zero wgrad: split > 1 needs a workspace and counters");
    PRIMUS_TURBO_CHECK(p.seg_cols == 0 || (p.seg_cols % Cfg::kTileM == 0 && p.M % p.seg_cols == 0 &&
                                           p.M / p.seg_cols <= kMaxPeers + 1),
                       "zero wgrad: segments of ", p.seg_cols, " columns over M=", p.M);
    const int nseg = p.seg_cols > 0 ? p.M / p.seg_cols : 1;
    PRIMUS_TURBO_CHECK(p.first_seg >= 0 && p.first_seg < nseg && p.num_segs >= 0 &&
                           p.num_segs <= nseg && (p.seg_cols > 0 || p.num_segs == 0),
                       "zero wgrad: segments ", p.first_seg, " + ", p.num_segs, " of ", nseg);
    PRIMUS_TURBO_CHECK(p.flags == nullptr ||
                           (p.seg_cols > 0 && p.epoch > 0 && p.chunk_unit > 0 &&
                            p.chunk_unit % 64 == 0 && p.K % p.chunk_unit == 0 && p.chunks >= 1 &&
                            p.chunks <= p.K / p.chunk_unit && p.chunks <= kMaxChunks &&
                            p.own_seg >= 0 && p.own_seg < nseg),
                       "zero wgrad: arrival of ", p.chunks, " pieces of ", p.chunk_unit,
                       "-row blocks over K=", p.K, ", own segment ", p.own_seg);
    return tiles * p.split;
}

} // namespace

void gemm_wgrad(const WgradArgs &p, hipStream_t stream) {
    using Cfg         = gemm_tile::TileConfig;
    const int64_t num = check_wgrad(p);
    gemm_tile::zero_wgrad_kernel<Cfg><<<(unsigned) num, Cfg::kThreads, 0, stream>>>(p);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void a2a_gemm_wgrad(const A2aGemmArgs &g, const WgradArgs &w, int w_first, const GemmTile &tile,
                    hipStream_t stream) {
    using Cfg = gemm_tile::TileConfig;
    PRIMUS_TURBO_CHECK(matches<Cfg>(tile), "zero_a2a_gemm wgrad: tile ", tile.tile_m, "x",
                       tile.tile_n, "x", tile.tile_k, " (one launch needs the 256x256x64 tile)");
    check_shape("zero_a2a_gemm", tile, g.M, g.N, g.R * g.K);
    check_group("zero_a2a_gemm", tile, g.M, g.R, g.rank, g.chunks, true);
    PRIMUS_TURBO_CHECK(g.K % tile.tile_k == 0, "zero_a2a_gemm: K=", g.K,
                       " (per rank) must be a multiple of tile_k=", tile.tile_k);
    PRIMUS_TURBO_CHECK(g.R == 1 || g.bank != nullptr, "zero_a2a_gemm: no bank");
    PRIMUS_TURBO_CHECK(g.epoch == 0 || g.flags != nullptr, "zero_a2a_gemm: no flags");
    const int64_t items = check_wgrad(w);
    PRIMUS_TURBO_CHECK(w.split == 1 && w_first >= 0 && w_first <= items,
                       "zero_a2a_gemm wgrad: split ", w.split, ", first ", w_first, " of ", items);
    const gemm_tile::A2aSchedule<Cfg> s{static_cast<const bf16 *>(g.a),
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
    const int                         K    = g.R * g.K;
    const auto                        grid = (unsigned) (s.tiles() + items);
    const auto                       *b    = static_cast<const bf16 *>(g.b);
    if (K % Cfg::kKPair == 0)
        gemm_tile::zero_a2a_gemm_wgrad_kernel<Cfg, false>
            <<<grid, Cfg::kThreads, 0, stream>>>(b, g.N, K, s, w, w_first);
    else
        gemm_tile::zero_a2a_gemm_wgrad_kernel<Cfg, true>
            <<<grid, Cfg::kThreads, 0, stream>>>(b, g.N, K, s, w, w_first);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

} // namespace primus_turbo::zero_collective
