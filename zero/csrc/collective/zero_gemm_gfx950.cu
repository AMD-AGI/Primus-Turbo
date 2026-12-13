/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* GEMMs on gfx950 (MI355X): HipKittens' CDNA4 bf16 GEMM (gemm/kernel_gfx950.cuh),
// launched by the shared host side (collective/zero_gemm_launch.cuh).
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

void gemm_wgrad(const WgradArgs &p, hipStream_t stream) {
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
    gemm_tile::zero_wgrad_kernel<Cfg>
        <<<(unsigned) (tiles * p.split), Cfg::kThreads, 0, stream>>>(p);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

} // namespace primus_turbo::zero_collective
