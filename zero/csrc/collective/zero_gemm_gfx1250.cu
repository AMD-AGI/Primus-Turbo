/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* GEMMs on gfx1250 (MI455X): HipKittens CDNA5 rung 12 (gemm/kernel_gfx1250.cuh), launched
// by the shared host side (collective/zero_gemm_launch.cuh).
#include "gemm/kernel_gfx1250.cuh"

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

void gemm_wgrad(const WgradArgs &, hipStream_t) {
    PRIMUS_TURBO_ERROR("zero wgrad GEMM: gfx950 only");
}

void a2a_gemm_wgrad(const A2aGemmArgs &, const WgradArgs &, int, const GemmTile &, hipStream_t) {
    PRIMUS_TURBO_ERROR("zero_a2a_gemm wgrad: gfx950 only");
}

} // namespace primus_turbo::zero_collective
