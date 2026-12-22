/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero GEMM tile on gfx1250 (MI455X): HipKittens CDNA5 rung 12 (gemm/gfx1250/kernel.cuh),
// launched by the shared host side (gemm/launch.cuh).
#include "kernels/zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include "kernels/zero/gemm/gfx1250/kernel.cuh"

#include "kernels/zero/gemm/launch.cuh"

namespace primus_turbo::zero_gemm {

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

void gemm_wgrad(const WgradArgs &, hipStream_t) {
    PRIMUS_TURBO_ERROR("zero wgrad GEMM: gfx950 only");
}

} // namespace primus_turbo::zero_gemm

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
