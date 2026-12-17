/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* collective GEMMs on gfx1250 (MI455X): the Zero GEMM tile (gemm/gfx1250/kernel.cuh) with
// the collective schedules and epilogues, launched by the shared host side
// (kernels/zero/collective_gemm/launch.cuh).
#include "kernels/zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include "kernels/zero/gemm/gfx1250/kernel.cuh"

#include "kernels/zero/collective_gemm/launch.cuh"

namespace primus_turbo::zero_collective_gemm {

namespace {
using Ops = CollectiveGemmOps<zero_gemm::Registry<zero_gemm::gemm_tile::TileConfig>>;
} // namespace

void ag_gemm(const AgGemmArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::ag_gemm(args, tile, stream);
}

void gemm_rs(const RsGemmArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::gemm_rs(args, tile, stream);
}

void a2a_gemm(const A2aGemmArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::a2a_gemm(args, tile, stream);
}

void gemm_a2a(const GemmA2aArgs &args, const GemmTile &tile, hipStream_t stream) {
    Ops::gemm_a2a(args, tile, stream);
}

} // namespace primus_turbo::zero_collective_gemm

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
