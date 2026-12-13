/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// zero_a2a_gemm and its wgrad in one launch (gfx950, zero_collective.h a2a_gemm_wgrad): positions
// [0, w_first) of the XCD-renumbered order are wgrad items (wgrad_item: the exchanged operand's
// segments from first_seg on), [w_first, w_first + G) the GEMM's G tiles, the rest the remaining
// wgrad items. As separate launches the own segment's wgrad (a partial wave), the GEMM and the
// peers' wgrad each waited for the one before to drain: on the Ulysses bwd QKV shapes the wgrad
// alone took as long in two launches (1/4 + 3/4 of its tiles) as in one.
#pragma once

#include "gemm/kernel_gfx950.cuh"
#include "gemm/wgrad_gfx950.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

template <class Cfg, bool kMasked>
__global__ __launch_bounds__(Cfg::kThreads,
                             2) void zero_a2a_gemm_wgrad_kernel(const bf16 *b, int N, int K,
                                                                A2aSchedule<Cfg> s, WgradArgs p,
                                                                int w_first) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];

    const int gemm_tiles = s.tiles();
    const int pid = kittens::chiplet_transform_chunked(blockIdx.x, gemm_tiles + wgrad_tiles<Cfg>(p),
                                                       Cfg::kXcds, Cfg::kXcdChunk);
    if (pid < w_first || pid >= w_first + gemm_tiles) {
        wgrad_item<Cfg>(p, pid < w_first ? pid : pid - gemm_tiles, smem);
        return;
    }
    const auto w = s.tile(pid - w_first);
    s.wait(w);
    typename Cfg::Acc acc;
    Mainloop<Cfg>::template run<kMasked>(smem, w.a, w.a.b_for(b + (int64_t) w.n0 * K, K, N - w.n0),
                                         K, acc);
    auto &cs = *reinterpret_cast<typename Cfg::CStage *>(smem);
    __syncthreads();
    stage_c<Cfg>(acc, cs);
    __syncthreads();
    StoreEpilogue{}.template apply<Cfg>(cs, w);
}

} // namespace primus_turbo::zero_collective::gemm_tile
