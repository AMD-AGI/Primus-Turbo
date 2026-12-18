/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The one kernel of the Zero* GEMMs: a Schedule, the Mainloop of the TileConfig and an Epilogue.
#pragma once

#include "kernels/zero/gemm/epilogue.cuh"
#include "kernels/zero/gemm/gfx1250/mainloop.cuh"
#include "kernels/zero/gemm/schedule.cuh"
#include "primus_turbo/macros.h"

namespace primus_turbo::zero_gemm::gemm_tile {

// One workgroup per tile; b is [N, K]. The LDS is this kernel's only allocation, so it starts at
// LDS address 0. C goes through LDS (over the operand stages) as bf16, as upstream rung 10 on:
// a lane's accumulator run is 8 columns of one row, so stored straight from registers a wave
// touches a cache line per lane; staged, a wave stores 512 contiguous bytes of one row.
template <class Cfg, class Schedule, class Epilogue>
__global__ __launch_bounds__(Cfg::kThreads, 1) void zero_gemm_kernel(const bf16 *b, int N, int K,
                                                                     Schedule s, Epilogue e,
                                                                     int first) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    const auto                                     w = s.tile(first + (int) blockIdx.x);
    s.wait(w);
    typename Cfg::Acc acc;
    Mainloop<Cfg>::run(smem, w.a, w.a.b_for(b + (int64_t) w.n0 * K, K, N - w.n0), K, acc);

    auto     &cs  = *reinterpret_cast<typename Cfg::CStage *>(smem);
    const int wid = kittens::warpid();
    kittens::sync::sync();
    kittens::store(cs, acc, wid / 2 * Cfg::kWarpN, wid % 2 * Cfg::kWarpM);
    kittens::sync::wait_ds<0>();
    kittens::sync::sync();
    e.template apply<Cfg>(cs, w);
}

// The launch of one tile per workgroup (gemm/launch.cuh): tiles [first, first + count) of the
// schedule (zero_gemm_rs_group and the wgrad in the op launch the peers' tiles apart from the own).
template <class Cfg, class Schedule, class Epilogue>
void launch_tiles(const Schedule &s, const Epilogue &e, const bf16 *b, int N, int K,
                  hipStream_t stream, int first, int count) {
    zero_gemm_kernel<Cfg, Schedule, Epilogue>
        <<<count, Cfg::kThreads, 0, stream>>>(b, N, K, s, e, first);
}

} // namespace primus_turbo::zero_gemm::gemm_tile
