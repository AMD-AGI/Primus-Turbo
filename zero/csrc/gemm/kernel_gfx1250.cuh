/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The one kernel of the Zero* GEMMs: a Schedule, the Mainloop of the TileConfig and an Epilogue.
#pragma once

#include "gemm/epilogue.cuh"
#include "gemm/mainloop_gfx1250.cuh"
#include "gemm/schedule.cuh"
#include "primus_turbo/macros.h"

namespace primus_turbo::zero_collective::gemm_tile {

// One workgroup per tile; b is [N, K]. The LDS is this kernel's only allocation, so it starts at
// LDS address 0. C goes through LDS (over the operand stages) as bf16, as upstream rung 10 on:
// a lane's accumulator run is 8 columns of one row, so stored straight from registers a wave
// touches a cache line per lane; staged, a wave stores 512 contiguous bytes of one row.
template <class Cfg, class Schedule, class Epilogue>
__global__ __launch_bounds__(Cfg::kThreads, 1) void zero_gemm_kernel(const bf16 *b, int N, int K,
                                                                     Schedule s, Epilogue e) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    const auto                                     w = s.tile(blockIdx.x);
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

// The launch of one tile per workgroup (zero_gemm_launch.cuh); tiles [first, first + count) of the
// schedule, here always all of them.
template <class Cfg, class Schedule, class Epilogue>
void launch_tiles(const Schedule &s, const Epilogue &e, const bf16 *b, int N, int K,
                  hipStream_t stream, int first, int count) {
    PRIMUS_TURBO_CHECK(first == 0 && count == s.tiles(), "zero GEMM: gfx1250 launches every tile");
    zero_gemm_kernel<Cfg, Schedule, Epilogue>
        <<<s.tiles(), Cfg::kThreads, 0, stream>>>(b, N, K, s, e);
}

// The grouped RS launch (gfx950's kernel_gfx950.cuh): not here, the caller launches each.
template <class Cfg>
bool launch_rs_multi(const RsSchedule<Cfg> *, const RsEpilogue *, const void *const *, const int *,
                     const int *, const int *, int, hipStream_t) {
    return false;
}

// zero_gemm_a2a's chunk-0 split (gfx950's kernel_gfx950.cuh): not here.
template <class Cfg>
bool launch_gemm_a2a_split0(const GemmA2aSchedule<Cfg> &, const GemmA2aEpilogue &, const void *,
                            int, int, float *, uint64_t *, hipStream_t) {
    return false;
}

} // namespace primus_turbo::zero_collective::gemm_tile
