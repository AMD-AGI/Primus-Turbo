/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The one kernel of the Zero* GEMMs: a Schedule, the Mainloop of a TileConfig and an Epilogue.
#pragma once

#include "gemm/epilogue_gfx1250.cuh"
#include "gemm/mainloop_gfx1250.cuh"
#include "gemm/schedule.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

// One workgroup per tile; b is [N, K]. The LDS is this kernel's only allocation, so it starts at
// LDS address 0 and the mainloop's segment placement holds.
template <class Cfg, class Schedule, class Epilogue>
__global__ __launch_bounds__(Cfg::kThreads, 1) void zero_gemm_kernel(const bf16 *b, int N, int K,
                                                                     Schedule s, Epilogue e) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    const TileWork                                 w = s.tile(blockIdx.x);
    s.wait(w);
    typename Cfg::Acc acc;
    Mainloop<Cfg>::run((hk::lds_char *) smem, w.a, Operand{b + (int64_t) w.n0 * K, K, N - w.n0}, K,
                       acc);
    e.template apply<Cfg>(acc, w);
}

} // namespace primus_turbo::zero_collective::gemm_tile
