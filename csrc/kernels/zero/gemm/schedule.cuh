/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Schedules of the Zero* GEMM tile: which tile workgroup `pid` computes, where its A rows come
// from, where its C goes and what it waits for before its main loop. The launch has one workgroup
// per tile, in the order the tiles' inputs become available. The plain GEMM's is here, the
// collective GEMMs' are collective_gemm/schedule.cuh.
#pragma once

#include "kernels/zero/gemm/operand.cuh"

namespace primus_turbo::zero_gemm::gemm_tile {

// Tile pid of an m_blocks x n_blocks grid in GROUP_M order: group_m m-blocks at a time, all their
// n-blocks, m fastest (the tiles of a group share B columns and, across groups, A rows).
__host__ __device__ __forceinline__ void group_mn(int pid, int m_blocks, int n_blocks, int group_m,
                                                  int &mb, int &nb) {
    const int in_group = group_m * n_blocks;
    const int first_m  = pid / in_group * group_m;
    const int size_m   = m_blocks - first_m < group_m ? m_blocks - first_m : group_m;
    const int pid_in   = pid % in_group;
    mb                 = first_m + pid_in % size_m;
    nb                 = pid_in / size_m;
}

__host__ __device__ __forceinline__ int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// c [M, N] = a [M, K] @ b^T.
template <class Cfg> struct GroupedSchedule {
    const bf16 *a;
    bf16       *c;
    int         M, N, K, group_m;

    __host__ __device__ int tiles() const { return M / Cfg::kTileM * ceil_div(N, Cfg::kTileN); }

    __device__ __forceinline__ TileWork tile(int pid) const {
        int mb, nb;
        group_mn(pid, M / Cfg::kTileM, ceil_div(N, Cfg::kTileN), group_m, mb, nb);
        const int row = mb * Cfg::kTileM;
        TileWork  w{};
        w.a       = {a + (int64_t) row * K, K, M - row};
        w.n0      = nb * Cfg::kTileN;
        w.n_valid = N - w.n0;
        w.c       = c + (int64_t) row * N + w.n0;
        w.ldc     = N;
        w.row     = row;
        w.own     = true;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWork &) const {}
};

} // namespace primus_turbo::zero_gemm::gemm_tile
