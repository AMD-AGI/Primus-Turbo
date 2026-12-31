/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero GEMM tile (HIP; HipKittens CDNA5 rung 12 on gfx1250, CDNA4 bf16 GEMM on gfx950;
// csrc/kernels/zero/gemm): the plain GEMM and the weight-gradient GEMM. The collective GEMMs
// (csrc/kernels/zero/collective_gemm/zero_collective_gemm.h) launch the same tile with their own
// schedules and epilogues.
//
// bf16 in and out, fp32 accumulation, row-major, C = A @ B^T with B [N, K]. One workgroup per
// tile_m x tile_n tile. Shapes: M a multiple of tile_m, K of 8, N even.
#pragma once

#include <cstdint>
#include <vector>

#include <hip/hip_runtime.h>

namespace primus_turbo::zero_gemm {

struct GemmTile {
    int tile_m = 256, tile_n = 256, tile_k = 128, warps_m = 2, warps_n = 4;
    int group_m = 16; // m-blocks per GROUP_M super-tile of the launch order
};

// The compiled tile geometries (group_m is free).
std::vector<GemmTile> gemm_tiles();

// c [M, N] = a [M, K] @ b [N, K]^T.
void gemm(const void *a, const void *b, void *c, int M, int N, int K, const GemmTile &tile,
          hipStream_t stream);

// The most segments of a WgradArgs::segs.
constexpr int kMaxWgradSegs = 8;

// Weight gradient: dw [M, N] = a^T @ b with a [K, M] and b [K, N] (K the tokens), rows lda / ldb /
// ldd elements apart (multiples of 8), M and N multiples of 256, K of 64. K is cut into `split`
// slices, one workgroup per (256 x 256 tile, slice); with split > 1 the slices leave fp32 partials
// in `workspace` (split * tiles * 256 KiB) and count on `counters` (one per tile, zero before the
// first launch; the launch leaves them zero). gfx950 only.
struct WgradArgs {
    const void *a;
    const void *b;
    void       *dw;
    int64_t     lda, ldb, ldd;
    int         M, N, K, split;
    float      *workspace;
    uint64_t   *counters;
    // seg_cols > 0: a is M / seg_cols segments of [K, seg_cols] (rows lda apart), columns
    // [s * seg_cols, (s + 1) * seg_cols) at segs[s] (seg_cols a multiple of 256), e.g. the
    // exchanged operand of zero_a2a_gemm, one segment per source rank, in its own rows or a bank
    int         seg_cols            = 0;
    const void *segs[kMaxWgradSegs] = {};
};
void gemm_wgrad(const WgradArgs &args, hipStream_t stream);

} // namespace primus_turbo::zero_gemm
