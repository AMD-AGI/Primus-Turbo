/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#if defined(PRIMUS_TURBO_GFX1250) || defined(PRIMUS_TURBO_GFX950)

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <vector>

#include "gemm/zero_gemm.h"
#include "runtime/macros.h"

namespace primus_turbo::pytorch::zero_gemm {

// [tile_m, tile_n, tile_k, warps_m, warps_n, group_m] as a GemmTile.
inline primus_turbo::zero_gemm::GemmTile to_tile(const std::vector<int64_t> &t) {
    PRIMUS_TURBO_CHECK(t.size() == 6,
                       "tile is [tile_m, tile_n, tile_k, warps_m, warps_n, group_m], got ",
                       t.size(), " values");
    for (int64_t v : t)
        PRIMUS_TURBO_CHECK(v > 0 && v < (1 << 16), "bad tile value ", v);
    return {(int) t[0], (int) t[1], (int) t[2], (int) t[3], (int) t[4], (int) t[5]};
}

// The Zero GEMM tile on the current stream, bf16 in and out, b [N, K]. `tile` is
// [tile_m, tile_n, tile_k, warps_m, warps_n, group_m]; the first four or five must be one of
// gemm_tiles(); see gemm/zero_gemm.h.

// [tile_m, tile_n, tile_k, warps_m, warps_n] of each compiled tile, the default first.
std::vector<std::vector<int64_t>> gemm_tiles();

// c [M, N] = a [M, K] @ b^T.
void gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
          const std::vector<int64_t> &tile);

// dw [M, N] = a^T @ b, a [K, M], b [K, N] (bf16, unit column stride), on `split` K slices; split >
// 1 needs `workspace` (fp32, split * tiles * 65536) and `counters` (int64, one per 256 x 256 tile,
// zero). gfx950 only.
// `segments` (data pointers, each a matrix shaped and strided as a): a is their columns side by
// side.
void gemm_wgrad(const at::Tensor &a, const at::Tensor &b, const at::Tensor &dw, int64_t split,
                const std::optional<at::Tensor> &workspace,
                const std::optional<at::Tensor> &counters,
                const std::vector<int64_t>      &segments = {});

} // namespace primus_turbo::pytorch::zero_gemm

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
