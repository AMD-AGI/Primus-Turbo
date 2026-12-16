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

#include "collective_gemm/zero_collective_gemm.h"

namespace primus_turbo::pytorch::zero_collective_gemm {

// The Zero* collective GEMMs on the current stream, bf16 in and out, b [N, K]. `tile` as
// zero_gemm.hpp. bank, flags and counters are device addresses in the caller's symmetric heap
// (0: none); see collective_gemm/zero_collective_gemm.h for what each op reads and writes.
// epoch_word, bank_bytes, epoch_floor: the device epoch (gfx1250; 0: none, the epoch as given),
// with bank (and gemm_a2a's stage) in bank 0.

// out [R * M, N] = all_gather(a [M, K]) @ b^T, the peers' rows from `bank`.
void ag_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
             int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             bool seg_swizzle, const std::vector<int64_t> &tile, int64_t epoch_word = 0,
             int64_t bank_bytes = 0, int64_t epoch_floor = 0);

// out [M, N] = this rank's rows of reduce_scatter(a [R * M, K] @ b^T); the peers' rows go to
// `stage` [(R - 1) * M, N] (unused when R == 1), their partials of these rows come from `bank`.
void gemm_rs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
             const std::optional<at::Tensor> &stage, int64_t bank, int64_t flags, int64_t counters,
             int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             const std::vector<int64_t> &tile, int64_t first_tile = 0, int64_t num_tiles = 0,
             int64_t epoch_word = 0, int64_t bank_bytes = 0, int64_t epoch_floor = 0);

// out [M, N] = a2a(a [R * M, K]) @ b [N, R * K]^T, the peers' columns from `bank`.
void a2a_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
              int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
              bool stagger, const std::vector<int64_t> &tile, int64_t epoch_word = 0,
              int64_t bank_bytes = 0, int64_t epoch_floor = 0);

// a [M, K] @ b [R * N, K]^T: the own columns into out [R * M, N] at row rank * M, the peers' into
// `stage` [(R - 1) * M, N] (unused when R == 1).
void gemm_a2a(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
              const std::optional<at::Tensor> &stage, int64_t counters, int64_t num_ranks,
              int64_t rank, int64_t chunks, const std::vector<int64_t> &tile,
              int64_t epoch_word = 0, int64_t bank_bytes = 0, int64_t epoch_floor = 0);

} // namespace primus_turbo::pytorch::zero_collective_gemm

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
