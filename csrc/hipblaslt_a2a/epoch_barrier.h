/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace primus_turbo::hipblaslt_a2a {

// HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD of GEMM_A2A revision 3.
constexpr int kMaxWorld = 8;
// Bytes of one rank's barrier slot region (one uint64_t per rank).
constexpr size_t kBarrierSlotBytes = kMaxWorld * sizeof(uint64_t);

void launch_epoch_barrier(const std::vector<uintptr_t> &slot_ptrs, int rank, int world,
                          uint64_t epoch, hipStream_t stream);

} // namespace primus_turbo::hipblaslt_a2a
