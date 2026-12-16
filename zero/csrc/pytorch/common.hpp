/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The tensor checks the Zero* bindings share.
#pragma once

#if defined(PRIMUS_TURBO_GFX1250) || defined(PRIMUS_TURBO_GFX950)

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>

#include "collective/zero_collective.h"
#include "runtime/macros.h"

namespace primus_turbo::pytorch::zero {

// On the current device: the launch goes to its current stream.
inline void check_matrix(const at::Tensor &t, const char *name, int64_t rows, int64_t cols) {
    PRIMUS_TURBO_CHECK(t.is_cuda() && t.get_device() == at::cuda::current_device() &&
                           t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous(),
                       name, ": contiguous bf16 matrix on the current device expected");
    PRIMUS_TURBO_CHECK(t.size(0) == rows && t.size(1) == cols, name, " is [", t.size(0), ", ",
                       t.size(1), "], expected [", rows, ", ", cols, "]");
    PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
                       ": not 16-byte aligned");
}

// [M, K] of a, [N, K] of b, each below 2^31.
inline void check_operands(const at::Tensor &a, const at::Tensor &b, int64_t &rows, int64_t &N,
                           int64_t &K) {
    PRIMUS_TURBO_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices");
    rows = a.size(0);
    K    = a.size(1);
    N    = b.size(0);
    check_matrix(a, "a", rows, K);
    check_matrix(b, "b", N, K);
    PRIMUS_TURBO_CHECK(rows < (1ll << 31) && N < (1ll << 31) && K < (1ll << 31), "a [", rows, ", ",
                       K, "], b [", N, ", ", K, "]: dimensions must be below 2^31");
}

template <class T> inline const T *addr(int64_t p) {
    return reinterpret_cast<const T *>(p);
}

// The device epoch arguments (word 0: none) of a post, reduce or collective GEMM.
inline primus_turbo::zero_collective::DeviceEpoch device_epoch(int64_t word, int64_t bank_bytes,
                                                               int64_t floor) {
    PRIMUS_TURBO_CHECK(bank_bytes >= 0 && floor >= 0 &&
                           (word != 0 || (bank_bytes == 0 && floor == 0)),
                       "bad device epoch");
    return {addr<uint64_t>(word), (uint64_t) bank_bytes, (uint64_t) floor};
}

} // namespace primus_turbo::pytorch::zero

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
