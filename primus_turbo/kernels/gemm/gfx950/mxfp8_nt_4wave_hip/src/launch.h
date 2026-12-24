/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

#include "dtype.h"
#include "turbo_gemm_mxfp8_kernel.h"

// The launch of this Cell. Two libraries compile it: the Cell's own (gemm.cu) and the extension of
// the package (turbo_gemm.cu, beside this file), which production's TURBO backend calls.

namespace primus_turbo {
namespace turbo {

constexpr int32_t MXFP8_SCALE_BLOCK = 32; // elements along k that share a scale

// The bytes of the two preshuffled scale arrays of one call.
inline size_t mxfp8_nt_workspace_bytes(int32_t m, int32_t n, int32_t k) {
    const int32_t scale_cols = (k + MXFP8_SCALE_BLOCK - 1) / MXFP8_SCALE_BLOCK;
    return (static_cast<size_t>(m) + static_cast<size_t>(n)) * scale_cols * sizeof(uint32_t);
}

// c [m, n] = a [m, k] @ b [n, k]^T with E8M0 scales [rows, k / 32]; m and n are multiples of 16, k
// of 128 and at least 384. `workspace` holds mxfp8_nt_workspace_bytes and is free again once the
// work enqueued here has run.
template <typename AType, typename BType, typename CType>
void launch_mxfp8_nt(const AType *a, const BType *b, const dtype::float8_e8m0 *a_scale,
                     const dtype::float8_e8m0 *b_scale, CType *c, int32_t m, int32_t n, int32_t k,
                     void *workspace, hipStream_t stream) {
    const int32_t scale_cols      = (k + MXFP8_SCALE_BLOCK - 1) / MXFP8_SCALE_BLOCK;
    auto         *a_scale_preshuf = reinterpret_cast<uint32_t *>(workspace);
    auto         *b_scale_preshuf = a_scale_preshuf + static_cast<size_t>(m) * scale_cols;

    // E8M0 raw bytes -> uint32_t (zero-extend) + preshuffle
    preshuffle_scale_16x4_kernel<uint8_t, uint32_t><<<m / 16, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(a_scale), a_scale_preshuf, m, scale_cols);
    preshuffle_scale_16x4_kernel<uint8_t, uint32_t><<<n / 16, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(b_scale), b_scale_preshuf, n, scale_cols);

    constexpr int BLOCK_M = 256, BLOCK_N = 256;
    dim3          grid((m + BLOCK_M - 1) / BLOCK_M, (n + BLOCK_N - 1) / BLOCK_N);
    dim3          block(256);
    turbo_gemm_mxfp8_256x256x128_16x16x128_4wave_kernel<AType, BType, CType>
        <<<grid, block, 0, stream>>>(a, b, a_scale_preshuf, b_scale_preshuf, c, m, n, k);
}

} // namespace turbo
} // namespace primus_turbo
