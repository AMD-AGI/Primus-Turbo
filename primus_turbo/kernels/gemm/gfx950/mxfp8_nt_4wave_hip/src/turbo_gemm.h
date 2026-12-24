/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

// What the PyTorch binding calls: the launch of this Cell's kernel (turbo_gemm.cu).

#include "dtype.h"
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace primus_turbo {

size_t turbo_gemm_mxfp8_workspace_size(int32_t m, int32_t n, int32_t k);

template <typename AType, typename BType, typename CType>
void turbo_gemm_mxfp8_impl(const AType *a_ptr, const BType *b_ptr,
                           const dtype::float8_e8m0 *a_scale_ptr,
                           const dtype::float8_e8m0 *b_scale_ptr, CType *c_ptr, int32_t m,
                           int32_t n, int32_t k, void *workspace, size_t workspace_size,
                           hipStream_t stream);

} // namespace primus_turbo
