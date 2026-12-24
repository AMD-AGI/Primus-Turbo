/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The arguments of one CK FP8 GEMM; apart from ck_gemm.h so that host bindings need no ck_tile
// kernel.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace primus_turbo {

template <typename AType, typename BType, typename CType, typename ACCType = float>
struct CKGemmFP8Params {
    const AType   *a_ptr  = nullptr;
    const BType   *b_ptr  = nullptr;
    CType         *c_ptr  = nullptr;
    const ACCType *aq_ptr = nullptr;
    const ACCType *bq_ptr = nullptr;

    bool transA = false;
    bool transB = false;

    int32_t m = 0;
    int32_t n = 0;
    int32_t k = 0;

    hipStream_t stream = nullptr;
};

} // namespace primus_turbo
