/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

// The entry of the CK FP8 GEMM that is compiled into the kernels library (ck_gemm_fp8.cu holds the
// instantiations). Without BUILD_CK_BACKEND this header declares nothing.

#ifdef BUILD_CK_BACKEND
#include "ck_gemm_params.h"
#include "ck_tile/ops/gemm_quant/pipeline/tile_gemm_quant_traits.hpp"

namespace primus_turbo {

template <typename ADataType, typename BDataType, typename CDataType, typename AccDataType,
          ck_tile::QuantType QuantMode>
void ck_gemm_fp8_impl(const CKGemmFP8Params<ADataType, BDataType, CDataType, AccDataType> &params);

} // namespace primus_turbo
#endif // BUILD_CK_BACKEND
