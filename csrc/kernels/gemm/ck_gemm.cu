/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "ck_gemm.h"
#include "primus_turbo/gemm.h"

namespace primus_turbo {

template <typename ADataType, typename BDataType, typename CDataType, typename AccDataType,
          ck_tile::QuantType QuantMode>
void ck_gemm_fp8_impl(const CKGemmFP8Params<ADataType, BDataType, CDataType, AccDataType> &params) {
    ck_gemm_fp8_run<ADataType, BDataType, CDataType, AccDataType, QuantMode>(params);
}

// fp8 * fp8 -> fp16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t, float> &params);
// bf8 * bf8 -> fp16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t, float> &params);
// fp8 * fp8 -> bf16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float> &params);
// bf8 * bf8 -> bf16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float> &params);

// fp8 * fp8 -> fp16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t, float> &params);
// bf8 * bf8 -> fp16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t, float> &params);
// fp8 * fp8 -> bf16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float> &params);
// bf8 * bf8 -> bf16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float> &params);

// fp8 * fp8 -> fp16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t, float> &params);
// bf8 * bf8 -> fp16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t, float> &params);
// fp8 * fp8 -> bf16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float> &params);
// bf8 * bf8 -> bf16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float> &params);

// fp8 * bf8 -> fp16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t, float> &params);
// fp8 * bf8 -> bf16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float> &params);
// fp8 * bf8 -> fp16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t, float> &params);
// fp8 * bf8 -> bf16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float> &params);
// fp8 * bf8 -> fp16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t, float> &params);
// fp8 * bf8 -> bf16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t, float> &params);

// bf8 * fp8 -> fp16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t, float> &params);
// bf8 * fp8 -> bf16 - RowColQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::RowColQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float> &params);
// bf8 * fp8 -> fp16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t, float> &params);
// bf8 * fp8 -> bf16 - TensorQuant
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::TensorQuant>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float> &params);
// bf8 * fp8 -> fp16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t, float> &params);
// bf8 * fp8 -> bf16 - ABQuantGrouped
template void ck_gemm_fp8_impl<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                               ck_tile::QuantType::ABQuantGrouped>(
    const CKGemmFP8Params<ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float> &params);

} // namespace primus_turbo
