/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// One FP8 GEMM on the Composable Kernel (ck_tile) quantized GEMM: select the instance for the
// shape, fill its arguments, launch it. The production backend (ck_gemm_fp8.cu, beside this file) and
// the CK Cells of kernels/gemm both call ck_gemm_fp8_run, so what a Cell validates is what
// production runs.
#pragma once

#include <memory>

#include "ck_gemm_kernel_instance_factory.h"
#include "ck_gemm_params.h"
#include "macros.h"

namespace primus_turbo {

template <typename ADataType, typename BDataType, typename CDataType, typename AccDataType,
          ck_tile::QuantType QuantMode>
void ck_gemm_fp8_run(const CKGemmFP8Params<ADataType, BDataType, CDataType, AccDataType> &params) {
    // Strides and extents of the scales. ABQuantGrouped has one scale per 128 x 128 block: A's are
    // [m, k / 128] row-major, B's [k / 128, n / 128] column-major. The other modes ignore them.
    ck_tile::index_t scale_k = 1;
    if constexpr (QuantMode == ck_tile::QuantType::ABQuantGrouped) {
        scale_k = (params.k + 127) / 128;
    }

    ck_tile::QuantGemmKernelArgs args;
    args.a_ptr     = params.a_ptr;
    args.b_ptr     = params.b_ptr;
    args.c_ptr     = params.c_ptr;
    args.aq_ptr    = params.aq_ptr;
    args.bq_ptr    = params.bq_ptr;
    args.M         = params.m;
    args.N         = params.n;
    args.K         = params.k;
    args.QK_A      = scale_k;
    args.QK_B      = scale_k;
    args.stride_A  = params.transA ? params.m : params.k;
    args.stride_B  = params.transB ? params.k : params.n;
    args.stride_C  = params.n;
    args.stride_AQ = scale_k;
    args.stride_BQ = scale_k;
    args.k_batch   = 1; // no split-k

    std::unique_ptr<CKGemmRunnerInterFace> runner;
    if (!params.transA && !params.transB) { // NN
        runner = get_ck_gemm_instance<ADataType, BDataType, CDataType, AccDataType, RowMajor,
                                      RowMajor, RowMajor, QuantMode>(params.m, params.n, params.k);
    } else if (!params.transA && params.transB) { // NT
        runner = get_ck_gemm_instance<ADataType, BDataType, CDataType, AccDataType, RowMajor,
                                      ColMajor, RowMajor, QuantMode>(params.m, params.n, params.k);
    } else if (params.transA && !params.transB) { // TN
        runner = get_ck_gemm_instance<ADataType, BDataType, CDataType, AccDataType, ColMajor,
                                      RowMajor, RowMajor, QuantMode>(params.m, params.n, params.k);
    } else {
        PRIMUS_TURBO_CHECK(false, "CK Gemm only support NN, TN and NT");
    }
    runner->run(ck_tile::stream_config{params.stream}, args);
}

} // namespace primus_turbo
