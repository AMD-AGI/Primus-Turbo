/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include "ffi.h"
#include "primus_turbo/common.h"
#include <string>
#include <tuple>
#include <vector>
#include <xla/ffi/api/ffi.h>

namespace ffi = xla::ffi;

namespace primus_turbo::jax {

//==================================================================
//  RMSNorm
//==================================================================
XLA_FFI_DECLARE_HANDLER_SYMBOL(RMSNormFwdHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(RMSNormBwdHandler);

//==================================================================
//  Grouped GEMM
//==================================================================
XLA_FFI_DECLARE_HANDLER_SYMBOL(CKGroupedGemmHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CKGroupedGemmVariableKHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ComputeGroupOffsHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(HipblasltGroupedGemmHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(HipblasltGroupedGemmFp8Handler);
int64_t GetHipblasltGroupedGemmWorkspaceSize(int64_t group_num);
std::tuple<int, double, std::string>
     TuneHipblasltGroupedGemm(int64_t G, int64_t M, int64_t a_cols, int64_t b_d1, int64_t b_d2,
                              int64_t c_rows, bool transA, bool transB, int dtype, int max_candidates);
void RegisterHipblasltGroupedGemmAlgo(int64_t G, int64_t a_cols, int64_t b_d1, int64_t b_d2,
                                      int64_t c_rows, bool transA, bool transB, int dtype,
                                      int algo_index);

XLA_FFI_DECLARE_HANDLER_SYMBOL(CKGroupedGemmFP8Handler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CKGroupedGemmFP8VariableKHandler);

int64_t GetCKGroupedGemmWorkspaceSize(int32_t group_num);
int64_t GetCKGroupedGemmFP8WorkspaceSize(int32_t group_num);
int64_t GetCKGroupedGemmFP8VariableKWorkspaceSize(int32_t group_num);

//==================================================================
//  Quantization
//==================================================================
XLA_FFI_DECLARE_HANDLER_SYMBOL(QuantizeFP8TensorwiseHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(DequantizeFP8TensorwiseHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(QuantizeFP8RowwiseHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(QuantizeFP8TensorwiseRowsHandler);

int64_t GetQuantizeFP8TensorwiseWorkspaceSize(int64_t n);
int64_t GetQuantizeFP8RowwiseWorkspaceSize(const std::vector<int64_t> &shape, int64_t axis);
int64_t GetQuantizeFP8TensorwiseRowsWorkspaceSize();

//==================================================================
//  DeepEP
//==================================================================
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEDispatchHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoECachedDispatchHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoECombineHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEDispatchPerProcessHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoECachedDispatchPerProcessHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoECombinePerProcessHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEInternodeDispatchPerProcessHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEInternodeCachedDispatchPerProcessHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEInternodeCombinePerProcessHandler);

//==================================================================
//  MoE permute / unpermute
//==================================================================
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEPermutePreprocessHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEPermuteHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(MoEUnpermuteHandler);

//==================================================================
//  Rows past a device-side count
//==================================================================
XLA_FFI_DECLARE_HANDLER_SYMBOL(ZeroRowsFromHandler);

} // namespace primus_turbo::jax
