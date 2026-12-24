/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// One hipBLASLt matmul: descriptors, algorithm heuristic, launch. The production backends
// (csrc/kernels/gemm/hipblaslt_gemm.cu) and the hipBLASLt Cells of kernels/gemm both call matmul(),
// so what a Cell validates is what production runs. Host code only: hipBLASLt owns the device
// kernels, and the caller owns the handle and the workspace.
#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>

namespace primus_turbo::hipblaslt {

// One operand, in hipBLASLt's column-major terms: a row-major [r, c] buffer is the [c, r] matrix.
struct Operand {
    const void        *data;
    hipDataType        type;
    int64_t            rows, cols, ld;
    hipblasOperation_t op;
    const void        *scale_inv = nullptr; // on the device, in the call's scale mode
};

// status is what the failing call returned, and what names it; what is nullptr when all succeeded.
// status is HIPBLAS_STATUS_SUCCESS with a what when hipBLASLt found no algorithm.
struct Result {
    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;
    const char     *what   = nullptr;

    bool ok() const { return what == nullptr; }
};

struct Descriptors {
    hipblasLtMatmulDesc_t       operation = nullptr;
    hipblasLtMatrixLayout_t     a = nullptr, b = nullptr, d = nullptr;
    hipblasLtMatmulPreference_t preference = nullptr;

    Descriptors()                               = default;
    Descriptors(const Descriptors &)            = delete;
    Descriptors &operator=(const Descriptors &) = delete;
    ~Descriptors() {
        if (d != nullptr)
            hipblasLtMatrixLayoutDestroy(d);
        if (b != nullptr)
            hipblasLtMatrixLayoutDestroy(b);
        if (a != nullptr)
            hipblasLtMatrixLayoutDestroy(a);
        if (operation != nullptr)
            hipblasLtMatmulDescDestroy(operation);
        if (preference != nullptr)
            hipblasLtMatmulPreferenceDestroy(preference);
    }
};

// out[rows x cols] = op(a) * op(b) + beta * out, accumulated in fp32. scale_mode
// HIPBLASLT_MATMUL_MATRIX_SCALE_END means the operands have no scales.
inline Result matmul(hipblasLtHandle_t handle, const Operand &a, const Operand &b, void *out,
                     hipDataType out_type, int64_t rows, int64_t cols, int64_t ld, float beta,
                     hipblasLtMatmulMatrixScale_t scale_mode, void *workspace,
                     int64_t workspace_size, hipStream_t stream) {
    Descriptors         desc;
    hipblasStatus_t     status   = HIPBLAS_STATUS_SUCCESS;
    hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_DEFAULT;
#define PRIMUS_TURBO_MATMUL_STEP(call, what)                                                       \
    if ((status = (call)) != HIPBLAS_STATUS_SUCCESS)                                               \
    return Result{status, what}
#define PRIMUS_TURBO_MATMUL_SET(attribute, value)                                                  \
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatmulDescSetAttribute(desc.operation,                       \
                                                             HIPBLASLT_MATMUL_DESC_##attribute,    \
                                                             &(value), sizeof(value)),             \
                             "matmul attribute " #attribute)
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatrixLayoutCreate(&desc.a, a.type, a.rows, a.cols, a.ld),
                             "layout of the first matrix");
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatrixLayoutCreate(&desc.b, b.type, b.rows, b.cols, b.ld),
                             "layout of the second matrix");
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatrixLayoutCreate(&desc.d, out_type, rows, cols, ld),
                             "layout of the output");
    PRIMUS_TURBO_MATMUL_STEP(
        hipblasLtMatmulDescCreate(&desc.operation, HIPBLAS_COMPUTE_32F, HIP_R_32F),
        "matmul descriptor");
    PRIMUS_TURBO_MATMUL_SET(TRANSA, a.op);
    PRIMUS_TURBO_MATMUL_SET(TRANSB, b.op);
    PRIMUS_TURBO_MATMUL_SET(EPILOGUE, epilogue);
    if (scale_mode != HIPBLASLT_MATMUL_MATRIX_SCALE_END) {
        PRIMUS_TURBO_MATMUL_SET(A_SCALE_MODE, scale_mode);
        PRIMUS_TURBO_MATMUL_SET(B_SCALE_MODE, scale_mode);
        PRIMUS_TURBO_MATMUL_SET(A_SCALE_POINTER, a.scale_inv);
        PRIMUS_TURBO_MATMUL_SET(B_SCALE_POINTER, b.scale_inv);
    }
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatmulPreferenceCreate(&desc.preference), "preference");
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatmulPreferenceSetAttribute(
                                 desc.preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                 &workspace_size, sizeof(workspace_size)),
                             "workspace limit");
    hipblasLtMatmulHeuristicResult_t algo;
    int                              found = 0;
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatmulAlgoGetHeuristic(handle, desc.operation, desc.a, desc.b,
                                                             desc.d, desc.d, desc.preference, 1,
                                                             &algo, &found),
                             "algorithm heuristic");
    if (found < 1) {
        return Result{status, "no valid algorithm found for this matmul"};
    }
    const float alpha = 1.0f;
    PRIMUS_TURBO_MATMUL_STEP(hipblasLtMatmul(handle, desc.operation, &alpha, a.data, desc.a, b.data,
                                             desc.b, &beta, out, desc.d, out, desc.d, &algo.algo,
                                             workspace, workspace_size, stream),
                             "hipblasLtMatmul");
#undef PRIMUS_TURBO_MATMUL_SET
#undef PRIMUS_TURBO_MATMUL_STEP
    return Result{};
}

} // namespace primus_turbo::hipblaslt
