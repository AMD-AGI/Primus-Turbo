/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MXFP8 GEMM through hipBLASLt, with the C signature of gemm/_harness/gemm_mxfp8.py
// (NATIVE_SIGNATURE). FP8 operands (E4M3 or E5M2 each) with E8M0 scales per row and block of
// 32 along k, a bf16 or fp16 output, NT; the scales are applied by hipBLASLt. Host code
// only: hipBLASLt owns the device kernels.
//
// State, for the life of the process: one hipBLASLt handle per device, and one workspace of
// WORKSPACE_BYTES per (device, stream). Calls on one stream run in order, so they can share a
// workspace; calls on different streams never do.

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr int64_t MAX_DIM         = 16384;
constexpr int64_t WORKSPACE_BYTES = 67108864; // 64 MiB, what production gives hipBLASLt on gfx950

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what, int code = 0) {
    if (error != nullptr && error_size > 0) {
        if (code != 0) {
            std::snprintf(error, static_cast<size_t>(error_size), "%s (code %d)", what, code);
        } else {
            std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
        }
    }
    return status;
}

std::mutex                                    g_mutex;
std::map<int, hipblasLtHandle_t>              g_handles;    // device -> handle
std::map<std::pair<int, hipStream_t>, void *> g_workspaces; // (device, stream) -> workspace

// The handle of the current device and the workspace of (device, stream), created on first use.
bool state(hipStream_t stream, hipblasLtHandle_t *handle, void **workspace) {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto                        h = g_handles.find(device);
    if (h == g_handles.end()) {
        hipblasLtHandle_t created = nullptr;
        if (hipblasLtCreate(&created) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        h = g_handles.emplace(device, created).first;
    }
    auto w = g_workspaces.find({device, stream});
    if (w == g_workspaces.end()) {
        void *memory = nullptr;
        if (hipMalloc(&memory, WORKSPACE_BYTES) != hipSuccess) {
            return false;
        }
        w = g_workspaces.emplace(std::make_pair(device, stream), memory).first;
    }
    *handle    = h->second;
    *workspace = w->second;
    return true;
}

struct Descriptors {
    hipblasLtMatmulDesc_t       operation = nullptr;
    hipblasLtMatrixLayout_t     a = nullptr, b = nullptr, d = nullptr;
    hipblasLtMatmulPreference_t preference = nullptr;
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

struct Matrix {
    const void        *data;
    const void        *scale_inv; // E8M0, one per row and block of 32, on the device
    int64_t            rows, cols, ld;
    hipblasOperation_t op;
};

// D[rows_d x cols_d] = op(x) * op(y) in hipBLASLt's column-major terms, fp32 accumulation.
int32_t matmul(const Matrix &x, const Matrix &y, void *out, int64_t rows_d, int64_t cols_d,
               hipDataType type_x, hipDataType type_y, hipDataType type_d, void *stream_,
               char *error, int64_t error_size) {
    hipStream_t       stream    = static_cast<hipStream_t>(stream_);
    hipblasLtHandle_t handle    = nullptr;
    void             *workspace = nullptr;
    if (!state(stream, &handle, &workspace)) {
        return fail(RUNTIME, error, error_size,
                    "cannot create the hipBLASLt handle or its workspace");
    }
    Descriptors         desc;
    hipblasStatus_t     status   = HIPBLAS_STATUS_SUCCESS;
    hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_DEFAULT;
    hipblasOperation_t  op_x = x.op, op_y = y.op;
#define CELL_CHECK(call, what)                                                                     \
    if ((status = (call)) != HIPBLAS_STATUS_SUCCESS) {                                             \
        return fail(RUNTIME, error, error_size, what, static_cast<int>(status));                   \
    }
    CELL_CHECK(hipblasLtMatrixLayoutCreate(&desc.a, type_x, x.rows, x.cols, x.ld),
               "layout of the first matrix");
    CELL_CHECK(hipblasLtMatrixLayoutCreate(&desc.b, type_y, y.rows, y.cols, y.ld),
               "layout of the second matrix");
    CELL_CHECK(hipblasLtMatrixLayoutCreate(&desc.d, type_d, rows_d, cols_d, rows_d),
               "layout of the output");
    CELL_CHECK(hipblasLtMatmulDescCreate(&desc.operation, HIPBLAS_COMPUTE_32F, HIP_R_32F),
               "matmul descriptor");
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation, HIPBLASLT_MATMUL_DESC_TRANSA, &op_x,
                                               sizeof(op_x)),
               "transA");
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation, HIPBLASLT_MATMUL_DESC_TRANSB, &op_y,
                                               sizeof(op_y)),
               "transB");
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation, HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                               &epilogue, sizeof(epilogue)),
               "epilogue");
    hipblasLtMatmulMatrixScale_t scale_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                               &scale_mode, sizeof(scale_mode)),
               "scale mode of the first matrix");
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                               &scale_mode, sizeof(scale_mode)),
               "scale mode of the second matrix");
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation,
                                               HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &x.scale_inv,
                                               sizeof(x.scale_inv)),
               "scale of the first matrix");
    CELL_CHECK(hipblasLtMatmulDescSetAttribute(desc.operation,
                                               HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &y.scale_inv,
                                               sizeof(y.scale_inv)),
               "scale of the second matrix");
    CELL_CHECK(hipblasLtMatmulPreferenceCreate(&desc.preference), "preference");
    const int64_t workspace_size = WORKSPACE_BYTES;
    CELL_CHECK(hipblasLtMatmulPreferenceSetAttribute(desc.preference,
                                                     HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &workspace_size, sizeof(workspace_size)),
               "workspace limit");
    hipblasLtMatmulHeuristicResult_t algo;
    int                              found = 0;
    CELL_CHECK(hipblasLtMatmulAlgoGetHeuristic(handle, desc.operation, desc.a, desc.b, desc.d,
                                               desc.d, desc.preference, 1, &algo, &found),
               "algorithm heuristic");
    if (found < 1) {
        return fail(RUNTIME, error, error_size, "hipBLASLt has no algorithm for this matmul");
    }
    const float alpha = 1.0f, beta = 0.0f;
    CELL_CHECK(hipblasLtMatmul(handle, desc.operation, &alpha, x.data, desc.a, y.data, desc.b,
                               &beta, out, desc.d, out, desc.d, &algo.algo, workspace,
                               WORKSPACE_BYTES, stream),
               "hipblasLtMatmul");
#undef CELL_CHECK
    return OK;
}

} // namespace

// NT: a [m, k], b [n, k], out = a @ b^T. A row-major [r, c] buffer is a column-major [c, r]
// matrix, so the product is computed as out^T = b @ a^T: the second operand goes first, as
// production's hipBLASLt binding does.
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale,
                            const void *b_scale, int64_t m, int64_t n, int64_t k, int32_t a_format,
                            int32_t b_format, int32_t out_precision, void *stream, char *error,
                            int64_t error_size) {
    if (a == nullptr || b == nullptr || out == nullptr || a_scale == nullptr ||
        b_scale == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "a, b, out and the two scales are device buffers");
    }
    if ((a_format | b_format | out_precision) & ~1) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "a format is 0 (E4M3) or 1 (E5M2), the output 0 (bf16) or 1 (fp16)");
    }
    if (m < 16 || n < 16 || k < 128 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are in [16, 16384] and k in [128, 16384]");
    }
    if (m % 16 != 0 || n % 16 != 0 || k % 128 != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are multiples of 16 and k a multiple of 128");
    }
    const hipDataType fp8[] = {HIP_R_8F_E4M3, HIP_R_8F_E5M2}, fp16[] = {HIP_R_16BF, HIP_R_16F};
    return matmul({b, b_scale, k, n, k, HIPBLAS_OP_T}, {a, a_scale, k, m, k, HIPBLAS_OP_N}, out, n,
                  m, fp8[b_format], fp8[a_format], fp16[out_precision], stream, error, error_size);
}
