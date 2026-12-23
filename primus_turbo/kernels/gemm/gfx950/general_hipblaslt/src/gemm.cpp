/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Dense GEMM through hipBLASLt, with the C signature of primus_turbo/ops/gemm.py
// (NATIVE_SIGNATURE): one exported function per operand layout. Host code only: hipBLASLt owns the
// device kernels.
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
    int64_t            rows, cols, ld;
    hipblasOperation_t op;
};

// D[rows_d x cols_d] = op(x) * op(y) in hipBLASLt's column-major terms, fp32 accumulation.
int32_t matmul(const Matrix &x, const Matrix &y, void *out, int64_t rows_d, int64_t cols_d,
               int32_t precision, void *stream_, char *error, int64_t error_size) {
    if (precision < 0 || precision > 2) {
        return fail(BAD_ARGUMENT, error, error_size, "precision is 0 (bf16), 1 (fp16) or 2 (fp32)");
    }
    const hipDataType type   = precision == 0 ? HIP_R_16BF : precision == 1 ? HIP_R_16F : HIP_R_32F;
    hipStream_t       stream = static_cast<hipStream_t>(stream_);
    hipblasLtHandle_t handle = nullptr;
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
    CELL_CHECK(hipblasLtMatrixLayoutCreate(&desc.a, type, x.rows, x.cols, x.ld),
               "layout of the first matrix");
    CELL_CHECK(hipblasLtMatrixLayoutCreate(&desc.b, type, y.rows, y.cols, y.ld),
               "layout of the second matrix");
    CELL_CHECK(hipblasLtMatrixLayoutCreate(&desc.d, type, rows_d, cols_d, rows_d),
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

int32_t checked(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k,
                char *error, int64_t error_size) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size, "a, b and out are device buffers");
    }
    if (m < 1 || n < 1 || k < 1 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return fail(OUT_OF_CONTRACT, error, error_size, "m, n and k are in [1, 16384]");
    }
    return OK;
}

} // namespace

// A row-major [r, c] buffer is a column-major [c, r] matrix, so out[m, n] = a @ b is computed as
// out^T = b^T @ a^T: the second operand goes first, as production's hipBLASLt binding does.

// NT: a [m, k], b [n, k], out = a @ b^T.
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int32_t precision, void *stream, char *error,
                            int64_t error_size) {
    if (int32_t s = checked(a, b, out, m, n, k, error, error_size))
        return s;
    return matmul({b, k, n, k, HIPBLAS_OP_T}, {a, k, m, k, HIPBLAS_OP_N}, out, n, m, precision,
                  stream, error, error_size);
}

// NN: a [m, k], b [k, n], out = a @ b.
CELL_EXPORT int32_t gemm_nn(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int32_t precision, void *stream, char *error,
                            int64_t error_size) {
    if (int32_t s = checked(a, b, out, m, n, k, error, error_size))
        return s;
    return matmul({b, n, k, n, HIPBLAS_OP_N}, {a, k, m, k, HIPBLAS_OP_N}, out, n, m, precision,
                  stream, error, error_size);
}

// TN: a [k, m], b [k, n], out = a^T @ b.
CELL_EXPORT int32_t gemm_tn(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int32_t precision, void *stream, char *error,
                            int64_t error_size) {
    if (int32_t s = checked(a, b, out, m, n, k, error, error_size))
        return s;
    return matmul({b, n, k, n, HIPBLAS_OP_N}, {a, m, k, m, HIPBLAS_OP_T}, out, n, m, precision,
                  stream, error, error_size);
}
