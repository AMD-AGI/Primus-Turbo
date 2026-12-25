/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Dense GEMM through hipBLASLt, with the C signature that src/bind.py binds to the entry of
// gemm/_harness/gemm.py: one exported function per operand layout.
// The matmul itself, and the handle and workspace it runs with, are the component
// hip/hipblaslt_matmul, whose matmul() production's hipBLASLt backend calls too. Host code only:
// hipBLASLt owns the device kernels.

#include <cstdint>

#include "standalone.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace primus_turbo::hipblaslt;

constexpr int64_t MAX_DIM = 16384;

// 0 (bf16), 1 (fp16) or 2 (fp32), of the operands and of the output.
constexpr hipDataType TYPES[] = {HIP_R_16BF, HIP_R_16F, HIP_R_32F};

int32_t checked(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k,
                int32_t precision, const Error &error) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return error(BAD_ARGUMENT, "a, b and out are device buffers");
    }
    if (m < 1 || n < 1 || k < 1 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return error(OUT_OF_CONTRACT, "m, n and k are in [1, 16384]");
    }
    if (precision < 0 || precision > 2) {
        return error(BAD_ARGUMENT, "precision is 0 (bf16), 1 (fp16) or 2 (fp32)");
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
    if (int32_t s = checked(a, b, out, m, n, k, precision, {error, error_size}))
        return s;
    const hipDataType type = TYPES[precision];
    return run({b, type, k, n, k, HIPBLAS_OP_T}, {a, type, k, m, k, HIPBLAS_OP_N}, out, type, n, m,
               HIPBLASLT_MATMUL_MATRIX_SCALE_END, stream, {error, error_size});
}

// NN: a [m, k], b [k, n], out = a @ b.
CELL_EXPORT int32_t gemm_nn(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int32_t precision, void *stream, char *error,
                            int64_t error_size) {
    if (int32_t s = checked(a, b, out, m, n, k, precision, {error, error_size}))
        return s;
    const hipDataType type = TYPES[precision];
    return run({b, type, n, k, n, HIPBLAS_OP_N}, {a, type, k, m, k, HIPBLAS_OP_N}, out, type, n, m,
               HIPBLASLT_MATMUL_MATRIX_SCALE_END, stream, {error, error_size});
}

// TN: a [k, m], b [k, n], out = a^T @ b.
CELL_EXPORT int32_t gemm_tn(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int32_t precision, void *stream, char *error,
                            int64_t error_size) {
    if (int32_t s = checked(a, b, out, m, n, k, precision, {error, error_size}))
        return s;
    const hipDataType type = TYPES[precision];
    return run({b, type, n, k, n, HIPBLAS_OP_N}, {a, type, m, k, m, HIPBLAS_OP_T}, out, type, n, m,
               HIPBLASLT_MATMUL_MATRIX_SCALE_END, stream, {error, error_size});
}
