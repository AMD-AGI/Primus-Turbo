/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// FP8 GEMM with one scale per tensor through hipBLASLt, with the C signature that src/bind.py binds
// to the entry of gemm/_harness/gemm_fp8_tensorwise.py: one exported function per operand layout.
// FP8 E4M3 operands, a bfloat16 output, the two scales applied by hipBLASLt. The matmul itself, and
// the handle and workspace it runs with, are the component hip/hipblaslt_matmul, whose matmul()
// production's hipBLASLt backend calls too. Host code only: hipBLASLt owns the device kernels.

#include <cstdint>

#include "standalone.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace primus_turbo::hipblaslt;

constexpr int64_t MAX_DIM = 16384;

int32_t checked(const void *a, const void *b, void *out, const void *a_scale_inv,
                const void *b_scale_inv, int64_t m, int64_t n, int64_t k, const Error &error) {
    if (a == nullptr || b == nullptr || out == nullptr || a_scale_inv == nullptr ||
        b_scale_inv == nullptr) {
        return error(BAD_ARGUMENT, "a, b, out and the two scales are device buffers");
    }
    if (m < 1 || n < 1 || k < 1 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return error(OUT_OF_CONTRACT, "m, n and k are in [1, 16384]");
    }
    return OK;
}

} // namespace

// A row-major [r, c] buffer is a column-major [c, r] matrix, so out[m, n] = a @ b is computed as
// out^T = b^T @ a^T: the second operand goes first, as production's hipBLASLt binding does.

#define CELL_ENTRY(name, X, Y)                                                                     \
    CELL_EXPORT int32_t name(const void *a, const void *b, void *out, const void *a_scale_inv,     \
                             const void *b_scale_inv, int64_t m, int64_t n, int64_t k,             \
                             void *stream, char *error, int64_t error_size) {                      \
        if (int32_t s =                                                                            \
                checked(a, b, out, a_scale_inv, b_scale_inv, m, n, k, {error, error_size}))        \
            return s;                                                                              \
        return run(X, Y, out, HIP_R_16BF, n, m, HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F, stream,  \
                   {error, error_size});                                                           \
    }

// NT: a [m, k], b [n, k], out = a @ b^T.
CELL_ENTRY(gemm_nt, (Operand{b, HIP_R_8F_E4M3, k, n, k, HIPBLAS_OP_T, b_scale_inv}),
           (Operand{a, HIP_R_8F_E4M3, k, m, k, HIPBLAS_OP_N, a_scale_inv}))
// NN: a [m, k], b [k, n], out = a @ b.
CELL_ENTRY(gemm_nn, (Operand{b, HIP_R_8F_E4M3, n, k, n, HIPBLAS_OP_N, b_scale_inv}),
           (Operand{a, HIP_R_8F_E4M3, k, m, k, HIPBLAS_OP_N, a_scale_inv}))
// TN: a [k, m], b [k, n], out = a^T @ b.
CELL_ENTRY(gemm_tn, (Operand{b, HIP_R_8F_E4M3, n, k, n, HIPBLAS_OP_N, b_scale_inv}),
           (Operand{a, HIP_R_8F_E4M3, m, k, m, HIPBLAS_OP_T, a_scale_inv}))
