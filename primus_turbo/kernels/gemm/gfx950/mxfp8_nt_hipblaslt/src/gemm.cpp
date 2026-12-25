/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MXFP8 GEMM through hipBLASLt, with the C signature that src/bind.py binds to the entry of
// gemm/_harness/gemm_mxfp8.py. FP8 operands (E4M3 or E5M2 each) with E8M0 scales per row and block
// of 32 along k, a bf16 or fp16 output, NT; the scales are applied by hipBLASLt. The matmul itself,
// and the handle and workspace it runs with, are the component hip/hipblaslt_matmul, whose matmul()
// production's hipBLASLt backend calls too. Host code only: hipBLASLt owns the device kernels.

#include <cstdint>

#include "standalone.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace primus_turbo::hipblaslt;

constexpr int64_t MAX_DIM = 16384;

} // namespace

// NT: a [m, k], b [n, k], out = a @ b^T. A row-major [r, c] buffer is a column-major [c, r]
// matrix, so the product is computed as out^T = b @ a^T: the second operand goes first, as
// production's hipBLASLt binding does.
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale,
                            const void *b_scale, int64_t m, int64_t n, int64_t k, int32_t a_format,
                            int32_t b_format, int32_t out_precision, void *stream, char *text,
                            int64_t text_size) {
    const Error error{text, text_size};
    if (a == nullptr || b == nullptr || out == nullptr || a_scale == nullptr ||
        b_scale == nullptr) {
        return error(BAD_ARGUMENT, "a, b, out and the two scales are device buffers");
    }
    if ((a_format | b_format | out_precision) & ~1) {
        return error(BAD_ARGUMENT,
                     "a format is 0 (E4M3) or 1 (E5M2), the output 0 (bf16) or 1 (fp16)");
    }
    if (m < 16 || n < 16 || k < 128 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return error(OUT_OF_CONTRACT, "m and n are in [16, 16384] and k in [128, 16384]");
    }
    if (m % 16 != 0 || n % 16 != 0 || k % 128 != 0) {
        return error(OUT_OF_CONTRACT, "m and n are multiples of 16 and k a multiple of 128");
    }
    const hipDataType fp8[] = {HIP_R_8F_E4M3, HIP_R_8F_E5M2}, fp16[] = {HIP_R_16BF, HIP_R_16F};
    return run({b, fp8[b_format], k, n, k, HIPBLAS_OP_T, b_scale},
               {a, fp8[a_format], k, m, k, HIPBLAS_OP_N, a_scale}, out, fp16[out_precision], n, m,
               HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, stream, error);
}
