/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The host side of this Cell: the C entries of the FP8 E4M3 GEMM with one scale per output row and
// column on the Composable Kernel (ck_tile) quantized GEMM, with the C signature that src/bind.py
// binds to the entry of gemm/_harness/gemm_fp8_rowwise.py. The kernel, its tile configurations, the
// choice among them and the launch are the component hip/ck_gemm, which production's CK backend
// compiles too; this file adds the C entries, the argument checks and a status instead of an
// exception.
#include <cstdint>
#include <cstdio>
#include <exception>

#include "ck_gemm.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace primus_turbo;

constexpr int64_t MAX_DIM = 16384;

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    }
    return status;
}

// a and b are FP8 E4M3, out is bf16 [m, n], the scales are fp32 [m] and [n] on the device.
int32_t run(const void *a, const void *b, void *out, const void *a_scale_inv,
            const void *b_scale_inv, int64_t m, int64_t n, int64_t k, bool trans_a, bool trans_b,
            void *stream, char *error, int64_t error_size) {
    if (a == nullptr || b == nullptr || out == nullptr || a_scale_inv == nullptr ||
        b_scale_inv == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "a, b, out and the two scales are device buffers");
    }
    if (m < 1 || n < 1 || k < 1 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return fail(OUT_OF_CONTRACT, error, error_size, "m, n and k are in [1, 16384]");
    }
    if (!trans_a && k % 32 != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "k is a multiple of 32 for the NT and NN layouts");
    }
    // Measured, not derived: outside these the kernel leaves elements unwritten or wrong (see the
    // manifest). Inside them every swept shape matched the reference.
    if (n % 8 != 0 || (trans_a && m % 4 != 0)) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "n is a multiple of 8, and m a multiple of 4 for the TN layout");
    }
    try {
        CKGemmFP8Params<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t> params;
        params.a_ptr  = static_cast<const ck_tile::fp8_t *>(a);
        params.b_ptr  = static_cast<const ck_tile::fp8_t *>(b);
        params.c_ptr  = static_cast<ck_tile::bfloat16_t *>(out);
        params.aq_ptr = static_cast<const float *>(a_scale_inv);
        params.bq_ptr = static_cast<const float *>(b_scale_inv);
        params.transA = trans_a;
        params.transB = trans_b;
        params.m      = static_cast<int32_t>(m);
        params.n      = static_cast<int32_t>(n);
        params.k      = static_cast<int32_t>(k);
        params.stream = static_cast<hipStream_t>(stream);
        ck_gemm_fp8_run<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                        ck_tile::QuantType::RowColQuant>(params);
    } catch (const std::exception &e) {
        return fail(RUNTIME, error, error_size, e.what());
    }
    return OK;
}

} // namespace

// NT: a [m, k], b [n, k], out = a @ b^T.
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale_inv,
                            const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream,
                            char *error, int64_t error_size) {
    return run(a, b, out, a_scale_inv, b_scale_inv, m, n, k, false, true, stream, error,
               error_size);
}

// NN: a [m, k], b [k, n], out = a @ b.
CELL_EXPORT int32_t gemm_nn(const void *a, const void *b, void *out, const void *a_scale_inv,
                            const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream,
                            char *error, int64_t error_size) {
    return run(a, b, out, a_scale_inv, b_scale_inv, m, n, k, false, false, stream, error,
               error_size);
}

// TN: a [k, m], b [k, n], out = a^T @ b.
CELL_EXPORT int32_t gemm_tn(const void *a, const void *b, void *out, const void *a_scale_inv,
                            const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream,
                            char *error, int64_t error_size) {
    return run(a, b, out, a_scale_inv, b_scale_inv, m, n, k, true, false, stream, error,
               error_size);
}
