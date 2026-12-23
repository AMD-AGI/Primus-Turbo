/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The host side of this Cell: the C entries of the FP8 E4M3 GEMM with per-tensor scales on the
// Composable Kernel (ck_tile) quantized GEMM, with the native signature of
// primus_turbo/ops/gemm_fp8_rowwise.py. It replaces production's launcher
// (csrc/kernels/gemm/ck_gemm.cu, csrc/pytorch/gemm/ck_gemm.cpp) for RowColQuant and a bf16 output:
// the same instance selection (ck_gemm_kernel_instance_factory.cu) and kernel arguments, and a
// status instead of an exception.
#include <cstdint>
#include <cstdio>
#include <exception>

#include "ck_gemm_kernel_instance_factory.h"
#include "ck_gemm_kernel_template.h"
#include "ck_tile/ops/gemm_quant.hpp"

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
template <typename ALayout, typename BLayout>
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
        auto runner =
            get_ck_gemm_instance<ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t, float,
                                 ALayout, BLayout, RowMajor, ck_tile::QuantType::RowColQuant>(
                static_cast<ck_tile::index_t>(m), static_cast<ck_tile::index_t>(n),
                static_cast<ck_tile::index_t>(k));
        ck_tile::QuantGemmKernelArgs args;
        args.a_ptr     = a;
        args.b_ptr     = b;
        args.c_ptr     = out;
        args.aq_ptr    = a_scale_inv;
        args.bq_ptr    = b_scale_inv;
        args.M         = static_cast<ck_tile::index_t>(m);
        args.N         = static_cast<ck_tile::index_t>(n);
        args.K         = static_cast<ck_tile::index_t>(k);
        args.QK_A      = 1; // one scale per output row and per output column
        args.QK_B      = 1;
        args.stride_A  = static_cast<ck_tile::index_t>(trans_a ? m : k);
        args.stride_B  = static_cast<ck_tile::index_t>(trans_b ? k : n);
        args.stride_C  = static_cast<ck_tile::index_t>(n);
        args.stride_AQ = 1;
        args.stride_BQ = 1;
        args.k_batch   = 1; // no split-k
        runner->run(ck_tile::stream_config{static_cast<hipStream_t>(stream)}, args);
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
    return run<RowMajor, ColMajor>(a, b, out, a_scale_inv, b_scale_inv, m, n, k, false, true,
                                   stream, error, error_size);
}

// NN: a [m, k], b [k, n], out = a @ b.
CELL_EXPORT int32_t gemm_nn(const void *a, const void *b, void *out, const void *a_scale_inv,
                            const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream,
                            char *error, int64_t error_size) {
    return run<RowMajor, RowMajor>(a, b, out, a_scale_inv, b_scale_inv, m, n, k, false, false,
                                   stream, error, error_size);
}

// TN: a [k, m], b [k, n], out = a^T @ b.
CELL_EXPORT int32_t gemm_tn(const void *a, const void *b, void *out, const void *a_scale_inv,
                            const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream,
                            char *error, int64_t error_size) {
    return run<ColMajor, RowMajor>(a, b, out, a_scale_inv, b_scale_inv, m, n, k, true, false,
                                   stream, error, error_size);
}
