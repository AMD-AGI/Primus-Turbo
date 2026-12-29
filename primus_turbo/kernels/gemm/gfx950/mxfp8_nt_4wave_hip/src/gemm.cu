/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MXFP8 GEMM (NT) on the Turbo 256x256x128 4-wave MFMA kernel, with the C signature that
// src/bind.py binds to the entry of dispatch/gemm/contracts/gemm_mxfp8.py. The device kernels are in
// turbo_gemm_mxfp8_kernel.h and their launch is launch.h. No state: the caller passes the workspace
// of the two preshuffled scale arrays.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#include "launch.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

// The kernel reads a and b through buffer descriptors whose size is 32 bits, at 32-bit offsets of
// up to 256 rows of k bytes from the first row of a tile.
constexpr int64_t MAX_OPERAND_BYTES = int64_t{1} << 32;
constexpr int64_t MAX_K             = int64_t{1} << 23;

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    }
    return status;
}

using primus_turbo::dtype::bfloat16;
using primus_turbo::dtype::float16;
using primus_turbo::dtype::float8_e4m3;
using primus_turbo::dtype::float8_e5m2;
using primus_turbo::dtype::float8_e8m0;

struct Call {
    const void *a, *b, *a_scale, *b_scale;
    void       *out, *workspace;
    int32_t     m, n, k;
    hipStream_t stream;
};

template <typename AType, typename BType, typename CType> void launch(const Call &c) {
    primus_turbo::turbo::launch_mxfp8_nt(
        static_cast<const AType *>(c.a), static_cast<const BType *>(c.b),
        static_cast<const float8_e8m0 *>(c.a_scale), static_cast<const float8_e8m0 *>(c.b_scale),
        static_cast<CType *>(c.out), c.m, c.n, c.k, c.workspace, c.stream);
}

template <typename AType, typename BType> void launch(const Call &c, int32_t out_precision) {
    out_precision == 0 ? launch<AType, BType, bfloat16>(c) : launch<AType, BType, float16>(c);
}

template <typename AType> void launch(const Call &c, int32_t b_format, int32_t out_precision) {
    b_format == 0 ? launch<AType, float8_e4m3>(c, out_precision)
                  : launch<AType, float8_e5m2>(c, out_precision);
}

} // namespace

// NT: a [m, k], b [n, k], out = a @ b^T, a_scale [m, k / 32], b_scale [n, k / 32]. `workspace`:
// device memory of at least mxfp8_nt_workspace_bytes(m, n, k), free until the work enqueued here
// has run.
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale,
                            const void *b_scale, int64_t m, int64_t n, int64_t k, int32_t a_format,
                            int32_t b_format, int32_t out_precision, void *workspace,
                            int64_t workspace_bytes, void *stream_, char *error,
                            int64_t error_size) {
    if (a == nullptr || b == nullptr || out == nullptr || a_scale == nullptr ||
        b_scale == nullptr || workspace == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "a, b, out, the two scales and the workspace are device buffers");
    }
    if ((a_format | b_format | out_precision) & ~1) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "a format is 0 (E4M3) or 1 (E5M2), the output 0 (bf16) or 1 (fp16)");
    }
    if (m < 16 || n < 16 || k < 384) {
        return fail(OUT_OF_CONTRACT, error, error_size, "m and n are at least 16 and k 384");
    }
    if (m % 16 != 0 || n % 16 != 0 || k % 128 != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are multiples of 16 and k a multiple of 128");
    }
    if (k >= MAX_K || m * k >= MAX_OPERAND_BYTES || n * k >= MAX_OPERAND_BYTES) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "k is below 2^23, and m * k and n * k below 2^32");
    }
    const size_t needed = primus_turbo::turbo::mxfp8_nt_workspace_bytes(
        static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (workspace_bytes < 0 || static_cast<size_t>(workspace_bytes) < needed) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "the workspace holds 4 * (m + n) * k / 32 bytes");
    }
    const Call call{a,
                    b,
                    a_scale,
                    b_scale,
                    out,
                    workspace,
                    static_cast<int32_t>(m),
                    static_cast<int32_t>(n),
                    static_cast<int32_t>(k),
                    static_cast<hipStream_t>(stream_)};
    a_format == 0 ? launch<float8_e4m3>(call, b_format, out_precision)
                  : launch<float8_e5m2>(call, b_format, out_precision);
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "a kernel launch failed");
    }
    return OK;
}
