/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MXFP8 GEMM (NT) on the Turbo 256x256x128 4-wave MFMA kernel, with the C signature that
// src/bind.py binds to the entry of gemm/_harness/gemm_mxfp8.py. The device kernels are in
// turbo_gemm_mxfp8_kernel.h and their launch is launch.h, which production's extension compiles
// too.
//
// State, for the life of the process: one workspace per (device, stream) for the two preshuffled
// scale arrays, grown when a call needs more. Calls on one stream run in order, so they can
// share it; before a workspace is replaced its stream is synchronized.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

#include "launch.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr int64_t MAX_DIM = 16384;

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    }
    return status;
}

struct Workspace {
    void  *memory = nullptr;
    size_t bytes  = 0;
};

std::mutex                                       g_mutex;
std::map<std::pair<int, hipStream_t>, Workspace> g_workspaces; // (device, stream) -> workspace

// The workspace of (current device, stream), at least `bytes` large.
void *workspace(hipStream_t stream, size_t bytes) {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Workspace                  &w = g_workspaces[{device, stream}];
    if (w.bytes < bytes) {
        if (w.memory != nullptr) {
            // work enqueued earlier on this stream may still read the old workspace
            if (hipStreamSynchronize(stream) != hipSuccess || hipFree(w.memory) != hipSuccess) {
                return nullptr;
            }
            w = Workspace{};
        }
        void *memory = nullptr;
        if (hipMalloc(&memory, bytes) != hipSuccess) {
            return nullptr;
        }
        w = Workspace{memory, bytes};
    }
    return w.memory;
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

// NT: a [m, k], b [n, k], out = a @ b^T, a_scale [m, k / 32], b_scale [n, k / 32].
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale,
                            const void *b_scale, int64_t m, int64_t n, int64_t k, int32_t a_format,
                            int32_t b_format, int32_t out_precision, void *stream_, char *error,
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
    if (m < 16 || n < 16 || k < 384 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are in [16, 16384] and k in [384, 16384]");
    }
    if (m % 16 != 0 || n % 16 != 0 || k % 128 != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are multiples of 16 and k a multiple of 128");
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_);
    const Call  call{a,
                    b,
                    a_scale,
                    b_scale,
                    out,
                    workspace(stream, primus_turbo::turbo::mxfp8_nt_workspace_bytes(
                                          static_cast<int32_t>(m), static_cast<int32_t>(n),
                                          static_cast<int32_t>(k))),
                    static_cast<int32_t>(m),
                    static_cast<int32_t>(n),
                    static_cast<int32_t>(k),
                    stream};
    if (call.workspace == nullptr) {
        return fail(RUNTIME, error, error_size, "cannot allocate the scale workspace");
    }
    a_format == 0 ? launch<float8_e4m3>(call, b_format, out_precision)
                  : launch<float8_e5m2>(call, b_format, out_precision);
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "a kernel launch failed");
    }
    return OK;
}
