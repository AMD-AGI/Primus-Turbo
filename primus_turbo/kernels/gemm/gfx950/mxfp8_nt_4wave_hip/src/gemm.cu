/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MXFP8 GEMM (NT) on the Turbo 256x256x128 4-wave MFMA kernel, with the C signature of
// primus_turbo/ops/gemm_mxfp8.py (NATIVE_SIGNATURE). The device kernels are the copy in
// turbo_gemm_mxfp8_kernel.h; this file is the launch of csrc/kernels/gemm/turbo_gemm.cu.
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

#include "primus_turbo/dtype.h"
#include "turbo_gemm_mxfp8_kernel.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr int64_t MAX_DIM       = 16384;
constexpr int64_t MX_BLOCK_SIZE = 32;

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

} // namespace

// NT: a [m, k], b [n, k], out = a @ b^T, a_scale [m, k / 32], b_scale [n, k / 32].
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale,
                            const void *b_scale, int64_t m, int64_t n, int64_t k, void *stream_,
                            char *error, int64_t error_size) {
    using namespace primus_turbo;
    if (a == nullptr || b == nullptr || out == nullptr || a_scale == nullptr ||
        b_scale == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "a, b, out and the two scales are device buffers");
    }
    if (m < 16 || n < 16 || k < 384 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are in [16, 16384] and k in [384, 16384]");
    }
    if (m % 16 != 0 || n % 16 != 0 || k % 128 != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are multiples of 16 and k a multiple of 128");
    }
    hipStream_t   stream        = static_cast<hipStream_t>(stream_);
    const int32_t scale_cols    = static_cast<int32_t>(k / MX_BLOCK_SIZE);
    const size_t  a_scale_bytes = static_cast<size_t>(m) * scale_cols * sizeof(uint32_t);
    const size_t  b_scale_bytes = static_cast<size_t>(n) * scale_cols * sizeof(uint32_t);
    void         *memory        = workspace(stream, a_scale_bytes + b_scale_bytes);
    if (memory == nullptr) {
        return fail(RUNTIME, error, error_size, "cannot allocate the scale workspace");
    }
    auto *a_scale_preshuf = reinterpret_cast<uint32_t *>(memory);
    auto *b_scale_preshuf =
        reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(memory) + a_scale_bytes);

    // E8M0 raw bytes -> uint32_t (zero-extend) + preshuffle
    turbo::preshuffle_scale_16x4_kernel<uint8_t, uint32_t>
        <<<static_cast<uint32_t>(m / 16), 64, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(a_scale), a_scale_preshuf, static_cast<int32_t>(m),
            scale_cols);
    turbo::preshuffle_scale_16x4_kernel<uint8_t, uint32_t>
        <<<static_cast<uint32_t>(n / 16), 64, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(b_scale), b_scale_preshuf, static_cast<int32_t>(n),
            scale_cols);

    constexpr int BLOCK_M = 256, BLOCK_N = 256;
    dim3          grid(static_cast<uint32_t>((m + BLOCK_M - 1) / BLOCK_M),
                       static_cast<uint32_t>((n + BLOCK_N - 1) / BLOCK_N));
    dim3          block(256);
    turbo::turbo_gemm_mxfp8_256x256x128_16x16x128_4wave_kernel<dtype::float8_e4m3,
                                                               dtype::float8_e4m3, dtype::bfloat16>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const dtype::float8_e4m3 *>(a),
            reinterpret_cast<const dtype::float8_e4m3 *>(b), a_scale_preshuf, b_scale_preshuf,
            reinterpret_cast<dtype::bfloat16 *>(out), static_cast<int32_t>(m),
            static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "a kernel launch failed");
    }
    return OK;
}
