/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// What a library that calls matmul() outside a framework needs: its own handle and workspace, and C
// error reporting. Production uses the framework's handle and workspace tensor instead.
//
// State, for the life of the process: one hipBLASLt handle per device, and one workspace of
// WORKSPACE_BYTES per (device, stream). Calls on one stream run in order, so they can share a
// workspace; calls on different streams never do. Graphs captured on one stream share its workspace
// too: replay them one after another.
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

#include "hipblaslt_matmul.h"

namespace primus_turbo::hipblaslt {

constexpr int64_t WORKSPACE_BYTES = 67108864; // 64 MiB, what production gives hipBLASLt on gfx950

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

// Where a C entry writes its message.
struct Error {
    char   *text;
    int64_t size;

    int32_t operator()(Status status, const char *what, int code = 0) const {
        if (text != nullptr && size > 0) {
            if (code != 0) {
                std::snprintf(text, static_cast<size_t>(size), "%s (code %d)", what, code);
            } else {
                std::snprintf(text, static_cast<size_t>(size), "%s", what);
            }
        }
        return status;
    }
};

// Device memory that is never freed, so a captured graph may use it. The first call on a stream can
// be a captured one (PyTorch captures on a stream of its own), and the default capture mode refuses
// hipMalloc.
inline hipError_t allocate(void **memory, int64_t bytes) {
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    if (const hipError_t status = hipThreadExchangeStreamCaptureMode(&mode); status != hipSuccess) {
        return status;
    }
    const hipError_t allocated = hipMalloc(memory, static_cast<size_t>(bytes));
    const hipError_t restored  = hipThreadExchangeStreamCaptureMode(&mode);
    return allocated != hipSuccess ? allocated : restored;
}

// The handle of the current device and the workspace of (device, stream), created on first use.
inline bool state(hipStream_t stream, hipblasLtHandle_t *handle, void **workspace) {
    static std::mutex                                    mutex;
    static std::map<int, hipblasLtHandle_t>              handles;    // device -> handle
    static std::map<std::pair<int, hipStream_t>, void *> workspaces; // (device, stream) -> memory

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    auto                        h = handles.find(device);
    if (h == handles.end()) {
        hipblasLtHandle_t created = nullptr;
        if (hipblasLtCreate(&created) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        h = handles.emplace(device, created).first;
    }
    auto w = workspaces.find({device, stream});
    if (w == workspaces.end()) {
        void *memory = nullptr;
        if (allocate(&memory, WORKSPACE_BYTES) != hipSuccess) {
            return false;
        }
        w = workspaces.emplace(std::make_pair(device, stream), memory).first;
    }
    *handle    = h->second;
    *workspace = w->second;
    return true;
}

// matmul() with beta = 0 into a contiguous out[rows x cols], on that state.
inline int32_t run(const Operand &a, const Operand &b, void *out, hipDataType out_type,
                   int64_t rows, int64_t cols, hipblasLtMatmulMatrixScale_t scale_mode,
                   void *stream_, const Error &error) {
    hipStream_t       stream    = static_cast<hipStream_t>(stream_);
    hipblasLtHandle_t handle    = nullptr;
    void             *workspace = nullptr;
    if (!state(stream, &handle, &workspace)) {
        return error(RUNTIME, "cannot create the hipBLASLt handle or its workspace");
    }
    const Result r = matmul(handle, a, b, out, out_type, rows, cols, rows, 0.0f, scale_mode,
                            workspace, WORKSPACE_BYTES, stream);
    return r.ok() ? static_cast<int32_t>(OK) : error(RUNTIME, r.what, static_cast<int>(r.status));
}

} // namespace primus_turbo::hipblaslt
