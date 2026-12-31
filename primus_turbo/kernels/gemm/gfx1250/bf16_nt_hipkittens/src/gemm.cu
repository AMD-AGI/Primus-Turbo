/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The host side of this Cell: the C entry of the bf16 NT GEMM on the Zero* GEMM tile (HipKittens'
// CDNA5 GEMM, rung 12), with the C signature that src/bind.py binds to the GEMM entry. It replaces the
// production launcher (csrc/kernels/zero/gemm/launch.cuh, gfx1250/zero_gemm.cu): one compiled tile
// configuration, the grouped schedule and the store epilogue, and a status instead of an exception.
#include "target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include <cstdint>
#include <cstdio>

#include "kernel.cuh"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace primus_turbo::zero_gemm::gemm_tile;
using Cfg = TileConfig;

constexpr int64_t MAX_DIM = 16384;
constexpr int GROUP_M = 16; // m-blocks per super-tile of the launch order (production's default)

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    }
    return status;
}

} // namespace

// NT: a [m, k], b [n, k], out [m, n] = a @ b^T, bf16.
CELL_EXPORT int32_t gemm_nt(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int32_t precision, void *stream, char *error,
                            int64_t error_size) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size, "a, b and out are device buffers");
    }
    if (precision != 0) {
        return fail(BAD_ARGUMENT, error, error_size, "precision is 0 (bf16)");
    }
    if (m < 1 || n < 1 || k < 1 || m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) {
        return fail(OUT_OF_CONTRACT, error, error_size, "m, n and k are in [1, 16384]");
    }
    if (m % Cfg::kTileM != 0 || n % 2 != 0 || k % Cfg::kKMultiple != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m is a multiple of 256, n is even and k is a multiple of 8");
    }
    const GroupedSchedule<Cfg> schedule{static_cast<const bf16 *>(a), static_cast<bf16 *>(out),
                                        static_cast<int>(m),          static_cast<int>(n),
                                        static_cast<int>(k),          GROUP_M};
    launch_tiles<Cfg>(schedule, StoreEpilogue{}, static_cast<const bf16 *>(b), static_cast<int>(n),
                      static_cast<int>(k), static_cast<hipStream_t>(stream), 0, schedule.tiles());
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "the kernel launch failed");
    }
    return OK;
}

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
