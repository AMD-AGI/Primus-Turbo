/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The host side of this Cell: the C entry of the bf16 TN GEMM out [m, n] = a^T @ b (a [k, m], b [k,
// n]) on the Zero* weight-gradient tile (wgrad.cuh, unchanged), with the C signature that
// src/bind.py binds to the GEMM entry. It replaces the production launcher (gemm_wgrad of
// csrc/kernels/zero/gemm/gfx950/zero_gemm.cu and the torch binding of csrc/pytorch/zero_gemm): the
// same checks, returned as a status instead of thrown, and no segmented operand.
#include "target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include <cstdint>
#include <cstdio>

#include "wgrad.cuh"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

using namespace primus_turbo::zero_gemm;
using namespace primus_turbo::zero_gemm::gemm_tile;
using Cfg = TileConfig;

constexpr int64_t K_STEP    = 64;    // K rows per step of the tile
constexpr int64_t MAX_SPLIT = 16;

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    }
    return status;
}

bool aligned16(const void *p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

} // namespace

// TN: a [k, m] (rows lda elements apart), b [k, n] (rows ldb apart), out [m, n] (rows ldo apart) =
// a^T @ b, bf16, accumulated in fp32. split K slices (1 .. min(16, k / 64)); split > 1 needs
// `workspace` (fp32, split * (m / 256) * (n / 256) * 65536 values) and `counters` (uint64, one
// per 256 x 256 output tile, zero; the launch leaves them zero).
CELL_EXPORT int32_t gemm_tn(const void *a, const void *b, void *out, int64_t m, int64_t n,
                            int64_t k, int64_t lda, int64_t ldb, int64_t ldo, int32_t split,
                            void *workspace, void *counters, int32_t precision, void *stream,
                            char *error, int64_t error_size) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size, "a, b and out are device buffers");
    }
    if (precision != 0) {
        return fail(BAD_ARGUMENT, error, error_size, "precision is 0 (bf16)");
    }
    if (!aligned16(a) || !aligned16(b) || !aligned16(out)) {
        return fail(BAD_ARGUMENT, error, error_size, "a, b and out start 16-byte aligned");
    }
    if (m < 1 || n < 1 || k < 1 || m >= (1ll << 31) || n >= (1ll << 31) || k >= (1ll << 31)) {
        return fail(OUT_OF_CONTRACT, error, error_size, "m, n and k are in [1, 2^31)");
    }
    if (m % Cfg::kTileM != 0 || n % Cfg::kTileN != 0 || k % K_STEP != 0) {
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "m and n are multiples of 256, k is a multiple of 64");
    }
    if (lda < m || ldb < n || ldo < n || lda % 8 != 0 || ldb % 8 != 0 || ldo % 8 != 0) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "rows are at least as long as the matrix and multiples of 8 elements apart");
    }
    const int64_t tiles = (m / Cfg::kTileM) * (n / Cfg::kTileN);
    if (split < 1 || split > MAX_SPLIT || split > k / K_STEP || tiles * split >= (1ll << 31)) {
        return fail(BAD_ARGUMENT, error, error_size, "split is in [1, min(16, k / 64)]");
    }
    if (split > 1 && (workspace == nullptr || counters == nullptr || !aligned16(workspace) ||
                      reinterpret_cast<uintptr_t>(counters) % 8 != 0)) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "split > 1 needs an aligned workspace and counters");
    }
    WgradArgs p{};
    p.a         = a;
    p.b         = b;
    p.dw        = out;
    p.lda       = lda;
    p.ldb       = ldb;
    p.ldd       = ldo;
    p.M         = static_cast<int>(m);
    p.N         = static_cast<int>(n);
    p.K         = static_cast<int>(k);
    p.split     = split;
    p.workspace = split > 1 ? static_cast<float *>(workspace) : nullptr;
    p.counters  = split > 1 ? static_cast<uint64_t *>(counters) : nullptr;
    zero_wgrad_kernel<Cfg><<<static_cast<unsigned>(tiles * split), Cfg::kThreads, 0,
                             static_cast<hipStream_t>(stream)>>>(p);
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "the kernel launch failed");
    }
    return OK;
}

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
