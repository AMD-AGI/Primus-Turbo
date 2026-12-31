/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The DeepEP dispatch layout (layout.cu, unchanged but for its include lines) behind a C entry with
// the signature src/bind.py binds. Intranode form only: no per-RDMA-rank counts. No state.

#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <exception>

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace primus_turbo::deep_ep::layout {
// layout.cu, as csrc/include/primus_turbo/deep_ep/api.h of the upstream revision declares it
template <typename topk_idx_t>
void get_dispatch_layout(const topk_idx_t *topk_idx, int *num_tokens_per_rank,
                         int *num_tokens_per_rdma_rank, int *num_tokens_per_expert,
                         bool *is_token_in_rank, int num_tokens, int num_topk, int num_ranks,
                         int num_experts, hipStream_t stream);
} // namespace primus_turbo::deep_ep::layout

namespace {

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0)
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    return status;
}

} // namespace

// topk_idx [num_tokens, num_topk] of int32 (topk_idx_bytes 4) or int64 (8), dense row-major;
// num_tokens_per_rank [num_ranks] and num_tokens_per_expert [num_experts] int32, is_token_in_rank
// [num_tokens, num_ranks] bool, all overwritten. Enqueued on `stream`, not synchronized.
CELL_EXPORT int32_t deepep_dispatch_layout(const void *topk_idx, int32_t topk_idx_bytes,
                                           int32_t *num_tokens_per_rank,
                                           int32_t *num_tokens_per_expert, bool *is_token_in_rank,
                                           int64_t num_tokens, int64_t num_topk, int64_t num_ranks,
                                           int64_t num_experts, void *stream, char *error,
                                           int64_t error_size) {
    if (num_tokens_per_rank == nullptr || num_tokens_per_expert == nullptr ||
        (num_tokens > 0 && (topk_idx == nullptr || is_token_in_rank == nullptr)))
        return fail(BAD_ARGUMENT, error, error_size, "a null buffer");
    if (topk_idx_bytes != 4 && topk_idx_bytes != 8)
        return fail(BAD_ARGUMENT, error, error_size, "topk_idx is int32 or int64");
    if (num_tokens < 0 || num_topk < 1 || num_ranks < 1 || num_experts < 1)
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "num_tokens >= 0, num_topk, num_ranks and num_experts >= 1");
    if (num_tokens * num_topk >= INT_MAX || num_tokens * num_ranks >= INT_MAX ||
        num_experts + num_ranks >= INT_MAX / 4)
        return fail(OUT_OF_CONTRACT, error, error_size, "sizes past the kernels' 32-bit indices");
    const auto s = static_cast<hipStream_t>(stream);
    const int  t = static_cast<int>(num_tokens), k = static_cast<int>(num_topk);
    const int  r = static_cast<int>(num_ranks), e = static_cast<int>(num_experts);
    try {
        if (topk_idx_bytes == 8)
            primus_turbo::deep_ep::layout::get_dispatch_layout<int64_t>(
                static_cast<const int64_t *>(topk_idx), num_tokens_per_rank, nullptr,
                num_tokens_per_expert, is_token_in_rank, t, k, r, e, s);
        else
            primus_turbo::deep_ep::layout::get_dispatch_layout<int32_t>(
                static_cast<const int32_t *>(topk_idx), num_tokens_per_rank, nullptr,
                num_tokens_per_expert, is_token_in_rank, t, k, r, e, s);
    } catch (const std::exception &ex) {
        return fail(RUNTIME, error, error_size, ex.what());
    }
    if (hipGetLastError() != hipSuccess)
        return fail(RUNTIME, error, error_size, "a kernel launch failed");
    return OK;
}
