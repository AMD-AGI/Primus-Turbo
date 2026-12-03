/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#ifdef PRIMUS_TURBO_GFX1250

#include <ATen/ATen.h>
#include <vector>

#include "primus_turbo/sdma_ep.h"

namespace primus_turbo::pytorch::sdma_ep {

// Owns this rank's SDMA queues and scratch; the receive buffers and control blocks of all ranks
// are allocated and mapped by the caller (primus_turbo.pytorch.ops.moe.sdma_ep_dispatch).
class Dispatcher {
public:
    Dispatcher(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
               int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t recv_rows,
               const std::vector<int64_t> &recv_ptrs, const std::vector<int64_t> &ctrl_ptrs);
    ~Dispatcher();

    void       dispatch(const at::Tensor &x, const at::Tensor &topk_idx, int64_t epoch);
    void       wait(int64_t epoch, at::Tensor &group_lens, at::Tensor &group_offs);
    void       consumed(int64_t epoch);
    at::Tensor overflow_flag() const;
    void       destroy();

    static int64_t ctrl_bytes(int64_t num_ranks, int64_t num_experts);

private:
    primus_turbo::sdma_ep::Engine *engine_ = nullptr;
    primus_turbo::sdma_ep::Config  config_{};
    int                            device_ = 0;
};

} // namespace primus_turbo::pytorch::sdma_ep

#endif // PRIMUS_TURBO_GFX1250
