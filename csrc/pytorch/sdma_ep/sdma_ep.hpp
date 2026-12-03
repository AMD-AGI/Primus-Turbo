/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#ifdef PRIMUS_TURBO_GFX1250

#include <ATen/ATen.h>
#include <optional>
#include <vector>

#include "primus_turbo/sdma_ep.h"

namespace primus_turbo::pytorch::sdma_ep {

// Owns this rank's scratch (the SDMA queues are shared by the dispatchers of a device); the
// receive buffers and control blocks of all ranks are allocated and mapped by the caller
// (primus_turbo.pytorch.ops.moe.sdma_ep_dispatch). Combine is enabled by passing every rank's
// combine receive buffer and this rank's partial buffer.
class Dispatcher {
public:
    Dispatcher(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
               int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t recv_rows,
               const std::vector<int64_t> &recv_ptrs, const std::vector<int64_t> &ctrl_ptrs,
               const std::vector<int64_t> &crecv_ptrs, int64_t part_ptr);
    ~Dispatcher();

    void dispatch(const at::Tensor &x, const at::Tensor &topk_idx, int64_t epoch,
                  const std::optional<at::Tensor> &probs);
    void replay(const at::Tensor &x, int64_t epoch, int64_t route_epoch);
    void wait(int64_t epoch, int64_t route_epoch, at::Tensor &group_lens, at::Tensor &group_offs);
    void permuted_probs(int64_t epoch, at::Tensor &out);
    void combine(const at::Tensor &y, int64_t epoch, int64_t route_epoch, at::Tensor &out,
                 bool weighted, const std::optional<at::Tensor> &grad_permuted_probs,
                 const std::optional<at::Tensor> &grad_probs);
    void combine_post(const at::Tensor &y, int64_t epoch, int64_t route_epoch, bool weighted,
                      const std::optional<at::Tensor> &grad_permuted_probs);
    void combine_final(int64_t epoch, int64_t route_epoch, at::Tensor &out,
                       const std::optional<at::Tensor> &grad_probs);
    void consumed(int64_t epoch);
    at::Tensor overflow_flag() const;
    void       destroy();

    static int64_t ctrl_bytes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens,
                              int64_t num_topk, bool combine);

private:
    primus_turbo::sdma_ep::Engine *engine_ = nullptr;
    primus_turbo::sdma_ep::Config  config_{};
    int                            device_ = 0;
};

} // namespace primus_turbo::pytorch::sdma_ep

#endif // PRIMUS_TURBO_GFX1250
