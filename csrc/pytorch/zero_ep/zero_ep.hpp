/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#ifdef BUILD_ZERO_BACKEND

#include <ATen/ATen.h>
#include <optional>
#include <string>
#include <vector>

#include "primus_turbo/zero_ep.h"

namespace primus_turbo::pytorch::zero_ep {

// Owns this rank's scratch (the SDMA queues are shared by the engines of a device); the routing,
// staging and combine buffers of all ranks are allocated and mapped by the caller (ZeroEPPool,
// primus_turbo/pytorch/kernels/moe/zero_ep_impl.py) and handed over with add_routing_buffers /
// add_staging_buffers, and the combine buffers (every rank's receive buffer and control words, this
// rank's partial buffer) at construction.
class Engine {
public:
    Engine(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
           int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t capacity,
           const std::vector<int64_t> &crecv_ptrs, const std::vector<int64_t> &cctrl_ptrs,
           int64_t part_ptr, const std::vector<int64_t> &kfd_nodes, const std::string &group);
    ~Engine();

    void    add_routing_buffers(int64_t count, const std::vector<int64_t> &ctrl_ptrs);
    void    add_staging_buffers(int64_t count, const std::vector<int64_t> &rows_ptrs,
                                const std::vector<int64_t> &signal_ptrs);
    void    reset_staging_buffers(int64_t capacity);
    int64_t num_routing_buffers() const;
    int64_t num_staging_buffers() const;

    void dispatch(const at::Tensor &x, const at::Tensor &topk_idx, const at::Tensor &probs,
                  int64_t epoch, int64_t rbuf, int64_t rgen, int64_t sbuf, int64_t sgen,
                  int64_t chunks);
    void replay(const at::Tensor &x, int64_t epoch, int64_t route_epoch, int64_t rbuf, int64_t rgen,
                int64_t sbuf, int64_t sgen, int64_t chunks, bool cu_local);
    void wait(int64_t epoch, int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t sbuf,
              int64_t sgen, at::Tensor &group_lens, at::Tensor &group_offs, at::Tensor &out,
              const at::Tensor &x);
    int64_t received_rows(int64_t route_epoch, int64_t rbuf, int64_t rgen);
    void    permuted_probs(int64_t route_epoch, int64_t rbuf, int64_t rgen, at::Tensor &out);
    void    combine_post(const at::Tensor &y, int64_t route_epoch, int64_t rbuf, int64_t rgen,
                         int64_t seq, bool weighted,
                         const std::optional<at::Tensor> &grad_permuted_probs);
    void    combine_final(int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t seq,
                          at::Tensor &out, const std::optional<at::Tensor> &grad_probs);
    // Placed transfers and combines (see zero_ep.h).
    void placed_layout(int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t chunks,
                       at::Tensor &group_lens, at::Tensor &group_offs, at::Tensor &tiles,
                       at::Tensor &info);
    void placed_join(int64_t epoch, int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t sbuf,
                     int64_t sgen, const std::optional<at::Tensor> &permuted_probs,
                     const std::optional<at::Tensor> &inv);
    void set_slot_buffers(const std::vector<int64_t> &slot_ptrs);
    void placed_combine_post(const at::Tensor &y, int64_t route_epoch, int64_t rbuf, int64_t rgen,
                             int64_t seq, const at::Tensor &tiles, const at::Tensor &info,
                             const std::optional<at::Tensor> &counters, int64_t target,
                             const at::Tensor                &inv,
                             const std::optional<at::Tensor> &grad_permuted_probs);
    void placed_combine_final(const at::Tensor &y, int64_t route_epoch, int64_t rbuf,
                              int64_t rgen, int64_t seq, at::Tensor &out, bool weighted,
                              const std::optional<at::Tensor> &grad_probs);
    void release(const std::vector<int64_t> &routing_buffers,
                 const std::vector<int64_t> &routing_gens,
                 const std::vector<int64_t> &staging_buffers,
                 const std::vector<int64_t> &staging_gens);
    at::Tensor overflow_flag() const;
    void       destroy();

    static int64_t routing_buffer_bytes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens,
                                        int64_t num_topk);
    static int64_t staging_signal_bytes();
    static int64_t combine_ctrl_bytes();
    // The chunk words of a staging buffer's signals: byte offset, and the strides of their
    // [kMaxRanks][kMaxChunks][kMaxQueues] (max_chunks, max_queues).
    static int64_t staging_chunk_offset();
    static int64_t max_chunks();
    static int64_t max_queues();
    // The KFD node of the current device, the build's architecture, whether the staging rows and
    // the partial buffer must be uncached, and the SDMA queues an Engine may have (see zero_ep.h).
    static int64_t     kfd_node();
    static std::string arch();
    static bool        rows_uncached();
    static int64_t     lane_queues();

private:
    void                           check() const;
    primus_turbo::zero_ep::Engine *engine_ = nullptr;
    primus_turbo::zero_ep::Config  config_{};
    int                            device_ = 0;
};

} // namespace primus_turbo::pytorch::zero_ep

#endif // BUILD_ZERO_BACKEND
