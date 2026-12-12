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

#include "ep/zero_ep.h"

namespace primus_turbo::pytorch::zero_ep {

// Owns this rank's scratch (the SDMA queues are shared by the engines of a device); the slots and
// the combine buffers of all ranks are allocated and mapped by the caller
// (primus_turbo.zero.ep.ZeroEPPool) and handed over with
// add_routing_slots / add_payload_slots. Combine is enabled by passing every rank's combine
// receive buffer and control words and this rank's partial buffer.
class Engine {
public:
    Engine(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
           int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t capacity,
           const std::vector<int64_t> &crecv_ptrs, const std::vector<int64_t> &cctrl_ptrs,
           int64_t part_ptr, bool buffered);
    ~Engine();

    void    add_routing_slots(int64_t count, const std::vector<int64_t> &ctrl_ptrs);
    void    add_payload_slots(int64_t count, const std::vector<int64_t> &recv_ptrs,
                              const std::vector<int64_t> &signal_ptrs);
    void    reset_payload_slots(int64_t capacity);
    int64_t num_routing_slots() const;
    int64_t num_payload_slots() const;

    void       dispatch(const at::Tensor &x, const at::Tensor &topk_idx,
                        const std::optional<at::Tensor> &probs, int64_t epoch, int64_t rslot,
                        int64_t rgen, int64_t pslot, int64_t pgen);
    void       replay(const at::Tensor &x, int64_t epoch, int64_t route_epoch, int64_t rslot,
                      int64_t rgen, int64_t pslot, int64_t pgen);
    void       wait(int64_t epoch, int64_t route_epoch, int64_t rslot, int64_t rgen, int64_t pslot,
                    int64_t pgen, at::Tensor &group_lens, at::Tensor &group_offs,
                    const std::optional<at::Tensor> &out, const std::optional<at::Tensor> &x);
    void       counts(int64_t route_epoch, int64_t rslot, int64_t rgen, at::Tensor &group_lens,
                      at::Tensor &group_offs);
    void       permuted_probs(int64_t route_epoch, int64_t rslot, int64_t rgen, at::Tensor &out);
    void       combine_post(const at::Tensor &y, int64_t route_epoch, int64_t rslot, int64_t rgen,
                            int64_t seq, bool weighted,
                            const std::optional<at::Tensor> &grad_permuted_probs);
    void       combine_final(int64_t route_epoch, int64_t rslot, int64_t rgen, int64_t seq,
                             at::Tensor &out, const std::optional<at::Tensor> &grad_probs);
    void       release(const std::vector<int64_t> &routing_slots,
                       const std::vector<int64_t> &routing_gens,
                       const std::vector<int64_t> &payload_slots,
                       const std::vector<int64_t> &payload_gens);
    at::Tensor overflow_flag() const;
    void       destroy();

    static int64_t routing_slot_bytes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens,
                                      int64_t num_topk, bool combine);
    static int64_t payload_signal_bytes();
    static int64_t combine_ctrl_bytes();

private:
    void                           check() const;
    primus_turbo::zero_ep::Engine *engine_ = nullptr;
    primus_turbo::zero_ep::Config  config_{};
    int                            device_ = 0;
};

} // namespace primus_turbo::pytorch::zero_ep

#endif // PRIMUS_TURBO_GFX1250
