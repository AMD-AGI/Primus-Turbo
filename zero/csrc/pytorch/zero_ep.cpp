/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_ep.hpp"

#ifdef PRIMUS_TURBO_GFX1250

#include <ATen/cuda/CUDAContext.h>

#include "primus_turbo/macros.h"

namespace primus_turbo::pytorch::zero_ep {

namespace ep = primus_turbo::zero_ep;

namespace {

std::vector<uint64_t> as_ptrs(const std::vector<int64_t> &v) {
    return std::vector<uint64_t>(v.begin(), v.end());
}

ep::Slot slot(int64_t index, int64_t gen) {
    PRIMUS_TURBO_CHECK(index >= 0 && gen >= 1, "slot ", index, " generation ", gen);
    return {(int) index, (uint64_t) gen};
}

} // namespace

Engine::Engine(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
               int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t capacity,
               const std::vector<int64_t> &crecv_ptrs, const std::vector<int64_t> &cctrl_ptrs,
               int64_t part_ptr, bool buffered) {
    const bool combine = !crecv_ptrs.empty();
    PRIMUS_TURBO_CHECK(!combine || ((int64_t) crecv_ptrs.size() == num_ranks &&
                                    (int64_t) cctrl_ptrs.size() == num_ranks && part_ptr != 0),
                       "combine needs every rank's combine receive buffer and control words and "
                       "a partial buffer");
    config_ = {(int) rank,       (int) num_ranks,  (int) num_experts, (int) num_topk,
               (int) max_tokens, (int) num_queues, row_bytes,         capacity,
               combine,          buffered};
    std::vector<uint64_t> crecv = as_ptrs(crecv_ptrs), cctrl = as_ptrs(cctrl_ptrs);
    PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device_));
    engine_ = ep::create(config_, combine ? crecv.data() : nullptr,
                         combine ? cctrl.data() : nullptr, (uint64_t) part_ptr);
}

Engine::~Engine() {
    destroy();
}

void Engine::destroy() {
    if (engine_ != nullptr) {
        ep::destroy(engine_);
        engine_ = nullptr;
    }
}

void Engine::check() const {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "ZeroEP engine destroyed");
}

void Engine::add_routing_slots(int64_t count, const std::vector<int64_t> &ctrl_ptrs) {
    check();
    PRIMUS_TURBO_CHECK((int64_t) ctrl_ptrs.size() == config_.num_ranks, "one block per rank");
    const std::vector<uint64_t> ctrl = as_ptrs(ctrl_ptrs);
    ep::add_routing_slots(engine_, (int) count, ctrl.data());
}

void Engine::add_payload_slots(int64_t count, const std::vector<int64_t> &recv_ptrs,
                               const std::vector<int64_t> &signal_ptrs) {
    check();
    PRIMUS_TURBO_CHECK((int64_t) recv_ptrs.size() == config_.num_ranks &&
                           (int64_t) signal_ptrs.size() == config_.num_ranks,
                       "one receive buffer and one signal block per rank");
    const std::vector<uint64_t> recv = as_ptrs(recv_ptrs), sig = as_ptrs(signal_ptrs);
    ep::add_payload_slots(engine_, (int) count, recv.data(), sig.data());
}

void Engine::reset_payload_slots(int64_t capacity) {
    check();
    ep::reset_payload_slots(engine_, capacity);
    config_.capacity = capacity;
}

int64_t Engine::num_routing_slots() const {
    check();
    return ep::num_routing_slots(engine_);
}

int64_t Engine::num_payload_slots() const {
    check();
    return ep::num_payload_slots(engine_);
}

void Engine::dispatch(const at::Tensor &x, const at::Tensor &topk_idx,
                      const std::optional<at::Tensor> &probs, int64_t epoch, int64_t rslot,
                      int64_t rgen, int64_t pslot, int64_t pgen) {
    check();
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "x: contiguous [T, H]");
    PRIMUS_TURBO_CHECK(x.size(1) * x.element_size() == config_.row_bytes, "x row is ",
                       x.size(1) * x.element_size(), " bytes, the engine expects ",
                       config_.row_bytes);
    PRIMUS_TURBO_CHECK(topk_idx.is_cuda() && topk_idx.scalar_type() == at::kLong &&
                           topk_idx.dim() == 2 && topk_idx.is_contiguous() &&
                           topk_idx.size(0) == x.size(0) && topk_idx.size(1) == config_.num_topk,
                       "topk_idx: contiguous int64 [T, num_topk]");
    const float *p = nullptr;
    if (config_.combine) {
        PRIMUS_TURBO_CHECK(probs.has_value() && probs->is_cuda() &&
                               probs->scalar_type() == at::kFloat && probs->is_contiguous() &&
                               probs->sizes() == topk_idx.sizes(),
                           "combine needs probs: contiguous fp32 [T, num_topk]");
        p = probs->data_ptr<float>();
    }
    ep::dispatch(engine_, slot(rslot, rgen), slot(pslot, pgen), topk_idx.data_ptr<int64_t>(), p,
                 x.data_ptr(), (int) x.size(0), (uint64_t) epoch, at::cuda::getCurrentCUDAStream());
}

void Engine::replay(const at::Tensor &x, int64_t epoch, int64_t route_epoch, int64_t rslot,
                    int64_t rgen, int64_t pslot, int64_t pgen) {
    check();
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                           x.size(1) * x.element_size() == config_.row_bytes,
                       "x: contiguous [T, H] rows of the engine's row size");
    ep::replay(engine_, slot(rslot, rgen), slot(pslot, pgen), x.data_ptr(), (int) x.size(0),
               (uint64_t) epoch, (uint64_t) route_epoch, at::cuda::getCurrentCUDAStream());
}

namespace {

void check_counts(const at::Tensor &group_lens, const at::Tensor &group_offs, int64_t local) {
    PRIMUS_TURBO_CHECK(group_lens.is_cuda() && group_lens.scalar_type() == at::kLong &&
                           group_lens.numel() == local && group_lens.is_contiguous(),
                       "group_lens: contiguous int64 [num_local_experts]");
    PRIMUS_TURBO_CHECK(group_offs.is_cuda() && group_offs.scalar_type() == at::kLong &&
                           group_offs.numel() == local + 1 && group_offs.is_contiguous(),
                       "group_offs: contiguous int64 [num_local_experts + 1]");
}

} // namespace

void Engine::wait(int64_t epoch, int64_t route_epoch, int64_t rslot, int64_t rgen, int64_t pslot,
                  int64_t pgen, at::Tensor &group_lens, at::Tensor &group_offs,
                  const std::optional<at::Tensor> &out, const std::optional<at::Tensor> &x) {
    check();
    check_counts(group_lens, group_offs, config_.num_experts / config_.num_ranks);
    void       *o = nullptr;
    const void *s = nullptr;
    if (config_.buffered) {
        PRIMUS_TURBO_CHECK(out.has_value() && out->is_cuda() && out->dim() == 2 &&
                               out->is_contiguous() &&
                               out->size(1) * out->element_size() == config_.row_bytes,
                           "a buffered wait needs out: contiguous [rows received, H]");
        PRIMUS_TURBO_CHECK(x.has_value() && x->is_cuda() && x->dim() == 2 && x->is_contiguous() &&
                               x->size(1) * x->element_size() == config_.row_bytes,
                           "a buffered wait needs x: the contiguous [T, H] rows it moves");
        o = out->data_ptr(), s = x->data_ptr();
    } else {
        PRIMUS_TURBO_CHECK(!out.has_value() && !x.has_value(),
                           "out and x are for buffered engines");
    }
    ep::wait(engine_, slot(rslot, rgen), slot(pslot, pgen), (uint64_t) epoch,
             (uint64_t) route_epoch, group_lens.data_ptr<int64_t>(), group_offs.data_ptr<int64_t>(),
             o, s, at::cuda::getCurrentCUDAStream());
}

void Engine::counts(int64_t route_epoch, int64_t rslot, int64_t rgen, at::Tensor &group_lens,
                    at::Tensor &group_offs) {
    check();
    check_counts(group_lens, group_offs, config_.num_experts / config_.num_ranks);
    ep::counts(engine_, slot(rslot, rgen), (uint64_t) route_epoch, group_lens.data_ptr<int64_t>(),
               group_offs.data_ptr<int64_t>(), at::cuda::getCurrentCUDAStream());
}

void Engine::permuted_probs(int64_t route_epoch, int64_t rslot, int64_t rgen, at::Tensor &out) {
    check();
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.is_contiguous() &&
                           out.numel() >= config_.capacity,
                       "out: contiguous fp32 [capacity]");
    ep::permuted_probs(engine_, slot(rslot, rgen), (uint64_t) route_epoch, out.data_ptr<float>(),
                       at::cuda::getCurrentCUDAStream());
}

void Engine::combine_post(const at::Tensor &y, int64_t route_epoch, int64_t rslot, int64_t rgen,
                          int64_t seq, bool weighted,
                          const std::optional<at::Tensor> &grad_permuted_probs) {
    check();
    const int64_t hidden = config_.row_bytes / 2;
    PRIMUS_TURBO_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.dim() == 2 &&
                           y.size(1) == hidden && y.is_contiguous(),
                       "y: contiguous bf16 [received rows, hidden]");
    const float *gpp = nullptr;
    if (grad_permuted_probs.has_value()) {
        PRIMUS_TURBO_CHECK(
            grad_permuted_probs->is_cuda() && grad_permuted_probs->scalar_type() == at::kFloat &&
                grad_permuted_probs->is_contiguous() && grad_permuted_probs->size(0) >= y.size(0),
            "grad_permuted_probs: contiguous fp32, one per received row");
        gpp = grad_permuted_probs->data_ptr<float>();
    }
    ep::combine_post(engine_, slot(rslot, rgen), (uint64_t) route_epoch, (uint64_t) seq,
                     y.data_ptr(), weighted, gpp, at::cuda::getCurrentCUDAStream());
}

void Engine::combine_final(int64_t route_epoch, int64_t rslot, int64_t rgen, int64_t seq,
                           at::Tensor &out, const std::optional<at::Tensor> &grad_probs) {
    check();
    const int64_t hidden = config_.row_bytes / 2;
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 &&
                           out.size(1) == hidden && out.is_contiguous(),
                       "out: contiguous bf16 [T, hidden]");
    float *gp = nullptr;
    if (grad_probs.has_value()) {
        PRIMUS_TURBO_CHECK(grad_probs->is_cuda() && grad_probs->scalar_type() == at::kFloat &&
                               grad_probs->is_contiguous() && grad_probs->dim() == 2 &&
                               grad_probs->size(0) == out.size(0) &&
                               grad_probs->size(1) == config_.num_topk,
                           "grad_probs: contiguous fp32 [T, num_topk]");
        gp = grad_probs->data_ptr<float>();
    }
    ep::combine_final(engine_, slot(rslot, rgen), (uint64_t) route_epoch, (uint64_t) seq,
                      (int) out.size(0), out.data_ptr(), gp, at::cuda::getCurrentCUDAStream());
}

void Engine::release(const std::vector<int64_t> &routing_slots,
                     const std::vector<int64_t> &routing_gens,
                     const std::vector<int64_t> &payload_slots,
                     const std::vector<int64_t> &payload_gens) {
    check();
    PRIMUS_TURBO_CHECK(routing_slots.size() == routing_gens.size() &&
                           payload_slots.size() == payload_gens.size(),
                       "one generation per slot");
    std::vector<ep::Slot> r, p;
    for (size_t j = 0; j < routing_slots.size(); j++)
        r.push_back(slot(routing_slots[j], routing_gens[j]));
    for (size_t j = 0; j < payload_slots.size(); j++)
        p.push_back(slot(payload_slots[j], payload_gens[j]));
    ep::release(engine_, r.data(), (int) r.size(), p.data(), (int) p.size(),
                at::cuda::getCurrentCUDAStream());
}

at::Tensor Engine::overflow_flag() const {
    check();
    return at::from_blob(ep::overflow_flag(engine_), {1},
                         at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device_));
}

int64_t Engine::routing_slot_bytes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens,
                                   int64_t num_topk, bool combine) {
    return (int64_t) ep::routing_slot_bytes((int) num_ranks, (int) num_experts, (int) max_tokens,
                                            (int) num_topk, combine);
}

int64_t Engine::payload_signal_bytes() {
    return (int64_t) ep::payload_signal_bytes();
}

int64_t Engine::combine_ctrl_bytes() {
    return (int64_t) ep::combine_ctrl_bytes();
}

} // namespace primus_turbo::pytorch::zero_ep

#endif // PRIMUS_TURBO_GFX1250
