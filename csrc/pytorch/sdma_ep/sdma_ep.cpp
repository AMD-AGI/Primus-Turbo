/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "sdma_ep.hpp"

#ifdef PRIMUS_TURBO_GFX1250

#include <ATen/cuda/CUDAContext.h>

#include "primus_turbo/macros.h"

namespace primus_turbo::pytorch::sdma_ep {

namespace ep = primus_turbo::sdma_ep;

Dispatcher::Dispatcher(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
                       int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t recv_rows,
                       const std::vector<int64_t> &recv_ptrs, const std::vector<int64_t> &ctrl_ptrs,
                       const std::vector<int64_t> &crecv_ptrs, int64_t part_ptr) {
    PRIMUS_TURBO_CHECK((int64_t) recv_ptrs.size() == num_ranks &&
                           (int64_t) ctrl_ptrs.size() == num_ranks,
                       "need one receive buffer and one control block per rank");
    const bool combine = !crecv_ptrs.empty();
    PRIMUS_TURBO_CHECK(!combine || ((int64_t) crecv_ptrs.size() == num_ranks && part_ptr != 0),
                       "combine needs one combine receive buffer per rank and a partial buffer");
    config_ = {(int) rank,     (int) num_ranks,  (int) num_experts,
               (int) num_topk, (int) max_tokens, (int) num_queues,
               row_bytes,      recv_rows,        combine};
    std::vector<uint64_t> recv(recv_ptrs.begin(), recv_ptrs.end());
    std::vector<uint64_t> ctrl(ctrl_ptrs.begin(), ctrl_ptrs.end());
    std::vector<uint64_t> crecv(crecv_ptrs.begin(), crecv_ptrs.end());
    PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device_));
    engine_ = ep::create(config_, recv.data(), ctrl.data(), combine ? crecv.data() : nullptr,
                         (uint64_t) part_ptr);
}

Dispatcher::~Dispatcher() {
    destroy();
}

void Dispatcher::destroy() {
    if (engine_ != nullptr) {
        ep::destroy(engine_);
        engine_ = nullptr;
    }
}

void Dispatcher::dispatch(const at::Tensor &x, const at::Tensor &topk_idx, int64_t epoch,
                          const std::optional<at::Tensor> &probs) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "x: contiguous [T, H]");
    PRIMUS_TURBO_CHECK(x.size(1) * x.element_size() == config_.row_bytes, "x row is ",
                       x.size(1) * x.element_size(), " bytes, dispatcher expects ",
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
    ep::dispatch(engine_, topk_idx.data_ptr<int64_t>(), p, x.data_ptr(), (int) x.size(0),
                 (uint64_t) epoch, at::cuda::getCurrentCUDAStream());
}

void Dispatcher::replay(const at::Tensor &x, int64_t epoch, int64_t route_epoch) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                           x.size(1) * x.element_size() == config_.row_bytes,
                       "x: contiguous [T, H] rows of the dispatcher's row size");
    ep::replay(engine_, x.data_ptr(), (uint64_t) epoch, (uint64_t) route_epoch,
               at::cuda::getCurrentCUDAStream());
}

void Dispatcher::check_groups(const at::Tensor &group_lens, const at::Tensor &group_offs) const {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    const int64_t local = config_.num_experts / config_.num_ranks;
    PRIMUS_TURBO_CHECK(group_lens.is_cuda() && group_lens.scalar_type() == at::kLong &&
                           group_lens.numel() == local && group_lens.is_contiguous(),
                       "group_lens: contiguous int64 [num_local_experts]");
    PRIMUS_TURBO_CHECK(group_offs.is_cuda() && group_offs.scalar_type() == at::kLong &&
                           group_offs.numel() == local + 1 && group_offs.is_contiguous(),
                       "group_offs: contiguous int64 [num_local_experts + 1]");
}

void Dispatcher::wait(int64_t epoch, int64_t route_epoch, at::Tensor &group_lens,
                      at::Tensor &group_offs) {
    check_groups(group_lens, group_offs);
    ep::wait(engine_, (uint64_t) epoch, (uint64_t) route_epoch, group_lens.data_ptr<int64_t>(),
             group_offs.data_ptr<int64_t>(), at::cuda::getCurrentCUDAStream());
}

void Dispatcher::counts(int64_t epoch, int64_t route_epoch, at::Tensor &group_lens,
                        at::Tensor &group_offs) {
    check_groups(group_lens, group_offs);
    ep::counts(engine_, (uint64_t) epoch, (uint64_t) route_epoch, group_lens.data_ptr<int64_t>(),
               group_offs.data_ptr<int64_t>(), at::cuda::getCurrentCUDAStream());
}

void Dispatcher::permuted_probs(int64_t epoch, at::Tensor &out) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.is_contiguous(),
                       "out: contiguous fp32 [received rows]");
    ep::permuted_probs(engine_, (uint64_t) epoch, out.data_ptr<float>(),
                       at::cuda::getCurrentCUDAStream());
}

void Dispatcher::combine(const at::Tensor &y, int64_t epoch, int64_t route_epoch, at::Tensor &out,
                         bool weighted, const std::optional<at::Tensor> &grad_permuted_probs,
                         const std::optional<at::Tensor> &grad_probs) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    const int64_t hidden = config_.row_bytes / 2;
    PRIMUS_TURBO_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.dim() == 2 &&
                           y.size(1) == hidden && y.is_contiguous(),
                       "y: contiguous bf16 [received rows, hidden]");
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 &&
                           out.size(1) == hidden && out.is_contiguous(),
                       "out: contiguous bf16 [T, hidden]");
    PRIMUS_TURBO_CHECK(grad_permuted_probs.has_value() == grad_probs.has_value(),
                       "grad_permuted_probs and grad_probs go together");
    const float *gpp = nullptr;
    float       *gp  = nullptr;
    if (grad_probs.has_value()) {
        PRIMUS_TURBO_CHECK(
            grad_permuted_probs->is_cuda() && grad_permuted_probs->scalar_type() == at::kFloat &&
                grad_permuted_probs->is_contiguous() && grad_permuted_probs->size(0) >= y.size(0),
            "grad_permuted_probs: contiguous fp32, one per received row");
        PRIMUS_TURBO_CHECK(grad_probs->is_cuda() && grad_probs->scalar_type() == at::kFloat &&
                               grad_probs->is_contiguous() && grad_probs->dim() == 2 &&
                               grad_probs->size(0) == out.size(0) &&
                               grad_probs->size(1) == config_.num_topk,
                           "grad_probs: contiguous fp32 [T, num_topk]");
        gpp = grad_permuted_probs->data_ptr<float>();
        gp  = grad_probs->data_ptr<float>();
    }
    ep::combine(engine_, y.data_ptr(), (uint64_t) epoch, (uint64_t) route_epoch, (int) out.size(0),
                out.data_ptr(), weighted, gpp, gp, at::cuda::getCurrentCUDAStream());
}

void Dispatcher::combine_post(const at::Tensor &y, int64_t epoch, int64_t route_epoch,
                              bool weighted, const std::optional<at::Tensor> &grad_permuted_probs) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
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
    ep::combine_post(engine_, y.data_ptr(), (uint64_t) epoch, (uint64_t) route_epoch, weighted, gpp,
                     at::cuda::getCurrentCUDAStream());
}

void Dispatcher::combine_final(int64_t epoch, int64_t route_epoch, at::Tensor &out,
                               const std::optional<at::Tensor> &grad_probs) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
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
    ep::combine_final(engine_, (uint64_t) epoch, (uint64_t) route_epoch, (int) out.size(0),
                      out.data_ptr(), gp, at::cuda::getCurrentCUDAStream());
}

void Dispatcher::consumed(int64_t epoch) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    ep::consumed(engine_, (uint64_t) epoch, at::cuda::getCurrentCUDAStream());
}

at::Tensor Dispatcher::overflow_flag() const {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    return at::from_blob(ep::overflow_flag(engine_), {1},
                         at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device_));
}

void Dispatcher::set_stream(bool on, int64_t group) {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    ep::set_stream(engine_, on, (int) group);
    stream_group_ = group;
}

at::Tensor Dispatcher::expert_flags() const {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    const int64_t local = config_.num_experts / config_.num_ranks;
    return at::from_blob(ep::expert_flags(engine_), {2, local / stream_group_}, {local, 1},
                         at::TensorOptions().dtype(at::kLong).device(at::kCUDA, device_));
}

int64_t Dispatcher::expert_flag_target(int64_t epoch) const {
    PRIMUS_TURBO_CHECK(engine_ != nullptr, "dispatcher destroyed");
    return (int64_t) ep::expert_flag_target(engine_, (uint64_t) epoch);
}

int64_t Dispatcher::ctrl_bytes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens,
                               int64_t num_topk, bool combine) {
    return (int64_t) ep::ctrl_bytes((int) num_ranks, (int) num_experts, (int) max_tokens,
                                    (int) num_topk, combine);
}

} // namespace primus_turbo::pytorch::sdma_ep

#endif // PRIMUS_TURBO_GFX1250
