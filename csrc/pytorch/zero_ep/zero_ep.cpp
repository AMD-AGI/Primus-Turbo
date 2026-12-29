/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_ep.hpp"

#ifdef BUILD_ZERO_BACKEND

#include <ATen/cuda/CUDAContext.h>

#include "primus_turbo/macros.h"

namespace primus_turbo::pytorch::zero_ep {

namespace ep = primus_turbo::zero_ep;

namespace {

std::vector<uint64_t> as_ptrs(const std::vector<int64_t> &v) {
    return std::vector<uint64_t>(v.begin(), v.end());
}

ep::Buffer buffer(int64_t index, int64_t gen) {
    PRIMUS_TURBO_CHECK(index >= 0 && gen >= 1, "buffer ", index, " generation ", gen);
    return {(int) index, (uint64_t) gen};
}

} // namespace

Engine::Engine(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
               int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t capacity,
               const std::vector<int64_t> &crecv_ptrs, const std::vector<int64_t> &cctrl_ptrs,
               int64_t part_ptr, const std::vector<int64_t> &kfd_nodes, const std::string &group) {
    PRIMUS_TURBO_CHECK((int64_t) crecv_ptrs.size() == num_ranks &&
                           (int64_t) cctrl_ptrs.size() == num_ranks && part_ptr != 0 &&
                           (int64_t) kfd_nodes.size() == num_ranks,
                       "needs every rank's combine receive buffer, control words and KFD node "
                       "and a partial buffer");
    config_                     = {(int) rank,     (int) num_ranks,  (int) num_experts,
                                   (int) num_topk, (int) max_tokens, (int) num_queues,
                                   row_bytes,      capacity,         group};
    std::vector<uint64_t> crecv = as_ptrs(crecv_ptrs), cctrl = as_ptrs(cctrl_ptrs);
    PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device_));
    const std::vector<int> nodes(kfd_nodes.begin(), kfd_nodes.end());
    engine_ = ep::create(config_, crecv.data(), cctrl.data(), (uint64_t) part_ptr, nodes.data());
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

void Engine::add_routing_buffers(int64_t count, const std::vector<int64_t> &ctrl_ptrs) {
    check();
    PRIMUS_TURBO_CHECK((int64_t) ctrl_ptrs.size() == config_.num_ranks, "one block per rank");
    const std::vector<uint64_t> ctrl = as_ptrs(ctrl_ptrs);
    ep::add_routing_buffers(engine_, (int) count, ctrl.data());
}

void Engine::add_staging_buffers(int64_t count, const std::vector<int64_t> &rows_ptrs,
                                 const std::vector<int64_t> &signal_ptrs) {
    check();
    PRIMUS_TURBO_CHECK((int64_t) rows_ptrs.size() == config_.num_ranks &&
                           (int64_t) signal_ptrs.size() == config_.num_ranks,
                       "one staging block and one signal block per rank");
    const std::vector<uint64_t> rows = as_ptrs(rows_ptrs), sig = as_ptrs(signal_ptrs);
    ep::add_staging_buffers(engine_, (int) count, rows.data(), sig.data());
}

void Engine::reset_staging_buffers(int64_t capacity) {
    check();
    ep::reset_staging_buffers(engine_, capacity);
    config_.capacity = capacity;
}

int64_t Engine::num_routing_buffers() const {
    check();
    return ep::num_routing_buffers(engine_);
}

int64_t Engine::num_staging_buffers() const {
    check();
    return ep::num_staging_buffers(engine_);
}

void Engine::dispatch(const at::Tensor &x, const at::Tensor &topk_idx, const at::Tensor &probs,
                      int64_t epoch, int64_t rbuf, int64_t rgen, int64_t sbuf, int64_t sgen,
                      int64_t chunks) {
    check();
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "x: contiguous [T, H]");
    PRIMUS_TURBO_CHECK(x.size(1) * x.element_size() == config_.row_bytes, "x row is ",
                       x.size(1) * x.element_size(), " bytes, the engine expects ",
                       config_.row_bytes);
    PRIMUS_TURBO_CHECK(topk_idx.is_cuda() && topk_idx.scalar_type() == at::kLong &&
                           topk_idx.dim() == 2 && topk_idx.is_contiguous() &&
                           topk_idx.size(0) == x.size(0) && topk_idx.size(1) == config_.num_topk,
                       "topk_idx: contiguous int64 [T, num_topk]");
    PRIMUS_TURBO_CHECK(probs.is_cuda() && probs.scalar_type() == at::kFloat &&
                           probs.is_contiguous() && probs.sizes() == topk_idx.sizes(),
                       "probs: contiguous fp32 [T, num_topk]");
    ep::dispatch(engine_, buffer(rbuf, rgen), buffer(sbuf, sgen), topk_idx.data_ptr<int64_t>(),
                 probs.data_ptr<float>(), x.data_ptr(), (int) x.size(0), (uint64_t) epoch,
                 at::cuda::getCurrentCUDAStream(), (int) chunks);
}

void Engine::replay(const at::Tensor &x, int64_t epoch, int64_t route_epoch, int64_t rbuf,
                    int64_t rgen, int64_t sbuf, int64_t sgen, int64_t chunks, bool cu_local) {
    check();
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                           x.size(1) * x.element_size() == config_.row_bytes,
                       "x: contiguous [T, H] rows of the engine's row size");
    ep::replay(engine_, buffer(rbuf, rgen), buffer(sbuf, sgen), x.data_ptr(), (int) x.size(0),
               (uint64_t) epoch, (uint64_t) route_epoch, at::cuda::getCurrentCUDAStream(),
               (int) chunks, cu_local);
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

void Engine::wait(int64_t epoch, int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t sbuf,
                  int64_t sgen, at::Tensor &group_lens, at::Tensor &group_offs, at::Tensor &out,
                  const at::Tensor &x) {
    check();
    check_counts(group_lens, group_offs, config_.num_experts / config_.num_ranks);
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.dim() == 2 && out.is_contiguous() &&
                           out.size(1) * out.element_size() == config_.row_bytes,
                       "out: contiguous [rows received, H]");
    PRIMUS_TURBO_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                           x.size(1) * x.element_size() == config_.row_bytes,
                       "x: the contiguous [T, H] rows of the dispatch or replay");
    ep::wait(engine_, buffer(rbuf, rgen), buffer(sbuf, sgen), (uint64_t) epoch,
             (uint64_t) route_epoch, group_lens.data_ptr<int64_t>(), group_offs.data_ptr<int64_t>(),
             out.data_ptr(), x.data_ptr(), at::cuda::getCurrentCUDAStream());
}

int64_t Engine::received_rows(int64_t route_epoch, int64_t rbuf, int64_t rgen) {
    check();
    return ep::received_rows(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch);
}

void Engine::permuted_probs(int64_t route_epoch, int64_t rbuf, int64_t rgen, at::Tensor &out) {
    check();
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.is_contiguous() &&
                           out.numel() >= config_.capacity,
                       "out: contiguous fp32 [capacity]");
    ep::permuted_probs(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch, out.data_ptr<float>(),
                       at::cuda::getCurrentCUDAStream());
}

void Engine::combine_post(const at::Tensor &y, int64_t route_epoch, int64_t rbuf, int64_t rgen,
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
    ep::combine_post(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch, (uint64_t) seq,
                     y.data_ptr(), weighted, gpp, at::cuda::getCurrentCUDAStream());
}

void Engine::combine_final(int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t seq,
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
    ep::combine_final(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch, (uint64_t) seq,
                      (int) out.size(0), out.data_ptr(), gp, at::cuda::getCurrentCUDAStream());
}

namespace {

void check_rows(const at::Tensor &t, at::ScalarType type, int64_t rows, const char *what) {
    PRIMUS_TURBO_CHECK(
        t.is_cuda() && t.scalar_type() == type && t.is_contiguous() && t.numel() >= rows, what);
}
void check_tiles(const at::Tensor &tiles, const at::Tensor &info) {
    PRIMUS_TURBO_CHECK(tiles.is_cuda() && tiles.scalar_type() == at::kInt && tiles.dim() == 2 &&
                           tiles.size(1) == 4 && tiles.is_contiguous(),
                       "tiles: contiguous int32 [max_tiles, 4]");
    PRIMUS_TURBO_CHECK(info.is_cuda() && info.scalar_type() == at::kInt && info.numel() >= 2 &&
                           info.is_contiguous(),
                       "info: contiguous int32 [2]");
}

} // namespace

void Engine::placed_layout(int64_t route_epoch, int64_t rbuf, int64_t rgen, int64_t chunks,
                           at::Tensor &group_lens, at::Tensor &group_offs, at::Tensor &tiles,
                           at::Tensor &info) {
    check();
    check_counts(group_lens, group_offs, config_.num_experts / config_.num_ranks);
    check_tiles(tiles, info);
    ep::placed_layout(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch, (int) chunks,
                      group_lens.data_ptr<int64_t>(), group_offs.data_ptr<int64_t>(),
                      tiles.data_ptr<int32_t>(), info.data_ptr<int32_t>(), (int) tiles.size(0),
                      at::cuda::getCurrentCUDAStream());
}

void Engine::placed_join(int64_t epoch, int64_t route_epoch, int64_t rbuf, int64_t rgen,
                         int64_t sbuf, int64_t sgen,
                         const std::optional<at::Tensor> &permuted_probs,
                         const std::optional<at::Tensor> &inv) {
    check();
    float   *pp = nullptr;
    int32_t *iv = nullptr;
    if (permuted_probs.has_value()) {
        check_rows(*permuted_probs, at::kFloat, config_.capacity,
                   "permuted_probs: contiguous fp32 [capacity]");
        pp = permuted_probs->data_ptr<float>();
    }
    if (inv.has_value()) {
        check_rows(*inv, at::kInt, config_.capacity, "inv: contiguous int32 [capacity]");
        iv = inv->data_ptr<int32_t>();
    }
    ep::placed_join(engine_, buffer(rbuf, rgen), buffer(sbuf, sgen), (uint64_t) epoch,
                    (uint64_t) route_epoch, pp, iv, at::cuda::getCurrentCUDAStream());
}

void Engine::set_slot_buffers(const std::vector<int64_t> &slot_ptrs) {
    check();
    PRIMUS_TURBO_CHECK((int64_t) slot_ptrs.size() == config_.num_ranks, "one slot buffer per rank");
    const std::vector<uint64_t> slots = as_ptrs(slot_ptrs);
    ep::set_slot_buffers(engine_, slots.data());
}

void Engine::placed_combine_post(const at::Tensor &y, int64_t route_epoch, int64_t rbuf,
                                 int64_t rgen, int64_t seq, const at::Tensor &tiles,
                                 const at::Tensor &info, const std::optional<at::Tensor> &counters,
                                 int64_t target, const at::Tensor &inv,
                                 const std::optional<at::Tensor> &grad_permuted_probs) {
    check();
    const int64_t hidden = config_.row_bytes / 2;
    PRIMUS_TURBO_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.dim() == 2 &&
                           y.size(1) == hidden && y.is_contiguous(),
                       "y: contiguous bf16 [rows, hidden]");
    check_tiles(tiles, info);
    check_rows(inv, at::kInt, std::max<int64_t>(1, y.size(0)),
               "inv: contiguous int32, one per row");
    int64_t *ctr = nullptr;
    if (counters.has_value()) {
        check_rows(*counters, at::kLong, tiles.size(0), "counters: contiguous int64 [max_tiles]");
        ctr = counters->data_ptr<int64_t>();
    }
    PRIMUS_TURBO_CHECK(target >= 0 && target < (1ll << 32), "target ", target);
    const float *gpp = nullptr;
    if (grad_permuted_probs.has_value()) {
        check_rows(*grad_permuted_probs, at::kFloat, y.size(0),
                   "grad_permuted_probs: contiguous fp32, one per row");
        gpp = grad_permuted_probs->data_ptr<float>();
    }
    ep::placed_combine_post(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch, (uint64_t) seq,
                            y.data_ptr(), tiles.data_ptr<int32_t>(), info.data_ptr<int32_t>(), ctr,
                            (uint32_t) target, inv.data_ptr<int32_t>(), gpp,
                            at::cuda::getCurrentCUDAStream());
}

void Engine::placed_combine_final(const at::Tensor &y, int64_t route_epoch, int64_t rbuf,
                                  int64_t rgen, int64_t seq, at::Tensor &out, bool weighted,
                                  const std::optional<at::Tensor> &grad_probs) {
    check();
    const int64_t hidden = config_.row_bytes / 2;
    PRIMUS_TURBO_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.dim() == 2 &&
                           y.size(1) == hidden && y.is_contiguous(),
                       "y: contiguous bf16 [rows, hidden]");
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
    ep::placed_combine_final(engine_, buffer(rbuf, rgen), (uint64_t) route_epoch, (uint64_t) seq,
                             y.data_ptr(), (int) out.size(0), out.data_ptr(), weighted, gp,
                             at::cuda::getCurrentCUDAStream());
}

void Engine::release(const std::vector<int64_t> &routing_buffers,
                     const std::vector<int64_t> &routing_gens,
                     const std::vector<int64_t> &staging_buffers,
                     const std::vector<int64_t> &staging_gens) {
    check();
    PRIMUS_TURBO_CHECK(routing_buffers.size() == routing_gens.size() &&
                           staging_buffers.size() == staging_gens.size(),
                       "one generation per buffer");
    std::vector<ep::Buffer> r, p;
    for (size_t j = 0; j < routing_buffers.size(); j++)
        r.push_back(buffer(routing_buffers[j], routing_gens[j]));
    for (size_t j = 0; j < staging_buffers.size(); j++)
        p.push_back(buffer(staging_buffers[j], staging_gens[j]));
    ep::release(engine_, r.data(), (int) r.size(), p.data(), (int) p.size(),
                at::cuda::getCurrentCUDAStream());
}

at::Tensor Engine::overflow_flag() const {
    check();
    return at::from_blob(ep::overflow_flag(engine_), {1},
                         at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device_));
}

int64_t Engine::routing_buffer_bytes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens,
                                     int64_t num_topk) {
    return (int64_t) ep::routing_buffer_bytes((int) num_ranks, (int) num_experts, (int) max_tokens,
                                              (int) num_topk);
}

int64_t Engine::staging_signal_bytes() {
    return (int64_t) ep::staging_signal_bytes();
}

int64_t Engine::combine_ctrl_bytes() {
    return (int64_t) ep::combine_ctrl_bytes();
}

int64_t Engine::staging_chunk_offset() {
    return (int64_t) ep::staging_chunk_offset();
}

int64_t Engine::max_chunks() {
    return ep::kMaxChunks;
}

int64_t Engine::max_queues() {
    return ep::kMaxQueues;
}

int64_t Engine::kfd_node() {
    int device;
    PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
    return ep::kfd_node(device);
}

std::string Engine::arch() {
    return ep::arch();
}

bool Engine::rows_uncached() {
    return ep::rows_uncached();
}

int64_t Engine::lane_queues() {
    return ep::lane_queues();
}

} // namespace primus_turbo::pytorch::zero_ep

#endif // BUILD_ZERO_BACKEND
