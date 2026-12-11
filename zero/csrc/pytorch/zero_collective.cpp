/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_collective.hpp"

#ifdef PRIMUS_TURBO_GFX1250

#include <ATen/cuda/CUDAContext.h>

#include "primus_turbo/macros.h"

namespace primus_turbo::pytorch::zero_collective {

namespace zc = primus_turbo::zero_collective;

namespace {

zc::GemmTile to_tile(const std::vector<int64_t> &t) {
    PRIMUS_TURBO_CHECK(t.size() == 6,
                       "tile is [tile_m, tile_n, tile_k, warps_m, warps_n, group_m], got ",
                       t.size(), " values");
    for (int64_t v : t)
        PRIMUS_TURBO_CHECK(v > 0 && v < (1 << 16), "bad tile value ", v);
    return {(int) t[0], (int) t[1], (int) t[2], (int) t[3], (int) t[4], (int) t[5]};
}

// On the current device: the launch goes to its current stream.
void check_matrix(const at::Tensor &t, const char *name, int64_t rows, int64_t cols) {
    PRIMUS_TURBO_CHECK(t.is_cuda() && t.get_device() == at::cuda::current_device() &&
                           t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous(),
                       name, ": contiguous bf16 matrix on the current device expected");
    PRIMUS_TURBO_CHECK(t.size(0) == rows && t.size(1) == cols, name, " is [", t.size(0), ", ",
                       t.size(1), "], expected [", rows, ", ", cols, "]");
    PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
                       ": not 16-byte aligned");
}

// [M, K] of a, [N, K] of b, each below 2^31.
void check_operands(const at::Tensor &a, const at::Tensor &b, int64_t &rows, int64_t &N,
                    int64_t &K) {
    PRIMUS_TURBO_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices");
    rows = a.size(0);
    K    = a.size(1);
    N    = b.size(0);
    check_matrix(a, "a", rows, K);
    check_matrix(b, "b", N, K);
    PRIMUS_TURBO_CHECK(rows < (1ll << 31) && N < (1ll << 31) && K < (1ll << 31), "a [", rows, ", ",
                       K, "], b [", N, ", ", K, "]: dimensions must be below 2^31");
}

template <class T> const T *addr(int64_t p) {
    return reinterpret_cast<const T *>(p);
}

} // namespace

std::vector<std::vector<int64_t>> gemm_tiles() {
    std::vector<std::vector<int64_t>> out;
    for (const zc::GemmTile &t : zc::gemm_tiles())
        out.push_back({t.tile_m, t.tile_n, t.tile_k, t.warps_m, t.warps_n});
    return out;
}

void gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
          const std::vector<int64_t> &tile) {
    int64_t M, N, K;
    check_operands(a, b, M, N, K);
    check_matrix(c, "c", M, N);
    zc::gemm(a.data_ptr(), b.data_ptr(), c.data_ptr(), (int) M, (int) N, (int) K, to_tile(tile),
             at::cuda::getCurrentCUDAStream());
}

void ag_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
             int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             bool seg_swizzle, const std::vector<int64_t> &tile) {
    int64_t M, N, K;
    check_operands(a, b, M, N, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zc::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32), "epoch=", epoch);
    check_matrix(out, "out", num_ranks * M, N);
    zc::AgGemmArgs args{};
    args.a           = a.data_ptr();
    args.b           = b.data_ptr();
    args.out         = out.data_ptr();
    args.bank        = addr<void>(bank);
    args.flags       = addr<uint64_t>(flags);
    args.epoch       = (uint64_t) epoch;
    args.M           = (int) M;
    args.N           = (int) N;
    args.K           = (int) K;
    args.R           = (int) num_ranks;
    args.rank        = (int) rank;
    args.chunks      = (int) chunks;
    args.seg_swizzle = seg_swizzle;
    zc::ag_gemm(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

void gemm_rs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
             const std::optional<at::Tensor> &stage, int64_t bank, int64_t flags, int64_t counters,
             int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             const std::vector<int64_t> &tile) {
    int64_t rows, N, K;
    check_operands(a, b, rows, N, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zc::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(rows % num_ranks == 0, "a has ", rows, " rows, not a multiple of ",
                       num_ranks, " ranks");
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32), "epoch=", epoch);
    const int64_t M = rows / num_ranks;
    check_matrix(out, "out", M, N);
    void *stage_ptr = nullptr;
    if (num_ranks > 1) {
        PRIMUS_TURBO_CHECK(stage.has_value(), "zero_gemm_rs: no staging buffer");
        check_matrix(*stage, "stage", (num_ranks - 1) * M, N);
        stage_ptr = stage->data_ptr();
    }
    zc::RsGemmArgs args{};
    args.a        = a.data_ptr();
    args.b        = b.data_ptr();
    args.out      = out.data_ptr();
    args.stage    = stage_ptr;
    args.bank     = addr<void>(bank);
    args.flags    = addr<uint64_t>(flags);
    args.counters = const_cast<uint64_t *>(addr<uint64_t>(counters));
    args.epoch    = (uint64_t) epoch;
    args.M        = (int) M;
    args.N        = (int) N;
    args.K        = (int) K;
    args.R        = (int) num_ranks;
    args.rank     = (int) rank;
    args.chunks   = (int) chunks;
    zc::gemm_rs(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

Poster::Poster(const std::string &owner, int64_t num_queues) {
    poster_ = zc::create(owner, (int) num_queues);
}

Poster::~Poster() {
    destroy();
}

void Poster::destroy() {
    if (poster_ != nullptr) {
        zc::destroy(poster_);
        poster_ = nullptr;
    }
}

void Poster::post(int64_t chunks, int64_t src, int64_t src_peer_stride, int64_t chunk_bytes,
                  const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags,
                  int64_t counters, int64_t counter_target, int64_t flag_value) {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(dsts.size() == flags.size() && !dsts.empty() &&
                           dsts.size() <= (size_t) zc::kMaxPeers,
                       "one destination and one flag per peer, at most ", zc::kMaxPeers);
    PRIMUS_TURBO_CHECK(src_peer_stride >= 0 && counter_target >= 0 &&
                           counter_target < (1ll << 32) && flag_value >= 0 &&
                           flag_value < (1ll << 32),
                       "bad src_peer_stride, counter_target or flag_value");
    zc::Push p{};
    p.num_peers       = (int) dsts.size();
    p.chunks          = (int) chunks;
    p.src             = (uint64_t) src;
    p.src_peer_stride = (uint64_t) src_peer_stride;
    p.chunk_bytes     = (uint64_t) chunk_bytes;
    for (size_t j = 0; j < dsts.size(); j++) {
        p.dst[j]  = (uint64_t) dsts[j];
        p.flag[j] = (uint64_t) flags[j];
    }
    p.counters       = (uint64_t) counters;
    p.counter_target = (uint32_t) counter_target;
    zc::post(poster_, p, (uint32_t) flag_value, at::cuda::getCurrentCUDAStream());
}

void Poster::join() {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    zc::join(poster_, at::cuda::getCurrentCUDAStream());
}

std::vector<std::vector<int64_t>> Poster::queue_state() const {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    std::vector<std::vector<int64_t>> out;
    for (const auto &s : zc::queue_state(poster_))
        out.push_back({(int64_t) s.rptr, (int64_t) s.wptr, (int64_t) s.done});
    return out;
}

int64_t Poster::num_queues() const {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    return zc::num_queues(poster_);
}

} // namespace primus_turbo::pytorch::zero_collective

#endif // PRIMUS_TURBO_GFX1250
