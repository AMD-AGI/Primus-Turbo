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
                  int64_t counters, int64_t counter_add, int64_t flag_value) {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(dsts.size() == flags.size() && !dsts.empty() &&
                           dsts.size() <= (size_t) zc::kMaxPeers,
                       "one destination and one flag per peer, at most ", zc::kMaxPeers);
    PRIMUS_TURBO_CHECK(src_peer_stride >= 0 && counter_add >= 0 && counter_add < (1ll << 32) &&
                           flag_value >= 0 && flag_value < (1ll << 32),
                       "bad src_peer_stride, counter_add or flag_value");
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
    p.counter_target = (uint32_t) counter_add;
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
