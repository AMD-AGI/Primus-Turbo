/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_collective.hpp"

#ifdef BUILD_ZERO_BACKEND

#include <ATen/hip/HIPContext.h>

#include "kernels/zero/common/arch/target.h"

#include "common.hpp"
#include "primus_turbo/macros.h"

namespace primus_turbo::pytorch::zero_collective {

namespace zc = primus_turbo::zero_collective;

using namespace primus_turbo::pytorch::zero;

Poster::Poster(const std::string &owner, int64_t num_queues, int64_t first_engine) {
    poster_ = zc::create(owner, (int) num_queues, (int) first_engine);
}

Poster::Poster(const std::string &owner, const std::vector<int64_t> &engines) {
    poster_ = zc::create(owner, std::vector<int>(engines.begin(), engines.end()));
}

std::string arch() {
    return zc::arch();
}

int64_t max_copy_bytes() {
    return (int64_t) zc::max_copy_bytes();
}

int64_t kfd_node(int64_t device) {
    return zc::kfd_node((int) device);
}

int64_t link_engine(int64_t node, int64_t peer) {
    return zc::link_engine((int) node, (int) peer);
}

int64_t num_engines(int64_t node) {
    return zc::num_engines((int) node);
}

int64_t lane_queues(const std::string &owner) {
    return zc::lane_queues(owner);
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
    std::vector<int64_t> srcs, polls;
    for (size_t j = 0; j < dsts.size(); j++) {
        srcs.push_back(src + (int64_t) j * src_peer_stride);
        polls.push_back(counters);
    }
    post_pieces(chunks, chunk_bytes, srcs, dsts, flags, polls, counter_target, false, flag_value, 0,
                {}, false, nullptr);
}

void Poster::post_pieces(int64_t chunks, int64_t chunk_bytes, const std::vector<int64_t> &srcs,
                         const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags,
                         const std::vector<int64_t> &polls, int64_t poll_ref, bool poll_ge,
                         int64_t flag_value, int64_t blocks, const std::vector<int64_t> &order_rot,
                         bool defer, Poster *pair, bool chain, bool signal, int64_t epoch_word,
                         int64_t bank_bytes, int64_t epoch_floor) {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(!deferred_ && !deferred_xfers_, "this poster holds a deferred post");
    PRIMUS_TURBO_CHECK(!(defer && pair), "a deferred post cannot take a pair");
    PRIMUS_TURBO_CHECK(!(chain && (defer || pair)), "a chained post goes out on its own");
    PRIMUS_TURBO_CHECK(signal || !(defer || pair), "a post without a signal goes out on its own");
    PRIMUS_TURBO_CHECK(pair == nullptr || (pair != this && pair->deferred_ && pair->poster_),
                       "pair: another poster holding a deferred post");
    PRIMUS_TURBO_CHECK(srcs.size() == dsts.size() && flags.size() == dsts.size() &&
                           polls.size() == dsts.size() && !dsts.empty() &&
                           dsts.size() <= (size_t) zc::kMaxPeers,
                       "one source, destination, flag and poll per peer, at most ", zc::kMaxPeers);
    PRIMUS_TURBO_CHECK(poll_ref >= 0 && poll_ref < (1ll << 32) && flag_value >= 0 &&
                           flag_value < (1ll << 32),
                       "bad poll_ref or flag_value");
    zc::Push p{};
    p.num_peers   = (int) dsts.size();
    p.chunks      = (int) chunks;
    p.chunk_bytes = (uint64_t) chunk_bytes;
    for (size_t j = 0; j < dsts.size(); j++) {
        p.src[j]  = (uint64_t) srcs[j];
        p.dst[j]  = (uint64_t) dsts[j];
        p.flag[j] = (uint64_t) flags[j];
        p.poll[j] = (uint64_t) polls[j];
    }
    p.poll_ref = (uint32_t) poll_ref;
    p.poll_ge  = poll_ge;
    p.epoch    = device_epoch(epoch_word, bank_bytes, epoch_floor);
    PRIMUS_TURBO_CHECK(blocks >= 0 && blocks < (1ll << 31), "blocks=", blocks);
    PRIMUS_TURBO_CHECK(order_rot.empty() || order_rot.size() == dsts.size(),
                       "order_rot: one per peer or none");
    p.blocks   = (uint32_t) blocks;
    p.per_link = !order_rot.empty();
    for (size_t j = 0; j < order_rot.size(); j++) {
        PRIMUS_TURBO_CHECK(order_rot[j] >= 0 && order_rot[j] < (int64_t) dsts.size(), "order_rot");
        p.order_rot[j] = (int) order_rot[j];
    }
    if (defer) {
        pending_      = p;
        pending_flag_ = (uint32_t) flag_value;
        deferred_     = true;
    } else if (pair != nullptr) {
        pair->deferred_ = false;
        zc::post_pair(pair->poster_, pair->pending_, pair->pending_flag_, poster_, p,
                      (uint32_t) flag_value, at::cuda::getCurrentCUDAStream());
    } else {
        zc::post(poster_, p, (uint32_t) flag_value, at::cuda::getCurrentCUDAStream(), chain,
                 signal);
    }
}

void Poster::post_xfers(int64_t chunks, const std::vector<std::vector<int64_t>> &xfers,
                        int64_t poll_ref, bool poll_ge, int64_t flag_value, bool defer,
                        Poster *pair, int64_t epoch_word, int64_t bank_bytes, int64_t epoch_floor) {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(!deferred_ && !deferred_xfers_, "this poster holds a deferred post");
    PRIMUS_TURBO_CHECK(!(defer && pair), "a deferred post cannot take a pair");
    PRIMUS_TURBO_CHECK(pair == nullptr || (pair != this && pair->deferred_xfers_ && pair->poster_),
                       "pair: another poster holding a deferred xfer post");
    PRIMUS_TURBO_CHECK(xfers.size() <= (size_t) zc::kMaxXfers, "at most ", zc::kMaxXfers,
                       " xfers, got ", xfers.size());
    PRIMUS_TURBO_CHECK(poll_ref >= 0 && poll_ref < (1ll << 32) && flag_value >= 0 &&
                           flag_value < (1ll << 32) && chunks >= 1 && chunks <= zc::kMaxChunks,
                       "bad chunks, poll_ref or flag_value");
    zc::XferPost p{};
    p.num_xfers = (int) xfers.size();
    p.chunks    = (int) chunks;
    p.poll_ref  = (uint32_t) poll_ref;
    p.poll_ge   = poll_ge;
    p.epoch     = device_epoch(epoch_word, bank_bytes, epoch_floor);
    for (size_t x = 0; x < xfers.size(); x++) {
        const std::vector<int64_t> &v = xfers[x];
        PRIMUS_TURBO_CHECK(v.size() >= 6 && v.size() <= 6 + (size_t) zc::kMaxPeers,
                           "xfer is [src, dst, bytes, poll, poll_stride, nocopy, fence...], got ",
                           v.size(), " values");
        PRIMUS_TURBO_CHECK(v[2] >= 0 && v[4] >= 0 && v[4] < (1ll << 32),
                           "bad bytes or poll_stride");
        zc::Xfer &t   = p.x[x];
        t.src         = (uint64_t) v[0];
        t.dst         = (uint64_t) v[1];
        t.bytes       = (uint64_t) v[2];
        t.poll        = (uint64_t) v[3];
        t.poll_stride = (uint32_t) v[4];
        t.nocopy      = v[5] != 0;
        t.num_fences  = (int) v.size() - 6;
        for (int f = 0; f < t.num_fences; f++)
            t.fence[f] = (uint64_t) v[6 + f];
    }
    if (defer) {
        pending_xfers_  = p;
        pending_flag_   = (uint32_t) flag_value;
        deferred_xfers_ = true;
    } else if (pair != nullptr) {
        pair->deferred_xfers_ = false;
        zc::post_xfers_pair(pair->poster_, pair->pending_xfers_, pair->pending_flag_, poster_, p,
                            (uint32_t) flag_value, at::cuda::getCurrentCUDAStream());
    } else {
        zc::post_xfers(poster_, p, (uint32_t) flag_value, at::cuda::getCurrentCUDAStream());
    }
}

void reduce(int64_t own, int64_t bank, const at::Tensor &out, int64_t flags, int64_t epoch,
            int64_t slot_bytes, int64_t num_ranks, int64_t rank, int64_t chunks, int64_t num_blocks,
            int64_t epoch_word, int64_t bank_bytes, int64_t epoch_floor, int64_t done,
            int64_t tiles) {
    PRIMUS_TURBO_CHECK(out.is_cuda() && out.get_device() == at::cuda::current_device() &&
                           out.is_contiguous() &&
                           (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
                       "zero reduce: out must be a contiguous bf16 or fp32 tensor on the current "
                       "device");
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32) && slot_bytes >= 0, "bad epoch or slot");
    zc::ReduceArgs a{};
    a.own          = addr<void>(own);
    a.bank         = addr<void>(bank);
    a.out          = out.data_ptr();
    a.flags        = addr<uint64_t>(flags);
    a.epoch        = (uint64_t) epoch;
    a.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
    a.n            = (uint64_t) out.numel();
    a.slot_bytes   = (uint64_t) slot_bytes;
    a.R            = (int) num_ranks;
    a.rank         = (int) rank;
    a.chunks       = (int) chunks;
    a.dtype        = out.scalar_type() == at::kBFloat16 ? 0 : 1;
    a.num_blocks   = (int) num_blocks;
    a.done         = reinterpret_cast<uint64_t *>(done);
    a.tiles        = reinterpret_cast<uint64_t *>(tiles);
#ifdef PRIMUS_TURBO_ZERO_GFX1250
    zc::reduce(a, at::cuda::getCurrentCUDAStream());
#else
    PRIMUS_TURBO_ERROR(
        "zero reduce: gfx1250 only (csrc/kernels/zero/collective/gfx1250/zero_reduce.cu)");
#endif
}

void Poster::join() {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(!deferred_ && !deferred_xfers_, "join with a deferred post outstanding");
    zc::join(poster_, at::cuda::getCurrentCUDAStream());
}

void join_call(const std::vector<Poster *> &posters, int64_t epoch_word, int64_t epoch_floor,
               const std::vector<int64_t> &counters, const std::vector<int64_t> &counts) {
    PRIMUS_TURBO_CHECK(counters.size() == counts.size(), "one count per counter set");
    std::vector<zc::Poster *> ps;
    for (const Poster *p : posters) {
        PRIMUS_TURBO_CHECK(p != nullptr && p->poster_ != nullptr, "poster destroyed");
        PRIMUS_TURBO_CHECK(!p->deferred_ && !p->deferred_xfers_,
                           "join with a deferred post outstanding");
        ps.push_back(p->poster_);
    }
    std::vector<uint64_t *> cs;
    std::vector<int>        ns;
    for (size_t k = 0; k < counters.size(); k++) {
        cs.push_back(reinterpret_cast<uint64_t *>(counters[k]));
        ns.push_back((int) counts[k]);
    }
    zc::join_call(ps, reinterpret_cast<uint64_t *>(epoch_word), (uint64_t) epoch_floor, cs, ns,
                  at::cuda::getCurrentCUDAStream());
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

#endif // BUILD_ZERO_BACKEND
