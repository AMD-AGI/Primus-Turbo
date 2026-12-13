/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The queue model of ZeroEP on gfx1250 (MI455X). A rank's Q queues form groups of Qg, and a group
// serves its own set of the other ranks: the receivers of its dispatch rows and the sources whose
// combine partial rows it returns. KFD recommends all 16 SDMA engines for every xGMI link, so here
// one group of all Q queues serves every other rank, queue i on engine i % 8: the send engines of
// the queue registry (runtime/sdma/registry.cuh; the other 8 host queues that wait).
// Every architecture's queues.cuh defines the same names: num_groups, qg, group_of, qloc,
// group_sources, group_source, group_to, serves, meta_queue (device), queue_rows, make_queues
// (host). Included by ep/common.cuh, after Args.
#pragma once

#include <memory>
#include <vector>

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by ep/common.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

__host__ __device__ __forceinline__ int num_groups(int /* NR */) {
    return 1;
}
// Queues per group, the group of queue i and its index in the group.
__device__ __forceinline__ int qg(const Args &a) {
    return a.Q;
}
__device__ __forceinline__ int group_of(const Args &, int) {
    return 0;
}
__device__ __forceinline__ int qloc(const Args &, int i) {
    return i;
}
// Sources in the list of a group (combine): every other rank.
__host__ __device__ __forceinline__ int group_sources(int NR) {
    return NR - 1;
}
// Source j = 1 .. group_sources of the list of rank r's group G (combine), from r + 1 on.
__device__ __forceinline__ int group_source(const Args &a, int r, int /* G */, int j) {
    return (r + j) % a.NR;
}
// The group of rank r serving rank g != r.
__device__ __forceinline__ int group_to(const Args &, int, int) {
    return 0;
}
// Whether queue i of rank r sends rows to / returns partial rows of rank g.
__device__ __forceinline__ bool serves(const Args &, int r, int /* i */, int g) {
    return g != r;
}
// Dispatch: queue i of rank r walks the ranks from r + i on, so that at any time the queues spread
// over all receivers, and sends rows to the ones it serves. walk_rank: the rank at walk position w;
// walk_pos: the position of rank g.
__device__ __forceinline__ int walk_start(const Args &a, int r, int i) {
    return (r + i) % a.NR;
}
__device__ __forceinline__ int walk_rank(const Args &a, int r, int i, int w) {
    return (r + i + w) % a.NR;
}
__device__ __forceinline__ int walk_pos(const Args &a, int r, int i, int g) {
    return ((g - r - i) % a.NR + a.NR) % a.NR;
}
// The queue of rank r that copies r's routing metadata to rank g (with Q >= NR, the queue whose
// first receiver is g).
__device__ __forceinline__ int meta_queue(const Args &a, int r, int g) {
    return (g - r + a.NR) % a.NR % a.Q;
}
// A receiver copies a row out as the row lands, unless rows may share a cache line (one read before
// its neighbor landed would keep a stale copy of it).
__device__ __forceinline__ bool expands_early(const Args &a) {
    return a.row % 256 == 0;
}

// Rows one queue carries in an epoch at most, which its ring has room for: its share of every
// expert, plus the arrival atomics.
inline uint64_t queue_rows(const Config &c) {
    return (uint64_t) c.max_tokens * c.num_topk / c.num_queues + c.num_experts;
}
// The queues of this rank, queue i on send engine i % 8 (the KFD nodes are not needed): the context
// of the process group, shared by its engines.
inline std::shared_ptr<Lease> make_queues(const Config &c, int device, const int *,
                                          uint64_t ring_bytes) {
    Registry              &registry = Registry::of(device);
    const std::vector<int> send     = registry.class_engines(QueueClass::Send);
    std::vector<int>       engines;
    for (int i = 0; i < c.num_queues; i++)
        engines.push_back(send[i % send.size()]);
    return registry.shared(
        {"zero_ep/" + c.group, QueueClass::Send, std::move(engines), ring_bytes});
}

} // namespace
} // namespace primus_turbo::zero_ep
