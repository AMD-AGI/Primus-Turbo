/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The queue model of ZeroEP on gfx950 (MI355X). A rank's Q queues form groups of Qg, and a group
// serves its own set of the other ranks: the receivers of its dispatch rows and the sources whose
// combine partial rows it returns. KFD recommends one even SDMA engine per xGMI link, a kernel's
// doorbell does not start the queues of odd engines (ROCM-32598), and one engine fills a link, so
// rank r's group G = (g - r - 1) % NR serves rank g alone, its Qg queues on the engine KFD
// recommends for the link to g. With one rank, one group, serving nobody, keeps the queues' own
// arrivals. The queues signal their receivers with progress words as well as arrivals (below).
// Every architecture's queues.cuh defines the same names: num_groups, qg, group_of, qloc,
// group_sources, group_source, group_to, serves, meta_queue (device), queue_rows, make_queues
// (host). Included by ep/common.cuh, after Args.
#pragma once

#include <memory>
#include <vector>

#if !defined(PRIMUS_TURBO_ZERO_GFX950) && !defined(PRIMUS_TURBO_V2_TUNING)
#error "included by ep/common.cuh, for gfx950 or the fixed-slot V2 benchmark"
#endif

namespace primus_turbo::zero_ep {
namespace {

__host__ __device__ __forceinline__ int num_groups(int NR) {
    return NR > 1 ? NR - 1 : 1;
}
// Queues per group, the group of queue i and its index in the group.
__device__ __forceinline__ int qg(const Args &a) {
    return a.Qg;
}
__device__ __forceinline__ int group_of(const Args &a, int i) {
    return i / a.Qg;
}
__device__ __forceinline__ int qloc(const Args &a, int i) {
    return i % a.Qg;
}
// Sources in the list of a group (combine): its one rank.
__host__ __device__ __forceinline__ int group_sources(int NR) {
    return NR > 1 ? 1 : 0;
}
// Source j = 1 .. group_sources of the list of rank r's group G (combine): the rank G serves.
__device__ __forceinline__ int group_source(const Args &a, int r, int G, int /* j */) {
    return kV2Layout ? G + (G >= r) : (r + 1 + G) % a.NR;
}
// The group of rank r serving rank g != r.
__device__ __forceinline__ int group_to(const Args &a, int r, int g) {
    return kV2Layout ? g - (g > r) : (g - r - 1 + a.NR) % a.NR;
}
// Whether queue i of rank r sends rows to / returns partial rows of rank g.
__device__ __forceinline__ bool serves(const Args &a, int r, int i, int g) {
    return g != r && group_to(a, r, g) == group_of(a, i);
}
// The rank queue i of rank r serves (r itself with one rank).
__device__ __forceinline__ int peer_of(const Args &a, int r, int i) {
    return group_source(a, r, i / a.Qg, 1);
}
// The queue of rank r that copies r's routing metadata to rank g: the first of the group serving g.
__device__ __forceinline__ int meta_queue(const Args &a, int r, int g) {
    return group_to(a, r, g) * a.Qg;
}

// Progress words, in a staging buffer's signals (kStagingProgress): a queue FENCEs
// progress_gen(sgen) | tokens walked into its receiver's word of (me, queue) as it sends
// (ep/gfx950/post.cuh), and the receiver's wait copies a token's row once its queue walked past it
// (ep/gfx950/expand.cuh).
// A progress word: the low byte of the staging generation, then the tokens walked (< 2^22).
constexpr uint32_t                           kGenMask = 0xff000000u;
__host__ __device__ __forceinline__ uint32_t progress_gen(uint64_t sgen) {
    return (uint32_t) (sgen & 0xff) << 24;
}
// (Source me, queue i)'s progress word in rank g's signals; this rank's,
// [kMaxRanks][kMaxQueues].
__device__ __forceinline__ uint64_t progress_peer(const Args &a, int g, int i) {
    return a.ssig_peer[g] + kStagingProgress + ((uint64_t) a.me * kMaxQueues + i) * 4;
}
__device__ __forceinline__ const uint32_t *progress_of(const Args &a) {
    return (const uint32_t *) (a.ssig_peer[a.me] + kStagingProgress);
}

#ifndef PRIMUS_TURBO_V2_TUNING
// Packets one queue writes for one operation at most, which its ring has room for: a copy per
// token of its slice (a dispatch sends a token to the receiver once, a combine returns one partial
// row per token), plus the metadata and prob-gradient copies, FENCEs and arrival atomics.
inline uint64_t queue_rows(const Config &c) {
    return ((uint64_t) c.max_tokens + c.num_queues - 1) / c.num_queues + c.num_experts;
}
// The queues of this rank: those of group G on the even engine KFD recommends for the link to the
// rank G serves; engine 0 (PCIe) to a rank on this GPU or with one rank.
inline std::shared_ptr<QueuePool> make_queues(const Config &c, int device, const int *kfd_nodes,
                                              uint64_t ring_bytes) {
    const uint32_t node = kfd_node_of(device);
    PRIMUS_TURBO_CHECK(kfd_nodes && kfd_nodes[c.rank] == (int) node,
                       "gfx950 needs every rank's KFD node (this rank's is ", node, ")");
    std::vector<int> engines;
    for (int G = 0; G < num_groups(c.num_ranks); G++) {
        const int peer = (c.rank + 1 + G) % c.num_ranks;
        const int e    = peer == c.rank ? -1 : link_engine(node, kfd_nodes[peer]);
        for (int j = 0; j < c.num_queues; j++)
            engines.push_back(e < 0 ? 0 : e);
    }
    return queue_pool("zero_ep", device, engines, ring_bytes);
}

#endif
} // namespace
} // namespace primus_turbo::zero_ep
