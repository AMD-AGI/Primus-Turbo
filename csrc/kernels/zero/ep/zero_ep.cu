/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// ZeroEP: MoE expert-parallel dispatch and combine whose rows move on the SDMA copy engines, with
// the packets written by the GPU. One source for gfx1250 (MI455X) and gfx950 (MI355X): what the two
// do differently is in per-architecture files, the rest is shared. It is one translation unit, this
// file and the headers it includes:
//   primus_turbo/zero_ep.h the API (csrc/include)
//   ep/zero_ep.cu          this file: the design, the Engine (buffers, queues) and the launches
//   ep/common.cuh          constants, layouts, Args, control words, generations, block scan
//   ep/dispatch.cuh        route; post (count matrix, overflow); the wait's local copy
//   ep/wait.cuh            wait_kernel (expand), counts, permuted probs
//   ep/combine.cuh         combine reduce and post, combine final
//   ep/placed.cuh          placed transfers and combines (layout, join, combine for a fused GEMM)
//   ep/<arch>/tuning.cuh   every tuning knob of the architecture: block sizes, CU shares, steps
//   ep/<arch>/queues.cuh   the queue model (which queues serve which ranks) and queue creation
//   ep/<arch>/post.cuh     how a queue sends its rows and signals them (dispatch, replay)
//   ep/gfx1250/post_placed.cuh  the same for a placed dispatch or replay
//   ep/<arch>/expand.cuh   how the wait finds the rows that landed and copies them out
//   common/arch/arch.cuh, common/arch/<arch>/arch.cuh, common/sdma/<arch>/packets.cuh:
//                          wave width, waits, cache behavior, SDMA packets
// A change under ep/<arch>/ or common/*/<arch>/ affects that architecture only; a change to a
// shared file affects both (gfx1250 is tested on MI455X, gfx950 on MI355X). Tuning starts from
// ep/<arch>/tuning.cuh: latency and CU time from the ZeroEP op benches.
//
// Buffers. A dispatch uses a routing buffer (its count matrix, token lists and combine metadata,
// kept until its backward is done) and a staging buffer (cap rows where the other ranks' rows land,
// and their arrival counters; free again once the wait copied the rows out); a replay uses a
// staging buffer and the routing buffer of its dispatch. The host picks the same buffers on every
// rank, and a buffer's generation counts its uses from 1. Using generation n of a buffer needs
// every rank to have released generation n - 1 (release_kernel writes n - 1 into that rank's word
// of the buffer on every rank), so a buffer is never written while some rank still reads its
// previous use.
//
// Per dispatch (epoch e, routing generation rgen, staging generation sgen), one kernel on the
// caller's stream:
//   route  token-parallel: claim a position per (token, expert); the last block to claim waits
//          until every rank released rgen - 1 of the routing buffer and sgen - 1 of the staging
//          buffer, then stores this rank's per-expert counts into the count matrix of every rank
//          (word = e << 32 | count). Then every block records its tokens in the experts' lists.
//   post   one block per SDMA queue: wait for the whole count matrix, place this rank's rows of
//          each expert in the receiver's layout (experts in order, sources stacked in rank order
//          inside an expert), wait for route's lists and metadata, write the rows the queue carries
//          as COPY_LINEAR into the receivers' staging buffers, then one ATOMIC add per receiver it
//          serves into the staging buffer's word of (me, queue) there, and one into its own here
//          (ep/<arch>/post.cuh: which rows a queue carries, in what order, and how a receiver
//          knows it may copy them before the arrival).
// A token's row goes to another rank once, to its first entry there; the rows a rank sends to
// itself are not packets. When some receiver would get more than cap rows, every rank sees it in
// the same count matrix: no rank sends a row, the arrivals still go out, and the epoch's routing
// buffer is marked overflowed (rovf), so its wait reports no rows, its combine sums nothing and
// every output is zero.
//
// Post's block 0 also stores e << 32 | the rows this rank receives (0 after an overflow) into the
// routing buffer's word in host-coherent memory once it has the count matrix: the host sizes the
// wait's out from it (received_rows) without syncing the stream.
// wait writes the caller's out ([rows][row], in the layout above): the local copy (a kernel before
// wait_kernel, or its last blocks: kFuseLocalCopyTokens) copies this rank's rows to itself from x,
// and the expand blocks of wait_kernel (after the first) copy every row from another rank, as it
// lands, from the staging buffer into all of the token's entries in out (ep/<arch>/expand.cuh).
// wait spins until the staging buffer's word of every (source, queue) holds sgen: one arrival per
// use, exact because generation sgen + 1 cannot post before every rank released sgen. The staging
// buffer is released right after the wait.
//
// Route also stores (expert << 22 | position, prob) of every (token, k) in this rank's part of the
// routing buffer's shared block (after the lists, so off the path to the first rows), the
// publishing block sends the token count to every rank, and queue meta_queue(me, g) copies the
// metadata to rank g ahead of its arrival there. wait keeps the token counts, the row of
// position 0 and the rows of every (source, local expert), in the routing buffer.
// Combines are numbered c = 1, 2, ... in issue order and use the combine buffers of c & 1; the
// partial rows of c may be written once every rank finished combine c - 2 (cdone), which the last
// block of each final publishes. Combine c, two kernels:
//   reduce  token-parallel over every source s: from s's metadata, add the prob-weighted expert
//   + post  outputs of this rank's experts into one bf16 row per (s, token), into the combine
//           receive buffer for s == me and into the partial buffer otherwise, then tag the token
//           with c. In the same kernel, one block per SDMA queue: a group of queues has the tokens
//           of the sources it serves as one list (group_sources: gfx1250 every other rank from
//           me + 1 on, gfx950 its one rank) and each queue copies the partial rows of its slice of
//           it (one source or two) as reduce tags them, the runs of tokens that went to this rank,
//           to the source's combine receive buffer (row [me][token]), a doorbell per step; after a
//           source, a FENCE writes c into its word of (me, queue). The reduce blocks take the
//           queues' slices interleaved, so every queue has rows to send early.
//   final   per block, wait for the words of the queues of every other rank whose slices hold
//           its tokens, add the partial rows of the ranks each token went to.
// The combine receive buffer is uncached, so final reads what the engines wrote.
//
// Backward. A replay (a later epoch over the routing buffer of an unreleased dispatch) runs post
// alone: rows of a [T][H] gradient go through a staging buffer to the rows of its wait's out where
// the dispatch's wait put the same (token, k). Its wait reads the dispatch's counts. A combine over
// the replay reduces the expert-input gradients into the token gradients, and with the
// permuted-prob gradients also sends each (token, k)'s back to the source (after its rows, before
// the arrival word).
//
// The control words carry the epoch or generation they belong to; one ahead of what a reader
// expects means a buffer was reused under it, and traps.

#include "kernels/zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include "primus_turbo/zero_ep.h"

#include "kernels/zero/ep/combine.cuh"
#include "kernels/zero/ep/common.cuh"
#include "kernels/zero/ep/dispatch.cuh"
#include "kernels/zero/ep/placed.cuh"
#include "kernels/zero/ep/wait.cuh"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

namespace primus_turbo::zero_ep {

class Engine {
public:
    // A routing buffer: its shared block on every rank, its local state, and (host side) the
    // generation and epoch of its latest dispatch.
    struct RoutingBuffer {
        uint64_t  ctrl[kMaxRanks] = {};
        uint8_t  *local           = nullptr;
        uint64_t *rows            = nullptr; // host-coherent: epoch << 32 | rows received
        uint64_t  gen = 0, epoch = 0;
        int       tokens = 0;
    };
    // A staging buffer: its rows and signals on every rank, and its latest generation.
    struct StagingBuffer {
        uint64_t recv[kMaxRanks] = {}, sig[kMaxRanks] = {};
        uint64_t gen = 0;
    };

    Engine(const Config &c, const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs, uint64_t part,
           const int *kfd_nodes)
        : cfg(c), L(c.num_ranks, c.num_experts, c.max_tokens, c.num_topk),
          LL(c.num_ranks, c.num_experts, c.max_tokens) {
        PRIMUS_TURBO_CHECK(c.num_ranks >= 1 && c.num_ranks <= kMaxRanks, "num_ranks ", c.num_ranks);
        PRIMUS_TURBO_CHECK(c.max_tokens < (1 << kPosBits) && c.row_bytes % 16 == 0 && crecv_ptrs &&
                               cctrl_ptrs && part,
                           "needs max_tokens < 2^22, row_bytes % 16 == 0 and the combine buffers");
        PRIMUS_TURBO_CHECK(c.capacity > 0, "capacity ", c.capacity);
        PRIMUS_TURBO_CHECK(c.num_experts <= kMaxExperts && c.num_experts % c.num_ranks == 0,
                           "num_experts ", c.num_experts);
        PRIMUS_TURBO_CHECK(c.num_topk >= 1 && c.num_topk <= kMaxTopk, "num_topk ", c.num_topk);
        // num_queues per group of queues (gfx1250: one group; gfx950: one per other rank).
        const int groups = num_groups(c.num_ranks), Q = c.num_queues * groups;
        PRIMUS_TURBO_CHECK(c.num_queues >= 1 && Q <= kMaxQueues, "num_queues ", c.num_queues, " x ",
                           groups, " groups of queues: at most ", kMaxQueues, " queues per rank");
        PRIMUS_TURBO_CHECK(c.row_bytes > 0 && c.row_bytes <= (1 << 30), "row_bytes ", c.row_bytes);
        int device;
        PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
        PRIMUS_TURBO_CHECK_HIP(
            hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, device));
        // Room for one epoch of one queue.
        const uint64_t ring_bytes = std::max<uint64_t>(
            4ull << 20, 1ull << (64 - __builtin_clzll(queue_rows(c) * kCopyDwords * 8)));
        // The engines of a device (gfx1250: of a process group) share their SDMA queues: they post
        // in one stream order, so the write pointer of each queue advances in order.
        pool = make_queues(c, device, kfd_nodes, ring_bytes);
        a.dq = pool->dq;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.cnt, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.cnt, 0, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.listed, 2 * sizeof(uint64_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.listed, 0, 2 * sizeof(uint64_t)));
        a.stored = a.listed + 1;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.overflow, sizeof(int)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.overflow, 0, sizeof(int)));
        a.L = L;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.hits, (size_t) c.num_ranks * c.max_tokens * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.hits, 0, (size_t) c.num_ranks * c.max_tokens * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.fdone, sizeof(uint32_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.fdone, 0, sizeof(uint32_t)));
        a.crecv = crecv_ptrs[c.rank], a.part = part;
        for (int g = 0; g < c.num_ranks; g++)
            a.crecv_peer[g] = crecv_ptrs[g], a.cctrl_peer[g] = cctrl_ptrs[g];
        a.Q = Q, a.Qg = Q / groups, a.me = c.rank, a.NR = c.num_ranks, a.E = c.num_experts;
        a.El = c.num_experts / c.num_ranks, a.K = c.num_topk, a.Tmax = c.max_tokens;
        a.row = (uint32_t) c.row_bytes, a.cap = c.capacity;
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }

    ~Engine() {
        (void) hipDeviceSynchronize();
        (void) hipFree(a.cnt);
        (void) hipFree(a.listed);
        (void) hipFree(a.overflow);
        (void) hipFree(a.hits);
        (void) hipFree(a.fdone);
        for (uint8_t *p : local_chunks)
            (void) hipFree(p);
        for (uint64_t *p : rows_chunks)
            (void) hipHostFree(p);
    }

    void add_routing(int count, const uint64_t *ctrl_ptrs) {
        PRIMUS_TURBO_CHECK(count > 0, "count ", count);
        uint8_t *local;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&local, (size_t) count * LL.bytes));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(local, 0, (size_t) count * LL.bytes));
        local_chunks.push_back(local);
        uint64_t *rows;
        PRIMUS_TURBO_CHECK_HIP(hipHostMalloc((void **) &rows, (size_t) count * sizeof(uint64_t),
                                             hipHostMallocCoherent));
        std::memset(rows, 0, (size_t) count * sizeof(uint64_t));
        rows_chunks.push_back(rows);
        for (int j = 0; j < count; j++) {
            RoutingBuffer r;
            for (int g = 0; g < cfg.num_ranks; g++)
                r.ctrl[g] = ctrl_ptrs[g] + (uint64_t) j * L.bytes;
            r.local = local + (size_t) j * LL.bytes;
            r.rows  = rows + j;
            routings.push_back(r);
        }
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }

    void add_staging(int count, const uint64_t *recv_ptrs, const uint64_t *sig_ptrs) {
        PRIMUS_TURBO_CHECK(count > 0, "count ", count);
        for (int j = 0; j < count; j++) {
            StagingBuffer p;
            for (int g = 0; g < cfg.num_ranks; g++) {
                p.recv[g] = recv_ptrs[g] + (uint64_t) j * cfg.capacity * cfg.row_bytes;
                p.sig[g]  = sig_ptrs[g] + (uint64_t) j * kStagingSignal;
            }
            stagings.push_back(p);
        }
    }

    RoutingBuffer &routing(Buffer s) {
        PRIMUS_TURBO_CHECK(s.index >= 0 && s.index < (int) routings.size(), "routing buffer ",
                           s.index, " of ", routings.size());
        return routings[s.index];
    }
    StagingBuffer &staging(Buffer s) {
        PRIMUS_TURBO_CHECK(s.index >= 0 && s.index < (int) stagings.size(), "staging buffer ",
                           s.index, " of ", stagings.size());
        return stagings[s.index];
    }
    // The routing buffer of the dispatch route_epoch, still at generation s.gen.
    RoutingBuffer &routed_by(Buffer s, uint64_t route_epoch) {
        RoutingBuffer &r = routing(s);
        PRIMUS_TURBO_CHECK(r.gen == s.gen && r.epoch == route_epoch, "routing buffer ", s.index,
                           " holds generation ", r.gen, " (epoch ", r.epoch, "), not ", s.gen,
                           " (epoch ", route_epoch, ")");
        return r;
    }

    // Args over routing buffer r and, unless p.index < 0, staging buffer p.
    Args bind(Buffer r, Buffer p) {
        Args                 x  = a;
        const RoutingBuffer &rs = routing(r);
        x.rgen                  = r.gen;
        for (int g = 0; g < cfg.num_ranks; g++)
            x.ctrl_peer[g] = rs.ctrl[g];
        x.idx       = (uint32_t *) (rs.local + LL.idx);
        x.cbase     = (uint32_t *) (rs.local + LL.cbase);
        x.ccnt      = (uint32_t *) (rs.local + LL.ccnt);
        x.ctok      = (uint32_t *) (rs.local + LL.ctok);
        x.ready     = (uint64_t *) (rs.local + LL.ready);
        x.rovf      = (uint32_t *) (rs.local + LL.rovf);
        x.rows_host = rs.rows;
        if (p.index >= 0) {
            const StagingBuffer &ps = staging(p);
            x.sgen                  = p.gen;
            for (int g = 0; g < cfg.num_ranks; g++)
                x.stage_peer[g] = ps.recv[g], x.ssig_peer[g] = ps.sig[g];
        }
        return x;
    }

    Config        cfg;
    RoutingLayout L;
    LocalLayout   LL;
    Args          a{};
    uint64_t      routed = 0;
    uint64_t      posted = 0, finished = 0; // last combine posted and finished
    int           num_cus = 1;
    decltype(make_queues(Config{}, 0, nullptr, 0)) pool; // a QueuePool (gfx950) or Lease
    std::vector<RoutingBuffer>                     routings;
    std::vector<StagingBuffer>                     stagings;
    std::vector<uint8_t *>                         local_chunks;
    std::vector<uint64_t *>                        rows_chunks;
};

namespace {

int local_copy_blocks(const Engine *engine, uint64_t max_rows) {
    const uint64_t grid = std::min<uint64_t>(local_copy_cus(engine->num_cus),
                                             (max_rows + kWaitWaves - 1) / kWaitWaves);
    return (int) std::max<uint64_t>(1, grid);
}

template <int R = 1>
void launch_combine_final(const Args &a, int nb, uint4 *out, int T, hipStream_t stream) {
    if constexpr (R < kMaxRanks) {
        if (a.NR != R)
            return launch_combine_final<R + 1>(a, nb, out, T, stream);
    }
    combine_final_kernel<R><<<nb, kFinalThreads, 0, stream>>>(a, out, T);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

} // namespace

size_t routing_buffer_bytes(int num_ranks, int num_experts, int max_tokens, int num_topk) {
    return RoutingLayout(num_ranks, num_experts, max_tokens, num_topk).bytes;
}

size_t staging_signal_bytes() {
    return kStagingSignal;
}

size_t combine_ctrl_bytes() {
    return kCombineCtrl;
}

Engine *create(const Config &config, const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs,
               uint64_t part, const int *kfd_nodes) {
    return new Engine(config, crecv_ptrs, cctrl_ptrs, part, kfd_nodes);
}

int kfd_node(int device) {
    return (int) kfd_node_of(device);
}

const char *arch() {
    return zero_arch::kArchName;
}

bool rows_uncached() {
    return zero_arch::kGfx950;
}

int lane_queues() {
    if (zero_arch::kGfx950)
        return kMaxQueues;
    int device;
    PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
    return Registry::of(device).lane_of("zero_ep/").size;
}

void destroy(Engine *engine) {
    delete engine;
}

void add_routing_buffers(Engine *engine, int count, const uint64_t *ctrl_ptrs) {
    engine->add_routing(count, ctrl_ptrs);
}

void add_staging_buffers(Engine *engine, int count, const uint64_t *recv_ptrs,
                         const uint64_t *signal_ptrs) {
    engine->add_staging(count, recv_ptrs, signal_ptrs);
}

void reset_staging_buffers(Engine *engine, int64_t capacity) {
    PRIMUS_TURBO_CHECK(capacity > 0, "capacity ", capacity);
    PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    engine->stagings.clear();
    engine->cfg.capacity = engine->a.cap = capacity;
}

int num_routing_buffers(const Engine *engine) {
    return (int) engine->routings.size();
}

int num_staging_buffers(const Engine *engine) {
    return (int) engine->stagings.size();
}

namespace {

void check_chunks(int chunks, bool needed) {
    PRIMUS_TURBO_CHECK(chunks >= (needed ? 1 : 0) && chunks <= kMaxChunks, "chunks ", chunks,
                       ": at most ", kMaxChunks);
    PRIMUS_TURBO_CHECK(chunks == 0 || !zero_arch::kGfx950, "placed transfers need gfx1250");
}

} // namespace

void dispatch(Engine *engine, Buffer routing, Buffer staging, const int64_t *topk_idx,
              const float *probs, const void *x, int num_tokens, uint64_t epoch, hipStream_t stream,
              int chunks) {
    check_chunks(chunks, false);
    PRIMUS_TURBO_CHECK(num_tokens >= 0 && num_tokens <= engine->cfg.max_tokens, "num_tokens ",
                       num_tokens, " > max_tokens ", engine->cfg.max_tokens);
    PRIMUS_TURBO_CHECK(epoch >= 1 && epoch < (1ull << 32), "epoch ", epoch);
    PRIMUS_TURBO_CHECK(probs || num_tokens == 0, "a dispatch needs the probs");
    Engine::RoutingBuffer &rs = engine->routing(routing);
    Engine::StagingBuffer &ps = engine->staging(staging);
    PRIMUS_TURBO_CHECK(routing.gen == rs.gen + 1 && staging.gen == ps.gen + 1 && epoch > rs.epoch,
                       "a dispatch takes the next generation of each buffer");
    rs.gen = routing.gen, rs.epoch = epoch, rs.tokens = num_tokens;
    ps.gen  = staging.gen;
    Args a  = engine->bind(routing, staging);
    a.topk  = topk_idx;
    a.probs = probs;
    a.src   = (uint64_t) x;
    a.T     = num_tokens;
    a.epoch = a.rtag = epoch;
    a.C              = chunks;
    a.cu_local       = chunks > 0;
    const int nb     = std::max(1, (num_tokens + kThreads - 1) / kThreads);
    a.routed         = engine->routed += nb;
    order(*engine->pool, stream);
    dispatch_kernel<<<std::max(nb, a.Q), kThreads, 0, stream>>>(a, nb);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    // The own rows of a placed dispatch, which its queues skip as a replay's with cu_local: the
    // GEMM after this on the stream is gated on the rows the engines deliver.
    if (a.cu_local) {
        a.out = a.stage_peer[a.me];
        local_copy_kernel<<<local_copy_blocks(engine, (uint64_t) num_tokens * a.K), kWaitThreads, 0,
                            stream>>>(a);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    }
}

void replay(Engine *engine, Buffer routing, Buffer staging, const void *x, int num_tokens,
            uint64_t epoch, uint64_t route_epoch, hipStream_t stream, int chunks, bool cu_local) {
    check_chunks(chunks, false);
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    Engine::StagingBuffer       &ps = engine->staging(staging);
    PRIMUS_TURBO_CHECK(num_tokens == rs.tokens, "a replay of ", route_epoch, " moves ", rs.tokens,
                       " rows, got ", num_tokens);
    PRIMUS_TURBO_CHECK(epoch > route_epoch && epoch < (1ull << 32), "epoch ", epoch);
    PRIMUS_TURBO_CHECK(staging.gen == ps.gen + 1,
                       "a replay takes the next generation of its staging buffer");
    ps.gen     = staging.gen;
    Args a     = engine->bind(routing, staging);
    a.src      = (uint64_t) x;
    a.T        = num_tokens;
    a.epoch    = epoch;
    a.rtag     = route_epoch;
    a.replay   = 1;
    a.C        = chunks;
    a.cu_local = chunks > 0 && cu_local;
    order(*engine->pool, stream);
    replay_kernel<<<a.Q, kThreads, 0, stream>>>(a);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    // The own rows of a placed replay with cu_local, which its queues skip: into the staging rows
    // here, so the GEMM after this on the stream reads them complete.
    if (a.cu_local) {
        a.out = a.stage_peer[a.me];
        local_copy_kernel<<<local_copy_blocks(engine, (uint64_t) num_tokens * a.K), kWaitThreads, 0,
                            stream>>>(a);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    }
}

void wait(Engine *engine, Buffer routing, Buffer staging, uint64_t epoch, uint64_t route_epoch,
          int64_t *group_lens, int64_t *group_offs, void *out, const void *x, hipStream_t stream) {
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(engine->staging(staging).gen == staging.gen, "staging buffer ",
                       staging.index, " moved on from generation ", staging.gen);
    PRIMUS_TURBO_CHECK(epoch >= route_epoch, "epoch ", epoch, " of ", route_epoch);
    Args a   = engine->bind(routing, staging);
    a.epoch  = epoch;
    a.rtag   = route_epoch;
    a.replay = epoch != route_epoch;
    a.src    = (uint64_t) x;
    a.out    = (uint64_t) out;
    PRIMUS_TURBO_CHECK((x || rs.tokens == 0) && a.src % 16 == 0 && a.out % 16 == 0,
                       "wait needs x and out, 16-byte aligned");
    const int  nl   = local_copy_blocks(engine, (uint64_t) rs.tokens * a.K);
    const bool fuse = kFuseLocalCopyTokens > 0 && rs.tokens <= kFuseLocalCopyTokens;
    if (!fuse) {
        local_copy_kernel<<<nl, kWaitThreads, 0, stream>>>(a);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    }
    // The expand blocks stay resident while rows land: on wait_expand_cus of the CUs (tuning).
    const int64_t items = (int64_t) (a.NR - 1) * a.Tmax;
    const int64_t cus   = wait_expand_cus(engine->num_cus);
    const int     nx =
        a.NR > 1 ? (int) std::min<int64_t>(cus, (items + kWaitWaves - 1) / kWaitWaves) : 0;
    wait_kernel<<<1 + nx + (fuse ? nl : 0), kWaitThreads, 0, stream>>>(a, staging.gen, group_lens,
                                                                       group_offs, nx);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

int64_t received_rows(Engine *engine, Buffer routing, uint64_t route_epoch) {
    const uint64_t *word = engine->routed_by(routing, route_epoch).rows;
    uint64_t        v;
    while (((v = __atomic_load_n(word, __ATOMIC_ACQUIRE)) >> 32) < route_epoch) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    PRIMUS_TURBO_CHECK(v >> 32 == route_epoch, "routing buffer ", routing.index, " reused under ",
                       "the wait of epoch ", route_epoch);
    return (int64_t) (uint32_t) v;
}

void permuted_probs(Engine *engine, Buffer routing, uint64_t route_epoch, float *out,
                    hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    Args a  = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    const dim3 grid((a.Tmax * a.K + kThreads - 1) / kThreads, a.NR);
    permuted_probs_kernel<<<grid, kThreads, 0, stream>>>(a, out);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void combine_post(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq, const void *y,
                  bool weighted, const float *grad_permuted_probs, hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(seq == engine->posted + 1 && engine->finished == engine->posted &&
                           seq < (1ull << 31),
                       "combine ", seq, " out of order (last posted ", engine->posted,
                       ", finished ", engine->finished, ")");
    engine->posted = seq;
    Args a         = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.cseq           = seq;
    a.weighted       = weighted;
    a.gpp            = grad_permuted_probs;
    const int nq     = a.NR > 1 ? a.Q : 0;
    const int nb = nq * (1 + reduce_chunks(a.NR, a.Q, a.Tmax)) + (a.Tmax + kRedTok - 1) / kRedTok;
    order(*engine->pool, stream);
    combine_kernel<<<nb, kThreads, 0, stream>>>(a, (const uint4 *) y);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void combine_final(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                   int num_tokens, void *out, float *grad_probs, hipStream_t stream) {
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(num_tokens == rs.tokens, "combine of ", route_epoch, " returns ", rs.tokens,
                       " tokens, got room for ", num_tokens);
    PRIMUS_TURBO_CHECK(seq == engine->posted && engine->finished + 1 == seq, "combine_final ", seq,
                       " without its combine_post (last posted ", engine->posted, ")");
    engine->finished = seq;
    Args a           = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.cseq           = seq;
    a.gprobs         = grad_probs;
    int nb           = std::max(1, (num_tokens + kFinalTok - 1) / kFinalTok);
    if (kFinalLoops)
        nb = std::min(nb, final_cus(engine->num_cus));
    launch_combine_final(a, nb, (uint4 *) out, num_tokens, stream);
}

void combine(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq, const void *y,
             int num_tokens, void *out, bool weighted, const float *grad_permuted_probs,
             float *grad_probs, hipStream_t stream) {
    combine_post(engine, routing, route_epoch, seq, y, weighted, grad_permuted_probs, stream);
    combine_final(engine, routing, route_epoch, seq, num_tokens, out, grad_probs, stream);
}

size_t staging_chunk_offset() {
    return kStagingChunks;
}

void placed_layout(Engine *engine, Buffer routing, uint64_t route_epoch, int chunks,
                   int64_t *group_lens, int64_t *group_offs, int32_t *tiles, int32_t *info,
                   int max_tiles, hipStream_t stream) {
    check_chunks(chunks, true);
    engine->routed_by(routing, route_epoch);
    const int64_t need = (engine->cfg.capacity + kTileM - 1) / kTileM + engine->a.El;
    PRIMUS_TURBO_CHECK(max_tiles >= need && (uint64_t) tiles % 16 == 0, "placed_layout needs ",
                       need, " 16-byte aligned tiles, got ", max_tiles);
    Args a  = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.C              = chunks;
    layout_kernel<<<1, kThreads, 0, stream>>>(a, group_lens, group_offs, (uint4 *) tiles, info,
                                              max_tiles);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void placed_join(Engine *engine, Buffer routing, Buffer staging, uint64_t epoch,
                 uint64_t route_epoch, float *permuted_probs, int32_t *inv, hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(engine->staging(staging).gen == staging.gen, "staging buffer ",
                       staging.index, " moved on from generation ", staging.gen);
    PRIMUS_TURBO_CHECK(epoch >= route_epoch, "epoch ", epoch, " of ", route_epoch);
    const bool rows = permuted_probs || inv;
    PRIMUS_TURBO_CHECK(!rows || epoch == route_epoch,
                       "permuted probs and inv come from the join of a dispatch");
    Args a   = engine->bind(routing, staging);
    a.epoch  = epoch;
    a.rtag   = route_epoch;
    a.replay = epoch != route_epoch;
    const dim3 grid(rows ? (a.Tmax * a.K + kThreads - 1) / kThreads : 1, a.NR);
    join_kernel<<<grid, kThreads, 0, stream>>>(a, permuted_probs, (uint32_t *) inv);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void set_slot_buffers(Engine *engine, const uint64_t *slot_ptrs) {
    check_chunks(1, true);
    const Config &c = engine->cfg;
    PRIMUS_TURBO_CHECK((uint64_t) c.max_tokens * c.num_topk <= kSlotMask + 1ull,
                       "placed combines need max_tokens * topk <= 2^", kSlotBits);
    for (int g = 0; g < c.num_ranks; g++)
        engine->a.slot_peer[g] = slot_ptrs[g];
}

void placed_combine_post(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                         const void *y, const int32_t *tiles, const int32_t *info,
                         int64_t *counters, uint32_t target, const int32_t *inv,
                         const float *grad_permuted_probs, hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(engine->a.slot_peer[engine->a.me], "placed combines need set_slot_buffers");
    PRIMUS_TURBO_CHECK(seq == engine->posted + 1 && engine->finished == engine->posted &&
                           seq < (1ull << 31),
                       "combine ", seq, " out of order (last posted ", engine->posted,
                       ", finished ", engine->finished, ")");
    PRIMUS_TURBO_CHECK(tiles && info && inv && (uint64_t) tiles % 16 == 0,
                       "placed_combine_post needs tiles (16-byte aligned), info and inv");
    engine->posted = seq;
    Args a         = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.cseq           = seq;
    a.gpp            = grad_permuted_probs;
    a.inv            = (const uint32_t *) inv;
    if (grad_permuted_probs) {
        const int64_t nb = (engine->cfg.capacity + kThreads - 1) / kThreads;
        placed_pgrad_kernel<<<(int) nb, kThreads, 0, stream>>>(a, info);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    }
    order(*engine->pool, stream);
    placed_combine_kernel<<<a.Q, kThreads, 0, stream>>>(a, (uint64_t) y, (const uint4 *) tiles,
                                                        info, (uint64_t *) counters, target);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void placed_combine_final(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                          const void *y, int num_tokens, void *out, bool weighted,
                          float *grad_probs, hipStream_t stream) {
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(num_tokens == rs.tokens, "combine of ", route_epoch, " returns ", rs.tokens,
                       " tokens, got room for ", num_tokens);
    PRIMUS_TURBO_CHECK(seq == engine->posted && engine->finished + 1 == seq, "combine_final ", seq,
                       " without its combine_post (last posted ", engine->posted, ")");
    engine->finished = seq;
    Args a           = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.cseq           = seq;
    a.weighted       = weighted;
    a.gprobs         = grad_probs;
    const int nb     = std::max(1, (num_tokens + kFinalTok - 1) / kFinalTok);
    placed_combine_final_kernel<<<nb, kFinalThreads, 0, stream>>>(a, (uint4 *) out, num_tokens,
                                                                  (uint64_t) y);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void release(Engine *engine, const Buffer *routing, int num_routing, const Buffer *staging,
             int num_staging, hipStream_t stream) {
    const Config &c = engine->cfg;
    ReleaseArgs   r{};
    r.NR       = c.num_ranks;
    auto flush = [&]() {
        if (r.n == 0)
            return;
        release_kernel<<<1, kMaxRelease * kMaxRanks, 0, stream>>>(r);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
        r.n = 0;
    };
    auto add = [&](const uint64_t *words, uint64_t offset, uint64_t gen) {
        if (r.n == kMaxRelease)
            flush();
        for (int g = 0; g < c.num_ranks; g++)
            r.word[r.n][g] = words[g] + offset + (uint64_t) c.rank * kWordStride;
        r.value[r.n++] = gen;
    };
    for (int j = 0; j < num_routing; j++) {
        const Engine::RoutingBuffer &rs = engine->routing(routing[j]);
        PRIMUS_TURBO_CHECK(rs.gen == routing[j].gen, "release of routing buffer ", routing[j].index,
                           " generation ", routing[j].gen, ", which holds ", rs.gen);
        add(rs.ctrl, engine->L.rcons, rs.gen);
    }
    for (int j = 0; j < num_staging; j++) {
        const Engine::StagingBuffer &ps = engine->staging(staging[j]);
        PRIMUS_TURBO_CHECK(ps.gen == staging[j].gen, "release of staging buffer ", staging[j].index,
                           " generation ", staging[j].gen, ", which holds ", ps.gen);
        add(ps.sig, kStagingCons, ps.gen);
    }
    flush();
}

int *overflow_flag(Engine *engine) {
    return engine->a.overflow;
}

} // namespace primus_turbo::zero_ep

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
