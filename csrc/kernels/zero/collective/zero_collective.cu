/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The SDMA poster of the Zero* collective GEMMs, for gfx1250 and gfx950 alike (the packets, the
// engines' and CUs' memory ordering and the largest COPY_LINEAR come from runtime/*/<arch>/).
//
// One post: a kernel with one block per SDMA queue. Push and Xfer posts (zero_collective.h) differ
// only in their items (PushItems, XferItems: what item k of queue i moves). Block i writes the
// packets of its items:
//   [POLL_REGMEM poll == / >= poll_ref]               with a poll
//   COPY_LINEAR x ceil(bytes / kMaxCopyBytes)         src -> dst (none: a signal)
//   FENCE flag value -> fence, per fence
// then, if the post signals, a FENCE of its sequence number into done[i] (the completion signal
// join waits for), the write pointer and the doorbell. A signalling post gives every queue its done
// value, also without items, so join waits on all of them; a queue without packets whose engine
// has finished every earlier post gets it from the CU and is not rung (gfx1250: when done[i]
// already shows that; gfx950: Xfer posts, after the wait below).
//
// Ring space. gfx1250: the rptr convention of every queue user (runtime/sdma/ring.cuh reserve), so
// posts need no done FENCE of their own: only a call's last post signals (a chained post before it
// does not), and posts do not wait for the previous one's copies; a Poster's queues are its own and
// come drained (common/sdma/registry.cuh). gfx950: block i first waits until its engine finished
// the previous post (every post signals; a chained post, one of a call's pushes after its first,
// waits for the post before the call), so the ring is empty; a Poster that shares its pool with an
// earlier one starts after the constructor's device sync, which drains the earlier one's joined
// posts. Both: the host checks that one post fits the ring, and all of a call's chained posts
// together (their polls may wait for GEMMs behind the posts on the stream, so the ring must not
// fill up with them).
//
// Counters: the poll does not read the counter itself; the GEMM that bumps them runs after the post
// kernel on the stream. gfx950: the host tracks the absolute target (every call adds the same tile
// count per chunk) and polls for equality: the previous-post wait keeps the next post, and with it
// the next GEMM, behind every still-running poll, so a poll's equality target is not passed by a
// later call's bumps. gfx1250: the target is one call's bumps, polled for at least, and the call's
// join_call zeroes the counters behind its copies, so the targets need no host (a CUDA graph
// replays them). Flags raised by peers can be passed, hence at-least polls on them. Sources and
// counters of a call are free again after its join, which every Zero* op ends with.
//
// Epochs and post numbers (gfx1250, DeviceEpoch, Poster::seqs): as values from the host, until a
// CUDA graph captures a call; from then on the kernels read and move them on the device, each
// floored by the host's value, so the replays and the eager calls between them continue the
// numbering. The eager calls store neither (no device memory traffic on their way).
//
// CP join (gfx1250, ROCclr's GPU_STREAMOPS_CP_WAIT=1): join is one CP wait on the poster's signal
// (HSA signal memory, the only memory the CP wait takes), so no wave stays resident on a CU while
// the copies run (Zero research notes 04 R7, R8). Queue 0 of a signalling post, after its own done
// FENCE, polls until every other queue's done value has reached the post and then writes it into
// the signal: a CP wait costs ~3 us, too much for one per queue. Queue 0 is rung for every
// signalling post (no done value from the CU for it), and the numbering starts again before the
// unsigned compares of the polls and the CP wait could meet a wrapped value.
#include "kernels/zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include "primus_turbo/zero_collective.h"

#include "kernels/zero/common/sdma/registry.cuh"
#include "kernels/zero/common/sdma/ring.cuh"
#include "kernels/zero/common/sdma/sdma_queue.cuh"
#include "kernels/zero/common/sync/sys_sync.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <strings.h>
#include <type_traits>

namespace primus_turbo::zero_collective {

using namespace primus_turbo::sdma;

namespace {

constexpr int      kThreads      = 64;
constexpr uint64_t kMaxCopyBytes = kMaxCopyLinearBytes;
constexpr uint64_t kRingBytes    = 4ull << 20;
constexpr uint32_t kPollInterval = 0x10;

// A post of either kind on one poster; Items (PushItems, XferItems) lists each queue's items.
template <class Items> struct PostArgs {
    DeviceQueue *dq;
    uint32_t    *done;
    uint32_t    *seqs; // gfx1250: each queue's latest post number (see Poster::seqs); else nullptr
    uint32_t    *cp_signal; // CP join: the poster's signal; else nullptr
    int          Q;
    uint32_t     seq; // the post's number (a captured gfx1250 poster: at least, see Poster::seqs)
    bool         load_seq; // gfx1250: the poster was captured (Poster::captured)
    uint32_t     wait;     // gfx950: the post to wait for: seq - 1, or seq - 2 for a chained one
    bool         signal;   // end with the done FENCE (gfx950: always)
    uint32_t     flag;
    Items        items;
};

// Thread 0 of block i of a post: the dword where the block's `bytes` of packets start. gfx950:
// once the engine has finished post `wait` (done[i]), so the ring is empty; gfx1250: once they
// fit in the ring (rptr).
__device__ __forceinline__ uint64_t post_start(DeviceQueue &q, const uint32_t *done, uint32_t wait,
                                               uint64_t bytes) {
    if constexpr (zero_arch::kGfx950) {
        while (!reached(load_sys(done), wait))
            __builtin_amdgcn_s_sleep(8);
        return q.w / 4;
    } else {
        return reserve(q, bytes);
    }
}

// gfx1250, thread 0 of a signalling block without packets: if the engine has finished every
// earlier post on the queue (done already at seq - 1; a post that did not signal leaves it below),
// writes done = seq itself and returns true, so the queue is not rung; else the queue needs the
// done FENCE.
__device__ __forceinline__ bool store_done_if_idle(uint32_t *done, uint32_t seq) {
    if (!reached(load_sys(done), seq - 1))
        return false;
    store_sys(done, seq);
    return true;
}

// CP join, queue 0 of a signalling post, behind its done FENCE: a poll per other queue until its
// done value has reached seq, then seq into the poster's signal.
__host__ __device__ __forceinline__ uint64_t cp_tail_dwords(int Q) {
    return (uint64_t) (Q - 1) * kPollDwords + kFenceDwords;
}
__device__ __forceinline__ void put_cp_tail(uint32_t *ring, uint64_t at, uint64_t mask,
                                            const uint32_t *done, int Q, uint32_t seq,
                                            uint32_t *signal) {
    for (int j = 1; j < Q; j++, at += kPollDwords)
        put_poll_regmem(ring, at, mask, (uint64_t) (done + j), seq, ~0u, kPollGreaterEqual,
                        kPollInterval);
    put_fence(ring, at, mask, (uint64_t) signal, seq);
}

// Dwords of one piece's packets.
__host__ __device__ __forceinline__ uint64_t piece_dwords(bool poll, bool fence, uint32_t pieces) {
    return (poll ? kPollDwords : 0) + (uint64_t) pieces * kCopyDwords + (fence ? kFenceDwords : 0);
}

// The k-th piece (chunk c, peer j) of queue i.
__device__ __forceinline__ void piece_of(const Push &p, int i, int k, int Q, int &c, int &j) {
    if (p.per_link) {
        const int P = p.num_peers, r = (p.order_rot[i] - k % P) % P;
        c = k / P * P + (r < 0 ? r + P : r);
        j = i;
    } else {
        const int it = i + k * Q;
        c            = it / p.num_peers;
        j            = it % p.num_peers;
    }
}

__device__ __forceinline__ uint64_t block_start(const Push &p, int c) {
    return ((uint64_t) c * p.blocks + p.chunks - 1) / p.chunks;
}

// One item: [POLL poll] COPY_LINEAR x ceil(bytes / kMaxCopyBytes) src -> dst, then a FENCE into
// the item's fence f (f < num_fences; the Items say where) plus fence_off. An absent item (an
// empty Xfer piece) has no packets.
struct Item {
    bool     present;
    uint64_t src, dst, bytes;
    uint64_t poll; // 0: none
    int      num_fences;
    uint64_t fence_off;
    int      idx; // the Items' index of the item's fences
};

__host__ __device__ __forceinline__ uint64_t item_dwords(const Item &t) {
    if (!t.present)
        return 0;
    return (t.poll ? kPollDwords : 0) +
           (t.bytes + kMaxCopyBytes - 1) / kMaxCopyBytes * kCopyDwords +
           (uint64_t) t.num_fences * kFenceDwords;
}

// A Push's items: piece (j, c) to peer j. kUniform: every item has `dwords` dwords. kCuDone
// (gfx950): a queue without packets gets its done value from the CU instead of the done FENCE.
// kRelease: commit's release (see runtime/sdma/ring.cuh).
struct PushItems {
    static constexpr bool    kUniform = true;
    static constexpr bool    kCuDone  = false;
    static constexpr Release kRelease = Release::Engines;
    Push                     p;
    uint64_t                 dwords;

    __device__ int count(int i, int Q) const {
        const int total = p.num_peers * p.chunks;
        return p.per_link ? (i < p.num_peers ? p.chunks : 0)
                          : (total > i ? (total - i + Q - 1) / Q : 0);
    }
    __device__ Item item(int i, int k, int Q) const {
        int c, j;
        piece_of(p, i, k, Q, c, j);
        uint64_t off = c * p.chunk_bytes, bytes = p.chunk_bytes;
        if (p.blocks) {
            const uint64_t b0 = block_start(p, c);
            off               = b0 * p.chunk_bytes;
            bytes             = (block_start(p, c + 1) - b0) * p.chunk_bytes;
        }
        return {true,
                p.src[j] + off,
                p.dst[j] + off,
                bytes,
                p.poll[j] ? p.poll[j] + c * 8ull : 0,
                p.flag[0] != 0,
                c * 8ull,
                j};
    }
    __device__ uint64_t fence(const Item &t, int) const { return p.flag[t.idx]; }
};

constexpr int kMaxQueueItems = kMaxChunks * kMaxXfers;

// Piece c of xfer x of a post (absent when empty).
__host__ __device__ __forceinline__ Item xfer_item(const XferPost &p, int x, int c) {
    const Xfer &t = p.x[x];
    uint64_t    off, size;
    xfer_piece(t.bytes, p.chunks, c, off, size);
    return {size != 0,
            t.src + off,
            t.dst + off,
            t.nocopy ? 0 : size,
            t.poll ? t.poll + (uint64_t) c * t.poll_stride : 0,
            t.num_fences,
            8ull * c,
            x};
}

// An Xfer post's items: i, i + Q, ... of the chunk-major list.
struct XferItems {
    static constexpr bool    kUniform = false;
    static constexpr bool    kCuDone  = true;
    static constexpr Release kRelease = Release::System;
    XferPost                 p;

    __device__ int count(int i, int Q) const {
        const int total = p.num_xfers * p.chunks;
        return total > i ? (total - i + Q - 1) / Q : 0;
    }
    __device__ Item item(int i, int k, int Q) const {
        const int it = i + k * Q;
        return xfer_item(p, it % p.num_xfers, it / p.num_xfers);
    }
    __device__ uint64_t fence(const Item &t, int f) const { return p.x[t.idx].fence[f]; }
};

// A source or destination of a post in the call of epoch e (DeviceEpoch).
__device__ __forceinline__ uint64_t banked(uint64_t addr, const DeviceEpoch &d, uint64_t e) {
    return (addr & kBanked) ? (addr & ~kBanked) + (e & 1) * d.bank_bytes : addr;
}

// Block i of a post's kernel.
template <class Items> __device__ __forceinline__ void post_block(const PostArgs<Items> &a, int i) {
    __shared__ uint64_t start_dw, body_dw, call_epoch;
    __shared__ uint32_t at[Items::kUniform ? 1 : kMaxQueueItems + 1];
    __shared__ bool     stored;
    const Items        &items = a.items;
    const DeviceEpoch  &dev   = items.p.epoch;
    const bool          deve  = !zero_arch::kGfx950 && dev.word != nullptr;
    const int           n     = items.count(i, a.Q);
    const bool          tail  = a.signal && i == 0 && a.cp_signal != nullptr;
    const uint64_t      extra = (a.signal ? kFenceDwords : 0) + (tail ? cp_tail_dwords(a.Q) : 0);
    DeviceQueue        &q     = a.dq[i];
    if constexpr (!Items::kUniform) {
        for (int k = threadIdx.x; k < n; k += kThreads)
            at[k + 1] = (uint32_t) item_dwords(items.item(i, k, a.Q));
        __syncthreads();
    }
    uint32_t seq = a.seq;
    if (threadIdx.x == 0) {
        if constexpr (!zero_arch::kGfx950) {
            const uint64_t prev = deve ? load_sys(dev.word) : 0; // both loads in flight together
            if (a.load_seq) {
                const uint32_t next = load_sys(a.seqs + i) + 1;
                seq                 = reached(next, a.seq) ? next : a.seq;
                store_sys(a.seqs + i, seq);
            }
            call_epoch = prev + 1 > dev.floor ? prev + 1 : dev.floor;
        }
        uint64_t body;
        if constexpr (Items::kUniform) {
            body = (uint64_t) n * items.dwords;
        } else {
            uint32_t sum = 0;
            at[0]        = 0;
            for (int k = 1; k <= n; k++) {
                sum += at[k];
                at[k] = sum;
            }
            body = sum;
        }
        body_dw = body;
        if constexpr (zero_arch::kGfx950) {
            start_dw = post_start(q, a.done + i, a.wait, 0);
            stored   = Items::kCuDone && body == 0;
            if (stored)
                store_sys(a.done + i, a.seq);
        } else {
            stored = body == 0 && a.signal && !tail && store_done_if_idle(a.done + i, seq);
            if (!stored)
                start_dw = post_start(q, a.done + i, a.wait, (body + extra) * 4);
        }
    }
    __syncthreads();
    if (stored)
        return;
    const uint64_t s = start_dw, body = body_dw, mask = q.ring_bytes / 4 - 1;
    const uint64_t e        = deve ? call_epoch : 0;
    const uint32_t flag     = deve && a.flag == 0 ? (uint32_t) e : a.flag;
    const uint32_t poll_ref = deve && items.p.poll_ref == 0 ? (uint32_t) e : items.p.poll_ref;
    for (int k = threadIdx.x; k < n; k += kThreads) {
        Item t = items.item(i, k, a.Q);
        if (!t.present)
            continue;
        if (deve)
            t.src = banked(t.src, dev, e), t.dst = banked(t.dst, dev, e);
        uint64_t w = s;
        if constexpr (Items::kUniform)
            w += (uint64_t) k * items.dwords;
        else
            w += at[k];
        if (t.poll) {
            put_poll_regmem(q.ring, w, mask, t.poll, poll_ref, ~0u,
                            items.p.poll_ge ? kPollGreaterEqual : kPollEqual, kPollInterval);
            w += kPollDwords;
        }
        for (uint64_t o = 0; o < t.bytes; o += kMaxCopyBytes, w += kCopyDwords)
            put_copy_linear(q.ring, w, mask, t.src + o, t.dst + o,
                            (uint32_t) (t.bytes - o < kMaxCopyBytes ? t.bytes - o : kMaxCopyBytes));
        for (int f = 0; f < t.num_fences; f++, w += kFenceDwords)
            put_fence(q.ring, w, mask, items.fence(t, f) + t.fence_off, flag);
    }
    if (threadIdx.x == 0 && a.signal) {
        put_fence(q.ring, s + body, mask, (uint64_t) (a.done + i), seq);
        if (tail)
            put_cp_tail(q.ring, s + body + kFenceDwords, mask, a.done, a.Q, seq, a.cp_signal);
    }
    commit<Items::kRelease>(q, s + body + extra, body + extra != 0, true);
}

// Blocks [0, a.Q) post a, the next b.Q blocks b (b.Q = 0: none).
template <class Items>
__global__ void __launch_bounds__(kThreads) post_kernel(PostArgs<Items> a, PostArgs<Items> b) {
    if ((int) blockIdx.x < a.Q)
        post_block(a, blockIdx.x);
    else
        post_block(b, blockIdx.x - a.Q);
}

// Waits until queue t's done value has reached its latest post: seqs[t] (a captured gfx1250
// poster), else seq.
__device__ __forceinline__ void join_queue(const uint32_t *done, const uint32_t *seqs, int t,
                                           uint32_t seq) {
    const uint32_t target = seqs != nullptr ? load_sys(seqs + t) : seq;
    while (!reached(load_sys(done + t), target))
        __builtin_amdgcn_s_sleep(8);
}

__global__ void join_kernel(const uint32_t *done, const uint32_t *seqs, int Q, uint32_t seq) {
    if ((int) threadIdx.x < Q)
        join_queue(done, seqs, threadIdx.x, seq);
}

constexpr int kMaxCallPosters  = 4;
constexpr int kMaxCallCounters = 8;

struct CallJoin {
    const uint32_t *done[kMaxCallPosters];
    const uint32_t *seqs[kMaxCallPosters];
    uint32_t        seq[kMaxCallPosters];
    int             Q[kMaxCallPosters];
    int             num_posters;
    uint64_t       *counters[kMaxCallCounters];
    int             counts[kMaxCallCounters];
    int             num_counters;
    uint64_t       *epoch;
    uint64_t        floor;
};

// join_call: thread p * kMaxQueues + t joins queue t of poster p (indexed in a loop: kernel
// arguments at a dynamic index are global loads, one after the other).
__global__ void __launch_bounds__(kMaxCallPosters *kMaxQueues) join_call_kernel(CallJoin j) {
    const int p = (int) threadIdx.x / kMaxQueues, t = (int) threadIdx.x % kMaxQueues;
#pragma unroll
    for (int k = 0; k < kMaxCallPosters; k++)
        if (k == p && k < j.num_posters && t < j.Q[k])
            join_queue(j.done[k], j.seqs[k], t, j.seq[k]);
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kMaxCallCounters; k++)
        if (k < j.num_counters)
            for (int c = threadIdx.x; c < j.counts[k]; c += blockDim.x)
                store_sys(j.counters[k] + c, 0);
    if (threadIdx.x == 0 && j.epoch != nullptr) {
        const uint64_t e = load_sys(j.epoch) + 1;
        store_sys(j.epoch, e > j.floor ? e : j.floor);
    }
}

// ROCclr reads GPU_STREAMOPS_CP_WAIT once: with it on, hipStreamWaitValue32 is a CP wait, else a
// blit kernel that spins on a CU.
bool cp_join_enabled() {
    if (zero_arch::kGfx950)
        return false;
    const char *v = std::getenv("GPU_STREAMOPS_CP_WAIT");
    return v != nullptr && (std::strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0);
}

// 2^30, or env PRIMUS_TURBO_ZERO_SEQ_RESTART (tests)
uint32_t seq_restart() {
    const int n = env_int("PRIMUS_TURBO_ZERO_SEQ_RESTART", 0);
    return n > 0 ? (uint32_t) n : 1u << 30;
}

// gfx1250: a lease of the registry; gfx950: a pool shared by owner.
using Queues = std::conditional_t<zero_arch::kGfx950, QueuePool, Lease>;

void take_queues(std::shared_ptr<QueuePool> &pool, const std::string &owner, int device,
                 const std::vector<int> &engines) {
    pool = queue_pool(owner, device, engines, kRingBytes);
}
void take_queues(std::shared_ptr<Lease> &pool, const std::string &owner, int device,
                 const std::vector<int> &engines) {
    pool = Registry::of(device).lease({owner, engines, kRingBytes});
}

} // namespace

class Poster {
public:
    Poster(const std::string &owner, const std::vector<int> &engines) : Q((int) engines.size()) {
        PRIMUS_TURBO_CHECK(Q >= 1 && Q <= kMaxQueues, "num_queues ", Q);
        for (const int e : engines)
            PRIMUS_TURBO_CHECK(
                e >= 0 && e < 16 && (!zero_arch::kGfx950 || e % 2 == 0), "engine ", e,
                zero_arch::kGfx950 ? ": gfx950 starts the user queues of even engines only" : "");
        int device;
        PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
        take_queues(pool, owner, device, engines);
        // The engines write it and the kernels poll it: uncached, so a CU load does not keep a
        // stale line of an earlier post. The FENCE that writes it uses L2 BYPASS (see put_fence).
        PRIMUS_TURBO_CHECK_HIP(
            hipExtMallocWithFlags((void **) &done, 2 * kMaxQueues * 4, hipDeviceMallocUncached));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(done, 0, 2 * kMaxQueues * 4));
        seqs = done + kMaxQueues;
        if (cp_join) {
            // an HSA signal's value, in host memory: the CP wait takes 8 bytes of it, nothing else
            PRIMUS_TURBO_CHECK_HIP(
                hipExtMallocWithFlags((void **) &cp_signal, 8, hipMallocSignalMemory));
            PRIMUS_TURBO_CHECK_HIP(hipMemset(cp_signal, 0, 8));
        }
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }
    ~Poster() {
        (void) hipDeviceSynchronize();
        (void) hipFree(done);
        if (cp_signal != nullptr)
            (void) hipFree(cp_signal);
    }

    int        Q;
    const bool cp_join = cp_join_enabled();
    // posted or joined under CUDA graph capture: no more CP join (a replay posts without the host)
    bool captured = false;
    // CP join: the numbering starts again once a join reaches it
    const uint32_t restart_seq = seq_restart();
    // the host's post count (a captured gfx1250 poster: the floor of the posts' numbers, see seqs)
    uint32_t seq = 0;
    // the latest post that signals (join waits for it; must be the latest)
    uint32_t signaled = 0;
    // chained posts (one call's pushes after its first): the post they wait for (the one before the
    // call) and the ring bytes of the call's posts so far
    uint32_t chain_wait  = 0;
    uint64_t chain_bytes = 0;
    // done[i]: the latest post queue i's engine completed. seqs[i] (gfx1250): from the poster's
    // first captured post on (a CUDA graph replays posts without the host), the latest post on
    // queue i: its post kernel block numbers the post max(seqs[i] + 1, seq) (seq carries the
    // numbers of the posts before, which store none; numbers may skip, never repeat) and the join
    // kernels wait for it
    uint32_t               *done      = nullptr;
    uint32_t               *seqs      = nullptr;
    uint32_t               *cp_signal = nullptr;
    std::shared_ptr<Queues> pool;

    bool use_cp_join() const { return cp_join && !captured; }
    void note_capture(hipStream_t stream) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        PRIMUS_TURBO_CHECK_HIP(hipStreamIsCapturing(stream, &status));
        captured |= status != hipStreamCaptureStatusNone;
    }
};

Poster *create(const std::string &owner, int num_queues, int first_engine) {
    PRIMUS_TURBO_CHECK(first_engine >= 0 && first_engine < 16, "first_engine ", first_engine);
    std::vector<int> engines;
    for (int i = 0; i < num_queues; i++)
        engines.push_back((first_engine + i) % 16);
    return new Poster(owner, engines);
}

Poster *create(const std::string &owner, const std::vector<int> &engines) {
    return new Poster(owner, engines);
}

int lane_queues(const std::string &owner) {
    if (zero_arch::kGfx950)
        return kMaxQueues;
    int device;
    PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
    return Registry::of(device).lane_of(owner).size;
}

const char *arch() {
    return zero_arch::kArchName;
}

uint64_t max_copy_bytes() {
    return kMaxCopyBytes;
}

int kfd_node(int device) {
    return (int) kfd_node_of(device);
}

int link_engine(int node, int peer) {
    return sdma::link_engine((uint32_t) node, (uint32_t) peer);
}

int num_engines(int node) {
    return sdma::num_engines((uint32_t) node);
}

void destroy(Poster *poster) {
    delete poster;
}

int num_queues(const Poster *poster) {
    return poster->Q;
}

namespace {

// A post's arguments on poster but its items; seq, wait and signal are left to the launch.
template <class Items> PostArgs<Items> args_of(Poster *poster, uint32_t flag_value) {
    PostArgs<Items> a{};
    a.dq        = poster->pool->dq;
    a.done      = poster->done;
    a.seqs      = zero_arch::kGfx950 ? nullptr : poster->seqs;
    a.load_seq  = !zero_arch::kGfx950 && poster->captured;
    a.cp_signal = poster->use_cp_join() ? poster->cp_signal : nullptr;
    a.Q         = poster->Q;
    a.flag      = flag_value;
    return a;
}

// The next post on poster signals (gfx950: and waits for the one before it).
template <class Items> void signal_next(Poster *poster, PostArgs<Items> &a) {
    a.seq            = ++poster->seq;
    a.wait           = a.seq - 1;
    a.signal         = true;
    poster->signaled = a.seq;
}

// One kernel: a on first, then b on second (nullptr: none).
template <class Items>
void launch(Poster *first, const PostArgs<Items> &a, Poster *second, const PostArgs<Items> &b,
            hipStream_t stream) {
    order(*first->pool, stream);
    if (second != nullptr)
        order(*second->pool, stream);
    post_kernel<Items><<<a.Q + b.Q, kThreads, 0, stream>>>(a, b);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void check_epoch(const DeviceEpoch &d) {
    PRIMUS_TURBO_CHECK(d.word == nullptr || !zero_arch::kGfx950,
                       "the device epoch is gfx1250's (gfx950 posts host epochs)");
}

// The post's kernel arguments, after checking the push; seq is left to the launch.
PostArgs<PushItems> post_args(Poster *poster, const Push &push, uint32_t flag_value,
                              uint64_t *ring_bytes = nullptr) {
    PRIMUS_TURBO_CHECK(push.num_peers >= 1 && push.num_peers <= kMaxPeers, "num_peers ",
                       push.num_peers);
    PRIMUS_TURBO_CHECK(push.chunks >= 1 && push.chunks <= kMaxChunks, "chunks ", push.chunks);
    const bool poll = push.poll[0] != 0, fence = push.flag[0] != 0;
    PRIMUS_TURBO_CHECK(push.chunk_bytes > 0 || fence, "chunk_bytes ", push.chunk_bytes,
                       " without a flag to raise");
    for (int j = 0; j < push.num_peers; j++)
        PRIMUS_TURBO_CHECK((push.poll[j] != 0) == poll && (push.flag[j] != 0) == fence,
                           "every peer of a push polls (and raises a flag) or none does");
    check_epoch(push.epoch);
    PRIMUS_TURBO_CHECK(!poll || push.poll_ref > 0 || push.epoch.word,
                       "a polling push needs poll_ref > 0");
    for (int j = 0; j < push.num_peers; j++)
        PRIMUS_TURBO_CHECK(push.epoch.word || !((push.src[j] | push.dst[j]) & kBanked),
                           "a banked address needs the device epoch");
    if (push.blocks)
        PRIMUS_TURBO_CHECK(
            push.chunks <= (int) push.blocks && push.chunk_bytes > 0 &&
                (push.blocks + push.chunks - 1) / push.chunks * push.chunk_bytes <= kMaxCopyBytes,
            "blocks ", push.blocks, " of ", push.chunk_bytes, " bytes in ", push.chunks,
            " pieces: at least a block and at most ", kMaxCopyBytes, " bytes each");
    if (push.per_link)
        PRIMUS_TURBO_CHECK(poster->Q >= push.num_peers && push.chunks % push.num_peers == 0,
                           "per-link pieces need a queue per peer and chunks a multiple of peers");
    PostArgs<PushItems> a = args_of<PushItems>(poster, flag_value);
    const uint32_t      pieces =
        push.blocks ? 1u : (uint32_t) ((push.chunk_bytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    a.items.p      = push;
    a.items.dwords = piece_dwords(poll, fence, pieces);
    const uint64_t per_queue =
        push.per_link ? push.chunks : (push.num_peers * push.chunks + a.Q - 1) / a.Q;
    const uint64_t bytes =
        (per_queue * a.items.dwords + kFenceDwords + (a.cp_signal ? cp_tail_dwords(a.Q) : 0)) * 4;
    PRIMUS_TURBO_CHECK(bytes <= kRingBytes, "a post needs ", bytes, " bytes of a ", kRingBytes,
                       "-byte SDMA ring; use more queues or fewer pieces");
    if (ring_bytes != nullptr)
        *ring_bytes = bytes;
    return a;
}

} // namespace

void post(Poster *poster, const Push &push, uint32_t flag_value, hipStream_t stream, bool chain,
          bool signal) {
    poster->note_capture(stream);
    uint64_t            bytes;
    PostArgs<PushItems> a = post_args(poster, push, flag_value, &bytes);
    a.seq                 = ++poster->seq;
    a.signal              = signal || zero_arch::kGfx950;
    if (a.signal)
        poster->signaled = a.seq;
    if (chain) {
        // wait for the post before the call, not for any of the call's own: their pieces may poll
        // counters that GEMMs later on the stream bump
        poster->chain_bytes += bytes;
        PRIMUS_TURBO_CHECK(poster->chain_bytes <= kRingBytes, "a call's chained posts need ",
                           poster->chain_bytes, " bytes of a ", kRingBytes, "-byte SDMA ring");
        a.wait = poster->chain_wait;
    } else {
        a.wait              = a.seq - 1;
        poster->chain_wait  = a.wait;
        poster->chain_bytes = bytes;
    }
    launch(poster, a, nullptr, PostArgs<PushItems>{}, stream);
}

void post_pair(Poster *first, const Push &first_push, uint32_t first_flag, Poster *second,
               const Push &second_push, uint32_t second_flag, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(first != second, "a pair posts on two posters");
    check_together(*first->pool, *second->pool);
    first->note_capture(stream);
    second->note_capture(stream);
    PostArgs<PushItems> a = post_args(first, first_push, first_flag);
    PostArgs<PushItems> b = post_args(second, second_push, second_flag);
    signal_next(first, a);
    signal_next(second, b);
    first->chain_wait = a.wait, first->chain_bytes = 0;
    second->chain_wait = b.wait, second->chain_bytes = 0;
    launch(first, a, second, b, stream);
}

namespace {

PostArgs<XferItems> xfer_args(Poster *poster, const XferPost &post, uint32_t flag_value) {
    PRIMUS_TURBO_CHECK(post.num_xfers >= 0 && post.num_xfers <= kMaxXfers, "num_xfers ",
                       post.num_xfers);
    PRIMUS_TURBO_CHECK(post.chunks >= 1 && post.chunks <= kMaxChunks, "chunks ", post.chunks);
    bool poll = false;
    for (int x = 0; x < post.num_xfers; x++) {
        const Xfer &t = post.x[x];
        PRIMUS_TURBO_CHECK(t.num_fences >= 0 && t.num_fences <= kMaxPeers, "num_fences ",
                           t.num_fences);
        PRIMUS_TURBO_CHECK(t.nocopy || t.bytes == 0 || (t.src && t.dst), "xfer ", x,
                           " copies without an address");
        PRIMUS_TURBO_CHECK(post.epoch.word || !((t.src | t.dst) & kBanked), "xfer ", x,
                           ": a banked address needs the device epoch");
        poll |= t.poll != 0;
    }
    check_epoch(post.epoch);
    PRIMUS_TURBO_CHECK(!poll || post.poll_ref > 0 || post.epoch.word,
                       "a polling post needs poll_ref > 0");
    // ring space of the fullest queue: every item at its largest
    const uint64_t items = (post.num_xfers * post.chunks + poster->Q - 1) / poster->Q;
    uint64_t       worst = 0;
    for (int x = 0; x < post.num_xfers; x++)
        worst = std::max(worst, item_dwords(xfer_item(post, x, 0)));
    const uint64_t tail = poster->cp_signal ? cp_tail_dwords(poster->Q) : 0;
    PRIMUS_TURBO_CHECK((items * worst + kFenceDwords + tail) * 4 <= kRingBytes,
                       "an xfer post does not fit a ", kRingBytes, "-byte SDMA ring");
    PostArgs<XferItems> a = args_of<XferItems>(poster, flag_value);
    a.items.p             = post;
    return a;
}

} // namespace

void post_xfers(Poster *poster, const XferPost &post, uint32_t flag_value, hipStream_t stream) {
    poster->note_capture(stream);
    PostArgs<XferItems> a = xfer_args(poster, post, flag_value);
    signal_next(poster, a);
    launch(poster, a, nullptr, PostArgs<XferItems>{}, stream);
}

void post_xfers_pair(Poster *first, const XferPost &first_post, uint32_t first_flag, Poster *second,
                     const XferPost &second_post, uint32_t second_flag, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(first != second, "a pair posts on two posters");
    check_together(*first->pool, *second->pool);
    first->note_capture(stream);
    second->note_capture(stream);
    PostArgs<XferItems> a = xfer_args(first, first_post, first_flag);
    PostArgs<XferItems> b = xfer_args(second, second_post, second_flag);
    signal_next(first, a);
    signal_next(second, b);
    launch(first, a, second, b, stream);
}

namespace {

// The checks of a join, and whether it takes the CP join (after noting a capture).
bool begin_join(Poster *poster, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(poster->signaled == poster->seq, "join after post ", poster->seq,
                       ", which does not signal (the latest that does: ", poster->signaled, ")");
    poster->note_capture(stream);
    return poster->use_cp_join();
}

// The CP join of a poster: one CP wait on its signal.
void cp_wait(Poster *poster, hipStream_t stream) {
    PRIMUS_TURBO_CHECK_HIP(hipStreamWaitValue32(stream, poster->cp_signal, poster->seq,
                                                hipStreamWaitValueGte, 0xffffffffu));
    if (poster->seq >= poster->restart_seq) {
        // past the wait every queue has finished the poster's posts; the next post, on any stream,
        // comes after the reset
        order(*poster->pool, stream);
        PRIMUS_TURBO_CHECK_HIP(hipMemsetAsync(poster->done, 0, 2 * kMaxQueues * 4, stream));
        PRIMUS_TURBO_CHECK_HIP(hipMemsetD32Async(poster->cp_signal, 0, 1, stream));
        poster->seq = poster->signaled = poster->chain_wait = 0;
        poster->chain_bytes                                 = 0;
    }
}

const uint32_t *seqs_of(const Poster *poster) {
    return !zero_arch::kGfx950 && poster->captured ? poster->seqs : nullptr;
}

} // namespace

void join(Poster *poster, hipStream_t stream) {
    if (begin_join(poster, stream)) {
        cp_wait(poster, stream);
        return;
    }
    join_kernel<<<1, kMaxQueues, 0, stream>>>(poster->done, seqs_of(poster), poster->Q,
                                              poster->seq);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void join_call(const std::vector<Poster *> &posters, uint64_t *epoch, uint64_t floor,
               const std::vector<uint64_t *> &counters, const std::vector<int> &counts,
               hipStream_t stream) {
    PRIMUS_TURBO_CHECK(!zero_arch::kGfx950, "join_call: gfx1250 only");
    PRIMUS_TURBO_CHECK(
        posters.size() <= (size_t) kMaxCallPosters &&
            counters.size() <= (size_t) kMaxCallCounters && counters.size() == counts.size(),
        "join_call: at most ", kMaxCallPosters, " posters and ", kMaxCallCounters, " counter sets");
    CallJoin j{};
    for (Poster *poster : posters) {
        if (begin_join(poster, stream))
            cp_wait(poster, stream);
        const int p = j.num_posters++;
        j.done[p]   = poster->done;
        j.seqs[p]   = seqs_of(poster);
        j.seq[p]    = poster->seq;
        j.Q[p]      = poster->Q;
    }
    for (size_t k = 0; k < counters.size(); k++) {
        PRIMUS_TURBO_CHECK(counts[k] >= 0 && counts[k] <= kMaxChunks, "counts ", counts[k]);
        j.counters[j.num_counters] = counters[k];
        j.counts[j.num_counters++] = counts[k];
    }
    j.epoch = epoch;
    j.floor = floor;
    join_call_kernel<<<1, kMaxCallPosters * kMaxQueues, 0, stream>>>(j);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

std::vector<QueueState> queue_state(const Poster *poster) {
    uint32_t    done[kMaxQueues];
    hipStream_t side;
    PRIMUS_TURBO_CHECK_HIP(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
    PRIMUS_TURBO_CHECK_HIP(
        hipMemcpyAsync(done, poster->done, poster->Q * 4, hipMemcpyDefault, side));
    PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(side));
    PRIMUS_TURBO_CHECK_HIP(hipStreamDestroy(side));
    std::vector<QueueState> out;
    for (int i = 0; i < poster->Q; i++) {
        const DeviceQueue q = poster->pool->queues[i]->device_queue();
        out.push_back({__atomic_load_n(q.rptr, __ATOMIC_ACQUIRE),
                       __atomic_load_n(q.wptr, __ATOMIC_ACQUIRE), done[i]});
    }
    return out;
}

} // namespace primus_turbo::zero_collective

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
