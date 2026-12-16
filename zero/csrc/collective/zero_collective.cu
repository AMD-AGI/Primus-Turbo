/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The SDMA poster of the Zero* collective GEMMs, for gfx1250 and gfx950 alike (the packets, the
// engines' and CUs' memory ordering and the largest COPY_LINEAR come from runtime/*/<arch>/).
//
// One post: a kernel with one block per SDMA queue. Block i writes the packets of its pieces,
// (j, c) = piece i, i + Q, ... of the chunk-major list (per_link: every piece of peer i, in the
// Push's order):
//   [POLL_REGMEM poll[j] + 8 c == / >= poll_ref]             with polls
//   COPY_LINEAR x ceil(chunk_bytes / kMaxCopyBytes)          src[j] -> dst[j] (none: a signal)
//   [FENCE flag value -> flag[j] + 8 c]                      with flags
// then, if the post signals, a FENCE of its sequence number into done[i] (the completion signal
// join waits for), the write pointer and the doorbell. A signalling post gives every queue its done
// value, also without pieces, so join waits on all of them; a queue without pieces whose engine has
// finished every earlier post gets it from the CU and is not rung (gfx1250: when done[i] already
// shows that; gfx950: Xfer posts, after the wait below).
//
// Ring space. gfx1250: the rptr convention of every queue user (runtime/sdma/ring.cuh reserve), so
// posts need no done FENCE of their own: only a call's last post signals (a chained post before it
// does not), and posts do not wait for the previous one's copies; a Poster's queues are its own and
// come drained (runtime/sdma/registry.cuh). gfx950: block i first waits until its engine finished
// the previous post (every post signals; a chained post, one of a call's pushes after its first,
// waits for the post before the call), so the ring is empty; a Poster that shares its pool with an
// earlier one starts after the constructor's device sync, which drains the earlier one's joined
// posts. Both: the host checks that one post fits the ring, and all of a call's chained posts
// together (their polls may wait for GEMMs behind the posts on the stream, so the ring must not
// fill up with them).
//
// Counters: the host tracks the absolute target (every call adds the same tile count per chunk);
// the poll does not read the counter itself. The GEMM that bumps them runs after the post kernel on
// the stream. gfx950 polls for equality: the previous-post wait keeps the next post, and with it
// the next GEMM, behind every still-running poll, so a poll's equality target is not passed by a
// later call's bumps. gfx1250 polls for at least the target (primus_zero.collective.pusher), which
// nothing can pass. Flags raised by peers can be passed, hence at-least polls on them. Sources and
// counters of a call are free again after its join, which every Zero* op ends with.
//
// CP join (gfx1250, ROCclr's GPU_STREAMOPS_CP_WAIT=1): join is one CP wait on the poster's signal
// (HSA signal memory, the only memory the CP wait takes), so no wave stays resident on a CU while
// the copies run (docs/runtime/04 R7, R8). Queue 0 of a signalling post, after its own done FENCE,
// polls until every other queue's done value has reached the post and then writes it into the
// signal: a CP wait costs ~3 us, too much for one per queue. Queue 0 is rung for every signalling
// post (no done value from the CU for it), and the numbering starts again before the unsigned
// compares of the polls and the CP wait could meet a wrapped value.
#include "collective/zero_collective.h"

#include "runtime/sdma/registry.cuh"
#include "runtime/sdma/ring.cuh"
#include "runtime/sdma/sdma_queue.cuh"
#include "runtime/sync/sys_sync.cuh"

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

struct PostArgs {
    DeviceQueue *dq;
    uint32_t    *done;
    uint32_t    *cp_signal; // CP join: the poster's signal; else nullptr
    int          Q;
    uint32_t     seq;
    uint32_t     wait;   // gfx950: the post to wait for: seq - 1, or seq - 2 for a chained one
    bool         signal; // end with the done FENCE (gfx950: always)
    uint32_t     flag;
    uint32_t     pieces; // COPY_LINEAR packets per (peer, chunk)
    Push         p;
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

// Block i of a post's kernel.
__device__ __forceinline__ void post_block(const PostArgs &a, int i) {
    __shared__ uint64_t start_dw;
    __shared__ bool     stored;
    const Push         &p     = a.p;
    const int           total = p.num_peers * p.chunks;
    const int           n     = p.per_link ? (i < p.num_peers ? p.chunks : 0)
                                           : (total > i ? (total - i + a.Q - 1) / a.Q : 0);
    const bool          poll  = p.poll[0] != 0;
    const bool          fence = p.flag[0] != 0;
    const uint64_t      item  = piece_dwords(poll, fence, a.pieces);
    const bool          sig   = zero_arch::kGfx950 || a.signal;
    const bool          tail  = sig && i == 0 && a.cp_signal != nullptr;
    const uint64_t      dw = n * item + (sig ? kFenceDwords : 0) + (tail ? cp_tail_dwords(a.Q) : 0);
    DeviceQueue        &q  = a.dq[i];
    if (threadIdx.x == 0) {
        stored =
            !zero_arch::kGfx950 && n == 0 && sig && !tail && store_done_if_idle(a.done + i, a.seq);
        if (!stored)
            start_dw = post_start(q, a.done + i, a.wait, dw * 4);
    }
    __syncthreads();
    if (stored)
        return;
    const uint64_t s    = start_dw;
    const uint64_t mask = q.ring_bytes / 4 - 1;
    for (uint64_t x = threadIdx.x; x < (uint64_t) n * a.pieces; x += kThreads) {
        const int      k  = (int) (x / a.pieces);
        const uint64_t pc = x % a.pieces;
        int            c, j;
        piece_of(p, i, k, a.Q, c, j);
        uint64_t off = c * p.chunk_bytes + pc * kMaxCopyBytes, piece;
        if (p.blocks) {
            const uint64_t b0 = block_start(p, c);
            off               = b0 * p.chunk_bytes;
            piece             = (block_start(p, c + 1) - b0) * p.chunk_bytes;
        } else {
            const uint64_t left = p.chunk_bytes - pc * kMaxCopyBytes;
            piece               = left < kMaxCopyBytes ? left : kMaxCopyBytes;
        }
        put_copy_linear(q.ring, s + k * item + (poll ? kPollDwords : 0) + pc * kCopyDwords, mask,
                        p.src[j] + off, p.dst[j] + off, (uint32_t) piece);
    }
    for (int k = threadIdx.x; k < n; k += kThreads) {
        int c, j;
        piece_of(p, i, k, a.Q, c, j);
        const uint64_t at = s + k * item;
        if (poll)
            put_poll_regmem(q.ring, at, mask, p.poll[j] + c * 8ull, p.poll_ref, ~0u,
                            p.poll_ge ? kPollGreaterEqual : kPollEqual, kPollInterval);
        if (fence)
            put_fence(q.ring, at + item - kFenceDwords, mask, p.flag[j] + c * 8ull, a.flag);
    }
    if (threadIdx.x == 0 && sig) {
        put_fence(q.ring, s + n * item, mask, (uint64_t) (a.done + i), a.seq);
        if (tail)
            put_cp_tail(q.ring, s + n * item + kFenceDwords, mask, a.done, a.Q, a.seq, a.cp_signal);
    }
    commit(q, s + dw, dw != 0, true);
}

// Blocks [0, a.Q) post a, the next b.Q blocks b (b.Q = 0: none).
__global__ void __launch_bounds__(kThreads) post_kernel(PostArgs a, PostArgs b) {
    if ((int) blockIdx.x < a.Q)
        post_block(a, blockIdx.x);
    else
        post_block(b, blockIdx.x - a.Q);
}

constexpr int kMaxQueueItems = kMaxChunks * kMaxXfers;

struct XferArgs {
    DeviceQueue *dq;
    uint32_t    *done;
    uint32_t    *cp_signal; // as PostArgs
    int          Q;
    uint32_t     seq;
    uint32_t     flag;
    XferPost     p;
};

// Dwords of a piece of `size` bytes of x (0 for an empty piece).
__host__ __device__ __forceinline__ uint32_t xfer_item_dwords(const Xfer &x, uint64_t size) {
    if (!size)
        return 0;
    const uint32_t copies = x.nocopy ? 0 : (uint32_t) ((size + kMaxCopyBytes - 1) / kMaxCopyBytes);
    return (x.poll ? kPollDwords : 0) + copies * kCopyDwords + x.num_fences * kFenceDwords;
}

// Block i of an Xfer post's kernel: items i, i + Q, ... of the chunk-major list.
__device__ __forceinline__ void xfer_block(const XferArgs &a, int i) {
    __shared__ uint64_t start_dw;
    __shared__ uint32_t at[kMaxQueueItems + 1];
    __shared__ bool     stored;
    const XferPost     &p     = a.p;
    const int           total = p.num_xfers * p.chunks;
    const int           n     = total > i ? (total - i + a.Q - 1) / a.Q : 0;
    const bool          tail  = i == 0 && a.cp_signal != nullptr;
    const uint64_t      tdw   = tail ? cp_tail_dwords(a.Q) : 0;
    DeviceQueue        &q     = a.dq[i];
    for (int k = threadIdx.x; k < n; k += kThreads) {
        const int   it = i + k * a.Q;
        const Xfer &x  = p.x[it % p.num_xfers];
        uint64_t    off, size;
        xfer_piece(x.bytes, p.chunks, it / p.num_xfers, off, size);
        at[k + 1] = xfer_item_dwords(x, size);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t sum = 0;
        at[0]        = 0;
        for (int k = 1; k <= n; k++) {
            sum += at[k];
            at[k] = sum;
        }
        // A queue without packets is not rung if its engine has finished the previous post: gfx950
        // waits for that, then the CU writes the done value; gfx1250 only checks for it.
        if constexpr (zero_arch::kGfx950) {
            start_dw = post_start(q, a.done + i, a.seq - 1, 0);
            stored   = at[n] == 0;
            if (stored)
                store_sys(a.done + i, a.seq);
        } else {
            stored = at[n] == 0 && !tail && store_done_if_idle(a.done + i, a.seq);
            if (!stored)
                start_dw =
                    post_start(q, a.done + i, a.seq - 1, (at[n] + kFenceDwords + tdw) * 4ull);
        }
    }
    __syncthreads();
    if (stored)
        return;
    const uint64_t s    = start_dw;
    const uint64_t mask = q.ring_bytes / 4 - 1;
    for (int k = threadIdx.x; k < n; k += kThreads) {
        const int   it = i + k * a.Q, c = it / p.num_xfers;
        const Xfer &x = p.x[it % p.num_xfers];
        uint64_t    off, size;
        xfer_piece(x.bytes, p.chunks, c, off, size);
        if (!size)
            continue;
        uint64_t w = s + at[k];
        if (x.poll) {
            put_poll_regmem(q.ring, w, mask, x.poll + (uint64_t) c * x.poll_stride, p.poll_ref, ~0u,
                            p.poll_ge ? kPollGreaterEqual : kPollEqual, kPollInterval);
            w += kPollDwords;
        }
        if (!x.nocopy)
            for (uint64_t o = 0; o < size; o += kMaxCopyBytes, w += kCopyDwords)
                put_copy_linear(q.ring, w, mask, x.src + off + o, x.dst + off + o,
                                (uint32_t) (size - o < kMaxCopyBytes ? size - o : kMaxCopyBytes));
        for (int f = 0; f < x.num_fences; f++, w += kFenceDwords)
            put_fence(q.ring, w, mask, x.fence[f] + 8ull * c, a.flag);
    }
    if (threadIdx.x == 0) {
        put_fence(q.ring, s + at[n], mask, (uint64_t) (a.done + i), a.seq);
        if (tail)
            put_cp_tail(q.ring, s + at[n] + kFenceDwords, mask, a.done, a.Q, a.seq, a.cp_signal);
    }
    commit<Release::System>(q, s + at[n] + kFenceDwords + tdw, true, true);
}

// Blocks [0, a.Q) post a, the next b.Q blocks b (b.Q = 0: none).
__global__ void __launch_bounds__(kThreads) xfer_kernel(XferArgs a, XferArgs b) {
    if ((int) blockIdx.x < a.Q)
        xfer_block(a, blockIdx.x);
    else
        xfer_block(b, blockIdx.x - a.Q);
}

__global__ void join_kernel(const uint32_t *done, int Q, uint32_t seq) {
    if ((int) threadIdx.x < Q)
        while (!reached(load_sys(done + threadIdx.x), seq))
            __builtin_amdgcn_s_sleep(8);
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
            hipExtMallocWithFlags((void **) &done, kMaxQueues * 4, hipDeviceMallocUncached));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(done, 0, kMaxQueues * 4));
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
    // CP join: the numbering starts again once a join reaches it
    const uint32_t restart_seq = seq_restart();
    uint32_t       seq         = 0;
    // the latest post that signals (join waits for it; must be the latest)
    uint32_t signaled = 0;
    // chained posts (one call's pushes after its first): the post they wait for (the one before the
    // call) and the ring bytes of the call's posts so far
    uint32_t                chain_wait  = 0;
    uint64_t                chain_bytes = 0;
    uint32_t               *done        = nullptr;
    uint32_t               *cp_signal   = nullptr;
    std::shared_ptr<Queues> pool;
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

// The post's kernel arguments, after checking the push; seq is left to the launch.
PostArgs post_args(Poster *poster, const Push &push, uint32_t flag_value,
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
    PRIMUS_TURBO_CHECK(!poll || push.poll_ref > 0, "a polling push needs poll_ref > 0");
    if (push.blocks)
        PRIMUS_TURBO_CHECK(
            push.chunks <= (int) push.blocks &&
                (push.blocks + push.chunks - 1) / push.chunks * push.chunk_bytes <= kMaxCopyBytes,
            "blocks ", push.blocks, " of ", push.chunk_bytes, " bytes in ", push.chunks,
            " pieces: at least a block and at most ", kMaxCopyBytes, " bytes each");
    if (push.per_link)
        PRIMUS_TURBO_CHECK(poster->Q >= push.num_peers && push.chunks % push.num_peers == 0,
                           "per-link pieces need a queue per peer and chunks a multiple of peers");
    PostArgs a{};
    a.dq        = poster->pool->dq;
    a.done      = poster->done;
    a.cp_signal = poster->cp_signal;
    a.Q         = poster->Q;
    a.flag      = flag_value;
    a.pieces =
        push.blocks ? 1u : (uint32_t) ((push.chunk_bytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    a.p = push;
    const uint64_t per_queue =
        push.per_link ? push.chunks : (push.num_peers * push.chunks + a.Q - 1) / a.Q;
    const uint64_t bytes = (per_queue * piece_dwords(poll, fence, a.pieces) + kFenceDwords +
                            (a.cp_signal ? cp_tail_dwords(a.Q) : 0)) *
                           4;
    PRIMUS_TURBO_CHECK(bytes <= kRingBytes, "a post needs ", bytes, " bytes of a ", kRingBytes,
                       "-byte SDMA ring; use more queues or fewer pieces");
    if (ring_bytes != nullptr)
        *ring_bytes = bytes;
    return a;
}

} // namespace

void post(Poster *poster, const Push &push, uint32_t flag_value, hipStream_t stream, bool chain,
          bool signal) {
    uint64_t bytes;
    PostArgs a = post_args(poster, push, flag_value, &bytes);
    a.seq      = ++poster->seq;
    a.signal   = signal || zero_arch::kGfx950;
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
    order(*poster->pool, stream);
    post_kernel<<<a.Q, kThreads, 0, stream>>>(a, PostArgs{});
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void post_pair(Poster *first, const Push &first_push, uint32_t first_flag, Poster *second,
               const Push &second_push, uint32_t second_flag, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(first != second, "a pair posts on two posters");
    check_together(*first->pool, *second->pool);
    PostArgs a = post_args(first, first_push, first_flag);
    PostArgs b = post_args(second, second_push, second_flag);
    a.seq      = ++first->seq;
    b.seq      = ++second->seq;
    a.wait     = a.seq - 1;
    b.wait     = b.seq - 1;
    a.signal = b.signal = true;
    first->signaled     = a.seq;
    second->signaled    = b.seq;
    first->chain_wait = a.wait, first->chain_bytes = 0;
    second->chain_wait = b.wait, second->chain_bytes = 0;
    order(*first->pool, stream);
    order(*second->pool, stream);
    post_kernel<<<a.Q + b.Q, kThreads, 0, stream>>>(a, b);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

namespace {

XferArgs xfer_args(Poster *poster, const XferPost &post, uint32_t flag_value) {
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
        poll |= t.poll != 0;
    }
    PRIMUS_TURBO_CHECK(!poll || post.poll_ref > 0, "a polling post needs poll_ref > 0");
    // ring space of the fullest queue: every item at its largest
    const uint64_t items = (post.num_xfers * post.chunks + poster->Q - 1) / poster->Q;
    uint32_t       worst = 0;
    for (int x = 0; x < post.num_xfers; x++) {
        uint64_t off, size;
        xfer_piece(post.x[x].bytes, post.chunks, 0, off, size);
        worst = std::max(worst, xfer_item_dwords(post.x[x], size));
    }
    const uint64_t tail = poster->cp_signal ? cp_tail_dwords(poster->Q) : 0;
    PRIMUS_TURBO_CHECK((items * worst + kFenceDwords + tail) * 4 <= kRingBytes,
                       "an xfer post does not fit a ", kRingBytes, "-byte SDMA ring");
    XferArgs a{};
    a.dq        = poster->pool->dq;
    a.done      = poster->done;
    a.cp_signal = poster->cp_signal;
    a.Q         = poster->Q;
    a.flag      = flag_value;
    a.p         = post;
    return a;
}

} // namespace

void post_xfers(Poster *poster, const XferPost &post, uint32_t flag_value, hipStream_t stream) {
    XferArgs a       = xfer_args(poster, post, flag_value);
    a.seq            = ++poster->seq;
    poster->signaled = a.seq;
    order(*poster->pool, stream);
    xfer_kernel<<<a.Q, kThreads, 0, stream>>>(a, XferArgs{});
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void post_xfers_pair(Poster *first, const XferPost &first_post, uint32_t first_flag, Poster *second,
                     const XferPost &second_post, uint32_t second_flag, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(first != second, "a pair posts on two posters");
    check_together(*first->pool, *second->pool);
    XferArgs a       = xfer_args(first, first_post, first_flag);
    XferArgs b       = xfer_args(second, second_post, second_flag);
    a.seq            = ++first->seq;
    b.seq            = ++second->seq;
    first->signaled  = a.seq;
    second->signaled = b.seq;
    order(*first->pool, stream);
    order(*second->pool, stream);
    xfer_kernel<<<a.Q + b.Q, kThreads, 0, stream>>>(a, b);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void join(Poster *poster, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(poster->signaled == poster->seq, "join after post ", poster->seq,
                       ", which does not signal (the latest that does: ", poster->signaled, ")");
    if (!poster->cp_join) {
        join_kernel<<<1, kMaxQueues, 0, stream>>>(poster->done, poster->Q, poster->seq);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
        return;
    }
    PRIMUS_TURBO_CHECK_HIP(hipStreamWaitValue32(stream, poster->cp_signal, poster->seq,
                                                hipStreamWaitValueGte, 0xffffffffu));
    if (poster->seq >= poster->restart_seq) {
        // past the wait every queue has finished the poster's posts; the next post, on any stream,
        // comes after the reset
        order(*poster->pool, stream);
        PRIMUS_TURBO_CHECK_HIP(hipMemsetAsync(poster->done, 0, poster->Q * 4, stream));
        PRIMUS_TURBO_CHECK_HIP(hipMemsetD32Async(poster->cp_signal, 0, 1, stream));
        poster->seq = poster->signaled = poster->chain_wait = 0;
        poster->chain_bytes                                 = 0;
    }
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
