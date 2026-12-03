/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Per dispatch (epoch e, parity p = e & 1), one kernel on the caller's stream:
//   route  token-parallel: claim a slot per (token, expert); the last block to claim waits until
//          every rank consumed e - 2, then stores this rank's per-expert counts into the count
//          matrix of every rank (word = e << 32 | count). Then every block records its tokens in
//          the experts' lists.
//   post   one block per SDMA queue: wait for the whole count matrix, place this rank's rows of
//          each expert in the receiver's region (experts in order, sources stacked in rank order
//          inside an expert), wait for the lists, write a share of the rows as COPY_LINEAR (queue i
//          starting with receiver me + i), then one ATOMIC add per receiver into its arrival
//          counter of parity p; write pointer and doorbell after the first kThreads rows and again
//          at the end.
// wait spins until a parity's counter holds every arrival of every epoch of that parity so far; the
// counters are exact because the consumption gate keeps e + 2 from posting before e is consumed.
#include "primus_turbo/sdma_ep.h"
#include "sdma_queue.cuh"

#include "udna1/common/common.cuh"

#include <algorithm>
#include <memory>
#include <vector>

namespace primus_turbo::sdma_ep {

namespace {

constexpr int      kThreads   = 256;
constexpr int      kMaxTopk   = 16;
constexpr int      kPerThread = (kMaxExperts + kThreads - 1) / kThreads;
constexpr uint64_t kSlot      = 64;

struct CtrlLayout {
    uint64_t arrive, cons, bytes;
    CtrlLayout(int nr, int e) {
        arrive = (2ull * nr * e * 8 + 255) / 256 * 256;
        cons   = arrive + 2 * kSlot;
        bytes  = (cons + nr * kSlot + 4095) / 4096 * 4096;
    }
};

struct Args {
    DeviceQueue    *dq;
    int             Q, me, NR, E, El, K, T, Tmax;
    uint32_t        row;
    uint64_t        epoch;
    int64_t         cap;
    const int64_t  *topk;
    uint64_t        src;
    uint32_t       *idx; // [E][Tmax]
    uint32_t       *cnt; // [2][E] slot counters, then [2] finished-block counters
    uint64_t       *listed; // route blocks of all epochs so far whose idx entries are written
    uint64_t        routed; // value of listed once this epoch's route blocks are done
    uint64_t       *mat;    // local count matrix [2][NR][E]
    const uint64_t *arrive;
    const uint64_t *cons;
    int            *overflow;
    uint64_t        mat_peer[kMaxRanks];
    uint64_t        recv_peer[kMaxRanks];
    uint64_t        arrive_peer[kMaxRanks];
    uint64_t        cons_peer[kMaxRanks];
};

__device__ __forceinline__ uint64_t load_sys(const uint64_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_sys(uint64_t *p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
// Back off in spin loops: a waiting kernel otherwise takes issue slots from the GEMM on its CUs.
__device__ __forceinline__ void spin_pause() {
    __builtin_amdgcn_s_sleep(8);
}

// Exclusive prefix of v[0, n) into out[0, n], out[n] = total; n <= kMaxExperts, kThreads threads.
__device__ void block_exclusive_scan(const uint32_t *v, uint32_t *out, int n) {
    __shared__ uint32_t warp_sum[kThreads / kittens::WARP_THREADS];
    const int           lo = threadIdx.x * kPerThread;
    uint32_t            local[kPerThread], sum = 0;
#pragma unroll
    for (int j = 0; j < kPerThread; j++) {
        local[j] = lo + j < n ? v[lo + j] : 0;
        sum += local[j];
    }
    uint32_t incl = sum;
#pragma unroll
    for (int d = 1; d < kittens::WARP_THREADS; d <<= 1) {
        const uint32_t y = __shfl_up(incl, d, kittens::WARP_THREADS);
        if (kittens::laneid() >= d)
            incl += y;
    }
    if (kittens::laneid() == kittens::WARP_THREADS - 1)
        warp_sum[kittens::warpid()] = incl;
    __syncthreads();
    uint32_t base = incl - sum;
    for (int w = 0; w < kittens::warpid(); w++)
        base += warp_sum[w];
#pragma unroll
    for (int j = 0; j < kPerThread; j++) {
        if (lo + j < n)
            out[lo + j] = base;
        base += local[j];
    }
    if (threadIdx.x == kThreads - 1)
        out[n] = base;
    __syncthreads();
}

__device__ void route(const Args &a, const int b, const int nb) {
    __shared__ uint32_t bcnt[kMaxExperts], bbase[kMaxExperts];
    __shared__ bool     last;
    const int           p    = a.epoch & 1;
    uint32_t           *cnt  = a.cnt + p * a.E;
    uint32_t           *done = a.cnt + 2 * a.E + p;
    for (int e = threadIdx.x; e < a.E; e += kThreads)
        bcnt[e] = 0;
    __syncthreads();
    const int t = b * kThreads + threadIdx.x;
    int       expert[kMaxTopk];
    uint32_t  off[kMaxTopk];
#pragma unroll
    for (int k = 0; k < kMaxTopk; k++) {
        expert[k] = k < a.K && t < a.T ? (int) a.topk[(size_t) t * a.K + k] : -1;
        if (expert[k] >= 0)
            off[k] = atomicAdd(&bcnt[expert[k]], 1u);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < a.E; e += kThreads)
        bbase[e] = bcnt[e] ? atomicAdd(&cnt[e], bcnt[e]) : 0;
    __syncthreads();
    // The counts are final once every block has added its own, so the last block publishes them
    // before any token list is written; post waits for the lists separately (listed).
    if (threadIdx.x == 0)
        last = atomicAdd(done, 1u) == (uint32_t) nb - 1;
    __syncthreads();
    if (last) {
        __threadfence();
        // The count matrix and the receive regions of parity p are reused from e - 2.
        if (a.epoch > 2 && threadIdx.x < a.NR)
            while (load_sys((const uint64_t *) ((const char *) a.cons + threadIdx.x * kSlot)) <
                   a.epoch - 2)
                spin_pause();
        __syncthreads();
        for (int e = threadIdx.x; e < a.E; e += kThreads) {
            const uint32_t c =
                __hip_atomic_load(&cnt[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            cnt[e]              = 0;
            const uint64_t word = (a.epoch << 32) | c;
            const size_t   slot = ((size_t) p * a.NR + a.me) * a.E + e;
            for (int g = 0; g < a.NR; g++)
                store_sys((uint64_t *) a.mat_peer[g] + slot, word);
        }
        if (threadIdx.x == 0)
            *done = 0;
    }
#pragma unroll
    for (int k = 0; k < kMaxTopk; k++)
        if (expert[k] >= 0)
            a.idx[(size_t) expert[k] * a.Tmax + bbase[expert[k]] + off[k]] = t;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        atomicAdd((unsigned long long *) a.listed, 1ull);
}

__device__ void post(const Args &a, const int i) {
    __shared__ uint32_t tot[kMaxExperts], base[kMaxExperts + 1], n[kMaxExperts],
        pre[kMaxExperts + 1], lo[kMaxExperts];
    __shared__ uint64_t dst[kMaxExperts];
    __shared__ uint32_t over[kMaxRanks];
    __shared__ uint64_t start_dw, neww;
    const int           p   = a.epoch & 1;
    const uint64_t     *mat = a.mat + (size_t) p * a.NR * a.E;
    // One pass over the count matrix: expert e = threadIdx.x + u * kThreads keeps its total, the
    // rows of the ranks below this one and this rank's count, so nothing is reloaded once the last
    // word has arrived.
    uint32_t below[kPerThread], mine[kPerThread];
#pragma unroll
    for (int u = 0; u < kPerThread; u++) {
        const int e = threadIdx.x + u * kThreads;
        if (e >= a.E)
            break;
        uint64_t v[kMaxRanks];
        uint32_t t = 0;
        below[u]   = 0;
        for (int s = 0; s < a.NR; s++)
            v[s] = load_sys(mat + (size_t) s * a.E + e);
        for (int s = 0; s < a.NR; s++) {
            while ((v[s] >> 32) < a.epoch) {
                spin_pause();
                v[s] = load_sys(mat + (size_t) s * a.E + e);
            }
            t += (uint32_t) v[s];
            below[u] += s < a.me ? (uint32_t) v[s] : 0;
        }
        mine[u] = (uint32_t) v[a.me];
        tot[e]  = t;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
    block_exclusive_scan(tot, base, a.E);
    if (threadIdx.x < a.NR) {
        const int g = threadIdx.x;
        over[g]     = base[(g + 1) * a.El] - base[g * a.El] > (uint64_t) a.cap;
        if (over[g])
            *a.overflow = 1;
    }
    __syncthreads();
    // Queue i walks the receivers from me + i on: at any time the queues of every rank spread over
    // all receivers instead of all sending to the same one. n and pre are indexed by walk position.
    const int shift = (a.me + i) % a.NR * a.El;
#pragma unroll
    for (int u = 0; u < kPerThread; u++) {
        const int e = threadIdx.x + u * kThreads;
        if (e >= a.E)
            break;
        const int      g = e / a.El;
        const uint32_t c = over[g] ? 0 : mine[u];
        // Slice (i + e) % Q of the expert's rows: the last slice is the largest, so it rotates over
        // the queues instead of always landing on queue Q - 1.
        const uint32_t slice = (i + e) % a.Q;
        lo[e]                = (uint32_t) ((uint64_t) c * slice / a.Q);
        n[(e + a.E - shift) % a.E] = (uint32_t) ((uint64_t) c * (slice + 1) / a.Q) - lo[e];
        dst[e] = a.recv_peer[g] +
                 ((uint64_t) p * a.cap + base[e] - base[g * a.El] + below[u] + lo[e]) * a.row;
    }
    __syncthreads();
    block_exclusive_scan(n, pre, a.E);
    const uint32_t     rows = pre[a.E];
    const DeviceQueue &q    = a.dq[i];
    if (threadIdx.x == 0) {
        const uint64_t bytes =
            (uint64_t) rows * kCopyDwords * 4 + (uint64_t) a.NR * kAtomicDwords * 4;
        const uint64_t w = q.w;
        while (w + bytes - load_sys(q.rptr) > q.ring_bytes)
            spin_pause();
        while (__hip_atomic_load(a.listed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < a.routed)
            spin_pause();
        start_dw = w / 4;
        neww     = w + bytes;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint64_t mask = q.ring_bytes / 4 - 1;
    auto           write = [&](uint32_t j) {
        int l = 0, h = a.E; // last position with pre[l] <= j
        while (h - l > 1) {
            const int m = (l + h) / 2;
            if (pre[m] <= j)
                l = m;
            else
                h = m;
        }
        const int      e = (l + shift) % a.E;
        const uint32_t k = j - pre[l];
        const uint32_t t = a.idx[(size_t) e * a.Tmax + lo[e] + k];
        put_copy_linear(q.ring, start_dw + (uint64_t) j * kCopyDwords, mask,
                        a.src + (uint64_t) t * a.row, dst[e] + (uint64_t) k * a.row, a.row);
    };
    // The first kThreads rows get their own doorbell: the engine copies them (~0.15 us per row)
    // while the block writes the rest.
    const uint32_t first = min(rows, (uint32_t) kThreads);
    if (threadIdx.x < first)
        write(threadIdx.x);
    if (first < rows) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint64_t w = start_dw * 4 + (uint64_t) first * kCopyDwords * 4;
            store_sys(q.wptr, w);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
            store_sys(q.doorbell, w);
        }
        for (uint32_t j = first + threadIdx.x; j < rows; j += kThreads)
            write(j);
    }
    if (threadIdx.x < a.NR)
        put_atomic_add64(q.ring,
                         start_dw + (uint64_t) rows * kCopyDwords + threadIdx.x * kAtomicDwords,
                         mask, a.arrive_peer[threadIdx.x] + p * kSlot, 1);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __syncthreads();
    if (threadIdx.x == 0) {
        store_sys(q.wptr, neww);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        store_sys(q.doorbell, neww);
        a.dq[i].w = neww;
    }
}

__global__ void __launch_bounds__(kThreads) dispatch_kernel(Args a, int nb) {
    const int b = blockIdx.x;
    if (b < nb)
        route(a, b, nb);
    if (b < a.Q)
        post(a, b);
}

__global__ void __launch_bounds__(kThreads)
    wait_kernel(Args a, uint64_t expected, int64_t *group_lens, int64_t *group_offs) {
    __shared__ uint32_t lens[kMaxExperts], offs[kMaxExperts + 1];
    const int           p = a.epoch & 1;
    // The last wave waits for the arrivals while the others read this rank's column of the counts.
    if (threadIdx.x == kThreads - 1)
        while (load_sys((const uint64_t *) ((const char *) a.arrive + p * kSlot)) < expected)
            spin_pause();
    const uint64_t *mat = a.mat + (size_t) p * a.NR * a.E + a.me * a.El;
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        uint32_t t = 0;
        for (int s = 0; s < a.NR; s++) {
            uint64_t v;
            while (((v = load_sys(mat + (size_t) s * a.E + x)) >> 32) < a.epoch)
                spin_pause();
            t += (uint32_t) v;
        }
        lens[x] = t;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
    block_exclusive_scan(lens, offs, a.El);
    for (int x = threadIdx.x; x <= a.El; x += kThreads) {
        if (x < a.El)
            group_lens[x] = lens[x];
        group_offs[x] = offs[x];
    }
}

__global__ void consumed_kernel(Args a, uint64_t epoch) {
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "");
    if (threadIdx.x < a.NR)
        store_sys((uint64_t *) a.cons_peer[threadIdx.x], epoch);
}

} // namespace

class Engine {
public:
    Engine(const Config &c, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs) : cfg(c) {
        PRIMUS_TURBO_CHECK(c.num_ranks >= 1 && c.num_ranks <= kMaxRanks, "num_ranks ", c.num_ranks);
        PRIMUS_TURBO_CHECK(c.num_experts <= kMaxExperts && c.num_experts % c.num_ranks == 0,
                           "num_experts ", c.num_experts);
        PRIMUS_TURBO_CHECK(c.num_topk >= 1 && c.num_topk <= kMaxTopk, "num_topk ", c.num_topk);
        PRIMUS_TURBO_CHECK(c.num_queues >= 1 && c.num_queues <= kMaxQueues, "num_queues ",
                           c.num_queues);
        PRIMUS_TURBO_CHECK(c.row_bytes > 0 && c.row_bytes <= (1 << 30), "row_bytes ", c.row_bytes);
        int device;
        PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
        // Opened once per process and never closed: queue creation fails after a close and reopen.
        static const HSAKMT_STATUS kfd = hsaKmtOpenKFD();
        PRIMUS_TURBO_CHECK_HSAKMT(kfd);
        const uint32_t node = kfd_node_of(device);
        // Room for one epoch of one queue: its share of every expert plus the arrival atomics.
        const uint64_t rows_per_queue =
            (uint64_t) c.max_tokens * c.num_topk / c.num_queues + c.num_experts;
        const uint64_t ring_bytes = std::max<uint64_t>(
            4ull << 20, 1ull << (64 - __builtin_clzll(rows_per_queue * kCopyDwords * 8)));
        std::vector<DeviceQueue> dq;
        for (int i = 0; i < c.num_queues; i++) {
            queues.emplace_back(new SdmaQueue(node, i % 16, ring_bytes));
            dq.push_back(queues.back()->device_queue());
        }
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.dq, sizeof(DeviceQueue) * c.num_queues));
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(a.dq, dq.data(), sizeof(DeviceQueue) * c.num_queues, hipMemcpyHostToDevice));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.idx, (size_t) c.num_experts * c.max_tokens * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.cnt, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.cnt, 0, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.listed, sizeof(uint64_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.listed, 0, sizeof(uint64_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.overflow, sizeof(int)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.overflow, 0, sizeof(int)));
        const CtrlLayout L(c.num_ranks, c.num_experts);
        a.Q = c.num_queues, a.me = c.rank, a.NR = c.num_ranks, a.E = c.num_experts;
        a.El = c.num_experts / c.num_ranks, a.K = c.num_topk, a.Tmax = c.max_tokens;
        a.row = (uint32_t) c.row_bytes, a.cap = c.recv_rows;
        a.mat    = (uint64_t *) ctrl_ptrs[c.rank];
        a.arrive = (const uint64_t *) (ctrl_ptrs[c.rank] + L.arrive);
        a.cons   = (const uint64_t *) (ctrl_ptrs[c.rank] + L.cons);
        for (int g = 0; g < c.num_ranks; g++) {
            a.mat_peer[g]    = ctrl_ptrs[g];
            a.recv_peer[g]   = recv_ptrs[g];
            a.arrive_peer[g] = ctrl_ptrs[g] + L.arrive;
            a.cons_peer[g]   = ctrl_ptrs[g] + L.cons + c.rank * kSlot;
        }
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }

    ~Engine() {
        (void) hipDeviceSynchronize();
        queues.clear();
        (void) hipFree(a.dq);
        (void) hipFree(a.idx);
        (void) hipFree(a.cnt);
        (void) hipFree(a.listed);
        (void) hipFree(a.overflow);
    }

    Config                                  cfg;
    Args                                    a{};
    uint64_t                                routed = 0;
    std::vector<std::unique_ptr<SdmaQueue>> queues;
};

size_t ctrl_bytes(int num_ranks, int num_experts) {
    return CtrlLayout(num_ranks, num_experts).bytes;
}

Engine *create(const Config &config, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs) {
    return new Engine(config, recv_ptrs, ctrl_ptrs);
}

void destroy(Engine *engine) {
    delete engine;
}

void dispatch(Engine *engine, const int64_t *topk_idx, const void *x, int num_tokens,
              uint64_t epoch, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(num_tokens >= 0 && num_tokens <= engine->cfg.max_tokens, "num_tokens ",
                       num_tokens, " > max_tokens ", engine->cfg.max_tokens);
    PRIMUS_TURBO_CHECK(epoch >= 1, "epochs start at 1");
    Args a       = engine->a;
    a.topk       = topk_idx;
    a.src        = (uint64_t) x;
    a.T          = num_tokens;
    a.epoch      = epoch;
    const int nb = std::max(1, (num_tokens + kThreads - 1) / kThreads);
    a.routed = engine->routed += nb;
    dispatch_kernel<<<std::max(nb, a.Q), kThreads, 0, stream>>>(a, nb);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void wait(Engine *engine, uint64_t epoch, int64_t *group_lens, int64_t *group_offs,
          hipStream_t stream) {
    Args a                     = engine->a;
    a.epoch                    = epoch;
    const uint64_t same_parity = (epoch + (epoch & 1)) >> 1;
    wait_kernel<<<1, kThreads, 0, stream>>>(a, same_parity * a.NR * a.Q, group_lens, group_offs);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void consumed(Engine *engine, uint64_t epoch, hipStream_t stream) {
    consumed_kernel<<<1, 64, 0, stream>>>(engine->a, epoch);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

int *overflow_flag(Engine *engine) {
    return engine->a.overflow;
}

} // namespace primus_turbo::sdma_ep
