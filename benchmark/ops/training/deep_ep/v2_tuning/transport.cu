/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "kernels/zero/common/arch/target.h"
#ifndef PRIMUS_TURBO_ZERO_SKIP_PASS
#include <cstdint>
#include <memory>
#include <vector>

namespace primus_turbo::deep_ep::tuning {
using U = uint64_t;

U v2_ctrl_bytes(int n, int e, int t, int k);
U v2_local_bytes(int n, int e, int t, int k);

// One in-flight routing generation. The dispatcher owns the V2 heap, stream,
// queues and scratch throughout the handle's lifetime, with no replay.
struct Layout {
    Layout(int rank, int n, int e, int t, int k, int row, const std::vector<U> &heap, U dispatch,
           U combine, const std::vector<U> &control, U queues, U scratch, U partial);
    int post(U stream, U x, U idx, U weights, int tokens, U counts);
    int receive(U stream, U out, U weights, U lens, U offs);
    int combine(U stream, U y, U out, U gpp, U gp);
    struct State;

    std::shared_ptr<State> state;
};
} // namespace primus_turbo::deep_ep::tuning

#include <chrono>
#include <hip/hip_runtime.h>
#include <memory>
#include <stdexcept>
#include <thread>

// Fixed BF16 benchmark only. Keep the descriptor live through s_wait_xcnt.

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

// TDM descriptor moving one row of num_bytes between LDS byte address lds_addr and global address
// gaddr, as a 1 x n tile of 8-byte elements (as Primus-Turbo's _tdm_row). Both must be
// wave-uniform.
struct Desc {
    v4i g0;
    v8i g1;
};

__device__ __forceinline__ Desc tdm_row(uint32_t lds_addr, uint64_t gaddr, uint32_t num_bytes) {
    const uint32_t elems = num_bytes / 8;
    Desc           d;
    d.g0 = v4i{1, (int) lds_addr, (int) (uint32_t) gaddr,
               (int) ((uint32_t) (gaddr >> 32) | 0x80000000u)}; // type 2
    d.g1 = v8i{3 << 16,                                         // 8-byte elements
               (int) ((elems & 0xFFFF) << 16),                  // tensor dim0 [15:0]
               (int) ((elems >> 16) | (1u << 16)), // tensor dim0 [31:16], tensor dim1 = 1
               (int) (elems << 16),                // tile dim0
               1,                                  // tile dim1
               (int) elems,                        // dim0 stride
               0,
               0};
    return d;
}

__device__ __forceinline__ void tdm_load(uint32_t lds_addr, uint64_t gaddr, uint32_t num_bytes) {
    Desc d = tdm_row(lds_addr, gaddr, num_bytes);
    asm volatile(
        "tensor_load_to_lds %0, %1 th:TH_LOAD_NT scope:SCOPE_SYS\n\ts_wait_xcnt 0x0" ::"s"(d.g0),
        "s"(d.g1)
        : "memory");
}

__device__ __forceinline__ void tdm_store(uint32_t lds_addr, uint64_t gaddr, uint32_t num_bytes) {
    Desc d = tdm_row(lds_addr, gaddr, num_bytes);
    asm volatile(
        "tensor_store_from_lds %0, %1 th:TH_STORE_NT scope:SCOPE_SYS\n\ts_wait_xcnt 0x0" ::"s"(
            d.g0),
        "s"(d.g1)
        : "memory");
}

__device__ __forceinline__ void wait_tensor() {
    __builtin_amdgcn_s_wait_tensorcnt(0);
}

extern __shared__ __attribute__((aligned(256))) char tdm_lds[];
__device__ __forceinline__ uint32_t                  tdm_buffer(uint32_t w, uint32_t row) {
    const uint32_t base = (uint32_t) (uintptr_t) (__attribute__((address_space(3))) char *) tdm_lds;
    return base + __builtin_amdgcn_readfirstlane(w) * row;
}

#define PRIMUS_TURBO_DEEP_EP_V2_LAYOUT
#include "kernels/zero/ep/combine.cuh"
#include "kernels/zero/ep/wait.cuh"
#undef PRIMUS_TURBO_DEEP_EP_V2_LAYOUT

namespace primus_turbo::deep_ep::tuning {
using namespace primus_turbo::zero_ep;
struct Layout::State {
    hipStream_t sender{};
    hipEvent_t  route_ready{}, posted{};
    uint64_t    validation = 0;
    Args        a{};
    int         cus, rows, tokens;
    ReleaseArgs release{};
    ~State() {
        if (posted)
            (void) hipEventDestroy(posted);
        if (route_ready)
            (void) hipEventDestroy(route_ready);
        if (sender)
            (void) hipStreamDestroy(sender);
        if (a.rows_host)
            (void) hipHostFree(a.rows_host);
    }
};

namespace {
using Pipeline = Layout::State;
void check_hip(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

std::unique_ptr<Pipeline> v2_init(int rank, int n, int e, int t, int k, int row,
                                  const std::vector<uint64_t> &heap, uint64_t dispatch,
                                  uint64_t combine, const std::vector<uint64_t> &control,
                                  uint64_t queues, uint64_t scratch, uint64_t partial) {
    if (e != 256 || t > 8192 || row != 14336 || (n != 2 && n != 4) || rank < 0 || rank >= n ||
        e % n || e <= 0 || e > kMaxExperts || t <= 0 || t > 16384 || k != 8 || row % 128 ||
        row <= 0 || row > 32768 || !queues || (int) heap.size() != n || (int) control.size() != n)
        throw std::invalid_argument("Invalid V2 expert layout");
    auto  p = std::make_unique<Pipeline>();
    Args &a = p->a;
    int   dev;
    check_hip(hipGetDevice(&dev));
    check_hip(hipDeviceGetAttribute(&p->cus, hipDeviceAttributeMultiprocessorCount, dev));
    a.me      = rank;
    a.NR      = n;
    a.E       = e;
    a.El      = e / n;
    a.Tmax    = t;
    a.K       = k;
    a.row     = row;
    a.Q       = n - 1;
    a.Qg      = 1;
    a.dq      = (DeviceQueue *) queues;
    a.L       = RoutingLayout(n, e, t, k);
    a.cap     = (int64_t) n * t * k; // expanded output allocated at its exact size, not in V2 slots
    auto ll   = LocalLayout(n, e, t);
    a.idx     = (uint32_t *) (scratch + ll.idx);
    a.cbase   = (uint32_t *) (scratch + ll.cbase);
    a.ccnt    = (uint32_t *) (scratch + ll.ccnt);
    a.ctok    = (uint32_t *) (scratch + ll.ctok);
    a.ready   = (uint64_t *) (scratch + ll.ready);
    a.rovf    = (uint32_t *) (scratch + ll.rovf);
    auto rest = scratch + ll.bytes;
    a.listed  = (uint64_t *) rest;
    a.stored  = a.listed + 1;
    a.overflow = (int *) (rest + 16);
    a.fdone    = (uint32_t *) (rest + 32);
    a.cnt      = (uint32_t *) (rest + 256);
    a.hits     = a.cnt + 2 * e + 2;
    a.part     = partial;
    a.tdm_done = (uint64_t *) (rest + 4096 + 4ull * n * t + 8ull * e);
    check_hip(hipStreamCreateWithFlags(&p->sender, hipStreamNonBlocking));
    check_hip(hipEventCreateWithFlags(&p->route_ready, hipEventDisableTiming));
    check_hip(hipEventCreateWithFlags(&p->posted, hipEventDisableTiming));
    check_hip(hipHostMalloc((void **) &a.rows_host, (2 + a.El) * 8, hipHostMallocCoherent));
    memset(a.rows_host, 0, (2 + a.El) * 8);
    auto &rel = p->release;
    rel.n     = 2;
    rel.NR    = n;
    for (int i = 0; i < n; i++) {
        a.ctrl_peer[i]  = control[i];
        a.ssig_peer[i]  = control[i] + a.L.bytes;
        a.cctrl_peer[i] = a.ssig_peer[i] + kStagingSignal;
        a.stage_peer[i] = heap[i] + dispatch;
        a.crecv_peer[i] = heap[i] + combine;
        rel.word[0][i]  = a.ctrl_peer[i] + a.L.rcons + rank * kWordStride;
        rel.word[1][i]  = a.ssig_peer[i] + kStagingCons + rank * kWordStride;
    }
    a.crecv = a.crecv_peer[rank];
    return p;
}
// Check the entire local top-8 input before any route, staging buffer or
// queue is touched. Each source writes its own word on each peer. A rank cannot
// start vote v+2 without seeing every rank's v+1, so two banks suffice even for
// repeated invalid calls. A rejected vote consumes no data or release epoch.
__global__ void validate_routes(Args a, uint64_t vote, const int64_t *idx, int tokens) {
    bool bad = tokens < 0 || tokens > a.Tmax;
    if (!bad) {
        for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < tokens;
             t += blockDim.x * gridDim.x) {
            int64_t ids[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int64_t e = idx[t * 8 + k];
                bad |= e < -1 || e >= a.E;
#pragma unroll
                for (int j = 0; j < k; ++j)
                    bad |= e >= 0 && e == ids[j];
                ids[k] = e;
            }
        }
    }
    int invalid = __syncthreads_or(bad);
#if V2_VOTE
    // The first 1024 words cover the largest TDM grid. Reserve a separate
    // counter and one flag per validation block in the zeroed local scratch.
    // Only the last block visits the peer words, with no grid-wide spin.
    __shared__ bool last;
    auto           *flags = a.tdm_done + 1024;
    if (threadIdx.x == 0) {
        __hip_atomic_store(flags + blockIdx.x, (uint64_t) invalid, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
        last = __hip_atomic_fetch_add(flags + 32, 1ull, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last)
        return;
    invalid = __syncthreads_or(
        threadIdx.x < gridDim.x &&
        __hip_atomic_load(flags + threadIdx.x, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    if (threadIdx.x == 0)
        __hip_atomic_store(flags + 32, 0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
    const int peer   = threadIdx.x;
    bool      reject = false;
    if (peer < a.NR) {
        const uint64_t offset = kCombineCtrl + (vote & 1) * a.NR * kWordStride;
        store_sys((uint64_t *) (a.cctrl_peer[peer] + offset + a.me * kWordStride),
                  (vote << 32) | (uint32_t) invalid);
        const auto *word = (const uint64_t *) (a.cctrl_peer[a.me] + offset + peer * kWordStride);
        reject           = (uint32_t) load_tagged(word, vote) != 0;
    }
    invalid = __syncthreads_or(reject);
    if (threadIdx.x == 0)
        store_sys(a.rows_host + 1 + a.El, (vote << 32) | (uint32_t) invalid);
}

uint32_t wait_host(const uint64_t *word, uint64_t epoch) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const uint64_t value = __atomic_load_n(word, __ATOMIC_ACQUIRE);
        if ((value >> 32) == epoch)
            return (uint32_t) value;
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(60))
            throw std::runtime_error("V2 expert layout timed out waiting for its peers");
        std::this_thread::yield();
    }
}

__global__ void route_only(Args a, int nb) {
    route(a, blockIdx.x, nb);
}

// For a shared fixed-slot dispatch the sending grid can run concurrently
// with local_copy and the progress-driven wait. The sender waits for the
// routing launch, the host still waits for post's exact count publication.
__global__ __launch_bounds__(256) void transport(Args a) {
    const int b = blockIdx.x;
    if (b < a.Q)
        return post(a, b);
#if PEER_TDM
    const int tile = b - a.Q;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    if (w < V2_WAVES) {
        uint32_t lds   = tdm_buffer(w, a.row);
        int      begin = tile * kTdmTile;
        for (int t = begin + w; t < min(a.T, begin + kTdmTile); t += V2_WAVES) {
            uint32_t peers = 0;
            for (int k = 0; k < 8; k++) {
                int e = int(a.topk[(uint64_t) t * 8 + k]);
                if (e >= 0)
                    peers |= 1u << (e / a.El);
            }
            peers = __builtin_amdgcn_readfirstlane(peers & ~(1u << a.me));
            if (peers) {
                tdm_load(lds, a.src + (uint64_t) t * a.row, a.row);
                wait_tensor();
                for (int g = 0; g < a.NR; g++) {
                    if (peers & (1u << g)) {
                        uint64_t dest =
                            a.stage_peer[g] + ((uint64_t) a.me * a.Tmax + t) * (a.row + 128);
                        tdm_store(lds, dest, a.row);
#if !V2_FANOUT
                        wait_tensor();
#endif
                    }
                }
#if V2_FANOUT
                // All stores read the same LDS row. Wait before reusing it
                // or publishing tile progress. Each descriptor has its own xcnt wait.
                wait_tensor();
#endif
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_store(a.tdm_done + tile, a.epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
}

int v2_post(Pipeline *p, hipStream_t stream, uint64_t x, uint64_t idx, uint64_t prob, int tokens,
            uint64_t *counts) {
    auto &a = p->a;
    if (tokens != a.Tmax)
        return -2;
    if (a.epoch >= 0x7ffffffe || p->validation >= 0xfffffffe || a.cseq != a.epoch)
        return -2;
    ++p->validation;
    static_assert(kThreads * 32 >= 8192 && kTdmTile * 1024 >= 8192);
    int blocks = V2_VOTE ? (tokens + kThreads - 1) / kThreads : 1;
    validate_routes<<<blocks, kThreads, 0, stream>>>(a, p->validation, (const int64_t *) idx,
                                                     tokens);
    check_hip(hipGetLastError());
    if (wait_host(a.rows_host + 1 + a.El, p->validation))
        return -8;
    ++a.epoch;
    a.rtag = a.rgen = a.sgen = a.epoch;
    a.replay                 = 0;
    a.src                    = x;
    a.T = p->tokens = tokens;
    a.topk          = (const int64_t *) idx;
    a.probs         = (const float *) prob;
    int nb          = std::max(1, (tokens + kThreads - 1) / kThreads);
    a.routed += nb;
    route_only<<<nb, kThreads, 0, stream>>>(a, nb);
    check_hip(hipGetLastError());
    check_hip(hipEventRecord(p->route_ready, stream));
    check_hip(hipStreamWaitEvent(p->sender, p->route_ready, 0));
    int grid = a.Q + (PEER_TDM ? (tokens + kTdmTile - 1) / kTdmTile : 0);
    transport<<<grid, kThreads, PEER_TDM ? V2_WAVES * a.row : 0, p->sender>>>(a);
    check_hip(hipGetLastError());
    check_hip(hipEventRecord(p->posted, p->sender));
    check_hip(hipGetLastError());
    p->rows = (int) wait_host(a.rows_host, a.epoch);
    if (p->rows < 0 || p->rows > a.cap)
        return -3;
    for (int e = 0; e < a.El; e++)
        counts[e] = a.rows_host[e + 1];
    return p->rows;
}
int v2_receive(Pipeline *p, hipStream_t stream, uint64_t out, uint64_t prob, int64_t *lens,
               int64_t *offs) {
    Args a = p->a;
    a.out  = out;
    int nl =
        std::max(1, std::min(local_copy_cus(p->cus), (a.T * a.K + kWaitWaves - 1) / kWaitWaves));
    if (!MERGE)
        local_copy_kernel<<<nl, kWaitThreads, 0, stream>>>(a);
    check_hip(hipGetLastError());
    int nx = std::min(wait_expand_cus(p->cus), ((a.NR - 1) * a.Tmax + kWaitWaves - 1) / kWaitWaves);
    wait_kernel<<<1 + nx + (MERGE ? nl : 0), kWaitThreads, 0, stream>>>(a, a.sgen, lens, offs, nx);
    check_hip(hipGetLastError());
    check_hip(hipStreamWaitEvent(stream, p->posted, 0));
    if (a.replay)
        return 0;
    dim3 grid((a.Tmax * a.K + kThreads - 1) / kThreads, a.NR);
    permuted_probs_kernel<<<grid, kThreads, 0, stream>>>(a, (float *) prob);
    check_hip(hipGetLastError());
    return 0;
}
// The previous combine releases staging. The original route stays in use until
// all ranks release the second generation; no interleaved handles are allowed.

#if SIGNAL_AFTER
// All remote stores have reached system scope and the entire grid is done.
// Each queue has a unique peer. Publish both phase markers, not row data.
__global__ void signal_return(Args a) {
    int i = threadIdx.x;
    if (i < a.Q) {
        int s = group_source(a, a.me, i, 1);
        for (int ph = 0; ph < 2; ph++)
            store_sys((uint32_t *) carrive_of(a, s, a.me, ph, i), (uint32_t) a.cseq);
    }
}
#endif
int v2_combine(Pipeline *p, hipStream_t stream, const uint4 *y, uint4 *out, const float *gpp,
               float *gp) {
    auto &a = p->a;
    if (a.cseq + 1 != a.epoch)
        return -5;
    if (p->tokens && (gp != nullptr) != bool(a.replay))
        return -7;
    a.gpp    = gpp;
    a.gprobs = gp;
    a.cseq   = a.epoch;
    int nb   = a.Q * (1 + reduce_chunks(a.NR, a.Q, a.Tmax)) + (a.Tmax + kRedTok - 1) / kRedTok;
    combine_kernel<<<nb, kThreads, (RETURN_TDM || RESERVE_LDS) ? kRedTok * a.row : 0, stream>>>(a,
                                                                                                y);
    check_hip(hipGetLastError());
#if SIGNAL_AFTER
    signal_return<<<1, 32, 0, stream>>>(a);
    check_hip(hipGetLastError());
#endif
    int nf = std::max(1, (p->tokens + kFinalTok - 1) / kFinalTok);
    if (a.NR == 8)
        combine_final_kernel<8><<<nf, kFinalThreads, 0, stream>>>(a, out, p->tokens);
    else if (a.NR == 4)
        combine_final_kernel<4><<<nf, kFinalThreads, 0, stream>>>(a, out, p->tokens);
    else
        combine_final_kernel<2><<<nf, kFinalThreads, 0, stream>>>(a, out, p->tokens);
    check_hip(hipGetLastError());
    p->release.value[0] = p->release.value[1] = a.epoch;
    release_kernel<<<1, kMaxRelease * kMaxRanks, 0, stream>>>(p->release);
    check_hip(hipGetLastError());
    return 0;
}
} // namespace

uint64_t v2_ctrl_bytes(int n, int e, int t, int k) {
    return RoutingLayout(n, e, t, k).bytes + kStagingSignal + kCombineCtrl + 2 * n * kWordStride;
}
uint64_t v2_local_bytes(int n, int e, int t, int k) {
    return LocalLayout(n, e, t).bytes + 4096 + 4ull * n * t + 8ull * e +
           (1024 + 33) * sizeof(uint64_t);
}

Layout::Layout(int rank, int n, int e, int t, int k, int row, const std::vector<U> &heap,
               U dispatch, U combine, const std::vector<U> &control, U queues, U scratch,
               U partial) {
    state =
        v2_init(rank, n, e, t, k, row, heap, dispatch, combine, control, queues, scratch, partial);
}
int Layout::post(U stream, U x, U idx, U weights, int tokens, U counts) {
    return v2_post(state.get(), (hipStream_t) stream, x, idx, weights, tokens, (U *) counts);
}
int Layout::receive(U stream, U out, U weights, U lens, U offs) {
    return v2_receive(state.get(), (hipStream_t) stream, out, weights, (int64_t *) lens,
                      (int64_t *) offs);
}
int Layout::combine(U stream, U y, U out, U gpp, U gp) {
    return v2_combine(state.get(), (hipStream_t) stream, (const uint4 *) y, (uint4 *) out,
                      (const float *) gpp, (float *) gp);
}
} // namespace primus_turbo::deep_ep::tuning

// Experimental gfx1250 forward experiment. A route is consumed exactly once.
namespace primus_turbo::deep_ep::tuning {
namespace {
// Each source's metadata is already replicated on every rank. Count unique
// tokens per destination in 256-row tiles and remember each token's local slot.
__global__ void tiles(Args a, int *tile, int *head, int *slot) {
    const int s = blockIdx.y, t = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x % 32;
    const int n = a.NR, tile_count = gridDim.x;
    unsigned  mask = 0;
    if (t < a.ctok[s]) {
        auto meta = meta_of(a, s) + size_t(t) * a.K;
        for (int k = 0; k < a.K; k++) {
            unsigned r = meta[k].x;
            if (r != kNoExpert)
                mask |= 1u << ((r >> kPosBits) / a.El);
        }
    }
    __shared__ unsigned ranks[8][8];
    for (int g = 0; g < n; g++) {
        unsigned ballot = __ballot((mask >> g) & 1);
        if (!lane)
            ranks[g][threadIdx.x / 32] = ballot;
    }
    __syncthreads();
    for (int g = 0; g < n; g++) {
        if (threadIdx.x == 0) {
            int count = 0;
            for (int w = 0; w < 8; w++)
                count += __popc(ranks[g][w]);
            tile[(s * n + g) * tile_count + blockIdx.x] = count;
        }
        if (t < a.ctok[s] && (s == a.me || g == a.me)) {
            int at = -1;
            if (mask & (1u << g)) {
                at = __popc(ranks[g][threadIdx.x / 32] & ((1u << lane) - 1));
                for (int w = 0; w < int(threadIdx.x / 32); w++)
                    at += __popc(ranks[g][w]);
            }
            if (s == a.me)
                head[t * n + g] = at;
            if (g == a.me)
                slot[s * a.Tmax + t] = at;
        }
    }
}
__global__ void prefixes(Args a, int *tile, int *rank_prefix, int blocks) {
    int d = threadIdx.x;
    if (d >= a.NR)
        return;
    int sum = 0;
    for (int s = 0; s < a.NR; s++) {
        int t = 0;
        for (int b = 0; b < blocks; b++) {
            int &v = tile[(s * a.NR + d) * blocks + b];
            int  c = v;
            v      = t;
            t += c;
        }
        sum += t;
        rank_prefix[s * a.NR + d] = sum;
    }
}
__global__ void map_rows(Args a, const int *tile, int *head, int *slot, int *rmap, int *src_idx,
                         const int *rank_prefix) {
    int s = blockIdx.y, t = blockIdx.x * 256 + threadIdx.x, n = a.NR, me = a.me;
    if (t >= a.ctok[s])
        return;
    if (s == me) {
        for (int d = 0; d < n; d++) {
            int &v = head[t * n + d];
            if (v >= 0)
                v += tile[(me * n + d) * gridDim.x + blockIdx.x];
        }
    }
    int at = slot[s * a.Tmax + t];
    if (at < 0)
        return;
    at += tile[(s * n + me) * gridDim.x + blockIdx.x] + (s ? rank_prefix[(s - 1) * n + me] : 0);
    int *m     = rmap + at * (2 * a.El + 1);
    int  count = 0;
    for (int k = 0; k < a.K; k++) {
        unsigned code = meta_of(a, s)[size_t(t) * a.K + k].x;
        if (code == kNoExpert || int(code >> kPosBits) / a.El != me)
            continue;
        int row = a.cbase[s * a.El + ((code >> kPosBits) % a.El)] + (code & ((1u << kPosBits) - 1));
        m[count]        = row + 1; // Turbo unpermute uses one-based expert-major rows.
        m[a.El + count] = k;
        count++;
    }
    m[2 * a.El] = count;
    src_idx[at] = t;
}
// Native V2 supplies deduplicated row -> source token and expert-major row IDs.
// The final reduction at the owner needs one descriptor per remote rank hit.
// The local term retains one descriptor per local expert.
__global__ void set_routes(Args a, const int *head) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < a.E)
        a.cbase[j] = 0;
    if (j < a.NR)
        a.ctok[j] = a.T;
    if (j >= a.T * a.NR)
        return;
    int  s = j / a.T, t = j % a.T, k = 0;
    auto p = meta_of(a, s) + size_t(t) * a.K;
    if (s == a.me)
        for (int g = 0; g < a.NR; g++) {
            if (g != s && head[t * a.NR + g] >= 0)
                p[k++].x = unsigned(g * a.El) << kPosBits;
        }
    for (; k < a.K; k++)
        p[k].x = kNoExpert;
}
__global__ void import_rows(Args a, int rows, const int *rank_prefix, const int *src_idx,
                            const int *head, const int *rmap) {
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows)
        return;
    int s = 0;
    while (s < a.NR && r >= rank_prefix[s * a.NR + a.me])
        s++;
    if (s >= a.NR)
        return;
    int        t = src_idx[r];
    auto       p = meta_of(a, s) + size_t(t) * a.K;
    const int *m = rmap + r * (2 * a.El + 1);
    int        k = 0;
    if (s == a.me)
        for (int g = 0; g < a.NR; g++)
            k += (g != s && head[t * a.NR + g] >= 0);
    for (int j = 0; j < m[2 * a.El]; j++)
        p[k++].x = (unsigned(a.me * a.El) << kPosBits) | unsigned(m[j] - 1);
}
} // namespace
void make_compact(Layout &l, U st, U tile, U head, U slot, U rmap, U srcidx, U ranks) {
    auto *p      = l.state.get();
    Args  a      = p->a;
    auto  stream = (hipStream_t) st;
    int   nb     = (a.Tmax + 255) / 256;
    dim3  grid(nb, a.NR);
    tiles<<<grid, 256, 0, stream>>>(a, (int *) tile, (int *) head, (int *) slot);
    check_hip(hipGetLastError());
    prefixes<<<1, 32, 0, stream>>>(a, (int *) tile, (int *) ranks, nb);
    check_hip(hipGetLastError());
    map_rows<<<grid, 256, 0, stream>>>(a, (int *) tile, (int *) head, (int *) slot, (int *) rmap,
                                       (int *) srcidx, (int *) ranks);
    check_hip(hipGetLastError());
}
void finish_compact(Layout &l, U st) {
    auto *p = l.state.get();
    auto &a = p->a;
    if (a.epoch != a.cseq + 1)
        throw std::runtime_error("No pending expert dispatch");
    a.cseq              = a.epoch;
    p->release.value[0] = p->release.value[1] = a.epoch;
    release_kernel<<<1, kMaxRelease * kMaxRanks, 0, (hipStream_t) st>>>(p->release);
    check_hip(hipGetLastError());
}
void from_compact(Layout &l, U st, int tokens, int rows, U ranks, U srcidx, U head, U rmap) {
    auto *p = l.state.get();
    auto &a = p->a;
    if (tokens <= 0 || tokens > a.Tmax || a.cseq != a.epoch || a.epoch >= 0x7ffffffe)
        throw std::runtime_error("Invalid compact input");
    a.T = p->tokens = tokens;
    ++a.epoch;
    a.rtag = a.rgen = a.sgen = a.epoch;
    auto stream              = (hipStream_t) st;
    set_routes<<<(std::max(a.E, a.NR * tokens) + 255) / 256, 256, 0, stream>>>(a, (int *) head);
    check_hip(hipGetLastError());
    if (rows)
        import_rows<<<(rows + 255) / 256, 256, 0, stream>>>(a, rows, (int *) ranks, (int *) srcidx,
                                                            (int *) head, (int *) rmap);
    check_hip(hipGetLastError());
}
} // namespace primus_turbo::deep_ep::tuning

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
PYBIND11_MODULE(MODULE_NAME, m) {
    using namespace primus_turbo::deep_ep::tuning;
    m.def("expert_control_bytes", &v2_ctrl_bytes);
    m.def("expert_local_bytes", &v2_local_bytes);
    pybind11::class_<Layout>(m, "ExpertLayout", pybind11::module_local())
        .def(pybind11::init<int, int, int, int, int, int, const std::vector<U> &, U, U,
                            const std::vector<U> &, U, U, U>())
        .def("post", &Layout::post)
        .def("receive", &Layout::receive)
        .def("combine", &Layout::combine);
    m.attr("tdm")          = bool(PEER_TDM);
    m.attr("return_tdm")   = bool(RETURN_TDM);
    m.attr("direct")       = bool(DIRECT_LDS);
    m.attr("signal_after") = bool(SIGNAL_AFTER);
    m.def("to_compact", &make_compact);
    m.def("release", &finish_compact);
    m.def("from_compact", &from_compact);
}

#endif
