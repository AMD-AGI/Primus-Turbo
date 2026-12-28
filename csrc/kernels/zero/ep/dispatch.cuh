/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Dispatch and replay (included by ep/zero_ep.cu; the protocol is described there): route claims
// the positions and publishes the counts and metadata, post moves the rows (the queue's part is
// the architecture's, ep/<arch>/post.cuh), and local_copy_kernel copies this rank's rows to itself
// for the wait.
#pragma once

#include "kernels/zero/ep/common.cuh"

namespace primus_turbo::zero_ep {
namespace {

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
        // Every rank is done with the previous uses of both buffers: it no longer reads the count
        // matrix, the token counts or the metadata, and it consumed the rows.
        wait_routing_free(a);
        wait_staging_free(a);
        __syncthreads();
        for (int e = threadIdx.x; e < a.E; e += kThreads) {
            const uint32_t c =
                __hip_atomic_load(&cnt[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            cnt[e]              = 0;
            const uint64_t word = (a.epoch << 32) | c;
            const size_t   at   = (size_t) a.me * a.E + e;
            for (int g = 0; g < a.NR; g++)
                store_sys((uint64_t *) (a.ctrl_peer[g] + a.L.mat) + at, word);
        }
        if (threadIdx.x < a.NR)
            store_sys((uint64_t *) (a.ctrl_peer[threadIdx.x] + a.L.ntok) + a.me,
                      (a.epoch << 32) | (uint32_t) a.T);
        if (threadIdx.x == 0)
            *done = 0;
    }
    // An entry after the token's first on the same rank is marked (kRepeat): post does not send it
    // and the receiver's wait copies the first one's row into it.
    uint32_t seen = 0;
#pragma unroll
    for (int k = 0; k < kMaxTopk; k++)
        if (expert[k] >= 0) {
            const uint32_t g = 1u << (expert[k] / a.El);
            a.idx[(size_t) expert[k] * a.Tmax + bbase[expert[k]] + off[k]] =
                t | (seen & g ? kRepeat : 0u);
            seen |= g;
        }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        atomicAdd((unsigned long long *) a.listed, 1ull);
    // The engines copied the previous use's metadata to every rank before their arrivals there,
    // and every rank read its copy before it released that use.
    wait_routing_free(a);
    __syncthreads();
    if (t < a.T) {
        uint2 *meta = meta_of(a, a.me) + (size_t) t * a.K;
#pragma unroll
        for (int k = 0; k < kMaxTopk; k++) {
            if (k < a.K)
                meta[k] = {expert[k] >= 0
                               ? ((uint32_t) expert[k] << kPosBits) | (bbase[expert[k]] + off[k])
                               : kNoExpert,
                           __float_as_uint(a.probs[(size_t) t * a.K + k])};
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        atomicAdd((unsigned long long *) a.stored, 1ull);
}

} // namespace
} // namespace primus_turbo::zero_ep

// post_rows: how a queue writes its rows and signals their arrival.
#if defined(PRIMUS_TURBO_ZERO_GFX1250) && !defined(PRIMUS_TURBO_V2_TUNING)
#include "kernels/zero/ep/gfx1250/post.cuh"
#else
#include "kernels/zero/ep/gfx950/post.cuh"
#endif

namespace primus_turbo::zero_ep {
namespace {

// One block per SDMA queue: wait for the whole count matrix, place this rank's rows of each expert
// in the receiver's layout (experts in order, sources stacked in rank order inside an expert), flag
// an overflow (block 0 of a dispatch also tells the host the rows this rank receives), then
// post_rows.
__device__ void post(const Args &a, const int i) {
    __shared__ uint32_t tot[kMaxExperts], base[kMaxExperts + 1], over[kMaxRanks];
    __shared__ bool     ovf;
    const uint64_t     *mat = mat_of(a);
    // A replay writes its staging buffer without a route (whose publishing block holds this gate
    // for a dispatch).
    if (a.replay) {
        wait_staging_free(a);
        __syncthreads();
    }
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
            while ((v[s] >> 32) < a.rtag) {
                spin_pause();
                v[s] = load_sys(mat + (size_t) s * a.E + e);
            }
            check_tag(v[s], a.rtag);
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
    }
    __syncthreads();
    // In V2 the host also needs the local expert counts. Publish them before
    // the epoch word, while the host is waiting for the exact receive size.
    if (kV2Layout && i == 0 && !a.replay) {
        for (int e = threadIdx.x; e < a.El; e += kThreads)
            store_sys(a.rows_host + 1 + e, (uint64_t) tot[a.me * a.El + e]);
        zero_arch::wait_stores();
        __syncthreads();
    }
    // Every rank has the same matrix: if any receiver overflows, no rank sends a row of the epoch.
    if (threadIdx.x == 0) {
        bool any = false;
        for (int g = 0; g < a.NR; g++)
            any |= over[g] != 0;
        ovf = any;
        if (any)
            *a.overflow = 1;
        if (i == 0 && !a.replay) {
            *a.rovf             = any;
            const uint32_t rows = any ? 0 : base[(a.me + 1) * a.El] - base[a.me * a.El];
            store_sys(a.rows_host, (a.epoch << 32) | rows);
        }
    }
    __syncthreads();
    post_rows(a, i, base, below, mine, ovf);
}

__global__ void __launch_bounds__(kThreads) dispatch_kernel(Args a, int nb) {
    const int b = blockIdx.x;
    if (b < nb)
        route(a, b, nb);
    if (b < a.Q)
        post(a, b);
}

__global__ void __launch_bounds__(kThreads) replay_kernel(Args a) {
    post(a, blockIdx.x);
}

// The wait's copy of this rank's rows to itself, from a.src into a.out, after the dispatch or
// replay kernel: its post blocks saw the whole count matrix and the lists, so nothing here waits.
// Wave w of block b of nb copies rows b * kWaitWaves + w, + nb * kWaitWaves, ... of the local
// experts in order.
__device__ void local_copy(const Args &a, uint32_t b, uint32_t nb) {
    __shared__ uint32_t mine[kMaxExperts], mpre[kMaxExperts + 1], tot[kMaxExperts],
        toff[kMaxExperts + 1], below[kMaxExperts];
    if (*a.rovf) // overflow: post flagged it, nothing is copied
        return;
    const uint64_t *mat = mat_of(a) + a.me * a.El;
    for (int x = threadIdx.x; x < a.El; x += kWaitThreads) {
        uint32_t t = 0, b = 0;
        for (int s = 0; s < a.NR; s++) {
            const uint64_t v = load_tagged(mat + (size_t) s * a.E + x, a.rtag);
            t += (uint32_t) v;
            b += s < a.me ? (uint32_t) v : 0;
            if (s == a.me)
                mine[x] = (uint32_t) v;
        }
        tot[x]   = t;
        below[x] = b;
    }
    __syncthreads();
    block_exclusive_scan(mine, mpre, a.El);
    block_exclusive_scan(tot, toff, a.El);
    const uint32_t rows = mpre[a.El];
    const int      lane = lane_id(), vec = a.row / 16;
    for (uint32_t j = b * kWaitWaves + wave_id(); j < rows; j += nb * kWaitWaves) {
        int l = 0, h = a.El; // last local expert with mpre[l] <= j
        while (h - l > 1) {
            const int m = (l + h) / 2;
            if (mpre[m] <= j)
                l = m;
            else
                h = m;
        }
        const uint32_t k = j - mpre[l];
        const uint32_t t = a.idx[(size_t) (a.me * a.El + l) * a.Tmax + k] & ~kRepeat;
        const u32x4   *s = (const u32x4 *) (a.src + (uint64_t) t * a.row);
        u32x4         *d = (u32x4 *) (a.out + ((uint64_t) toff[l] + below[l] + k) * a.row);
        // Branch-free: lanes past the end load and store the row's last chunk again (the same
        // value); guarded loads or stores compile to a wait and a scratch spill per chunk.
        for (int c0 = lane; c0 < vec; c0 += kCopyUnroll * kWave) {
            u32x4 v[kCopyUnroll];
#pragma unroll
            for (int u = 0; u < kCopyUnroll; u++)
                v[u] = s[min(c0 + u * kWave, vec - 1)];
#pragma unroll
            for (int u = 0; u < kCopyUnroll; u++)
                d[min(c0 + u * kWave, vec - 1)] = v[u];
        }
    }
}

__global__ void __launch_bounds__(kWaitThreads) local_copy_kernel(Args a) {
    local_copy(a, blockIdx.x, gridDim.x);
}

} // namespace
} // namespace primus_turbo::zero_ep
