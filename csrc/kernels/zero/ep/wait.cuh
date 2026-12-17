/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The wait (included by ep/zero_ep.cu; the protocol is described there): block 0 of wait_kernel
// reads the counts and spins until every (source, queue) arrived, the other blocks copy the rows
// from the other ranks out of the staging buffer as they land (expand; how they find landed rows is
// the architecture's, ep/<arch>/expand.cuh). Also counts_kernel and permuted_probs_kernel, which
// read a dispatch's routing.
#pragma once

#include "kernels/zero/ep/common.cuh"

namespace primus_turbo::zero_ep {
namespace {

// A token's entry here that is not on this rank's experts.
constexpr uint32_t kNoRow = ~0u;

// Token t of source s here: dst[k] the row of entry k if its expert is here, else kNoRow; src the
// row of the first entry here (where the sender put the token's row in the staging buffer), with
// its expert ef and position sf; returns the entries here.
__device__ __forceinline__ int token_entries(const Args &a, int s, uint32_t t,
                                             uint32_t (&dst)[kMaxTopk], uint32_t &src, uint32_t &ef,
                                             uint32_t &sf) {
    const uint2    *meta = meta_of(a, s) + (size_t) t * a.K;
    const uint32_t *cb   = a.cbase + (size_t) s * a.El;
    uint32_t        m[kMaxTopk];
#pragma unroll
    for (int k = 0; k < kMaxTopk; k++)
        m[k] = k < a.K ? zero_arch::load_engine(&meta[k].x) : kNoExpert;
    int nh = 0;
#pragma unroll
    for (int k = 0; k < kMaxTopk; k++) {
        const bool     here = m[k] != kNoExpert && (int) (m[k] >> kPosBits) / a.El == a.me;
        const uint32_t pos  = m[k] & ((1u << kPosBits) - 1);
        const uint32_t row  = here ? cb[(m[k] >> kPosBits) % a.El] + pos : kNoRow;
        dst[k]              = row;
        if (here && !nh)
            src = row, ef = m[k] >> kPosBits, sf = pos;
        nh += here;
    }
    return nh;
}

// The wave copies lane l's token from the staging buffer (rows at base) into all of its entries
// here.
__device__ __forceinline__ void copy_token(const Args &a, int l, const uint32_t (&dst)[kMaxTopk],
                                           uint32_t src, uint64_t base) {
    const int lane = lane_id(), vec = a.row / 16;
    // Lane k takes item l's dst[k].
    uint32_t row = kNoRow;
#pragma unroll
    for (int k = 0; k < kMaxTopk; k++) {
        const uint32_t d = __shfl(dst[k], l);
        row              = lane == k ? d : row;
    }
    const uint64_t              rest = __ballot(row != kNoRow);
    const zero_arch::EngineRows sp((const void *) (base + (uint64_t) __shfl(src, l) * a.row),
                                   a.row);
    // Branch-free as in local_copy_kernel: lanes past the end redo the last chunk.
    for (int c0 = lane; c0 < vec; c0 += kCopyUnroll * kWave) {
        u32x4 v[kCopyUnroll];
#pragma unroll
        for (int u = 0; u < kCopyUnroll; u++)
            v[u] = sp[min(c0 + u * kWave, vec - 1)];
        for (uint64_t r = rest; r; r &= r - 1) {
            auto *d = (u32x4 *) (a.out + (uint64_t) __shfl(row, __builtin_ctzll(r)) * a.row);
#pragma unroll
            for (int u = 0; u < kCopyUnroll; u++)
                d[min(c0 + u * kWave, vec - 1)] = v[u];
        }
    }
}

} // namespace
} // namespace primus_turbo::zero_ep

// expand_rows: which tokens a wave copies, and how it knows their rows landed.
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
#include "kernels/zero/ep/gfx1250/expand.cuh"
#else
#include "kernels/zero/ep/gfx950/expand.cuh"
#endif

namespace primus_turbo::zero_ep {
namespace {

// The blocks of wait_kernel after the first: other ranks sent a token's row once (to its first
// entry here, in the staging buffer); copy it into all of the token's entries here in a.out. The W
// waves find their tokens' entries here and copy each row once it has landed, so most of the
// copies run while the engines still move the rest (expand_rows).
__device__ void expand(const Args &a, uint64_t expected) {
    if (*a.rovf)
        return; // overflow: nothing was sent
    // A dispatch's wait (block 0) writes cbase, ccnt and ctok; a replay's are its dispatch's.
    if (!a.replay) {
        if (threadIdx.x == 0)
            while (__hip_atomic_load(a.ready, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < a.epoch)
                spin_pause();
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    const uint32_t W  = (gridDim.x - 1) * kWaitWaves;
    const uint32_t gw = (blockIdx.x - 1) * kWaitWaves + wave_id();
    expand_rows(a, expected, W, gw);
}

// wait, block 0: this rank's column of the counts gives group_lens / offs (all zero if the epoch
// overflowed) and the row of position 0 and the rows of every (source, local expert) and each
// source's token count; then it spins until the staging buffer's word of every
// (source, queue) holds its use count. The other blocks copy the rows out meanwhile.
__global__ void __launch_bounds__(kWaitThreads)
    wait_kernel(Args a, uint64_t expected, int64_t *group_lens, int64_t *group_offs) {
    static_assert(kThreads >= kMaxRanks * kMaxQueues, "a thread per arrival word");
    if (blockIdx.x)
        return expand(a, expected);
    if (kWaitThreads > kThreads && threadIdx.x >= kThreads)
        return;
    __shared__ uint32_t lens[kMaxExperts], offs[kMaxExperts + 1], cnt[kMaxExperts];
    // Thread s * kMaxQueues + i checks the word of (source s, queue i) last; its first load is in
    // flight meanwhile.
    const uint64_t *word = arrive_of(a) + threadIdx.x;
    const bool      checks =
        threadIdx.x < a.NR * kMaxQueues && threadIdx.x % kMaxQueues < a.Q &&
        arrives(a, (int) (threadIdx.x / kMaxQueues), (int) (threadIdx.x % kMaxQueues));
    uint64_t        got = checks ? load_sys(word) : expected;
    const uint64_t *mat = mat_of(a) + a.me * a.El;
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        uint32_t t = 0;
        for (int s = 0; s < a.NR; s++) {
            const uint64_t v = load_tagged(mat + (size_t) s * a.E + x, a.rtag);
            t += (uint32_t) v;
            cnt[s * a.El + x] = (uint32_t) v;
        }
        lens[x] = t;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
    block_exclusive_scan(lens, offs, a.El);
    const bool ovf = *a.rovf;
    for (int x = threadIdx.x; x <= a.El; x += kThreads) {
        if (x < a.El)
            group_lens[x] = ovf ? 0 : lens[x];
        group_offs[x] = ovf ? 0 : offs[x];
    }
    // A replay's rows follow its dispatch's layout, for which wait already kept these. Combine
    // needs them even after an overflow: it still signals every rank, with nothing to add.
    if (!a.replay) {
        for (int x = threadIdx.x; x < a.El; x += kThreads) {
            uint32_t r = offs[x];
            for (int s = 0; s < a.NR; s++) {
                const size_t at = (size_t) s * a.El + x;
                a.cbase[at]     = r;
                a.ccnt[at]      = cnt[s * a.El + x];
                r += cnt[s * a.El + x];
            }
        }
        if (threadIdx.x < a.NR) {
            const uint64_t *ntok = (const uint64_t *) (a.ctrl_peer[a.me] + a.L.ntok);
            a.ctok[threadIdx.x]  = (uint32_t) load_tagged(ntok + threadIdx.x, a.epoch);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_store(a.ready, a.epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    while (got < expected) {
        spin_pause();
        got = load_sys(word);
    }
    if (got > expected)
        __builtin_trap();
}

// group_lens / offs as wait_kernel's block 0 writes them, after the dispatch kernel: its post
// blocks saw the whole count matrix and set rovf, so nothing here waits.
__global__ void __launch_bounds__(kThreads)
    counts_kernel(Args a, int64_t *group_lens, int64_t *group_offs) {
    __shared__ uint32_t lens[kMaxExperts], offs[kMaxExperts + 1];
    const uint64_t     *mat = mat_of(a) + a.me * a.El;
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        uint32_t t = 0;
        for (int s = 0; s < a.NR; s++)
            t += (uint32_t) load_tagged(mat + (size_t) s * a.E + x, a.rtag);
        lens[x] = t;
    }
    __syncthreads();
    block_exclusive_scan(lens, offs, a.El);
    const bool ovf = *a.rovf;
    for (int x = threadIdx.x; x <= a.El; x += kThreads) {
        if (x < a.El)
            group_lens[x] = ovf ? 0 : lens[x];
        group_offs[x] = ovf ? 0 : offs[x];
    }
}

// The prob of every received row of a dispatch, grid (Tmax * K / kThreads, NR): thread j of
// column s handles entry j of source s's metadata. Nothing after an overflow.
__global__ void __launch_bounds__(kThreads) permuted_probs_kernel(Args a, float *out) {
    const int    s = blockIdx.y;
    const size_t j = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if (*a.rovf || j >= (size_t) a.ctok[s] * a.K)
        return;
    const uint2 e = meta_of(a, s)[j];
    if (e.x == kNoExpert || (int) (e.x >> kPosBits) / a.El != a.me)
        return;
    out[a.cbase[(size_t) s * a.El + (e.x >> kPosBits) % a.El] + (e.x & ((1u << kPosBits) - 1))] =
        __uint_as_float(e.y);
}

} // namespace
} // namespace primus_turbo::zero_ep
