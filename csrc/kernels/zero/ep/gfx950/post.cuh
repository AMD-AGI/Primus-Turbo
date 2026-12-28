/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// How a dispatch's or replay's queue sends its rows on gfx950 (MI355X): each queue serves one
// rank (ep/gfx950/queues.cuh) and walks a slice of this rank's tokens in token order, so that the
// receiver can copy a token's row once the queue's progress word says the queue walked past it.
// Included by ep/dispatch.cuh.
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX950) && !defined(PRIMUS_TURBO_V2_TUNING)
#error "included by ep/dispatch.cuh, for gfx950 or the fixed-slot V2 benchmark"
#endif

namespace primus_turbo::zero_ep {
namespace {

// post_rows(a, i, ...): queue i of this rank, after post (ep/dispatch.cuh) read the count matrix:
// base is the exclusive scan of the experts' totals, below[u] / mine[u] the rows of expert
// threadIdx.x + u * kThreads from the ranks below this one / from this one, ovf whether some
// receiver overflowed (then no row is sent, the arrivals still are); mine is not needed here.
//
// Queue i serves rank g alone (itself with one rank) and walks its tokens
// [T j / Qg, T (j + 1) / Qg), j = qloc(i), in order: a token's row goes to the first of
// its entries on g, in g's layout (as gfx1250 places it), at the position route claimed
// (this rank's metadata). A dispatch's queue meta_queue(me, g) first copies the routing
// metadata. After the metadata and every few steps (closer together towards the end:
// kProgressTail), a FENCE writes progress_gen(sgen) |
// tokens walked into g's progress word of (me, i), so that g's wait copies the rows out
// as they land; at the end the arrivals at g and here.
__device__ __forceinline__ void post_rows(const Args &a, const int i, const uint32_t *base,
                                          const uint32_t (&below)[kPerThread],
                                          const uint32_t (&)[kPerThread], const bool &ovf) {
    __shared__ uint64_t dst[kMaxExperts];
    __shared__ uint32_t step_kept[kWaves];
    __shared__ uint64_t start_dw;
    const int           g = peer_of(a, a.me, i);
#pragma unroll
    for (int u = 0; u < kPerThread; u++) {
        const int e = threadIdx.x + u * kThreads;
        if (e >= a.E)
            break;
        if (!kV2Layout && e / a.El == g)
            dst[e] = a.stage_peer[g] + ((uint64_t) base[e] - base[g * a.El] + below[u]) * a.row;
    }
    const DeviceQueue &q    = a.dq[i];
    const uint64_t     mask = q.ring_bytes / 4 - 1;
    const int          lane = lane_id(), wave = wave_id();
    const bool         other  = g != a.me;
    const uint32_t     tlo    = (uint32_t) ((uint64_t) a.T * qloc(a, i) / a.Qg);
    const uint32_t     nt     = (uint32_t) ((uint64_t) a.T * (qloc(a, i) + 1) / a.Qg) - tlo;
    const uint32_t     steps  = (nt + kThreads - 1) / kThreads;
    const uint32_t     every  = max(1u, (steps + kProgressFences - 1) / kProgressFences);
    const uint64_t     mbytes = !a.replay && other && meta_queue(a, a.me, g) == i
                                    ? (uint64_t) a.T * a.K * sizeof(uint2)
                                    : 0;
    const uint32_t     mch    = (uint32_t) ((mbytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    const uint64_t     prog   = progress_peer(a, g, i);
    const uint32_t     gen    = progress_gen(a.sgen);
    // The last stretch of `every` steps (or fewer) also fences where the steps left halve, so that
    // few rows land after the last fence: kProgressTail halvings.
    const uint32_t tail = steps - (steps - 1) / every * every;
    if (threadIdx.x == 0) {
        const uint64_t bytes = ((uint64_t) nt + mch) * kCopyDwords * 4 +
                               ((uint64_t) steps / every + 3 + kProgressTail) * kFenceDwords * 4 +
                               2 * kAtomicDwords * 4;
        const uint64_t w = q.w;
        while (w + bytes - load_sys(q.rptr) > q.ring_bytes)
            spin_pause();
        // The positions are in this rank's metadata, which route stores (a replay's: its
        // dispatch's).
        if (!a.replay)
            while (__hip_atomic_load(a.stored, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   a.routed)
                spin_pause();
        start_dw = w / 4;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    uint64_t at = start_dw;
    if (mch) {
        if (threadIdx.x == 0) {
            const uint64_t from = (uint64_t) meta_of(a, a.me);
            const uint64_t to   = from - a.ctrl_peer[a.me] + a.ctrl_peer[g];
            for (uint32_t c = 0; c < mch; c++) {
                const uint64_t o = (uint64_t) c * kMaxCopyBytes;
                put_copy_linear(q.ring, at + c * kCopyDwords, mask, from + o, to + o,
                                (uint32_t) min<uint64_t>(mbytes - o, kMaxCopyBytes));
            }
            put_fence(q.ring, at + mch * kCopyDwords, mask, prog, gen);
        }
        at += mch * kCopyDwords + kFenceDwords;
    }
    const uint2 *meta  = meta_of(a, a.me);
    const bool   sends = other && !ovf;
    for (uint32_t s0 = 0, step = 0; s0 < nt; s0 += kThreads, step++) {
#if defined(PRIMUS_TURBO_V2_TUNING) && PEER_TDM
        // Report progress only after the corresponding TDM tiles have landed.
        if (threadIdx.x < kThreads / kTdmTile) {
            const uint32_t u = s0 + threadIdx.x * kTdmTile;
            if (u < nt)
                while (__hip_atomic_load(a.tdm_done + u / kTdmTile, __ATOMIC_ACQUIRE,
                                         __HIP_MEMORY_SCOPE_AGENT) != a.epoch)
                    spin_pause();
        }
        __syncthreads();
#else
        const uint32_t t    = tlo + s0 + threadIdx.x;
        bool           keep = false;
        uint64_t       d    = 0;
        if (sends && s0 + threadIdx.x < nt) {
            uint32_t m[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; k++)
                m[k] = k < a.K ? meta[(size_t) t * a.K + k].x : kNoExpert;
#pragma unroll
            for (int k = 0; k < kMaxTopk; k++) {
                const bool here = m[k] != kNoExpert && (int) (m[k] >> kPosBits) / a.El == g;
                if (here && !keep)
                    d = kV2Layout ? a.stage_peer[g] + ((uint64_t) a.me * a.Tmax + t) * (a.row + 128)
                                  : dst[m[k] >> kPosBits] +
                                        (uint64_t) (m[k] & ((1u << kPosBits) - 1)) * a.row;
                keep |= here;
            }
        }
        const uint64_t kept = __ballot(keep);
        if (lane == 0)
            step_kept[wave] = __popcll(kept);
        __syncthreads();
        uint32_t before = __popcll(kept & ((1ull << lane) - 1)), total = 0;
        for (int w = 0; w < kWaves; w++) {
            before += w < wave ? step_kept[w] : 0;
            total += step_kept[w];
        }
        if (keep)
            put_copy_linear(q.ring, at + (uint64_t) before * kCopyDwords, mask,
                            a.src + (uint64_t) t * a.row, d, a.row);
        at += (uint64_t) total * kCopyDwords;
#endif
        const bool     last  = s0 + kThreads >= nt;
        const uint32_t left  = steps - step - 1; // steps after this one
        bool           halve = false;
#pragma unroll
        for (uint32_t k = 1; k <= kProgressTail; k++)
            halve |= left && left == tail >> k;
        const bool fence = other && ((step + 1) % every == 0 || last || halve);
        if (fence) {
            if (threadIdx.x == 0)
                put_fence(q.ring, at, mask, prog, gen | min(s0 + kThreads, nt));
            at += kFenceDwords;
        }
        // A doorbell after every step but the last (the arrivals' doorbell follows): the
        // engine copies a step's rows (~30 us at 14 KiB rows) in far longer than the block
        // writes the next one, and must not wait for it.
#if defined(PRIMUS_TURBO_V2_TUNING) && V2_SPARSE
        // The first step includes metadata. Later TDM-only steps without a
        // progress fence have no new packet to submit.
        static_assert(PEER_TDM);
        if (!last && (fence || step == 0)) {
#elif defined(PRIMUS_TURBO_V2_TUNING) && V2_BELL > 1
        // Submit the first payload immediately. Between progress updates,
        // batch the packet writes and retain the release on each submission.
        static_assert(!PEER_TDM);
        if (!last && (fence || step % V2_BELL == 0)) {
#else
        if (!last) {
#endif
            zero_arch::release_to_engines();
            __syncthreads();
            if (threadIdx.x == 0) {
                store_sys(q.wptr, at * 4);
                zero_arch::release_to_engines();
                store_sys(q.doorbell, at * 4);
            }
        } else {
            __syncthreads(); // step_kept is rewritten by the next step
        }
    }
    // Every use writes the progress word, so that one of an earlier use never reads as this
    // one.
    if (other && nt == 0) {
        if (threadIdx.x == 0)
            put_fence(q.ring, at, mask, prog, gen);
        at += kFenceDwords;
    }
    if (threadIdx.x == 0) {
        if (other)
            put_atomic_add64(q.ring, at, mask, arrive_peer(a, g, i), 1);
        put_atomic_add64(q.ring, at + (other ? kAtomicDwords : 0), mask, arrive_peer(a, a.me, i),
                         1);
    }
    at += (other ? 2 : 1) * kAtomicDwords;
    zero_arch::release_to_engines();
    __syncthreads();
    if (threadIdx.x == 0) {
        store_sys(q.wptr, at * 4);
        zero_arch::release_to_engines();
        store_sys(q.doorbell, at * 4);
        a.dq[i].w = at * 4;
    }
}

} // namespace
} // namespace primus_turbo::zero_ep
