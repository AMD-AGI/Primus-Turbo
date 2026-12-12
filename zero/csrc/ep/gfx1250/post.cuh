/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// How a dispatch's or replay's queue sends its rows on gfx1250 (MI455X). Queue i takes slice
// (i + e) % Q of this rank's rows of every expert e for every other rank, walks the receivers from
// me + i on (ep/gfx1250/queues.cuh) and writes the rows as COPY_LINEAR into their staging buffers,
// then one ATOMIC add per receiver into the staging buffer's word of (me, i) there. With 256-byte
// rows (expands_early) each receiver's arrival follows right after its rows, so that its wait
// copies them out as they land; otherwise the arrivals all follow the rows. Write pointer and
// doorbell after the first kThreads rows and again at the end. A dispatch's queue meta_queue(me, g)
// also copies this rank's routing metadata to g, before its arrival there. Included by
// ep/dispatch.cuh.
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by ep/dispatch.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

// post_rows(a, i, ...): queue i of this rank, after post (ep/dispatch.cuh) read the count matrix:
// base is the exclusive scan of the experts' totals, below[u] / mine[u] the rows of expert
// threadIdx.x + u * kThreads from the ranks below this one / from this one, ovf whether some
// receiver overflowed (then no row is sent, the arrivals still are).
__device__ __forceinline__ void post_rows(const Args &a, const int i, const uint32_t *base,
                                          const uint32_t (&below)[kPerThread],
                                          const uint32_t (&mine)[kPerThread], const bool &ovf) {
    __shared__ uint32_t n[kMaxExperts], pre[kMaxExperts + 1], lo[kMaxExperts];
    __shared__ uint64_t dst[kMaxExperts];
    __shared__ uint32_t step_kept[kWaves], xoff[kMaxRanks + 1], segk[kMaxRanks];
    __shared__ uint64_t start_dw;
    // Queue i walks the ranks from walk_start on (me + i, so that at any time the queues of every
    // rank spread over all receivers instead of all sending to the same one) and sends rows to
    // the ones it serves. n and pre are indexed by walk position.
    const int shift = walk_start(a, a.me, i) * a.El;
#pragma unroll
    for (int u = 0; u < kPerThread; u++) {
        const int e = threadIdx.x + u * kThreads;
        if (e >= a.E)
            break;
        const int g = e / a.El;
        // The wait copies the own rows.
        const uint32_t c = ovf || !serves(a, a.me, i, g) ? 0 : mine[u];
        // Slice (i + e) % Qg of the expert's rows among the group's queues: the last slice is the
        // largest, so it rotates over the queues instead of always landing on the last one.
        const uint32_t slice       = (qloc(a, i) + e) % qg(a);
        lo[e]                      = (uint32_t) ((uint64_t) c * slice / qg(a));
        n[(e + a.E - shift) % a.E] = (uint32_t) ((uint64_t) c * (slice + 1) / qg(a)) - lo[e];
        dst[e] = a.stage_peer[g] + ((uint64_t) base[e] - base[g * a.El] + below[u] + lo[e]) * a.row;
    }
    __syncthreads();
    block_exclusive_scan(n, pre, a.E);
    const uint32_t     rows  = pre[a.E];
    const DeviceQueue &q     = a.dq[i];
    const bool         early = expands_early(a);
    // A dispatch's queue i also copies this rank's metadata to the receivers g with
    // meta_queue(me, g) == i.
    const uint64_t mbytes      = !a.replay ? (uint64_t) a.T * a.K * sizeof(uint2) : 0;
    const uint32_t mchunks     = (uint32_t) ((mbytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    auto           meta_chunks = [&](int w) { // of walk position w
        const int g = walk_rank(a, a.me, i, w);
        return g != a.me && (i + w) % a.NR % a.Q == i ? mchunks : 0u;
    };
    uint32_t nmeta = 0;
    for (int w = 0; w < a.NR; w++)
        nmeta += meta_chunks(w);
    if (threadIdx.x == 0) {
        // Room for every row; fewer are written (repeats) and w advances past those only.
        const uint64_t bytes =
            (uint64_t) (rows + nmeta) * kCopyDwords * 4 + (uint64_t) a.NR * kAtomicDwords * 4;
        const uint64_t w = q.w;
        while (w + bytes - load_sys(q.rptr) > q.ring_bytes)
            spin_pause();
        while (__hip_atomic_load(a.listed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < a.routed)
            spin_pause();
        // Route stores the metadata right after the lists, so this rarely waits.
        if (!a.replay)
            while (__hip_atomic_load(a.stored, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   a.routed)
                spin_pause();
        start_dw = w / 4;
        // When the receivers expand rows as they land, each served receiver's packets end with its
        // metadata copies (if this queue carries them) and its arrival: xoff[w] dwords of those
        // precede the rows of walk position w, and this rank's own arrival goes last. Otherwise
        // the metadata copies and the arrivals all follow the rows.
        xoff[0] = 0;
        for (int w = 0; w < a.NR; w++) {
            const bool other = serves(a, a.me, i, walk_rank(a, a.me, i, w));
            xoff[w + 1] =
                early ? xoff[w] + meta_chunks(w) * kCopyDwords + (other ? kAtomicDwords : 0) : 0;
            segk[w] = 0;
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint64_t mask = q.ring_bytes / 4 - 1;
    const int      lane = lane_id(), wave = wave_id();
    // Writes the metadata copies of walk position w from dword at on; returns the dword after.
    auto meta_copies = [&](int w, uint64_t at) {
        const uint64_t src = (uint64_t) meta_of(a, a.me);
        const uint64_t dst = src - a.ctrl_peer[a.me] + a.ctrl_peer[walk_rank(a, a.me, i, w)];
        for (uint64_t o = 0; meta_chunks(w) && o < mbytes; o += kMaxCopyBytes, at += kCopyDwords)
            put_copy_linear(q.ring, at, mask, src + o, dst + o,
                            (uint32_t) (mbytes - o < kMaxCopyBytes ? mbytes - o : kMaxCopyBytes));
        return at;
    };
    // Early: the metadata copies and arrival of walk position w, once its rows are written.
    auto arrival = [&](int w) {
        const int g = walk_rank(a, a.me, i, w);
        if (!serves(a, a.me, i, g))
            return;
        uint32_t kept = 0;
        for (int v = 0; v <= w; v++)
            kept += segk[v];
        const uint64_t at = meta_copies(w, start_dw + (uint64_t) kept * kCopyDwords + xoff[w]);
        put_atomic_add64(q.ring, at, mask, arrive_peer(a, g, i), 1);
    };
    // kThreads rows per step; a token's repeated entries on another rank are dropped and
    // the packets of the rest packed. The first step gets its own doorbell: the engine copies it
    // (~0.15 us per row) while the block writes the rest.
    uint32_t packets = 0;
    for (uint32_t j0 = 0; j0 < rows; j0 += kThreads) {
        const uint32_t j = j0 + threadIdx.x;
        int            e = 0, wj = 0;
        uint32_t       k = 0, t = 0;
        bool           keep = false;
        if (j < rows) {
            int l = 0, h = a.E; // last position with pre[l] <= j
            while (h - l > 1) {
                const int m = (l + h) / 2;
                if (pre[m] <= j)
                    l = m;
                else
                    h = m;
            }
            e    = (l + shift) % a.E;
            wj   = l / a.El;
            k    = j - pre[l];
            t    = a.idx[(size_t) e * a.Tmax + lo[e] + k];
            keep = !(t & kRepeat);
            t &= ~kRepeat;
        }
        const uint64_t kept = __ballot(keep);
        if (lane == 0)
            step_kept[wave] = __popcll(kept);
        if (keep)
            atomicAdd(&segk[wj], 1u);
        __syncthreads();
        uint32_t before = __popcll(kept & ((1ull << lane) - 1)), total = 0;
        for (int w = 0; w < kWaves; w++) {
            before += w < wave ? step_kept[w] : 0;
            total += step_kept[w];
        }
        if (keep)
            put_copy_linear(q.ring,
                            start_dw + (uint64_t) (packets + before) * kCopyDwords + xoff[wj], mask,
                            a.src + (uint64_t) t * a.row, dst[e] + (uint64_t) k * a.row, a.row);
        packets += total;
        if (early && threadIdx.x < a.NR) {
            const uint32_t b = pre[(threadIdx.x + 1) * a.El]; // end of walk position threadIdx.x
            if ((b > j0 || j0 == 0) && b <= j0 + kThreads)
                arrival(threadIdx.x);
        }
        if (j0 == 0 && rows > kThreads) {
            zero_arch::release_to_engines();
            __syncthreads();
            if (threadIdx.x == 0) {
                int done = 0; // walk positions whose arrival is written (early)
                while (early && pre[(done + 1) * a.El] <= kThreads)
                    done++;
                const uint64_t w = (start_dw + (uint64_t) packets * kCopyDwords + xoff[done]) * 4;
                store_sys(q.wptr, w);
                zero_arch::release_to_engines();
                store_sys(q.doorbell, w);
            }
        } else {
            __syncthreads(); // step_kept is rewritten by the next step
        }
    }
    uint64_t end = start_dw + (uint64_t) packets * kCopyDwords;
    if (early) {
        if (rows == 0 && threadIdx.x < a.NR)
            arrival(threadIdx.x);
        end += xoff[a.NR];
        if (threadIdx.x == 0)
            put_atomic_add64(q.ring, end, mask, arrive_peer(a, a.me, i), 1);
        end += kAtomicDwords;
    } else {
        if (threadIdx.x == 0)
            for (uint64_t w = 0, at = end; w < (uint64_t) a.NR; w++)
                at = meta_copies((int) w, at);
        end += (uint64_t) nmeta * kCopyDwords;
        // Arrivals at every rank, this one included, in rank order.
        if (threadIdx.x < a.NR)
            put_atomic_add64(q.ring, end + threadIdx.x * kAtomicDwords, mask,
                             arrive_peer(a, threadIdx.x, i), 1);
        end += (uint64_t) a.NR * kAtomicDwords;
    }
    zero_arch::release_to_engines();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t neww = end * 4;
        store_sys(q.wptr, neww);
        zero_arch::release_to_engines();
        store_sys(q.doorbell, neww);
        a.dq[i].w = neww;
    }
}

} // namespace
} // namespace primus_turbo::zero_ep
