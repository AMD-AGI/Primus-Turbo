/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// How a placed dispatch's or replay's queue sends its rows on gfx1250 (MI455X): every entry, a
// token's repeats on a rank and this rank's own rows included, goes as COPY_LINEAR straight to its
// row in the receiver's staging buffer, so a receiver's staging rows are the grouped GEMM's A as
// they stand (ep/placed.cuh). The own rows of a placed dispatch and of a replay with cu_local are
// the exception: the engines bound a transfer a GEMM is gated on (~1 TB/s), so local_copy_kernel
// copies them right after it (dispatch / replay, zero_ep.cu) and this rank's chunk words go out
// with no rows before them. The rows go
// chunk by chunk (chunk_bounds: chunk c of a receiver is a range of its local experts, the same on
// every rank): for c = 0, 1, .. queue i walks the ranks from me + i on and sends its slice
// (i + e) % Q of the rows of every expert e of the receiver's chunk c, each followed by a FENCE of
// the staging buffer's generation into the receiver's chunk word (me, c, i). Then the metadata
// copies of a dispatch and the arrivals at every rank, as post_rows sends them when rows do not
// expand early. Write pointer and doorbell after the first kThreads rows and again at the end.
// Included by ep/dispatch.cuh.
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by ep/dispatch.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

// post_rows_placed(a, i, ...): queue i of this rank, after post (ep/dispatch.cuh) read the count
// matrix: tot the experts' totals, base their exclusive scan, below[u] / mine[u] the rows of expert
// threadIdx.x + u * kThreads from the ranks below this one / from this one, ovf whether some
// receiver overflowed (then no row is sent, the chunk words and arrivals still are).
__device__ __forceinline__ void post_rows_placed(const Args &a, const int i, const uint32_t *tot,
                                                 const uint32_t *base,
                                                 const uint32_t (&below)[kPerThread],
                                                 const uint32_t (&mine)[kPerThread],
                                                 const bool &ovf) {
    constexpr int       kMaxUnits = kMaxChunks * kMaxRanks;
    __shared__ uint32_t n[kMaxExperts], pre[kMaxExperts + 1], lo[kMaxExperts], eat[kMaxExperts];
    __shared__ uint64_t dst[kMaxExperts];
    __shared__ uint32_t xb[kMaxRanks][kMaxChunks + 1], ubeg[kMaxUnits + 1];
    __shared__ uint64_t start_dw;
    // Unit u = c * NR + w: chunk c of the receiver at walk position w. Order position o enumerates
    // the experts unit by unit (in order inside a unit); n, pre and eat are indexed by it.
    const int U = a.C * a.NR;
    if (threadIdx.x < a.NR)
        chunk_bounds(tot + threadIdx.x * a.El, a.El, a.C, xb[threadIdx.x]);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t o = 0;
        for (int u = 0; u < U; u++) {
            const int c = u / a.NR, g = walk_rank(a, a.me, i, u % a.NR);
            ubeg[u] = o;
            o += xb[g][c + 1] - xb[g][c];
        }
        ubeg[U] = o;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPerThread; u++) {
        const int e = threadIdx.x + u * kThreads;
        if (e >= a.E)
            break;
        const int      g = e / a.El, x = e % a.El, c = chunk_of(xb[g], a.C, x);
        const uint32_t o = ubeg[c * a.NR + walk_pos(a, a.me, i, g)] + x - xb[g][c];
        const uint32_t m = ovf || (a.cu_local && g == a.me) ? 0 : mine[u];
        // Slice (i + e) % Q of the expert's rows, as post_rows takes them.
        const uint32_t slice = (qloc(a, i) + e) % qg(a);
        lo[e]                = (uint32_t) ((uint64_t) m * slice / qg(a));
        n[o]                 = (uint32_t) ((uint64_t) m * (slice + 1) / qg(a)) - lo[e];
        eat[o]               = e;
        dst[e] = a.stage_peer[g] + ((uint64_t) base[e] - base[g * a.El] + below[u] + lo[e]) * a.row;
    }
    __syncthreads();
    block_exclusive_scan(n, pre, a.E);
    const uint32_t rows = pre[a.E];
    DeviceQueue   &q    = a.dq[i];
    // The unit of order position o: the last unit starting at or before it (an empty unit starts
    // where the next one does).
    auto unit_of = [&](uint32_t o) {
        int l = 0, h = U;
        while (h - l > 1) {
            const int m = (l + h) / 2;
            if (ubeg[m] <= o)
                l = m;
            else
                h = m;
        }
        return l;
    };
    // The order position of row j: the last position with pre[o] <= j.
    auto pos_of = [&](uint32_t j) {
        int l = 0, h = a.E;
        while (h - l > 1) {
            const int m = (l + h) / 2;
            if (pre[m] <= j)
                l = m;
            else
                h = m;
        }
        return l;
    };
    const uint64_t mbytes      = !a.replay ? (uint64_t) a.T * a.K * sizeof(uint2) : 0;
    const uint32_t mchunks     = (uint32_t) ((mbytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    auto           meta_chunks = [&](int g) {
        return g != a.me && meta_queue(a, a.me, g) == i ? mchunks : 0u;
    };
    uint32_t nmeta = 0;
    for (int g = 0; g < a.NR; g++)
        nmeta += meta_chunks(g);
    if (threadIdx.x == 0) {
        start_dw =
            reserve(q, ((uint64_t) rows + nmeta) * kCopyDwords * 4 +
                           (uint64_t) U * kFenceDwords * 4 + (uint64_t) a.NR * kAtomicDwords * 4);
        while (__hip_atomic_load(a.listed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < a.routed)
            spin_pause();
        if (!a.replay)
            while (__hip_atomic_load(a.stored, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   a.routed)
                spin_pause();
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint64_t mask = q.ring_bytes / 4 - 1;
    // Row j of unit u is packet start + j copies + u fences; unit u's FENCE follows its last row.
    // The FENCEs go in first: the doorbells below never expose one before its rows.
    for (int u = threadIdx.x; u < U; u += kThreads) {
        const int c = u / a.NR, g = walk_rank(a, a.me, i, u % a.NR);
        put_fence(q.ring,
                  start_dw + (uint64_t) pre[ubeg[u + 1]] * kCopyDwords +
                      (uint64_t) u * kFenceDwords,
                  mask, chunk_peer(a, g, c, i), (uint32_t) a.sgen);
    }
    for (uint32_t j0 = 0; j0 < rows; j0 += kThreads) {
        const uint32_t j = j0 + threadIdx.x;
        if (j < rows) {
            const int      o = pos_of(j), e = eat[o];
            const uint32_t k = j - pre[o];
            const uint32_t t = a.idx[(size_t) e * a.Tmax + lo[e] + k] & ~kRepeat;
            put_copy_linear(
                q.ring,
                start_dw + (uint64_t) j * kCopyDwords + (uint64_t) unit_of(o) * kFenceDwords, mask,
                a.src + (uint64_t) t * a.row, dst[e] + (uint64_t) k * a.row, a.row);
        }
        // The first step gets its own doorbell: the engine copies it while the block writes the
        // rest. Its end is where row kThreads goes.
        if (j0 == 0 && rows > kThreads)
            commit(q, start_dw + (uint64_t) kThreads * kCopyDwords +
                          (uint64_t) unit_of(pos_of(kThreads)) * kFenceDwords);
    }
    uint64_t end = start_dw + (uint64_t) rows * kCopyDwords + (uint64_t) U * kFenceDwords;
    if (threadIdx.x == 0) {
        const uint64_t src = (uint64_t) meta_of(a, a.me);
        for (int g = 0; g < a.NR; g++)
            for (uint64_t o = 0; meta_chunks(g) && o < mbytes;
                 o += kMaxCopyBytes, end += kCopyDwords)
                put_copy_linear(
                    q.ring, end, mask, src + o, src - a.ctrl_peer[a.me] + a.ctrl_peer[g] + o,
                    (uint32_t) (mbytes - o < kMaxCopyBytes ? mbytes - o : kMaxCopyBytes));
    }
    end = start_dw + (uint64_t) rows * kCopyDwords + (uint64_t) U * kFenceDwords +
          (uint64_t) nmeta * kCopyDwords;
    // Arrivals at every rank, this one included, in rank order.
    if (threadIdx.x < a.NR)
        put_atomic_add64(q.ring, end + threadIdx.x * kAtomicDwords, mask,
                         arrive_peer(a, threadIdx.x, i), 1);
    end += (uint64_t) a.NR * kAtomicDwords;
    commit(q, end, true, true);
}

} // namespace
} // namespace primus_turbo::zero_ep
