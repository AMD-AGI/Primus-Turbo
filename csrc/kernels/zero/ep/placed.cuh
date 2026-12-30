/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Placed transfers and combines (included by ep/zero_ep.cu), for a grouped GEMM that reads the
// rows where they land and writes the expert outputs where the engines take them from.
//
// A placed dispatch or replay (C chunks) sends every (token, k)'s row, repeats and this rank's own
// rows included, straight to its row in the receiver's staging buffer, at the rows a wait would put
// it in out (ep/<arch>/post_placed.cuh): the staging rows are the grouped GEMM's A. The local
// experts of each receiver are cut into C chunks of about equal rows (chunk_bounds); every queue
// sends its rows chunk by chunk and after each chunk of a receiver a FENCE writes the generation
// into the receiver's chunk word (source, chunk, queue). A GEMM m-block of chunk c starts once the
// words of chunk c of every (source, queue) hold the generation.
//   layout  (one block, after the dispatch) the counts: group_lens / offs, what combine and
//           permuted probs need, and the m-blocks of the rows here (tiles), in row order.
//   join    the arrivals of every (source, queue), then per row its prob and its (source, token,
//   k).
// Placed combine c: the grouped GEMM writes y in m-blocks and bumps an m-block's counter once per
// n-block; one block per queue zeroes its m-blocks' counters and queues, per m-block with rows of
// other ranks, a POLL of the counter and a COPY_LINEAR per such row to slot t * K + k of buffers
// c & 1 of the row's source; then a FENCE of c into its word (me, 0, queue) at every rank. The
// final waits for every (rank, queue)'s word and adds the K entries of each token (weighted by its
// probs, or not): from its slots, and this rank's own entries from y, which the engines (the bound
// of the combine at their ~1 TB/s on gfx1250) never copy.
#pragma once

#include "kernels/zero/ep/combine.cuh"
#include "kernels/zero/ep/common.cuh"

namespace primus_turbo::zero_ep {
namespace {

// The POLL reread interval of a placed combine's m-block counters.
constexpr uint32_t kTilePollInterval = 0x10;
constexpr uint32_t kSlotMask         = (1u << kSlotBits) - 1;

// A grouped-GEMM m-block of the rows here: up to kTileM rows of local expert x from row row0, in
// chunk c of the transfer.
__device__ __forceinline__ uint4 make_tile(uint32_t x, uint32_t row0, uint32_t rows, uint32_t c) {
    return {x, row0, rows, c};
}

// Layout of the placed dispatch rtag here, one block: group_lens / offs (zero after an overflow),
// cbase / ccnt / ctok and ready as wait writes them, the m-blocks (tiles, at most max_tiles) and
// info = {m-blocks, rows} (zero after an overflow). Needs the count matrix only, which the dispatch
// kernel before it already waited for.
__global__ void __launch_bounds__(kThreads)
    layout_kernel(Args a, int64_t *group_lens, int64_t *group_offs, uint4 *tiles, int *info,
                  int max_tiles) {
    __shared__ uint32_t lens[kMaxExperts], offs[kMaxExperts + 1], cnt[kMaxExperts];
    __shared__ uint32_t nt[kMaxExperts], tbeg[kMaxExperts + 1], xb[kMaxChunks + 1];
    const uint64_t     *mat = mat_of(a) + a.me * a.El;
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
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        uint32_t r = offs[x];
        for (int s = 0; s < a.NR; s++) {
            const size_t at = (size_t) s * a.El + x;
            a.cbase[at]     = r;
            a.ccnt[at]      = cnt[s * a.El + x];
            r += cnt[s * a.El + x];
        }
        nt[x] = ovf ? 0 : (lens[x] + kTileM - 1) / kTileM;
    }
    if (threadIdx.x < a.NR) {
        const uint64_t *ntok = (const uint64_t *) (a.ctrl_peer[a.me] + a.L.ntok);
        a.ctok[threadIdx.x]  = (uint32_t) load_tagged(ntok + threadIdx.x, a.epoch);
    }
    if (threadIdx.x == 0)
        chunk_bounds(lens, a.El, a.C, xb);
    __syncthreads();
    block_exclusive_scan(nt, tbeg, a.El);
    if (tbeg[a.El] > (uint32_t) max_tiles)
        __builtin_trap();
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        const uint32_t c = chunk_of(xb, a.C, x);
        for (uint32_t j = 0; j < nt[x]; j++)
            tiles[tbeg[x] + j] =
                make_tile(x, offs[x] + j * kTileM, min<uint32_t>(kTileM, lens[x] - j * kTileM), c);
    }
    if (threadIdx.x == 0) {
        info[0] = (int) tbeg[a.El];
        info[1] = ovf ? 0 : (int) offs[a.El];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_store(a.ready, a.epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Join of the placed dispatch or replay sgen here, grid (row blocks, NR): block (b, s) waits until
// every queue of source s delivered (its arrival word holds the generation: then its rows, chunk
// words and metadata are here), then for entry j = b * kThreads + thread of s's metadata (a
// dispatch's, rows of its layout) writes the prob of its row and its source << kSlotBits | j.
__global__ void __launch_bounds__(kThreads) join_kernel(Args a, float *pp, uint32_t *inv) {
    const int s = blockIdx.y;
    if (threadIdx.x < kMaxQueues && arrives(a, s, threadIdx.x)) {
        const uint64_t *word = arrive_of(a) + s * kMaxQueues + threadIdx.x;
        uint64_t        got;
        while ((got = load_sys(word)) < a.sgen)
            spin_pause();
        if (got > a.sgen)
            __builtin_trap();
    }
    __syncthreads();
    zero_arch::acquire_from_engines();
    const size_t j = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if ((!pp && !inv) || *a.rovf || j >= (size_t) a.ctok[s] * a.K)
        return;
    const uint2   *m = meta_of(a, s) + j;
    const uint32_t e = zero_arch::load_engine(&m->x);
    if (e == kNoExpert || (int) (e >> kPosBits) / a.El != a.me)
        return;
    const uint32_t row =
        a.cbase[(size_t) s * a.El + (e >> kPosBits) % a.El] + (e & ((1u << kPosBits) - 1));
    if (pp)
        pp[row] = __uint_as_float(zero_arch::load_engine(&m->y));
    if (inv)
        inv[row] = (uint32_t) s << kSlotBits | (uint32_t) j;
}

// Before a placed combine with prob gradients: row p's goes to entry (t, k) of its source s's
// prob-gradient part (this rank's combine receive buffer for s == me), which combine copies to s.
// rows: info[1] of the layout.
__global__ void __launch_bounds__(kThreads) placed_pgrad_kernel(Args a, const int *info) {
    const uint32_t p = blockIdx.x * kThreads + threadIdx.x;
    if (p >= (uint32_t) info[1])
        return;
    const uint32_t v                                            = a.inv[p];
    const int      s                                            = (int) (v >> kSlotBits);
    pgrad_of(a, s == a.me ? a.crecv : a.part, s)[v & kSlotMask] = a.gpp[p];
}

// Placed combine, block i posts queue i: the m-blocks j = i, i + Q, .. of the layout (info[0] of
// them, tiles), each a POLL until counters[j] >= target (none without counters) and a COPY_LINEAR
// per row of y from another rank to its slot in its source's slot buffer (an m-block of this rank's
// rows only: nothing); first, with prob gradients, those of each source s != me with s % Q == i;
// last, a FENCE of cseq into word (me, 0, i) of every rank, this one last. Writes the counters of
// its m-blocks zero before the doorbell, so the GEMM that bumps them must run after this kernel.
// The whole post must fit the ring: the engine stops at a POLL until the GEMM runs, so it cannot
// free ring space for the rest meanwhile. A thread per m-block sizes the post; then, kThreads
// m-blocks at a time (one round unless the queue has more), a scan places each m-block's packets
// and its thread writes its POLL; then, kPostGroup m-blocks at a time, every thread loads its row's
// inv in each (all in flight at once) and writes its row's copy. The loads must not wait on each
// other or on the stores: the ring pointer and the slot buffers are read once, not per packet.
constexpr int   kPostGroup = 8;
__global__ void __launch_bounds__(kThreads)
    placed_combine_kernel(Args a, uint64_t y, const uint4 *tiles, const int *info,
                          uint64_t *counters, uint32_t target) {
    __shared__ uint64_t start_dw, slot_peer[kMaxRanks];
    __shared__ uint32_t dw[kThreads], off[kThreads + 1];
    __shared__ uint4    mt[kThreads]; // per m-block of the round: row0, rows, own rows [l0, l1)
    const int           i    = blockIdx.x;
    DeviceQueue        &q    = a.dq[i];
    uint32_t *const     ring = q.ring;
    const uint64_t      mask = q.ring_bytes / 4 - 1;
    const int           nt   = info[0];
    const int           nl   = nt > i ? (nt - i + a.Q - 1) / a.Q : 0; // m-blocks i + l * Q
    // Every rank finished combine c - 2, whose slot buffers and prob gradients the engines of this
    // one write: read now, waited for before the doorbell.
    const uint64_t *done_word =
        (const uint64_t *) (a.cctrl_peer[a.me] + kCombineDone + threadIdx.x * kWordStride);
    const bool wait_done = a.cseq > 2 && threadIdx.x < a.NR;
    uint64_t   done      = wait_done ? load_sys(done_word) : 0;
    auto       gp_copies = [&](int s) -> uint32_t {
        if (!a.gpp || s == a.me || s % a.Q != i)
            return 0;
        const uint64_t bytes = (uint64_t) a.ctok[s] * a.K * 4;
        return (uint32_t) ((bytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    };
    // m-block j as (row0, rows, l0, l1), rows [l0, l1) this rank's own (sources stack in rank order
    // in an expert); the dwords of its packets: a POLL and a copy per other row, or none.
    auto mblock = [&](int j, uint4 &m) -> uint32_t {
        const uint4    t  = tiles[j];
        const uint32_t b  = a.cbase[(size_t) a.me * a.El + t.x];
        const uint32_t e  = b + a.ccnt[(size_t) a.me * a.El + t.x];
        const uint32_t l0 = max(t.y, b), l1 = max(l0, min(t.y + t.z, e));
        const uint32_t n = t.z - (l1 - l0);
        m                = make_uint4(t.y, t.z, l0, l1);
        return n ? (counters ? kPollDwords : 0) + n * kCopyDwords : 0;
    };
    if (threadIdx.x < a.NR)
        slot_peer[threadIdx.x] = a.slot_peer[threadIdx.x];
    const bool one  = nl <= kThreads; // one round: this pass places it
    uint32_t   mine = 0;
    for (int l = threadIdx.x; l < nl; l += kThreads) {
        uint4 m;
        mine += mblock(i + l * a.Q, m);
        if (one)
            mt[threadIdx.x] = m;
        if (counters)
            counters[i + l * a.Q] = 0;
    }
    dw[threadIdx.x] = mine;
    __syncthreads();
    block_exclusive_scan(dw, off, kThreads);
    uint32_t gp = 0;
    for (int s = 0; s < a.NR; s++)
        gp += gp_copies(s) * kCopyDwords;
    if (threadIdx.x == 0) {
        const uint64_t dwords = (uint64_t) a.NR * kFenceDwords + gp + off[kThreads];
        if (dwords * 4 > q.ring_bytes)
            __builtin_trap();
        start_dw = reserve(q, dwords * 4);
    }
    __syncthreads();
    uint64_t at = start_dw;
    for (int s = 0; s < a.NR; s++) {
        const uint64_t bytes = (uint64_t) a.ctok[s] * a.K * 4;
        const uint64_t from  = (uint64_t) pgrad_of(a, a.part, s);
        const uint64_t to    = (uint64_t) pgrad_of(a, a.crecv_peer[s], a.me);
        for (uint32_t k = 0; k < gp_copies(s); k++, at += kCopyDwords)
            if (threadIdx.x == 0)
                put_copy_linear(
                    ring, at, mask, from + (uint64_t) k * kMaxCopyBytes,
                    to + (uint64_t) k * kMaxCopyBytes,
                    (uint32_t) min<uint64_t>(kMaxCopyBytes, bytes - (uint64_t) k * kMaxCopyBytes));
    }
    const uint64_t slots = (uint64_t) (a.cseq & 1) * a.Tmax * a.K;
    const uint32_t first = counters ? kPollDwords : 0;
    for (int r0 = 0; r0 < nl; r0 += kThreads) {
        const int nr = min(kThreads, nl - r0), j = i + (r0 + (int) threadIdx.x) * a.Q;
        if (!one) {
            uint32_t d = 0;
            if ((int) threadIdx.x < nr)
                d = mblock(j, mt[threadIdx.x]);
            dw[threadIdx.x] = d;
            __syncthreads();
            block_exclusive_scan(dw, off, nr);
        }
        if (dw[threadIdx.x] && counters)
            put_poll_regmem(ring, at + off[threadIdx.x], mask, (uint64_t) (counters + j), target,
                            ~0u, kPollGreaterEqual, kTilePollInterval);
        for (int g0 = 0; g0 < nr; g0 += kPostGroup) {
            uint32_t v[kPostGroup];
#pragma unroll
            for (int u = 0; u < kPostGroup; u++) {
                const uint4 t = mt[min(g0 + u, nr - 1)];
                v[u]          = a.inv[t.x + min((uint32_t) threadIdx.x, max(t.y, 1u) - 1)];
            }
#pragma unroll
            for (int u = 0; u < kPostGroup; u++) {
                const uint4    t   = mt[min(g0 + u, nr - 1)];
                const uint32_t row = t.x + threadIdx.x;
                if (g0 + u < nr && threadIdx.x < t.y && (row < t.z || row >= t.w)) {
                    const uint32_t p = row < t.z ? threadIdx.x : threadIdx.x - (t.w - t.z);
                    put_copy_linear(
                        ring, at + off[g0 + u] + first + (uint64_t) p * kCopyDwords, mask,
                        y + (uint64_t) row * a.row,
                        slot_peer[v[u] >> kSlotBits] + (slots + (v[u] & kSlotMask)) * a.row, a.row);
                }
            }
        }
        at += off[nr];
        __syncthreads();
    }
    if (threadIdx.x < a.NR) {
        const int r = (a.me + 1 + threadIdx.x) % a.NR;
        put_fence(ring, at + threadIdx.x * kFenceDwords, mask, carrive_of(a, r, a.me, 0, i),
                  (uint32_t) a.cseq);
    }
    if (wait_done)
        while (done < a.cseq - 2) {
            spin_pause();
            done = load_sys(done_word);
        }
    at += (uint64_t) a.NR * kFenceDwords;
    commit(q, at, true, true);
}

// Placed combine final, a wave per token of this rank: once every (rank, queue)'s word holds
// cseq, out[t] = the sum over k of token t's entries (weighted by its probs, or not), in order of
// k: its slot, or its row of y (the post's, complete on this stream) for an expert of this rank;
// gprobs[t][k] from the prob gradients of the rank of its expert. Zero after an overflow.
__global__ void __launch_bounds__(kFinalThreads)
    placed_combine_final_kernel(Args a, uint4 *out, int T, uint64_t y) {
    __shared__ uint2 meta[kFinalTok * kMaxTopk];
    const int        t0 = blockIdx.x * kFinalTok;
    const uint2     *tm = t0 < T ? block_meta(a, meta, meta_of(a, a.me), t0, T) : nullptr;
    for (int w = threadIdx.x; w < a.NR * a.Q; w += kFinalThreads) {
        const uint32_t *word = (const uint32_t *) carrive_of(a, a.me, w / a.Q, 0, w % a.Q);
        while ((int32_t) (__hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) -
                          (uint32_t) a.cseq) < 0)
            spin_pause();
    }
    __syncthreads();
    zero_arch::acquire_from_engines();
    const int t = t0 + wave_id(), lane = lane_id();
    if (t < T) {
        uint32_t valid = 0;
        if (!*a.rovf)
            for (int k = 0; k < a.K; k++)
                valid |= tm[k].x != kNoExpert ? 1u << k : 0u;
        valid = __builtin_amdgcn_readfirstlane(valid);
        if (a.gprobs && lane < a.K) {
            const uint32_t m = tm[lane].x;
            a.gprobs[(size_t) t * a.K + lane] =
                (valid >> lane) & 1
                    ? zero_arch::load_engine(pgrad_of(a, a.crecv, (m >> kPosBits) / a.El) +
                                             (size_t) t * a.K + lane)
                    : 0.f;
        }
        // Rows and weights of the valid entries; up to the next multiple of kPlacedReduceRows the
        // last row repeats with weight 0, so the loads go out in groups without branches.
        const int   n   = __popc(valid);
        const int   vec = a.row / 16;
        const auto *base =
            (const u32x4 *) (a.slot_peer[a.me] + (uint64_t) (a.cseq & 1) * a.Tmax * a.K * a.row);
        const u32x4 *src[kMaxTopk];
        float        ws[kMaxTopk];
        int          k = 0;
        uint32_t     v = valid;
#pragma unroll
        for (int j = 0; j < kMaxTopk; j++) {
            if (j < (n + kPlacedReduceRows - 1) / kPlacedReduceRows * kPlacedReduceRows) {
                const bool has = v != 0;
                k              = has ? __ffs(v) - 1 : k;
                v &= v - 1;
                const uint32_t e = tm[k].x >> kPosBits;
                if ((int) e / a.El == a.me) {
                    const uint32_t pos = tm[k].x & ((1u << kPosBits) - 1);
                    const uint32_t row = a.cbase[(size_t) a.me * a.El + e % a.El] + pos;
                    src[j]             = (const u32x4 *) (y + (uint64_t) row * a.row);
                } else {
                    src[j] = base + ((size_t) t * a.K + k) * vec;
                }
                ws[j] = !has ? 0.f : a.weighted ? __uint_as_float(tm[k].y) : 1.f;
            }
        }
        uint4 *o = out + (size_t) t * vec;
        for (int c0 = lane; c0 < vec; c0 += kPlacedReduceChunks * kWave) {
            int c[kPlacedReduceChunks];
#pragma unroll
            for (int u = 0; u < kPlacedReduceChunks; u++)
                c[u] = min(c0 + u * kWave, vec - 1);
            float acc[kPlacedReduceChunks][8] = {};
#pragma unroll
            for (int j = 0; j < kMaxTopk; j += kPlacedReduceRows) {
                if (j >= n)
                    break;
                u32x4 r[kPlacedReduceRows][kPlacedReduceChunks];
#pragma unroll
                for (int u = 0; u < kPlacedReduceRows; u++) {
                    const zero_arch::EngineRows rows(src[j + u], a.row);
#pragma unroll
                    for (int w = 0; w < kPlacedReduceChunks; w++)
                        r[u][w] = rows[c[w]];
                }
#pragma unroll
                for (int u = 0; u < kPlacedReduceRows; u++)
#pragma unroll
                    for (int w = 0; w < kPlacedReduceChunks; w++)
                        fma8(acc[w], ws[j + u], r[u][w]);
            }
#pragma unroll
            for (int w = 0; w < kPlacedReduceChunks; w++)
                o[c[w]] = pack8(acc[w]);
        }
    }
    combine_done(a);
}

} // namespace
} // namespace primus_turbo::zero_ep
