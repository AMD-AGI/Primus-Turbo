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
//          walking the receivers from me + i), then one ATOMIC add per receiver into its word of
//          (me, i) of parity p (with dedup, each other receiver's right after its rows, so that it
//          expands them as they land); write pointer and doorbell after the first kThreads rows
//          and again at the end.
// When rows and x are 16-byte aligned, the rows this rank receives from itself are not packets: a
// second kernel copies them with the CUs while the engines move the others.
// Streaming (set_stream): every row is a packet, without dedup, and queue i sends to receiver
// g = (me + i) % NR only (Q / NR queues share each receiver's rows), walking its local experts in
// order. Local experts go in groups of G: after its slice of the last local expert of group k one
// ATOMIC add into g's expert flag (parity p, k). A flag holds Q (NR sources x Q / NR queues) per
// epoch of its parity, so a kernel reading the rows of group k (the grouped GEMM) waits for that
// instead of wait.
// With combine (dedup: 16-byte rows), a token's row goes to another rank once, to its first entry
// there; the blocks of that rank's wait after the first copy it into the token's other entries
// there as each (source, queue)'s rows land. wait spins until the word of every (source, queue) of
// a parity holds every epoch of that parity so far; the words are exact because the consumption
// gate keeps e + 2 from posting before e is consumed.
//
// With combine, route also stores (expert << 22 | slot, prob) of every (token, k) in this rank's
// slot of its control block (after the lists, so off the path to the first rows), the publishing
// block sends the token count to every rank, and queue (g - me) % NR % Q copies the metadata to
// rank g right before its arrival there. wait keeps the token counts and the receive-region row of
// slot 0 and the rows of every (source, local expert). Combine of epoch e, two kernels:
//   reduce  token-parallel over every source s: from s's metadata, add the prob-weighted expert
//   + post  outputs of this rank's experts into one bf16 row per (s, token), into the combine
//           receive buffer for s == me and into the partial buffer otherwise, then tag the token.
//           In the same kernel, one block per SDMA queue: the other sources' tokens are one list
//           (sources from me + 1 on) and each queue copies the partial rows of its slice of it (one
//           source or two) as reduce tags them, the runs of tokens that went to this rank, to the
//           source's combine receive buffer (row [me][token]), a doorbell per step; after a
//           source, a FENCE writes the epoch into its word of (me, queue). The reduce blocks take
//           the queues' slices interleaved, so every queue has rows to send early.
//   final   per block, wait for the words of the queues of every other rank whose slices hold
//           its tokens, add the partial rows of the ranks each token went to.
// The combine receive buffer is uncached, so final reads what the engines wrote. Nothing gates
// combine: the buffers of parity e & 1 are reused from e - 2, and the dispatch of e already waited
// for every rank's consumed(e - 2), which follows that rank's combine of e - 2.
//
// Backward. A replay (epoch e + 1 of the dispatch e whose routing it reuses) runs post alone:
// rows of a [T][H] gradient go to the same rows of the receive regions of parity (e + 1) & 1, after
// the replay itself waits for consumed(e - 1) everywhere. Its wait reads the counts of e. Combine
// of epoch e + 1 with routing e reduces the expert-input gradients into the token gradients, and
// with the permuted-prob gradients also sends each (token, k)'s back to the source (after its rows,
// before the arrival word). The routing of e (counts, lists, metadata) stays valid until every
// rank consumed e: the next dispatch of that parity waits for it.
#include "primus_turbo/sdma_ep.h"
#include "sdma_queue.cuh"

#include "udna1/common/common.cuh"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace primus_turbo::sdma_ep {

namespace {

constexpr int      kThreads      = 256;
constexpr int      kMaxTopk      = 16;
constexpr int      kPerThread    = (kMaxExperts + kThreads - 1) / kThreads;
constexpr uint64_t kSlot         = 64;
constexpr int      kWave         = kittens::WARP_THREADS;
constexpr int      kTokPerBlk    = kThreads / kWave;
constexpr uint32_t kSlotBits     = 22;
constexpr uint32_t kNoExpert     = ~0u;
constexpr uint32_t kRepeat       = 1u << 31; // idx: not the token's first entry on that rank
constexpr uint64_t kMaxCopyBytes = 4ull << 20;
constexpr int      kWaves        = kThreads / kWave;
constexpr int      kCopyUnroll   = 16; // uint4 loads in flight per lane in local_copy_kernel
constexpr int      kReduceChunks = 4;  // 16-byte chunks per lane and row in a combine reduce step
constexpr int      kPostWin      = 64; // tokens per combine post step
constexpr int      kReduceRows   = 2;  // rows loaded together in a combine reduce step
constexpr int      kRedTok       = 2;  // tokens per combine reduce block
constexpr int      kRedParts     = kWaves / kRedTok; // waves per token in a reduce block
constexpr int      kPhaseTok     = 2048; // mean tokens per rank from which combine has two phases

// For arrays of loaded rows: an array of HIP's uint4 (a struct with a union) stays in scratch.
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

struct CtrlLayout {
    // Byte offsets in the control block: arrive [2][kMaxRanks][kMaxQueues] of uint64 (the arrivals
    // of every epoch of a parity from each (source, queue)); eflag [2][e / nr] of uint64 (streaming:
    // the slices of every epoch of a parity landed per group of local experts). Combine only: carrive
    // [kMaxRanks][2][kMaxQueues] of uint32 (the last combine epoch each (rank, phase, queue)
    // signaled here); ntok [2][ranks] (epoch << 32 | tokens of that source); meta
    // [2][ranks][max_tokens * topk] of uint2 (expert << 22 | slot or kNoExpert, prob bits), written
    // by each source into its own slot here and copied by its engines into the same slot of every
    // other rank.
    uint64_t arrive = 0, cons = 0, eflag = 0, carrive = 0, ntok = 0, meta = 0, bytes = 0;
    CtrlLayout() = default;
    CtrlLayout(int nr, int e, int tmax, int k, bool combine) {
        arrive       = (2ull * nr * e * 8 + 255) / 256 * 256;
        cons         = arrive + 2ull * kMaxRanks * kMaxQueues * 8;
        eflag        = (cons + nr * kSlot + 255) / 256 * 256;
        uint64_t end = eflag + 2ull * (e / nr) * 8;
        if (combine) {
            carrive = end;
            ntok    = carrive + kMaxRanks * 2 * kMaxQueues * 4;
            meta    = ntok + (2ull * nr * 8 + 255) / 256 * 256;
            end     = meta + 2ull * nr * tmax * k * 8;
        }
        bytes = (end + 4095) / 4096 * 4096;
    }
};

struct Args {
    DeviceQueue    *dq;
    int             Q, me, NR, E, El, K, T, Tmax;
    uint32_t        row;
    int             local_cu; // this rank's own rows go by local_copy_kernel, not by the engines
    uint64_t        epoch;
    int64_t         cap;
    const int64_t  *topk;
    uint64_t        src;
    uint32_t       *idx;    // [E][Tmax]
    uint32_t       *cnt;    // [2][E] slot counters, then [2] finished-block counters
    uint64_t       *listed; // route blocks of all epochs so far whose idx entries are written
    uint64_t        routed; // value of listed once this epoch's route blocks are done
    uint64_t       *stored; // as listed, for the combine metadata
    uint64_t       *mat;    // local count matrix [2][NR][E]
    const uint64_t *arrive;
    const uint64_t *cons;
    int            *overflow;
    uint64_t        mat_peer[kMaxRanks]; // also the base of every rank's control block
    uint64_t        recv_peer[kMaxRanks];
    uint64_t        arrive_peer[kMaxRanks];
    uint64_t        cons_peer[kMaxRanks];
    int             stream, G; // streaming walk and expert flags, G local experts per flag (see the top)
    uint64_t        eflag_peer[kMaxRanks];
    // Combine (combine == 0: unused).
    int combine;
    int dedup; // one row per (token, other rank) on the wire; the receiver's wait fills the rest
    const float *probs; // this dispatch's [T][K]
    CtrlLayout   L;
    uint32_t    *cbase; // [2][NR][El]: receive row of slot 0 of (source, local expert)
    uint32_t    *ccnt;  // [2][NR][El]: rows of (source, local expert), then [2] rows here
    uint32_t    *ctok;  // [2][NR]: tokens of each source's epoch, written by wait
    uint64_t    *ready; // [2]: latest dispatch epoch of each parity whose wait wrote the above
    uint32_t    *hits;  // [NR][Tmax]: combine reduce's tag per token, epoch << 1 | (expert here)
    // Combine receive buffer: [2][NR][Tmax] rows, then [2][NR][Tmax * K] fp32 prob gradients.
    uint64_t crecv;
    uint64_t part; // the same layout, this rank's partials for the other sources
    uint64_t crecv_peer[kMaxRanks];
    // Routing epoch and its parity: the counts, lists and metadata an operation uses. For a
    // dispatch, its own epoch; for a replay and for combine, the dispatch whose rows they move.
    uint64_t     rtag;
    int          rp;
    int          replay;
    int          weighted; // combine: scale by the dispatch's probs (else sum)
    const float *gpp;      // combine: per-row gradients of the permuted probs to send back
    float       *gprobs;   // combine: their [T][K] sums at the source
};

__device__ __forceinline__ uint64_t ctrl_of(const Args &a, int g, uint64_t off) {
    return a.mat_peer[g] + off;
}

// Prob gradients of parity p, source / destination s, in a combine receive or partial buffer.
__device__ __forceinline__ float *pgrad_of(const Args &a, uint64_t buf, int p, int s) {
    return (float *) (buf + 2ull * a.NR * a.Tmax * a.row) + ((size_t) p * a.NR + s) * a.Tmax * a.K;
}

// Source s's metadata of parity p in this rank's control block.
__device__ __forceinline__ uint2 *meta_of(const Args &a, int p, int s) {
    return (uint2 *) ctrl_of(a, a.me, a.L.meta) + ((size_t) p * a.NR + s) * a.Tmax * a.K;
}

// Combine phases: two from kPhaseTok mean tokens per rank, else one. The second phase's arrival
// fences cost every queue an engine fence, which pays once the final has enough tokens to finish
// early. The same on every rank: all ranks' token counts are known.
__device__ __forceinline__ int cphases(const Args &a) {
    uint64_t t = 0;
    for (int x = 0; x < a.NR; x++)
        t += a.ctok[a.rp * a.NR + x];
    return t >= (uint64_t) kPhaseTok * a.NR ? 2 : 1;
}
// Phase 0 has a source's tokens [0, ccut), phase 1 the rest, of P = cphases phases.
__device__ __forceinline__ uint64_t ccut(int P, uint64_t T) {
    return P == 2 ? T / 2 : T;
}
// Combine: rank r's queues copy the other ranks' tokens in phases (see ccut). In phase h they split
// the concatenation of the sources' phase-h tokens (sources from r + 1 on), slice k = [N k / Q, N
// (k + 1) / Q) of the N tokens going to queue cqueue(h, k), and write the epoch into word (r, h,
// queue) of each source they copied to. Every rank cuts a source's tokens at the same index, so the
// source can finish its phase-0 tokens once every rank's queues are through phase 0, before the
// flight ends. Returns where source s's phase-h tokens start in rank r's phase-h list; *n = N.
__device__ __forceinline__ uint64_t cseg(const Args &a, int P, int r, int h, int s, uint64_t *n) {
    uint64_t start = 0, t = 0;
    for (int j = 1; j < a.NR; j++) {
        const int      x = (r + j) % a.NR;
        const uint64_t T = a.ctok[a.rp * a.NR + x];
        start            = x == s ? t : start;
        t += h ? T - ccut(P, T) : ccut(P, T);
    }
    *n = t;
    return start;
}
// Phase 1's slices are rotated by Q / 2, so that the queues whose slice spans two sources (two
// arrival words) differ from phase 0's.
__device__ __forceinline__ int cqueue(const Args &a, int h, int k) {
    return (k + a.Q - h * (a.Q / 2)) % a.Q;
}
__device__ __forceinline__ int cslice(const Args &a, int h, int i) {
    return (i + h * (a.Q / 2)) % a.Q;
}
__device__ __forceinline__ uint64_t carrive_of(const Args &a, int s, int r, int h, int i) {
    return ctrl_of(a, s, a.L.carrive) + (((uint64_t) r * 2 + h) * kMaxQueues + i) * 4;
}
__device__ __forceinline__ int queue_of(uint32_t T, int Q, uint32_t t) {
    return (int) ((((uint64_t) t + 1) * Q - 1) / T);
}
// Index of (source s, queue i)'s arrival counter of parity p in a control block's arrive words.
__device__ __forceinline__ uint64_t arrive_idx(int p, int s, int i) {
    return ((uint64_t) p * kMaxRanks + s) * kMaxQueues + i;
}
// With dedup, a receiver copies a row into the token's other entries as the row lands, unless rows
// may share a cache line (one read before its neighbor landed would keep a stale copy of it).
__device__ __forceinline__ bool expands_early(const Args &a) {
    return a.dedup && a.row % 256 == 0;
}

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
        if (a.combine && threadIdx.x < a.NR)
            store_sys((uint64_t *) ctrl_of(a, threadIdx.x, a.L.ntok) + p * a.NR + a.me,
                      (a.epoch << 32) | (uint32_t) a.T);
        if (threadIdx.x == 0)
            *done = 0;
    }
    // An entry after the token's first on the same rank is marked (kRepeat): with dedup, post does
    // not send it and the receiver's wait copies the first one's row into it.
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
    if (!a.combine)
        return;
    // The engines copied this slot of e - 2 to every rank before their arrivals, and every rank
    // read its copy in its combine of e - 2, which precedes its consumed(e - 2).
    if (a.epoch > 2 && threadIdx.x < a.NR)
        while (load_sys((const uint64_t *) ((const char *) a.cons + threadIdx.x * kSlot)) <
               a.epoch - 2)
            spin_pause();
    __syncthreads();
    if (t < a.T) {
        uint2 *meta = meta_of(a, p, a.me) + (size_t) t * a.K;
#pragma unroll
        for (int k = 0; k < kMaxTopk; k++) {
            if (k < a.K)
                meta[k] = {expert[k] >= 0
                               ? ((uint32_t) expert[k] << kSlotBits) | (bbase[expert[k]] + off[k])
                               : kNoExpert,
                           __float_as_uint(a.probs[(size_t) t * a.K + k])};
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        atomicAdd((unsigned long long *) a.stored, 1ull);
}

__device__ void post(const Args &a, const int i) {
    __shared__ uint32_t tot[kMaxExperts], base[kMaxExperts + 1], n[kMaxExperts],
        pre[kMaxExperts + 1], lo[kMaxExperts];
    __shared__ uint64_t dst[kMaxExperts];
    __shared__ uint32_t over[kMaxRanks], step_kept[kWaves], xoff[kMaxRanks + 1], segk[kMaxRanks];
    __shared__ uint64_t start_dw;
    const int           p   = a.epoch & 1;
    const uint64_t     *mat = a.mat + (size_t) a.rp * a.NR * a.E;
    // A replay writes the receive regions of parity p without a route (whose publishing block
    // holds this gate for a dispatch).
    if (a.replay) {
        if (a.epoch > 2 && threadIdx.x < a.NR)
            while (load_sys((const uint64_t *) ((const char *) a.cons + threadIdx.x * kSlot)) <
                   a.epoch - 2)
                spin_pause();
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
    // all receivers instead of all sending to the same one. n and pre are indexed by walk position:
    // every expert of a receiver, then the next receiver (streaming: every receiver of a local
    // expert, then the next local expert; only the first of each, (me + i) % NR, has rows).
    const int shift = (a.me + i) % a.NR * a.El;
    auto      wpos  = [&](int e) {
        return a.stream ? e % a.El * a.NR + ((e / a.El - a.me - i) % a.NR + a.NR) % a.NR
                              : (e + a.E - shift) % a.E;
    };
    // Streaming: the flag ATOMICs of walk positions [0, pos), one after each group.
    auto flags_before = [&](int pos) -> uint32_t {
        return a.stream ? (pos + a.NR - 1) / a.NR / a.G : 0;
    };
    // The queues sharing an expert's rows: all of them, or (streaming) the Q / NR of its receiver,
    // queue i being their i / NR-th.
    const uint32_t qs = a.stream ? a.Q / a.NR : a.Q, qi = a.stream ? i / a.NR : i;
#pragma unroll
    for (int u = 0; u < kPerThread; u++) {
        const int e = threadIdx.x + u * kThreads;
        if (e >= a.E)
            break;
        const int      g    = e / a.El;
        const bool     sent = !a.stream || g == (a.me + i) % a.NR;
        const uint32_t c    = !sent || over[g] || (g == a.me && a.local_cu) ? 0 : mine[u];
        // Slice (qi + e) % qs of the expert's rows: the last slice is the largest, so it rotates
        // over the queues instead of always landing on the last one.
        const uint32_t slice = (qi + e) % qs;
        lo[e]                = (uint32_t) ((uint64_t) c * slice / qs);
        n[wpos(e)]           = (uint32_t) ((uint64_t) c * (slice + 1) / qs) - lo[e];
        dst[e]               = a.recv_peer[g] +
                 ((uint64_t) p * a.cap + base[e] - base[g * a.El] + below[u] + lo[e]) * a.row;
    }
    __syncthreads();
    block_exclusive_scan(n, pre, a.E);
    const uint32_t     rows  = pre[a.E];
    const DeviceQueue &q     = a.dq[i];
    const bool         early = expands_early(a);
    // With combine, queue i also copies this rank's metadata to the receivers g with
    // (g - me) % NR % Q == i (for Q >= NR, its first receiver).
    const uint64_t mbytes      = a.combine && !a.replay ? (uint64_t) a.T * a.K * sizeof(uint2) : 0;
    const uint32_t mchunks     = (uint32_t) ((mbytes + kMaxCopyBytes - 1) / kMaxCopyBytes);
    auto           meta_chunks = [&](int w) { // of walk position w
        const int g = (a.me + i + w) % a.NR;
        return g != a.me && (i + w) % a.NR % a.Q == i ? mchunks : 0u;
    };
    uint32_t nmeta = 0;
    for (int w = 0; w < a.NR; w++)
        nmeta += meta_chunks(w);
    if (threadIdx.x == 0) {
        // Room for every row; with dedup fewer are written and w advances past those only.
        const uint64_t bytes = (uint64_t) (rows + nmeta) * kCopyDwords * 4 +
                               (uint64_t) (a.NR + flags_before(a.E)) * kAtomicDwords * 4;
        const uint64_t w = q.w;
        while (w + bytes - load_sys(q.rptr) > q.ring_bytes)
            spin_pause();
        while (__hip_atomic_load(a.listed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < a.routed)
            spin_pause();
        // Route stores the metadata right after the lists, so this rarely waits.
        if (a.combine && !a.replay)
            while (__hip_atomic_load(a.stored, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   a.routed)
                spin_pause();
        start_dw = w / 4;
        // When the receivers expand rows as they land, each other receiver's packets end with its
        // metadata copies (if this queue carries them) and its arrival: xoff[w] dwords of those
        // precede the rows of walk position w, and this rank's own arrival goes last. Otherwise
        // the metadata copies and the arrivals all follow the rows.
        xoff[0] = 0;
        for (int w = 0; w < a.NR; w++) {
            const bool other = (a.me + i + w) % a.NR != a.me;
            xoff[w + 1] =
                early ? xoff[w] + meta_chunks(w) * kCopyDwords + (other ? kAtomicDwords : 0) : 0;
            segk[w] = 0;
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint64_t mask = q.ring_bytes / 4 - 1;
    const int      lane = kittens::laneid(), wave = kittens::warpid();
    // Streaming: the flag ATOMIC of a group follows the rows of its last local expert k.
    if (a.stream)
        for (int k = threadIdx.x; k < a.El; k += kThreads)
            if (k % a.G == a.G - 1) {
                const int l = k * a.NR;
                put_atomic_add64(q.ring,
                                 start_dw + (uint64_t) pre[l + 1] * kCopyDwords +
                                     (uint64_t) flags_before(l) * kAtomicDwords,
                                 mask,
                                 a.eflag_peer[(a.me + i) % a.NR] +
                                     ((uint64_t) p * a.El + k / a.G) * 8,
                                 1);
            }
    // Writes the metadata copies of walk position w from dword at on; returns the dword after.
    auto meta_copies = [&](int w, uint64_t at) {
        const uint64_t src = (uint64_t) meta_of(a, p, a.me);
        const uint64_t dst = src - a.mat_peer[a.me] + a.mat_peer[(a.me + i + w) % a.NR];
        for (uint64_t o = 0; meta_chunks(w) && o < mbytes; o += kMaxCopyBytes, at += kCopyDwords)
            put_copy_linear(q.ring, at, mask, src + o, dst + o,
                            (uint32_t) (mbytes - o < kMaxCopyBytes ? mbytes - o : kMaxCopyBytes));
        return at;
    };
    // Early: the metadata copies and arrival of walk position w, once its rows are written.
    auto arrival = [&](int w) {
        const int g = (a.me + i + w) % a.NR;
        if (g == a.me)
            return;
        uint32_t kept = 0;
        for (int v = 0; v <= w; v++)
            kept += segk[v];
        const uint64_t at = meta_copies(w, start_dw + (uint64_t) kept * kCopyDwords + xoff[w]);
        put_atomic_add64(q.ring, at, mask, a.arrive_peer[g] + arrive_idx(p, a.me, i) * 8, 1);
    };
    // kThreads rows per step; with dedup a token's repeated entries on another rank are dropped and
    // the packets of the rest packed. The first step gets its own doorbell: the engine copies it
    // (~0.15 us per row) while the block writes the rest.
    uint32_t packets = 0;
    for (uint32_t j0 = 0; j0 < rows; j0 += kThreads) {
        const uint32_t j = j0 + threadIdx.x;
        int            e = 0, wj = 0, l = 0;
        uint32_t       k = 0, t = 0;
        bool           keep = false;
        if (j < rows) {
            int h = a.E; // l: last position with pre[l] <= j
            while (h - l > 1) {
                const int m = (l + h) / 2;
                if (pre[m] <= j)
                    l = m;
                else
                    h = m;
            }
            wj   = a.stream ? l % a.NR : l / a.El;
            e    = a.stream ? (a.me + i + wj) % a.NR * a.El + l / a.NR : (l + shift) % a.E;
            k    = j - pre[l];
            t    = a.idx[(size_t) e * a.Tmax + lo[e] + k];
            keep = !(a.dedup && (t & kRepeat) && e / a.El != a.me);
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
                            start_dw + (uint64_t) (packets + before) * kCopyDwords + xoff[wj] +
                                (uint64_t) flags_before(l) * kAtomicDwords,
                            mask, a.src + (uint64_t) t * a.row, dst[e] + (uint64_t) k * a.row,
                            a.row);
        packets += total;
        if (early && threadIdx.x < a.NR) {
            const uint32_t b = pre[(threadIdx.x + 1) * a.El]; // end of walk position threadIdx.x
            if ((b > j0 || j0 == 0) && b <= j0 + kThreads)
                arrival(threadIdx.x);
        }
        if (j0 == 0 && rows > kThreads) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
            __syncthreads();
            if (threadIdx.x == 0) {
                int done = 0; // walk positions whose arrival is written (early)
                while (early && pre[(done + 1) * a.El] <= kThreads)
                    done++;
                int flagged = 0; // streaming: walk positions whose rows and flag are written
                while (a.stream && flagged < a.E && pre[flagged + 1] <= packets)
                    flagged++;
                const uint64_t w = (start_dw + (uint64_t) packets * kCopyDwords + xoff[done] +
                                    (uint64_t) flags_before(flagged) * kAtomicDwords) *
                                   4;
                store_sys(q.wptr, w);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
                store_sys(q.doorbell, w);
            }
        } else {
            __syncthreads(); // step_kept is rewritten by the next step
        }
    }
    uint64_t end = start_dw + (uint64_t) packets * kCopyDwords +
                   (uint64_t) flags_before(a.E) * kAtomicDwords;
    if (early) {
        if (rows == 0 && threadIdx.x < a.NR)
            arrival(threadIdx.x);
        end += xoff[a.NR];
        if (threadIdx.x == 0)
            put_atomic_add64(q.ring, end, mask, a.arrive_peer[a.me] + arrive_idx(p, a.me, i) * 8,
                             1);
        end += kAtomicDwords;
    } else {
        if (threadIdx.x == 0)
            for (uint64_t w = 0, at = end; w < (uint64_t) a.NR; w++)
                at = meta_copies((int) w, at);
        end += (uint64_t) nmeta * kCopyDwords;
        if (threadIdx.x < a.NR)
            put_atomic_add64(q.ring, end + threadIdx.x * kAtomicDwords, mask,
                             a.arrive_peer[threadIdx.x] + arrive_idx(p, a.me, i) * 8, 1);
        end += (uint64_t) a.NR * kAtomicDwords;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t neww = end * 4;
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

__global__ void __launch_bounds__(kThreads) replay_kernel(Args a) {
    post(a, blockIdx.x);
}

// This rank's rows to itself, after the dispatch or replay kernel: its post blocks saw the whole
// count matrix and the lists (and the gate on consumed(e - 2)), so nothing here waits. Wave w of
// block b copies rows b * kWaves + w, + gridDim.x * kWaves, ... of the local experts in order.
__global__ void __launch_bounds__(kThreads) local_copy_kernel(Args a) {
    __shared__ uint32_t mine[kMaxExperts], mpre[kMaxExperts + 1], tot[kMaxExperts],
        toff[kMaxExperts + 1], below[kMaxExperts];
    const int       p   = a.epoch & 1;
    const uint64_t *mat = a.mat + (size_t) a.rp * a.NR * a.E + a.me * a.El;
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        uint32_t t = 0, b = 0;
        for (int s = 0; s < a.NR; s++) {
            uint64_t v;
            while (((v = load_sys(mat + (size_t) s * a.E + x)) >> 32) < a.rtag)
                spin_pause();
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
    if (toff[a.El] > (uint64_t) a.cap) // overflow: post flagged it, nothing is copied
        return;
    const uint32_t rows = mpre[a.El];
    const int      lane = kittens::laneid(), vec = a.row / 16;
    for (uint32_t j = blockIdx.x * kWaves + kittens::warpid(); j < rows; j += gridDim.x * kWaves) {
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
        u32x4         *d =
            (u32x4 *) (a.recv_peer[a.me] + ((uint64_t) p * a.cap + toff[l] + below[l] + k) * a.row);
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

// With dedup, the blocks of wait_kernel after the first: other ranks sent a token's row once (to
// its first entry here); copy it into the token's later entries here. Item j of the other sources'
// tokens (sources from me + 1 on) goes to lane j / W % kWave of wave j % W, W waves. The lanes find
// their tokens' entries here and the queue that carried each row; then the wave copies the rows in
// the order a queue reaches this rank among its receivers, each once its (source, queue) word holds
// this epoch, so most of the copies run while the engines still move the rest.
__device__ void expand(const Args &a, uint64_t expected) {
    constexpr uint32_t kNoRow = ~0u;
    const int          p = a.epoch & 1, rp = a.rp, lane = kittens::laneid();
    // A dispatch's wait (block 0) writes cbase, ccnt and ctok; a replay's are its dispatch's.
    if (!a.replay) {
        if (threadIdx.x == 0)
            while (__hip_atomic_load(a.ready + p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   a.epoch)
                spin_pause();
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    if (a.ccnt[2 * a.NR * a.El + rp] > a.cap)
        return; // overflow: nothing was sent
    uint32_t n = 0;
    for (int x = 1; x < a.NR; x++)
        n += a.ctok[rp * a.NR + (a.me + x) % a.NR];
    const uint32_t W  = (gridDim.x - 1) * kWaves;
    const uint32_t gw = (blockIdx.x - 1) * kWaves + kittens::warpid();
    // Words seen to hold this epoch, bit s * kMaxQueues + i in seen[0] then seen[1].
    const uint64_t *words = a.arrive + arrive_idx(p, 0, 0);
    uint64_t        seen0 = 0, seen1 = 0;
    auto            bit = [](int b, int half) { return b >> 6 == half ? 1ull << (b & 63) : 0ull; };
    auto            wait_for = [&](uint64_t need0, uint64_t need1) {
        while ((need0 & ~seen0) | (need1 & ~seen1)) {
            for (int b0 = 0; b0 < a.NR * kMaxQueues; b0 += kWave) {
                const int  b  = b0 + lane;
                const bool ok = b < a.NR * kMaxQueues && b % kMaxQueues < a.Q &&
                                load_sys(words + b) >= expected;
                const uint64_t m = (uint64_t) (uint32_t) __ballot(ok) << (b0 & 63);
                if (b0 < 64)
                    seen0 |= m;
                else
                    seen1 |= m;
            }
            if ((need0 & ~seen0) | (need1 & ~seen1))
                spin_pause();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };
    const bool pipe = expands_early(a);
    if (!pipe) {
        uint64_t all0 = 0, all1 = 0;
        for (int x = 1; x < a.NR; x++)
            for (int i = 0; i < a.Q; i++) {
                const int b = (a.me + x) % a.NR * kMaxQueues + i;
                all0 |= bit(b, 0), all1 |= bit(b, 1);
            }
        wait_for(all0, all1);
    }
    const int      vec  = a.row / 16;
    const uint64_t base = a.recv_peer[a.me] + (uint64_t) p * a.cap * a.row;
    for (uint32_t j0 = 0; j0 < n; j0 += W * kWave) {
        const uint32_t j = j0 + lane * W + gw;
        int            s = -1;
        uint32_t       t = 0;
        for (uint32_t x = 1, c = 0; x < (uint32_t) a.NR; x++) {
            const int      r = (a.me + x) % a.NR;
            const uint32_t m = a.ctok[rp * a.NR + r];
            if (s < 0 && j < c + m)
                s = r, t = j - c;
            c += m;
        }
        // Source r's metadata comes with the packets of its queue (me - r) % NR % Q for this rank.
        if (pipe && !a.replay) {
            uint64_t need0 = 0, need1 = 0;
            for (int x = 1; x < a.NR; x++) {
                const int r = (a.me + x) % a.NR;
                const int b = r * kMaxQueues + (a.me - r + a.NR) % a.NR % a.Q;
                if (__ballot(s == r))
                    need0 |= bit(b, 0), need1 |= bit(b, 1);
            }
            wait_for(need0, need1);
        }
        // dst[k]: the row of entry k if it is here and not the first here (src), else kNoRow.
        uint32_t src  = 0, dst[kMaxTopk];
        int      widx = -1, grp = 0;
#pragma unroll
        for (int k = 0; k < kMaxTopk; k++)
            dst[k] = kNoRow;
        if (s >= 0) {
            const uint2    *meta = meta_of(a, rp, s) + (size_t) t * a.K;
            const uint32_t *cb   = a.cbase + ((size_t) rp * a.NR + s) * a.El;
            uint32_t        m[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; k++)
                m[k] = k < a.K ? meta[k].x : kNoExpert;
            int      nh = 0;
            uint32_t ef = 0, sf = 0;
#pragma unroll
            for (int k = 0; k < kMaxTopk; k++) {
                const bool     here = m[k] != kNoExpert && (int) (m[k] >> kSlotBits) / a.El == a.me;
                const uint32_t slot = m[k] & ((1u << kSlotBits) - 1);
                const uint32_t row  = here ? cb[(m[k] >> kSlotBits) % a.El] + slot : kNoRow;
                dst[k]              = nh ? row : kNoRow;
                if (here && !nh)
                    src = row, ef = m[k] >> kSlotBits, sf = slot;
                nh += here;
            }
            // The sender's queue i took slice (i + e) % Q of expert e's rows (post).
            if (nh >= 2) {
                const uint32_t c     = a.ccnt[((size_t) rp * a.NR + s) * a.El + ef % a.El];
                const int      slice = queue_of(c, a.Q, sf);
                const int      qi    = (slice - (int) (ef % a.Q) + a.Q) % a.Q;
                const int      pos   = ((a.me - s - qi) % a.NR + a.NR) % a.NR;
                const int      self  = (a.NR - qi % a.NR) % a.NR;
                widx                 = s * kMaxQueues + qi;
                grp                  = pos - (self < pos);
            }
        }
        for (int g = 0; g < a.NR - 1; g++) {
            for (uint64_t todo = __ballot(widx >= 0 && grp == g); todo; todo &= todo - 1) {
                const int l = __builtin_ctzll(todo);
                if (pipe) {
                    const int b = __shfl(widx, l);
                    wait_for(bit(b, 0), bit(b, 1));
                }
                // Lane k takes item l's dst[k].
                uint32_t row = kNoRow;
#pragma unroll
                for (int k = 0; k < kMaxTopk; k++) {
                    const uint32_t d = __shfl(dst[k], l);
                    row              = lane == k ? d : row;
                }
                const uint64_t rest = __ballot(row != kNoRow);
                const auto    *sp   = (const u32x4 *) (base + (uint64_t) __shfl(src, l) * a.row);
                // Branch-free as in local_copy_kernel: lanes past the end redo the last chunk.
                for (int c0 = lane; c0 < vec; c0 += kCopyUnroll * kWave) {
                    u32x4 v[kCopyUnroll];
#pragma unroll
                    for (int u = 0; u < kCopyUnroll; u++)
                        v[u] = sp[min(c0 + u * kWave, vec - 1)];
                    for (uint64_t r = rest; r; r &= r - 1) {
                        auto *d =
                            (u32x4 *) (base + (uint64_t) __shfl(row, __builtin_ctzll(r)) * a.row);
#pragma unroll
                        for (int u = 0; u < kCopyUnroll; u++)
                            d[min(c0 + u * kWave, vec - 1)] = v[u];
                    }
                }
            }
        }
    }
}

// wait, block 0: this rank's column of the counts gives group_lens / offs and, with combine, the
// receive row of slot 0 and the rows of every (source, local expert) and each source's token count;
// then it spins until the word of every (source, queue) of parity p holds every arrival of that
// parity so far. With dedup, the other blocks expand meanwhile.
__global__ void __launch_bounds__(kThreads)
    wait_kernel(Args a, uint64_t expected, int64_t *group_lens, int64_t *group_offs) {
    if (blockIdx.x)
        return expand(a, expected);
    __shared__ uint32_t lens[kMaxExperts], offs[kMaxExperts + 1], cnt[kMaxExperts];
    const int           p = a.epoch & 1;
    // Thread s * kMaxQueues + i checks the word of (source s, queue i) last; its first load is in
    // flight meanwhile.
    const uint64_t *word =
        a.arrive + arrive_idx(p, threadIdx.x / kMaxQueues, threadIdx.x % kMaxQueues);
    const bool      checks = threadIdx.x < a.NR * kMaxQueues && threadIdx.x % kMaxQueues < a.Q;
    uint64_t        got    = checks ? load_sys(word) : expected;
    const uint64_t *mat    = a.mat + (size_t) a.rp * a.NR * a.E + a.me * a.El;
    for (int x = threadIdx.x; x < a.El; x += kThreads) {
        uint32_t t = 0;
        for (int s = 0; s < a.NR; s++) {
            uint64_t v;
            while (((v = load_sys(mat + (size_t) s * a.E + x)) >> 32) < a.rtag)
                spin_pause();
            t += (uint32_t) v;
            cnt[s * a.El + x] = (uint32_t) v;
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
    // A replay's rows follow its dispatch's layout, for which wait already kept these.
    if (a.combine && !a.replay) {
        for (int x = threadIdx.x; x < a.El; x += kThreads) {
            uint32_t r = offs[x];
            for (int s = 0; s < a.NR; s++) {
                const size_t at = ((size_t) p * a.NR + s) * a.El + x;
                a.cbase[at]     = r;
                a.ccnt[at]      = cnt[s * a.El + x];
                r += cnt[s * a.El + x];
            }
        }
        if (threadIdx.x == 0)
            a.ccnt[2 * a.NR * a.El + p] = offs[a.El];
        if (threadIdx.x < a.NR) {
            const uint64_t *ntok = (const uint64_t *) ctrl_of(a, a.me, a.L.ntok) + p * a.NR;
            uint64_t        v;
            while (((v = load_sys(ntok + threadIdx.x)) >> 32) < a.epoch)
                spin_pause();
            a.ctok[p * a.NR + threadIdx.x] = (uint32_t) v;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_store(a.ready + p, a.epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    while (got < expected) {
        spin_pause();
        got = load_sys(word);
    }
}

__global__ void consumed_kernel(Args a, uint64_t epoch) {
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "");
    if (threadIdx.x < a.NR)
        store_sys((uint64_t *) a.cons_peer[threadIdx.x], epoch);
}

__device__ __forceinline__ float bf16_lo(uint32_t v) {
    return __uint_as_float(v << 16);
}
__device__ __forceinline__ float bf16_hi(uint32_t v) {
    return __uint_as_float(v & 0xffff0000u);
}
// Round to nearest even; NaN is not preserved.
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t l = __float_as_uint(lo), h = __float_as_uint(hi);
    l += 0x7fffu + ((l >> 16) & 1);
    h += 0x7fffu + ((h >> 16) & 1);
    return (l >> 16) | (h & 0xffff0000u);
}
__device__ __forceinline__ void fma8(float *acc, float w, const u32x4 &v) {
    acc[0] += w * bf16_lo(v.x), acc[1] += w * bf16_hi(v.x);
    acc[2] += w * bf16_lo(v.y), acc[3] += w * bf16_hi(v.y);
    acc[4] += w * bf16_lo(v.z), acc[5] += w * bf16_hi(v.z);
    acc[6] += w * bf16_lo(v.w), acc[7] += w * bf16_hi(v.w);
}
__device__ __forceinline__ void fma8(float *acc, float w, const uint4 &v) {
    acc[0] += w * bf16_lo(v.x), acc[1] += w * bf16_hi(v.x);
    acc[2] += w * bf16_lo(v.y), acc[3] += w * bf16_hi(v.y);
    acc[4] += w * bf16_lo(v.z), acc[5] += w * bf16_hi(v.z);
    acc[6] += w * bf16_lo(v.w), acc[7] += w * bf16_hi(v.w);
}
__device__ __forceinline__ uint4 pack8(const float *acc) {
    return {pack_bf16(acc[0], acc[1]), pack_bf16(acc[2], acc[3]), pack_bf16(acc[4], acc[5]),
            pack_bf16(acc[6], acc[7])};
}

// Copies the metadata of tokens [t0, t0 + kTokPerBlk) of a source into LDS.
__device__ __forceinline__ const uint2 *block_meta(const Args &a, uint2 *lds, const uint2 *src,
                                                   int t0, int T) {
    const int n = min(kTokPerBlk, T - t0) * a.K;
    src += (size_t) t0 * a.K;
    for (int j = threadIdx.x; j < n; j += kThreads)
        lds[j] = src[j];
    return lds + kittens::warpid() * a.K;
}

// Part `part` of token t's combine reduce (one wave): the weighted sum of its rows here, local =
// its entries on this rank's experts (nonzero); part 0 also writes the prob gradients.
__device__ __forceinline__ void combine_reduce_rows(const Args &a, const uint4 *y, int s, int t,
                                                    int part, uint32_t local, const uint2 *tm,
                                                    const uint32_t *base) {
    const int p = a.epoch & 1, lane = kittens::laneid();
    if (a.gpp && part == 0 && lane < a.K && ((local >> lane) & 1)) {
        const uint32_t m  = tm[lane].x;
        float         *pg = pgrad_of(a, s == a.me ? a.crecv : a.part, p, s);
        __hip_atomic_store(&pg[(size_t) t * a.K + lane],
                           a.gpp[base[(m >> kSlotBits) % a.El] + (m & ((1u << kSlotBits) - 1))],
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    // Rows and weights of the local entries; up to the next multiple of kReduceRows the last row
    // repeats with weight 0, so the loads below go out in groups without branches.
    const int n = __popc(local);
    uint32_t  rows[kMaxTopk];
    float     ws[kMaxTopk];
    int       k = 0;
#pragma unroll
    for (int j = 0; j < kMaxTopk; j++) {
        if (j < (n + kReduceRows - 1) / kReduceRows * kReduceRows) {
            const bool has = local != 0;
            k              = has ? __ffs(local) - 1 : k;
            local &= local - 1;
            const uint2 e = tm[k];
            rows[j]       = __builtin_amdgcn_readfirstlane(base[(e.x >> kSlotBits) % a.El] +
                                                           (e.x & ((1u << kSlotBits) - 1)));
            ws[j]         = !has         ? 0.f
                            : a.weighted ? __uint_as_float(__builtin_amdgcn_readfirstlane(e.y))
                                         : 1.f;
        }
    }
    const int  vec = a.row / 16;
    const auto out =
        (uint4 *) (s == a.me ? a.crecv + (((size_t) p * a.NR + a.me) * a.Tmax + t) * a.row
                             : a.part + (((size_t) p * a.NR + s) * a.Tmax + t) * a.row);
    // Lanes past the end redo the last chunk (the same value).
    for (int c0 = lane + part * kReduceChunks * kWave; c0 < vec;
         c0 += kRedParts * kReduceChunks * kWave) {
        int c[kReduceChunks];
#pragma unroll
        for (int i = 0; i < kReduceChunks; i++)
            c[i] = min(c0 + i * kWave, vec - 1);
        float acc[kReduceChunks][8] = {};
#pragma unroll
        for (int j = 0; j < kMaxTopk; j += kReduceRows) {
            if (j >= n)
                break;
            u32x4 v[kReduceRows][kReduceChunks];
#pragma unroll
            for (int u = 0; u < kReduceRows; u++) {
                const u32x4 *r = (const u32x4 *) y + (size_t) rows[j + u] * vec;
#pragma unroll
                for (int i = 0; i < kReduceChunks; i++)
                    v[u][i] = r[c[i]];
            }
#pragma unroll
            for (int u = 0; u < kReduceRows; u++)
#pragma unroll
                for (int i = 0; i < kReduceChunks; i++)
                    fma8(acc[i], ws[j + u], v[u][i]);
        }
#pragma unroll
        for (int i = 0; i < kReduceChunks; i++) {
            const uint4 v = pack8(acc[i]);
            uint64_t   *o = (uint64_t *) &out[c[i]];
            __hip_atomic_store(o, (uint64_t) v.y << 32 | v.x, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(o + 1, (uint64_t) v.w << 32 | v.z, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Combine reduce, one block: kRedParts waves per token, wave w reduces part w % kRedParts of the
// row of token t0 + w / kRedParts (< T) of source s over this rank's experts; then the block tags
// its tokens for the post blocks. No gate: this rank's dispatch of the epoch waited for every
// rank's consumed(e - 2), which follows that rank's combine of e - 2, so the partial and receive
// rows of this parity are free everywhere.
__device__ __forceinline__ void combine_reduce(const Args &a, const uint4 *y, int s, int t0,
                                               int T) {
    __shared__ uint32_t base[kMaxExperts];
    __shared__ uint2    meta[kRedTok * kMaxTopk];
    const int           rp = a.rp;
    {
        const int    n   = min(kRedTok, T - t0) * a.K;
        const uint2 *src = meta_of(a, rp, s) + (size_t) t0 * a.K;
        for (int j = threadIdx.x; j < n; j += kThreads)
            meta[j] = src[j];
    }
    for (int x = threadIdx.x; x < a.El; x += kThreads)
        base[x] = a.cbase[((size_t) rp * a.NR + s) * a.El + x];
    __syncthreads();
    const int    wave = kittens::warpid(), lane = kittens::laneid();
    const int    t = t0 + wave / kRedParts, part = wave % kRedParts;
    const uint2 *tm    = meta + (wave / kRedParts) * a.K;
    uint32_t     local = 0; // the token's entries on this rank's experts, the same in every lane
    if (t < T)
        for (int k = 0; k < a.K; k++) {
            const uint32_t m = tm[k].x;
            local |= m != kNoExpert && (int) (m >> kSlotBits) / a.El == a.me ? 1u << k : 0u;
        }
    local = __builtin_amdgcn_readfirstlane(local);
    // The post blocks copy the token once its tag holds this epoch: rows first, then the tag.
    // Rows and prob gradients are device-scope stores, so their completion orders them before the
    // tag; a release fence would also write back the WGP cache (~14 us per reduce at T2048).
    if (local)
        combine_reduce_rows(a, y, s, t, part, local, tm, base);
    if (s == a.me)
        return;
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (t < T && part == 0 && lane == 0)
        __hip_atomic_store(a.hits + (size_t) s * a.Tmax + t, (uint32_t) a.epoch << 1 | (local != 0),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// The prob of every received row of a dispatch, grid (Tmax * K / kThreads, NR): thread j of
// column s handles entry j of source s's metadata.
__global__ void __launch_bounds__(kThreads) permuted_probs_kernel(Args a, float *out) {
    const int    rp = a.rp, s = blockIdx.y;
    const size_t j = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if (j >= (size_t) a.ctok[rp * a.NR + s] * a.K)
        return;
    const uint2 e = meta_of(a, rp, s)[j];
    if (e.x == kNoExpert || (int) (e.x >> kSlotBits) / a.El != a.me)
        return;
    out[a.cbase[((size_t) rp * a.NR + s) * a.El + (e.x >> kSlotBits) % a.El] +
        (e.x & ((1u << kSlotBits) - 1))] = __uint_as_float(e.y);
}

// Consecutive set bits of words[x] from bit b on, continuing into the next words (below nw) while
// they are full.
__device__ __forceinline__ uint32_t run_length(const uint32_t *words, int x, int b, int nw) {
    uint32_t len = 0;
    for (uint64_t v = words[x] >> b, avail = 32 - b;; v = words[x], avail = 32) {
        const uint32_t ones = __builtin_ctzll(~v);
        len += ones;
        if (ones < avail || ++x == nw)
            return len;
    }
}

// Combine post, one block per queue, beside the reduce blocks: queue i copies its slice of each
// phase of the other sources' tokens (see cseg: one source or two per phase) in steps of kPostWin
// tokens, each once reduce tagged its tokens: one packet per run of consecutive tokens that went to
// this rank (reduce wrote no partial row for the others), runs split at kMaxCopyBytes, then a
// doorbell; after a source's rows of a phase, its prob-gradient copies and its arrival word.
__device__ __forceinline__ void combine_post(const Args &a, int i) {
    static_assert(kWave == 32 && kPostWin % kWave == 0 && kPostWin <= kThreads,
                  "a wave's tokens are a 32-bit word");
    constexpr int       kWords = kPostWin / kWave;
    __shared__ uint32_t words[kWaves], wsum[kWaves];
    __shared__ uint64_t start_dw;
    const int           p    = a.epoch & 1;
    const int           lane = kittens::laneid(), wave = kittens::warpid();
    const DeviceQueue  &q      = a.dq[i];
    const uint64_t      mask   = q.ring_bytes / 4 - 1;
    const uint32_t      maxrun = (uint32_t) max<uint64_t>(1, kMaxCopyBytes / a.row);
    const uint64_t      pgmax  = kMaxCopyBytes / (a.K * 4); // tokens per prob-gradient copy
    const int           P      = cphases(a);
    // Tokens [lo, lo + n) of source s are in this queue's slice of phase ph; true if they end it.
    auto slice = [&](int ph, int s, uint32_t &lo, uint32_t &n) {
        uint64_t       N;
        const uint64_t S = cseg(a, P, a.me, ph, s, &N), T = a.ctok[a.rp * a.NR + s];
        const uint64_t c = ccut(P, T), base = ph ? c : 0, len = ph ? T - c : c;
        const int      k   = cslice(a, ph, i);
        const uint64_t qlo = N * k / a.Q, qhi = N * (k + 1) / a.Q;
        const uint64_t b = max(qlo, S), e = min(qhi, S + len);
        lo = (uint32_t) (base + b - S);
        n  = e > b ? (uint32_t) (e - b) : 0;
        return e >= qhi;
    };
    if (threadIdx.x == 0) {
        // Room for a packet per token; only the runs' packets are written.
        uint64_t dwords = 0;
        for (int x = 0; x < P * (a.NR - 1); x++) {
            uint32_t lo, n;
            slice(x / (a.NR - 1), (a.me + 1 + x % (a.NR - 1)) % a.NR, lo, n);
            dwords +=
                n ? (n + (a.gpp ? (n + pgmax - 1) / pgmax : 0)) * kCopyDwords + kFenceDwords : 0;
        }
        const uint64_t w = q.w;
        while (w + dwords * 4 - load_sys(q.rptr) > q.ring_bytes)
            spin_pause();
        start_dw = w / 4;
    }
    const uint32_t etag = (uint32_t) a.epoch << 1;
    uint64_t       at   = 0; // dwords written after start_dw
    for (int x = 0; x < P * (a.NR - 1); x++) {
        const int  ph = x / (a.NR - 1), s = (a.me + 1 + x % (a.NR - 1)) % a.NR;
        uint32_t   lo, n;
        const bool last = slice(ph, s, lo, n) && ph == P - 1;
        if (n == 0)
            continue;
        const uint32_t *hit  = a.hits + (size_t) s * a.Tmax + lo;
        const uint64_t  from = a.part + (((uint64_t) p * a.NR + s) * a.Tmax + lo) * a.row;
        const uint64_t  to = a.crecv_peer[s] + (((uint64_t) p * a.NR + a.me) * a.Tmax + lo) * a.row;
        for (uint32_t r0 = 0; r0 < n; r0 += kPostWin) {
            // Thread x waits for token r0 + x; word w of the step holds tokens r0 + 32 w .. + 31.
            uint32_t h = 0;
            if (threadIdx.x < kPostWin && r0 + threadIdx.x < n) {
                uint32_t v;
                while (((v = __hip_atomic_load(hit + r0 + threadIdx.x, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT)) &
                        ~1u) != etag)
                    spin_pause();
                h = v & 1;
            }
            const uint32_t bits = (uint32_t) __ballot(h);
            if (lane == 0)
                words[wave] = bits;
            __syncthreads();
            const bool     own    = threadIdx.x < kWords;
            const uint32_t m      = own ? words[threadIdx.x] : 0;
            const uint32_t prev   = own && threadIdx.x ? words[threadIdx.x - 1] >> 31 : 0;
            const uint32_t starts = m & ~(m << 1 | prev);
            const uint32_t r      = r0 + 32 * threadIdx.x;
            uint32_t       cnt    = 0;
            for (uint32_t st = starts; st; st &= st - 1)
                cnt += (run_length(words, threadIdx.x, __builtin_ctz(st), kWords) + maxrun - 1) /
                       maxrun;
            uint32_t before = cnt;
            for (int d = 1; d < kWave; d <<= 1) {
                const uint32_t v = __shfl_up(before, d);
                before += lane >= d ? v : 0;
            }
            if (lane == kWave - 1)
                wsum[wave] = before;
            __syncthreads();
            before -= cnt;
            uint32_t total = 0;
            for (int w = 0; w < kWaves; w++) {
                before += w < wave ? wsum[w] : 0;
                total += wsum[w];
            }
            for (uint32_t st = starts; st; st &= st - 1) {
                const int      b   = __builtin_ctz(st);
                const uint32_t len = run_length(words, threadIdx.x, b, kWords);
                for (uint32_t o = 0; o < len; o += maxrun, before++) {
                    const uint64_t off = (uint64_t) (r + b + o) * a.row;
                    put_copy_linear(q.ring, start_dw + at + (uint64_t) before * kCopyDwords, mask,
                                    from + off, to + off, min(maxrun, len - o) * a.row);
                }
            }
            at += (uint64_t) total * kCopyDwords;
            // System scope: the partial rows are written back before the engine reads them.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
            __syncthreads(); // also: words and wsum are rewritten by the next step
            if (threadIdx.x == 0 && total) {
                const uint64_t w = (start_dw + at) * 4;
                store_sys(q.wptr, w);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
                store_sys(q.doorbell, w);
            }
        }
        if (a.gpp) {
            const uint64_t pfrom = (uint64_t) (pgrad_of(a, a.part, p, s) + (size_t) lo * a.K);
            const uint64_t pto =
                (uint64_t) (pgrad_of(a, a.crecv_peer[s], p, a.me) + (size_t) lo * a.K);
            for (uint64_t r = 0; r < n; r += pgmax, at += kCopyDwords)
                if (threadIdx.x == 0)
                    put_copy_linear(q.ring, start_dw + at, mask, pfrom + r * a.K * 4,
                                    pto + r * a.K * 4,
                                    (uint32_t) ((n - r < pgmax ? n - r : pgmax) * a.K * 4));
        }
        if (threadIdx.x == 0)
            put_fence(q.ring, start_dw + at, mask, carrive_of(a, s, a.me, ph, i),
                      (uint32_t) a.epoch);
        at += kFenceDwords;
        if (!last) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint64_t w = (start_dw + at) * 4;
                store_sys(q.wptr, w);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
                store_sys(q.doorbell, w);
            }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __syncthreads();
    if (threadIdx.x == 0 && at) {
        const uint64_t w = (start_dw + at) * 4;
        store_sys(q.wptr, w);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        store_sys(q.doorbell, w);
        a.dq[i].w = w;
    }
}

// Combine stage 1 kernel. Blocks [0, Q) post (combine_post); the next Q * reduce_chunks reduce the
// queues' slices interleaved, chunk c of queue q (kRedTok tokens of one source) in block
// Q + c * Q + q, so that every queue's first tokens are tagged first; the rest reduce this rank's
// own tokens. The post blocks wait for the reduce blocks, never the other way round.
__host__ __device__ __forceinline__ int reduce_chunks(int NR, int Q, int Tmax) {
    const int len = (int) (((int64_t) (NR - 1) * ((Tmax + 1) / 2) + Q - 1) / Q); // per phase
    return NR > 1 ? 2 * ((len + kRedTok - 1) / kRedTok + NR - 2) : 0;
}
// Reduce block L (after the post blocks): source s, tokens [t0, T); false if it has none.
__device__ __forceinline__ bool reduce_block(const Args &a, int L, int &s, int &t0, int &T) {
    const int nq = a.NR > 1 ? a.Q : 0, kc = reduce_chunks(a.NR, a.Q, a.Tmax);
    if (L >= nq * kc) {
        s = a.me, t0 = (L - nq * kc) * kRedTok, T = (int) a.ctok[a.rp * a.NR + a.me];
        return t0 < T;
    }
    const int q = L % a.Q;
    int       c = L / a.Q;
    const int P = cphases(a);
    for (int h = 0; h < P; h++) {
        uint64_t N, S = 0;
        cseg(a, P, a.me, h, a.me, &N);
        const int      k   = cslice(a, h, q);
        const uint64_t qlo = N * k / a.Q, qhi = N * (k + 1) / a.Q;
        for (int j = 1; j < a.NR; j++) {
            const int      x  = (a.me + j) % a.NR;
            const uint64_t Tx = a.ctok[a.rp * a.NR + x], cx = ccut(P, Tx), base = h ? cx : 0;
            const uint64_t n = h ? Tx - cx : cx, b = max(qlo, S), e = min(qhi, S + n);
            const int      ch = e > b ? (int) ((e - b + kRedTok - 1) / kRedTok) : 0;
            if (c < ch) {
                s = x, t0 = (int) (base + b - S) + c * kRedTok, T = (int) (base + e - S);
                return true;
            }
            c -= ch;
            S += n;
        }
    }
    return false;
}
__global__ void __launch_bounds__(kThreads) combine_kernel(Args a, const uint4 *y) {
    const int nq = a.NR > 1 ? a.Q : 0;
    if ((int) blockIdx.x < nq)
        return combine_post(a, blockIdx.x);
    int s, t0, T;
    if (reduce_block(a, blockIdx.x - nq, s, t0, T))
        combine_reduce(a, y, s, t0, T);
}

// Combine stage 2, one wave per token of this rank; R = a.NR.
template <int R>
__global__ void __launch_bounds__(kThreads) combine_final_kernel(Args a, uint4 *out, int T) {
    __shared__ uint2 meta[kTokPerBlk * kMaxTopk];
    const int        p = a.epoch & 1, t0 = blockIdx.x * kTokPerBlk;
    if (t0 >= T)
        return;
    const uint2 *tm = block_meta(a, meta, meta_of(a, a.rp, a.me), t0, T);
    // Thread r waits for the queues of rank r that carry this block's tokens, in their phases.
    if (threadIdx.x < a.NR && threadIdx.x != a.me) {
        const int r = threadIdx.x, tl = min(t0 + kTokPerBlk, T) - 1;
        const int P = cphases(a), hm = (int) ccut(P, a.ctok[a.rp * a.NR + a.me]);
        for (int h = t0 >= hm; h <= (tl >= hm); h++) {
            uint64_t       N;
            const uint64_t S  = cseg(a, P, r, h, a.me, &N);
            const int      lo = h ? max(t0, hm) - hm : t0, hi = h ? tl - hm : min(tl, hm - 1);
            const int      k0 = min(queue_of((uint32_t) N, a.Q, (uint32_t) (S + lo)), a.Q - 1);
            const int      k1 = min(queue_of((uint32_t) N, a.Q, (uint32_t) (S + hi)), a.Q - 1);
            for (int k = k0; k <= k1; k++) {
                if (N * k / a.Q == N * (k + 1) / a.Q)
                    continue; // an empty slice (N < Q) signals nothing
                const uint32_t *w = (const uint32_t *) carrive_of(a, a.me, r, h, cqueue(a, h, k));
                while (
                    (int32_t) (__hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) -
                               (uint32_t) a.epoch) < 0)
                    spin_pause();
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int t = t0 + kittens::warpid(), lane = kittens::laneid();
    if (t >= T)
        return;
    uint32_t ranks = 0;
    for (int k = 0; k < a.K; k++) {
        const uint32_t m = tm[k].x;
        ranks |= m != kNoExpert ? 1u << ((m >> kSlotBits) / a.El) : 0u;
    }
    ranks = __builtin_amdgcn_readfirstlane(ranks);
    if (a.gprobs && lane < a.K) {
        const uint32_t m = tm[lane].x;
        a.gprobs[(size_t) t * a.K + lane] =
            m != kNoExpert
                ? pgrad_of(a, a.crecv, p, (m >> kSlotBits) / a.El)[(size_t) t * a.K + lane]
                : 0.f;
    }
    const int    vec    = a.row / 16;
    const auto   in     = (const u32x4 *) (a.crecv + ((size_t) p * R * a.Tmax + t) * a.row);
    const size_t stride = (size_t) a.Tmax * vec;
    // Every rank's row is loaded and only the token's ranks are added: a load under a branch waits
    // for the one before it. Lanes past the end redo the last chunk (the same value). The reads are
    // uncached and latency-bound: C chunks x R rows in flight per lane.
    constexpr int C = R <= 4 ? 4 : 2;
    for (int c0 = lane; c0 < vec; c0 += C * kWave) {
        u32x4 v[C][R];
#pragma unroll
        for (int k = 0; k < C; k++) {
            const int c = min(c0 + k * kWave, vec - 1);
#pragma unroll
            for (int r = 0; r < R; r++)
                v[k][r] = in[r * stride + c];
        }
#pragma unroll
        for (int k = 0; k < C; k++) {
            float acc[8] = {};
#pragma unroll
            for (int r = 0; r < R; r++)
                if ((ranks >> r) & 1)
                    fma8(acc, 1.f, v[k][r]);
            out[(size_t) t * vec + min(c0 + k * kWave, vec - 1)] = pack8(acc);
        }
    }
}

// The SDMA queues of a device, shared by its engines (one per MoE layer, say): the engines post
// on one stream, so the write pointer of each queue (in dq) advances in order.
struct QueuePool {
    std::vector<std::unique_ptr<SdmaQueue>> queues;
    DeviceQueue                            *dq         = nullptr;
    uint64_t                                ring_bytes = 0;
    ~QueuePool() {
        (void) hipDeviceSynchronize();
        queues.clear();
        (void) hipFree(dq);
    }
};

std::shared_ptr<QueuePool> queue_pool(int device, int num_queues, uint64_t ring_bytes) {
    static std::mutex                                              mu;
    static std::map<std::pair<int, int>, std::weak_ptr<QueuePool>> pools;
    std::lock_guard<std::mutex>                                    lock(mu);
    std::weak_ptr<QueuePool> &slot = pools[{device, num_queues}];
    if (auto pool = slot.lock()) {
        PRIMUS_TURBO_CHECK(pool->ring_bytes >= ring_bytes, "the SDMA queues of device ", device,
                           " have ", pool->ring_bytes, "-byte rings, an engine needs ", ring_bytes);
        return pool;
    }
    // Opened once per process and never closed: queue creation fails after a close and reopen.
    static const HSAKMT_STATUS kfd = hsaKmtOpenKFD();
    PRIMUS_TURBO_CHECK_HSAKMT(kfd);
    const uint32_t node = kfd_node_of(device);
    auto           pool = std::make_shared<QueuePool>();
    pool->ring_bytes    = ring_bytes;
    std::vector<DeviceQueue> dq;
    for (int i = 0; i < num_queues; i++) {
        pool->queues.emplace_back(new SdmaQueue(node, i % 16, ring_bytes));
        dq.push_back(pool->queues.back()->device_queue());
    }
    PRIMUS_TURBO_CHECK_HIP(hipMalloc(&pool->dq, sizeof(DeviceQueue) * num_queues));
    PRIMUS_TURBO_CHECK_HIP(
        hipMemcpy(pool->dq, dq.data(), sizeof(DeviceQueue) * num_queues, hipMemcpyHostToDevice));
    slot = pool;
    return pool;
}

} // namespace

class Engine {
public:
    Engine(const Config &c, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs,
           const uint64_t *crecv_ptrs, uint64_t part)
        : cfg(c) {
        PRIMUS_TURBO_CHECK(c.num_ranks >= 1 && c.num_ranks <= kMaxRanks, "num_ranks ", c.num_ranks);
        PRIMUS_TURBO_CHECK(!c.combine || (c.max_tokens < (1 << kSlotBits) &&
                                          c.row_bytes % 16 == 0 && crecv_ptrs && part),
                           "combine needs max_tokens < 2^22, row_bytes % 16 == 0 and its buffers");
        PRIMUS_TURBO_CHECK(c.num_experts <= kMaxExperts && c.num_experts % c.num_ranks == 0,
                           "num_experts ", c.num_experts);
        PRIMUS_TURBO_CHECK(c.num_topk >= 1 && c.num_topk <= kMaxTopk, "num_topk ", c.num_topk);
        PRIMUS_TURBO_CHECK(c.num_queues >= 1 && c.num_queues <= kMaxQueues, "num_queues ",
                           c.num_queues);
        PRIMUS_TURBO_CHECK(c.row_bytes > 0 && c.row_bytes <= (1 << 30), "row_bytes ", c.row_bytes);
        int device;
        PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
        PRIMUS_TURBO_CHECK_HIP(
            hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, device));
        // Room for one epoch of one queue: its share of every expert plus the arrival atomics.
        const uint64_t rows_per_queue =
            (uint64_t) c.max_tokens * c.num_topk / c.num_queues + c.num_experts;
        const uint64_t ring_bytes = std::max<uint64_t>(
            4ull << 20, 1ull << (64 - __builtin_clzll(rows_per_queue * kCopyDwords * 8)));
        pool = queue_pool(device, c.num_queues, ring_bytes);
        a.dq = pool->dq;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.idx, (size_t) c.num_experts * c.max_tokens * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.cnt, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.cnt, 0, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.listed, 2 * sizeof(uint64_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.listed, 0, 2 * sizeof(uint64_t)));
        a.stored = a.listed + 1;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.overflow, sizeof(int)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.overflow, 0, sizeof(int)));
        const CtrlLayout L(c.num_ranks, c.num_experts, c.max_tokens, c.num_topk, c.combine);
        a.L = L, a.combine = c.combine;
        if (c.combine) {
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.cbase, (size_t) 2 * c.num_experts * 4));
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.ccnt, (size_t) (2 * c.num_experts + 2) * 4));
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.ctok, 2 * c.num_ranks * sizeof(uint32_t)));
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.ready, 2 * sizeof(uint64_t)));
            PRIMUS_TURBO_CHECK_HIP(hipMemset(a.ready, 0, 2 * sizeof(uint64_t)));
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.hits, (size_t) c.num_ranks * c.max_tokens * 4));
            PRIMUS_TURBO_CHECK_HIP(hipMemset(a.hits, 0, (size_t) c.num_ranks * c.max_tokens * 4));
            a.crecv = crecv_ptrs[c.rank], a.part = part;
            for (int g = 0; g < c.num_ranks; g++)
                a.crecv_peer[g] = crecv_ptrs[g];
        }
        a.Q = c.num_queues, a.me = c.rank, a.NR = c.num_ranks, a.E = c.num_experts;
        a.El = c.num_experts / c.num_ranks, a.K = c.num_topk, a.Tmax = c.max_tokens;
        a.row = (uint32_t) c.row_bytes, a.cap = c.recv_rows;
        a.dedup  = c.combine && c.row_bytes % 16 == 0; // the receiver needs the metadata
        a.G      = 1;
        a.mat    = (uint64_t *) ctrl_ptrs[c.rank];
        a.arrive = (const uint64_t *) (ctrl_ptrs[c.rank] + L.arrive);
        a.cons   = (const uint64_t *) (ctrl_ptrs[c.rank] + L.cons);
        eflag    = (uint64_t *) (ctrl_ptrs[c.rank] + L.eflag);
        for (int g = 0; g < c.num_ranks; g++) {
            a.mat_peer[g]    = ctrl_ptrs[g];
            a.recv_peer[g]   = recv_ptrs[g];
            a.arrive_peer[g] = ctrl_ptrs[g] + L.arrive;
            a.cons_peer[g]   = ctrl_ptrs[g] + L.cons + c.rank * kSlot;
            a.eflag_peer[g]  = ctrl_ptrs[g] + L.eflag;
        }
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }

    ~Engine() {
        (void) hipDeviceSynchronize();
        (void) hipFree(a.idx);
        (void) hipFree(a.cnt);
        (void) hipFree(a.listed);
        (void) hipFree(a.overflow);
        (void) hipFree(a.cbase);
        (void) hipFree(a.ccnt);
        (void) hipFree(a.ctok);
        (void) hipFree(a.ready);
        (void) hipFree(a.hits);
    }

    Config                     cfg;
    Args                       a{};
    uint64_t                   routed       = 0;
    uint64_t                   last_routing = 0; // epoch of the latest dispatch (lists in idx)
    int                        last_tokens  = 0; // its token count
    int                        num_cus      = 1;
    uint64_t                  *eflag        = nullptr; // this rank's expert flags [2][El]
    std::shared_ptr<QueuePool> pool;
};

namespace {

bool local_cu(const Args &a, const void *x) {
    return !a.stream && a.row % 16 == 0 && (uintptr_t) x % 16 == 0;
}

void launch_local_copy(const Engine *engine, const Args &a, uint64_t max_rows, hipStream_t stream) {
    const uint64_t grid = std::min<uint64_t>(engine->num_cus, (max_rows + kWaves - 1) / kWaves);
    local_copy_kernel<<<std::max<uint64_t>(1, grid), kThreads, 0, stream>>>(a);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <int R = 1>
void launch_combine_final(const Args &a, int nb, uint4 *out, int T, hipStream_t stream) {
    if constexpr (R < kMaxRanks) {
        if (a.NR != R)
            return launch_combine_final<R + 1>(a, nb, out, T, stream);
    }
    combine_final_kernel<R><<<nb, kThreads, 0, stream>>>(a, out, T);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

} // namespace

size_t ctrl_bytes(int num_ranks, int num_experts, int max_tokens, int num_topk, bool combine) {
    return CtrlLayout(num_ranks, num_experts, max_tokens, num_topk, combine).bytes;
}

Engine *create(const Config &config, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs,
               const uint64_t *crecv_ptrs, uint64_t part) {
    return new Engine(config, recv_ptrs, ctrl_ptrs, crecv_ptrs, part);
}

void destroy(Engine *engine) {
    delete engine;
}

void dispatch(Engine *engine, const int64_t *topk_idx, const float *probs, const void *x,
              int num_tokens, uint64_t epoch, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(num_tokens >= 0 && num_tokens <= engine->cfg.max_tokens, "num_tokens ",
                       num_tokens, " > max_tokens ", engine->cfg.max_tokens);
    PRIMUS_TURBO_CHECK(epoch >= 1, "epochs start at 1");
    PRIMUS_TURBO_CHECK(!engine->cfg.combine || probs || num_tokens == 0,
                       "combine needs the probs at dispatch");
    Args a  = engine->a;
    a.topk  = topk_idx;
    a.probs = probs;
    a.src   = (uint64_t) x;
    a.T     = num_tokens;
    a.epoch = a.rtag     = epoch;
    a.rp                 = epoch & 1;
    const int nb         = std::max(1, (num_tokens + kThreads - 1) / kThreads);
    a.routed             = engine->routed += nb;
    a.local_cu           = local_cu(a, x);
    engine->last_routing = epoch;
    engine->last_tokens  = num_tokens;
    dispatch_kernel<<<std::max(nb, a.Q), kThreads, 0, stream>>>(a, nb);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    if (a.local_cu)
        launch_local_copy(engine, a, (uint64_t) num_tokens * a.K, stream);
}

void replay(Engine *engine, const void *x, uint64_t epoch, uint64_t route_epoch,
            hipStream_t stream) {
    PRIMUS_TURBO_CHECK(route_epoch == engine->last_routing && epoch == route_epoch + 1,
                       "a replay is epoch e + 1 of the latest dispatch e (", engine->last_routing,
                       "), got ", epoch, " of ", route_epoch);
    Args a     = engine->a;
    a.src      = (uint64_t) x;
    a.epoch    = epoch;
    a.rtag     = route_epoch;
    a.rp       = route_epoch & 1;
    a.replay   = 1;
    a.local_cu = local_cu(a, x);
    replay_kernel<<<a.Q, kThreads, 0, stream>>>(a);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    if (a.local_cu)
        launch_local_copy(engine, a, (uint64_t) engine->last_tokens * a.K, stream);
}

void wait(Engine *engine, uint64_t epoch, uint64_t route_epoch, int64_t *group_lens,
          int64_t *group_offs, hipStream_t stream) {
    Args a                     = engine->a;
    a.epoch                    = epoch;
    a.rtag                     = route_epoch;
    a.rp                       = route_epoch & 1;
    a.replay                   = epoch != route_epoch;
    const uint64_t same_parity = (epoch + (epoch & 1)) >> 1;
    // The expand blocks stay resident while rows land: at most one per CU.
    const int64_t items = (int64_t) (a.NR - 1) * a.Tmax;
    const int     nx    = a.dedup && a.NR > 1
                              ? (int) std::min<int64_t>(engine->num_cus, (items + kWaves - 1) / kWaves)
                              : 0;
    wait_kernel<<<1 + nx, kThreads, 0, stream>>>(a, same_parity, group_lens, group_offs);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void counts(Engine *engine, uint64_t epoch, uint64_t route_epoch, int64_t *group_lens,
            int64_t *group_offs, hipStream_t stream) {
    Args a   = engine->a;
    a.epoch  = epoch;
    a.rtag   = route_epoch;
    a.rp     = route_epoch & 1;
    a.replay = epoch != route_epoch;
    wait_kernel<<<1, kThreads, 0, stream>>>(a, 0, group_lens, group_offs);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void permuted_probs(Engine *engine, uint64_t epoch, float *out, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(engine->cfg.combine, "the engine was created without combine");
    Args a  = engine->a;
    a.epoch = a.rtag = epoch;
    a.rp             = epoch & 1;
    const dim3 grid((a.Tmax * a.K + kThreads - 1) / kThreads, a.NR);
    permuted_probs_kernel<<<grid, kThreads, 0, stream>>>(a, out);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void combine_post(Engine *engine, const void *y, uint64_t epoch, uint64_t route_epoch,
                  bool weighted, const float *grad_permuted_probs, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(engine->cfg.combine, "the engine was created without combine");
    Args a       = engine->a;
    a.epoch      = epoch;
    a.rtag       = route_epoch;
    a.rp         = route_epoch & 1;
    a.weighted   = weighted;
    a.gpp        = grad_permuted_probs;
    const int nq = a.NR > 1 ? a.Q : 0;
    const int nb = nq * (1 + reduce_chunks(a.NR, a.Q, a.Tmax)) + (a.Tmax + kRedTok - 1) / kRedTok;
    combine_kernel<<<nb, kThreads, 0, stream>>>(a, (const uint4 *) y);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void combine_final(Engine *engine, uint64_t epoch, uint64_t route_epoch, int num_tokens, void *out,
                   float *grad_probs, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(engine->cfg.combine, "the engine was created without combine");
    PRIMUS_TURBO_CHECK(num_tokens >= 0 && num_tokens <= engine->cfg.max_tokens, "num_tokens ",
                       num_tokens);
    Args a       = engine->a;
    a.epoch      = epoch;
    a.rtag       = route_epoch;
    a.rp         = route_epoch & 1;
    a.gprobs     = grad_probs;
    const int nb = std::max(1, (num_tokens + kTokPerBlk - 1) / kTokPerBlk);
    launch_combine_final(a, nb, (uint4 *) out, num_tokens, stream);
}

void combine(Engine *engine, const void *y, uint64_t epoch, uint64_t route_epoch, int num_tokens,
             void *out, bool weighted, const float *grad_permuted_probs, float *grad_probs,
             hipStream_t stream) {
    PRIMUS_TURBO_CHECK(num_tokens >= 0 && num_tokens <= engine->cfg.max_tokens, "num_tokens ",
                       num_tokens);
    combine_post(engine, y, epoch, route_epoch, weighted, grad_permuted_probs, stream);
    combine_final(engine, epoch, route_epoch, num_tokens, out, grad_probs, stream);
}

void consumed(Engine *engine, uint64_t epoch, hipStream_t stream) {
    consumed_kernel<<<1, 64, 0, stream>>>(engine->a, epoch);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

int *overflow_flag(Engine *engine) {
    return engine->a.overflow;
}

void set_stream(Engine *engine, bool on, int group) {
    const Config &c = engine->cfg;
    PRIMUS_TURBO_CHECK(group >= 1 && engine->a.El % group == 0, "stream group ", group,
                       " does not divide the ", engine->a.El, " local experts");
    PRIMUS_TURBO_CHECK(!on || engine->a.Q % engine->a.NR == 0, "streaming needs the ",
                       engine->a.Q, " queues to be a multiple of the ", engine->a.NR, " ranks");
    engine->a.stream = on;
    engine->a.G      = group;
    engine->a.dedup  = !on && c.combine && c.row_bytes % 16 == 0;
}

uint64_t *expert_flags(Engine *engine) {
    return engine->eflag;
}

uint64_t expert_flag_target(Engine *engine, uint64_t epoch) {
    return ((epoch + (epoch & 1)) >> 1) * engine->a.Q;
}

} // namespace primus_turbo::sdma_ep
