/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Buffers. A dispatch uses a routing buffer (its count matrix, token lists and combine metadata,
// kept until its backward is done) and a staging buffer (cap rows where the other ranks' rows land,
// and their arrival counters; free again once the wait copied the rows out); a replay uses a
// staging buffer and the routing buffer of its dispatch. The host picks the same buffers on every
// rank, and a buffer's generation counts its uses from 1. Using generation n of a buffer needs
// every rank to have released generation n - 1 (release_kernel writes n - 1 into that rank's word
// of the buffer on every rank), so a buffer is never written while some rank still reads its
// previous use.
//
// Per dispatch (epoch e, routing generation rgen, staging generation sgen), one kernel on the
// caller's stream:
//   route  token-parallel: claim a position per (token, expert); the last block to claim waits
//          until every rank released rgen - 1 of the routing buffer and sgen - 1 of the staging
//          buffer, then stores this rank's per-expert counts into the count matrix of every rank
//          (word = e << 32 | count). Then every block records its tokens in the experts' lists.
//   post   one block per SDMA queue: wait for the whole count matrix, place this rank's rows of
//          each expert in the receiver's layout (experts in order, sources stacked in rank order
//          inside an expert), wait for the lists, write a share of the rows as COPY_LINEAR into the
//          receivers' staging buffers (queue i walking the receivers from me + i), then one ATOMIC
//          add per receiver into the staging buffer's word of (me, i) there (with 256-byte rows,
//          each other receiver's right after its rows, so that its wait copies them out as they
//          land); write pointer and doorbell after the first kThreads rows and again at the end.
// A token's row goes to another rank once, to its first entry there; the rows a rank sends to
// itself are not packets. When some receiver would get more than cap rows, every rank sees it in
// the same count matrix: no rank sends a row, the arrivals still go out, and the epoch's routing
// buffer is marked overflowed (rovf), so its wait reports no rows, its combine sums nothing and
// every output is zero.
//
// wait writes the caller's out ([rows][row], in the layout above): local_copy_kernel copies this
// rank's rows to itself from x, and the blocks of wait_kernel after the first copy every row from
// another rank, as each (source, queue)'s rows land, from the staging buffer into all of the
// token's entries in out. wait spins until the staging buffer's word of every (source, queue)
// holds sgen: one arrival per use, exact because generation sgen + 1 cannot post before every rank
// released sgen. The staging buffer is released right after the wait.
//
// Route also stores (expert << 22 | position, prob) of every (token, k) in this rank's part of the
// routing buffer's shared block (after the lists, so off the path to the first rows), the
// publishing block sends the token count to every rank, and queue (g - me) % NR % Q copies the
// metadata to rank g right before its arrival there. wait keeps the token counts, the row of
// position 0 and the rows of every (source, local expert), in the routing buffer.
// Combines are numbered c = 1, 2, ... in issue order and use the combine buffers of c & 1; the
// partial rows of c may be written once every rank finished combine c - 2 (cdone), which the last
// block of each final publishes. Combine c, two kernels:
//   reduce  token-parallel over every source s: from s's metadata, add the prob-weighted expert
//   + post  outputs of this rank's experts into one bf16 row per (s, token), into the combine
//           receive buffer for s == me and into the partial buffer otherwise, then tag the token
//           with c. In the same kernel, one block per SDMA queue: the other sources' tokens are one
//           list (sources from me + 1 on) and each queue copies the partial rows of its slice of it
//           (one source or two) as reduce tags them, the runs of tokens that went to this rank, to
//           the source's combine receive buffer (row [me][token]), a doorbell per step; after a
//           source, a FENCE writes c into its word of (me, queue). The reduce blocks take the
//           queues' slices interleaved, so every queue has rows to send early.
//   final   per block, wait for the words of the queues of every other rank whose slices hold
//           its tokens, add the partial rows of the ranks each token went to.
// The combine receive buffer is uncached, so final reads what the engines wrote.
//
// Backward. A replay (a later epoch over the routing buffer of an unreleased dispatch) runs post
// alone: rows of a [T][H] gradient go through a staging buffer to the rows of its wait's out where
// the dispatch's wait put the same (token, k). Its wait reads the dispatch's counts. A combine over
// the replay reduces the expert-input gradients into the token gradients, and with the
// permuted-prob gradients also sends each (token, k)'s back to the source (after its rows, before
// the arrival word).
//
// gfx950 (sdma/arch.cuh). KFD recommends one even SDMA engine per xGMI link, a kernel's doorbell
// does not start the queues of odd engines, and one engine fills a link, so a rank's queues are
// bound to peers: num_queues (Qg) per other rank, on the engine of the link to it (kPeerQueues,
// serves). A dispatch's or replay's queue to rank g sends, after the routing metadata (dispatch),
// the rows of its tokens in token order (positions from this rank's metadata) and every few steps
// FENCEs generation << 24 | tokens walked into g's progress word of (me, queue); g's wait copies a
// token's row once its queue walked past it. A combine's queues to source s return s's tokens only.
// What the engines write and the CUs read is uncached and loaded past the CU's L1; what the CUs
// write in a kernel for its engines to read (combine partial rows) is uncached too, so a doorbell
// needs the stores complete rather than an L2 write-back.
//
// The control words carry the epoch or generation they belong to; one ahead of what a reader
// expects means a buffer was reused under it, and traps.
#include "ep/zero_ep.h"

#include "sdma/arch.cuh"
#include "sdma/sdma_queue.cuh"

#include <algorithm>
#include <memory>
#include <vector>

namespace primus_turbo::zero_ep {

using namespace primus_turbo::sdma;
using zero_arch::lane_id;
using zero_arch::wave_id;

namespace {

constexpr int      kThreads      = 256;
constexpr int      kMaxTopk      = 16;
constexpr int      kPerThread    = (kMaxExperts + kThreads - 1) / kThreads;
constexpr uint64_t kWordStride   = 64;
constexpr int      kWave         = zero_arch::kWave;
constexpr int      kTokPerBlk    = kThreads / kWave;
constexpr uint32_t kPosBits      = 22;
constexpr uint32_t kNoExpert     = ~0u;
constexpr uint32_t kRepeat       = 1u << 31; // idx: not the token's first entry on that rank
constexpr uint64_t kMaxCopyBytes = 4ull << 20;
constexpr int      kWaves        = kThreads / kWave;
constexpr int      kCopyUnroll   = 16; // uint4 loads in flight per lane in local_copy_kernel
constexpr int      kReduceChunks = 4;  // 16-byte chunks per lane and row in a combine reduce step
// Tokens per combine post step. A step is a few round trips (its tags, the ring stores, the write
// pointer in host memory, the doorbell); gfx950's queue per source walks all of the source's
// tokens, gfx1250's 16 queues a 16th of all sources' tokens each.
constexpr int kPostWin    = zero_arch::kGfx950 ? 256 : 64;
constexpr int kReduceRows = 2;                // rows loaded together in a combine reduce step
constexpr int kRedTok     = 2;                // tokens per combine reduce block
constexpr int kRedParts   = kWaves / kRedTok; // waves per token in a reduce block
constexpr int kPhaseTok   = 2048; // mean tokens per rank from which combine has two phases

// wait_kernel's and local_copy_kernel's blocks have twice the waves, so fewer CUs keep the rows
// in flight (and spin for arrivals); wait's block 0 uses the first kThreads.
constexpr int kWaitThreads = 2 * kThreads;
constexpr int kWaitWaves   = kWaitThreads / kWave;

// For arrays of loaded rows: an array of HIP's uint4 (a struct with a union) stays in scratch.
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// A routing buffer's shared block (one per rank, zeroed, uncached), byte offsets: mat [ranks][E] of
// uint64 (epoch << 32 | rows of source s for expert e), rcons [ranks] words kWordStride apart (the
// last generation of the buffer each rank released), ntok [ranks] (epoch << 32 | tokens of that
// source), meta [ranks][max_tokens * topk] of uint2 (expert << 22 | position or kNoExpert, prob
// bits), written by each source into its own part here and copied by its engines into the same
// part of every other rank.
struct RoutingLayout {
    uint64_t mat = 0, rcons = 0, ntok = 0, meta = 0, bytes = 0;
    RoutingLayout() = default;
    RoutingLayout(int nr, int e, int tmax, int k) {
        rcons              = ((uint64_t) nr * e * 8 + 255) / 256 * 256;
        ntok               = rcons + nr * kWordStride;
        meta               = ntok + ((uint64_t) nr * 8 + 255) / 256 * 256;
        const uint64_t end = meta + (uint64_t) nr * tmax * k * 8;
        bytes              = (end + 4095) / 4096 * 4096;
    }
};

// A staging buffer's shared signals (zeroed, uncached): arrive [kMaxRanks][kMaxQueues] of uint64
// (one per use of the buffer from each (source, queue)), then scons [kMaxRanks] words kWordStride
// apart (the last generation each rank released), then (gfx950) progress [kMaxRanks][kMaxQueues] of
// uint32: generation << 24 | tokens the (source, queue) has walked in this use (see post).
constexpr uint64_t kStagingCons     = (uint64_t) kMaxRanks * kMaxQueues * 8;
constexpr uint64_t kStagingProgress = kStagingCons + kMaxRanks * kWordStride;
constexpr uint64_t kStagingSignal   = (kStagingCons + kMaxRanks * kWordStride + 4095) / 4096 * 4096;
static_assert(kStagingProgress + kMaxRanks * kMaxQueues * 4 <= kStagingSignal, "progress words");
// A progress word: the low byte of the staging generation, then the tokens walked (< 2^22).
constexpr uint32_t                           kGenMask = 0xff000000u;
__host__ __device__ __forceinline__ uint32_t progress_gen(uint64_t sgen) {
    return (uint32_t) (sgen & 0xff) << 24;
}
// Progress FENCEs per queue and use (gfx950), besides the one after the metadata: each costs the
// engine a round trip to the receiver.
constexpr uint32_t kProgressFences = 4;
// The combine control words (zeroed, uncached): carrive [kMaxRanks][2][kMaxQueues] of uint32 (the
// last combine each (rank, phase, queue) signaled here), then cdone [kMaxRanks] words kWordStride
// apart (the last combine each rank finished).
constexpr uint64_t kCombineDone = (uint64_t) kMaxRanks * 2 * kMaxQueues * 4;
constexpr uint64_t kCombineCtrl = (kCombineDone + kMaxRanks * kWordStride + 4095) / 4096 * 4096;

// A routing buffer's local state, byte offsets: idx [E][Tmax]; cbase [ranks][El] (row in out of
// position 0 of (source, local expert)); ccnt [ranks][El] (its rows); ctok [ranks] (tokens of each
// source); ready (the dispatch epoch whose wait wrote those); rovf (the epoch overflowed: nothing
// sent).
struct LocalLayout {
    uint64_t idx = 0, cbase = 0, ccnt = 0, ctok = 0, ready = 0, rovf = 0, bytes = 0;
    LocalLayout() = default;
    LocalLayout(int nr, int e, int tmax) {
        cbase = ((uint64_t) e * tmax * 4 + 255) / 256 * 256;
        ccnt  = cbase + (uint64_t) e * 4;
        ctok  = ccnt + (uint64_t) e * 4;
        ready = (ctok + (uint64_t) nr * 4 + 7) / 8 * 8;
        rovf  = ready + 8;
        bytes = (rovf + 8 + 255) / 256 * 256;
    }
};

struct Args {
    DeviceQueue   *dq;
    int            Q, me, NR, E, El, K, T, Tmax;
    uint32_t       row;
    int            Qg; // queues per group (gfx950; see serves), in the padding before epoch
    uint64_t       epoch;
    int64_t        cap;
    const int64_t *topk;
    uint64_t       src;    // the rows of the dispatch or replay
    uint64_t       out;    // wait: where the received rows go
    uint32_t      *cnt;    // [2][E] position counters, then [2] finished-block counters
    uint64_t      *listed; // route blocks of all epochs so far whose idx entries are written
    uint64_t       routed; // value of listed once this epoch's route blocks are done
    uint64_t      *stored; // as listed, for the combine metadata
    int           *overflow;
    // The routing buffer: its generation, its shared block on every rank and its local state.
    uint64_t      rgen;
    uint64_t      ctrl_peer[kMaxRanks];
    RoutingLayout L;
    uint32_t     *idx;   // [E][Tmax]
    uint32_t     *cbase; // [NR][El]
    uint32_t     *ccnt;  // [NR][El]
    uint32_t     *ctok;  // [NR]
    uint64_t     *ready;
    uint32_t     *rovf;
    // The staging buffer: its generation, its rows and its signals on every rank.
    uint64_t sgen;
    uint64_t stage_peer[kMaxRanks];
    uint64_t ssig_peer[kMaxRanks];
    // Combine.
    const float *probs; // this dispatch's [T][K]
    uint32_t    *hits;  // [NR][Tmax]: combine reduce's tag per token, c << 1 | (expert here)
    uint32_t    *fdone; // blocks of the running combine final that are done
    // Combine receive buffer: [2][NR][Tmax] rows, then [2][NR][Tmax * K] fp32 prob gradients.
    uint64_t crecv;
    uint64_t part; // the same layout, this rank's partials for the other sources
    uint64_t crecv_peer[kMaxRanks];
    uint64_t cctrl_peer[kMaxRanks]; // every rank's combine control words
    uint64_t cseq;                  // combine number c, from 1; buffers c & 1
    // Routing epoch: the dispatch whose counts, lists and metadata an operation uses. For a
    // dispatch, its own epoch; for a replay and for combine, the dispatch whose rows they move.
    uint64_t     rtag;
    int          replay;
    int          weighted; // combine: scale by the dispatch's probs (else sum)
    const float *gpp;      // combine: per-row gradients of the permuted probs to send back
    float       *gprobs;   // combine: their [T][K] sums at the source
};

// Prob gradients of source / destination s in buffers cseq & 1 of a combine receive or partial
// buffer.
__device__ __forceinline__ float *pgrad_of(const Args &a, uint64_t buf, int s) {
    return (float *) (buf + 2ull * a.NR * a.Tmax * a.row) +
           ((size_t) (a.cseq & 1) * a.NR + s) * a.Tmax * a.K;
}
// Row t of source / destination s in buffers cseq & 1 of a combine receive or partial buffer.
__device__ __forceinline__ uint64_t crow_of(const Args &a, uint64_t buf, int s, uint64_t t) {
    return buf + (((a.cseq & 1) * a.NR + s) * a.Tmax + t) * a.row;
}

// Queues. A rank's Q queues form groups of Qg, and a group serves its own set of the other ranks:
// the receivers of its dispatch rows and the sources whose combine partial rows it returns.
//   gfx1250: one group of all Q queues serves every other rank (KFD recommends all 16 engines for
//            every link; queue i runs on engine i % 16).
//   gfx950:  rank r's group G = (g - r - 1) % NR serves rank g alone, its Qg queues on the even
//            engine KFD recommends for the link to g (each link has one; one engine fills it).
// With one rank, gfx950 keeps one group, serving nobody, for the queues' own arrivals.
constexpr bool kPeerQueues = zero_arch::kGfx950;

__host__ __device__ __forceinline__ int num_groups(int NR) {
    return kPeerQueues && NR > 1 ? NR - 1 : 1;
}
// Queues per group, the group of queue i and its index in the group.
__device__ __forceinline__ int qg(const Args &a) {
    return kPeerQueues ? a.Qg : a.Q;
}
__device__ __forceinline__ int group_of(const Args &a, int i) {
    return kPeerQueues ? i / a.Qg : 0;
}
__device__ __forceinline__ int qloc(const Args &a, int i) {
    return kPeerQueues ? i % a.Qg : i;
}
// Sources in the list of a group (combine): gfx1250 every other rank, gfx950 its one rank.
__host__ __device__ __forceinline__ int group_sources(int NR) {
    return kPeerQueues ? (NR > 1 ? 1 : 0) : NR - 1;
}
// Source j = 1 .. group_sources of the list of rank r's group G (combine), from r + 1 on.
__device__ __forceinline__ int group_source(const Args &a, int r, int G, int j) {
    return kPeerQueues ? (r + 1 + G) % a.NR : (r + j) % a.NR;
}
// The group of rank r serving rank g != r.
__device__ __forceinline__ int group_to(const Args &a, int r, int g) {
    return kPeerQueues ? (g - r - 1 + a.NR) % a.NR : 0;
}
// Whether queue i of rank r sends rows to / returns partial rows of rank g.
__device__ __forceinline__ bool serves(const Args &a, int r, int i, int g) {
    return g != r && (!kPeerQueues || group_to(a, r, g) == group_of(a, i));
}
// Dispatch: queue i of rank r walks the ranks from walk_start on (gfx1250: r + i, so that at any
// time the queues spread over all receivers; gfx950: its group's rank) and sends rows to the ones
// it serves. walk_rank: the rank at walk position w; walk_pos: the position of rank g.
__device__ __forceinline__ int walk_start(const Args &a, int r, int i) {
    return kPeerQueues ? (r + 1 + i / a.Qg) % a.NR : (r + i) % a.NR;
}
__device__ __forceinline__ int walk_rank(const Args &a, int r, int i, int w) {
    return kPeerQueues ? (walk_start(a, r, i) + w) % a.NR : (r + i + w) % a.NR;
}
__device__ __forceinline__ int walk_pos(const Args &a, int r, int i, int g) {
    return kPeerQueues ? (g - walk_start(a, r, i) + a.NR) % a.NR
                       : ((g - r - i) % a.NR + a.NR) % a.NR;
}
// The queue of rank r that copies r's routing metadata to rank g (for gfx1250 with Q >= NR, the
// queue whose first receiver is g).
__device__ __forceinline__ int meta_queue(const Args &a, int r, int g) {
    return kPeerQueues ? group_to(a, r, g) * a.Qg : (g - r + a.NR) % a.NR % a.Q;
}
// Whether (source s, queue i)'s word of a staging buffer here counts uses: every queue of this rank
// (its own arrivals) and the queues of the others that serve this rank.
__device__ __forceinline__ bool arrives(const Args &a, int s, int i) {
    return i < a.Q && (s == a.me || serves(a, s, i, a.me));
}

// Source s's metadata in this rank's block of the routing buffer.
__device__ __forceinline__ uint2 *meta_of(const Args &a, int s) {
    return (uint2 *) (a.ctrl_peer[a.me] + a.L.meta) + (size_t) s * a.Tmax * a.K;
}
__device__ __forceinline__ const uint64_t *mat_of(const Args &a) {
    return (const uint64_t *) (a.ctrl_peer[a.me] + a.L.mat);
}
// This rank's arrival words of the staging buffer, [kMaxRanks][kMaxQueues].
__device__ __forceinline__ const uint64_t *arrive_of(const Args &a) {
    return (const uint64_t *) a.ssig_peer[a.me];
}

// Combine phases: two from kPhaseTok mean tokens per rank, else one. The second phase's arrival
// fences cost every queue an engine fence, which pays once the final has enough tokens to finish
// early. The same on every rank: all ranks' token counts are known.
__device__ __forceinline__ int cphases(const Args &a) {
    uint64_t t = 0;
    for (int x = 0; x < a.NR; x++)
        t += a.ctok[x];
    return t >= (uint64_t) kPhaseTok * a.NR ? 2 : 1;
}
// Phase 0 has a source's tokens [0, ccut), phase 1 the rest, of P = cphases phases.
__device__ __forceinline__ uint64_t ccut(int P, uint64_t T) {
    return P == 2 ? T / 2 : T;
}
// Combine: rank r's queues copy the other ranks' tokens in phases (see ccut). In phase h the Qg
// queues of a group split the concatenation of its sources' phase-h tokens (group_source order),
// slice k = [N k / Qg, N (k + 1) / Qg) of the N tokens going to queue cqueue(G, h, k), and write c
// into word (r, h, queue) of each source they copied to. Every rank cuts a source's tokens at the
// same index, so the source can finish its phase-0 tokens once every rank's queues are through
// phase 0, before the flight ends. Returns where source s's phase-h tokens start in the phase-h
// list of rank r's group G; *n = N.
__device__ __forceinline__ uint64_t cseg(const Args &a, int P, int r, int G, int h, int s,
                                         uint64_t *n) {
    uint64_t start = 0, t = 0;
    for (int j = 1; j <= group_sources(a.NR); j++) {
        const int      x = group_source(a, r, G, j);
        const uint64_t T = a.ctok[x];
        start            = x == s ? t : start;
        t += h ? T - ccut(P, T) : ccut(P, T);
    }
    *n = t;
    return start;
}
// Phase 1's slices are rotated by Qg / 2, so that the queues whose slice spans two sources (two
// arrival words) differ from phase 0's. cqueue: the queue of group G with slice k; cslice: the
// slice of queue i.
__device__ __forceinline__ int cqueue(const Args &a, int G, int h, int k) {
    return G * qg(a) + (k + qg(a) - h * (qg(a) / 2)) % qg(a);
}
__device__ __forceinline__ int cslice(const Args &a, int h, int i) {
    return (qloc(a, i) + h * (qg(a) / 2)) % qg(a);
}
__device__ __forceinline__ uint64_t carrive_of(const Args &a, int s, int r, int h, int i) {
    return a.cctrl_peer[s] + (((uint64_t) r * 2 + h) * kMaxQueues + i) * 4;
}
__device__ __forceinline__ int queue_of(uint32_t T, int Q, uint32_t t) {
    return (int) ((((uint64_t) t + 1) * Q - 1) / T);
}
// Address of (source me, queue i)'s arrival counter in rank g's signals of the staging buffer.
__device__ __forceinline__ uint64_t arrive_peer(const Args &a, int g, int i) {
    return a.ssig_peer[g] + ((uint64_t) a.me * kMaxQueues + i) * 8;
}
// gfx950: (source me, queue i)'s progress word in rank g's signals; this rank's,
// [kMaxRanks][kMaxQueues].
__device__ __forceinline__ uint64_t progress_peer(const Args &a, int g, int i) {
    return a.ssig_peer[g] + kStagingProgress + ((uint64_t) a.me * kMaxQueues + i) * 4;
}
__device__ __forceinline__ const uint32_t *progress_of(const Args &a) {
    return (const uint32_t *) (a.ssig_peer[a.me] + kStagingProgress);
}
// A receiver copies a row out as the row lands, unless rows may share a cache line (one read before
// its neighbor landed would keep a stale copy of it).
__device__ __forceinline__ bool expands_early(const Args &a) {
    return a.row % 256 == 0;
}

__device__ __forceinline__ uint64_t load_sys(const uint64_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t load_sys(const uint32_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_sys(uint64_t *p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
// Back off in spin loops: a waiting kernel otherwise takes issue cycles from the GEMM on its CUs.
__device__ __forceinline__ void spin_pause() {
    __builtin_amdgcn_s_sleep(8);
}
// Thread r < NR spins until rank r's word (kWordStride apart from `words`) holds at least `need`;
// the caller syncs the block after.
__device__ __forceinline__ void wait_released(const Args &a, uint64_t words, uint64_t need) {
    if (need && threadIdx.x < a.NR)
        while (load_sys((const uint64_t *) (words + threadIdx.x * kWordStride)) < need)
            spin_pause();
}
// Thread r < NR spins until every rank released the previous generation of the staging buffer.
__device__ __forceinline__ void wait_staging_free(const Args &a) {
    wait_released(a, a.ssig_peer[a.me] + kStagingCons, a.sgen - 1);
}
__device__ __forceinline__ void wait_routing_free(const Args &a) {
    wait_released(a, a.ctrl_peer[a.me] + a.L.rcons, a.rgen - 1);
}
// Thread 0 spins until rank s finished combine c - 2, whose buffers combine c reuses.
__device__ __forceinline__ void wait_combine_free(const Args &a, int s) {
    if (a.cseq > 2 && threadIdx.x == 0)
        while (load_sys((const uint64_t *) (a.cctrl_peer[a.me] + kCombineDone + s * kWordStride)) <
               a.cseq - 2)
            spin_pause();
}
// An epoch-tagged control word (tag << 32 | value): spin until its tag reaches `tag`. A later tag
// means its buffer was reused while this reader still needed it.
__device__ __forceinline__ uint64_t check_tag(uint64_t v, uint64_t tag) {
    if ((v >> 32) != tag)
        __builtin_trap();
    return v;
}
__device__ __forceinline__ uint64_t load_tagged(const uint64_t *p, uint64_t tag) {
    uint64_t v;
    while (((v = load_sys(p)) >> 32) < tag)
        spin_pause();
    return check_tag(v, tag);
}

// Exclusive prefix of v[0, n) into out[0, n], out[n] = total; n <= kMaxExperts, kThreads or
// kWaitThreads threads.
__device__ void block_exclusive_scan(const uint32_t *v, uint32_t *out, int n) {
    __shared__ uint32_t warp_sum[kWaitThreads / kWave];
    const int           lo = threadIdx.x * kPerThread;
    uint32_t            local[kPerThread], sum = 0;
#pragma unroll
    for (int j = 0; j < kPerThread; j++) {
        local[j] = lo + j < n ? v[lo + j] : 0;
        sum += local[j];
    }
    uint32_t incl = sum;
#pragma unroll
    for (int d = 1; d < kWave; d <<= 1) {
        const uint32_t y = __shfl_up(incl, d, kWave);
        if (lane_id() >= d)
            incl += y;
    }
    if (lane_id() == kWave - 1)
        warp_sum[wave_id()] = incl;
    __syncthreads();
    uint32_t base = incl - sum;
    for (int w = 0; w < wave_id(); w++)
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

__device__ void post(const Args &a, const int i) {
    __shared__ uint32_t tot[kMaxExperts], base[kMaxExperts + 1], n[kMaxExperts],
        pre[kMaxExperts + 1], lo[kMaxExperts];
    __shared__ uint64_t dst[kMaxExperts];
    __shared__ uint32_t over[kMaxRanks], step_kept[kWaves], xoff[kMaxRanks + 1], segk[kMaxRanks];
    __shared__ uint64_t start_dw;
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
    // Every rank has the same matrix: if any receiver overflows, no rank sends a row of the epoch.
    if (threadIdx.x == 0) {
        bool any = false;
        for (int g = 0; g < a.NR; g++)
            any |= over[g] != 0;
        ovf = any;
        if (any)
            *a.overflow = 1;
        if (i == 0 && !a.replay)
            *a.rovf = any;
    }
    __syncthreads();
    if constexpr (kPeerQueues) {
        // gfx950: queue i serves rank g alone (itself with one rank) and walks its tokens
        // [T j / Qg, T (j + 1) / Qg), j = qloc(i), in order: a token's row goes to the first of
        // its entries on g, in g's layout (as gfx1250 places it), at the position route claimed
        // (this rank's metadata). A dispatch's queue meta_queue(me, g) first copies the routing
        // metadata. After the metadata and every few steps, a FENCE writes progress_gen(sgen) |
        // tokens walked into g's progress word of (me, i), so that g's wait copies the rows out
        // as they land; at the end the arrivals at g and here.
        const int g = walk_start(a, a.me, i);
#pragma unroll
        for (int u = 0; u < kPerThread; u++) {
            const int e = threadIdx.x + u * kThreads;
            if (e >= a.E)
                break;
            if (e / a.El == g)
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
        if (threadIdx.x == 0) {
            const uint64_t bytes = ((uint64_t) nt + mch) * kCopyDwords * 4 +
                                   ((uint64_t) steps / every + 3) * kFenceDwords * 4 +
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
                        d = dst[m[k] >> kPosBits] +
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
            const bool last  = s0 + kThreads >= nt;
            const bool fence = other && ((step + 1) % every == 0 || last);
            if (fence) {
                if (threadIdx.x == 0)
                    put_fence(q.ring, at, mask, prog, gen | min(s0 + kThreads, nt));
                at += kFenceDwords;
            }
            // A doorbell after every step but the last (the arrivals' doorbell follows): the
            // engine copies a step's rows (~30 us at 14 KiB rows) in far longer than the block
            // writes the next one, and must not wait for it.
            if (!last) {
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
            put_atomic_add64(q.ring, at + (other ? kAtomicDwords : 0), mask,
                             arrive_peer(a, a.me, i), 1);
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
        return;
    }
    // Queue i walks the ranks from walk_start on (gfx1250: me + i, so that at any time the queues
    // of every rank spread over all receivers instead of all sending to the same one) and sends
    // rows to the ones it serves. n and pre are indexed by walk position.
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
        if (kPeerQueues)
            return g != a.me && meta_queue(a, a.me, g) == i ? mchunks : 0u;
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
        // Arrivals at the served ranks and at this one, in rank order.
        if (kPeerQueues) {
            uint32_t to = 0;
            for (int g = 0; g < a.NR; g++)
                to |= g == a.me || serves(a, a.me, i, g) ? 1u << g : 0u;
            if (threadIdx.x < a.NR && ((to >> threadIdx.x) & 1))
                put_atomic_add64(q.ring,
                                 end + __popc(to & ((1u << threadIdx.x) - 1)) * kAtomicDwords, mask,
                                 arrive_peer(a, threadIdx.x, i), 1);
            end += (uint64_t) __popc(to) * kAtomicDwords;
        } else {
            if (threadIdx.x < a.NR)
                put_atomic_add64(q.ring, end + threadIdx.x * kAtomicDwords, mask,
                                 arrive_peer(a, threadIdx.x, i), 1);
            end += (uint64_t) a.NR * kAtomicDwords;
        }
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
// Wave w of block b copies rows b * kWaitWaves + w, + gridDim.x * kWaitWaves, ... of the local
// experts in order.
__global__ void __launch_bounds__(kWaitThreads) local_copy_kernel(Args a) {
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
    for (uint32_t j = blockIdx.x * kWaitWaves + wave_id(); j < rows; j += gridDim.x * kWaitWaves) {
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

// The blocks of wait_kernel after the first: other ranks sent a token's row once (to its first
// entry here, in the staging buffer); copy it into all of the token's entries here in a.out. Item j
// of the other sources' tokens goes to lane j / W % kWave of wave j % W, W waves. The lanes find
// their tokens' entries here and the queue that carried each row; then the wave copies each row
// once it has landed, so most of the copies run while the engines still move the rest. gfx1250:
// the items are the sources' tokens one source after the other (from me + 1 on), copied in the
// order a queue reaches this rank among its receivers, each once its (source, queue) word holds
// this epoch. gfx950: see the progress words below.
__device__ void expand(const Args &a, uint64_t expected) {
    constexpr uint32_t kNoRow = ~0u;
    // Masks over the (source, queue) words, bit s * kMaxQueues + i.
    constexpr int kMaskWords = kMaxRanks * kMaxQueues / 64;
    using Mask               = uint64_t[kMaskWords];
    const int lane           = lane_id();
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
    uint32_t n = 0;
    for (int x = 1; x < a.NR; x++)
        n += a.ctok[(a.me + x) % a.NR];
    const uint32_t W  = (gridDim.x - 1) * kWaitWaves;
    const uint32_t gw = (blockIdx.x - 1) * kWaitWaves + wave_id();
    // Words seen to hold this use of the staging buffer.
    const uint64_t *words = arrive_of(a);
    Mask            seen  = {};
    auto            set   = [](Mask &m, int b) {
#pragma unroll
        for (int w = 0; w < kMaskWords; w++)
            m[w] |= b >> 6 == w ? 1ull << (b & 63) : 0ull;
    };
    auto missing = [&](const Mask &need) {
        uint64_t m = 0;
#pragma unroll
        for (int w = 0; w < kMaskWords; w++)
            m |= need[w] & ~seen[w];
        return m != 0;
    };
    auto wait_for = [&](const Mask &need) {
        while (missing(need)) {
            for (int b0 = 0; b0 < a.NR * kMaxQueues; b0 += kWave) {
                const int      b = b0 + lane;
                const uint64_t v =
                    b < a.NR * kMaxQueues && b % kMaxQueues < a.Q ? load_sys(words + b) : 0;
                if (v > expected)
                    __builtin_trap();
                // The wave's lanes are bits b0 .. b0 + kWave - 1 of the mask: half a mask word
                // on wave32, all of one on wave64.
                const uint64_t m = kWave == 64
                                       ? (uint64_t) __ballot(v == expected)
                                       : (uint64_t) (uint32_t) __ballot(v == expected) << (b0 & 63);
#pragma unroll
                for (int w = 0; w < kMaskWords; w++)
                    seen[w] |= b0 >> 6 == w ? m : 0ull;
            }
            if (missing(need))
                spin_pause();
        }
        zero_arch::acquire_from_engines();
    };
    // gfx950 copies every row once it landed (its loads of engine-written rows skip the L1).
    const bool pipe = kPeerQueues || expands_early(a);
    if (!pipe) {
        Mask all = {};
        for (int x = 1; x < a.NR; x++)
            for (int i = 0; i < a.Q; i++)
                if (arrives(a, (a.me + x) % a.NR, i))
                    set(all, (a.me + x) % a.NR * kMaxQueues + i);
        wait_for(all);
    }
    const int      vec  = a.row / 16;
    const uint64_t base = a.stage_peer[a.me];
    // Token t of source s here: dst[k] the row of entry k if its expert is here, else kNoRow; src
    // the row of the first entry here (where the sender put the token's row in the staging buffer),
    // with its expert ef and position sf; returns the entries here.
    auto entries = [&](int s, uint32_t t, uint32_t (&dst)[kMaxTopk], uint32_t &src, uint32_t &ef,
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
    };
    // The wave copies lane l's token from the staging buffer into all of its entries here.
    auto copy_item = [&](int l, const uint32_t (&dst)[kMaxTopk], uint32_t src) {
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
    };
    if constexpr (kPeerQueues) {
        // gfx950: queue j of the group serving this rank sends source s's tokens [T j / Qg,
        // T (j + 1) / Qg) in order (post), after the routing metadata (dispatch), and FENCEs
        // progress_gen(sgen) | tokens walked into this rank's progress word of (s, queue) as it
        // goes. Item j is token j / (NR - 1) of source me + 1 + j % (NR - 1), so the waves copy the
        // tokens of all sources in about the order they land, each once its queue walked past it.
        const int       ns  = a.NR - 1;
        const uint32_t *prg = progress_of(a);
        const uint32_t  gen = progress_gen(expected);
        uint32_t        tm  = 0;
        for (int x = 1; x < a.NR; x++)
            tm = max(tm, a.ctok[(a.me + x) % a.NR]);
        const uint32_t items = (uint32_t) ns * tm;
        for (uint32_t j0 = 0; j0 < items; j0 += W * kWave) {
            const uint32_t j = j0 + lane * W + gw;
            int            s = -1, pw = 0;
            uint32_t       t = 0, need = 0;
            if (j < items) {
                const int r = (a.me + 1 + (int) (j % ns)) % a.NR;
                t           = j / ns;
                if (t < a.ctok[r]) {
                    const uint32_t T = a.ctok[r];
                    const int      q = queue_of(T, a.Qg, t);
                    s                = r;
                    pw               = r * kMaxQueues + group_to(a, r, a.me) * a.Qg + q;
                    need             = t - (uint32_t) ((uint64_t) T * q / a.Qg) + 1;
                }
            }
            // A dispatch's metadata lands before its queue's first progress word of this use.
            if (!a.replay && s >= 0)
                while ((load_sys(prg + s * kMaxQueues + meta_queue(a, s, a.me)) & kGenMask) != gen)
                    spin_pause();
            zero_arch::acquire_from_engines();
            uint32_t src = 0, ef = 0, sf = 0, dst[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; k++)
                dst[k] = kNoRow;
            const int nh = s >= 0 ? entries(s, t, dst, src, ef, sf) : 0;
            for (uint64_t pending = __ballot(nh != 0); pending;) {
                bool ready = false;
                if ((pending >> lane) & 1) {
                    const uint32_t v = load_sys(prg + pw);
                    ready            = (v & kGenMask) == gen && (v & ~kGenMask) >= need;
                }
                const uint64_t got = __ballot(ready);
                if (!got) {
                    spin_pause();
                    continue;
                }
                zero_arch::acquire_from_engines();
                for (uint64_t r = got; r; r &= r - 1)
                    copy_item(__builtin_ctzll(r), dst, src);
                pending &= ~got;
            }
        }
        return;
    }
    for (uint32_t j0 = 0; j0 < n; j0 += W * kWave) {
        const uint32_t j = j0 + lane * W + gw;
        int            s = -1;
        uint32_t       t = 0;
        for (uint32_t x = 1, c = 0; x < (uint32_t) a.NR; x++) {
            const int      r = (a.me + x) % a.NR;
            const uint32_t m = a.ctok[r];
            if (s < 0 && j < c + m)
                s = r, t = j - c;
            c += m;
        }
        // Source r's metadata comes with the packets of its queue meta_queue(r, me) for this rank.
        if (pipe && !a.replay) {
            Mask need = {};
            for (int x = 1; x < a.NR; x++) {
                const int r = (a.me + x) % a.NR;
                if (__ballot(s == r))
                    set(need, r * kMaxQueues + meta_queue(a, r, a.me));
            }
            wait_for(need);
        }
        uint32_t src  = 0, dst[kMaxTopk];
        int      widx = -1, grp = 0;
#pragma unroll
        for (int k = 0; k < kMaxTopk; k++)
            dst[k] = kNoRow;
        if (s >= 0) {
            uint32_t  ef = 0, sf = 0;
            const int nh = entries(s, t, dst, src, ef, sf);
            // The sender's queue i of the group serving this rank took slice (i + e) % Qg of
            // expert e's rows (post); grp: this rank's place among the receivers of its walk.
            if (nh) {
                const uint32_t c     = a.ccnt[(size_t) s * a.El + ef % a.El];
                const int      slice = queue_of(c, qg(a), sf);
                const int      qi =
                    group_to(a, s, a.me) * qg(a) + (slice - (int) (ef % qg(a)) + qg(a)) % qg(a);
                const int pos  = walk_pos(a, s, qi, a.me);
                const int self = kPeerQueues ? walk_pos(a, s, qi, s) : (a.NR - qi % a.NR) % a.NR;
                widx           = s * kMaxQueues + qi;
                grp            = pos - (self < pos);
            }
        }
        for (int g = 0; g < a.NR - 1; g++) {
            for (uint64_t todo = __ballot(widx >= 0 && grp == g); todo; todo &= todo - 1) {
                const int l = __builtin_ctzll(todo);
                if (pipe) {
                    Mask one = {};
                    set(one, __shfl(widx, l));
                    wait_for(one);
                }
                copy_item(l, dst, src);
            }
        }
    }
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
    if (threadIdx.x >= kThreads)
        return;
    __shared__ uint32_t lens[kMaxExperts], offs[kMaxExperts + 1], cnt[kMaxExperts];
    // Thread s * kMaxQueues + i checks the word of (source s, queue i) last; its first load is in
    // flight meanwhile.
    const uint64_t *word   = arrive_of(a) + threadIdx.x;
    const bool      checks = threadIdx.x < a.NR * kMaxQueues && threadIdx.x % kMaxQueues < a.Q &&
                        (!kPeerQueues || arrives(a, (int) (threadIdx.x / kMaxQueues),
                                                 (int) (threadIdx.x % kMaxQueues)));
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

// Releases: item j writes value[j] into the word of this rank at word[j][g] on every rank g.
constexpr int kMaxRelease = 4;
struct ReleaseArgs {
    int      n, NR;
    uint64_t word[kMaxRelease][kMaxRanks];
    uint64_t value[kMaxRelease];
};
__global__ void release_kernel(ReleaseArgs r) {
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "");
    const int j = threadIdx.x / kMaxRanks, g = threadIdx.x % kMaxRanks;
    if (j < r.n && g < r.NR)
        store_sys((uint64_t *) r.word[j][g], r.value[j]);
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
    return lds + wave_id() * a.K;
}

// Part `part` of token t's combine reduce (one wave): the weighted sum of its rows here, local =
// its entries on this rank's experts (nonzero); part 0 also writes the prob gradients.
__device__ __forceinline__ void combine_reduce_rows(const Args &a, const uint4 *y, int s, int t,
                                                    int part, uint32_t local, const uint2 *tm,
                                                    const uint32_t *base) {
    const int lane = lane_id();
    if (a.gpp && part == 0 && lane < a.K && ((local >> lane) & 1)) {
        const uint32_t m  = tm[lane].x;
        float         *pg = pgrad_of(a, s == a.me ? a.crecv : a.part, s);
        __hip_atomic_store(&pg[(size_t) t * a.K + lane],
                           a.gpp[base[(m >> kPosBits) % a.El] + (m & ((1u << kPosBits) - 1))],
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
            rows[j]       = __builtin_amdgcn_readfirstlane(base[(e.x >> kPosBits) % a.El] +
                                                           (e.x & ((1u << kPosBits) - 1)));
            ws[j]         = !has         ? 0.f
                            : a.weighted ? __uint_as_float(__builtin_amdgcn_readfirstlane(e.y))
                                         : 1.f;
        }
    }
    const int  vec = a.row / 16;
    const auto out = (uint4 *) crow_of(a, s == a.me ? a.crecv : a.part, s, t);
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
        for (int i = 0; i < kReduceChunks; i++)
            zero_arch::store_row16(&out[c[i]], pack8(acc[i]));
    }
}

// Combine reduce, one block: kRedParts waves per token, wave w reduces part w % kRedParts of the
// row of token t0 + w / kRedParts (< T) of source s over this rank's experts; then the block tags
// its tokens for the post blocks. The partial rows for s of combine c - 2 are free once s finished
// that combine: its final waited for the engines that read them. This rank's own rows here were
// read by its own final of c - 2, earlier on the stream. After an overflow no row is added.
__device__ __forceinline__ void combine_reduce(const Args &a, const uint4 *y, int s, int t0,
                                               int T) {
    __shared__ uint32_t base[kMaxExperts];
    __shared__ uint2    meta[kRedTok * kMaxTopk];
    if (s != a.me)
        wait_combine_free(a, s);
    {
        const int    n   = min(kRedTok, T - t0) * a.K;
        const uint2 *src = meta_of(a, s) + (size_t) t0 * a.K;
        for (int j = threadIdx.x; j < n; j += kThreads)
            meta[j] = src[j];
    }
    for (int x = threadIdx.x; x < a.El; x += kThreads)
        base[x] = a.cbase[(size_t) s * a.El + x];
    __syncthreads();
    const int    wave = wave_id(), lane = lane_id();
    const int    t = t0 + wave / kRedParts, part = wave % kRedParts;
    const uint2 *tm    = meta + (wave / kRedParts) * a.K;
    uint32_t     local = 0; // the token's entries on this rank's experts, the same in every lane
    if (t < T && !*a.rovf)
        for (int k = 0; k < a.K; k++) {
            const uint32_t m = tm[k].x;
            local |= m != kNoExpert && (int) (m >> kPosBits) / a.El == a.me ? 1u << k : 0u;
        }
    local = __builtin_amdgcn_readfirstlane(local);
    // The post blocks copy the token once its tag holds c: rows first, then the tag.
    // Rows and prob gradients are device-scope stores (gfx1250) or uncached (gfx950), so their
    // completion orders them before the tag; a release fence would also write back the WGP cache
    // (~14 us per reduce at T2048 on gfx1250).
    if (local)
        combine_reduce_rows(a, y, s, t, part, local, tm, base);
    if (s == a.me)
        return;
    zero_arch::wait_stores();
    __syncthreads();
    if (t < T && part == 0 && lane == 0)
        __hip_atomic_store(a.hits + (size_t) s * a.Tmax + t, (uint32_t) a.cseq << 1 | (local != 0),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
    static_assert(kPostWin % 32 == 0 && kPostWin % kWave == 0 && kPostWin <= kThreads,
                  "a step's tokens are whole 32-bit words and whole waves");
    constexpr int       kWords = kPostWin / 32; // 32-token words of a step
    __shared__ uint32_t words[kThreads / 32], wsum[kWaves];
    __shared__ uint64_t start_dw;
    const int           lane = lane_id(), wave = wave_id();
    const DeviceQueue  &q      = a.dq[i];
    const uint64_t      mask   = q.ring_bytes / 4 - 1;
    const uint32_t      maxrun = (uint32_t) max<uint64_t>(1, kMaxCopyBytes / a.row);
    const uint64_t      pgmax  = kMaxCopyBytes / (a.K * 4); // tokens per prob-gradient copy
    const int           P      = cphases(a);
    const int           G = group_of(a, i), ns = group_sources(a.NR); // group, its sources
    // Tokens [lo, lo + n) of source s are in this queue's slice of phase ph; true if they end it.
    auto slice = [&](int ph, int s, uint32_t &lo, uint32_t &n) {
        uint64_t       N;
        const uint64_t S = cseg(a, P, a.me, G, ph, s, &N), T = a.ctok[s];
        const uint64_t c = ccut(P, T), base = ph ? c : 0, len = ph ? T - c : c;
        const int      k   = cslice(a, ph, i);
        const uint64_t qlo = N * k / qg(a), qhi = N * (k + 1) / qg(a);
        const uint64_t b = max(qlo, S), e = min(qhi, S + len);
        lo = (uint32_t) (base + b - S);
        n  = e > b ? (uint32_t) (e - b) : 0;
        return e >= qhi;
    };
    if (threadIdx.x == 0) {
        // Room for a packet per token; only the runs' packets are written.
        uint64_t dwords = 0;
        for (int x = 0; x < P * ns; x++) {
            uint32_t lo, n;
            slice(x / ns, group_source(a, a.me, G, 1 + x % ns), lo, n);
            dwords +=
                n ? (n + (a.gpp ? (n + pgmax - 1) / pgmax : 0)) * kCopyDwords + kFenceDwords : 0;
        }
        const uint64_t w = q.w;
        while (w + dwords * 4 - load_sys(q.rptr) > q.ring_bytes)
            spin_pause();
        start_dw = w / 4;
    }
    // No gate of its own: every packet follows the tags of its slice's tokens, which reduce wrote
    // after waiting for the source to finish combine c - 2.
    const uint32_t etag = (uint32_t) a.cseq << 1;
    uint64_t       at   = 0; // dwords written after start_dw
    for (int x = 0; x < P * ns; x++) {
        const int  ph = x / ns, s = group_source(a, a.me, G, 1 + x % ns);
        uint32_t   lo, n;
        const bool last = slice(ph, s, lo, n) && ph == P - 1;
        if (n == 0)
            continue;
        const uint32_t *hit  = a.hits + (size_t) s * a.Tmax + lo;
        const uint64_t  from = crow_of(a, a.part, s, lo);
        const uint64_t  to   = crow_of(a, a.crecv_peer[s], a.me, lo);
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
            // Word w of the step holds tokens r0 + 32 w .. + 31: the ballot of a wave32 is one
            // word, of a wave64 two.
            const uint64_t bits = __ballot(h);
            if (lane == 0)
#pragma unroll
                for (int u = 0; u < kWave / 32; u++)
                    words[wave * (kWave / 32) + u] = (uint32_t) (bits >> (32 * u));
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
            // The partial rows are written back (gfx1250) before the engine reads them.
            zero_arch::release_to_engines();
            __syncthreads(); // also: words and wsum are rewritten by the next step
            if (threadIdx.x == 0 && total) {
                const uint64_t w = (start_dw + at) * 4;
                store_sys(q.wptr, w);
                zero_arch::release_to_engines();
                store_sys(q.doorbell, w);
            }
        }
        if (a.gpp) {
            const uint64_t pfrom = (uint64_t) (pgrad_of(a, a.part, s) + (size_t) lo * a.K);
            const uint64_t pto =
                (uint64_t) (pgrad_of(a, a.crecv_peer[s], a.me) + (size_t) lo * a.K);
            for (uint64_t r = 0; r < n; r += pgmax, at += kCopyDwords)
                if (threadIdx.x == 0)
                    put_copy_linear(q.ring, start_dw + at, mask, pfrom + r * a.K * 4,
                                    pto + r * a.K * 4,
                                    (uint32_t) ((n - r < pgmax ? n - r : pgmax) * a.K * 4));
        }
        if (threadIdx.x == 0)
            put_fence(q.ring, start_dw + at, mask, carrive_of(a, s, a.me, ph, i),
                      (uint32_t) a.cseq);
        at += kFenceDwords;
        if (!last) {
            zero_arch::release_to_engines();
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint64_t w = (start_dw + at) * 4;
                store_sys(q.wptr, w);
                zero_arch::release_to_engines();
                store_sys(q.doorbell, w);
            }
        }
    }
    zero_arch::release_to_engines();
    __syncthreads();
    if (threadIdx.x == 0 && at) {
        const uint64_t w = (start_dw + at) * 4;
        store_sys(q.wptr, w);
        zero_arch::release_to_engines();
        store_sys(q.doorbell, w);
        a.dq[i].w = w;
    }
}

// Combine stage 1 kernel. Blocks [0, Q) post (combine_post); the next Q * reduce_chunks reduce the
// queues' slices interleaved, chunk c of queue q (kRedTok tokens of one source) in block
// Q + c * Q + q, so that every queue's first tokens are tagged first; the rest reduce this rank's
// own tokens. The post blocks wait for the reduce blocks, never the other way round.
__host__ __device__ __forceinline__ int reduce_chunks(int NR, int Q, int Tmax) {
    const int ns = group_sources(NR), Qg = Q / num_groups(NR);
    const int len = (int) (((int64_t) ns * ((Tmax + 1) / 2) + Qg - 1) / Qg); // per phase
    return NR > 1 ? 2 * ((len + kRedTok - 1) / kRedTok + ns - 1) : 0;
}
// Reduce block L (after the post blocks): source s, tokens [t0, T); false if it has none.
__device__ __forceinline__ bool reduce_block(const Args &a, int L, int &s, int &t0, int &T) {
    const int nq = a.NR > 1 ? a.Q : 0, kc = reduce_chunks(a.NR, a.Q, a.Tmax);
    if (L >= nq * kc) {
        s = a.me, t0 = (L - nq * kc) * kRedTok, T = (int) a.ctok[a.me];
        return t0 < T;
    }
    const int q = L % a.Q, G = group_of(a, q);
    int       c = L / a.Q;
    const int P = cphases(a);
    for (int h = 0; h < P; h++) {
        uint64_t N, S = 0;
        cseg(a, P, a.me, G, h, -1, &N);
        const int      k   = cslice(a, h, q);
        const uint64_t qlo = N * k / qg(a), qhi = N * (k + 1) / qg(a);
        for (int j = 1; j <= group_sources(a.NR); j++) {
            const int      x  = group_source(a, a.me, G, j);
            const uint64_t Tx = a.ctok[x], cx = ccut(P, Tx), base = h ? cx : 0;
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

// Sums the rows of the N ranks in `ranks` (wave-uniform) into one output row: C chunks x N rows in
// flight per lane (the reads are uncached and latency-bound). Lanes past the end redo the last
// chunk.
template <int N>
__device__ __forceinline__ void final_sum(uint32_t ranks, const u32x4 *in, size_t stride,
                                          uint4 *out, int vec) {
    constexpr int C    = N <= 4 ? 4 : 2;
    const int     lane = lane_id();
    int           rk[N > 0 ? N : 1];
#pragma unroll
    for (int j = 0; j < N; j++) {
        rk[j] = __builtin_ctz(ranks);
        ranks &= ranks - 1;
    }
    for (int c0 = lane; c0 < vec; c0 += C * kWave) {
        u32x4 v[C][N > 0 ? N : 1];
        // The rows land from the engines while other waves of the CU read their neighbors: past
        // the L1.
#pragma unroll
        for (int k = 0; k < C; k++)
#pragma unroll
            for (int j = 0; j < N; j++)
                v[k][j] = zero_arch::EngineRows(in + (size_t) rk[j] * stride,
                                                vec * 16)[min(c0 + k * kWave, vec - 1)];
#pragma unroll
        for (int k = 0; k < C; k++) {
            float acc[8] = {};
#pragma unroll
            for (int j = 0; j < N; j++)
                fma8(acc, 1.f, v[k][j]);
            out[min(c0 + k * kWave, vec - 1)] = pack8(acc);
        }
    }
}
// final_sum for n = popcount(ranks) <= R ranks.
template <int R, int N = 0>
__device__ __forceinline__ void final_rows(int n, uint32_t ranks, const u32x4 *in, size_t stride,
                                           uint4 *out, int vec) {
    if constexpr (N < R) {
        if (n != N)
            return final_rows<R, N + 1>(n, ranks, in, stride, out, vec);
    }
    final_sum<N>(ranks, in, stride, out, vec);
}

// Combine stage 2, one wave per token of this rank; R = a.NR. After an overflow the outputs are
// zero, still once the engines are through: the next writer of these buffers waits only for this.
template <int R>
__device__ __forceinline__ void combine_final_tokens(const Args &a, uint4 *out, int T, int b) {
    __shared__ uint2 meta[kTokPerBlk * kMaxTopk];
    const int        t0 = b * kTokPerBlk;
    if (t0 >= T)
        return;
    const uint2 *tm = block_meta(a, meta, meta_of(a, a.me), t0, T);
    // Thread r waits for the queues of rank r that carry this block's tokens, in their phases.
    if (threadIdx.x < a.NR && threadIdx.x != a.me) {
        const int r = threadIdx.x, tl = min(t0 + kTokPerBlk, T) - 1;
        const int P = cphases(a), hm = (int) ccut(P, a.ctok[a.me]), G = group_to(a, r, a.me);
        for (int h = t0 >= hm; h <= (tl >= hm); h++) {
            uint64_t       N;
            const uint64_t S  = cseg(a, P, r, G, h, a.me, &N);
            const int      lo = h ? max(t0, hm) - hm : t0, hi = h ? tl - hm : min(tl, hm - 1);
            const int      k0 = min(queue_of((uint32_t) N, qg(a), (uint32_t) (S + lo)), qg(a) - 1);
            const int      k1 = min(queue_of((uint32_t) N, qg(a), (uint32_t) (S + hi)), qg(a) - 1);
            for (int k = k0; k <= k1; k++) {
                if (N * k / qg(a) == N * (k + 1) / qg(a))
                    continue; // an empty slice (N < Qg) signals nothing
                const uint32_t *w =
                    (const uint32_t *) carrive_of(a, a.me, r, h, cqueue(a, G, h, k));
                while (
                    (int32_t) (__hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) -
                               (uint32_t) a.cseq) < 0)
                    spin_pause();
            }
        }
    }
    __syncthreads();
    zero_arch::acquire_from_engines();
    const int t = t0 + wave_id(), lane = lane_id();
    if (t >= T)
        return;
    uint32_t ranks = 0;
    if (!*a.rovf)
        for (int k = 0; k < a.K; k++) {
            const uint32_t m = tm[k].x;
            ranks |= m != kNoExpert ? 1u << ((m >> kPosBits) / a.El) : 0u;
        }
    ranks = __builtin_amdgcn_readfirstlane(ranks);
    if (a.gprobs && lane < a.K) {
        const uint32_t m = tm[lane].x;
        a.gprobs[(size_t) t * a.K + lane] =
            m != kNoExpert && ranks
                ? zero_arch::load_engine(pgrad_of(a, a.crecv, (m >> kPosBits) / a.El) +
                                         (size_t) t * a.K + lane)
                : 0.f;
    }
    const int    vec    = a.row / 16;
    const auto   in     = (const u32x4 *) crow_of(a, a.crecv, 0, t);
    const size_t stride = (size_t) a.Tmax * vec;
    if constexpr (zero_arch::kGfx950) {
        // gfx950: only the rows of the token's ranks (about half of them at EP8), through a loop
        // unrolled for their count, so no load sits under a branch.
        return final_rows<R>(__popc(ranks), ranks, in, stride, out + (size_t) t * vec, vec);
    }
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
// The last block to finish tells every rank this one is done with combine c: its buffers c & 1
// may take combine c + 2.
template <int R>
__global__ void __launch_bounds__(kThreads) combine_final_kernel(Args a, uint4 *out, int T) {
    __shared__ bool last;
    if constexpr (kPeerQueues) {
        // gfx950: fewer blocks than token groups (waiting_cus), each taking groups b,
        // b + gridDim.x, ... in order.
        for (int b = blockIdx.x; b < (T + kTokPerBlk - 1) / kTokPerBlk; b += gridDim.x) {
            combine_final_tokens<R>(a, out, T, b);
            __syncthreads(); // the next group rewrites meta
        }
    } else {
        combine_final_tokens<R>(a, out, T, blockIdx.x);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(a.fdone, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last)
        return;
    if (threadIdx.x == 0)
        *a.fdone = 0;
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "");
    if (threadIdx.x < a.NR)
        store_sys((uint64_t *) (a.cctrl_peer[threadIdx.x] + kCombineDone + a.me * kWordStride),
                  a.cseq);
}

} // namespace

class Engine {
public:
    // A routing buffer: its shared block on every rank, its local state, and (host side) the
    // generation and epoch of its latest dispatch.
    struct RoutingBuffer {
        uint64_t ctrl[kMaxRanks] = {};
        uint8_t *local           = nullptr;
        uint64_t gen = 0, epoch = 0;
        int      tokens = 0;
    };
    // A staging buffer: its rows and signals on every rank, and its latest generation.
    struct StagingBuffer {
        uint64_t recv[kMaxRanks] = {}, sig[kMaxRanks] = {};
        uint64_t gen = 0;
    };

    Engine(const Config &c, const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs, uint64_t part,
           const int *kfd_nodes)
        : cfg(c), L(c.num_ranks, c.num_experts, c.max_tokens, c.num_topk),
          LL(c.num_ranks, c.num_experts, c.max_tokens) {
        PRIMUS_TURBO_CHECK(c.num_ranks >= 1 && c.num_ranks <= kMaxRanks, "num_ranks ", c.num_ranks);
        PRIMUS_TURBO_CHECK(c.max_tokens < (1 << kPosBits) && c.row_bytes % 16 == 0 && crecv_ptrs &&
                               cctrl_ptrs && part,
                           "needs max_tokens < 2^22, row_bytes % 16 == 0 and the combine buffers");
        PRIMUS_TURBO_CHECK(c.capacity > 0, "capacity ", c.capacity);
        PRIMUS_TURBO_CHECK(c.num_experts <= kMaxExperts && c.num_experts % c.num_ranks == 0,
                           "num_experts ", c.num_experts);
        PRIMUS_TURBO_CHECK(c.num_topk >= 1 && c.num_topk <= kMaxTopk, "num_topk ", c.num_topk);
        // gfx1250: num_queues queues in one group; gfx950: num_queues per other rank (see serves).
        const int groups = num_groups(c.num_ranks),
                  Q      = kPeerQueues ? c.num_queues * groups : c.num_queues;
        PRIMUS_TURBO_CHECK(c.num_queues >= 1 && Q <= kMaxQueues, "num_queues ", c.num_queues,
                           kPeerQueues ? " per peer" : "", ": at most ", kMaxQueues,
                           " queues per rank");
        PRIMUS_TURBO_CHECK(c.row_bytes > 0 && c.row_bytes <= (1 << 30), "row_bytes ", c.row_bytes);
        int device;
        PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&device));
        PRIMUS_TURBO_CHECK_HIP(
            hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, device));
        // Room for one epoch of one queue: its share of every expert plus the arrival atomics (on
        // gfx950 every row of the receiver it serves, its group's share of them).
        const int      El = c.num_experts / c.num_ranks;
        const uint64_t rows_per_queue =
            kPeerQueues
                ? (uint64_t) c.max_tokens * std::min(c.num_topk, El) / c.num_queues + c.num_experts
                : (uint64_t) c.max_tokens * c.num_topk / c.num_queues + c.num_experts;
        const uint64_t ring_bytes = std::max<uint64_t>(
            4ull << 20, 1ull << (64 - __builtin_clzll(rows_per_queue * kCopyDwords * 8)));
        // The engines of a device share its SDMA queues: they post on one stream, so the write
        // pointer of each queue advances in order.
        if (kPeerQueues) {
            // The queues of group G on the even engine KFD recommends for the link to the rank G
            // serves; engine 0 (PCIe) to a rank on this GPU or with one rank.
            const uint32_t node = kfd_node_of(device);
            PRIMUS_TURBO_CHECK(kfd_nodes && kfd_nodes[c.rank] == (int) node,
                               "gfx950 needs every rank's KFD node (this rank's is ", node, ")");
            std::vector<int> engines;
            for (int G = 0; G < groups; G++) {
                const int peer = (c.rank + 1 + G) % c.num_ranks;
                const int e    = peer == c.rank ? -1 : link_engine(node, kfd_nodes[peer]);
                for (int j = 0; j < c.num_queues; j++)
                    engines.push_back(e < 0 ? 0 : e);
            }
            pool = queue_pool("zero_ep", device, engines, ring_bytes);
        } else {
            pool = queue_pool("zero_ep", device, c.num_queues, ring_bytes);
        }
        a.dq = pool->dq;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.cnt, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.cnt, 0, (2 * c.num_experts + 2) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.listed, 2 * sizeof(uint64_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.listed, 0, 2 * sizeof(uint64_t)));
        a.stored = a.listed + 1;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.overflow, sizeof(int)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.overflow, 0, sizeof(int)));
        a.L = L;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.hits, (size_t) c.num_ranks * c.max_tokens * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.hits, 0, (size_t) c.num_ranks * c.max_tokens * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&a.fdone, sizeof(uint32_t)));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(a.fdone, 0, sizeof(uint32_t)));
        a.crecv = crecv_ptrs[c.rank], a.part = part;
        for (int g = 0; g < c.num_ranks; g++)
            a.crecv_peer[g] = crecv_ptrs[g], a.cctrl_peer[g] = cctrl_ptrs[g];
        a.Q = Q, a.Qg = Q / groups, a.me = c.rank, a.NR = c.num_ranks, a.E = c.num_experts;
        a.El = c.num_experts / c.num_ranks, a.K = c.num_topk, a.Tmax = c.max_tokens;
        a.row = (uint32_t) c.row_bytes, a.cap = c.capacity;
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }

    ~Engine() {
        (void) hipDeviceSynchronize();
        (void) hipFree(a.cnt);
        (void) hipFree(a.listed);
        (void) hipFree(a.overflow);
        (void) hipFree(a.hits);
        (void) hipFree(a.fdone);
        for (uint8_t *p : local_chunks)
            (void) hipFree(p);
    }

    void add_routing(int count, const uint64_t *ctrl_ptrs) {
        PRIMUS_TURBO_CHECK(count > 0, "count ", count);
        uint8_t *local;
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&local, (size_t) count * LL.bytes));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(local, 0, (size_t) count * LL.bytes));
        local_chunks.push_back(local);
        for (int j = 0; j < count; j++) {
            RoutingBuffer r;
            for (int g = 0; g < cfg.num_ranks; g++)
                r.ctrl[g] = ctrl_ptrs[g] + (uint64_t) j * L.bytes;
            r.local = local + (size_t) j * LL.bytes;
            routings.push_back(r);
        }
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }

    void add_staging(int count, const uint64_t *recv_ptrs, const uint64_t *sig_ptrs) {
        PRIMUS_TURBO_CHECK(count > 0, "count ", count);
        for (int j = 0; j < count; j++) {
            StagingBuffer p;
            for (int g = 0; g < cfg.num_ranks; g++) {
                p.recv[g] = recv_ptrs[g] + (uint64_t) j * cfg.capacity * cfg.row_bytes;
                p.sig[g]  = sig_ptrs[g] + (uint64_t) j * kStagingSignal;
            }
            stagings.push_back(p);
        }
    }

    RoutingBuffer &routing(Buffer s) {
        PRIMUS_TURBO_CHECK(s.index >= 0 && s.index < (int) routings.size(), "routing buffer ",
                           s.index, " of ", routings.size());
        return routings[s.index];
    }
    StagingBuffer &staging(Buffer s) {
        PRIMUS_TURBO_CHECK(s.index >= 0 && s.index < (int) stagings.size(), "staging buffer ",
                           s.index, " of ", stagings.size());
        return stagings[s.index];
    }
    // The routing buffer of the dispatch route_epoch, still at generation s.gen.
    RoutingBuffer &routed_by(Buffer s, uint64_t route_epoch) {
        RoutingBuffer &r = routing(s);
        PRIMUS_TURBO_CHECK(r.gen == s.gen && r.epoch == route_epoch, "routing buffer ", s.index,
                           " holds generation ", r.gen, " (epoch ", r.epoch, "), not ", s.gen,
                           " (epoch ", route_epoch, ")");
        return r;
    }

    // Args over routing buffer r and, unless p.index < 0, staging buffer p.
    Args bind(Buffer r, Buffer p) {
        Args                 x  = a;
        const RoutingBuffer &rs = routing(r);
        x.rgen                  = r.gen;
        for (int g = 0; g < cfg.num_ranks; g++)
            x.ctrl_peer[g] = rs.ctrl[g];
        x.idx   = (uint32_t *) (rs.local + LL.idx);
        x.cbase = (uint32_t *) (rs.local + LL.cbase);
        x.ccnt  = (uint32_t *) (rs.local + LL.ccnt);
        x.ctok  = (uint32_t *) (rs.local + LL.ctok);
        x.ready = (uint64_t *) (rs.local + LL.ready);
        x.rovf  = (uint32_t *) (rs.local + LL.rovf);
        if (p.index >= 0) {
            const StagingBuffer &ps = staging(p);
            x.sgen                  = p.gen;
            for (int g = 0; g < cfg.num_ranks; g++)
                x.stage_peer[g] = ps.recv[g], x.ssig_peer[g] = ps.sig[g];
        }
        return x;
    }

    Config                     cfg;
    RoutingLayout              L;
    LocalLayout                LL;
    Args                       a{};
    uint64_t                   routed = 0;
    uint64_t                   posted = 0, finished = 0; // last combine posted and finished
    int                        num_cus = 1;
    std::shared_ptr<QueuePool> pool;
    std::vector<RoutingBuffer> routings;
    std::vector<StagingBuffer> stagings;
    std::vector<uint8_t *>     local_chunks;
};

namespace {

// gfx950: the CUs the kernels that wait for rows (wait's expand, combine_final) may hold. The rows
// land at link speed (one engine per peer, ~60 GB/s each), for most of an operation, and half the
// CUs copy them out as fast as all of them (MI355X, EP8 T=8192: the four operations take the same
// time with 128 and 256 CUs, and 40% less CU time; 64 CUs are 7% slower).
int waiting_cus(const Engine *engine) {
    return std::max(1, engine->num_cus / 2);
}

void launch_local_copy(const Engine *engine, const Args &a, uint64_t max_rows, hipStream_t stream) {
    const uint64_t grid =
        std::min<uint64_t>(engine->num_cus * 5 / 8, (max_rows + kWaitWaves - 1) / kWaitWaves);
    local_copy_kernel<<<std::max<uint64_t>(1, grid), kWaitThreads, 0, stream>>>(a);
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

size_t routing_buffer_bytes(int num_ranks, int num_experts, int max_tokens, int num_topk) {
    return RoutingLayout(num_ranks, num_experts, max_tokens, num_topk).bytes;
}

size_t staging_signal_bytes() {
    return kStagingSignal;
}

size_t combine_ctrl_bytes() {
    return kCombineCtrl;
}

Engine *create(const Config &config, const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs,
               uint64_t part, const int *kfd_nodes) {
    return new Engine(config, crecv_ptrs, cctrl_ptrs, part, kfd_nodes);
}

int kfd_node(int device) {
    return (int) kfd_node_of(device);
}

const char *arch() {
    return zero_arch::kArchName;
}

void destroy(Engine *engine) {
    delete engine;
}

void add_routing_buffers(Engine *engine, int count, const uint64_t *ctrl_ptrs) {
    engine->add_routing(count, ctrl_ptrs);
}

void add_staging_buffers(Engine *engine, int count, const uint64_t *recv_ptrs,
                         const uint64_t *signal_ptrs) {
    engine->add_staging(count, recv_ptrs, signal_ptrs);
}

void reset_staging_buffers(Engine *engine, int64_t capacity) {
    PRIMUS_TURBO_CHECK(capacity > 0, "capacity ", capacity);
    PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    engine->stagings.clear();
    engine->cfg.capacity = engine->a.cap = capacity;
}

int num_routing_buffers(const Engine *engine) {
    return (int) engine->routings.size();
}

int num_staging_buffers(const Engine *engine) {
    return (int) engine->stagings.size();
}

void dispatch(Engine *engine, Buffer routing, Buffer staging, const int64_t *topk_idx,
              const float *probs, const void *x, int num_tokens, uint64_t epoch,
              hipStream_t stream) {
    PRIMUS_TURBO_CHECK(num_tokens >= 0 && num_tokens <= engine->cfg.max_tokens, "num_tokens ",
                       num_tokens, " > max_tokens ", engine->cfg.max_tokens);
    PRIMUS_TURBO_CHECK(epoch >= 1 && epoch < (1ull << 32), "epoch ", epoch);
    PRIMUS_TURBO_CHECK(probs || num_tokens == 0, "a dispatch needs the probs");
    Engine::RoutingBuffer &rs = engine->routing(routing);
    Engine::StagingBuffer &ps = engine->staging(staging);
    PRIMUS_TURBO_CHECK(routing.gen == rs.gen + 1 && staging.gen == ps.gen + 1 && epoch > rs.epoch,
                       "a dispatch takes the next generation of each buffer");
    rs.gen = routing.gen, rs.epoch = epoch, rs.tokens = num_tokens;
    ps.gen  = staging.gen;
    Args a  = engine->bind(routing, staging);
    a.topk  = topk_idx;
    a.probs = probs;
    a.src   = (uint64_t) x;
    a.T     = num_tokens;
    a.epoch = a.rtag = epoch;
    const int nb     = std::max(1, (num_tokens + kThreads - 1) / kThreads);
    a.routed         = engine->routed += nb;
    dispatch_kernel<<<std::max(nb, a.Q), kThreads, 0, stream>>>(a, nb);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void replay(Engine *engine, Buffer routing, Buffer staging, const void *x, int num_tokens,
            uint64_t epoch, uint64_t route_epoch, hipStream_t stream) {
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    Engine::StagingBuffer       &ps = engine->staging(staging);
    PRIMUS_TURBO_CHECK(num_tokens == rs.tokens, "a replay of ", route_epoch, " moves ", rs.tokens,
                       " rows, got ", num_tokens);
    PRIMUS_TURBO_CHECK(epoch > route_epoch && epoch < (1ull << 32), "epoch ", epoch);
    PRIMUS_TURBO_CHECK(staging.gen == ps.gen + 1,
                       "a replay takes the next generation of its staging buffer");
    ps.gen   = staging.gen;
    Args a   = engine->bind(routing, staging);
    a.src    = (uint64_t) x;
    a.T      = num_tokens;
    a.epoch  = epoch;
    a.rtag   = route_epoch;
    a.replay = 1;
    replay_kernel<<<a.Q, kThreads, 0, stream>>>(a);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void wait(Engine *engine, Buffer routing, Buffer staging, uint64_t epoch, uint64_t route_epoch,
          int64_t *group_lens, int64_t *group_offs, void *out, const void *x, hipStream_t stream) {
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(engine->staging(staging).gen == staging.gen, "staging buffer ",
                       staging.index, " moved on from generation ", staging.gen);
    PRIMUS_TURBO_CHECK(epoch >= route_epoch, "epoch ", epoch, " of ", route_epoch);
    Args a   = engine->bind(routing, staging);
    a.epoch  = epoch;
    a.rtag   = route_epoch;
    a.replay = epoch != route_epoch;
    a.src    = (uint64_t) x;
    a.out    = (uint64_t) out;
    PRIMUS_TURBO_CHECK((x || rs.tokens == 0) && a.src % 16 == 0 && a.out % 16 == 0,
                       "wait needs x and out, 16-byte aligned");
    launch_local_copy(engine, a, (uint64_t) rs.tokens * a.K, stream);
    // The expand blocks stay resident while rows land: on 5/8 of the CUs (gfx950: waiting_cus).
    const int64_t items = (int64_t) (a.NR - 1) * a.Tmax;
    const int64_t cus   = kPeerQueues ? waiting_cus(engine) : engine->num_cus * 5 / 8;
    const int     nx =
        a.NR > 1 ? (int) std::min<int64_t>(cus, (items + kWaitWaves - 1) / kWaitWaves) : 0;
    wait_kernel<<<1 + nx, kWaitThreads, 0, stream>>>(a, staging.gen, group_lens, group_offs);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void counts(Engine *engine, Buffer routing, uint64_t route_epoch, int64_t *group_lens,
            int64_t *group_offs, hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    Args a = engine->bind(routing, {-1, 0});
    a.rtag = route_epoch;
    counts_kernel<<<1, kThreads, 0, stream>>>(a, group_lens, group_offs);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void permuted_probs(Engine *engine, Buffer routing, uint64_t route_epoch, float *out,
                    hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    Args a  = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    const dim3 grid((a.Tmax * a.K + kThreads - 1) / kThreads, a.NR);
    permuted_probs_kernel<<<grid, kThreads, 0, stream>>>(a, out);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void combine_post(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq, const void *y,
                  bool weighted, const float *grad_permuted_probs, hipStream_t stream) {
    engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(seq == engine->posted + 1 && engine->finished == engine->posted &&
                           seq < (1ull << 31),
                       "combine ", seq, " out of order (last posted ", engine->posted,
                       ", finished ", engine->finished, ")");
    engine->posted = seq;
    Args a         = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.cseq           = seq;
    a.weighted       = weighted;
    a.gpp            = grad_permuted_probs;
    const int nq     = a.NR > 1 ? a.Q : 0;
    const int nb = nq * (1 + reduce_chunks(a.NR, a.Q, a.Tmax)) + (a.Tmax + kRedTok - 1) / kRedTok;
    combine_kernel<<<nb, kThreads, 0, stream>>>(a, (const uint4 *) y);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

void combine_final(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                   int num_tokens, void *out, float *grad_probs, hipStream_t stream) {
    const Engine::RoutingBuffer &rs = engine->routed_by(routing, route_epoch);
    PRIMUS_TURBO_CHECK(num_tokens == rs.tokens, "combine of ", route_epoch, " returns ", rs.tokens,
                       " tokens, got room for ", num_tokens);
    PRIMUS_TURBO_CHECK(seq == engine->posted && engine->finished + 1 == seq, "combine_final ", seq,
                       " without its combine_post (last posted ", engine->posted, ")");
    engine->finished = seq;
    Args a           = engine->bind(routing, {-1, 0});
    a.epoch = a.rtag = route_epoch;
    a.cseq           = seq;
    a.gprobs         = grad_probs;
    int nb           = std::max(1, (num_tokens + kTokPerBlk - 1) / kTokPerBlk);
    if (kPeerQueues)
        nb = std::min(nb, waiting_cus(engine));
    launch_combine_final(a, nb, (uint4 *) out, num_tokens, stream);
}

void combine(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq, const void *y,
             int num_tokens, void *out, bool weighted, const float *grad_permuted_probs,
             float *grad_probs, hipStream_t stream) {
    combine_post(engine, routing, route_epoch, seq, y, weighted, grad_permuted_probs, stream);
    combine_final(engine, routing, route_epoch, seq, num_tokens, out, grad_probs, stream);
}

void release(Engine *engine, const Buffer *routing, int num_routing, const Buffer *staging,
             int num_staging, hipStream_t stream) {
    const Config &c = engine->cfg;
    ReleaseArgs   r{};
    r.NR       = c.num_ranks;
    auto flush = [&]() {
        if (r.n == 0)
            return;
        release_kernel<<<1, kMaxRelease * kMaxRanks, 0, stream>>>(r);
        PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
        r.n = 0;
    };
    auto add = [&](const uint64_t *words, uint64_t offset, uint64_t gen) {
        if (r.n == kMaxRelease)
            flush();
        for (int g = 0; g < c.num_ranks; g++)
            r.word[r.n][g] = words[g] + offset + (uint64_t) c.rank * kWordStride;
        r.value[r.n++] = gen;
    };
    for (int j = 0; j < num_routing; j++) {
        const Engine::RoutingBuffer &rs = engine->routing(routing[j]);
        PRIMUS_TURBO_CHECK(rs.gen == routing[j].gen, "release of routing buffer ", routing[j].index,
                           " generation ", routing[j].gen, ", which holds ", rs.gen);
        add(rs.ctrl, engine->L.rcons, rs.gen);
    }
    for (int j = 0; j < num_staging; j++) {
        const Engine::StagingBuffer &ps = engine->staging(staging[j]);
        PRIMUS_TURBO_CHECK(ps.gen == staging[j].gen, "release of staging buffer ", staging[j].index,
                           " generation ", staging[j].gen, ", which holds ", ps.gen);
        add(ps.sig, kStagingCons, ps.gen);
    }
    flush();
}

int *overflow_flag(Engine *engine) {
    return engine->a.overflow;
}

} // namespace primus_turbo::zero_ep
