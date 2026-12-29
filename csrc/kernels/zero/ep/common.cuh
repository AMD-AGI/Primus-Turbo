/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// What the ZeroEP kernels and launches share (included by ep/zero_ep.cu and the ep/*.cuh): the
// constants, the buffer layouts and Args, the control-word protocol (system-scope accesses, epoch
// tags, the release generations) and the block scan. The architecture's tuning
// (ep/<arch>/tuning.cuh) and queue model (ep/<arch>/queues.cuh) come in here.
#pragma once

#include "primus_turbo/zero_ep.h"

#include "kernels/zero/common/arch/arch.cuh"
#include "kernels/zero/common/sdma/registry.cuh"
#include "kernels/zero/common/sdma/ring.cuh"
#include "kernels/zero/common/sdma/sdma_queue.cuh"
#include "kernels/zero/common/sync/sys_sync.cuh"

namespace primus_turbo::zero_ep {

using namespace primus_turbo::sdma;
using zero_arch::lane_id;
using zero_arch::wave_id;

namespace {

// The V2 translation unit instantiates the same kernels with one fixed slot per
// (source rank, token), one combine generation and a rank-ordered queue array.
// All symbols dependent on this layout have internal linkage.
#ifdef PRIMUS_TURBO_DEEP_EP_V2_LAYOUT
constexpr bool kV2Layout = true;
#else
constexpr bool kV2Layout = false;
#endif
#ifdef PRIMUS_TURBO_V2_TUNING
// One fixed-slot queue per peer on the benchmark path.
constexpr uint32_t kProgressFences = PROGRESS, kProgressTail = 3;
constexpr int      kTdmTile = V2_TILE;
#endif
constexpr int kThreads = 256;
#ifdef PRIMUS_TURBO_V2_TUNING
constexpr int kMaxTopk = V2_TOPK;
#else
constexpr int kMaxTopk = 16;
#endif
constexpr int      kPerThread    = (kMaxExperts + kThreads - 1) / kThreads;
constexpr uint64_t kWordStride   = 64;
constexpr int      kWave         = zero_arch::kWave;
constexpr int      kTokPerBlk    = kThreads / kWave;
constexpr uint32_t kPosBits      = 22;
constexpr uint32_t kNoExpert     = ~0u;
constexpr uint32_t kRepeat       = 1u << 31; // idx: not the token's first entry on that rank
constexpr uint64_t kMaxCopyBytes = 4ull << 20;
constexpr int      kWaves        = kThreads / kWave;

// For arrays of loaded rows: an array of HIP's uint4 (a struct with a union) stays in scratch.
using u32x4 = zero_arch::u32x4;

} // namespace
} // namespace primus_turbo::zero_ep

// Every tuning knob of the architecture: kWaitThreads, the CU shares of the launches, kCopyUnroll,
// kReduceChunks, kReduceRows, kRedTok, kPostWin, kPhaseTok, the combine_final variant.
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
#include "kernels/zero/ep/gfx1250/tuning.cuh"
#else
#include "kernels/zero/ep/gfx950/tuning.cuh"
#endif

namespace primus_turbo::zero_ep {
namespace {

// wait_kernel's and local_copy_kernel's waves per block; wait's block 0 uses the first kThreads.
constexpr int kWaitWaves = kWaitThreads / kWave;
static_assert(kWaitThreads >= kThreads && kWaitThreads % kWave == 0 && kWaitThreads <= 1024,
              "kWaitThreads: whole waves, at least kThreads (wait's block 0), at most 1024");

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
// uint32: generation << 24 | tokens the (source, queue) has walked in this use
// (ep/gfx950/queues.cuh).
constexpr uint64_t kStagingCons     = (uint64_t) kMaxRanks * kMaxQueues * 8;
constexpr uint64_t kStagingProgress = kStagingCons + kMaxRanks * kWordStride;
constexpr uint64_t kStagingSignal   = (kStagingCons + kMaxRanks * kWordStride + 4095) / 4096 * 4096;
static_assert(kStagingProgress + kMaxRanks * kMaxQueues * 4 <= kStagingSignal, "progress words");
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
#ifdef PRIMUS_TURBO_V2_TUNING
    uint64_t *tdm_done;
#endif
    DeviceQueue   *dq;
    int            Q, me, NR, E, El, K, T, Tmax;
    uint32_t       row;
    int            Qg; // queues per group (ep/<arch>/queues.cuh), in the padding before epoch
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
    uint64_t     *rows_host; // host-coherent: epoch << 32 | rows the dispatch delivers to this rank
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
    return (float *) (buf + (kV2Layout ? 1ull : 2ull) * a.NR * a.Tmax * a.row) +
           ((kV2Layout ? 0ull : (a.cseq & 1)) * a.NR + s) * a.Tmax * a.K;
}
// Row t of source / destination s in buffers cseq & 1 of a combine receive or partial buffer.
__device__ __forceinline__ uint64_t crow_of(const Args &a, uint64_t buf, int s, uint64_t t) {
    return buf + (((kV2Layout ? 0ull : (a.cseq & 1)) * a.NR + s) * a.Tmax + t) * a.row;
}

} // namespace
} // namespace primus_turbo::zero_ep

// The queue model of the architecture: which queues serve which ranks (num_groups, qg, group_of,
// qloc, group_sources, group_source, group_to, serves, meta_queue) and the host side that creates
// them (queue_rows, make_queues).
#if defined(PRIMUS_TURBO_ZERO_GFX1250) && !defined(PRIMUS_TURBO_V2_TUNING)
#include "kernels/zero/ep/gfx1250/queues.cuh"
#else
#include "kernels/zero/ep/gfx950/queues.cuh"
#endif

namespace primus_turbo::zero_ep {
namespace {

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
// The slice k of T items cut into Q slices [T k / Q, T (k + 1) / Q) that holds item t.
__device__ __forceinline__ int queue_of(uint32_t T, int Q, uint32_t t) {
    return (int) ((((uint64_t) t + 1) * Q - 1) / T);
}
// Address of (source me, queue i)'s arrival counter in rank g's signals of the staging buffer.
__device__ __forceinline__ uint64_t arrive_peer(const Args &a, int g, int i) {
    return a.ssig_peer[g] + ((uint64_t) a.me * kMaxQueues + i) * 8;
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
    // The experiment reuses a single return region, including on the compact path.
#ifdef PRIMUS_TURBO_V2_TUNING
    constexpr int depth = 1;
#else
    constexpr int depth = 2;
#endif
    if (a.cseq > depth && threadIdx.x == 0)
        while (load_sys((const uint64_t *) (a.cctrl_peer[a.me] + kCombineDone + s * kWordStride)) <
               a.cseq - depth)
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

} // namespace
} // namespace primus_turbo::zero_ep
