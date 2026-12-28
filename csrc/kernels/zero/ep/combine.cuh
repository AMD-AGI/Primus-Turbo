/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Combine (included by ep/zero_ep.cu; the protocol is described there): the reduce blocks add the
// prob-weighted expert outputs of each source's tokens into partial rows, the post blocks (one per
// queue) send them back as reduce tags them, and combine_final adds the partial rows of the ranks
// each token went to. The queues' share of the tokens follows the queue model
// (ep/<arch>/queues.cuh); everything here is shared.
#pragma once

#include "kernels/zero/ep/common.cuh"

namespace primus_turbo::zero_ep {
namespace {

constexpr int kRedParts = kWaves / kRedTok; // waves per token in a reduce block
static_assert(kWaves % kRedTok == 0, "kRedTok: a whole number of waves per token");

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

// combine_final's tokens per block: one per wave.
constexpr int kFinalTok = kFinalThreads / kWave;
static_assert(kFinalThreads % kWave == 0 && kFinalThreads >= kMaxRanks && kFinalThreads <= 1024,
              "kFinalThreads: whole waves, at most 1024");

// Copies the metadata of tokens [t0, t0 + kFinalTok) of a source into LDS (combine_final).
__device__ __forceinline__ const uint2 *block_meta(const Args &a, uint2 *lds, const uint2 *src,
                                                   int t0, int T) {
    const int n = min(kFinalTok, T - t0) * a.K;
    src += (size_t) t0 * a.K;
    for (int j = threadIdx.x; j < n; j += kFinalThreads)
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
        for (int i = 0; i < kReduceChunks; i++) {
            auto v = pack8(acc[i]);
#if defined(PRIMUS_TURBO_V2_TUNING) && DIRECT_LDS
            if (s != a.me)
                reinterpret_cast<uint4 *>(tdm_lds + (wave_id() / kRedParts) * a.row)[c[i]] = v;
            else
#endif
                zero_arch::store_row16(&out[c[i]], v);
        }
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
#if defined(PRIMUS_TURBO_V2_TUNING) && DIRECT_LDS
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#endif
    __syncthreads();
#if defined(PRIMUS_TURBO_V2_TUNING) && RETURN_TDM
    if (local && part == 0) {
        const uint32_t buf = tdm_buffer(wave / kRedParts, a.row);
#if !DIRECT_LDS
        tdm_load(buf, crow_of(a, a.part, s, t), a.row);
        wait_tensor();
#endif
        tdm_store(buf, crow_of(a, a.crecv_peer[s], a.me, t), a.row);
        wait_tensor();
    }
    __syncthreads();
#if SIGNAL_AFTER
    return;
#endif
#endif
    if (t < T && part == 0 && lane == 0)
        __hip_atomic_store(a.hits + (size_t) s * a.Tmax + t, (uint32_t) a.cseq << 1 | (local != 0),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
    DeviceQueue        &q      = a.dq[i];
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
        start_dw = reserve(q, dwords * 4);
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
#if defined(PRIMUS_TURBO_V2_TUNING) && RETURN_TDM
                h = 0; // Payload already transferred. Publish progress only.
#else
                h = v & 1;
#endif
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
            // The partial rows are written back (gfx1250) before the engine reads them. The
            // barrier also orders words and wsum before the next step rewrites them.
#if defined(PRIMUS_TURBO_V2_TUNING) && SKIP_EMPTY_RELEASE
            static_assert(RETURN_TDM);
            __syncthreads();
#else
            commit(q, start_dw + at, total != 0);
#endif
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
        if (!last)
            commit(q, start_dw + at);
    }
    commit(q, start_dw + at, at != 0, true);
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
    if ((int) blockIdx.x < nq) {
#if !defined(PRIMUS_TURBO_V2_TUNING) || !SIGNAL_AFTER
        combine_post(a, blockIdx.x);
#endif
        return;
    }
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
    __shared__ uint2 meta[kFinalTok * kMaxTopk];
    const int        t0 = b * kFinalTok;
    if (t0 >= T)
        return;
    const uint2 *tm = block_meta(a, meta, meta_of(a, a.me), t0, T);
    // Thread r waits for the queues of rank r that carry this block's tokens, in their phases.
    if (threadIdx.x < a.NR && threadIdx.x != a.me) {
        const int r = threadIdx.x, tl = min(t0 + kFinalTok, T) - 1;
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
    if constexpr (kFinalTokenRanks) {
        // Only the rows of the token's ranks, through a loop unrolled for their count, so no load
        // sits under a branch.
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
                v[k][r] = zero_arch::EngineRows(in + r * stride, vec * 16)[c];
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
__global__ void __launch_bounds__(kFinalThreads) combine_final_kernel(Args a, uint4 *out, int T) {
    __shared__ bool last;
    if constexpr (kFinalLoops) {
        // At most final_cus blocks (tuning), each taking token groups b, b + gridDim.x, ... in
        // order.
        for (int b = blockIdx.x; b < (T + kFinalTok - 1) / kFinalTok; b += gridDim.x) {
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
} // namespace primus_turbo::zero_ep
