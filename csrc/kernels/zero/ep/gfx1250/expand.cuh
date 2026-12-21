/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// How the wait finds the rows from the other ranks on gfx1250 (MI455X): item j of the other
// sources' tokens goes to lane j / W % kWave of wave j % W, the sources' tokens one source after
// the other (from me + 1 on); the lanes find their tokens' entries here and the queue that carried
// each row, and the wave copies the rows in the order a queue reaches this rank among its
// receivers, each once its (source, queue) arrival word holds this use of the staging buffer. Rows
// that may share a cache line (!expands_early) are copied once every word does. Included by
// ep/wait.cuh.
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by ep/wait.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

// expand_rows(a, expected, W, gw): wave gw of the W waves of wait_kernel's blocks after the first
// copies its share of the other sources' tokens out of the staging buffer, each once it landed
// (expected: the staging buffer's generation).
__device__ __forceinline__ void expand_rows(const Args &a, uint64_t expected, uint32_t W,
                                            uint32_t gw) {
    static_assert(kWave == 32, "the masks are built from 32-lane ballots");
    // Masks over the (source, queue) words, bit s * kMaxQueues + i.
    constexpr int kMaskWords = kMaxRanks * kMaxQueues / 64;
    using Mask               = uint64_t[kMaskWords];
    const int lane           = lane_id();
    uint32_t  n              = 0;
    for (int x = 1; x < a.NR; x++)
        n += a.ctok[(a.me + x) % a.NR];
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
                // The wave's lanes are bits b0 .. b0 + 31 of the mask: half a mask word.
                const uint64_t m = (uint64_t) (uint32_t) __ballot(v == expected) << (b0 & 63);
#pragma unroll
                for (int w = 0; w < kMaskWords; w++)
                    seen[w] |= b0 >> 6 == w ? m : 0ull;
            }
            if (missing(need))
                spin_pause();
        }
        zero_arch::acquire_from_engines();
    };
    const bool pipe = expands_early(a);
    if (!pipe) {
        Mask all = {};
        for (int x = 1; x < a.NR; x++)
            for (int i = 0; i < a.Q; i++)
                if (arrives(a, (a.me + x) % a.NR, i))
                    set(all, (a.me + x) % a.NR * kMaxQueues + i);
        wait_for(all);
    }
    const uint64_t base = a.stage_peer[a.me];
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
            const int nh = token_entries(a, s, t, dst, src, ef, sf);
            // The sender's queue i of the group serving this rank took slice (i + e) % Qg of
            // expert e's rows (post); grp: this rank's place among the receivers of its walk.
            if (nh) {
                const uint32_t c     = a.ccnt[(size_t) s * a.El + ef % a.El];
                const int      slice = queue_of(c, qg(a), sf);
                const int      qi =
                    group_to(a, s, a.me) * qg(a) + (slice - (int) (ef % qg(a)) + qg(a)) % qg(a);
                const int pos  = walk_pos(a, s, qi, a.me);
                const int self = (a.NR - qi % a.NR) % a.NR;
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
                copy_token(a, l, dst, src, base);
            }
        }
    }
}

} // namespace
} // namespace primus_turbo::zero_ep
