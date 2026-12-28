/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// How the wait finds the rows from the other ranks on gfx950 (MI355X): every row is copied once
// it landed, read past the CU's L1 (common/arch/gfx950/arch.cuh), as the progress words of the
// queues that carry them say (ep/gfx950/post.cuh). Included by ep/wait.cuh.
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX950) && !defined(PRIMUS_TURBO_V2_TUNING)
#error "included by ep/wait.cuh, for gfx950 or the fixed-slot V2 benchmark"
#endif

namespace primus_turbo::zero_ep {
namespace {

// expand_rows(a, expected, W, gw): wave gw of the W waves of wait_kernel's blocks after the first
// copies its share of the other sources' tokens out of the staging buffer, each once it landed
// (expected: the staging buffer's generation).
// Queue j of the group serving this rank sends source s's tokens [T j / Qg,
// T (j + 1) / Qg) in order (post), after the routing metadata (dispatch), and FENCEs
// progress_gen(sgen) | tokens walked into this rank's progress word of (s, queue) as it
// goes. Item j is token j / (NR - 1) of source me + 1 + j % (NR - 1), so the waves copy the
// tokens of all sources in about the order they land, each once its queue walked past it.
__device__ __forceinline__ void expand_rows(const Args &a, uint64_t expected, uint32_t W,
                                            uint32_t gw) {
    const int       lane = lane_id();
    const uint64_t  base = a.stage_peer[a.me];
    const int       ns   = a.NR - 1;
    const uint32_t *prg  = progress_of(a);
    const uint32_t  gen  = progress_gen(expected);
    uint32_t        tm   = 0;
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
        const int nh = s >= 0 ? token_entries(a, s, t, dst, src, ef, sf) : 0;
        if (kV2Layout && nh)
            src = (uint32_t) s * a.Tmax + t;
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
                copy_token(a, __builtin_ctzll(r), dst, src, base);
            pending &= ~got;
        }
    }
}

} // namespace
} // namespace primus_turbo::zero_ep
