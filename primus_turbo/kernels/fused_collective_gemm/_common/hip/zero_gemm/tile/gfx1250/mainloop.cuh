/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2024 HazyResearch
 *
 * Adapted from HipKittens (https://github.com/HazyResearch/HipKittens).
 * Modified by the Primus-Turbo team. HipKittens' MIT license is in the LICENSE of this component.
 **************************************************************************************************/

// The K loop of the Zero* GEMM tile: HipKittens rung 12 (12_gemm_two_waves) without its cluster,
// on a tile's own A and B base addresses.
//
//   - wave 0 moves one 256 x 128 block of kernel A (our B) per K block into LDS with the Tensor
//   Data
//     Mover, wave 1 one of kernel B (our A); two stages, the next block's transfer under this one;
//   - a block is four 32-wide sub-steps over two register slots: sub-step s multiplies slot s & 1
//     while the other slot loads sub-step s + 1, the reads interleaved with the WMMAs in groups;
//   - the first kPreBar WMMAs of the last sub-step go out before the stage flip (a split barrier),
//     the other ones after it, beside the next block's first reads.
#pragma once

#include "tile/gfx1250/tile_config.cuh"

namespace primus_turbo::zero_gemm::gemm_tile {

template <class Cfg> struct Mainloop {
    using Deep  = typename Cfg::Deep;
    using ARegs = typename Cfg::ARegs;
    using BRegs = typename Cfg::BRegs;
    using Acc   = typename Cfg::Acc;

    static constexpr int kStages = Cfg::kStages;
    static constexpr int kKStep  = Cfg::kKStep;
    static constexpr int kTileK  = Cfg::kTileK;

    static constexpr int kAFrags   = Acc::height;               // 4
    static constexpr int kBFrags   = Acc::width;                // 8
    static constexpr int kDsStep   = 2 * kAFrags + 2 * kBFrags; // ds_load_b128 per sub-step
    static constexpr int kWmmaStep = kAFrags * kBFrags;         // WMMAs per sub-step
    // Interleave group: kPinWmma WMMAs and kPinDs reads, kPinRep times per sub-step. Upstream's
    // tuning at two waves per SIMD.
    static constexpr int kPinWmma = 8;
    static constexpr int kPinRep  = kWmmaStep / kPinWmma;
    static constexpr int kPinDs   = kDsStep / kPinRep;
    // WMMAs of the last sub-step issued before the stage flip (upstream's tuning).
    static constexpr int kPreBar = 12;

    static_assert(Cfg::kSubSteps == 4, "the slot sequence below is written for four sub-steps");
    static_assert(kWmmaStep % kPinWmma == 0 && kDsStep % kPinRep == 0 &&
                      (kWmmaStep - kPreBar) % kPinRep == 0,
                  "both halves of the last sub-step must divide into interleave groups");
    static_assert(kBFrags >= kAFrags, "the WMMA order holds a kernel A fragment along a row");

    struct Slot {
        ARegs a;
        BRegs b;
    };

    // Stage i of kernel A and of kernel B: A0, B0, A1, B1 from LDS address 0, as upstream.
    __device__ __forceinline__ static Deep &deep_a(char *lds, int stage) {
        return *reinterpret_cast<Deep *>(lds + 2 * stage * sizeof(Deep));
    }
    __device__ __forceinline__ static Deep &deep_b(char *lds, int stage) {
        return *reinterpret_cast<Deep *>(lds + (2 * stage + 1) * sizeof(Deep));
    }

    // Asks the scheduler for nd reads, then nw WMMAs, kPinRep times. Kept in a function: written
    // out inline four times the kernel spills (upstream).
    template <int NW = kPinWmma, int ND = kPinDs> __device__ __forceinline__ static void pin() {
#pragma unroll
        for (int i = 0; i < kPinRep; i++) {
            __builtin_amdgcn_sched_group_barrier(0x100, ND, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, NW, 0);
        }
    }

    // WMMAs [FROM, TO) of a sub-step in kittens::mma_ABt's order: kernel A fragment i held along a
    // row, rows alternating direction, the A operand marked reused within a row.
    template <int FROM, int TO>
    __device__ __forceinline__ static void mma_part(Acc &acc, const Slot &s) {
        if constexpr (FROM < TO) {
            constexpr int  i     = FROM / kBFrags;
            constexpr int  t     = FROM % kBFrags;
            constexpr int  j     = (i & 1) ? kBFrags - 1 - t : t;
            constexpr bool reuse = t > 0;
            kittens::mma_ABt_base<reuse, false>(acc.tiles[i][j], s.a.tiles[i][0], s.b.tiles[j][0],
                                                acc.tiles[i][j]);
            mma_part<FROM + 1, TO>(acc, s);
        }
    }

    // acc = (A[0 .. 256) @ B[0 .. 256)^T)^T over K, this wave's part. Every wave calls it; `lds`
    // holds Cfg::kLdsBytes. AOp / BOp: Operand or a walk of their own (operand.cuh).
    template <class AOp, class BOp>
    __device__ static void run(char *lds, const AOp &a, const BOp &b, int K, Acc &acc) {
        kittens::sched::lock_simd();
        kittens::zero(acc);

        const int wid      = kittens::warpid();
        const int off_a    = wid / 2 * Cfg::kWarpN * kTileK; // kernel A rows: our n
        const int off_b    = wid % 2 * Cfg::kWarpM * kTileK; // kernel B rows: our m
        const int k_blocks = (K + kTileK - 1) / kTileK;

        auto fill = [&](int stage, int kb, uint32_t count) {
            const int k = kb * kTileK;
            if (wid == 0)
                hk::tdm_load(deep_a(lds, stage), b.at(k), b.rows, b.cols(k, K), b.ld, count);
            if (wid == 1) {
                if (count)
                    a.wait(k);
                hk::tdm_load(deep_b(lds, stage), a.at(k), a.rows, a.cols(k, K), a.ld, count);
            }
        };

        fill(0, 0, 1);
        kittens::sync::wait_tdm<0>();
        kittens::sched::compiler_fence();
        kittens::sync::sync();
        kittens::sched::compiler_fence();

        Slot slot0, slot1;
        kittens::load(slot0.a, deep_a(lds, 0), off_a);
        kittens::load(slot0.b, deep_b(lds, 0), off_b);

        for (int kb = 0; kb < k_blocks; ++kb) {
            const int  cur  = kb % kStages;
            const int  nxt  = (kb + 1) % kStages;
            const bool more = kb + 1 < k_blocks;
            // the tail transfer is a NULL one on block 0's address, not one past the end
            fill(nxt, more ? kb + 1 : 0, more ? 1u : 0u);
            kittens::sched::compiler_fence();

            // K+0: slot0, prefetch K+32 into slot1
            kittens::load(slot1.a, deep_a(lds, cur), off_a + 1 * kKStep);
            kittens::load(slot1.b, deep_b(lds, cur), off_b + 1 * kKStep);
            kittens::mma_ABt(acc, slot0.a, slot0.b, acc);
            pin();
            kittens::sched::compiler_fence();

            // K+32: slot1, prefetch K+64 into slot0
            kittens::load(slot0.a, deep_a(lds, cur), off_a + 2 * kKStep);
            kittens::load(slot0.b, deep_b(lds, cur), off_b + 2 * kKStep);
            kittens::mma_ABt(acc, slot1.a, slot1.b, acc);
            pin();
            kittens::sched::compiler_fence();

            // K+64: slot0, prefetch K+96 into slot1
            kittens::load(slot1.a, deep_a(lds, cur), off_a + 3 * kKStep);
            kittens::load(slot1.b, deep_b(lds, cur), off_b + 3 * kKStep);
            kittens::mma_ABt(acc, slot0.a, slot0.b, acc);
            pin();
            kittens::sched::compiler_fence();

            // K+96: slot1, split across the stage flip. These WMMAs read registers loaded a
            // sub-step earlier, so the first kPreBar overlap the TDM wait and the barrier.
            mma_part<0, kPreBar>(acc, slot1);
            kittens::sched::compiler_fence();

            kittens::sync::wait_ds<0>();
            kittens::sync::wait_tdm<0>();
            kittens::sched::compiler_fence();
            kittens::sync::arrive();
            kittens::sched::compiler_fence();
            kittens::sync::wait();
            kittens::sched::compiler_fence();

            // after the flip: the rest of K+96 beside the next block's first reads
            kittens::load(slot0.a, deep_a(lds, nxt), off_a);
            kittens::load(slot0.b, deep_b(lds, nxt), off_b);
            mma_part<kPreBar, kWmmaStep>(acc, slot1);
            pin<(kWmmaStep - kPreBar) / kPinRep, kDsStep / kPinRep>();
            kittens::sched::compiler_fence();
        }

        kittens::sync::wait_tdm<0>();
        kittens::sync::wait_ds<0>();
    }
};

} // namespace primus_turbo::zero_gemm::gemm_tile
