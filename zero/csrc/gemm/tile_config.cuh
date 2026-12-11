/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* GEMM tile (gfx1250): one workgroup computes one TM x TN tile of C = A @ B^T (A [rows,
// K], B [N, K], row-major bf16, fp32 accumulation). A kernel is
//
//     zero_gemm_kernel<TileConfig, Schedule, Epilogue>      (kernel_gfx1250.cuh)
//
//   TileConfig  compile-time geometry, register / LDS tile types and the LDS map (this file)
//   Mainloop    the K loop: TDM global -> LDS, LDS -> WMMA operands, WMMA (mainloop_gfx1250.cuh)
//   Schedule    workgroup -> tile, where its A rows come from, what it waits for (schedule.cuh)
//   Epilogue    the accumulator -> C: store, stage + signal, or wait + add (epilogue_gfx1250.cuh)
//
// on the HipKittens primitives of hk_prims_gfx1250.cuh. An op picks a Schedule and an Epilogue;
// the GEMM itself is tuned in TileConfig and Mainloop.
#pragma once

#include "gemm/hk_prims_gfx1250.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

using hk::bf16;

//   TM x TN   the workgroup's C tile
//   TK        the K step held per pipeline stage, whole 32-wide slabs
//   WM x WN   waves along M and N; each owns a (TM / WM) x (TN / WN) part of the tile
//   STAGES    K steps of A and B resident in LDS (2: double buffering)
//   EXPERT    run the K loop in expert scheduling mode (hk::set_expert)
//   REUSE     set the WMMA operand-reuse hints of mma_ABt's zigzag
template <int TM, int TN, int TK, int WM, int WN, int STAGES = 2, bool EXPERT = false,
          bool REUSE = false>
struct TileConfig {
    static constexpr int  kTileM = TM, kTileN = TN, kTileK = TK;
    static constexpr int  kWarpsM = WM, kWarpsN = WN, kStages = STAGES;
    static constexpr bool kExpert  = EXPERT;
    static constexpr bool kReuse   = REUSE;
    static constexpr int  kWarps   = WM * WN;
    static constexpr int  kThreads = kWarps * hk::kWave;
    static constexpr int  kWarpM = TM / WM, kWarpN = TN / WN;
    // one WMMA K step, one slab
    static constexpr int kSlabK = 32;
    static constexpr int kSlabs = TK / kSlabK;

    static_assert(TM % (WM * 16) == 0 && TN % (WN * 16) == 0,
                  "a wave's part of the tile must be whole 16x16 WMMA blocks");
    static_assert(TK % kSlabK == 0, "the K step must be whole 32-wide slabs");
    static_assert(kWarps >= 2, "waves 0 and 1 issue the A and B transfers");
    static_assert(STAGES >= 2, "the mainloop overlaps one K step's loads with the previous one");

    using ASlab = hk::Slab<TM>;
    using BSlab = hk::Slab<TN>;
    using AFrag = hk::OperandTile<kWarpM / 16>;
    using BFrag = hk::OperandTile<kWarpN / 16>;
    using Acc   = hk::AccTile<kWarpM / 16, kWarpN / 16>;

    // LDS map: A's stages from segment 0, B's from the first segment after them.
    static constexpr int kABytes = STAGES * kSlabs * ASlab::kBytes;
    static constexpr int kBOffset =
        (kABytes + hk::kLdsSegmentBytes - 1) / hk::kLdsSegmentBytes * hk::kLdsSegmentBytes;
    static constexpr int kBBytes   = STAGES * kSlabs * BSlab::kBytes;
    static constexpr int kLdsBytes = kBOffset + kBBytes;
    static_assert(kLdsBytes <= hk::kLdsSegments * hk::kLdsSegmentBytes,
                  "the A and B stages do not fit in LDS");
};

// A row-major bf16 operand of the mainloop: `rows` rows of K elements from `base` (the tile's
// first row), `ld` elements apart. TDM reads nothing past `rows`.
struct Operand {
    const bf16 *base;
    int64_t     ld;
    int         rows;
};

// One workgroup's tile, as its Schedule hands it to the mainloop and the Epilogue.
struct TileWork {
    Operand a;       // the tile's A rows
    int     n0;      // its first column of C (first row of B)
    int     n_valid; // columns of C from n0 on (N - n0; may be less than the tile)
    bf16   *c;       // its origin in C, row stride ldc
    int64_t ldc;
    int     row;   // ag / rs: its first row within one rank's M rows
    int     chunk; // ag / rs: the row chunk it belongs to
    int     rank;  // ag: whose rows it multiplies; rs: on which rank its rows are reduced
    bool    own;   // ag / rs: the rows are this rank's
};

} // namespace primus_turbo::zero_collective::gemm_tile
