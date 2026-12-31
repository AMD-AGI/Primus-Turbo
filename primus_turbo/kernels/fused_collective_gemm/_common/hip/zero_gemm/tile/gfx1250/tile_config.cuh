/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2024 HazyResearch
 *
 * Adapted from HipKittens (https://github.com/HazyResearch/HipKittens).
 * Modified by the Primus-Turbo team. HipKittens' MIT license is in the LICENSE of this component.
 **************************************************************************************************/

// The Zero* GEMM tile (gfx1250): one workgroup computes one 256 x 256 tile of C = A @ B^T (A [rows,
// K], B [N, K], row-major bf16, fp32 accumulation). A kernel is
//
//     zero_gemm_kernel<TileConfig, Schedule, Epilogue>      (gemm/gfx1250/kernel.cuh)
//
//   TileConfig  compile-time geometry, register / LDS tile types (this file)
//   Mainloop    the K loop, HipKittens rung 12 (gemm/gfx1250/mainloop.cuh)
//   Schedule    workgroup -> tile, where its A rows come from, what it waits for (schedule.cuh)
//   Epilogue    the staged C tile -> C: store, stage + signal, or wait + add (epilogue.cuh)
//
// The operands and the work item are shared with gfx950 (operand.cuh).
//
// on the HipKittens (CDNA5) tile types and primitives, see gemm/gfx1250/hk.cuh. An op picks a
// Schedule and an Epilogue.
#pragma once

#include "tile/gfx1250/hk.cuh"
#include "tile/operand.cuh"

namespace primus_turbo::zero_gemm::gemm_tile {

static_assert(std::is_same_v<hk::bf16, bf16>, "HipKittens bf16 is the Zero* GEMM bf16");

// HipKittens rung 12 (kernels/cdna5/gemm/bf16fp32/gfx1250/12_gemm_two_waves) without its cluster:
// 256 x 256, BLOCK_K 128 (four 32-wide sub-steps), eight waves at two per SIMD, two register slots
// of operands, WMMAs interleaved with the next sub-step's LDS reads.
//
// The kernel computes the tile transposed, C^T = B A^T: a lane of its accumulator holds eight
// consecutive rows of the kernel's C, which are eight consecutive columns of ours, so our row-major
// C is the kernel's column-major C, as upstream. Kernel A is our B (N rows), kernel B our A (M
// rows); upstream's 4 x 2 wave grid is 2 x 4 along our M x N, a 128 x 64 part of the tile per wave.
struct TileConfig {
    static constexpr int kTileM = 256, kTileN = 256, kTileK = 128;
    static constexpr int kWarpsM = 2, kWarpsN = 4, kStages = 2;
    static constexpr int kWarps   = kWarpsM * kWarpsN;
    static constexpr int kThreads = kWarps * hk::kWave;
    static constexpr int kWarpM = kTileM / kWarpsM, kWarpN = kTileN / kWarpsN;
    static constexpr int kKStep = 32, kSubSteps = kTileK / kKStep;
    // K tails read as zero (TDM bounds); 8 keeps every row 16-byte aligned for the TDM
    static constexpr int kKMultiple = 8;
    // C stores: plain (epilogue.cuh).
    static constexpr bool kNtStoreC = false;

    using Deep  = hk::St<kTileN, kTileK>;      // one stage of kernel A (= B) or kernel B (= A)
    using ARegs = hk::OperandTile<kWarpN>;     // kernel A operands of one sub-step
    using BRegs = hk::OperandTile<kWarpM>;     // kernel B operands of one sub-step
    using Acc   = hk::AccTile<kWarpN, kWarpM>; // [n][m] of the wave's part
    // C staged for the stores: column-major in kernel terms, so a row of ours is contiguous.
    using CStage = kittens::st<bf16, kTileN, kTileM, hk::Padded, kittens::ducks::st_layout::col>;

    static constexpr int kStageBytes = kStages * 2 * sizeof(Deep);
    static constexpr int kLdsBytes   = kStageBytes > (int) sizeof(CStage) ? kStageBytes
                                                                          : (int) sizeof(CStage);
    static_assert(kLdsBytes <= hk::kLdsSegments * hk::kLdsSegmentBytes,
                  "the operand stages do not fit in LDS");
    static_assert(kTileM == kTileN, "kernel A and B share the stage type");
};

} // namespace primus_turbo::zero_gemm::gemm_tile
