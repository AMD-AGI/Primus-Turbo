/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2024 HazyResearch
 *
 * Adapted from HipKittens (https://github.com/HazyResearch/HipKittens).
 * Modified by the Primus-Turbo team. HipKittens' MIT license is in the LICENSE of this component.
 **************************************************************************************************/

// The Zero* GEMM tile on gfx950 (MI355X): one workgroup computes one 256 x 256 tile of C = A @ B^T
// (A [rows, K], B [N, K], row-major bf16, fp32 accumulation). A kernel is
//
//     zero_gemm_kernel<TileConfig, Schedule, Epilogue>      (gemm/gfx950/kernel.cuh)
//
//   TileConfig  compile-time geometry, register / LDS tile types (this file)
//   Mainloop    the K loop of HipKittens' CDNA4 bf16 GEMM (gemm/gfx950/mainloop.cuh)
//   Schedule    workgroup -> tile, where its A rows come from, what it waits for (schedule.cuh)
//   Epilogue    the staged C tile -> C: store, stage + signal, or wait + add (epilogue.cuh)
//
// Schedule, Epilogue and the operands (operand.cuh) are shared with gfx1250.
#pragma once

#include "tile/gfx950/hk.cuh"
#include "tile/operand.cuh"

#include <type_traits>

namespace primus_turbo::zero_gemm::gemm_tile {

static_assert(std::is_same_v<kittens::bf16, bf16>, "HipKittens bf16 is the Zero* GEMM bf16");

// HipKittens' CDNA4 bf16 GEMM (kernels/cdna4/epilogue_fusion/gemm_base.cuh at aa66af16, the
// micro_tk of kernels/cdna4/gemm/bf16fp32/256_256_64_32_with16x32.cpp): 256 x 256, K steps of 64,
// eight waves (two per SIMD) in a 2 x 4 grid, two LDS stages of each operand as two 128 x 64
// halves, filled by buffer loads straight into LDS.
//
// Like the gfx1250 tile it computes the tile transposed, C^T = B A^T: kernel A is our B (N rows),
// kernel B our A (M rows). A lane of the accumulator then holds four consecutive rows of the
// kernel's C, four consecutive columns of ours, which go to the row-major CStage as one 8-byte
// store. Upstream's 2 x 4 wave grid is 4 x 2 along our M x N: wave (wr, wc) holds our columns
// (2 i + wr) * 64 .. + 64 and rows (4 j + wc) * 32 .. + 32 of quadrant (i, j).
struct TileConfig {
    static constexpr int kTileM = 256, kTileN = 256, kTileK = 64;
    static constexpr int kWarpsM = 4, kWarpsN = 2;
    static constexpr int kWarps   = kWarpsM * kWarpsN;
    static constexpr int kThreads = kWarps * kittens::WARP_THREADS;
    static constexpr int kHalf    = 128; // rows of one operand half
    // K tails read as zero (masked buffer loads); 8 keeps every row 16-byte aligned for them.
    // K a multiple of kKPair (whole pairs of steps) takes the K loop without masking.
    static constexpr int kKMultiple = 8, kKPair = 2 * kTileK;
    // Workgroup w runs on XCD w % kXcds; tile ids are renumbered so that a chunk of consecutive
    // tiles (which share A rows and B columns in GROUP_M order) runs on one XCD and shares its L2.
    // kXcds * chunk tiles are renumbered among themselves. The collective schedules start their
    // tiles in arrival order, so they keep that a GPU-full (one tile per CU) at a time: chunk 32.
    // The plain GEMM: chunk 64 (0.3% faster on the tile bench, chunk 32 no change).
    static constexpr int kXcds = 8, kXcdChunk = 32, kXcdChunkPlain = 64;
    // C stores: non-temporal (as hipBLASLt's, NTD4), C is not read again by this GEMM.
    static constexpr bool kNtStoreC = true;

    using Half     = kittens::st_bf<kHalf, kTileK, kittens::st_16x32_s>;
    using ARegs    = kittens::rt_bf<64, kTileK, kittens::row_l, kittens::rt_16x32_s>; // kernel A
    using BRegs    = kittens::rt_bf<32, kTileK, kittens::row_l, kittens::rt_16x32_s>; // kernel B
    using AccPart  = kittens::rt_fl<64, 32, kittens::col_l, kittens::rt_16x16_s>;
    using Acc      = AccPart[2][2]; // [kernel A half][kernel B half]
    using Operands = Half[2][2];    // [stage][half]
    // C staged for the stores: row-major in our terms, rows padded by 16 bytes.
    struct CStage {
        static constexpr int                     kLd = kTileN + 8;
        bf16                                     data[kTileM * kLd];
        __host__ __device__ static constexpr int idx(int c, int r) { return r * kLd + c; }
    };

    static constexpr int kStageBytes = 2 * (int) sizeof(Operands); // kernel A, then kernel B
    static constexpr int kLdsBytes   = kStageBytes > (int) sizeof(CStage) ? kStageBytes
                                                                          : (int) sizeof(CStage);
    static_assert(kLdsBytes <= kittens::MAX_SHARED_MEMORY, "the operand stages do not fit in LDS");
    static_assert(kWarps == 8, "the main loop is upstream's, for eight waves");
};

} // namespace primus_turbo::zero_gemm::gemm_tile
