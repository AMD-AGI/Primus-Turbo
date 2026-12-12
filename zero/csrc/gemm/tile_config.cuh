/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* GEMM tile (gfx1250): one workgroup computes one 256 x 256 tile of C = A @ B^T (A [rows,
// K], B [N, K], row-major bf16, fp32 accumulation). A kernel is
//
//     zero_gemm_kernel<TileConfig, Schedule, Epilogue>      (kernel_gfx1250.cuh)
//
//   TileConfig  compile-time geometry, register / LDS tile types (this file)
//   Mainloop    the K loop, HipKittens rung 12 (mainloop_gfx1250.cuh)
//   Schedule    workgroup -> tile, where its A rows come from, what it waits for (schedule.cuh)
//   Epilogue    the staged C tile -> C: store, stage + signal, or wait + add (epilogue_gfx1250.cuh)
//
// on the HipKittens (CDNA5) tile types and primitives, see hk_gfx1250.cuh. An op picks a Schedule
// and an Epilogue.
#pragma once

#include "collective/zero_collective.h"
#include "gemm/hk_gfx1250.cuh"
#include "sdma/sys_sync.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

using hk::bf16;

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

// The flag of rank src's piece `chunk` (the post's flag[j] + 8 c with flag[j] at src * kMaxChunks).
__host__ __device__ __forceinline__ int flag_slot(int src, int chunk) {
    return src * kMaxChunks + chunk;
}

// A row-major bf16 operand of the mainloop: `rows` rows of K elements from `base` (the tile's
// first row), `ld` elements apart. TDM reads nothing past `rows`. The mainloop asks an operand for
// the address of the K block at column k (at), the columns left from there (cols) and, before it
// loads a block, to wait for that block's data (wait); a tile's B operand comes from its A operand
// (b_for), so that the two walk K in the same order.
struct Operand {
    const bf16 *base;
    int64_t     ld;
    int         rows;

    __device__ __forceinline__ const bf16 *at(int k) const { return base + k; }
    __device__ __forceinline__ int         cols(int k, int K) const { return K - k; }
    __device__ __forceinline__ void        wait(int) const {}
    __device__ __forceinline__ Operand     b_for(const bf16 *b, int64_t ld_b, int rows_b) const {
        return {b, ld_b, rows_b};
    }
};

// The K walk of a ZeroA2A + GEMM tile over R segments of seg_k columns: column k -> segment src and
// column kk within it. Step 0 is the own segment, step i > 0 peer rank + 1 + (i - 1 + rot) mod (R -
// 1).
struct A2aWalk {
    int seg_k, R, rank, rot;

    __device__ __forceinline__ void seg(int k, int &src, int &kk) const {
        const int i = k / seg_k;
        kk          = k - i * seg_k;
        if (i == 0) {
            src = rank;
            return;
        }
        int q = i - 1 + rot;
        q     = q < R - 1 ? q : q - (R - 1);
        src   = rank + 1 + q < R ? rank + 1 + q : rank + 1 + q - R;
    }
};

// B of a ZeroA2A + GEMM tile: walks its K = R * seg_k columns in the A operand's segment order.
struct A2aBOperand {
    const bf16 *base;
    int64_t     ld;
    int         rows;
    A2aWalk     walk;

    __device__ __forceinline__ const bf16 *at(int k) const {
        int src, kk;
        walk.seg(k, src, kk);
        return base + src * walk.seg_k + kk;
    }
    __device__ __forceinline__ int cols(int k, int) const {
        int src, kk;
        walk.seg(k, src, kk);
        return walk.seg_k - kk;
    }
    __device__ __forceinline__ void wait(int) const {}
};

// A of a ZeroA2A + GEMM tile: K is R segments of seg_k columns, segment src rank src's [M, seg_k]
// block, this rank's own from `own`, the peers' from the bank seg_stride elements apart (both at
// the tile's first row, row stride seg_k). The K walk starts at the own segment, which needs no
// waiting, and waits for a peer's piece before the first block of its segment.
struct A2aOperand {
    const bf16     *own;
    const bf16     *bank;
    int64_t         seg_stride;
    int64_t         ld; // seg_k
    int             rows;
    A2aWalk         walk;
    int             chunk;
    const uint64_t *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t        epoch; // the call's flag value; 0: no waiting

    __device__ __forceinline__ void seg(int k, int &src, int &kk) const { walk.seg(k, src, kk); }
    __device__ __forceinline__ const bf16 *at(int k) const {
        int src, kk;
        seg(k, src, kk);
        return (src == walk.rank ? own : bank + src * seg_stride) + kk;
    }
    __device__ __forceinline__ int cols(int k, int) const {
        int src, kk;
        seg(k, src, kk);
        return walk.seg_k - kk;
    }
    // Every lane of the loading wave spins; the flag load is one request.
    __device__ __forceinline__ void wait(int k) const {
        int src, kk;
        seg(k, src, kk);
        if (kk == 0 && src != walk.rank && epoch != 0)
            sdma::spin_until_ge(flags, flag_slot(src, chunk), epoch, "zero_a2a_gemm");
    }
    __device__ __forceinline__ A2aBOperand b_for(const bf16 *b, int64_t ld_b, int rows_b) const {
        return {b, ld_b, rows_b, walk};
    }
};

// One workgroup's tile, as its Schedule hands it to the mainloop and the Epilogue.
template <class AOp> struct TileWorkOf {
    AOp     a;       // the tile's A rows
    int     n0;      // its first row of B
    int     n_valid; // columns of C from the tile's first on (may be less than the tile)
    bf16   *c;       // its origin in C, row stride ldc
    int64_t ldc;
    int     row;   // ag / rs / a2a: its first row within one rank's M rows
    int     chunk; // ag / rs / a2a: the row chunk it belongs to
    int     rank;  // ag: whose rows it multiplies; rs: on which rank its rows are reduced;
                   // gemm_a2a: to which rank its columns go
    bool own;      // ag / rs / gemm_a2a: the rows (columns) are this rank's
};
using TileWork = TileWorkOf<Operand>;

} // namespace primus_turbo::zero_collective::gemm_tile
