/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The architecture-neutral parts of the Zero* GEMM tile: the flags of the pieces, the operands the
// mainloop walks (where a K block is, what to wait for before loading it) and the work item a
// Schedule hands the mainloop and the Epilogue. The tile geometry and the mainloop are per
// architecture (gemm/tile_config_<arch>.cuh, gemm/mainloop_<arch>.cuh).
#pragma once

#include <hip/hip_bf16.h>

#include "collective/zero_collective.h"
#include "sdma/sys_sync.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

using bf16 = __hip_bfloat16;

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
