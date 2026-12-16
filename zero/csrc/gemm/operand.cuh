/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The architecture-neutral parts of the Zero* GEMM tile: the operand the mainloop walks (where a K
// block is, what to wait for before loading it) and the work item a Schedule hands the mainloop and
// the Epilogue. The tile geometry and the mainloop are per architecture
// (gemm/<arch>/tile_config.cuh, gemm/<arch>/mainloop.cuh); the operands of the collective GEMMs are
// collective_gemm/operand.cuh.
#pragma once

#include <cstdint>

#include <hip/hip_bf16.h>

namespace primus_turbo::zero_gemm::gemm_tile {

using bf16 = __hip_bfloat16;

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

// One workgroup's tile, as its Schedule hands it to the mainloop and the Epilogue.
template <class AOp> struct TileWorkOf {
    AOp     a;       // the tile's A rows
    int     n0;      // its first row of B
    int     n_valid; // columns of C from the tile's first on (may be less than the tile)
    bf16   *c;       // its origin in C, row stride ldc
    int64_t ldc;
    int     row;    // ag / rs / a2a: its first row within one rank's M rows
    int     chunk;  // ag / rs / a2a: the row chunk it belongs to
    int     rank;   // ag: whose rows it multiplies; rs: on which rank its rows are reduced;
                    // gemm_a2a: to which rank its columns go
    bool     own;   // ag / rs / gemm_a2a: the rows (columns) are this rank's
    uint64_t epoch; // ag: the call's epoch, for a peer tile's wait
};
using TileWork = TileWorkOf<Operand>;

} // namespace primus_turbo::zero_gemm::gemm_tile
