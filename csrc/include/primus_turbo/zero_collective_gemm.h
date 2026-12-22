/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* collective GEMMs: the Zero GEMM tile (gemm/zero_gemm.h) fused with the SDMA pushes of
// collective/zero_collective.h. The caller posts the pushes (its flags, counters and bank in a
// symmetric heap); the GEMMs here wait on the flags of the pieces they read and count the tiles
// whose results the pushes copy. Shapes as gemm/zero_gemm.h.
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

#include "primus_turbo/zero_collective.h"
#include "primus_turbo/zero_gemm.h"

namespace primus_turbo::zero_collective_gemm {

using zero_collective::kMaxChunks;
using zero_collective::kMaxPeers;
using zero_gemm::GemmTile;

// ZeroAG + GEMM: out [R * M, N] = all_gather(a) @ b^T, rank-major rows. Rank src's rows arrive in
// this rank's bank at row src * M in `chunks` pieces (post: chunk_bytes = M / chunks rows), piece
// (src, c) followed by its flag at flags[src * kMaxChunks + c]; a tile on rank src's piece c waits
// until that flag is at least `epoch` (0: no waiting, for benchmarks). device_epoch.word set
// (gfx1250): the tiles wait for the call's epoch (zero_collective::DeviceEpoch) and `bank` is the
// address in bank 0; the same in each op below.
struct AgGemmArgs {
    const void                  *a;    // [M, K] this rank's rows
    const void                  *b;    // [N, K]
    void                        *out;  // [R * M, N]
    const void                  *bank; // [R * M, K]
    const uint64_t              *flags;
    uint64_t                     epoch;
    zero_collective::DeviceEpoch device_epoch;
    int                          M, N, K, R, rank, chunks;
    bool                         seg_swizzle; // GROUP_M super-tiles inside each arrival segment
};
void ag_gemm(const AgGemmArgs &args, const GemmTile &tile, hipStream_t stream);

// GEMM + ZeroRS: out [M, N] = this rank's rows of the sum over ranks of a @ b^T. Rows reduced on
// rank rank + 1 + s go to stage slot s; the tiles of row chunk c (M / chunks rows) of every peer
// add 1 each to counters[c] once visible at system scope (a post gated on counters copies the
// chunk). The partial of rank src arrives in this rank's bank at row src * M, chunk c followed by
// its flag at flags[src * kMaxChunks + c]; an own tile of chunk c waits until those flags are at
// least `epoch` (0: no waiting) and adds the partials.
struct RsGemmArgs {
    const void                  *a;     // [R * M, K]
    const void                  *b;     // [N, K]
    void                        *out;   // [M, N]
    void                        *stage; // [(R - 1) * M, N]
    const void                  *bank;  // [R * M, N]
    const uint64_t              *flags;
    uint64_t                    *counters; // [chunks]; nullptr: no counting
    uint64_t                     epoch;
    zero_collective::DeviceEpoch device_epoch;
    int                          M, N, K, R, rank, chunks;
    // Launch only the schedule's tiles [first_tile, first_tile + num_tiles) (num_tiles 0: to the
    // end), e.g. the peer tiles, then other work, then the own tiles.
    int first_tile = 0, num_tiles = 0;
};
void gemm_rs(const RsGemmArgs &args, const GemmTile &tile, hipStream_t stream);

// ZeroA2A + GEMM (Ulysses, attention out -> o_proj): out [M, N] = A @ b^T with A [M, R * K] whose
// columns [src * K, (src + 1) * K) are rank src's a rows [rank * M, (rank + 1) * M). Rank src's
// rows arrive in this rank's bank at row src * M (a [M, K] block per source) in `chunks` pieces of
// M / chunks rows, piece (src, c) followed by its flag at flags[src * kMaxChunks + c]. A tile walks
// K from its own source's columns on and waits for a peer's piece just before its first K block of
// that source (0 epoch: no waiting). K a multiple of tile_k. Chunk c is row blocks
// [ceil(c B / chunks), ceil((c + 1) B / chunks)) (B = M / tile_m, chunks <= B).
// stagger: chunk c's tiles visit the peers in the order rank + 1 + (c + i) mod (R - 1), i = 0, 1,
// ... after the own segment, so that at each K step the tiles of R - 1 consecutive chunks need R -
// 1 different peers; Push::per_link sends each link's pieces in that order.
struct A2aGemmArgs {
    const void                  *a; // [R * M, K] this rank's columns, row block d bound for rank d
    const void                  *b; // [N, R * K]
    void                        *out;  // [M, N]
    const void                  *bank; // [R * M, K]
    const uint64_t              *flags;
    uint64_t                     epoch;
    zero_collective::DeviceEpoch device_epoch;
    int                          M, N, K, R, rank, chunks;
    bool                         stagger;
};
void a2a_gemm(const A2aGemmArgs &args, const GemmTile &tile, hipStream_t stream);

// GEMM + ZeroA2A (Ulysses, qkv_proj -> attention in): C = a @ b^T [M, R * N]; rank d gets columns
// [d * N, (d + 1) * N) of every rank's C, out [R * M, N] with rank src's rows at src * M. Columns
// bound for rank rank + 1 + s go to stage slot s ([M, N]); the tiles of row chunk c (M / chunks
// rows) of every peer add 1 each to counters[c] once visible at system scope (a post gated on
// counters copies the chunk into the peer's bank). The own columns go to out directly; the peers'
// rows are copied from the bank into out by the engines. device_epoch.word set: `stage` is in bank
// 0, the peers pull the call's.
struct GemmA2aArgs {
    const void                  *a;        // [M, K]
    const void                  *b;        // [R * N, K]
    void                        *out;      // [R * M, N]
    void                        *stage;    // [(R - 1) * M, N]
    uint64_t                    *counters; // [chunks]; nullptr: no counting
    zero_collective::DeviceEpoch device_epoch;
    int                          M, N, K, R, rank, chunks;
};
void gemm_a2a(const GemmA2aArgs &args, const GemmTile &tile, hipStream_t stream);

} // namespace primus_turbo::zero_collective_gemm
