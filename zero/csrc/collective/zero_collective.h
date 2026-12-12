/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Zero* collective GEMMs (gfx1250): the SDMA copy engines move the collective's data between the
// ranks, and the GPU writes their packets into user-mode queues itself, so neither the host nor a
// CU copies a byte and nothing waits on the host. A small kernel ahead of the GEMM on the same
// stream posts one push: `chunks` pieces of `chunk_bytes` to each peer, each piece followed by a
// FENCE that writes the call's flag value into the peer's flag of that piece. With counters, the
// copies of piece c first wait in the engine (POLL_REGMEM) until the low dword of counter c equals
// the host-tracked target, so the engines start each piece as soon as the GEMM has written it, with
// no CU spinning and no command processor involved.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

namespace primus_turbo::zero_collective {

constexpr int kMaxPeers  = 7;
constexpr int kMaxQueues = 16;
// Also the stride of the GEMMs' flags, (src, c) at src * kMaxChunks + c: a slot depends on no
// call's chunk count, so a call raising its flags while a peer still waits in an earlier call with
// another chunk count cannot raise the flag of a different piece the peer waits for.
constexpr int kMaxChunks = 64;

struct Push {
    int num_peers;
    int chunks;
    // Piece c to peer j: chunk_bytes from src + j * src_peer_stride + c * chunk_bytes to
    // dst[j] + c * chunk_bytes, then the flag value into the low dword of the int64 at
    // flag[j] + 8 c.
    uint64_t src;
    uint64_t src_peer_stride;
    uint64_t chunk_bytes;
    uint64_t dst[kMaxPeers];
    uint64_t flag[kMaxPeers];
    // 0, or int64 [chunks] in device memory: the copies of piece c start once the low dword of
    // counter c equals counter_target (an absolute value the host tracks; the GEMM bumps each
    // counter by the same amount every call). The kernels bumping it must make what the copies
    // read visible at system scope first.
    uint64_t counters;
    uint32_t counter_target;
};

class Poster;

// `owner` names the SDMA queues: posters with the same owner and queue count share them and must
// post on one stream. Queue i runs on SDMA engine i % 16.
Poster *create(const std::string &owner, int num_queues);
void    destroy(Poster *poster);
int     num_queues(const Poster *poster);

// Enqueued on `stream`; returns before any byte moves. Piece (j, c) goes to queue (c * num_peers +
// j) % num_queues. Before writing its queue, the kernel waits until the engine finished the
// previous post there (so counters and source buffers of earlier posts are no longer read).
void post(Poster *poster, const Push &push, uint32_t flag_value, hipStream_t stream);

// Waits on `stream` until every copy of the latest post has completed: its sources may be reused.
void join(Poster *poster, hipStream_t stream);

// For diagnosis, without waiting on any stream: per queue, the engine's read pointer, the write
// pointer the kernels published (bytes) and the last post sequence number the engine completed.
struct QueueState {
    uint64_t rptr, wptr;
    uint32_t done;
};
std::vector<QueueState> queue_state(const Poster *poster);

// ---- The GEMMs (HIP, HipKittens gfx1250 rung 12; zero/csrc/gemm) ----
//
// bf16 in and out, fp32 accumulation, row-major, C = A @ B^T with B [N, K]. One workgroup per
// tile_m x tile_n tile. Shapes: M a multiple of tile_m, K of 8, N even.

struct GemmTile {
    int tile_m = 256, tile_n = 256, tile_k = 128, warps_m = 2, warps_n = 4;
    int group_m = 16; // m-blocks per GROUP_M super-tile of the launch order
};

// The compiled tile geometries (group_m is free).
std::vector<GemmTile> gemm_tiles();

// c [M, N] = a [M, K] @ b [N, K]^T.
void gemm(const void *a, const void *b, void *c, int M, int N, int K, const GemmTile &tile,
          hipStream_t stream);

// ZeroAG + GEMM: out [R * M, N] = all_gather(a) @ b^T, rank-major rows. Rank src's rows arrive in
// this rank's bank at row src * M in `chunks` pieces (post: chunk_bytes = M / chunks rows), piece
// (src, c) followed by its flag at flags[src * kMaxChunks + c]; a tile on rank src's piece c waits
// until that flag is at least `epoch` (0: no waiting, for benchmarks).
struct AgGemmArgs {
    const void     *a;    // [M, K] this rank's rows
    const void     *b;    // [N, K]
    void           *out;  // [R * M, N]
    const void     *bank; // [R * M, K]
    const uint64_t *flags;
    uint64_t        epoch;
    int             M, N, K, R, rank, chunks;
    bool            seg_swizzle; // GROUP_M super-tiles inside each arrival segment
};
void ag_gemm(const AgGemmArgs &args, const GemmTile &tile, hipStream_t stream);

// GEMM + ZeroRS: out [M, N] = this rank's rows of the sum over ranks of a @ b^T. Rows reduced on
// rank rank + 1 + s go to stage slot s; the tiles of row chunk c (M / chunks rows) of every peer
// add 1 each to counters[c] once visible at system scope (a post gated on counters copies the
// chunk). The partial of rank src arrives in this rank's bank at row src * M, chunk c followed by
// its flag at flags[src * kMaxChunks + c]; an own tile of chunk c waits until those flags are at
// least `epoch` (0: no waiting) and adds the partials.
struct RsGemmArgs {
    const void     *a;     // [R * M, K]
    const void     *b;     // [N, K]
    void           *out;   // [M, N]
    void           *stage; // [(R - 1) * M, N]
    const void     *bank;  // [R * M, N]
    const uint64_t *flags;
    uint64_t       *counters; // [chunks]; nullptr: no counting
    uint64_t        epoch;
    int             M, N, K, R, rank, chunks;
};
void gemm_rs(const RsGemmArgs &args, const GemmTile &tile, hipStream_t stream);

} // namespace primus_turbo::zero_collective
