/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Zero* collective GEMMs (gfx1250): the SDMA copy engines move the collective's data between the
// ranks, and the GPU writes their packets into user-mode queues itself, so neither the host nor a
// CU copies a byte and nothing waits on the host. A small kernel ahead of the GEMM on the same
// stream posts one push: `chunks` pieces of `chunk_bytes` to each peer, each piece followed by a
// FENCE that writes the call's flag value into the peer's flag of that piece. With polls, the
// copies of piece c first wait in the engine (POLL_REGMEM) until a GEMM tile counter reaches the
// host-tracked target, so the engines start each piece as soon as the GEMM has written it, or until
// a peer's piece has landed (its flag), with no CU spinning and no command processor involved.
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
    // Piece c of peer j: chunk_bytes from src[j] + c * chunk_bytes to dst[j] + c * chunk_bytes,
    // then, unless every flag[j] is 0, the flag value into the low dword of the int64 at
    // flag[j] + 8 c.
    uint64_t chunk_bytes;
    uint64_t src[kMaxPeers];
    uint64_t dst[kMaxPeers];
    uint64_t flag[kMaxPeers];
    // Unless every poll[j] is 0, the copies of piece (j, c) first wait in the engine until the low
    // dword of the int64 at poll[j] + 8 c equals poll_ref (poll_ge: is at least poll_ref,
    // unsigned). Equality suits tile counters, whose absolute target the host tracks (the GEMM
    // bumps each by the same amount every call), at least suits epoch flags. Whoever raises the
    // polled value must make what the copies read visible at system scope first.
    uint64_t poll[kMaxPeers];
    uint32_t poll_ref;
    bool     poll_ge;
    // blocks > 0: piece c is instead blocks [ceil(c B / chunks), ceil((c + 1) B / chunks)) of
    // chunk_bytes each (B = blocks; uneven when chunks does not divide B), one COPY_LINEAR.
    uint32_t blocks;
    // per_link: every piece of peer j on queue j, one after the other, at position p chunk
    // (p / P) P + (order_rot[j] - p % P) mod P (P = num_peers, chunks a multiple of P): the order
    // in which the receiver's staggered tiles need them (see A2aGemmArgs::stagger).
    bool per_link;
    int  order_rot[kMaxPeers];
};

class Poster;

// `owner` names the SDMA queues: posters with the same owner and engines share them and must post
// on one stream. Queue i runs on SDMA engine (first_engine + i) % 16, or engines[i]. gfx950: a
// kernel's doorbell starts the queues of even engines only, and each xGMI link has the even engine
// KFD recommends for it (link_engine); the Zero* ops put queue i on the link to peer i % peers.
Poster *create(const std::string &owner, int num_queues, int first_engine = 0);
Poster *create(const std::string &owner, const std::vector<int> &engines);

// The architecture the code is built for ("gfx1250" / "gfx950"), and the most bytes one
// COPY_LINEAR packet moves (gfx1250: 64 MiB, gfx950: 4 MiB); a piece above it goes as several.
const char *arch();
uint64_t    max_copy_bytes();
// The KFD node of a HIP device, the SDMA engine KFD recommends for the link from node to peer
// (gfx950: an even one; -1: none, e.g. node == peer) and the node's number of SDMA engines.
int  kfd_node(int device);
int  link_engine(int node, int peer);
int  num_engines(int node);
void destroy(Poster *poster);
int  num_queues(const Poster *poster);

// Enqueued on `stream`; returns before any byte moves. Piece (j, c) goes to queue (c * num_peers +
// j) % num_queues. Before writing its queue, the kernel waits until the engine finished the
// previous post there (so counters and source buffers of earlier posts are no longer read).
// chain: one of a call's pushes on this poster after its first; its post waits for the post before
// the call, not for the call's earlier ones (the queue still runs them in order), so the call's
// pushes can all go out before the GEMMs whose tiles their polls wait for.
void post(Poster *poster, const Push &push, uint32_t flag_value, hipStream_t stream,
          bool chain = false);

// post(first, ...) and post(second, ...) in one kernel launch (two posters, so two queue sets).
void post_pair(Poster *first, const Push &first_push, uint32_t first_flag, Poster *second,
               const Push &second_push, uint32_t second_flag, hipStream_t stream);

// ---- Xfer posts (the standalone collectives, primus_turbo.zero.collectives) ----
//
// An Xfer moves `bytes` from src to dst in the post's `chunks` pieces: piece c is bytes
// [c P, min((c + 1) P, bytes)) with P = ceil(bytes / chunks) rounded up to kXferAlign, and an empty
// piece posts nothing (every party that sizes the pieces from the same bytes skips it). Piece c:
//   [POLL_REGMEM poll + c * poll_stride == / >= poll_ref]   unless poll is 0
//   COPY_LINEAR x ceil(piece / 64 MiB)                       unless nocopy
//   FENCE flag value -> fence[k] + 8 c, k < num_fences
// Item it = c * num_xfers + x (chunk-major) goes to queue it % num_queues. A queue left without
// packets is not rung: the post kernel writes its done value once the previous post is done (the
// engine has nothing outstanding then, so done stays monotonic).
constexpr int      kMaxXfers  = kMaxPeers + 3;
constexpr uint64_t kXferAlign = 256;

struct Xfer {
    uint64_t src, dst, bytes;
    uint64_t poll;
    uint32_t poll_stride;
    bool     nocopy;
    int      num_fences;
    uint64_t fence[kMaxPeers];
};

// [off, off + size) of piece c of an Xfer of `bytes` in `chunks` pieces.
__host__ __device__ inline void xfer_piece(uint64_t bytes, int chunks, int c, uint64_t &off,
                                           uint64_t &size) {
    const uint64_t P = ((bytes + chunks - 1) / chunks + kXferAlign - 1) / kXferAlign * kXferAlign;
    off              = (uint64_t) c * P < bytes ? (uint64_t) c * P : bytes;
    size             = bytes - off < P ? bytes - off : P;
}

struct XferPost {
    int      num_xfers;
    int      chunks;
    uint32_t poll_ref;
    bool     poll_ge;
    Xfer     x[kMaxXfers];
};

// Like post: enqueued on `stream`, each queue first waits until its engine finished the poster's
// previous post (of either kind).
void post_xfers(Poster *poster, const XferPost &post, uint32_t flag_value, hipStream_t stream);

// post_xfers(first, ...) and post_xfers(second, ...) in one kernel launch.
void post_xfers_pair(Poster *first, const XferPost &first_post, uint32_t first_flag,
                     Poster *second, const XferPost &second_post, uint32_t second_flag,
                     hipStream_t stream);

// The reduce of zero_reduce_scatter (CU, this GPU's memory only): out [n] = the sum over src = 0 ..
// R - 1, in that order and in fp32, of own (src == rank) or bank slot (src - rank - 1) mod R
// (slot_bytes apart). Slot src's piece c (pieces of n * elem bytes as an Xfer of `chunks`) is read
// once flags[src * kMaxChunks + c] >= epoch (0: no waiting), at system scope. dtype 0: bf16, 1:
// fp32. num_blocks workgroups (0: a default).
struct ReduceArgs {
    const void     *own;
    const void     *bank;
    void           *out;
    const uint64_t *flags;
    uint64_t        epoch;
    uint64_t        n;
    uint64_t        slot_bytes;
    int             R, rank, chunks, dtype, num_blocks;
};
void reduce(const ReduceArgs &args, hipStream_t stream);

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
    // gfx950: launch only the schedule's tiles [first_tile, first_tile + num_tiles) (num_tiles 0:
    // to the end), e.g. the peer tiles, then other work, then the own tiles. gfx1250: whole
    // launches.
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
    const void     *a;    // [R * M, K] this rank's columns, row block d bound for rank d
    const void     *b;    // [N, R * K]
    void           *out;  // [M, N]
    const void     *bank; // [R * M, K]
    const uint64_t *flags;
    uint64_t        epoch;
    int             M, N, K, R, rank, chunks;
    bool            stagger;
};
void a2a_gemm(const A2aGemmArgs &args, const GemmTile &tile, hipStream_t stream);

// GEMM + ZeroA2A (Ulysses, qkv_proj -> attention in): C = a @ b^T [M, R * N]; rank d gets columns
// [d * N, (d + 1) * N) of every rank's C, out [R * M, N] with rank src's rows at src * M. Columns
// bound for rank rank + 1 + s go to stage slot s ([M, N]); the tiles of row chunk c (M / chunks
// rows) of every peer add 1 each to counters[c] once visible at system scope (a post gated on
// counters copies the chunk into the peer's bank). The own columns go to out directly; the peers'
// rows are copied from the bank into out by the engines.
struct GemmA2aArgs {
    const void *a;        // [M, K]
    const void *b;        // [R * N, K]
    void       *out;      // [R * M, N]
    void       *stage;    // [(R - 1) * M, N]
    uint64_t   *counters; // [chunks]; nullptr: no counting
    int         M, N, K, R, rank, chunks;
};
void gemm_a2a(const GemmA2aArgs &args, const GemmTile &tile, hipStream_t stream);

// Weight gradient: dw [M, N] = a^T @ b with a [K, M] and b [K, N] (K the tokens), rows lda / ldb /
// ldd elements apart (multiples of 8), M and N multiples of 256, K of 64. K is cut into `split`
// slices, one workgroup per (256 x 256 tile, slice); with split > 1 the slices leave fp32 partials
// in `workspace` (split * tiles * 256 KiB) and count on `counters` (one per tile, zero before the
// first launch; the launch leaves them zero). gfx950 only.
struct WgradArgs {
    const void *a;
    const void *b;
    void       *dw;
    int64_t     lda, ldb, ldd;
    int         M, N, K, split;
    float      *workspace;
    uint64_t   *counters;
    // seg_cols > 0: a is M / seg_cols segments of [K, seg_cols] (rows lda apart), columns
    // [s * seg_cols, (s + 1) * seg_cols) at segs[s] (seg_cols a multiple of 256), e.g. the
    // exchanged operand of zero_a2a_gemm, one segment per source rank, in its own rows or a bank
    int         seg_cols            = 0;
    const void *segs[kMaxPeers + 1] = {};
};
void gemm_wgrad(const WgradArgs &args, hipStream_t stream);

} // namespace primus_turbo::zero_collective
