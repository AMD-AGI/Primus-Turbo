/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* SDMA collective layer, under the collective GEMMs (collective_gemm/) and the standalone
// collectives: the SDMA copy engines move the collective's data between the ranks, and the GPU
// writes their packets into user-mode queues itself, so neither the host nor a CU copies a byte and
// nothing waits on the host. A small kernel ahead of the GEMM on the same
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

// A post's call epoch on the device (gfx1250, primus_turbo.pytorch.kernels.zero.workspace): with
// `word` set, the call's epoch is max(*word + 1, floor), read by the post kernel (the call's join
// stores it back), so a CUDA graph replays the post with the next epoch; floor, the host's epoch
// for the call, carries the epochs of the calls before the first that read the device's (their
// joins store none). A flag value or poll_ref of 0 then stands for the epoch, and a source or
// destination with kBanked set for that address in bank 0, moved by bank_bytes when the epoch is
// odd. word null: the values and addresses as given.
constexpr uint64_t kBanked = 1ull << 62;
struct DeviceEpoch {
    const uint64_t *word;
    uint64_t        bank_bytes;
    uint64_t        floor;
};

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
    // unsigned). Equality suits tile counters, whose absolute target the host tracks (gfx950: the
    // GEMM bumps each by the same amount every call; gfx1250 zeroes them at the end of each call,
    // join_call), at least suits epoch flags and gfx1250's counters. Whoever raises the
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
    bool        per_link;
    int         order_rot[kMaxPeers];
    DeviceEpoch epoch;
};

class Poster;

// `owner` names the SDMA queues. Queue i runs on SDMA engine (first_engine + i) % 16, or
// engines[i]. gfx1250: the queues are the poster's own, a lease of registry.cuh on
// the lane the owner picks: posts on one lane run in post order across streams, and the queues
// of one launch (a pair's two posters together) fit the lane. gfx950: posters with the same owner
// and engines share them and must post on one stream; a kernel's doorbell starts the queues of
// even engines only, and each xGMI link has the even engine KFD recommends for it (link_engine);
// the Zero* ops put queue i on the link to peer i % peers.
Poster *create(const std::string &owner, int num_queues, int first_engine = 0);
Poster *create(const std::string &owner, const std::vector<int> &engines);
// gfx1250: the queues of the registry lane `owner`'s leases go on, on the current device;
// gfx950 (no lanes): kMaxQueues.
int lane_queues(const std::string &owner);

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
// j) % num_queues. gfx1250: the kernel writes its queues once the packets fit in their rings;
// gfx950: once the engines finished the previous post there (so counters and source buffers of
// earlier posts are no longer read). chain: one of a call's pushes on this poster after its first;
// all of a call's pushes fit the rings together, and gfx950 waits for the post before the call, not
// for the call's earlier ones (the queue still runs them in order), so the call's pushes can all go
// out before the GEMMs whose tiles their polls wait for. signal = false (gfx1250; gfx950 always
// signals): no completion signal for join, for a call's pushes before its last. gfx1250: a queue
// without pieces of a signalling post is not rung if its engine has nothing outstanding (the
// kernel writes the done value), as in post_xfers.
void post(Poster *poster, const Push &push, uint32_t flag_value, hipStream_t stream,
          bool chain = false, bool signal = true);

// post(first, ...) and post(second, ...) in one kernel launch (two posters, so two queue sets).
void post_pair(Poster *first, const Push &first_push, uint32_t first_flag, Poster *second,
               const Push &second_push, uint32_t second_flag, hipStream_t stream);

// ---- Xfer posts (the standalone collectives, primus_turbo.pytorch.ops.zero_collective) ----
//
// An Xfer moves `bytes` from src to dst in the post's `chunks` pieces: piece c is bytes
// [c P, min((c + 1) P, bytes)) with P = ceil(bytes / chunks) rounded up to kXferAlign, and an empty
// piece posts nothing (every party that sizes the pieces from the same bytes skips it). Piece c:
//   [POLL_REGMEM poll + c * poll_stride == / >= poll_ref]   unless poll is 0
//   COPY_LINEAR x ceil(piece / 64 MiB)                       unless nocopy
//   FENCE flag value -> fence[k] + 8 c, k < num_fences
// Item it = c * num_xfers + x (chunk-major) goes to queue it % num_queues. A queue left without
// packets is not rung once its engine has nothing outstanding (so done stays monotonic): the post
// kernel writes its done value (gfx950 waits for the previous post; gfx1250 checks for it, and an
// engine still busy gets the done FENCE instead).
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
    int         num_xfers;
    int         chunks;
    uint32_t    poll_ref;
    bool        poll_ge;
    Xfer        x[kMaxXfers];
    DeviceEpoch epoch;
};

// Like post (signalling): enqueued on `stream`; gfx950: each queue first waits until its engine
// finished the poster's previous post (of either kind).
void post_xfers(Poster *poster, const XferPost &post, uint32_t flag_value, hipStream_t stream);

// post_xfers(first, ...) and post_xfers(second, ...) in one kernel launch.
void post_xfers_pair(Poster *first, const XferPost &first_post, uint32_t first_flag, Poster *second,
                     const XferPost &second_post, uint32_t second_flag, hipStream_t stream);

// The reduce of zero_reduce_scatter (CU, this GPU's memory only; a Cell that calls it compiles its
// own zero_reduce.cu): out [n] = the sum over src = 0 .. R - 1, in that order and in fp32, of own
// (src == rank) or bank slot (src - rank - 1) mod R (slot_bytes apart). Slot src's piece c (pieces
// of n * elem bytes as an Xfer of `chunks`) is read once flags[src * kMaxChunks + c] >= epoch (0:
// no waiting), at system scope. dtype 0: bf16, 1: fp32. num_blocks workgroups (0: a default).
// device_epoch.word set: the epoch is the call's (DeviceEpoch) and `bank` bank 0's slots. done set
// (zero_all_reduce): once every tile of out's piece c is visible at system scope, the epoch into
// done[c], for the copy engines that send the piece on; tiles[c] (zero at the start, the call's
// join zeroes it again) counts the piece's tiles.
struct ReduceArgs {
    const void     *own;
    const void     *bank;
    void           *out;
    const uint64_t *flags;
    uint64_t        epoch;
    DeviceEpoch     device_epoch;
    uint64_t        n;
    uint64_t        slot_bytes;
    int             R, rank, chunks, dtype, num_blocks;
    uint64_t       *done;
    uint64_t       *tiles;
};
void reduce(const ReduceArgs &args, hipStream_t stream);

// Waits on `stream` until every copy of the latest post, and of the posts before it, has completed:
// their sources may be reused. The latest post must signal. gfx1250 with ROCclr's
// GPU_STREAMOPS_CP_WAIT=1 (in the environment when HIP starts and when the poster is created): the
// CP waits (one hipStreamWaitValue32 on the poster's signal, which queue 0 raises once every queue
// is done) and no wave stays resident while the copies run; else (and gfx950) a join kernel polls.
void join(Poster *poster, hipStream_t stream);

// gfx1250, the end of a call on a group's posters: waits like join on each poster, then zeroes the
// call's tile counters (counters[k], counts[k] int64 each; their polls are behind the posters'
// latest posts, so the next call's targets start from zero) and stores the call's epoch,
// max(*epoch + 1, floor), into *epoch (DeviceEpoch::word; null: none), in one kernel (a CP join's
// CP waits come first). Capturable: a poster posted or joined under CUDA graph capture leaves the
// CP join for good and numbers its posts on the device, as the host's count no longer follows them.
void join_call(const std::vector<Poster *> &posters, uint64_t *epoch, uint64_t floor,
               const std::vector<uint64_t *> &counters, const std::vector<int> &counts,
               hipStream_t stream);

// For diagnosis, without waiting on any stream: per queue, the engine's read pointer, the write
// pointer the kernels published (bytes) and the sequence number of the last signalling post the
// engine completed.
struct QueueState {
    uint64_t rptr, wptr;
    uint32_t done;
};
std::vector<QueueState> queue_state(const Poster *poster);

} // namespace primus_turbo::zero_collective
