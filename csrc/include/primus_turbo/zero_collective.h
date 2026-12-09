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

} // namespace primus_turbo::zero_collective
