/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// ZeroEP: MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250). The GPU writes one
// SDMA COPY_LINEAR per (token, expert) row straight from the token buffer into the receiver's
// expert-contiguous region, so the received tokens feed the grouped GEMM without a permute and
// no CU moves payload bytes.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace primus_turbo::zero::ep {

constexpr int kMaxRanks   = 8;
constexpr int kMaxExperts = 1024;
constexpr int kMaxQueues  = 32;

struct Config {
    int     rank;
    int     num_ranks;
    int     num_experts;
    int     num_topk;
    int     max_tokens;
    int     num_queues;
    int64_t row_bytes;
    // Rows of one receive region; the receive buffer holds two (epoch parity).
    int64_t recv_rows;
};

class Engine;

// Bytes of the shared control block (count matrix, arrival counters, consumption slots). It must
// be zeroed, uncached device memory mapped on every rank.
size_t ctrl_bytes(int num_ranks, int num_experts);

// recv_ptrs / ctrl_ptrs: every rank's receive buffer (2 * recv_rows * row_bytes) and control block,
// as mapped in this process, indexed by rank.
Engine *create(const Config &config, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs);
void    destroy(Engine *engine);

// Epochs start at 1 and advance by one per dispatch. Receive region of epoch e: parity e & 1.
// Rows of local expert x from source s land at
//     offs[x] + sum over sources s' < s of count(s', x),   offs = exclusive prefix of group_lens.
// Enqueued on `stream`; returns before any row moves. Before writing a region the sender waits
// until every rank called consumed(e - 2).
void dispatch(Engine *engine, const int64_t *topk_idx, const void *x, int num_tokens,
              uint64_t epoch, hipStream_t stream);

// Waits on `stream` until every row of `epoch` has arrived, then writes the per-local-expert
// row counts (int64 [E / num_ranks]) and their exclusive prefix (int64 [E / num_ranks + 1]).
void wait(Engine *engine, uint64_t epoch, int64_t *group_lens, int64_t *group_offs,
          hipStream_t stream);

// Call on the stream that consumed `epoch`'s receive region, after its consumers.
void consumed(Engine *engine, uint64_t epoch, hipStream_t stream);

// Device int32: set to 1 when some epoch needed more than recv_rows rows on a receiver; the rows of
// that epoch were not written.
int *overflow_flag(Engine *engine);

} // namespace primus_turbo::zero::ep
