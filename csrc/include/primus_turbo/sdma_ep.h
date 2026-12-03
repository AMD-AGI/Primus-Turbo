/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250): the GPU writes one SDMA
// COPY_LINEAR per (token, expert) row straight from the token buffer into the receiver's
// expert-contiguous region, so the received tokens feed the grouped GEMM without a permute and
// no CU moves payload bytes.
//
// Combine (optional) returns the expert outputs: each rank sums the prob-weighted outputs of its
// local experts per (source token), and the copy engines move those partial rows to the source
// ranks in large blocks; the source adds the partials of the ranks its token went to.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace primus_turbo::sdma_ep {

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
    // Keep what combine needs (bf16 rows only).
    bool combine;
};

class Engine;

// Bytes of the shared control block (count matrix, arrival counters, consumption slots, and with
// combine the routing metadata of both parities). It must be zeroed, uncached device memory
// mapped on every rank.
size_t ctrl_bytes(int num_ranks, int num_experts, int max_tokens, int num_topk, bool combine);

// recv_ptrs / ctrl_ptrs: every rank's receive buffer (2 * recv_rows * row_bytes) and control block,
// as mapped in this process, indexed by rank. With combine: crecv_ptrs, every rank's combine
// receive buffer (2 * num_ranks * max_tokens rows, uncached), and part, this rank's partial-row
// buffer (2 * num_ranks * max_tokens rows); otherwise nullptr and 0.
Engine *create(const Config &config, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs,
               const uint64_t *crecv_ptrs, uint64_t part);
void    destroy(Engine *engine);

// Epochs start at 1 and advance by one per dispatch. Receive region of epoch e: parity e & 1.
// Rows of local expert x from source s land at
//     offs[x] + sum over sources s' < s of count(s', x),   offs = exclusive prefix of group_lens.
// Enqueued on `stream`; returns before any row moves. Before writing a region the sender waits
// until every rank called consumed(e - 2). probs (fp32 [num_tokens][num_topk]) is required with
// combine and ignored without.
void dispatch(Engine *engine, const int64_t *topk_idx, const float *probs, const void *x,
              int num_tokens, uint64_t epoch, hipStream_t stream);

// Waits on `stream` until every row of `epoch` has arrived, then writes the per-local-expert
// row counts (int64 [E / num_ranks]) and their exclusive prefix (int64 [E / num_ranks + 1]).
void wait(Engine *engine, uint64_t epoch, int64_t *group_lens, int64_t *group_offs,
          hipStream_t stream);

// Combine of `epoch` (every epoch is combined, in order, after its wait): y (bf16, one row per
// received row of the epoch, at least group_offs[-1] rows) holds the expert outputs; writes
// out[t] = sum over k of probs[t][k] * (expert output of row (t, k)) for this rank's num_tokens
// tokens of the epoch (bf16 [num_tokens][hidden]; zero for a token without experts). Waits on
// `stream` for the partial rows of every rank. Its buffers of parity e & 1 are free because the
// dispatch of e waited for every rank's consumed(e - 2).
void combine(Engine *engine, const void *y, uint64_t epoch, int num_tokens, void *out,
             hipStream_t stream);

// Call on the stream that consumed `epoch`'s receive region, after its consumers (and with
// combine after combine(epoch)).
void consumed(Engine *engine, uint64_t epoch, hipStream_t stream);

// Device int32: set to 1 when some epoch needed more than recv_rows rows on a receiver; the rows of
// that epoch were not written.
int *overflow_flag(Engine *engine);

} // namespace primus_turbo::sdma_ep
