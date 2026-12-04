/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250): the GPU writes one SDMA
// COPY_LINEAR per (token, expert) row straight from the token buffer into the receiver's
// expert-contiguous region, so the received tokens feed the grouped GEMM without a permute. With
// combine (16-byte rows) a token's row goes to each other rank once and the receiver copies it into
// the token's other rows; those copies and a rank's rows to itself run on the CUs.
//
// Combine (optional) returns the expert outputs: each rank sums the prob-weighted outputs of its
// local experts per (source token), and the copy engines move those partial rows to the source
// ranks in large blocks; the source adds the partials of the ranks its token went to.
//
// Backward: the gradient of combine is a replay (a dispatch over the routing of an earlier one),
// the gradient of dispatch a combine of that replay's epoch, which also returns the gradients of
// the permuted probs.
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
// receive buffer (2 * num_ranks * max_tokens rows then 2 * num_ranks * max_tokens * num_topk fp32,
// uncached), and part, this rank's partial buffer (the same size); otherwise nullptr and 0.
// The engines of a device share its SDMA queues, so all of them must be driven from one stream.
// ROCr's SDMA copies run on the same hardware engines; one waiting on its stream polls its engine
// and slows the queue there, so run with HSA_ENABLE_SDMA=0 (ROCr copies with kernels).
Engine *create(const Config &config, const uint64_t *recv_ptrs, const uint64_t *ctrl_ptrs,
               const uint64_t *crecv_ptrs, uint64_t part);
void    destroy(Engine *engine);

// Epochs start at 1 and advance by one per dispatch or replay. Receive region of epoch e: parity
// e & 1. Rows of local expert x from source s land at
//     offs[x] + sum over sources s' < s of count(s', x),   offs = exclusive prefix of group_lens.
// Enqueued on `stream`; returns before any row moves. Before writing a region the sender waits
// until every rank called consumed(e - 2). probs (fp32 [num_tokens][num_topk]) is required with
// combine and ignored without.
void dispatch(Engine *engine, const int64_t *topk_idx, const float *probs, const void *x,
              int num_tokens, uint64_t epoch, hipStream_t stream);

// Epoch route_epoch + 1 moves the rows of x ([T][hidden] of the dispatch route_epoch, the latest
// one, not consumed yet) along that dispatch's routing: every received row lands where the
// dispatch put the same (token, k).
void replay(Engine *engine, const void *x, uint64_t epoch, uint64_t route_epoch,
            hipStream_t stream);

// Waits on `stream` until every row of `epoch` (routed by route_epoch: the epoch itself for a
// dispatch) has arrived, then writes the per-local-expert row counts (int64 [E / num_ranks]) and
// their exclusive prefix (int64 [E / num_ranks + 1]).
void wait(Engine *engine, uint64_t epoch, uint64_t route_epoch, int64_t *group_lens,
          int64_t *group_offs, hipStream_t stream);

// After wait(epoch) of a dispatch: out[row] = the prob of the (token, k) received at row (fp32;
// rows past group_offs[-1] are left alone).
void permuted_probs(Engine *engine, uint64_t epoch, float *out, hipStream_t stream);

// Combine of `epoch` (every epoch is combined once, in order, after its wait) over the routing of
// route_epoch: y (bf16, one row per received row, at least group_offs[-1] rows) holds the expert
// outputs; writes out[t] = sum over k of w[t][k] * (y row of (t, k)) for this rank's num_tokens
// tokens of route_epoch (bf16 [num_tokens][hidden]; zero for a token without experts), with w the
// dispatch's probs if weighted and 1 otherwise. With grad_permuted_probs (fp32, one per received
// row) also writes grad_probs[t][k] = grad_permuted_probs[row of (t, k)] (fp32 [num_tokens][topk],
// zero for k without an expert). Waits on `stream` for the partials of every rank.
void combine(Engine *engine, const void *y, uint64_t epoch, uint64_t route_epoch, int num_tokens,
             void *out, bool weighted, const float *grad_permuted_probs, float *grad_probs,
             hipStream_t stream);

// combine in two halves, so other work on the stream can run while the copies are in flight:
// combine_post reduces y and queues the copies; combine_final (same epoch and route_epoch, next
// on the engine) waits for every rank's partials and writes out (and grad_probs, which needs
// grad_permuted_probs at combine_post).
void combine_post(Engine *engine, const void *y, uint64_t epoch, uint64_t route_epoch,
                  bool weighted, const float *grad_permuted_probs, hipStream_t stream);
void combine_final(Engine *engine, uint64_t epoch, uint64_t route_epoch, int num_tokens, void *out,
                   float *grad_probs, hipStream_t stream);

// Call on the stream that consumed `epoch`'s receive region, after its consumers (and with
// combine after combine(epoch)). Covers every earlier epoch too; a dispatch's routing stays valid
// for replays until it is consumed.
void consumed(Engine *engine, uint64_t epoch, hipStream_t stream);

// Device int32: set to 1 when some epoch needed more than recv_rows rows on a receiver; the rows of
// that epoch were not written.
int *overflow_flag(Engine *engine);

// Streaming, for the dispatches and replays after it (default off): the engines post the local
// experts in order and, once a receiver has every source's rows of local experts [k * group,
// (k + 1) * group) of epoch e, its expert flag [e & 1][k] reaches expert_flag_target(e), so a
// consumer can start on them before wait. No dedup and no CU copy of this rank's own rows. wait is
// still needed (for the combine metadata and the order of epochs), but can run after the consumer;
// counts (same arguments as wait) writes group_lens / offs as soon as every source's counts are
// known, without waiting for the rows.
void      set_stream(Engine *engine, bool on, int group);
void      counts(Engine *engine, uint64_t epoch, uint64_t route_epoch, int64_t *group_lens,
                 int64_t *group_offs, hipStream_t stream);
uint64_t *expert_flags(Engine *engine); // device uint64 [2][num_experts / num_ranks], this rank's
uint64_t  expert_flag_target(Engine *engine, uint64_t epoch);

} // namespace primus_turbo::sdma_ep
