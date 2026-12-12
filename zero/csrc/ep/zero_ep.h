/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// ZeroEP: MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250). Zero: no CU moves a
// row between ranks, the copy engines do. The CUs still route the tokens, write the SDMA packets,
// wait for the arrivals and sum the combine partials (the name is unrelated to DeepSpeed's ZeRO).
//
// The GPU writes one SDMA COPY_LINEAR per (token, expert) row straight from the token buffer into
// the receiver's expert-contiguous region, so the received tokens feed the grouped GEMM without a
// permute. With combine (16-byte rows) a token's row goes to each other rank once and the receiver
// copies it into the token's other rows; those copies and a rank's rows to itself run on the CUs.
//
// Combine (optional) returns the expert outputs: each rank sums the prob-weighted outputs of its
// local experts per (source token), and the copy engines move those partial rows to the source
// ranks in large blocks; the source adds the partials of the ranks its token went to.
//
// Backward: the gradient of combine is a replay (a dispatch over the routing of an earlier one),
// the gradient of dispatch a combine of that replay's epoch, which also returns the gradients of
// the permuted probs.
//
// The rows land in payload slots of `capacity` rows and the routing lives in routing slots; the
// caller holds a slot until its readers are done and releases it, so any number of dispatches can
// be in flight (several layers and micro-batches under pipeline parallelism).
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace primus_turbo::zero_ep {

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
    // Rows of one payload slot: the most one dispatch or replay may deliver to a rank.
    int64_t capacity;
    // Keep what combine needs (bf16 rows only).
    bool combine;
    // The payload slots only stage the rows (needs combine): wait copies every received row into
    // the caller's buffer, and a rank's rows to itself go there from x at the wait, not into the
    // slot at the dispatch or replay.
    bool buffered;
};

// A slot and the generation an operation uses it at. Generations count the uses of a slot from 1;
// every rank must use the same slots at the same generations in the same order.
struct Slot {
    int      index;
    uint64_t gen;
};

class Engine;

// Bytes of one routing slot's shared block (count matrix, release words and, with combine, the
// token counts and routing metadata), of one payload slot's signals (arrival counters and release
// words), and of the combine control words (combine arrivals, finished combines). All of them
// must be zeroed, uncached device memory mapped on every rank.
size_t routing_slot_bytes(int num_ranks, int num_experts, int max_tokens, int num_topk,
                          bool combine);
size_t payload_signal_bytes();
size_t combine_ctrl_bytes();

// With combine: crecv_ptrs, every rank's combine receive buffer (2 * num_ranks * max_tokens rows
// then 2 * num_ranks * max_tokens * num_topk fp32, uncached), cctrl_ptrs, every rank's combine
// control words, and part, this rank's partial buffer (the size of a combine receive buffer);
// otherwise nullptr, nullptr and 0. Pointers are as mapped in this process, indexed by rank.
// The engines of a device share its SDMA queues, so all of them must be driven from one stream.
// ROCr's SDMA copies run on the same hardware engines; one waiting on its stream polls its engine
// and slows the queue there, so run with HSA_ENABLE_SDMA=0 (ROCr copies with kernels).
Engine *create(const Config &config, const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs,
               uint64_t part);
void    destroy(Engine *engine);

// Append `count` slots, numbered on from the current ones. Routing: ctrl_ptrs[g] holds rank g's
// shared blocks of the new slots, routing_slot_bytes apart. Payload: recv_ptrs[g] their rows
// (capacity * row_bytes apart) and signal_ptrs[g] their signals (payload_signal_bytes apart) on
// rank g. reset_payload_slots (no operation in flight) drops every payload slot and sets the
// capacity of the next ones.
void add_routing_slots(Engine *engine, int count, const uint64_t *ctrl_ptrs);
void add_payload_slots(Engine *engine, int count, const uint64_t *recv_ptrs,
                       const uint64_t *signal_ptrs);
void reset_payload_slots(Engine *engine, int64_t capacity);
int  num_routing_slots(const Engine *engine);
int  num_payload_slots(const Engine *engine);

// Epochs increase with every dispatch and replay (below 2^32). A dispatch takes the next
// generation of a routing slot (its counts, token lists and combine metadata) and of a payload
// slot (where its rows land). Rows of local expert x from source s land at
//     offs[x] + sum over sources s' < s of count(s', x),   offs = exclusive prefix of group_lens.
// Enqueued on `stream`; returns before any row moves. Before writing either slot the senders wait
// until every rank released its previous generation. probs (fp32 [num_tokens][num_topk]) is
// required with combine and ignored without. If some rank would receive more than capacity rows,
// no rank sends any: wait reports zero rows, combine returns zeros and overflow_flag is set.
void dispatch(Engine *engine, Slot routing, Slot payload, const int64_t *topk_idx,
              const float *probs, const void *x, int num_tokens, uint64_t epoch,
              hipStream_t stream);

// Moves the rows of x ([T][hidden], T of the dispatch route_epoch whose routing slot this is)
// along that dispatch's routing into the next generation of `payload`: every received row lands
// where the dispatch put the same (token, k). Any unreleased dispatch can be replayed.
void replay(Engine *engine, Slot routing, Slot payload, const void *x, int num_tokens,
            uint64_t epoch, uint64_t route_epoch, hipStream_t stream);

// Waits on `stream` until every row of `epoch` (routed by route_epoch: the epoch itself for a
// dispatch) has arrived in `payload`, then writes the per-local-expert row counts (int64
// [E / num_ranks]) and their exclusive prefix (int64 [E / num_ranks + 1]). Buffered: also copies
// the rows into out ([group_offs[-1]][row], laid out as the payload slot) as they land, and this
// rank's rows to itself from x, the rows of the dispatch or replay `epoch`; the payload slot may be
// released right after. Otherwise out and x are nullptr.
void wait(Engine *engine, Slot routing, Slot payload, uint64_t epoch, uint64_t route_epoch,
          int64_t *group_lens, int64_t *group_offs, void *out, const void *x, hipStream_t stream);

// After the dispatch route_epoch on `stream`: writes its group_lens and group_offs as wait does,
// without waiting for the rows (every rank's counts are in once the dispatch kernel is done), so
// that the host can size a buffered wait's out.
void counts(Engine *engine, Slot routing, uint64_t route_epoch, int64_t *group_lens,
            int64_t *group_offs, hipStream_t stream);

// After wait of the dispatch route_epoch: out[row] = the prob of the (token, k) received at row
// (fp32; rows past group_offs[-1] are left alone).
void permuted_probs(Engine *engine, Slot routing, uint64_t route_epoch, float *out,
                    hipStream_t stream);

// Combine number seq (1, 2, ... in issue order, after the wait of what it combines) over the
// routing of route_epoch: y (bf16, one row per received row, at least group_offs[-1] rows) holds
// the expert outputs; writes out[t] = sum over k of w[t][k] * (y row of (t, k)) for this rank's
// num_tokens tokens of route_epoch (bf16 [num_tokens][hidden]; zero for a token without experts),
// with w the dispatch's probs if weighted and 1 otherwise. With grad_permuted_probs (fp32, one per
// received row) also writes grad_probs[t][k] = grad_permuted_probs[row of (t, k)] (fp32
// [num_tokens][topk], zero for k without an expert). Waits on `stream` for the partials of every
// rank.
void combine(Engine *engine, Slot routing, uint64_t route_epoch, uint64_t seq, const void *y,
             int num_tokens, void *out, bool weighted, const float *grad_permuted_probs,
             float *grad_probs, hipStream_t stream);

// combine in two halves, so other work on the stream can run while the copies are in flight:
// combine_post reduces y and queues the copies; combine_final (same seq, before the next
// combine_post) waits for every rank's partials and writes out (and grad_probs, which needs
// grad_permuted_probs at combine_post). Combine seq reuses the buffers of seq - 2 once every rank
// finished that one.
void combine_post(Engine *engine, Slot routing, uint64_t route_epoch, uint64_t seq, const void *y,
                  bool weighted, const float *grad_permuted_probs, hipStream_t stream);
void combine_final(Engine *engine, Slot routing, uint64_t route_epoch, uint64_t seq, int num_tokens,
                   void *out, float *grad_probs, hipStream_t stream);

// Release the current generation of slots, on the stream of their last reader (a routing slot:
// after the last replay, wait and combine over it; a payload slot: after every reader of its
// rows). The other ranks may then write them again.
void release(Engine *engine, const Slot *routing, int num_routing, const Slot *payload,
             int num_payload, hipStream_t stream);

// Device int32: set to 1 when some epoch needed more than capacity rows on a receiver; no row of
// that epoch was written.
int *overflow_flag(Engine *engine);

} // namespace primus_turbo::zero_ep
