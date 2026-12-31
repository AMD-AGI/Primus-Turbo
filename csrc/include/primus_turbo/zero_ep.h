/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// ZeroEP: MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250, gfx950). Zero: no CU
// moves a row between ranks, the copy engines do. The CUs still route the tokens, write the SDMA
// packets, wait for the arrivals and sum the combine partials (the name is unrelated to DeepSpeed's
// ZeRO).
//
// The GPU writes one SDMA COPY_LINEAR per (token, other rank) row straight from the token buffer
// into the receiver's staging buffer; the receiver's wait copies each row as
// it lands into every row of the token in the caller's expert-contiguous buffer, and a rank's rows
// to itself straight from the token buffer, so the received tokens feed the grouped GEMM without a
// permute. Those copies run on the CUs.
//
// Combine returns the expert outputs: each rank sums the prob-weighted outputs of its
// local experts per (source token), and the copy engines move those partial rows to the source
// ranks in large blocks; the source adds the partials of the ranks its token went to.
//
// Backward: the gradient of combine is a replay (a dispatch over the routing of an earlier one),
// the gradient of dispatch a combine of that replay's epoch, which also returns the gradients of
// the permuted probs.
//
// The rows land in staging buffers of `capacity` rows and the routing lives in routing buffers; the
// caller releases a staging buffer right after the wait and a routing buffer after the backward, so
// any number of dispatches can be in flight (several layers and micro-batches under pipeline
// parallelism).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

namespace primus_turbo::zero_ep {

constexpr int kMaxRanks   = 8;
constexpr int kMaxExperts = 1024;
constexpr int kMaxQueues  = 32;
constexpr int kMaxChunks  = 8; // chunks of a placed dispatch or replay

struct Config {
    int     rank;
    int     num_ranks;
    int     num_experts;
    int     num_topk;
    int     max_tokens;
    int     num_queues;
    int64_t row_bytes; // a multiple of 16; combine needs bf16 rows
    // Rows of one staging buffer: the most one dispatch or replay may deliver to a rank.
    int64_t capacity;
    // The process group; on gfx1250 the engines of one group share their queues (and post in one
    // stream order), other groups get their own.
    std::string group;
};

// A buffer and the generation an operation uses it at. Generations count the uses of a buffer from
// 1; every rank must use the same buffers at the same generations in the same order.
struct Buffer {
    int      index;
    uint64_t gen;
};

class Engine;

// Bytes of one routing buffer's shared block (count matrix, release words, token counts and routing
// metadata), of one staging buffer's signals (arrival counters and release words), and of the
// combine control words (combine arrivals, finished combines). All of them must be zeroed, uncached
// device memory mapped on every rank.
size_t routing_buffer_bytes(int num_ranks, int num_experts, int max_tokens, int num_topk);
size_t staging_signal_bytes();
size_t combine_ctrl_bytes();

// crecv_ptrs: every rank's combine receive buffer (2 * num_ranks * max_tokens rows then
// 2 * num_ranks * max_tokens * num_topk fp32, uncached); cctrl_ptrs: every rank's combine control
// words; part: this rank's partial buffer (the size of a combine receive buffer; uncached where
// rows_uncached()); kfd_nodes: every rank's kfd_node() (gfx950 picks each link's engine from them).
// Pointers are as mapped in this process, indexed by rank.
// Queues: on gfx1250 num_queues queues, queue i on SDMA engine i % 16 (a lease of the queue
// registry), each sending to every rank; on gfx950 num_queues per other rank, on the even engine
// KFD recommends for the link to it (one engine fills a link, and a kernel's doorbell does not
// start the queues of odd engines). The engines of a device (gfx1250: of a process group) share
// their SDMA queues; posts on another stream wait for the last one's work (gfx1250), gfx950 needs
// one stream. ROCr's SDMA copies run on the same hardware engines (and on gfx950 take some of the
// few user queues KFD gives each engine); one waiting on its stream polls its engine and slows the
// queue there, so run with HSA_ENABLE_SDMA=0 (ROCr copies with kernels).
Engine *create(const Config &config, const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs,
               uint64_t part, const int *kfd_nodes);
void    destroy(Engine *engine);

// The KFD topology node of HIP device `device` and the architecture of this build ("gfx1250" or
// "gfx950").
int         kfd_node(int device);
const char *arch();
// Whether the staging rows and the combine partial buffer must be uncached: on gfx950 the SDMA
// engines read and write memory, not the L2 of each of the 8 XCDs, so a CU must not read a stale
// line of a staging row the engine rewrote, nor leave a partial row in an L2 the engine skips.
bool rows_uncached();
// The SDMA queues ZeroEP may have at once on the current device: the size of the "ep" lane of the
// gfx1250 queue registry (PRIMUS_TURBO_ZERO_SDMA_LANES), the most an Engine uses on gfx950.
int lane_queues();

// Append `count` buffers, numbered on from the current ones. Routing: ctrl_ptrs[g] holds rank g's
// shared blocks of the new buffers, routing_buffer_bytes apart. Staging: rows_ptrs[g] their rows
// (capacity * row_bytes apart) and signal_ptrs[g] their signals (staging_signal_bytes apart) on
// rank g. reset_staging_buffers (no operation in flight) drops every staging buffer and sets the
// capacity of the next ones.
void add_routing_buffers(Engine *engine, int count, const uint64_t *ctrl_ptrs);
void add_staging_buffers(Engine *engine, int count, const uint64_t *rows_ptrs,
                         const uint64_t *signal_ptrs);
void reset_staging_buffers(Engine *engine, int64_t capacity);
int  num_routing_buffers(const Engine *engine);
int  num_staging_buffers(const Engine *engine);

// Epochs increase with every dispatch and replay (below 2^32). A dispatch takes the next
// generation of a routing buffer (its counts, token lists and combine metadata) and of a staging
// buffer (where its rows land). Rows of local expert x from source s go to
//     offs[x] + sum over sources s' < s of count(s', x),   offs = exclusive prefix of group_lens.
// Enqueued on `stream`; returns before any row moves. Before writing either buffer the senders wait
// until every rank released its previous generation. probs: fp32 [num_tokens][num_topk]. x stays
// in use until the wait of this epoch (it copies this rank's rows to itself). If some rank would
// receive more than capacity rows, no rank sends any: wait reports zero rows, combine returns zeros
// and overflow_flag is set.
// chunks > 0 (gfx1250, at most kMaxChunks): a placed dispatch (see placed_layout); its rows from
// this rank to itself go by a CU copy on `stream`, as a replay's with cu_local.
void dispatch(Engine *engine, Buffer routing, Buffer staging, const int64_t *topk_idx,
              const float *probs, const void *x, int num_tokens, uint64_t epoch, hipStream_t stream,
              int chunks = 0);

// Moves the rows of x ([T][hidden], T of the dispatch route_epoch whose routing buffer this is)
// along that dispatch's routing into the next generation of `staging`: its wait puts every row
// where the dispatch's put the same (token, k). Any unreleased dispatch can be replayed. chunks >
// 0: a placed replay (of a placed dispatch or not). With cu_local its rows from this rank to
// itself go by a CU copy on `stream` (time on the stream, for less on the copy engines: for a
// replay a GEMM is gated on); without, on the copy engines like the others.
void replay(Engine *engine, Buffer routing, Buffer staging, const void *x, int num_tokens,
            uint64_t epoch, uint64_t route_epoch, hipStream_t stream, int chunks = 0,
            bool cu_local = true);

// Waits on `stream` until every row of `epoch` (routed by route_epoch: the epoch itself for a
// dispatch) has arrived in `staging` and writes the per-local-expert row counts (int64
// [E / num_ranks]) and their exclusive prefix (int64 [E / num_ranks + 1]). Copies the rows into
// out ([group_offs[-1]][row], 16-byte aligned, at the rows above) as they land, and this rank's
// rows to itself from x (16-byte aligned), the rows of the dispatch or replay `epoch`; the staging
// buffer may be released right after.
void wait(Engine *engine, Buffer routing, Buffer staging, uint64_t epoch, uint64_t route_epoch,
          int64_t *group_lens, int64_t *group_offs, void *out, const void *x, hipStream_t stream);

// The rows the dispatch route_epoch delivers to this rank (group_offs[-1] of its wait; 0 after an
// overflow), for the host to size the wait's out: blocks the host until the dispatch kernel has
// every rank's counts, long before its rows, and does not sync any stream.
int64_t received_rows(Engine *engine, Buffer routing, uint64_t route_epoch);

// After wait of the dispatch route_epoch: out[row] = the prob of the (token, k) received at row
// (fp32; rows past group_offs[-1] are left alone).
void permuted_probs(Engine *engine, Buffer routing, uint64_t route_epoch, float *out,
                    hipStream_t stream);

// Combine number seq (1, 2, ... in issue order, after the wait of what it combines) over the
// routing of route_epoch: y (bf16, one row per received row, at least group_offs[-1] rows) holds
// the expert outputs; writes out[t] = sum over k of w[t][k] * (y row of (t, k)) for this rank's
// num_tokens tokens of route_epoch (bf16 [num_tokens][hidden]; zero for a token without experts),
// with w the dispatch's probs if weighted and 1 otherwise. With grad_permuted_probs (fp32, one per
// received row) also writes grad_probs[t][k] = grad_permuted_probs[row of (t, k)] (fp32
// [num_tokens][topk], zero for k without an expert). Waits on `stream` for the partials of every
// rank.
void combine(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq, const void *y,
             int num_tokens, void *out, bool weighted, const float *grad_permuted_probs,
             float *grad_probs, hipStream_t stream);

// combine in two halves, so other work on the stream can run while the copies are in flight:
// combine_post reduces y and queues the copies; combine_final (same seq, before the next
// combine_post) waits for every rank's partials and writes out (and grad_probs, which needs
// grad_permuted_probs at combine_post). Combine seq reuses the buffers of seq - 2 once every rank
// finished that one.
void combine_post(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq, const void *y,
                  bool weighted, const float *grad_permuted_probs, hipStream_t stream);
void combine_final(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                   int num_tokens, void *out, float *grad_probs, hipStream_t stream);

// Placed transfers (gfx1250), for a grouped GEMM that reads the received rows where they land and
// writes its outputs where the copy engines take them from. A placed dispatch or replay sends
// every (token, k)'s row straight to its row in the receiver's staging buffer, at the rows above
// (wait is not used): the staging rows are the GEMM's A. Each receiver's local experts are cut into
// `chunks` ranges of about equal rows, the same on every rank; as each arrives, every (source,
// queue) writes the generation into the staging buffer's chunk word (source, chunk, queue): uint64
// [kMaxRanks][kMaxChunks][kMaxQueues] at staging_chunk_offset() of its signals here. A GEMM m-block
// of chunk c may read its rows once those words of chunk c (every source, the first num_queues
// queues) hold the generation.
size_t staging_chunk_offset();

// After a placed dispatch route_epoch (enqueued after it, does not wait for any row): group_lens
// and group_offs as wait writes them, the GEMM's m-blocks of the rows here in row order, tiles
// (int32 [max_tiles][4]: local expert, first row, rows (at most 256), chunk), and info (int32
// [2]: m-blocks, rows; zero after an overflow). max_tiles >= capacity / 256 + E / num_ranks.
void placed_layout(Engine *engine, Buffer routing, uint64_t route_epoch, int chunks,
                   int64_t *group_lens, int64_t *group_offs, int32_t *tiles, int32_t *info,
                   int max_tiles, hipStream_t stream);

// Waits on `stream` until every row (and, for a dispatch, the routing metadata) of the placed
// dispatch or replay `epoch` arrived in `staging`; the staging buffer may be released after its
// last reader. For a dispatch, also writes per row here its prob (permuted_probs, fp32) and its
// source << 27 | token * topk + k (inv, int32; a placed combine needs it), each if given.
void placed_join(Engine *engine, Buffer routing, Buffer staging, uint64_t epoch,
                 uint64_t route_epoch, float *permuted_probs, int32_t *inv, hipStream_t stream);

// Every rank's slot buffer (2 * max_tokens * topk rows, uncached where rows_uncached()), for the
// placed combines.
void set_slot_buffers(Engine *engine, const uint64_t *slot_ptrs);

// Placed combine seq (numbered with the combines above), the copies of y (bf16, a row per row
// here, in the layout of placed_layout over route_epoch) back to the sources: every m-block of
// tiles / info once counters[j] (int64 [max_tiles]; the GEMM writing y adds 1 per n-block of
// m-block j, at system scope, after its stores) reaches target; the counters are zeroed here, so
// that GEMM runs after this on the stream. counters null: y is complete. inv from placed_join.
// With grad_permuted_probs (fp32 per row here) placed_combine_final also returns grad_probs.
void placed_combine_post(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                         const void *y, const int32_t *tiles, const int32_t *info,
                         int64_t *counters, uint32_t target, const int32_t *inv,
                         const float *grad_permuted_probs, hipStream_t stream);
// out[t] = sum over k of w[t][k] * (expert output of (t, k)), w the dispatch's probs if weighted
// and 1 otherwise; grad_probs as combine's. y is the post's: the outputs of this rank's experts
// for its own tokens are read from it, never copied.
void placed_combine_final(Engine *engine, Buffer routing, uint64_t route_epoch, uint64_t seq,
                          const void *y, int num_tokens, void *out, bool weighted,
                          float *grad_probs, hipStream_t stream);

// Release the current generation of buffers, on the stream of their last reader (a routing buffer:
// after the last replay, wait and combine over it; a staging buffer: after its wait). The other
// ranks may then write them again.
void release(Engine *engine, const Buffer *routing, int num_routing, const Buffer *staging,
             int num_staging, hipStream_t stream);

// Device int32: set to 1 when some epoch needed more than capacity rows on a receiver; no row of
// that epoch was written.
int *overflow_flag(Engine *engine);

} // namespace primus_turbo::zero_ep
