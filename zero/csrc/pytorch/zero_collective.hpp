/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#if defined(PRIMUS_TURBO_GFX1250) || defined(PRIMUS_TURBO_GFX950)

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "collective/zero_collective.h"

namespace primus_turbo::pytorch::zero_collective {

// Posts the SDMA pushes of the Zero* collective GEMMs on the current stream; the buffers and flags
// it copies between are allocated and mapped by the caller
// (primus_zero.collective_gemm).
class Poster {
public:
    Poster(const std::string &owner, int64_t num_queues, int64_t first_engine);
    // Queue i on SDMA engine engines[i] (gfx950: even engines; the link's, see link_engine).
    Poster(const std::string &owner, const std::vector<int64_t> &engines);
    ~Poster();

    // Piece c of peer j from src + j * src_peer_stride + c * chunk_bytes, gated on counters
    // (0: none) reaching counter_target.
    void post(int64_t chunks, int64_t src, int64_t src_peer_stride, int64_t chunk_bytes,
              const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags, int64_t counters,
              int64_t counter_target, int64_t flag_value);
    // A zero_collective::Push with one entry per peer in each list (epoch_word, bank_bytes,
    // epoch_floor: its DeviceEpoch; 0: none). defer: kept for the next
    // post_pieces of another poster that names this one as `pair`, which launches both at once
    // (this one's first). chain: the next of one call's pushes on this poster (zero_collective.h
    // post), not waiting for the previous one's copies. signal = false: no completion signal for
    // join (zero_collective.h post), for one call's pushes before its last; on its own only.
    void post_pieces(int64_t chunks, int64_t chunk_bytes, const std::vector<int64_t> &srcs,
                     const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags,
                     const std::vector<int64_t> &polls, int64_t poll_ref, bool poll_ge,
                     int64_t flag_value, int64_t blocks, const std::vector<int64_t> &order_rot,
                     bool defer, Poster *pair, bool chain = false, bool signal = true,
                     int64_t epoch_word = 0, int64_t bank_bytes = 0, int64_t epoch_floor = 0);
    // A zero_collective::XferPost; each xfer is [src, dst, bytes, poll, poll_stride, nocopy,
    // fence...]. defer / pair as in post_pieces (an xfer post pairs with a deferred xfer post).
    void post_xfers(int64_t chunks, const std::vector<std::vector<int64_t>> &xfers,
                    int64_t poll_ref, bool poll_ge, int64_t flag_value, bool defer, Poster *pair,
                    int64_t epoch_word = 0, int64_t bank_bytes = 0, int64_t epoch_floor = 0);
    void join();
    // (engine read pointer, published write pointer, completed post) per queue; waits on nothing.
    std::vector<std::vector<int64_t>> queue_state() const;
    int64_t                           num_queues() const;
    void                              destroy();

private:
    friend void join_call(const std::vector<Poster *> &, int64_t, int64_t,
                          const std::vector<int64_t> &, const std::vector<int64_t> &);
    primus_turbo::zero_collective::Poster  *poster_   = nullptr;
    bool                                    deferred_ = false;
    primus_turbo::zero_collective::Push     pending_{};
    uint32_t                                pending_flag_   = 0;
    bool                                    deferred_xfers_ = false;
    primus_turbo::zero_collective::XferPost pending_xfers_{};
};

// gfx1250: the end of a call on the current stream (zero_collective::join_call); counters[k]: the
// address of counts[k] int64 tile counters.
void join_call(const std::vector<Poster *> &posters, int64_t epoch_word, int64_t epoch_floor,
               const std::vector<int64_t> &counters, const std::vector<int64_t> &counts);

// zero_reduce_scatter's reduce on the current stream: out (bf16 or fp32, n elements) = the sum of
// the own rows at `own` and the bank slots (see zero_collective::ReduceArgs; epoch_word,
// bank_bytes, epoch_floor: its device_epoch, 0: none; done, tiles: zero_all_reduce's piece flags
// and tile counters, 0: none).
void reduce(int64_t own, int64_t bank, const at::Tensor &out, int64_t flags, int64_t epoch,
            int64_t slot_bytes, int64_t num_ranks, int64_t rank, int64_t chunks, int64_t num_blocks,
            int64_t epoch_word = 0, int64_t bank_bytes = 0, int64_t epoch_floor = 0,
            int64_t done = 0, int64_t tiles = 0);

// The architecture the extension is built for ("gfx1250" / "gfx950"), the most bytes one
// COPY_LINEAR moves, the KFD node of a HIP device, the SDMA engine KFD recommends for the link
// from node to peer (-1: none) and the node's number of SDMA engines.
std::string arch();
int64_t     max_copy_bytes();
int64_t     kfd_node(int64_t device);
int64_t     link_engine(int64_t node, int64_t peer);
int64_t     num_engines(int64_t node);
// gfx1250: the queues of the SDMA queue registry's lane for `owner` on the current device;
// gfx950: 16 (no lanes).
int64_t lane_queues(const std::string &owner);

} // namespace primus_turbo::pytorch::zero_collective

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
