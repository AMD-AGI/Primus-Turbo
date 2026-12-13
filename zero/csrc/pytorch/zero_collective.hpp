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
// (primus_turbo.zero.collective_gemm).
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
    // A zero_collective::Push with one entry per peer in each list. defer: kept for the next
    // post_pieces of another poster that names this one as `pair`, which launches both at once
    // (this one's first). chain: the next of one call's pushes on this poster (zero_collective.h
    // post), not waiting for the previous one's copies.
    void post_pieces(int64_t chunks, int64_t chunk_bytes, const std::vector<int64_t> &srcs,
                     const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags,
                     const std::vector<int64_t> &polls, int64_t poll_ref, bool poll_ge,
                     int64_t flag_value, int64_t blocks, const std::vector<int64_t> &order_rot,
                     bool defer, Poster *pair, bool chain = false);
    void join();
    // (engine read pointer, published write pointer, completed post) per queue; waits on nothing.
    std::vector<std::vector<int64_t>> queue_state() const;
    int64_t                           num_queues() const;
    void                              destroy();

private:
    primus_turbo::zero_collective::Poster *poster_   = nullptr;
    bool                                   deferred_ = false;
    primus_turbo::zero_collective::Push    pending_{};
    uint32_t                               pending_flag_ = 0;
};

// The Zero* GEMMs on the current stream, bf16 in and out, b [N, K]. `tile` is
// [tile_m, tile_n, tile_k, warps_m, warps_n, group_m]; the first four or five must be one of
// gemm_tiles(). bank, flags and counters are device addresses in the caller's symmetric heap
// (0: none); see collective/zero_collective.h for what each op reads and writes.

// [tile_m, tile_n, tile_k, warps_m, warps_n] of each compiled tile, the default first.
std::vector<std::vector<int64_t>> gemm_tiles();

// c [M, N] = a [M, K] @ b^T.
void gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
          const std::vector<int64_t> &tile);

// out [R * M, N] = all_gather(a [M, K]) @ b^T, the peers' rows from `bank`.
void ag_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
             int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             bool seg_swizzle, const std::vector<int64_t> &tile);

// out [M, N] = this rank's rows of reduce_scatter(a [R * M, K] @ b^T); the peers' rows go to
// `stage` [(R - 1) * M, N] (unused when R == 1), their partials of these rows come from `bank`.
void gemm_rs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
             const std::optional<at::Tensor> &stage, int64_t bank, int64_t flags, int64_t counters,
             int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             const std::vector<int64_t> &tile, int64_t first_tile = 0, int64_t num_tiles = 0);
// Several gemm_rs launches (each its tile range) as one where the architecture has it (gfx950).
void gemm_rs_multi(const std::vector<at::Tensor> &a, const std::vector<at::Tensor> &b,
                   const std::vector<at::Tensor>                &out,
                   const std::vector<std::optional<at::Tensor>> &stage,
                   const std::vector<int64_t> &bank, const std::vector<int64_t> &flags,
                   const std::vector<int64_t> &counters, int64_t epoch, int64_t num_ranks,
                   int64_t rank, const std::vector<int64_t> &chunks,
                   const std::vector<int64_t> &tile, const std::vector<int64_t> &first_tile,
                   const std::vector<int64_t> &num_tiles);

// out [M, N] = a2a(a [R * M, K]) @ b [N, R * K]^T, the peers' columns from `bank`.
void a2a_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
              int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
              bool stagger, const std::vector<int64_t> &tile);

// a [M, K] @ b [R * N, K]^T: the own columns into out [R * M, N] at row rank * M, the peers' into
// `stage` [(R - 1) * M, N] (unused when R == 1).
void gemm_a2a(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
              const std::optional<at::Tensor> &stage, int64_t counters, int64_t num_ranks,
              int64_t rank, int64_t chunks, const std::vector<int64_t> &tile,
              const std::optional<at::Tensor> &split_ws       = std::nullopt,
              const std::optional<at::Tensor> &split_counters = std::nullopt);

// dw [M, N] = a^T @ b, a [K, M], b [K, N] (bf16, unit column stride), on `split` K slices; split >
// 1 needs `workspace` (fp32, split * tiles * 65536) and `counters` (int64, one per 256 x 256 tile,
// zero). gfx950 only.
// `segments` (data pointers, each a matrix shaped and strided as a): a is their columns side by
// side. `arrival` (flags, epoch, chunks, chunk_unit, own_seg): segments still arriving
// (WgradArgs); empty: none. `seg_range` (first, count): only those segments; empty: all.
void gemm_wgrad(const at::Tensor &a, const at::Tensor &b, const at::Tensor &dw, int64_t split,
                const std::optional<at::Tensor> &workspace,
                const std::optional<at::Tensor> &counters,
                const std::vector<int64_t> &segments = {}, const std::vector<int64_t> &arrival = {},
                const std::vector<int64_t> &seg_range = {});
// zero_a2a_gemm with its wgrad (dw = wa^T wb over `segments`, split 1) in one launch: wgrad items
// [0, w_first), the GEMM's tiles, the remaining wgrad items (gfx950).
void a2a_gemm_wgrad(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
                    int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
                    bool stagger, const std::vector<int64_t> &tile, const at::Tensor &wa,
                    const at::Tensor &wb, const at::Tensor &dw,
                    const std::vector<int64_t> &segments, const std::vector<int64_t> &arrival,
                    const std::vector<int64_t> &seg_range, int64_t w_first);

// The architecture the extension is built for ("gfx1250" / "gfx950"), the most bytes one
// COPY_LINEAR moves, the KFD node of a HIP device, the SDMA engine KFD recommends for the link
// from node to peer (-1: none) and the node's number of SDMA engines.
std::string arch();
int64_t     max_copy_bytes();
int64_t     kfd_node(int64_t device);
int64_t     link_engine(int64_t node, int64_t peer);
int64_t     num_engines(int64_t node);

} // namespace primus_turbo::pytorch::zero_collective

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
