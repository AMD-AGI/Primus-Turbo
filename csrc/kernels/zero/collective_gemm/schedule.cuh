/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Schedules of the collective GEMMs (see gemm/schedule.cuh): the tiles in the order their pieces
// arrive or their results leave, and the waits for the peers' pieces.
#pragma once

#include "kernels/zero/collective_gemm/operand.cuh"
#include "kernels/zero/common/sync/sys_sync.cuh"
#include "kernels/zero/gemm/schedule.cuh"

namespace primus_turbo::zero_collective_gemm::gemm_tile {

// ZeroAG + GEMM: c [R * M, N] = all_gather(a) @ b^T, rank-major rows. This rank's rows come from
// `a`; rank src's land in the bank at row src * M, `chunks` pieces of M / chunks rows, piece
// (src, chunk) followed by its flag. Tiles in arrival order: the own m-blocks, then chunk 0 of
// ranks rank + 1, rank + 2, ..., chunk 1 of them, ... A peer tile waits for its piece's flag.
// seg_swizzle keeps each GROUP_M super-tile inside one arrival segment (the own rows, one chunk of
// every peer), so no group holds compute units waiting for a later chunk while an earlier one's
// tiles queue.
template <class Cfg> struct AgSchedule {
    const bf16                  *a;     // [M, K] this rank's rows
    const bf16                  *bank;  // [R * M, K] this rank's bank (with dev: bank 0)
    const uint64_t              *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t                     epoch; // the call's flag value; 0 (and no dev): no waiting
    zero_collective::DeviceEpoch dev;   // see call_epoch
    bf16                        *c;
    int                          M, N, K, R, rank, chunks, group_m;
    bool                         seg_swizzle;

    __host__ __device__ int tiles() const {
        return R * (M / Cfg::kTileM) * ceil_div(N, Cfg::kTileN);
    }

    __device__ __forceinline__ TileWork tile(int pid) const {
        const int n_blocks = ceil_div(N, Cfg::kTileN);
        const int mb_local = M / Cfg::kTileM;
        const int mb_chunk = mb_local / chunks;
        const int peers    = R - 1;
        int       lm, nb;
        if (!seg_swizzle) {
            group_mn(pid, R * mb_local, n_blocks, group_m, lm, nb);
        } else if (pid < mb_local * n_blocks) {
            group_mn(pid, mb_local, n_blocks, group_m, lm, nb);
        } else {
            const int seg_blocks = peers * mb_chunk;
            const int seg_tiles  = seg_blocks * n_blocks;
            const int r          = pid - mb_local * n_blocks;
            int       lq;
            group_mn(r % seg_tiles, seg_blocks, n_blocks, group_m, lq, nb);
            lm = mb_local + r / seg_tiles * seg_blocks + lq;
        }
        TileWork w{};
        w.own   = lm < mb_local;
        w.rank  = rank;
        int mb  = lm;
        w.chunk = 0;
        if (!w.own) {
            const int r         = lm - mb_local;
            const int per_chunk = peers * mb_chunk;
            const int q         = r % per_chunk;
            w.chunk             = r / per_chunk;
            w.rank              = (rank + 1 + q / mb_chunk) % R;
            mb                  = w.chunk * mb_chunk + q % mb_chunk;
            w.epoch             = call_epoch(epoch, dev);
        }
        w.row               = mb * Cfg::kTileM;
        const int64_t m_row = (int64_t) w.rank * M + w.row;
        w.a                 = w.own ? Operand{a + (int64_t) w.row * K, K, M - w.row}
                                    : Operand{call_bank(bank, dev, w.epoch) + m_row * K, K,
                              (int) (R * (int64_t) M - m_row)};
        w.n0                = nb * Cfg::kTileN;
        w.n_valid           = N - w.n0;
        w.c                 = c + m_row * N + w.n0;
        w.ldc               = N;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWork &w) const {
        if (w.own || w.epoch == 0)
            return;
        if (threadIdx.x == 0)
            sdma::spin_until_ge(flags, flag_slot(w.rank, w.chunk), w.epoch, "zero_ag_gemm");
        __syncthreads();
        if constexpr (!zero_arch::kGfx950)
            zero_arch::acquire_from_engines();
    }
};

// GEMM + ZeroRS: rank d's output is sum over ranks of (a @ b^T)[d * M .. (d + 1) * M). Tiles: chunk
// 0 of the rows reduced on ranks rank + 1, rank + 2, ..., chunk 1 of them, ..., then the own rows
// chunk by chunk, GROUP_M inside each chunk, so a chunk's tiles finish (and its copies start)
// before the next chunk's. Peer rows go to staging slot s (rank + 1 + s's rows), own rows to
// `out`; RsEpilogue does the rest.
template <class Cfg> struct RsSchedule {
    const bf16 *a;     // [R * M, K]
    bf16       *out;   // [M, N]
    bf16       *stage; // [(R - 1) * M, N]
    int         M, N, K, R, rank, chunks, group_m;

    __host__ __device__ int tiles() const {
        return R * (M / Cfg::kTileM) * ceil_div(N, Cfg::kTileN);
    }

    __device__ __forceinline__ TileWork tile(int pid) const {
        const int n_blocks   = ceil_div(N, Cfg::kTileN);
        const int mb_local   = M / Cfg::kTileM;
        const int mb_chunk   = mb_local / chunks;
        const int peers      = R - 1;
        const int peer_tiles = peers * mb_local * n_blocks;
        TileWork  w{};
        w.own = pid >= peer_tiles;
        int mb, nb, slot = 0;
        if (!w.own) {
            const int seg_tiles = peers * mb_chunk * n_blocks;
            int       lp;
            group_mn(pid % seg_tiles, peers * mb_chunk, n_blocks, group_m, lp, nb);
            slot    = lp / mb_chunk;
            w.chunk = pid / seg_tiles;
            mb      = w.chunk * mb_chunk + lp % mb_chunk;
            w.rank  = (rank + 1 + slot) % R;
        } else {
            const int q       = pid - peer_tiles;
            const int own_seg = mb_chunk * n_blocks;
            int       lo;
            group_mn(q % own_seg, mb_chunk, n_blocks, group_m, lo, nb);
            w.chunk = q / own_seg;
            mb      = w.chunk * mb_chunk + lo;
            w.rank  = rank;
        }
        w.row               = mb * Cfg::kTileM;
        const int64_t a_row = (int64_t) w.rank * M + w.row;
        w.a                 = {a + a_row * K, K, (int) (R * (int64_t) M - a_row)};
        w.n0                = nb * Cfg::kTileN;
        w.n_valid           = N - w.n0;
        w.c                 = w.own ? out + (int64_t) w.row * N + w.n0
                                    : stage + ((int64_t) slot * M + w.row) * N + w.n0;
        w.ldc               = N;
        return w;
    }

    // An own tile waits for the received partials in its epilogue, after its main loop.
    __device__ __forceinline__ void wait(const TileWork &) const {}
};

// ZeroA2A + GEMM: c [M, N] = A @ b^T, A's column segment src being rank src's rows of this rank
// (A2aOperand). Every tile needs every source's piece of its row chunk: tiles chunk by chunk,
// GROUP_M inside each; a tile waits for a peer's piece in its K walk, after the own segment.
template <class Cfg> struct A2aSchedule {
    const bf16 *a;    // [R * M, K] this rank's columns of every rank's rows
    const bf16 *bank; // [R * M, K]: rank src's columns of this rank's rows at row src * M (with
                      // dev: in bank 0)
    const uint64_t              *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t                     epoch; // the call's flag value; 0 (and no dev): no waiting
    zero_collective::DeviceEpoch dev;   // see call_epoch
    bf16                        *c;     // [M, N]
    int                          M, N, K, R, rank, chunks, group_m;
    bool                         stagger; // see A2aGemmArgs

    __host__ __device__ int tiles() const { return M / Cfg::kTileM * ceil_div(N, Cfg::kTileN); }

    // first row block of chunk c
    __device__ __forceinline__ int chunk_start(int c) const {
        return (c * (M / Cfg::kTileM) + chunks - 1) / chunks;
    }

    __device__ __forceinline__ TileWorkOf<A2aOperand> tile(int pid) const {
        const int              n_blocks = ceil_div(N, Cfg::kTileN);
        TileWorkOf<A2aOperand> w{};
        w.chunk         = pid / n_blocks * chunks / (M / Cfg::kTileM);
        const int start = chunk_start(w.chunk);
        int       lm, nb;
        group_mn(pid - start * n_blocks, chunk_start(w.chunk + 1) - start, n_blocks, group_m, lm,
                 nb);
        w.row            = (start + lm) * Cfg::kTileM;
        w.rank           = rank;
        w.own            = true;
        const uint64_t e = call_epoch(epoch, dev);
        w.a              = {a + ((int64_t) rank * M + w.row) * K,
                            call_bank(bank, dev, e) + (int64_t) w.row * K,
                            (int64_t) M * K,
                            K,
                            M - w.row,
                            {K, R, rank, stagger && R > 1 ? w.chunk % (R - 1) : 0},
                            w.chunk,
                            flags,
                            e};
        w.n0             = nb * Cfg::kTileN;
        w.n_valid        = N - w.n0;
        w.c              = c + (int64_t) w.row * N + w.n0;
        w.ldc            = N;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWorkOf<A2aOperand> &) const {}
};

// GEMM + ZeroA2A: C = a @ b^T [M, R * N], column block d bound for rank d. Tiles: chunk 0 of the
// columns bound for ranks rank + 1, rank + 2, ..., chunk 1 of them, ..., then the own columns chunk
// by chunk, GROUP_M inside each chunk (its tiles share A rows across the peers' columns), so a
// chunk's tiles finish (and its copies start) before the next chunk's. Peer columns go to staging
// slot s (rank + 1 + s's), own columns to out at row rank * M; GemmA2aEpilogue does the rest. A
// tile never straddles two ranks' columns: each block of N columns starts a new tile column.
template <class Cfg> struct GemmA2aSchedule {
    const bf16                  *a;     // [M, K]
    bf16                        *out;   // [R * M, N]
    bf16                        *stage; // [(R - 1) * M, N] (with dev: in bank 0, the peers pull it)
    zero_collective::DeviceEpoch dev;   // see call_epoch
    int                          M, N, K, R, rank, chunks, group_m;

    __host__ __device__ int tiles() const {
        return R * (M / Cfg::kTileM) * ceil_div(N, Cfg::kTileN);
    }

    __device__ __forceinline__ TileWork tile(int pid) const {
        const int nbr        = ceil_div(N, Cfg::kTileN); // tile columns per rank's block
        const int mb_local   = M / Cfg::kTileM;
        const int mb_chunk   = mb_local / chunks;
        const int peers      = R - 1;
        const int peer_tiles = peers * mb_local * nbr;
        TileWork  w{};
        w.own = pid >= peer_tiles;
        int lm, nb, slot = 0;
        if (!w.own) {
            const int seg_tiles = mb_chunk * peers * nbr;
            int       nq;
            group_mn(pid % seg_tiles, mb_chunk, peers * nbr, group_m, lm, nq);
            w.chunk = pid / seg_tiles;
            slot    = nq / nbr;
            nb      = nq % nbr;
            w.rank  = (rank + 1 + slot) % R;
        } else {
            const int q       = pid - peer_tiles;
            const int own_seg = mb_chunk * nbr;
            group_mn(q % own_seg, mb_chunk, nbr, group_m, lm, nb);
            w.chunk = q / own_seg;
            w.rank  = rank;
        }
        w.row        = (w.chunk * mb_chunk + lm) * Cfg::kTileM;
        w.a          = {a + (int64_t) w.row * K, K, M - w.row};
        const int nc = nb * Cfg::kTileN; // within the rank's block
        w.n0         = w.rank * N + nc;
        w.n_valid    = N - nc;
        w.c          = w.own ? out + ((int64_t) rank * M + w.row) * N + nc
                             : call_bank(stage, dev, call_epoch(0, dev)) + ((int64_t) slot * M + w.row) * N +
                          nc;
        w.ldc        = N;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWork &) const {}
};

} // namespace primus_turbo::zero_collective_gemm::gemm_tile
