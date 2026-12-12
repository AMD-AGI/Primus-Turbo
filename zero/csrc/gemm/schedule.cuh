/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Schedules of the Zero* GEMM tile: which tile workgroup `pid` computes, where its A rows come
// from, where its C goes and what it waits for before its main loop. The launch has one workgroup
// per tile, in the order the tiles' inputs become available.
#pragma once

#include "gemm/tile_config.cuh"
#include "sdma/sys_sync.cuh"

namespace primus_turbo::zero_collective::gemm_tile {

// Tile pid of an m_blocks x n_blocks grid in GROUP_M order: group_m m-blocks at a time, all their
// n-blocks, m fastest (the tiles of a group share B columns and, across groups, A rows).
__host__ __device__ __forceinline__ void group_mn(int pid, int m_blocks, int n_blocks, int group_m,
                                                  int &mb, int &nb) {
    const int in_group = group_m * n_blocks;
    const int first_m  = pid / in_group * group_m;
    const int size_m   = m_blocks - first_m < group_m ? m_blocks - first_m : group_m;
    const int pid_in   = pid % in_group;
    mb                 = first_m + pid_in % size_m;
    nb                 = pid_in / size_m;
}

__host__ __device__ __forceinline__ int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// c [M, N] = a [M, K] @ b^T.
template <class Cfg> struct GroupedSchedule {
    const bf16 *a;
    bf16       *c;
    int         M, N, K, group_m;

    __host__ __device__ int tiles() const { return M / Cfg::kTileM * ceil_div(N, Cfg::kTileN); }

    __device__ __forceinline__ TileWork tile(int pid) const {
        int mb, nb;
        group_mn(pid, M / Cfg::kTileM, ceil_div(N, Cfg::kTileN), group_m, mb, nb);
        const int row = mb * Cfg::kTileM;
        TileWork  w{};
        w.a       = {a + (int64_t) row * K, K, M - row};
        w.n0      = nb * Cfg::kTileN;
        w.n_valid = N - w.n0;
        w.c       = c + (int64_t) row * N + w.n0;
        w.ldc     = N;
        w.row     = row;
        w.own     = true;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWork &) const {}
};

// ZeroAG + GEMM: c [R * M, N] = all_gather(a) @ b^T, rank-major rows. This rank's rows come from
// `a`; rank src's land in the bank at row src * M, `chunks` pieces of M / chunks rows, piece
// (src, chunk) followed by its flag. Tiles in arrival order: the own m-blocks, then chunk 0 of
// ranks rank + 1, rank + 2, ..., chunk 1 of them, ... A peer tile waits for its piece's flag.
// seg_swizzle keeps each GROUP_M super-tile inside one arrival segment (the own rows, one chunk of
// every peer), so no group holds compute units waiting for a later chunk while an earlier one's
// tiles queue.
template <class Cfg> struct AgSchedule {
    const bf16     *a;     // [M, K] this rank's rows
    const bf16     *bank;  // [R * M, K] this rank's bank
    const uint64_t *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t        epoch; // the call's flag value; 0: no waiting
    bf16           *c;
    int             M, N, K, R, rank, chunks, group_m;
    bool            seg_swizzle;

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
        }
        w.row               = mb * Cfg::kTileM;
        const int64_t m_row = (int64_t) w.rank * M + w.row;
        w.a                 = w.own ? Operand{a + (int64_t) w.row * K, K, M - w.row}
                                    : Operand{bank + m_row * K, K, (int) (R * (int64_t) M - m_row)};
        w.n0                = nb * Cfg::kTileN;
        w.n_valid           = N - w.n0;
        w.c                 = c + m_row * N + w.n0;
        w.ldc               = N;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWork &w) const {
        if (w.own || epoch == 0)
            return;
        if (threadIdx.x == 0)
            sdma::spin_until_ge(flags, flag_slot(w.rank, w.chunk), epoch, "zero_ag_gemm");
        __syncthreads();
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
    const bf16     *a;     // [R * M, K] this rank's columns of every rank's rows
    const bf16     *bank;  // [R * M, K]: rank src's columns of this rank's rows at row src * M
    const uint64_t *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t        epoch; // the call's flag value; 0: no waiting
    bf16           *c;     // [M, N]
    int             M, N, K, R, rank, chunks, group_m;
    bool            stagger; // see A2aGemmArgs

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
        w.row     = (start + lm) * Cfg::kTileM;
        w.rank    = rank;
        w.own     = true;
        w.a       = {a + ((int64_t) rank * M + w.row) * K,
                     bank + (int64_t) w.row * K,
                     (int64_t) M * K,
                     K,
                     M - w.row,
                     {K, R, rank, stagger && R > 1 ? w.chunk % (R - 1) : 0},
                     w.chunk,
                     flags,
                     epoch};
        w.n0      = nb * Cfg::kTileN;
        w.n_valid = N - w.n0;
        w.c       = c + (int64_t) w.row * N + w.n0;
        w.ldc     = N;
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
    const bf16 *a;     // [M, K]
    bf16       *out;   // [R * M, N]
    bf16       *stage; // [(R - 1) * M, N]
    int         M, N, K, R, rank, chunks, group_m;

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
                             : stage + ((int64_t) slot * M + w.row) * N + nc;
        w.ldc        = N;
        return w;
    }

    __device__ __forceinline__ void wait(const TileWork &) const {}
};

} // namespace primus_turbo::zero_collective::gemm_tile
