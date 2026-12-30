/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The tuning of ZeroEP on gfx950 (MI355X), all of it: block sizes, CU shares, unrolls and step
// sizes. Every architecture's tuning.cuh defines the same names, and the shared kernels and
// launches read them from here only: tuning gfx950 changes nothing on another architecture.
// Included by ep/common.cuh (after kThreads, kWave, kTokPerBlk).
#pragma once

#include <algorithm>

#if !defined(PRIMUS_TURBO_ZERO_GFX950)
#error "included by ep/common.cuh, for gfx950 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

// The CUs (at most one block each) that wait's expand blocks, the local copy and combine_final may
// hold. The rows land at link speed (one engine per peer, ~60 GB/s each) for most of an operation,
// and the waiting kernels spin meanwhile. Measured on 256 CUs, against 256-thread blocks with
// wait and final on 128 CUs and the local copy on all (EP ops per layer, every config no slower:
// EP8 T=8192 -0.5%, T=4096 -0.1%, EP4 -1.3%, rank 0 at 1.23x rows -1.2%, at 4.5x -0.6%; CU-ms
// -10..-14%):
// - wait: 16-wave blocks on 3/8 of the CUs. Fewer CUs lose time where a rank takes many rows (EP4,
//   skew: 64 CUs +2% at 4.5x), and so do fewer waves per CU (4-wave blocks on 96 CUs: +3% at EP8
//   T=8192).
// - local copy: on 1/4 of the CUs it is slower (46 -> 96 us), and the wait it precedes spins that
//   much less; on 1/8 a rank with many rows of its own (4.5x skew) waits for it (+2%).
// - combine_final: on fewer CUs it lost 1-3% at any block size (64 x 16 waves: same kernel time,
//   +0.9% op time), so it keeps half of them.
constexpr int kWaitThreads = 4 * kThreads;
inline int    wait_expand_cus(int num_cus) {
    return std::max(1, num_cus * 3 / 8);
}
inline int local_copy_cus(int num_cus) {
    return std::max(1, num_cus / 4);
}
// For a dispatch of at most kFuseLocalCopyTokens tokens the local copy runs as blocks of
// wait_kernel after the expand blocks instead of a kernel before it (0: never).
constexpr int kFuseLocalCopyTokens = 0;
// Threads of combine_final's blocks: a wave per token.
constexpr int kFinalThreads = kThreads;
// combine_final: one block per kFinalThreads / kWave tokens (kFinalLoops false), or at most
// final_cus blocks that take the token groups in turn.
constexpr bool kFinalLoops = true;
inline int     final_cus(int num_cus) {
    return std::max(1, num_cus / 2);
}
// combine_final loads the rows of a token's ranks only (about half of them at EP8), through a loop
// unrolled for their count (true), or every rank's row, adding the token's (false).
constexpr bool kFinalTokenRanks = true;

constexpr int kCopyUnroll   = 16; // uint4 loads in flight per lane in the local copy and expand
constexpr int kReduceChunks = 4;  // 16-byte chunks per lane and row in a combine reduce step
constexpr int kReduceRows   = 2;  // rows loaded together in a combine reduce step
constexpr int kRedTok       = 2;  // tokens per combine reduce block
// kReduceChunks and kReduceRows for the placed combine final (gfx1250 transfers; compiled here,
// never launched).
constexpr int kPlacedReduceChunks = kReduceChunks;
constexpr int kPlacedReduceRows   = kReduceRows;
// Tokens per combine post step. A step is a few round trips (its tags, the ring stores, the write
// pointer in host memory, the doorbell); a queue per source walks all of the source's tokens
// (64 -> 256: combine_kernel 1104 -> 404 us at EP8 T=8192).
constexpr int kPostWin  = 256;
constexpr int kPhaseTok = 2048; // mean tokens per rank from which combine has two phases
// Progress FENCEs per queue and use of a staging buffer (ep/gfx950/post.cuh), besides the one after
// the metadata: each holds the engine for a round trip to the receiver (4-7 us). 2 / 4 / 8 / 32:
// the four EP ops take 5322 / 5314 / 5387 / 5577 us per layer (EP8 T=8192).
constexpr uint32_t kProgressFences = 4;
// Extra progress FENCEs in the last of those stretches, where the steps left halve (0: none). The
// receiver copies the rows of the last stretch after its fence; halving it k times leaves 1/2^k of
// it. 3 (+3 FENCEs): 4.5x skew -2.1%, the rest unchanged (2: about the same).
constexpr uint32_t kProgressTail = 3;

} // namespace
} // namespace primus_turbo::zero_ep
