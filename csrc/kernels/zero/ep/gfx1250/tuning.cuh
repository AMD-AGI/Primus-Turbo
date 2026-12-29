/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The tuning of ZeroEP on gfx1250 (MI455X), all of it: block sizes, CU shares, unrolls and step
// sizes. Every architecture's tuning.cuh defines the same names, and the shared kernels and
// launches read them from here only: tuning gfx1250 changes nothing on another architecture.
// Included by ep/common.cuh (after kThreads, kWave, kTokPerBlk).
#pragma once

#include <algorithm>

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by ep/common.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

// Threads of wait_kernel's and local_copy_kernel's blocks: twice the waves of the other kernels'
// blocks, so that fewer CUs keep the rows in flight (and spin for arrivals).
constexpr int kWaitThreads = 2 * kThreads;
// The CUs (at most one block each) that wait's expand blocks and the local copy may hold: 5/8 cut
// ZeroEP's CU time 14% at +0.7% latency (tips, rounds 6 and 10).
#ifdef PRIMUS_TURBO_V2_TUNING
inline int wait_expand_cus(int num_cus) {
    return num_cus * EXPAND / 8;
}
#else
inline int wait_expand_cus(int num_cus) {
    return num_cus * 5 / 8;
}
#endif
inline int local_copy_cus(int num_cus) {
    return num_cus * 5 / 8;
}
// For a dispatch of at most kFuseLocalCopyTokens tokens the local copy runs as blocks of
// wait_kernel after the expand blocks instead of a kernel before it: when the rows have landed (a
// pipelined wait) the two latency-bound copies overlap (ZeroEP + GEMM 1-2% faster at 1024 / 2048
// tokens). From 4096 tokens on, with one skewed routing held fixed, the fused wait was 70-100 us
// slower.
constexpr int kFuseLocalCopyTokens = 2048;
// Threads of combine_final's blocks: a wave per token.
constexpr int kFinalThreads = kThreads;
// combine_final: one block per kFinalThreads / kWave tokens (kFinalLoops false), or at most
// final_cus blocks that take the token groups in turn. Its 32 waves per CU of latency-bound reads
// lose 23-60% on fewer CUs (tips, round 7).
constexpr bool kFinalLoops = false;
inline int     final_cus(int num_cus) {
    return num_cus;
}
// combine_final loads the rows of a token's ranks only, through a loop unrolled for their count
// (true), or every rank's row, adding the token's (false: no load under a branch, more bytes).
#ifdef PRIMUS_TURBO_V2_TUNING
constexpr bool kFinalTokenRanks = ROUTED_ONLY;
#else
constexpr bool kFinalTokenRanks = false;
#endif

#ifdef PRIMUS_TURBO_V2_TUNING
constexpr int kCopyUnroll = UNROLL;
#else
constexpr int kCopyUnroll = 16;
#endif // uint4 loads in flight per lane in the local copy and expand
#ifdef PRIMUS_TURBO_V2_TUNING
constexpr int kReduceChunks = V2_CHUNKS;
constexpr int kReduceRows   = V2_ROWS;
#else
constexpr int kReduceChunks = 4; // 16-byte chunks per lane and row in a combine reduce step
constexpr int kReduceRows   = 2; // rows loaded together in a combine reduce step
#endif
#ifdef PRIMUS_TURBO_V2_TUNING
constexpr int kRedTok = REDUCE_TILE;
#else
constexpr int kRedTok = 2;
#endif // tokens per combine reduce block
// Tokens per combine post step. A step is a few round trips (its tags, the ring stores, the write
// pointer in host memory, the doorbell); the 16 queues take a 16th of all sources' tokens each.
constexpr int kPostWin  = 64;
constexpr int kPhaseTok = 2048; // mean tokens per rank from which combine has two phases

} // namespace
} // namespace primus_turbo::zero_ep
