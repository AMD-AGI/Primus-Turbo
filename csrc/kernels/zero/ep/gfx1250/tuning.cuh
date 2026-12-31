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
inline int wait_expand_cus(int num_cus) {
    return num_cus * 5 / 8;
}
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
constexpr bool kFinalTokenRanks = false;

constexpr int kCopyUnroll   = 16; // uint4 loads in flight per lane in the local copy and expand
constexpr int kReduceChunks = 4;  // 16-byte chunks per lane and row in a combine reduce step
constexpr int kReduceRows   = 2;  // rows loaded together in a combine reduce step
constexpr int kRedTok       = 2;  // tokens per combine reduce block
// kReduceChunks and kReduceRows for the placed combine final, a wave per token: twice the rows
// per round trip (8 rows: occupancy 3 and slower at 8192 tokens).
constexpr int kPlacedReduceChunks = 4;
constexpr int kPlacedReduceRows   = 4;
// Tokens per combine post step. A step is a few round trips (its tags, the ring stores, the write
// pointer in host memory, the doorbell); the 16 queues take a 16th of all sources' tokens each.
constexpr int kPostWin  = 64;
constexpr int kPhaseTok = 2048; // mean tokens per rank from which combine has two phases

} // namespace
} // namespace primus_turbo::zero_ep
