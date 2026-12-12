/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The tuning of ZeroEP on gfx950 (MI355X), all of it: block sizes, CU shares, unrolls and step
// sizes. Every architecture's tuning.cuh defines the same names, and the shared kernels and
// launches read them from here only: tuning gfx950 changes nothing on another architecture.
// Included by ep/common.cuh (after kThreads, kWave, kTokPerBlk). What set them:
// agent/historical_experience/gfx950/zero_ep/hip/tips.md,
// zero/docs/ep-buffer/zero-ep-report-mi355x.html.
#pragma once

#include <algorithm>

#if !defined(PRIMUS_TURBO_ZERO_GFX950)
#error "included by ep/common.cuh, for gfx950 builds only"
#endif

namespace primus_turbo::zero_ep {
namespace {

// Threads of wait_kernel's and local_copy_kernel's blocks.
constexpr int kWaitThreads = kThreads;
// The CUs (at most one block each) that wait's expand blocks, the local copy and combine_final may
// hold. The rows land at link speed (one engine per peer, ~60 GB/s each), for most of an
// operation, and half the CUs copy them out as fast as all of them (EP8 T=8192, wait / final caps
// 256 / all, 128 / 128, 64 / 64: 5379 / 5274 / 5628 us and 1178 / 704 / 492 CU-ms per layer).
inline int wait_expand_cus(int num_cus) {
    return std::max(1, num_cus / 2);
}
inline int local_copy_cus(int num_cus) {
    return num_cus;
}
// combine_final: one block per kTokPerBlk tokens (kFinalLoops false), or at most final_cus blocks
// that take the token groups in turn.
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
// Tokens per combine post step. A step is a few round trips (its tags, the ring stores, the write
// pointer in host memory, the doorbell); a queue per source walks all of the source's tokens
// (64 -> 256: combine_kernel 1104 -> 404 us at EP8 T=8192).
constexpr int kPostWin  = 256;
constexpr int kPhaseTok = 2048; // mean tokens per rank from which combine has two phases
// Progress FENCEs per queue and use of a staging buffer (ep/gfx950/post.cuh), besides the one after
// the metadata: each holds the engine for a round trip to the receiver (4-7 us). 2 / 4 / 8 / 32:
// the four EP ops take 5322 / 5314 / 5387 / 5577 us per layer (EP8 T=8192).
constexpr uint32_t kProgressFences = 4;

} // namespace
} // namespace primus_turbo::zero_ep
