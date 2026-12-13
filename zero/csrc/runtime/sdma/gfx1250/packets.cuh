/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The SDMA packets the Zero* kernels write on gfx1250 (MI455X): SDMA 7.x. Every
// architecture's packets.cuh defines the same constants and put_* functions
// (runtime/sdma/sdma_queue.cuh includes the one of the build).
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by runtime/sdma/sdma_queue.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::sdma {

// Packet layouts as in ROCr's BlitSdmaV6 / the Linux SDMA 7.x headers (sdma_v7_1_0_pkt_open.h).
constexpr uint32_t kOpCopy = 1, kSubopCopyLinear = 0, kOpFence = 5, kOpPollRegmem = 8,
                   kOpAtomic = 10, kAtomicAdd64 = 47;
// Per-packet cache policy when CPV is set. The engines' UTCL1 default write policy is BYPASS, but
// a FENCE / POLL with CPV clear still lands in an L2 the CUs of another XCD do not snoop; BYPASS
// (or NOA) with CPV set makes the write / poll go to memory, which a system-scope CU load then
// sees. COPY_LINEAR's npd DW carries the same codes in its src / dst cache-policy fields.
constexpr uint32_t kCacheBypass = 3;
constexpr uint32_t kCopyDwords = 7, kFenceDwords = 4, kPollDwords = 6, kAtomicDwords = 8;
constexpr uint32_t kPollEqual = 3, kPollGreaterEqual = 5;
// The most bytes one COPY_LINEAR moves (its count field is bytes - 1).
constexpr uint64_t kMaxCopyLinearBytes = 64ull << 20;

// Packets are written at dword index `at` of the ring modulo its size (`mask` = ring dwords - 1): a
// packet may straddle the end of the ring, so the ring never needs NOP padding.
__device__ __forceinline__ void put_copy_linear(uint32_t *ring, uint64_t at, uint64_t mask,
                                                uint64_t src, uint64_t dst, uint32_t bytes) {
    ring[at & mask]       = kOpCopy | (kSubopCopyLinear << 8) | (1u << 28); // npd: DW2 has policies
    ring[(at + 1) & mask] = bytes - 1;
    ring[(at + 2) & mask] = (kCacheBypass << 18) | (kCacheBypass << 26); // dst [19:18], src [27:26]
    ring[(at + 3) & mask] = (uint32_t) src;
    ring[(at + 4) & mask] = (uint32_t) (src >> 32);
    ring[(at + 5) & mask] = (uint32_t) dst;
    ring[(at + 6) & mask] = (uint32_t) (dst >> 32);
}

// Writes v to addr after the packets before it. Like an atomic to another GPU, it holds the engine
// for a round trip to the target (~4 us). CPV + L2 BYPASS: a CU polling addr must see this write.
__device__ __forceinline__ void put_fence(uint32_t *ring, uint64_t at, uint64_t mask, uint64_t addr,
                                          uint32_t v) {
    ring[at & mask]       = kOpFence | (kCacheBypass << 24) | (1u << 28); // l2_policy, cpv
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = v;
}

// The engine holds the queue until (dword at addr & cmp_mask) `func` ref, rereading memory every
// `interval` and forever (retry count 0xfff). CPV + BYPASS: a CU's system-scope store must be
// visible to the poll (e.g. a GEMM tile counter that gates the next COPY).
__device__ __forceinline__ void put_poll_regmem(uint32_t *ring, uint64_t at, uint64_t mask,
                                                uint64_t addr, uint32_t ref, uint32_t cmp_mask,
                                                uint32_t func, uint32_t interval) {
    ring[at & mask] = kOpPollRegmem | (func << 28) | (1u << 31) | (kCacheBypass << 20) |
                      (1u << 24); // mem_poll, cpv
    ring[(at + 1) & mask] = (uint32_t) addr & ~3u;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = ref;
    ring[(at + 4) & mask] = cmp_mask;
    ring[(at + 5) & mask] = (0xfffu << 16) | (interval & 0xffff);
}

__device__ __forceinline__ void put_atomic_add64(uint32_t *ring, uint64_t at, uint64_t mask,
                                                 uint64_t addr, uint64_t v) {
    ring[at & mask]       = kOpAtomic | (kCacheBypass << 20) | (kAtomicAdd64 << 25);
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = (uint32_t) v;
    ring[(at + 4) & mask] = (uint32_t) (v >> 32);
    ring[(at + 5) & mask] = ring[(at + 6) & mask] = ring[(at + 7) & mask] = 0;
}

} // namespace primus_turbo::sdma
