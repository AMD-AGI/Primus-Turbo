/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The SDMA packets the Zero* kernels write on gfx950 (MI355X): SDMA 4.4.x. Every
// architecture's packets.cuh defines the same constants and put_* functions
// (runtime/sdma/sdma_queue.cuh includes the one of the build).
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

#if !defined(PRIMUS_TURBO_ZERO_GFX950)
#error "included by runtime/sdma/sdma_queue.cuh, for gfx950 builds only"
#endif

namespace primus_turbo::sdma {

// gfx950: SDMA 4.4, the packet layouts of the Linux vega10 / sdma_v4_4_2 headers
// (vega10_sdma_pkt_open.h) and ROCr's gfx9 blit. The headers carry no cache-policy / CPV fields:
// the engine's reads and writes go to memory, not to a CU's L2.
constexpr uint32_t kOpCopy = 1, kSubopCopyLinear = 0, kOpFence = 5, kOpPollRegmem = 8,
                   kOpAtomic = 10, kAtomicAdd64 = 47;
constexpr uint32_t kCopyDwords = 7, kFenceDwords = 4, kPollDwords = 6, kAtomicDwords = 8;
constexpr uint32_t kPollEqual = 3, kPollGreaterEqual = 5;
// The most bytes one COPY_LINEAR moves: its count field (bytes - 1) has 22 bits on SDMA 4.4 (the
// Linux driver's copy_max_bytes for sdma_v4_4_2 is 0x400000).
constexpr uint64_t kMaxCopyLinearBytes = 4ull << 20;

// Packets are written at dword index `at` of the ring modulo its size (`mask` = ring dwords - 1): a
// packet may straddle the end of the ring, so the ring never needs NOP padding (a zero dword is a
// one-dword NOP that costs the engine about 2 us).
// COPY_LINEAR: DW0 op [7:0] = 1, sub_op [15:8] = 0; DW1 count [29:0] = bytes - 1; DW2 parameter
// (dst_sw [17:16], src_sw [25:24]) = 0; DW3-4 src; DW5-6 dst.
__device__ __forceinline__ void put_copy_linear(uint32_t *ring, uint64_t at, uint64_t mask,
                                                uint64_t src, uint64_t dst, uint32_t bytes) {
    ring[at & mask]       = kOpCopy | (kSubopCopyLinear << 8);
    ring[(at + 1) & mask] = bytes - 1;
    ring[(at + 2) & mask] = 0;
    ring[(at + 3) & mask] = (uint32_t) src;
    ring[(at + 4) & mask] = (uint32_t) (src >> 32);
    ring[(at + 5) & mask] = (uint32_t) dst;
    ring[(at + 6) & mask] = (uint32_t) (dst >> 32);
}

// FENCE: writes the dword v to addr (4-byte aligned) after the packets before it. DW0 op = 5;
// DW1-2 addr; DW3 data.
__device__ __forceinline__ void put_fence(uint32_t *ring, uint64_t at, uint64_t mask, uint64_t addr,
                                          uint32_t v) {
    ring[at & mask]       = kOpFence;
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = v;
}

// POLL_REGMEM: the engine holds the queue until (dword at addr & cmp_mask) `func` ref, rereading
// memory every `interval` and forever (retry count 0xfff). DW0 op [7:0] = 8, hdp_flush [26] = 0,
// func [30:28], mem_poll [31] = 1; DW1-2 addr (4-byte aligned); DW3 value; DW4 mask; DW5 interval
// [15:0], retry_count [27:16].
__device__ __forceinline__ void put_poll_regmem(uint32_t *ring, uint64_t at, uint64_t mask,
                                                uint64_t addr, uint32_t ref, uint32_t cmp_mask,
                                                uint32_t func, uint32_t interval) {
    ring[at & mask]       = kOpPollRegmem | (func << 28) | (1u << 31);
    ring[(at + 1) & mask] = (uint32_t) addr & ~3u;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = ref;
    ring[(at + 4) & mask] = cmp_mask;
    ring[(at + 5) & mask] = (0xfffu << 16) | (interval & 0xffff);
}

// ATOMIC: DW0 op [7:0] = 10, loop [16] = 0, tmz [18] = 0, atomic_op [31:25] (47 = ADD64, the TC
// opcode ROCr's gfx9 blit uses); DW1-2 addr (8-byte aligned); DW3-4 src data; DW5-6 cmp data; DW7
// loop interval [12:0].
__device__ __forceinline__ void put_atomic_add64(uint32_t *ring, uint64_t at, uint64_t mask,
                                                 uint64_t addr, uint64_t v) {
    ring[at & mask]       = kOpAtomic | (kAtomicAdd64 << 25);
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = (uint32_t) v;
    ring[(at + 4) & mask] = (uint32_t) (v >> 32);
    ring[(at + 5) & mask] = ring[(at + 6) & mask] = ring[(at + 7) & mask] = 0;
}

} // namespace primus_turbo::sdma
