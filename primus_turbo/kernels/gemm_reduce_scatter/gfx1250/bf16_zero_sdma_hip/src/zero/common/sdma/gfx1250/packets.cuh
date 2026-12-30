/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The SDMA packets the Zero* kernels write on gfx1250 (MI455X): SDMA 7.x. Every
// architecture's packets.cuh defines the same constants and put_* functions
// (common/sdma/sdma_queue.cuh includes the one of the build); this one also those SDMA 4.4 lacks
// (FENCE_64B, the WAIT/SIGNAL and multicast copies, COND_EXE, INDIRECT).
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by common/sdma/sdma_queue.cuh, for gfx1250 builds only"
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

// The packets below have no gfx950 counterpart. Each ran on MI455X (SDMA firmware 36150) in
// the SDMA probe of the Zero research notes (newpkt, condexe, pingpong, mcastbw) with the encoding
// here. Field names as in ROCr's sdma_registers.h (*_GFX1250) and the Linux sdma_v7_1_0_pkt_open.h;
// the
// *_scope fields take 3 (system).
constexpr uint32_t kOpIndirect = 4, kOpCondExe = 9, kSubopFence64 = 2, kSubopCopyMulticast = 10;
constexpr uint32_t kScopeSystem = 3;
// The WAIT/SIGNAL copy's signal operation: 64-bit subtract (the only one ROCr uses; data ~0 adds
// 1).
constexpr uint32_t kSignalSub64   = 0x70;
constexpr uint32_t kFence64Dwords = 5, kCondExeDwords = 5, kIndirectDwords = 6;
constexpr uint32_t kWsWaitDwords = 7, kWsSignalDwords = 5;

__host__ __device__ constexpr uint32_t copy_ws_dwords(bool wait, bool signal) {
    return kCopyDwords + (wait ? kWsWaitDwords : 0) + (signal ? kWsSignalDwords : 0);
}
__host__ __device__ constexpr uint32_t copy_multicast_dwords(uint32_t num_dst) {
    return 5 + 2 * num_dst;
}

// FENCE_64B (SDMA_PKT_FENCE_64B_GFX1250): writes the 64-bit v to addr (8-byte aligned) after the
// packets before it. DW0 op = 5, sub_op = 2, scope [25:24]; DW1-2 addr; DW3-4 data.
__device__ __forceinline__ void put_fence64(uint32_t *ring, uint64_t at, uint64_t mask,
                                            uint64_t addr, uint64_t v) {
    ring[at & mask]       = kOpFence | (kSubopFence64 << 8) | (kScopeSystem << 24);
    ring[(at + 1) & mask] = (uint32_t) addr & ~7u;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = (uint32_t) v;
    ring[(at + 4) & mask] = (uint32_t) (v >> 32);
}

// COPY_LINEAR with WAIT / SIGNAL (SDMA_PKT_COPY_LINEAR_WAITSIGNAL_GFX1250). With wait != 0 the
// engine holds the queue until (the u64 at wait) wait_func ref (kPollEqual is the function measured
// so far), then copies `bytes` (1 .. kMaxCopyLinearBytes) from src to dst, then with sig != 0
// subtracts sub from the u64 at sig (the default ~0 adds 1). Without a wait / signal its dwords are
// absent. DW0 op = 1, sub_op = 0, wait [30], signal [31]; [wait: function [2:0], wait_scope
// [19:18]; addr (8-byte aligned); reference; mask]; count = bytes - 1; dst_scope [19:18], src_scope
// [27:26]; src; dst; [signal: operation [6:0], signal_scope [19:18]; addr (8-byte aligned); data].
struct CopyWs {
    uint64_t src, dst;
    uint32_t bytes;
    uint64_t wait = 0, ref = 0;
    uint32_t wait_func = kPollEqual;
    uint64_t sig = 0, sub = ~0ull;
};

// Returns the dwords written: copy_ws_dwords(c.wait != 0, c.sig != 0).
__device__ __forceinline__ uint32_t put_copy_ws(uint32_t *ring, uint64_t at, uint64_t mask,
                                                const CopyWs &c) {
    uint32_t k   = 0;
    auto     put = [&](uint32_t v) { ring[(at + k++) & mask] = v; };
    put(kOpCopy | (kSubopCopyLinear << 8) | ((uint32_t) (c.wait != 0) << 30) |
        ((uint32_t) (c.sig != 0) << 31));
    if (c.wait) {
        put(c.wait_func | (kScopeSystem << 18));
        put((uint32_t) c.wait & ~7u);
        put((uint32_t) (c.wait >> 32));
        put((uint32_t) c.ref);
        put((uint32_t) (c.ref >> 32));
        put(~0u);
        put(~0u);
    }
    put(c.bytes - 1);
    put((kScopeSystem << 18) | (kScopeSystem << 26));
    put((uint32_t) c.src);
    put((uint32_t) (c.src >> 32));
    put((uint32_t) c.dst);
    put((uint32_t) (c.dst >> 32));
    if (c.sig) {
        put(kSignalSub64 | (kScopeSystem << 18));
        put((uint32_t) c.sig & ~7u);
        put((uint32_t) (c.sig >> 32));
        put((uint32_t) c.sub);
        put((uint32_t) (c.sub >> 32));
    }
    return k;
}

// COPY_LINEAR multicast (SDMA_PKT_COPY_LINEAR_MULTICAST_GFX1250): copies `bytes` from src to each
// of dst[0 .. num_dst) (measured with 2 and 3 destinations). DW0 op = 1, sub_op = 10; DW1 count =
// bytes - 1; DW2 num_of_destination [9:0] = num_dst - 1, dst_scope [19:18], src_scope [27:26];
// DW3-4 src; then each destination. Returns copy_multicast_dwords(num_dst).
__device__ __forceinline__ uint32_t put_copy_multicast(uint32_t *ring, uint64_t at, uint64_t mask,
                                                       uint64_t src, const uint64_t *dst,
                                                       uint32_t num_dst, uint32_t bytes) {
    ring[at & mask]       = kOpCopy | (kSubopCopyMulticast << 8);
    ring[(at + 1) & mask] = bytes - 1;
    ring[(at + 2) & mask] = (num_dst - 1) | (kScopeSystem << 18) | (kScopeSystem << 26);
    ring[(at + 3) & mask] = (uint32_t) src;
    ring[(at + 4) & mask] = (uint32_t) (src >> 32);
    for (uint32_t d = 0; d < num_dst; d++) {
        ring[(at + 5 + 2 * d) & mask] = (uint32_t) dst[d];
        ring[(at + 6 + 2 * d) & mask] = (uint32_t) (dst[d] >> 32);
    }
    return copy_multicast_dwords(num_dst);
}

// COND_EXE: if the dword at addr == ref the engine executes the next `count` dwords (< 2^14), else
// skips them. DW0 op = 9, cache_policy [26:24], cpv [28]; DW1-2 addr; DW3 reference; DW4
// exec_count [13:0].
__device__ __forceinline__ void put_cond_exe(uint32_t *ring, uint64_t at, uint64_t mask,
                                             uint64_t addr, uint32_t ref, uint32_t count) {
    ring[at & mask]       = kOpCondExe | (kCacheBypass << 24) | (1u << 28);
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = ref;
    ring[(at + 4) & mask] = count & 0x3fff;
}

// INDIRECT: the engine executes the `dwords` dwords (< 2^20) at ib (32-byte aligned), then the
// packets after this one. As amdgpu's sdma_v7_1 does (and the probe did; whether the engine needs
// it is untested), the packet ends on an 8-dword boundary of the ring, after indirect_pad(at) zero
// dwords (one-dword NOPs), and the buffer is NOP-padded to a multiple of 8 dwords. DW0 op = 4,
// vmid [19:16] = 0, priv [31] = 0; DW1-2 ib_base; DW3 ib_size; DW4-5 csa_addr = 0.
__host__ __device__ constexpr uint32_t indirect_pad(uint64_t at) {
    return (uint32_t) ((2 - at) & 7);
}
__device__ __forceinline__ void put_indirect(uint32_t *ring, uint64_t at, uint64_t mask,
                                             uint64_t ib, uint32_t dwords) {
    ring[at & mask]       = kOpIndirect;
    ring[(at + 1) & mask] = (uint32_t) ib & ~31u;
    ring[(at + 2) & mask] = (uint32_t) (ib >> 32);
    ring[(at + 3) & mask] = dwords;
    ring[(at + 4) & mask] = ring[(at + 5) & mask] = 0;
}

} // namespace primus_turbo::sdma
