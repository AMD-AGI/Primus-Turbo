/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// User-mode SDMA queues created through the KFD thunk, with rings in device memory so a kernel can
// write packets, advance the write pointer and ring the doorbell. The packet encodings are per
// architecture (sdma/arch.cuh): SDMA 7.x on gfx1250, SDMA 4.4 on gfx950; everything else is shared.
#pragma once

#include <hsakmt/hsakmt.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "primus_turbo/macros.h"
#include "sdma/arch.cuh"

namespace primus_turbo::sdma {

#if defined(PRIMUS_TURBO_ZERO_GFX1250)
// Packet layouts as in ROCr's BlitSdmaV6 / the Linux SDMA 7.x headers (sdma_v7_1_0_pkt_open.h).
constexpr uint32_t kOpCopy = 1, kSubopCopyLinear = 0, kOpFence = 5, kOpPollRegmem = 8,
                   kOpAtomic = 10, kAtomicAdd64 = 47;
// Per-packet cache policy when CPV is set. The engines' UTCL1 default write policy is BYPASS, but
// a FENCE / POLL with CPV clear still lands in an L2 the CUs of another XCD do not snoop; BYPASS
// (or NOA) with CPV set makes the write / poll go to memory, which a system-scope CU load then
// sees. COPY_LINEAR's npd DW carries the same codes in its src / dst cache-policy fields.
constexpr uint32_t kCacheBypass = 3;
constexpr uint32_t kCopyDwords = 7, kFenceDwords = 4, kPollDwords = 6, kAtomicDwords = 8;
constexpr uint32_t kPollEqual = 3;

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
#else
// gfx950: SDMA 4.4, the packet layouts of the Linux vega10 / sdma_v4_4_2 headers
// (vega10_sdma_pkt_open.h) and ROCr's gfx9 blit. The headers carry no cache-policy / CPV fields:
// the engine's reads and writes go to memory, not to a CU's L2.
constexpr uint32_t kOpCopy = 1, kSubopCopyLinear = 0, kOpFence = 5, kOpPollRegmem = 8,
                   kOpAtomic = 10, kAtomicAdd64 = 47;
constexpr uint32_t kCopyDwords = 7, kFenceDwords = 4, kPollDwords = 6, kAtomicDwords = 8;
constexpr uint32_t kPollEqual = 3;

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
#endif

// Everything a kernel needs to post on one queue. `w` (bytes, monotonic) lives in device memory
// and only the posting kernels advance it. ring_bytes is a power of two.
struct DeviceQueue {
    uint32_t *ring;
    uint64_t  ring_bytes;
    uint64_t *wptr;
    uint64_t *doorbell;
    uint64_t *rptr;
    uint64_t  w;
};

#define PRIMUS_TURBO_CHECK_HSAKMT(expr)                                                            \
    do {                                                                                           \
        const HSAKMT_STATUS status_PRIMUS_TURBO_CHECK_HSAKMT = (expr);                             \
        if (status_PRIMUS_TURBO_CHECK_HSAKMT != HSAKMT_STATUS_SUCCESS) {                           \
            PRIMUS_TURBO_ERROR("hsakmt error ", (int) status_PRIMUS_TURBO_CHECK_HSAKMT,            \
                               " from " #expr);                                                    \
        }                                                                                          \
    } while (false)

class SdmaQueue {
public:
    SdmaQueue(uint32_t node, int engine, uint64_t ring_bytes) : ring_bytes_(ring_bytes) {
        PRIMUS_TURBO_CHECK_HIP(
            hipExtMallocWithFlags((void **) &ring_, ring_bytes_, hipDeviceMallocUncached));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(ring_, 0, ring_bytes_));
        PRIMUS_TURBO_CHECK_HIP(hipHostMalloc((void **) &ptrs_, 4096, hipHostMallocCoherent));
        std::memset(ptrs_, 0, 4096);
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
        res_.QueueRptrValue = (uint64_t) ptrs_;
        res_.QueueWptrValue = (uint64_t) (ptrs_ + 8);
        const HSAKMT_STATUS status =
            hsaKmtCreateQueueExt(node, HSA_QUEUE_SDMA_BY_ENG_ID, 100, HSA_QUEUE_PRIORITY_NORMAL,
                                 engine, ring_, ring_bytes_, nullptr, &res_);
        if (status != HSAKMT_STATUS_SUCCESS) {
            HsaNodeProperties np{};
            (void) hsaKmtGetNodeProperties(node, &np);
            (void) hipFree(ring_);
            (void) hipHostFree(ptrs_);
            PRIMUS_TURBO_ERROR("no SDMA user queue on engine ", engine, " of KFD node ", node,
                               " (hsakmt status ", (int) status, "): KFD gives each engine ",
                               np.NumSdmaQueuesPerEngine,
                               " user queues for all processes on the GPU, ROCr's own copies "
                               "included (run with HSA_ENABLE_SDMA=0), and an exited process's "
                               "queues may not be reclaimed yet");
        }
    }
    ~SdmaQueue() {
        hsaKmtDestroyQueue(res_.QueueId);
        (void) hipFree(ring_);
        (void) hipHostFree(ptrs_);
    }
    SdmaQueue(const SdmaQueue &)            = delete;
    SdmaQueue &operator=(const SdmaQueue &) = delete;

    DeviceQueue device_queue() const {
        auto *rptr = (uint64_t *) res_.Queue_read_ptr_aql;
        return {ring_,
                ring_bytes_,
                (uint64_t *) res_.Queue_write_ptr_aql,
                res_.Queue_DoorBell_aql,
                rptr,
                __atomic_load_n(rptr, __ATOMIC_ACQUIRE)};
    }

private:
    uint64_t         ring_bytes_;
    uint32_t        *ring_ = nullptr;
    uint64_t        *ptrs_ = nullptr;
    HsaQueueResource res_{};
};

// The KFD topology node of a HIP device, matched by PCI location.
// Opens the KFD thunk once per process and never closes it: queue creation fails after a close and
// reopen.
inline void open_kfd() {
    static const HSAKMT_STATUS kfd = hsaKmtOpenKFD();
    PRIMUS_TURBO_CHECK_HSAKMT(kfd);
}

inline uint32_t kfd_node_of(int device) {
    open_kfd();
    char bus[64];
    PRIMUS_TURBO_CHECK_HIP(hipDeviceGetPCIBusId(bus, sizeof bus, device));
    unsigned dom, b, d, f;
    PRIMUS_TURBO_CHECK(sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) == 4, "bad PCI id ", bus);
    const uint32_t      loc = (b << 8) | (d << 3) | f;
    HsaSystemProperties sp;
    PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtAcquireSystemProperties(&sp));
    for (uint32_t n = 0; n < sp.NumNodes; n++) {
        HsaNodeProperties np;
        PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtGetNodeProperties(n, &np));
        if (np.NumFComputeCores && np.LocationId == loc && np.Domain == dom)
            return n;
    }
    PRIMUS_TURBO_ERROR("no KFD node for HIP device ", device, " (", bus, ")");
}

// The SDMA engine for copies from KFD node `node` to `peer` (another GPU's node), as KFD recommends
// for that link (RecSdmaEngIdMask), or -1 if there is no such link or no recommendation. Only even
// engines: a doorbell written by a kernel does not start the user queues of odd engines on gfx950
// (ROCM-32598, every odd XGMI engine of MI355X); for a mask without an even engine, the even
// engine below its lowest odd one (as rocSHMEM's anvil picks).
inline int link_engine(uint32_t node, uint32_t peer) {
    HsaNodeProperties np{};
    PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtGetNodeProperties(node, &np));
    if (node == peer || np.NumIOLinks == 0)
        return -1;
    std::vector<HsaIoLinkProperties> links(np.NumIOLinks);
    PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtGetNodeIoLinkProperties(node, np.NumIOLinks, links.data()));
    for (const HsaIoLinkProperties &l : links) {
        if (l.NodeTo != peer || l.RecSdmaEngIdMask == 0)
            continue;
        const uint32_t even = l.RecSdmaEngIdMask & 0x55555555u;
        return even ? __builtin_ctz(even) : (int) (__builtin_ctz(l.RecSdmaEngIdMask) & ~1u);
    }
    return -1;
}

// SDMA queues of a device, queue i on engine engines[i], with their DeviceQueue array in device
// memory. The kernels posting on a pool must run in one stream order, so that the write pointer of
// each queue (in dq) advances in order.
struct QueuePool {
    std::vector<std::unique_ptr<SdmaQueue>> queues;
    std::vector<int>                        engines;
    DeviceQueue                            *dq         = nullptr;
    uint64_t                                ring_bytes = 0;
    ~QueuePool() {
        (void) hipDeviceSynchronize();
        queues.clear();
        (void) hipFree(dq);
    }
};

// The pool `owner` uses on `device` with these engines, shared by every user of the same owner and
// engines (the engines of ZeroEP, say, which all post on one stream). Separate owners get separate
// queues.
inline std::shared_ptr<QueuePool> queue_pool(const std::string &owner, int device,
                                             const std::vector<int> &engines, uint64_t ring_bytes) {
    static std::mutex                                                                         mu;
    static std::map<std::tuple<std::string, int, std::vector<int>>, std::weak_ptr<QueuePool>> pools;
    std::lock_guard<std::mutex> lock(mu);
    std::weak_ptr<QueuePool>   &slot = pools[{owner, device, engines}];
    if (auto pool = slot.lock()) {
        PRIMUS_TURBO_CHECK(pool->ring_bytes >= ring_bytes, "the ", owner, " SDMA queues of device ",
                           device, " have ", pool->ring_bytes, "-byte rings, ", ring_bytes,
                           " needed");
        return pool;
    }
    const uint32_t node = kfd_node_of(device);
    auto           pool = std::make_shared<QueuePool>();
    pool->ring_bytes    = ring_bytes;
    pool->engines       = engines;
    std::vector<DeviceQueue> dq;
    for (const int e : engines) {
        pool->queues.emplace_back(new SdmaQueue(node, e, ring_bytes));
        dq.push_back(pool->queues.back()->device_queue());
    }
    const int n = (int) engines.size();
    PRIMUS_TURBO_CHECK_HIP(hipMalloc(&pool->dq, sizeof(DeviceQueue) * std::max(n, 1)));
    PRIMUS_TURBO_CHECK_HIP(
        hipMemcpy(pool->dq, dq.data(), sizeof(DeviceQueue) * n, hipMemcpyHostToDevice));
    slot = pool;
    return pool;
}

// As above with queue i on engine i % 16 (gfx1250: KFD recommends every engine for every link).
inline std::shared_ptr<QueuePool> queue_pool(const std::string &owner, int device, int num_queues,
                                             uint64_t ring_bytes) {
    std::vector<int> engines;
    for (int i = 0; i < num_queues; i++)
        engines.push_back(i % 16);
    return queue_pool(owner, device, engines, ring_bytes);
}

} // namespace primus_turbo::sdma
