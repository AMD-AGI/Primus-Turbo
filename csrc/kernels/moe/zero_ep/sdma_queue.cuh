/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// User-mode SDMA queues on gfx12.5 created through the KFD thunk, with rings in device memory so a
// kernel can write packets, advance the write pointer and ring the doorbell.
#pragma once

#include <hsakmt/hsakmt.h>

#include <cstdio>
#include <cstring>

#include "primus_turbo/macros.h"

namespace primus_turbo::zero_ep {

// Packet layouts as in ROCr's BlitSdmaV6 / the Linux SDMA 7.x headers.
constexpr uint32_t kOpCopy = 1, kSubopCopyLinear = 0, kOpFence = 5, kOpAtomic = 10,
                   kAtomicAdd64 = 47;
constexpr uint32_t kScopeSys    = 3;
constexpr uint32_t kCopyDwords = 7, kFenceDwords = 4, kAtomicDwords = 8;

// Packets are written at dword index `at` of the ring modulo its size (`mask` = ring dwords - 1): a
// packet may straddle the end of the ring, so the ring never needs NOP padding.
__device__ __forceinline__ void put_copy_linear(uint32_t *ring, uint64_t at, uint64_t mask,
                                                uint64_t src, uint64_t dst, uint32_t bytes) {
    ring[at & mask]       = kOpCopy | (kSubopCopyLinear << 8) | (1u << 28); // npd: DW2 has scopes
    ring[(at + 1) & mask] = bytes - 1;
    ring[(at + 2) & mask] = (kScopeSys << 18) | (kScopeSys << 26); // dst [19:18], src [27:26]
    ring[(at + 3) & mask] = (uint32_t) src;
    ring[(at + 4) & mask] = (uint32_t) (src >> 32);
    ring[(at + 5) & mask] = (uint32_t) dst;
    ring[(at + 6) & mask] = (uint32_t) (dst >> 32);
}

// Writes v to addr after the packets before it. Like an atomic to another GPU, it holds the engine
// for a round trip to the target (~4 us).
__device__ __forceinline__ void put_fence(uint32_t *ring, uint64_t at, uint64_t mask, uint64_t addr,
                                          uint32_t v) {
    ring[at & mask]       = kOpFence;
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = v;
}

__device__ __forceinline__ void put_atomic_add64(uint32_t *ring, uint64_t at, uint64_t mask,
                                                 uint64_t addr, uint64_t v) {
    ring[at & mask]       = kOpAtomic | (kScopeSys << 20) | (kAtomicAdd64 << 25);
    ring[(at + 1) & mask] = (uint32_t) addr;
    ring[(at + 2) & mask] = (uint32_t) (addr >> 32);
    ring[(at + 3) & mask] = (uint32_t) v;
    ring[(at + 4) & mask] = (uint32_t) (v >> 32);
    ring[(at + 5) & mask] = ring[(at + 6) & mask] = ring[(at + 7) & mask] = 0;
}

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
        PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtCreateQueueExt(node, HSA_QUEUE_SDMA_BY_ENG_ID, 100,
                                                       HSA_QUEUE_PRIORITY_NORMAL, engine, ring_,
                                                       ring_bytes_, nullptr, &res_));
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
inline uint32_t kfd_node_of(int device) {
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

} // namespace primus_turbo::zero_ep
