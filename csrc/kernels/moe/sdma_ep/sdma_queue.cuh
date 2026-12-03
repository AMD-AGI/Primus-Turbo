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

namespace primus_turbo::sdma_ep {

// Packet layouts as in ROCr's BlitSdmaV6 / the Linux SDMA 7.x headers.
constexpr uint32_t kOpCopy = 1, kSubopCopyLinear = 0, kOpAtomic = 10, kAtomicAdd64 = 47;
constexpr uint32_t kScopeSys   = 3;
constexpr uint32_t kCopyDwords = 7, kAtomicDwords = 8;

__device__ __forceinline__ void put_copy_linear(uint32_t *dw, uint64_t src, uint64_t dst,
                                                uint32_t bytes) {
    dw[0] = kOpCopy | (kSubopCopyLinear << 8) | (1u << 28); // npd: DW2 carries scope hints
    dw[1] = bytes - 1;
    dw[2] = (kScopeSys << 18) | (kScopeSys << 26); // dst_scope [19:18], src_scope [27:26]
    dw[3] = (uint32_t) src;
    dw[4] = (uint32_t) (src >> 32);
    dw[5] = (uint32_t) dst;
    dw[6] = (uint32_t) (dst >> 32);
}

__device__ __forceinline__ void put_atomic_add64(uint32_t *dw, uint64_t addr, uint64_t v) {
    dw[0] = kOpAtomic | (kScopeSys << 20) | (kAtomicAdd64 << 25);
    dw[1] = (uint32_t) addr;
    dw[2] = (uint32_t) (addr >> 32);
    dw[3] = (uint32_t) v;
    dw[4] = (uint32_t) (v >> 32);
    dw[5] = dw[6] = dw[7] = 0;
}

// Everything a kernel needs to post on one queue. `w` (bytes, monotonic) lives in device memory
// and only the posting kernels advance it.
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
    const uint32_t       loc = (b << 8) | (d << 3) | f;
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

} // namespace primus_turbo::sdma_ep
