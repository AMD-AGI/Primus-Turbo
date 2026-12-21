/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// User-mode SDMA queues created through the KFD thunk, with rings in device memory so a kernel can
// write packets, advance the write pointer and ring the doorbell. The packet encodings are per
// architecture, common/sdma/<arch>/packets.cuh: SDMA 7.x on gfx1250, SDMA 4.4 on gfx950;
// everything here is shared.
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

#include "kernels/zero/common/arch/arch.cuh"
#include "primus_turbo/macros.h"

// The packet encodings of the architecture (constants and put_*).
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
#include "kernels/zero/common/sdma/gfx1250/packets.cuh"
#else
#include "kernels/zero/common/sdma/gfx950/packets.cuh"
#endif

namespace primus_turbo::sdma {

// Everything a kernel needs to post on one queue. `w` (bytes, monotonic) lives in device memory
// and only the posting kernels advance it; `r` is the last rptr value reserve read (gfx1250), which
// the engine has reached. ring_bytes is a power of two.
struct DeviceQueue {
    uint32_t *ring;
    uint64_t  ring_bytes;
    uint64_t *wptr;
    uint64_t *doorbell;
    uint64_t *rptr;
    uint64_t  w;
    uint64_t  r;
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
        auto          *rptr = (uint64_t *) res_.Queue_read_ptr_aql;
        const uint64_t r    = __atomic_load_n(rptr, __ATOMIC_ACQUIRE);
        return {ring_,
                ring_bytes_,
                (uint64_t *) res_.Queue_write_ptr_aql,
                res_.Queue_DoorBell_aql,
                rptr,
                r,
                r};
    }
    uint64_t        ring_bytes() const { return ring_bytes_; }
    const uint32_t *ring() const { return ring_; }
    // Bytes the engine has read / the posts have written (host memory).
    uint64_t rptr() const {
        return __atomic_load_n((const uint64_t *) res_.Queue_read_ptr_aql, __ATOMIC_ACQUIRE);
    }
    uint64_t wptr() const {
        return __atomic_load_n((const uint64_t *) res_.Queue_write_ptr_aql, __ATOMIC_ACQUIRE);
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

// The SDMA engines of KFD node `node` (ids 0 .. n - 1: the PCIe ones, then the xGMI ones).
inline int num_engines(uint32_t node) {
    HsaNodeProperties np{};
    PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtGetNodeProperties(node, &np));
    return (int) (np.NumSdmaEngines + np.NumSdmaXgmiEngines);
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

// As above with queue i on engine (first_engine + i) % 16 (gfx1250: KFD recommends every engine for
// every link).
inline std::shared_ptr<QueuePool> queue_pool(const std::string &owner, int device, int num_queues,
                                             uint64_t ring_bytes, int first_engine = 0) {
    std::vector<int> engines;
    for (int i = 0; i < num_queues; i++)
        engines.push_back((first_engine + i) % 16);
    return queue_pool(owner, device, engines, ring_bytes);
}

} // namespace primus_turbo::sdma
