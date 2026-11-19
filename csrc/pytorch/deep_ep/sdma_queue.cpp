/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Guarded by DISABLE_SDMA_QUEUES so the extension still builds without libhsakmt.a.
#ifndef DISABLE_SDMA_QUEUES

#include "sdma_queue.hpp"

#include <cstring>
#include <hip/hip_runtime.h>
#include <hsakmt/hsakmt.h>
#include <mutex>
#include <stdexcept>
#include <string>

namespace primus_turbo::pytorch::deep_ep {

namespace {

void check_kmt(HSAKMT_STATUS status, const char *what) {
    if (status != HSAKMT_STATUS_SUCCESS)
        throw std::runtime_error(std::string("SDMA queue: ") + what +
                                 " failed with HSAKMT status " +
                                 std::to_string(static_cast<int>(status)));
}

void check_hip(hipError_t status, const char *what) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string("SDMA queue: ") + what +
                                 " failed: " + hipGetErrorString(status));
}

std::once_flag g_kfd_once;
uint32_t       g_num_nodes = 0;

void open_kfd() {
    std::call_once(g_kfd_once, [] {
        check_kmt(hsaKmtOpenKFD(), "hsaKmtOpenKFD");
        HsaSystemProperties props{};
        check_kmt(hsaKmtAcquireSystemProperties(&props), "hsaKmtAcquireSystemProperties");
        g_num_nodes = props.NumNodes;
    });
}

// KFD topology node of a HIP device, matched on PCI domain / bus / device: HIP_VISIBLE_DEVICES
// renumbers HIP devices but not KFD nodes.
uint32_t kfd_node_of(int device) {
    open_kfd();
    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
    for (uint32_t node = 0; node < g_num_nodes; ++node) {
        HsaNodeProperties props{};
        if (hsaKmtGetNodeProperties(node, &props) != HSAKMT_STATUS_SUCCESS ||
            props.NumFComputeCores == 0)
            continue;
        // LocationId packs bus into [15:8] and device into [7:3]
        if (static_cast<int>(props.Domain) == prop.pciDomainID &&
            static_cast<int>((props.LocationId >> 8) & 0xFF) == prop.pciBusID &&
            static_cast<int>((props.LocationId >> 3) & 0x1F) == prop.pciDeviceID)
            return node;
    }
    throw std::runtime_error("SDMA queue: no KFD node for HIP device " + std::to_string(device));
}

// An even engine of KFD's recommended mask: a doorbell a kernel writes does not start the user
// queues of odd engines (ROCM-32598; seen on every odd XGMI engine of MI355X). The lowest even bit,
// else the even engine below the lowest odd one, as rocSHMEM's anvil chooses.
uint32_t usable_engine(uint32_t mask) {
    const uint32_t even = mask & 0x55555555u;
    return even != 0 ? __builtin_ctz(even) : (__builtin_ctz(mask) & ~1u);
}

// The engine for the src -> dst io link; 0 (a PCIe engine) when there is no such link or no
// recommendation.
uint32_t recommended_engine(uint32_t src_node, uint32_t dst_node) {
    HsaNodeProperties props{};
    if (src_node == dst_node ||
        hsaKmtGetNodeProperties(src_node, &props) != HSAKMT_STATUS_SUCCESS || props.NumIOLinks == 0)
        return 0;
    std::vector<HsaIoLinkProperties> links(props.NumIOLinks);
    if (hsaKmtGetNodeIoLinkProperties(src_node, props.NumIOLinks, links.data()) !=
        HSAKMT_STATUS_SUCCESS)
        return 0;
    for (const auto &link : links) {
        if (link.NodeTo != dst_node)
            continue;
        return link.RecSdmaEngIdMask == 0 ? 0 : usable_engine(link.RecSdmaEngIdMask);
    }
    return 0;
}

} // namespace

struct SdmaQueues::Queue {
    void            *ring = nullptr;
    HsaQueueResource resource{};
    uint32_t         engine = 0;

    Queue(uint32_t node, uint32_t engine_id) : engine(engine_id) {
        // uncached, so the kernel's packet stores need no L2 writeback before the doorbell
        HsaMemFlags flags{};
        flags.ui32.NonPaged      = 1;
        flags.ui32.HostAccess    = 1;
        flags.ui32.PageSize      = HSA_PAGE_SIZE_4KB;
        flags.ui32.NoNUMABind    = 1;
        flags.ui32.ExecuteAccess = 1;
        flags.ui32.Uncached      = 1;
        try {
            check_kmt(hsaKmtAllocMemory(node, kRingBytes, flags, &ring), "hsaKmtAllocMemory");
            std::memset(ring, 0, kRingBytes);
            check_kmt(hsaKmtMapMemoryToGPU(ring, kRingBytes, nullptr), "hsaKmtMapMemoryToGPU");
            const HSAKMT_STATUS status = hsaKmtCreateQueueExt(node, HSA_QUEUE_SDMA_BY_ENG_ID, 100,
                                                              HSA_QUEUE_PRIORITY_MAXIMUM, engine_id,
                                                              ring, kRingBytes, nullptr, &resource);
            if (status == HSAKMT_STATUS_NO_MEMORY) {
                HsaNodeProperties props{};
                (void) hsaKmtGetNodeProperties(node, &props);
                throw std::runtime_error(
                    "SDMA queue: no free user queue on SDMA engine " + std::to_string(engine_id) +
                    " (KFD gives " + std::to_string(props.NumSdmaQueuesPerEngine) +
                    " per engine to all processes, ROCr's own copies included); an earlier "
                    "process's queues may not be reclaimed yet");
            }
            check_kmt(status, "hsaKmtCreateQueueExt");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Queue() { release(); }

    void release() noexcept {
        if (resource.QueueId) {
            (void) hsaKmtDestroyQueue(resource.QueueId);
            resource.QueueId = 0;
        }
        if (ring) {
            (void) hsaKmtUnmapMemoryToGPU(ring);
            (void) hsaKmtFreeMemory(ring, kRingBytes);
            ring = nullptr;
        }
    }
};

int SdmaQueues::kfd_node(int device) {
    return static_cast<int>(kfd_node_of(device));
}

SdmaQueues::SdmaQueues(int local_device, const std::vector<int> &peer_nodes) {
    const uint32_t local_node = kfd_node_of(local_device);
    try {
        const size_t cursor_bytes = 2 * peer_nodes.size() * sizeof(int64_t);
        check_hip(hipSetDevice(local_device), "hipSetDevice");
        check_hip(hipExtMallocWithFlags(reinterpret_cast<void **>(&cursors_), cursor_bytes,
                                        hipDeviceMallocUncached),
                  "hipExtMallocWithFlags");
        check_hip(hipMemset(cursors_, 0, cursor_bytes), "hipMemset");
        for (int peer_node : peer_nodes) {
            queues_.push_back(
                peer_node < 0
                    ? nullptr
                    : new Queue(local_node,
                                recommended_engine(local_node, static_cast<uint32_t>(peer_node))));
        }
    } catch (...) {
        destroy();
        throw;
    }
}

SdmaQueues::~SdmaQueues() {
    destroy();
}

void SdmaQueues::destroy() {
    for (Queue *queue : queues_)
        delete queue;
    queues_.clear();
    if (cursors_ != nullptr) {
        (void) hipFree(cursors_);
        cursors_ = nullptr;
    }
}

torch::Tensor SdmaQueues::handles() const {
    auto out = torch::empty({static_cast<int64_t>(queues_.size()), 4}, torch::kInt64);
    auto acc = out.accessor<int64_t, 2>();
    for (size_t i = 0; i < queues_.size(); ++i) {
        if (queues_[i] == nullptr) {
            for (int k = 0; k < 4; ++k)
                acc[i][k] = 0;
            continue;
        }
        const auto &r = queues_[i]->resource;
        acc[i][0]     = reinterpret_cast<int64_t>(queues_[i]->ring);
        acc[i][1]     = reinterpret_cast<int64_t>(r.Queue_read_ptr);
        acc[i][2]     = reinterpret_cast<int64_t>(r.Queue_write_ptr);
        acc[i][3]     = reinterpret_cast<int64_t>(r.Queue_DoorBell);
    }
    return out;
}

std::vector<int> SdmaQueues::engine_ids() const {
    std::vector<int> ids;
    for (const Queue *queue : queues_)
        ids.push_back(queue == nullptr ? -1 : static_cast<int>(queue->engine));
    return ids;
}

} // namespace primus_turbo::pytorch::deep_ep

#endif // DISABLE_SDMA_QUEUES
