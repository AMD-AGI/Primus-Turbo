/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <torch/types.h>
#include <vector>

namespace primus_turbo::pytorch::deep_ep {

// KFD SDMA queues that a kernel drives itself: it writes packets into a queue's ring and rings its
// doorbell. One queue per peer device, each on the engine KFD recommends for the XGMI link to that
// peer (TensileLite's SdmaQueue.hpp, as in DDEle/attn-a2a-demo). Rings are 256 KiB, uncached, and
// wptr / rptr / doorbell count bytes monotonically; a packet lands at (wptr % ring size).
class SdmaQueues {
public:
    static constexpr int64_t kRingBytes = 256 * 1024;

    // peer_nodes: the KFD topology node of each peer (kfd_node on the peer's process); a negative
    // entry gets no queue and a zero row in handles()
    SdmaQueues(int local_device, const std::vector<int> &peer_nodes);
    ~SdmaQueues();

    SdmaQueues(const SdmaQueues &)            = delete;
    SdmaQueues &operator=(const SdmaQueues &) = delete;

    // KFD topology node of a HIP device of this process
    static int kfd_node(int device);

    // int64 [num_peers, 4] on the CPU: ring base, rptr address, wptr address, doorbell address
    torch::Tensor handles() const;
    // Address of the queues' reserve cursors, then their committed cursors (int64 [2 * num_peers],
    // bytes from the empty ring), for the producers of every kernel. Uncached device memory:
    // kernels that run at once may sit on different XCDs, whose L2s do not see each other's cached
    // lines.
    int64_t          cursors() const { return reinterpret_cast<int64_t>(cursors_); }
    std::vector<int> engine_ids() const;
    int64_t          ring_bytes() const { return kRingBytes; }
    void             destroy();

private:
    struct Queue;
    std::vector<Queue *> queues_;
    int64_t             *cursors_ = nullptr;
};

} // namespace primus_turbo::pytorch::deep_ep
