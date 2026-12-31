/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace primus_turbo::deep_ep::v2_sdma {

// User-mode SDMA queues of one device for the FlyDSL intranode V2 kernels, queue p to the p-th
// peer: made at the first use in a process, reused by every V2 runtime of the device with the same
// peers and never freed (the KFD is opened once and not closed). The pool is separate from
// ZeroEP's. `device_queues` is the device address of a sdma::DeviceQueue[num_queues] array
// (csrc/kernels/zero/common/sdma/sdma_queue.cuh); the kernels advance each queue's write cursor in
// it with no reservation, so every launch that posts on the pool has to be on one stream
// (primus_turbo/pytorch/deep_ep/v2_sdma.py checks that).
struct QueuePool {
    uint64_t         device_queues = 0;
    int              num_queues    = 0;
    uint64_t         ring_bytes    = 0;
    std::vector<int> engines;
};

// The KFD topology node of HIP device `device`, the same in every process of the machine.
int kfd_node(int device);

// The pool of `device` for peers on KFD nodes `peer_nodes`, in queue order.
std::shared_ptr<const QueuePool> queue_pool(int device, const std::vector<int> &peer_nodes);

} // namespace primus_turbo::deep_ep::v2_sdma
