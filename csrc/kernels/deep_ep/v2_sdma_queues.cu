/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Only builds that link the KFD thunk define PRIMUS_TURBO_V2_SDMA_QUEUES (setup.py).
#ifdef PRIMUS_TURBO_V2_SDMA_QUEUES

// ZeroEP's queue header serves one architecture; the device passes of the others compile nothing
// here.
#include "kernels/zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include "primus_turbo/deep_ep/v2_sdma.h"

#include "kernels/zero/common/sdma/sdma_queue.cuh"

#include <exception>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace primus_turbo::deep_ep::v2_sdma {

namespace {

using sdma::DeviceQueue;
using sdma::SdmaQueue;

// primus_turbo/flydsl/deep_ep/sdma.py reads the array with this stride (QUEUE_WORDS)
static_assert(sizeof(DeviceQueue) == 7 * sizeof(uint64_t),
              "update QUEUE_WORDS in primus_turbo/flydsl/deep_ep/sdma.py");

// What the queues of an architecture look like; none where the V2 kernels have no SDMA path yet.
struct ArchRule {
    // the SDMA engine of queue `index`, to the peer on KFD node `peer_node`, of a device on `node`
    int (*engine)(uint32_t node, uint32_t peer_node, int index);
    uint64_t ring_bytes; // a power of two
};

// The even engine KFD recommends for the node -> peer_node io link (sdma::link_engine); 0 (a PCIe
// engine) when there is no such link or no recommendation.
int link_engine(uint32_t node, uint32_t peer_node, int) {
    return std::max(sdma::link_engine(node, peer_node), 0);
}

// KFD refused a 256 KiB ring on gfx950, which ROCr's fragment allocator had carved out of a shared
// 2 MiB block (our reading of it: KFD wants the ring to be a whole GPU mapping); a 4 MiB ring gets
// blocks of its own and was accepted on gfx950 and gfx1250.
constexpr uint64_t kRingBytes = 4ull << 20;

const ArchRule *arch_rule(const std::string &arch) {
    static const ArchRule gfx1250{[](uint32_t, uint32_t, int index) { return index % 16; },
                                  kRingBytes};
    static const ArchRule gfx950{link_engine, kRingBytes};
    if (arch.rfind("gfx1250", 0) == 0)
        return &gfx1250;
    if (arch.rfind("gfx950", 0) == 0)
        return &gfx950;
    return nullptr;
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        PRIMUS_TURBO_CHECK_HIP(hipGetDevice(&previous_));
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(device));
    }
    ~DeviceGuard() { (void) hipSetDevice(previous_); }

private:
    int previous_ = 0;
};

// errno is not reported: the thunk frees the queue after a failed ioctl, which may change it.
SdmaQueue *make_queue(int device, uint32_t node, int index, int engine, uint64_t ring_bytes) {
    try {
        return new SdmaQueue(node, engine, ring_bytes);
    } catch (const std::exception &e) {
        HsaNodeProperties props{};
        (void) hsaKmtGetNodeProperties(node, &props);
        PRIMUS_TURBO_ERROR("DeepEP V2 SDMA: creating queue ", index, " on engine ", engine,
                           " of device ", device, " (KFD node ", node, ") failed: ", e.what(),
                           " (KFD may reject a ring that is not a whole GPU mapping, and "
                           "has no queue left once the engine's ",
                           props.NumSdmaQueuesPerEngine,
                           " user queues are taken by all processes, ROCr's own included)");
    }
}

struct Pool : QueuePool {
    std::vector<std::unique_ptr<SdmaQueue>> queues;
};

} // namespace

int kfd_node(int device) {
    // opens the KFD thunk once per process, and never closes it
    return static_cast<int>(sdma::kfd_node_of(device));
}

std::shared_ptr<const QueuePool> queue_pool(int device, const std::vector<int> &peer_nodes) {
    static std::mutex mu;
    // leaked on purpose: the queues live as long as the process, and tearing them down in a static
    // destructor would race the HIP runtime's own teardown
    static auto *pools =
        new std::map<std::pair<int, std::vector<int>>, std::shared_ptr<const QueuePool>>();
    std::lock_guard<std::mutex> lock(mu);
    const auto                  key   = std::make_pair(device, peer_nodes);
    auto                        found = pools->find(key);
    if (found != pools->end())
        return found->second;

    PRIMUS_TURBO_CHECK(!peer_nodes.empty(), "DeepEP V2 SDMA: a pool needs at least one peer");
    hipDeviceProp_t prop;
    PRIMUS_TURBO_CHECK_HIP(hipGetDeviceProperties(&prop, device));
    const ArchRule *rule = arch_rule(prop.gcnArchName);
    PRIMUS_TURBO_CHECK(rule != nullptr, "the DeepEP V2 SDMA path does not run on ",
                       prop.gcnArchName);
    const uint32_t node = static_cast<uint32_t>(kfd_node(device));
    DeviceGuard    guard(device);

    auto                     pool = std::make_shared<Pool>();
    std::vector<DeviceQueue> dq;
    for (size_t i = 0; i < peer_nodes.size(); i++) {
        const int engine =
            rule->engine(node, static_cast<uint32_t>(peer_nodes[i]), static_cast<int>(i));
        pool->queues.push_back(std::unique_ptr<SdmaQueue>(
            make_queue(device, node, static_cast<int>(i), engine, rule->ring_bytes)));
        pool->engines.push_back(engine);
        dq.push_back(pool->queues.back()->device_queue());
    }
    // never freed, like the pool that holds it (see `pools`); a failed copy leaks these few bytes
    // and raises
    void *dq_dev = nullptr;
    PRIMUS_TURBO_CHECK_HIP(hipMalloc(&dq_dev, sizeof(DeviceQueue) * dq.size()));
    PRIMUS_TURBO_CHECK_HIP(
        hipMemcpy(dq_dev, dq.data(), sizeof(DeviceQueue) * dq.size(), hipMemcpyHostToDevice));
    pool->device_queues = (uint64_t) dq_dev;
    pool->num_queues    = static_cast<int>(dq.size());
    pool->ring_bytes    = rule->ring_bytes;
    (*pools)[key]       = pool;
    return pool;
}

} // namespace primus_turbo::deep_ep::v2_sdma

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
#endif // PRIMUS_TURBO_V2_SDMA_QUEUES
