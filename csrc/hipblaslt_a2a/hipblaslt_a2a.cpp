/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * hipBLASLt GEMM_A2A (experimental feature, revision 3) for the Ulysses projections: a GEMM with
 * the all-to-all fused as an epilogue (GemmA2A: D's feature shards pushed to their owners) or as a
 * prologue (A2AGemm: B's token blocks gathered from their owners before the main loop).
 *
 * The copy-engine queues are created as in rocm-libraries'
 * projects/hipblaslt/clients/samples/30_hipblaslt_a2a_sdma/sample_a2a_sdma.cpp (MIT). Memory (flag
 * regions, receive buffers, B) is allocated and IPC-exchanged by the Python side; this module only
 * takes the addresses. It is built against a hipBLASLt whose shared object is renamed
 * libhipblaslt-a2a.so and must be imported with RTLD_DEEPBIND, so that its hipblasLt* symbols do
 * not bind to the hipBLASLt PyTorch already loaded.
 **************************************************************************************************/

#include <hip/hip_runtime.h>

#ifndef ROCM_ENABLE_EXPERIMENTAL_APIS
#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#endif
#include <hipblaslt/hipblaslt-experimental.h>
#include <hipblaslt/hipblaslt.h>

#if !defined(HIPBLASLT_EXPERIMENTAL_GEMM_A2A) || HIPBLASLT_EXPERIMENTAL_GEMM_A2A != 3
#error "hipblaslt_a2a is written for revision 3 of hipBLASLt's experimental GEMM_A2A feature"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "epoch_barrier.h"
#include "third_party/SdmaQueue.hpp"

namespace py = pybind11;

namespace primus_turbo::hipblaslt_a2a {

namespace {

void check_lt(hipblasStatus_t s, const char *what) {
    if (s != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("hipblaslt_a2a: ") + what + " failed with status " +
                                 std::to_string(static_cast<int>(s)));
}

void check_hip(hipError_t e, const char *what) {
    if (e != hipSuccess) {
        (void) hipGetLastError();
        throw std::runtime_error(std::string("hipblaslt_a2a: ") + what + ": " +
                                 hipGetErrorString(e));
    }
}

constexpr uint64_t kMaxWorkspaceBytes = 64ull << 20;

std::string pci_bus_id(int device) {
    char buf[64] = {};
    check_hip(hipDeviceGetPCIBusId(buf, sizeof(buf), device), "hipDeviceGetPCIBusId");
    return std::string(buf);
}

int device_by_pci_bus_id(const std::string &bus_id) {
    int device = -1;
    check_hip(hipDeviceGetByPCIBusId(&device, bus_id.c_str()), "hipDeviceGetByPCIBusId");
    return device;
}

size_t flag_bytes(uint32_t channels) {
    size_t bytes = 0;
    check_lt(hipblasLtExperimentalDeviceCommFlagBytes(channels, &bytes),
             "hipblasLtExperimentalDeviceCommFlagBytes");
    return bytes;
}

} // namespace

// One rank's view of a group: its copy-engine queues, the flag regions every hipBLASLt handle
// registers, the barrier slots, and one hipBLASLt handle per HIP stream (a handle is not safe for
// concurrent use across streams).
class Comm {
public:
    Comm(int rank, int world, const std::vector<int> &devices, uint32_t channels,
         const std::vector<uintptr_t> &flag_ptrs, const std::vector<uintptr_t> &barrier_ptrs,
         int sdma_rotate)
        : rank_(rank), world_(world), channels_(channels), barrier_ptrs_(barrier_ptrs) {
        if (world < 2 || world > kMaxWorld || rank < 0 || rank >= world)
            throw std::runtime_error("hipblaslt_a2a: world must be in [2, " +
                                     std::to_string(kMaxWorld) + "] and rank in [0, world)");
        if (static_cast<int>(devices.size()) != world ||
            static_cast<int>(flag_ptrs.size()) != world ||
            static_cast<int>(barrier_ptrs.size()) != world)
            throw std::runtime_error(
                "hipblaslt_a2a: need one device, flag region and barrier region per rank");
        if (channels == 0)
            throw std::runtime_error("hipblaslt_a2a: need at least one channel");
        const int rev = hipblasLtExperimentalGetFeatureRevision("GEMM_A2A");
        if (rev != HIPBLASLT_EXPERIMENTAL_GEMM_A2A)
            throw std::runtime_error(
                "hipblaslt_a2a: the loaded hipBLASLt provides GEMM_A2A revision " +
                std::to_string(rev) + ", built for " +
                std::to_string(HIPBLASLT_EXPERIMENTAL_GEMM_A2A));

        int cur = -1;
        check_hip(hipGetDevice(&cur), "hipGetDevice");
        if (cur != devices[rank])
            throw std::runtime_error("hipblaslt_a2a: current device " + std::to_string(cur) +
                                     " is not this rank's device " + std::to_string(devices[rank]));
        device_ = cur;
        for (int j = 0; j < world; ++j) {
            if (j == rank)
                continue;
            const hipError_t e = hipDeviceEnablePeerAccess(devices[j], 0);
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
                check_hip(e, "hipDeviceEnablePeerAccess");
            (void) hipGetLastError();
        }

        flags_.reserve(world);
        for (uintptr_t p : flag_ptrs)
            flags_.push_back(reinterpret_cast<void *>(p));

        // One queue per rank in rank order, entry `rank` the loopback queue (unused by a prologue).
        namespace TC = TensileLite::Client;
        queues_.assign(world, hipblasLtExperimentalSdmaQueue_t{});
        const uint32_t src_node = TC::sdmaNodeIdForDevice(devices[rank]);
        const size_t   engines  = TC::sdmaRecommendedEngineCount(devices[rank], devices);
        for (const TC::SdmaQueuePlan &p :
             TC::sdmaQueuePlan(devices, devices[rank], /*directMask=*/0, engines)) {
            const uint32_t dst_node = TC::sdmaNodeIdForDevice(devices[p.peer]);
            owned_queues_.push_back(std::make_unique<TC::SdmaQueue>(
                src_node, TC::sdmaPlanEngine(src_node, dst_node, p, sdma_rotate)));
            const HsaQueueResource &q = owned_queues_.back()->queueResource();
            queues_[p.peer] = {owned_queues_.back()->ringBase(), (void *) q.Queue_read_ptr_aql,
                               (void *) q.Queue_write_ptr_aql, (void *) q.Queue_DoorBell_aql};
        }
    }

    ~Comm() {
        (void) hipDeviceSynchronize();
        (void) hipGetLastError();
        for (auto &kv : handles_)
            (void) hipblasLtDestroy(kv.second);
    }

    Comm(const Comm &)            = delete;
    Comm &operator=(const Comm &) = delete;

    int                                                  rank() const { return rank_; }
    int                                                  world() const { return world_; }
    uint32_t                                             channels() const { return channels_; }
    const std::vector<hipblasLtExperimentalSdmaQueue_t> &queues() const { return queues_; }

    hipblasLtHandle_t handle(uintptr_t stream) {
        auto it = handles_.find(stream);
        if (it != handles_.end())
            return it->second;
        hipblasLtHandle_t h = nullptr;
        check_lt(hipblasLtCreate(&h), "hipblasLtCreate");
        const hipblasStatus_t s = hipblasLtExperimentalSetDeviceComm_v2(
            h, static_cast<uint32_t>(rank_), static_cast<uint32_t>(world_), channels_,
            flags_.data(),
            /*peerRelation=*/nullptr);
        if (s != HIPBLAS_STATUS_SUCCESS) {
            (void) hipblasLtDestroy(h);
            check_lt(s, "hipblasLtExperimentalSetDeviceComm_v2");
        }
        handles_.emplace(stream, h);
        return h;
    }

    void barrier(uint64_t epoch, uintptr_t stream) {
        launch_epoch_barrier(barrier_ptrs_, rank_, world_, epoch,
                             reinterpret_cast<hipStream_t>(stream));
    }

private:
    int                                                          rank_;
    int                                                          world_;
    int                                                          device_ = -1;
    uint32_t                                                     channels_;
    std::vector<void *>                                          flags_;
    std::vector<uintptr_t>                                       barrier_ptrs_;
    std::vector<std::unique_ptr<TensileLite::Client::SdmaQueue>> owned_queues_;
    std::vector<hipblasLtExperimentalSdmaQueue_t>                queues_;
    std::unordered_map<uintptr_t, hipblasLtHandle_t>             handles_;
};

// One bf16 GEMM shape with a fused all-to-all, on the handle of one stream. hipBLASLt is column
// major: D (m x n, feature-major, i.e. a row-major [n, m] tensor) = op(A) * B, B a row-major [n, k]
// tensor; A is a row-major [m, k] tensor with trans_a (TN) or a row-major [k, m] tensor without
// (NN). Epilogue (GemmA2A): the m features of D are split into `world` shards, shard j landing in
// rank j's receive buffer [source, n, m / world]. Prologue (A2AGemm): B is gathered, block r of
// every rank's B [destination, n, k / world] forming this rank's K run; with keep the staging
// buffer keeps the gathered B as a row-major [n, k] tensor.
class FusedGemm {
public:
    FusedGemm(std::shared_ptr<Comm> comm, uintptr_t stream, bool prologue, bool trans_a, int64_t m,
              int64_t n, int64_t k, bool keep, const std::vector<uintptr_t> &peers,
              uintptr_t staging)
        : comm_(std::move(comm)), stream_(stream), prologue_(prologue) {
        const int world = comm_->world();
        if (m <= 0 || n <= 0 || k <= 0)
            throw std::runtime_error("hipblaslt_a2a: GEMM extents must be positive");
        if ((prologue ? k : m) % world != 0)
            throw std::runtime_error("hipblaslt_a2a: the exchanged extent must divide by world");
        if (keep && !prologue)
            throw std::runtime_error("hipblaslt_a2a: keep applies to a prologue only");
        if (static_cast<int>(peers.size()) != world)
            throw std::runtime_error("hipblaslt_a2a: need one peer pointer per rank");
        if (prologue && staging == 0)
            throw std::runtime_error("hipblaslt_a2a: a prologue needs a staging buffer");
        handle_ = comm_->handle(stream);

        check_lt(trans_a ? hipblasLtMatrixLayoutCreate(&lay_[0], HIP_R_16BF, k, m, k)
                         : hipblasLtMatrixLayoutCreate(&lay_[0], HIP_R_16BF, m, k, m),
                 "layout A");
        check_lt(hipblasLtMatrixLayoutCreate(&lay_[1], HIP_R_16BF, k, n, k), "layout B");
        check_lt(hipblasLtMatrixLayoutCreate(&lay_[2], HIP_R_16BF, m, n, m), "layout C");
        check_lt(hipblasLtMatrixLayoutCreate(&lay_[3], HIP_R_16BF, m, n, m), "layout D");

        check_lt(hipblasLtExperimentalFusionCreate(&fused_), "hipblasLtExperimentalFusionCreate");
        if (prologue) {
            check_lt(hipblasLtExperimentalFusionAddPrologue(
                         fused_, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX),
                     "hipblasLtExperimentalFusionAddPrologue");
            set_peers(peers);
            set_staging(staging);
            if (keep) {
                const uint32_t on = 1;
                set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP, &on, sizeof(on),
                    "STAGING_KEEP");
            }
        } else {
            check_lt(hipblasLtExperimentalFusionAddEpilogue(
                         fused_, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX),
                     "hipblasLtExperimentalFusionAddEpilogue");
            set_peers(peers);
            const int64_t extent = m;
            set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &extent, sizeof(extent), "EXTENT");
        }
        const auto &q = comm_->queues();
        set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, q.data(), q.size() * sizeof(q[0]),
            "SDMA_QUEUES");
        const hipblasLtExperimentalA2ACompletionMode_t completion =
            HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
        set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &completion, sizeof(completion),
            "COMPLETION_MODE");
        set_channel(0);

        check_lt(hipblasLtMatmulDescCreate(&mm_, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                 "hipblasLtMatmulDescCreate");
        const hipblasOperation_t op_a = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N, op_b = HIPBLAS_OP_N;
        check_lt(
            hipblasLtMatmulDescSetAttribute(mm_, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
            "TRANSA");
        check_lt(
            hipblasLtMatmulDescSetAttribute(mm_, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
            "TRANSB");
        check_lt(hipblasLtMatmulDescSetAttribute(
                     mm_,
                     prologue ? HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE
                              : HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
                     &fused_, sizeof(fused_)),
                 "FUSED_PROLOGUE / FUSED_EPILOGUE");

        check_lt(hipblasLtMatmulPreferenceCreate(&pref_), "hipblasLtMatmulPreferenceCreate");
        check_lt(
            hipblasLtMatmulPreferenceSetAttribute(pref_, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &kMaxWorkspaceBytes, sizeof(kMaxWorkspaceBytes)),
            "MAX_WORKSPACE_BYTES");
        int found = 0;
        check_lt(hipblasLtMatmulAlgoGetHeuristic(handle_, mm_, lay_[0], lay_[1], lay_[2], lay_[3],
                                                 pref_, 1, &heur_, &found),
                 "hipblasLtMatmulAlgoGetHeuristic");
        if (found == 0)
            throw std::runtime_error(
                std::string("hipblaslt_a2a: no ") + (prologue ? "A2AGemm" : "GemmA2A") +
                " solution for m=" + std::to_string(m) + " n=" + std::to_string(n) +
                " k=" + std::to_string(k) + (trans_a ? " (TN)" : " (NN)"));
    }

    ~FusedGemm() {
        if (mm_)
            (void) hipblasLtMatmulDescDestroy(mm_);
        if (fused_)
            (void) hipblasLtExperimentalFusionDestroy(fused_);
        for (auto l : lay_)
            if (l)
                (void) hipblasLtMatrixLayoutDestroy(l);
        if (pref_)
            (void) hipblasLtMatmulPreferenceDestroy(pref_);
    }

    FusedGemm(const FusedGemm &)            = delete;
    FusedGemm &operator=(const FusedGemm &) = delete;

    size_t workspace_bytes() const { return heur_.workspaceSize; }

    // peers: the receive buffers of this launch (epilogue) or the peers' B (prologue); empty keeps
    // the previous ones. staging: this launch's staging buffer (prologue), 0 keeps the previous
    // one.
    void launch(uint32_t channel, uintptr_t a, uintptr_t b, uintptr_t c, uintptr_t d, float beta,
                const std::vector<uintptr_t> &peers, uintptr_t staging, uintptr_t workspace,
                size_t workspace_bytes, uintptr_t stream) {
        if (stream != stream_)
            throw std::runtime_error("hipblaslt_a2a: launched on another stream than the handle's");
        if (channel >= comm_->channels())
            throw std::runtime_error("hipblaslt_a2a: bad channel");
        if (workspace_bytes < heur_.workspaceSize)
            throw std::runtime_error("hipblaslt_a2a: workspace too small");
        if (!peers.empty())
            set_peers(peers);
        if (prologue_ && staging != 0)
            set_staging(staging);
        set_channel(channel);
        const float alpha = 1.0f;
        check_lt(hipblasLtMatmul(handle_, mm_, &alpha, reinterpret_cast<const void *>(a), lay_[0],
                                 reinterpret_cast<const void *>(b), lay_[1], &beta,
                                 reinterpret_cast<const void *>(c ? c : d), lay_[2],
                                 reinterpret_cast<void *>(d), lay_[3], &heur_.algo,
                                 reinterpret_cast<void *>(workspace), workspace_bytes,
                                 reinterpret_cast<hipStream_t>(stream)),
                 "hipblasLtMatmul");
    }

private:
    void set(hipblasLtExperimentalFusionAttribute_t attr, const void *buf, size_t size,
             const char *what) {
        check_lt(hipblasLtExperimentalFusionSetAttribute(fused_, attr, buf, size), what);
    }

    void set_peers(const std::vector<uintptr_t> &peers) {
        if (static_cast<int>(peers.size()) != comm_->world())
            throw std::runtime_error("hipblaslt_a2a: need one peer pointer per rank");
        std::vector<void *> ptrs;
        ptrs.reserve(peers.size());
        for (uintptr_t p : peers)
            ptrs.push_back(reinterpret_cast<void *>(p));
        if (prologue_)
            set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS, ptrs.data(),
                ptrs.size() * sizeof(void *), "PEER_B_PTRS");
        else
            set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, ptrs.data(),
                ptrs.size() * sizeof(void *), "RECV_PTRS");
    }

    void set_staging(uintptr_t staging) {
        if (staging % 128 != 0)
            throw std::runtime_error("hipblaslt_a2a: the staging buffer must be 128-byte aligned");
        void *p = reinterpret_cast<void *>(staging);
        set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER, &p, sizeof(p), "STAGING_BUFFER");
    }

    void set_channel(uint32_t channel) {
        set(HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL, &channel, sizeof(channel), "COMM_CHANNEL");
    }

    std::shared_ptr<Comm>                   comm_;
    uintptr_t                               stream_;
    bool                                    prologue_;
    hipblasLtHandle_t                       handle_ = nullptr;
    hipblasLtMatmulPreference_t             pref_   = nullptr;
    std::array<hipblasLtMatrixLayout_t, 4>  lay_{};
    hipblasLtExperimentalFusionDescriptor_t fused_ = nullptr;
    hipblasLtMatmulDesc_t                   mm_    = nullptr;
    hipblasLtMatmulHeuristicResult_t        heur_{};
};

} // namespace primus_turbo::hipblaslt_a2a

PYBIND11_MODULE(_hipblaslt_a2a, m) {
    using namespace primus_turbo::hipblaslt_a2a;
    m.doc() = "hipBLASLt GEMM_A2A (experimental, revision 3) for the Ulysses projections";
    m.attr("GEMM_A2A_REVISION")  = HIPBLASLT_EXPERIMENTAL_GEMM_A2A;
    m.attr("MAX_WORLD")          = kMaxWorld;
    m.attr("BARRIER_SLOT_BYTES") = kBarrierSlotBytes;
    m.def("flag_bytes", &flag_bytes, py::arg("channels"));
    m.def("pci_bus_id", &pci_bus_id, py::arg("device"));
    m.def("device_by_pci_bus_id", &device_by_pci_bus_id, py::arg("bus_id"));

    py::class_<Comm, std::shared_ptr<Comm>>(m, "Comm")
        .def(py::init<int, int, const std::vector<int> &, uint32_t, const std::vector<uintptr_t> &,
                      const std::vector<uintptr_t> &, int>(),
             py::arg("rank"), py::arg("world"), py::arg("devices"), py::arg("channels"),
             py::arg("flag_ptrs"), py::arg("barrier_ptrs"), py::arg("sdma_rotate") = -1)
        .def("barrier", &Comm::barrier, py::arg("epoch"), py::arg("stream"))
        .def_property_readonly("rank", &Comm::rank)
        .def_property_readonly("world", &Comm::world)
        .def_property_readonly("channels", &Comm::channels);

    py::class_<FusedGemm>(m, "FusedGemm")
        .def(py::init<std::shared_ptr<Comm>, uintptr_t, bool, bool, int64_t, int64_t, int64_t, bool,
                      const std::vector<uintptr_t> &, uintptr_t>(),
             py::arg("comm"), py::arg("stream"), py::arg("prologue"), py::arg("trans_a"),
             py::arg("m"), py::arg("n"), py::arg("k"), py::arg("keep"), py::arg("peers"),
             py::arg("staging"))
        .def_property_readonly("workspace_bytes", &FusedGemm::workspace_bytes)
        .def("launch", &FusedGemm::launch, py::arg("channel"), py::arg("a"), py::arg("b"),
             py::arg("c"), py::arg("d"), py::arg("beta"), py::arg("peers"), py::arg("staging"),
             py::arg("workspace"), py::arg("workspace_bytes"), py::arg("stream"));
}
