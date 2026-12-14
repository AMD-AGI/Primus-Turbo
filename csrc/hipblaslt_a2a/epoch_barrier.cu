/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Device-side rank barrier on the caller's stream, used before every hipBLASLt GEMM_A2A prologue
 * launch: the prologue reads each peer's B as soon as it starts, and the library leaves it to the
 * caller to make every rank's B written and visible first. The barrier is ordered after the kernel
 * that wrote this rank's B and before the GEMM, so the host never blocks.
 *
 * Every rank owns `world` 64-bit slots in IPC-shared uncached memory. Barrier number `epoch` (the
 * callers count barriers in the same order on every rank, starting at 1) stores `epoch` into slot
 * `rank` of every peer and waits until all of its own peer slots reach `epoch`. The slots only
 * grow, so a peer that is already one barrier ahead does not confuse this one, and nothing is
 * reset.
 **************************************************************************************************/

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "epoch_barrier.h"

namespace primus_turbo::hipblaslt_a2a {

namespace {

struct SlotPtrs {
    uint64_t *p[kMaxWorld];
};

__global__ void epoch_barrier_kernel(SlotPtrs slots, int rank, int world, uint64_t epoch) {
    const int peer = threadIdx.x;
    if (peer < world && peer != rank) {
        // this rank's earlier writes (B, written by the preceding kernel on this stream) become
        // visible system-wide, including to the peer's SDMA engines, before the peer sees the epoch
        __threadfence_system();
        __hip_atomic_store(slots.p[peer] + rank, epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(slots.p[rank] + peer, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
}

} // namespace

void launch_epoch_barrier(const std::vector<uintptr_t> &slot_ptrs, int rank, int world,
                          uint64_t epoch, hipStream_t stream) {
    if (world < 1 || world > kMaxWorld || static_cast<int>(slot_ptrs.size()) != world || rank < 0 ||
        rank >= world)
        throw std::runtime_error("epoch_barrier: need one slot region per rank, world <= " +
                                 std::to_string(kMaxWorld));
    SlotPtrs slots{};
    for (int j = 0; j < world; ++j)
        slots.p[j] = reinterpret_cast<uint64_t *>(slot_ptrs[j]);
    hipLaunchKernelGGL(epoch_barrier_kernel, dim3(1), dim3(64), 0, stream, slots, rank, world,
                       epoch);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess)
        throw std::runtime_error(std::string("epoch_barrier: ") + hipGetErrorString(e));
}

} // namespace primus_turbo::hipblaslt_a2a
