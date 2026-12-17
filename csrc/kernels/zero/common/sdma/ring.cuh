/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Posting on a DeviceQueue from one block of a kernel, for gfx1250 and gfx950 alike: thread 0
// reserves ring space, the block's threads write packets there with the put_* encoders of
// common/sdma/<arch>/packets.cuh, and commit publishes them. commit is the only code that writes
// a queue's write pointer and doorbell, and holds the release that makes the packets (and whatever
// else the block wrote for the engine) visible to the engine before it reads them.
#pragma once

#include "kernels/zero/common/sdma/sdma_queue.cuh"
#include "kernels/zero/common/sync/sys_sync.cuh"

namespace primus_turbo::sdma {

// The release commit puts before the write pointer and again before the doorbell. Engines:
// zero_arch::release_to_engines(), for rings and rows written uncached or by earlier kernels.
// System: a system-scope release, for cached data the block itself wrote for the engine (on
// gfx1250 the same instruction; on gfx950 an L2 writeback).
enum class Release { Engines, System };

template <Release R> __device__ __forceinline__ void release() {
    if constexpr (R == Release::System)
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    else
        zero_arch::release_to_engines();
}

// Thread 0 of the posting block: waits until `bytes` more fit in q's ring after its cursor q.w
// (the engine has read everything before rptr), then returns the cursor in dwords, where the
// block's packets start. gfx1250: rptr is in host memory, so it is read only when the last value
// read (q.r, never ahead of the engine) leaves too little room.
__device__ __forceinline__ uint64_t reserve(DeviceQueue &q, uint64_t bytes) {
    const uint64_t w = q.w;
    if constexpr (zero_arch::kGfx950) {
        while (w + bytes - load_sys(q.rptr) > q.ring_bytes)
            __builtin_amdgcn_s_sleep(8);
    } else if (w + bytes - q.r > q.ring_bytes) {
        uint64_t r;
        while (w + bytes - (r = load_sys(q.rptr)) > q.ring_bytes)
            __builtin_amdgcn_s_sleep(8);
        q.r = r;
    }
    return w / 4;
}

// Every thread of the posting block, with the same arguments, once its packets are written:
// publishes q's packets up to dword `end` (absolute, as reserve's result). Each thread releases its
// stores, the block synchronizes, then thread 0 writes the write pointer, releases again and writes
// the doorbell, and with `last` moves q's cursor to end, where the next post starts. doorbell =
// false: the release and the barrier only (nothing new to publish). Only thread 0's end is read.
template <Release R = Release::Engines>
__device__ __forceinline__ void commit(DeviceQueue &q, uint64_t end, bool doorbell = true,
                                       bool last = false) {
    release<R>();
    __syncthreads();
    if (threadIdx.x == 0 && doorbell) {
        const uint64_t w = end * 4;
        store_sys(q.wptr, w);
        release<R>();
        store_sys(q.doorbell, w);
        if (last)
            q.w = w;
    }
}

} // namespace primus_turbo::sdma
