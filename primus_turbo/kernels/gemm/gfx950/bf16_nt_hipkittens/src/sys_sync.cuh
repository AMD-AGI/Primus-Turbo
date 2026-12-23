/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// System-scope accesses shared by the Zero* kernels: flags and counters that the SDMA engines and
// peer GPUs write or read, and the waits around them.
#pragma once

#include <cstdint>
#include <cstdio>

#include <hip/hip_runtime.h>

namespace primus_turbo::sdma {

__device__ __forceinline__ uint64_t load_sys(const uint64_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t load_sys(const uint32_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_sys(uint64_t *p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_sys(uint32_t *p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint64_t atomic_add_sys(uint64_t *p, uint64_t v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Wrap-safe "sequence number v has reached target".
__device__ __forceinline__ bool reached(uint32_t v, uint32_t target) {
    return (int32_t) (v - target) >= 0;
}

// Retire every outstanding memory op of this wave, stores included (before publishing a flag or a
// counter that makes those stores someone else's input).
__device__ __forceinline__ void wait_mem_all() {
#if defined(__gfx1250__)
    asm volatile("s_wait_dscnt 0\n\ts_wait_kmcnt 0\n\ts_wait_loadcnt 0\n\ts_wait_storecnt 0" ::
                     : "memory");
#else
    __builtin_amdgcn_s_waitcnt(0);
#endif
}

// ~10 s of the 100 MHz constant clock between two reports of a wait that does not end.
constexpr uint64_t kSpinReportTicks = 1000000000ull;

__device__ __noinline__ inline void report_spin(const char *tag, int idx, uint64_t value,
                                                uint64_t target) {
    printf("[%s] flag wait timeout: idx=%d value=%llu target=%llu\n", tag, idx,
           (unsigned long long) value, (unsigned long long) target);
}

// Spins the calling lane until the int64 at flags[idx] is at least target; keeps waiting after a
// report, as a slow peer is not an error.
__device__ __forceinline__ void spin_until_ge(const uint64_t *flags, int idx, uint64_t target,
                                              const char *tag) {
    uint64_t v = load_sys(flags + idx);
    if (v >= target)
        return;
    uint64_t start = wall_clock64();
    while ((v = load_sys(flags + idx)) < target) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - start > kSpinReportTicks) {
            report_spin(tag, idx, v, target);
            start = wall_clock64();
        }
    }
}

} // namespace primus_turbo::sdma
