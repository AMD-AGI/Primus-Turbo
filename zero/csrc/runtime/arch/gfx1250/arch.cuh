/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The architecture layer on gfx1250 (MI455X): wave32, gfx12 waits, and plain or device-scope
// accesses for what the SDMA engines write and read (see runtime/arch/arch.cuh for the names every
// architecture defines).
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX1250)
#error "included by runtime/arch/arch.cuh, for gfx1250 builds only"
#endif

namespace primus_turbo::zero_arch {

constexpr int  kWave       = 32;
constexpr bool kGfx950     = false;
constexpr char kArchName[] = "gfx1250";

// Waits until this wave's stores are complete, so a flag stored after them (at device scope or
// wider) is not seen before them.
__device__ __forceinline__ void wait_stores() {
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
}

// Before a doorbell: makes the writes an SDMA engine is about to read visible to it: a
// system-scope release (writes back the WGP cache and L2).
__device__ __forceinline__ void release_to_engines() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
}

// After a wait for a word an engine wrote: the loads after it see the engine's writes before it
// (a device-scope acquire).
__device__ __forceinline__ void acquire_from_engines() {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Loads of data an SDMA engine writes while the kernel runs (staging rows, combine receive rows and
// prob gradients, routing metadata): plain loads (the acquire after each wait invalidates the WGP
// cache).
// `bytes` of rows at p (the same in every lane of the wave), read 16 bytes at a time.
struct EngineRows {
    const u32x4                     *p;
    __device__ __forceinline__       EngineRows(const void *q, uint32_t) : p((const u32x4 *) q) {}
    __device__ __forceinline__ u32x4 operator[](int c) const { return p[c]; }
};

// 16-byte loads and stores at system scope of rows, `bytes` from q (runtime/arch/gfx950/arch.cuh);
// the shared code takes it on gfx950 only.
struct SysRows {
    char                           *p;
    __device__ __forceinline__      SysRows(const void *q, uint32_t) : p((char *) q) {}
    __device__ __forceinline__ void store(uint32_t off, const u32x4 &v) const {
        uint64_t *o = (uint64_t *) (p + off);
        __hip_atomic_store(o, (uint64_t) v.y << 32 | v.x, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(o + 1, (uint64_t) v.w << 32 | v.z, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ __forceinline__ u32x4 load(uint32_t off) const {
        const uint64_t *o  = (const uint64_t *) (p + off);
        const uint64_t  lo = __hip_atomic_load(o, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t  hi = __hip_atomic_load(o + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        return u32x4{(uint32_t) lo, (uint32_t) (lo >> 32), (uint32_t) hi, (uint32_t) (hi >> 32)};
    }
};

__device__ __forceinline__ uint32_t load_engine(const uint32_t *p) {
    return *p;
}
__device__ __forceinline__ float load_engine(const float *p) {
    return *p;
}

// Stores 16 bytes of a row that a copy engine reads once the writer's wait_stores() and a flag
// after it are done: two device-scope 8-byte stores, whose completion wait_stores() waits for.
__device__ __forceinline__ void store_row16(uint4 *p, const uint4 &v) {
    uint64_t *o = (uint64_t *) p;
    __hip_atomic_store(o, (uint64_t) v.y << 32 | v.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(o + 1, (uint64_t) v.w << 32 | v.z, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
}

} // namespace primus_turbo::zero_arch
