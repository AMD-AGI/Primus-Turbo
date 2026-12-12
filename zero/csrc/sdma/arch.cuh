/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The architecture layer of the Zero* kernels: the few things gfx1250 (MI455X) and gfx950 (MI355X)
// do differently, so that the rest of zero/csrc is one source for both. A build targets one of them
// (setup.py passes PRIMUS_TURBO_GFX1250 or PRIMUS_TURBO_GFX950 to the host and device passes alike,
// so host code sizes its launches with the same wave width as the kernels):
//   - wave width (32 / 64) and the lane / wave of a thread in a 1-D block;
//   - the wait for a wave's own stores (s_wait_storecnt on gfx12, vmcnt on gfx9);
//   - the SDMA packet encodings (sdma_queue.cuh) and which engine a queue runs on.
#pragma once

#include <hip/hip_runtime.h>

#if defined(PRIMUS_TURBO_GFX1250) && defined(PRIMUS_TURBO_GFX950)
#error "zero/csrc builds for one of gfx1250 and gfx950 at a time"
#elif defined(PRIMUS_TURBO_GFX1250)
#define PRIMUS_TURBO_ZERO_GFX1250 1
#elif defined(PRIMUS_TURBO_GFX950)
#define PRIMUS_TURBO_ZERO_GFX950 1
#else
#error "zero/csrc builds for gfx1250 (PRIMUS_TURBO_GFX1250) or gfx950 (PRIMUS_TURBO_GFX950)"
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(PRIMUS_TURBO_ZERO_GFX1250) && !defined(__gfx1250__)
#error "a PRIMUS_TURBO_GFX1250 build of zero/csrc compiles device code for gfx1250 only"
#elif defined(PRIMUS_TURBO_ZERO_GFX950) && !defined(__gfx950__)
#error "a PRIMUS_TURBO_GFX950 build of zero/csrc compiles device code for gfx950 only"
#endif
#endif

namespace primus_turbo::zero_arch {

#if defined(PRIMUS_TURBO_ZERO_GFX1250)
constexpr int  kWave       = 32;
constexpr bool kGfx950     = false;
constexpr char kArchName[] = "gfx1250";
#else
constexpr int  kWave       = 64;
constexpr bool kGfx950     = true;
constexpr char kArchName[] = "gfx950";
#endif

// A wave's ballot / lane mask: 32 bits on gfx1250, 64 on gfx950. __ballot returns a uint64_t on
// both; on wave32 its upper half is zero.
using LaneMask = uint64_t;

// Lane and wave of the calling thread in a 1-D block.
__device__ __forceinline__ int lane_id() {
    return (int) (threadIdx.x % kWave);
}
__device__ __forceinline__ int wave_id() {
    return (int) (threadIdx.x / kWave);
}

// Waits until this wave's stores are complete, so a flag stored after them (at device scope or
// wider) is not seen before them. gfx9 counts stores in vmcnt with the loads.
__device__ __forceinline__ void wait_stores() {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}

// Before a doorbell: makes the writes an SDMA engine is about to read visible to it. gfx1250: a
// system-scope release (writes back the WGP cache and L2). gfx950: everything a kernel writes for
// the engines is uncached (rings, routing metadata, partial rows), so the stores only have to be
// complete; a system-scope release would write back the whole L2 of the XCD (buffer_wbl2), per
// doorbell.
__device__ __forceinline__ void release_to_engines() {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#else
    wait_stores();
#endif
}

// After a wait for a word an engine wrote: the loads after it see the engine's writes before it.
// gfx1250: a device-scope acquire. gfx950: the CUs read what the engines write through the loads
// below, which skip the CU's L1, and the data is uncached (no L2), so the loads only must not move
// above the wait (an agent-scope acquire would also invalidate the XCD's L2 lines, per wait).
__device__ __forceinline__ void acquire_from_engines() {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#endif
}

// Loads of data an SDMA engine writes while the kernel runs (staging rows, combine receive rows and
// prob gradients, routing metadata). gfx950: a CU's vector L1 keeps the lines its plain loads read,
// uncached memory or not (measured on MI355X: a line read before an engine rewrote it reads back
// stale), and a row that is not whole 128-byte lines shares a line with its neighbor, which may
// land later from another engine; an L1 invalidate after each wait does not help, as another wave
// on the CU may read the line again in between. These loads are device scope (sc1): they skip the
// L1. gfx1250: plain loads (its acquire after each wait invalidates the WGP cache).
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// The 64-bit value of lane 0 (a pointer the wave agrees on, kept in scalar registers).
__device__ __forceinline__ uint64_t uniform64(uint64_t v) {
    // readfirstlane returns an int: through uint32_t, so that the low half is not sign-extended
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((uint32_t) (v >> 32));
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((uint32_t) v);
    return (uint64_t) hi << 32 | lo;
}

// `bytes` of rows at p (the same in every lane of the wave), read 16 bytes at a time.
struct EngineRows {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    const u32x4                     *p;
    __device__ __forceinline__       EngineRows(const void *q, uint32_t) : p((const u32x4 *) q) {}
    __device__ __forceinline__ u32x4 operator[](int c) const { return p[c]; }
#else
    __amdgpu_buffer_rsrc_t r;
    // A raw buffer over the rows; 0x00020000: the gfx9 buffer resource word 3 of a raw dword
    // buffer.
    __device__ __forceinline__ EngineRows(const void *q, uint32_t bytes)
        : r(__builtin_amdgcn_make_buffer_rsrc((void *) uniform64((uint64_t) q), (short) 0,
                                              (int) bytes, 0x00020000)) {}
    __device__ __forceinline__ u32x4 operator[](int c) const {
        return __builtin_amdgcn_raw_buffer_load_b128(r, c * 16, 0, 16 /* sc1 */);
    }
#endif
};

__device__ __forceinline__ uint32_t load_engine(const uint32_t *p) {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    return *p;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
}
__device__ __forceinline__ float load_engine(const float *p) {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    return *p;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
}

// Stores 16 bytes of a row that a copy engine reads once the writer's wait_stores() and a flag
// after it are done. gfx1250: two device-scope 8-byte stores, whose completion wait_stores() waits
// for. gfx950: the row is uncached (the engines do not read the XCDs' L2s), and one 16-byte store
// keeps the writes to it whole lines (8-byte stores to uncached memory are half lines, each its own
// memory write).
__device__ __forceinline__ void store_row16(uint4 *p, const uint4 &v) {
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
    uint64_t *o = (uint64_t *) p;
    __hip_atomic_store(o, (uint64_t) v.y << 32 | v.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(o + 1, (uint64_t) v.w << 32 | v.z, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}

} // namespace primus_turbo::zero_arch
