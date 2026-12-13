/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The architecture layer on gfx950 (MI355X): wave64, gfx9 waits, and uncached / L1-bypassing
// accesses for what the SDMA engines write and read (see runtime/arch/arch.cuh for the names every
// architecture defines). MI355X has 8 XCDs, each with its own L2, and the engines' accesses are
// not snooped by them.
#pragma once

#if !defined(PRIMUS_TURBO_ZERO_GFX950)
#error "included by runtime/arch/arch.cuh, for gfx950 builds only"
#endif

namespace primus_turbo::zero_arch {

constexpr int  kWave       = 64;
constexpr bool kGfx950     = true;
constexpr char kArchName[] = "gfx950";

// Waits until this wave's stores are complete, so a flag stored after them (at device scope or
// wider) is not seen before them. gfx9 counts stores in vmcnt with the loads.
__device__ __forceinline__ void wait_stores() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// Before a doorbell: makes the writes an SDMA engine is about to read visible to it. Everything a
// kernel writes for the engines is uncached (rings, routing metadata, partial rows), so the stores
// only have to be complete; a system-scope release would write back the whole L2 of the XCD
// (buffer_wbl2), per doorbell. The cached rows the engines read (dispatch and replay sources) were
// written by earlier kernels, whose end writes the L2 back: cached data a kernel writes for an
// engine itself needs that system-scope release.
__device__ __forceinline__ void release_to_engines() {
    wait_stores();
}

// After a wait for a word an engine wrote: the loads after it see the engine's writes before it.
// The CUs read what the engines write through the loads below, which skip the CU's L1, and the data
// is uncached (no L2), so the loads only must not move above the wait (an agent-scope acquire would
// also invalidate the XCD's L2 lines, per wait).
__device__ __forceinline__ void acquire_from_engines() {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Loads of data an SDMA engine writes while the kernel runs (staging rows, combine receive rows and
// prob gradients, routing metadata). A CU's vector L1 keeps the lines its plain loads read,
// uncached memory or not (measured on MI355X: a line read before an engine rewrote it reads back
// stale), and a row that is not whole 128-byte lines shares a line with its neighbor, which may
// land later from another engine; an L1 invalidate after each wait does not help, as another wave
// on the CU may read the line again in between. These loads are device scope (sc1): they skip the
// L1.
// `bytes` of rows at p (the same in every lane of the wave), read 16 bytes at a time.
struct EngineRows {
    __amdgpu_buffer_rsrc_t r;
    // A raw buffer over the rows; 0x00020000: the gfx9 buffer resource word 3 of a raw dword
    // buffer.
    __device__ __forceinline__ EngineRows(const void *q, uint32_t bytes)
        : r(__builtin_amdgcn_make_buffer_rsrc((void *) uniform64((uint64_t) q), (short) 0,
                                              (int) bytes, 0x00020000)) {}
    __device__ __forceinline__ u32x4 operator[](int c) const {
        return __builtin_amdgcn_raw_buffer_load_b128(r, c * 16, 0, 16 /* sc1 */);
    }
};

// 16-byte loads and stores at system scope (sc0 sc1: through to memory, past the XCDs' L2s) of rows
// at a buffer resource, `bytes` from q (the same in every lane): rows a copy engine reads or wrote,
// or another XCD. Plain memory operations, which the compiler batches; 8-byte system-scope atomics
// (sdma::store_sys / load_sys) make it issue a loop of them one chunk at a time.
struct SysRows {
    __amdgpu_buffer_rsrc_t     r;
    __device__ __forceinline__ SysRows(const void *q, uint32_t bytes)
        : r(__builtin_amdgcn_make_buffer_rsrc((void *) uniform64((uint64_t) q), (short) 0,
                                              (int) bytes, 0x00020000)) {}
    __device__ __forceinline__ void store(uint32_t off, const u32x4 &v) const {
        __builtin_amdgcn_raw_buffer_store_b128(v, r, (int) off, 0, 1 | 16 /* sc0 sc1 */);
    }
    __device__ __forceinline__ u32x4 load(uint32_t off) const {
        return __builtin_amdgcn_raw_buffer_load_b128(r, (int) off, 0, 1 | 16 /* sc0 sc1 */);
    }
};

__device__ __forceinline__ uint32_t load_engine(const uint32_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float load_engine(const float *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Stores 16 bytes of a row that a copy engine reads once the writer's wait_stores() and a flag
// after it are done. The row is uncached (the engines do not read the XCDs' L2s), and one 16-byte
// store keeps the writes to it whole lines (8-byte stores to uncached memory are half lines, each
// its own memory write).
__device__ __forceinline__ void store_row16(uint4 *p, const uint4 &v) {
    *p = v;
}

} // namespace primus_turbo::zero_arch
