/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The architecture layer of the Zero* kernels: the few things gfx1250 (MI455X) and gfx950 (MI355X)
// do differently, so that the rest of zero/csrc is one source for both. A build targets one of them
// (build_config.py passes PRIMUS_TURBO_GFX1250 or PRIMUS_TURBO_GFX950 to the host and device passes
// alike, so host code sizes its launches with the same wave width as the kernels).
// runtime/arch/<arch>/arch.cuh defines, in primus_turbo::zero_arch, the same names for each:
//   - kWave (32 / 64), kGfx950, kArchName;
//   - wait_stores(): the wait for a wave's own stores (s_wait_storecnt on gfx12, vmcnt on gfx9);
//   - release_to_engines() / acquire_from_engines(): the ordering around a doorbell and after a
//     wait for a word an engine wrote;
//   - EngineRows, load_engine(): loads of what the engines write while a kernel runs;
//   - store_row16(): stores of rows the engines read.
// The SDMA packet encodings are runtime/sdma/<arch>/packets.cuh (included by
// runtime/sdma/sdma_queue.cuh).
#pragma once

#include <cstdint>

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

// For arrays of loaded rows: an array of HIP's uint4 (a struct with a union) stays in scratch.
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// The 64-bit value of lane 0 (a pointer the wave agrees on, kept in scalar registers).
__device__ __forceinline__ uint64_t uniform64(uint64_t v) {
    // readfirstlane returns an int: through uint32_t, so that the low half is not sign-extended
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((uint32_t) (v >> 32));
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((uint32_t) v);
    return (uint64_t) hi << 32 | lo;
}

} // namespace primus_turbo::zero_arch

#if defined(PRIMUS_TURBO_ZERO_GFX1250)
#include "runtime/arch/gfx1250/arch.cuh"
#else
#include "runtime/arch/gfx950/arch.cuh"
#endif

namespace primus_turbo::zero_arch {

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

} // namespace primus_turbo::zero_arch
