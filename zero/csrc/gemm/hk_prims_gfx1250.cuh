/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The gfx1250 primitives of the Zero* GEMM tile, ported from HipKittens (3rdparty/hipkittens,
// include/udna1 and kernels/udna1/gemm/bf16fp32/gfx1250) into one self-contained header:
//
//   Slab            st_bf<ROWS, 32> (shape st_16x32_padded<128, 8>): rows of one 16x32 subtile
//                   width, 16 B of padding after every 256 B
//   tdm_load_slab   load_tdm: one Tensor Data Mover transfer of a slab
//   load_operand    load(rt_bf<.., rt_16x32>, st): a 16x32 WMMA operand from a slab
//   wmma / mma_ABt  wmma161632 / mma_ABt: B blocks outer, A blocks inner in a zigzag
//   set_expert ...  sched::set_expert, sched::wait_alu
//
// The pinned library headers do not build with this toolchain (clang 24's tensor_load_to_lds takes
// six operands; udna1/types/types.cuh names a missing st_16x64). The TDM descriptor follows the
// gfx1250 MLA kernels run on silicon (csrc/kernels/attention/hipkittens/gfx1250_mla): the row
// stride is in elements and the pad interval code is log2(dwords) - 1.
#pragma once

#include <cstdint>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

namespace primus_turbo::zero_collective::hk {

typedef __bf16                                   bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16                                   bf16x16 __attribute__((ext_vector_type(16)));
typedef float                                    f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned int                             u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int                             u32x8 __attribute__((ext_vector_type(8)));
typedef int                                      i32x4 __attribute__((ext_vector_type(4)));
typedef int                                      i32x8 __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) char   lds_char;
typedef __attribute__((address_space(3))) bf16x8 lds_bf16x8;

using bf16 = __hip_bfloat16;

constexpr int kWave = 32;
// LDS: five addressable 64 KB segments; operands in different segments are read through
// different ports.
constexpr int kLdsSegmentBytes = 64 << 10;
constexpr int kLdsSegments     = 5;

__device__ __forceinline__ int laneid() {
    return (int) (threadIdx.x & (kWave - 1));
}
__device__ __forceinline__ int warpid() {
    return (int) (threadIdx.x / kWave);
}
__device__ __forceinline__ uint32_t lds_addr(const lds_char *p) {
    return (uint32_t) (__SIZE_TYPE__) p;
}

// Compile-time loop: f(ic<i>{}) for i in [B, E).
template <int N> struct ic {
    static constexpr int value = N;
};
template <int B, int E, class F> __device__ __forceinline__ void sfor(F &&f) {
    if constexpr (B < E) {
        f(ic<B>{});
        sfor<B + 1, E>(static_cast<F &&>(f));
    }
}

// ---- LDS slab: ROWS x 32 bf16. A row is one 16x32 subtile wide, so a TDM transfer's row-major
// rows are HipKittens' subtile-major layout; the padding keeps load_operand's 16 B reads free of
// bank conflicts.
template <int ROWS> struct Slab {
    static constexpr int                     kRows  = ROWS;
    static constexpr int                     kCols  = 32;
    static constexpr int                     kElems = ROWS * kCols;
    static constexpr int                     kBytes = (kElems + kElems / 128 * 8) * 2;
    __host__ __device__ static constexpr int padded(int flat) { return flat + flat / 128 * 8; }
    // TDM D# group-1 word 0: bf16, padding on, 4 dwords (code 3) after every 64 (code 5)
    static constexpr uint32_t kTdmWord0 = (1u << 16) | (1u << 20) | (5u << 22) | (3u << 25);
    static_assert(ROWS % 16 == 0, "a slab is whole 16-row subtiles");
};

// One TDM transfer of ROWS x 32 bf16 of a row-major operand (row stride `ld` elements) from `src`
// into the slab at `lds`; it reads nothing past rows_left rows or cols_left columns of `src`.
// Issued by one wave, every argument wave-uniform; drained with wait_tensorcnt.
template <int ROWS>
__device__ __forceinline__ void tdm_load_slab(lds_char *lds, const bf16 *src, int rows_left,
                                              int cols_left, int64_t ld) {
    const uint64_t ga = (uint64_t) src;
    const uint32_t d0 = (uint32_t) cols_left;
    const uint32_t d1 = (uint32_t) (rows_left > 0 ? rows_left : 0);
    const u32x4    g0 = {1u, lds_addr(lds), (uint32_t) ga, (uint32_t) (ga >> 32) | 0x80000000u};
    const u32x8    g1 = {Slab<ROWS>::kTdmWord0,
                         (d0 & 0xFFFFu) << 16,
                         (d0 >> 16) | ((d1 & 0xFFFFu) << 16),
                         (d1 >> 16) | (32u << 16),
                         (uint32_t) ROWS,
                         (uint32_t) ld,
                         (uint32_t) ((uint64_t) ld >> 32) & 0xFFFFu,
                         0u};
    const i32x4    z4 = {0, 0, 0, 0};
    const i32x8    z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(__builtin_bit_cast(i32x4, g0),
                                        __builtin_bit_cast(i32x8, g1), z4, z4, z8, 0);
}

// The WMMA operand of rows [r0, r0 + 16) of a slab: lane L holds row r0 + L % 16, columns
// [16 (L / 16), +16). A and B use the same lane -> k map, so a WMMA sums the right products.
template <int ROWS> __device__ __forceinline__ bf16x16 load_operand(const lds_char *slab, int r0) {
    const int       lane = laneid();
    const int       flat = (r0 + lane % 16) * 32 + lane / 16 * 16;
    const lds_char *p    = slab + Slab<ROWS>::padded(flat) * 2;
    const bf16x8    lo   = *(const lds_bf16x8 *) p;
    const bf16x8    hi   = *(const lds_bf16x8 *) (p + 16);
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// A wave's WMMA operands of H 16-row blocks over one 32-wide K slab.
template <int H> struct OperandTile {
    bf16x16 t[H];
};

// A wave's fp32 accumulator of H x W 16x16 blocks. Block element i of lane L: row i + 8 (L / 16),
// column L % 16.
template <int H, int W> struct AccTile {
    static constexpr int height = H, width = W;
    f32x8                t[H][W];
};

template <int H, int W> __device__ __forceinline__ void zero(AccTile<H, W> &acc) {
#pragma unroll
    for (int i = 0; i < H; ++i)
#pragma unroll
        for (int j = 0; j < W; ++j)
            acc.t[i][j] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

// D = A (16x32) @ B (16x32)^T + C. kReuseA / kReuseB: this WMMA's A / B operand is the previous
// WMMA's, so the matrix unit takes it from its operand cache.
template <bool kReuseA = false, bool kReuseB = false>
__device__ __forceinline__ f32x8 wmma(bf16x16 a, bf16x16 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, a, false, b, (short) 0, c, kReuseA,
                                                   kReuseB);
}

// acc += a @ b^T over one K slab: B blocks outer, A blocks inner in a zigzag, so every WMMA shares
// one operand with the one before it; kReuse marks that in the reuse hints.
template <bool kReuse, int H, int W>
__device__ __forceinline__ void mma_ABt(AccTile<H, W> &acc, const OperandTile<H> &a,
                                        const OperandTile<W> &b) {
    sfor<0, W>([&](auto M) {
        constexpr int m = decltype(M)::value;
        sfor<0, H>([&](auto S) {
            constexpr int  s       = decltype(S)::value;
            constexpr int  n       = (m & 1) ? H - 1 - s : s;
            constexpr bool reuse_b = kReuse && s > 0;
            constexpr bool reuse_a = kReuse && s == 0 && m > 0;
            acc.t[n][m]            = wmma<reuse_a, reuse_b>(a.t[n], b.t[m], acc.t[n][m]);
        });
    });
}

// ---- waits, barrier, scheduling

extern "C" __device__ void zc_llvm_s_wait_dscnt(short) __asm("llvm.amdgcn.s.wait.dscnt");

template <int N> __device__ __forceinline__ void wait_tensorcnt() {
    static_assert(N >= 0 && N < 64, "tensorcnt is 6 bits");
    __builtin_amdgcn_s_wait_tensorcnt((short) N);
}

// Workgroup barrier after this wave's LDS reads retired.
__device__ __forceinline__ void wg_sync() {
    __builtin_amdgcn_sched_barrier(0);
    zc_llvm_s_wait_dscnt(0);
    __syncthreads();
    __builtin_amdgcn_sched_barrier(0);
}

// Expert scheduling lifts the hardware hold of a wave's memory instructions behind its earlier
// VALU / WMMA results; while on, a consumer of such a result needs wait_alu first.
__device__ __forceinline__ void set_expert(bool on) {
    __builtin_amdgcn_s_setreg(26 | (0 << 6) | (1 << 11), on ? 2u : 0u);
}
__device__ __forceinline__ void wait_alu() {
    asm volatile("s_wait_alu depctr_va_vdst(0)" ::: "memory");
    asm volatile("s_wait_alu depctr_vm_vsrc(0)" ::: "memory");
}

} // namespace primus_turbo::zero_collective::hk
