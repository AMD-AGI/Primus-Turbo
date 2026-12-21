/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// MXFP6 (E2M3) quantize + pack into AITER's mxfp6_c0c1_256_padk2 operand layout, in either or
// both contraction directions from a single read of the input.
//
// Training needs every tensor packed along two axes: fprop contracts K, dgrad contracts N and
// wgrad contracts M. A row-direction packer alone would get the column direction from
// pack(x.t().contiguous()), i.e. a materialised transpose of every operand. Here a block stages
// one TILE_M x TILE_N patch of the input in LDS with coalesced reads and packs rows and columns
// out of that patch. Everything after the gather -- Hadamard, scale, conversion, addressing --
// is identical for the two directions, because packing a column of x is packing a row of x.T.
//
// Numerics are those of AITER's HIP packer (quant_mxfp6_gemm), operation for operation: fp16
// inputs are rounded through bf16, the 32-point Hadamard is the +-1 butterfly in the order
// h = 1, 2, 4, 8, 16 followed by one multiply by fp32 1/sqrt(32), the E8M0 scale is
// floor(log2(amax)) - 2, the E2M3 conversion is the gfx950 scaled-convert instruction, and
// groups that can overflow the butterfly take AITER's overflow-safe path. So the row direction
// reproduces AITER's packer byte for byte wherever AITER also uses the fp32 constant.
//
// A direction can be packed as MXFP4 (E2M1) instead, in the tilescale layout (MXFP6PackLayout::
// Fp4Tilescale*): the operand of an A4W4 backward GEMM read from the same staged tile as the
// MXFP6 direction of the forward. Its quantization is AITER's MXFP4 packer's, which differs from
// the MXFP6 one in more than the format (see mxfp4_emit_group).

#include <hip/hip_runtime.h>

#include "primus_turbo/common.h"
#include "primus_turbo/quantization.h"

namespace primus_turbo {

using namespace primus_turbo::dtype;

namespace {

// ---------------------------------------------------------------------------
// Layout constants of AITER's packed blob. Not tunable: the A6W6 GEMM derives its strides
// from them.
// ---------------------------------------------------------------------------
constexpr int kGroupSize       = 32;  // values per E8M0 scale, and the Hadamard size
constexpr int kTileRows        = 256; // rows per packed tile
constexpr int kKTile           = 128; // K values per packed tile
constexpr int kGroupsPerKTile  = kKTile / kGroupSize;
constexpr int kPackedTileBytes = 24576;
constexpr int kScaleTileBytes  = 1024;
constexpr int kC1PlaneOffset   = 16384; // byte offset of the C1 plane within a tile
constexpr int kC0BytesPerBlock = 16;    // of the 24 bytes per group, 16 land in C0
constexpr int kC1BytesPerBlock = 8;

// 1/sqrt(32) at fp32 precision. Both GEMM operands carry the factor, so the product scales by
// 32 c^2 = 1 - O(1e-8). (The bf16 rounding of 1/sqrt(32), 0.1767578125, would scale every
// MXFP6 GEMM result by 0.99979.)
constexpr float kHadamard32Norm = 0.17677669529663687f;

// Overflow-safe path: the butterfly grows a group by up to 32x, so inputs from 2^123 can
// overflow it. Such a group is prescaled by 2^-(5 + kHadamardSafetyShift) (exact), rotated,
// multiplied by 32/sqrt(32), and its stored scale exponent is biased back by
// kHadamardSafetyShift. Same constants and order as AITER.
constexpr int   kHadamardSafetyShift     = 3;
constexpr float kHadamard32SafePrescale  = 1.0f / (32 << kHadamardSafetyShift);
constexpr float kHadamard32SafePostNorm  = kHadamard32Norm * 32.0f;
constexpr float kHadamardSafetyThreshold = 0x1p123f; // inputs from here can overflow the butterfly
// A plain-path rotated amax below this proves the group never needed the safe path (see
// mxfp6_emit_group): the largest rotated value is at least the input amax / sqrt(32) less fp32
// rounding, and 2^123 / sqrt(32) = 2^120.5.
constexpr float kPlainPathAmaxLimit = 0x1p120f;

// ---------------------------------------------------------------------------
// Blocking. A 64-row patch holds two whole 32-value groups along M; TILE_N (64 or 128) holds
// whole groups along N. 256 threads; at TILE_N = 128 every thread emits exactly one row group
// and one column group.
// ---------------------------------------------------------------------------
constexpr int TILE_M            = 64;
constexpr int THREADS_PER_BLOCK = 256;
constexpr int kStageVec         = 8; // bf16/fp16 values per 16-byte load

using packed_fp6x32_t = uint32_t __attribute__((ext_vector_type(6)));
using uint4_t         = uint32_t __attribute__((ext_vector_type(4)));
using uint2_t         = uint32_t __attribute__((ext_vector_type(2)));
using float16_t       = float __attribute__((ext_vector_type(16)));
using as3_uint32_ptr  = uint32_t __attribute__((address_space(3))) *;
using int32x4_t       = int32_t __attribute__((ext_vector_type(4)));

// gfx950's buffer_load_dwordx4 ... lds: each lane's 16-byte payload is written directly to
// lds_base + lane * 16, without passing through VGPRs. Clang's raw_ptr builtin only accepts
// 1/2/4-byte widths, so the LLVM intrinsic is declared directly.
extern "C" __device__ void
llvm_amdgcn_raw_buffer_load_lds(int32x4_t resource, as3_uint32_ptr lds_base, int size, int voffset,
                                int soffset, int offset,
                                int aux) __asm("llvm.amdgcn.raw.buffer.load.lds");

__device__ __forceinline__ int32x4_t make_buffer_resource(const void *ptr, const uint32_t bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(ptr);
    return int32x4_t{static_cast<int32_t>(address), static_cast<int32_t>(address >> 32),
                     static_cast<int32_t>(bytes), 0x00020000};
}

// The Hadamard runs on bf16 values with fp32 arithmetic, so an fp16 input is rounded through
// bf16 first, as AITER's packer does.
template <typename DType> __device__ __forceinline__ float to_dot_operand(const uint16_t bits) {
    if constexpr (std::is_same_v<DType, bfloat16>) {
        return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
    } else {
        const float value = __half2float(__builtin_bit_cast(half, bits));
        return static_cast<float>(static_cast<bfloat16>(value));
    }
}

// Coalesced 8-wide read of one row segment, zero-filling past N. `ld`: elements between rows.
__device__ __forceinline__ void stage_vector(uint16_t (&dst)[kStageVec],
                                             const uint16_t *__restrict__ src, const int32_t row,
                                             const int32_t col, const int32_t N, const int32_t ld) {
    const int64_t offset = static_cast<int64_t>(row) * ld + col;
    if (col + kStageVec <= N) {
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(&src[offset]);
    } else {
#pragma unroll
        for (int i = 0; i < kStageVec; ++i)
            dst[i] = (col + i < N) ? src[offset + i] : uint16_t{0};
    }
}

// The unnormalised +-1 butterfly over one group, h = 1, 2, 4, 8, 16, then one multiply.
__device__ __forceinline__ void hadamard32(float (&values)[kGroupSize], const float norm) {
#pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int h = 1 << stage;
#pragma unroll
        for (int pair = 0; pair < kGroupSize / 2; ++pair) {
            const int   i0 = (pair / h) * (2 * h) + pair % h;
            const int   i1 = i0 + h;
            const float x0 = values[i0];
            const float x1 = values[i1];
            values[i0]     = x0 + x1;
            values[i1]     = x0 - x1;
        }
    }
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i)
        values[i] *= norm;
}

// hadamard32 with every addition opaque to the compiler: the same IEEE additions in the same
// order, but scalar, in place, one temporary per pair. For mxfp6_emit_group_checked, which runs
// only on the redo pass: left to the compiler, its copy of the butterfly is paired into
// v_pk_add_f32 with register shuffles that need 2-10 VGPRs more than the common path, and the
// kernel's register count -- its occupancy -- is set by the hungriest path, taken or not.
__device__ __forceinline__ void hadamard32_unpaired(float (&values)[kGroupSize], const float norm) {
#pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int h = 1 << stage;
#pragma unroll
        for (int pair = 0; pair < kGroupSize / 2; ++pair) {
            const int   i0 = (pair / h) * (2 * h) + pair % h;
            const int   i1 = i0 + h;
            const float x0 = values[i0];
            const float x1 = values[i1];
            asm("v_add_f32 %0, %1, %2" : "=v"(values[i0]) : "v"(x0), "v"(x1));
            asm("v_sub_f32 %0, %1, %2" : "=v"(values[i1]) : "v"(x0), "v"(x1));
        }
    }
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i)
        values[i] *= norm;
}

__device__ __forceinline__ float group_amax(const float (&values)[kGroupSize]) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i)
        amax = fmaxf(amax, fabsf(values[i]));
    return amax;
}

// floor(log2(amax)) - 2: E2M3's largest binade is [4, 8), so this maps amax into it.
__device__ __forceinline__ int32_t clamp_scale(const int32_t s) {
    return s < -127 ? -127 : (s > 127 ? 127 : s);
}

// Where one direction's groups go. `ts_k == 0`: AITER's blob, `nk_pad` K tiles (data + guard)
// per row of tiles. Otherwise the tilescale layout of a [ts_rows, ts_k] operand (rows padded to
// 256): FP6 codes as two K128-blocked planes, C0 [rows/16, K/128, 16, 64] then C1
// [rows/32, K/128, 32, 32], and the scale slab of GEMM role A or B (interleave 0); see
// primus_turbo/pytorch/core/tilescale.py.
// `ts_ilv`: role B's scale interleave (0 or 4); `fp4`: the direction is MXFP4 (codes row-major
// [rows, K/2]) rather than MXFP6.
//
// A pack that is one leg of a joined operand (MXFP6Placement::k_total) is written at an offset
// into the joined blob: `grp_off` 32-wide groups along the contraction axis (the row direction,
// whose contraction runs along the leg's columns), `row_off` rows (the column direction, whose
// rows are the leg's columns). Both are zero for a pack that is the whole operand.
struct PackTarget {
    int32_t nk_pad;
    int32_t ts_k;
    int32_t ts_rows;
    int32_t ts_is_b;
    int32_t ts_ilv;
    int32_t fp4;
    int32_t grp_off;
    int32_t row_off;
    // An MXFP6 tilescale direction only: where the C1 plane starts. nullptr: right after C0 in the
    // codes buffer (the one-blob layout). A caller packing into plane buffers of its own (the
    // range-closed gather planes) passes the C1 plane's own buffer; its offsets are those of a
    // C1 plane of `ts_rows` rows.
    uint8_t *c1 = nullptr;
};

// Byte of (row, 32-wide k-block) in a tilescale scale slab (tilescale.py: ts_scale_byte).
__device__ __forceinline__ int64_t ts_scale_byte(const int64_t row, const int32_t kblk,
                                                 const bool is_b, const int32_t K,
                                                 const int32_t ilv = 0) {
    const int32_t kk       = K / 256;
    const int32_t ku_shift = (kk % 2 == 0) ? 1 : 0;
    const int32_t nw_shift = ku_shift + 1;
    const int32_t kdw      = kblk >> 2;
    const int32_t g        = kblk & 3;
    const int32_t kh       = kdw >> nw_shift;
    const int32_t rem      = kdw & ((1 << nw_shift) - 1);
    const int32_t u        = rem >> 1;
    const int32_t lo       = rem & 1;
    const int64_t grp      = row >> 6;
    const int32_t loc      = static_cast<int32_t>(row & 63);
    const int64_t wi       = is_b ? (grp >> 2) * 2 + (grp & 1) : grp >> 1;
    const int32_t r_region = static_cast<int32_t>(is_b ? (grp & 3) >> 1 : grp & 1);
    const int32_t last     = r_region * 2 + lo;
    const int32_t r        = ilv ? (loc >> 2) : (loc & 15);
    const int32_t t        = ilv ? (loc & 3) : (loc >> 4);
    const int64_t base     = ((wi * kk + (kh << ku_shift)) * 64 + r) * 4;
    return (base + u * 256 + g * 64 + last) * 4 + t;
}

// Convert one rotated group with its scales and scatter it into the packed blob. `out_row` is
// the row of the packed operand and `group` the 32-block index along its contraction axis.
__device__ __forceinline__ void
mxfp6_store_group(const float (&values)[kGroupSize], const bool all_zero, const uint8_t scale_exp,
                  const uint8_t conversion_exp, const int64_t out_row, const int32_t group,
                  const PackTarget target, uint8_t *__restrict__ packed,
                  uint8_t *__restrict__ packed_scale) {
    float16_t even;
    float16_t odd;
#pragma unroll
    for (int i = 0; i < kGroupSize / 2; ++i) {
        even[i] = values[2 * i];
        odd[i]  = values[2 * i + 1];
    }
    const uint32_t scale_bits =
        conversion_exp == 0 ? 0x00400000u : static_cast<uint32_t>(conversion_exp) << 23;
    const float mx_scale = __builtin_bit_cast(float, scale_bits);
#if defined(__gfx950__)
    const packed_fp6x32_t fp6 =
        all_zero ? packed_fp6x32_t{}
                 : __builtin_amdgcn_cvt_scalef32_2xpk16_fp6_f32(even, odd, mx_scale);
#else
    const packed_fp6x32_t fp6{};
#endif

    const int32_t step    = group / kGroupsPerKTile;
    const int32_t k_group = group % kGroupsPerKTile;
    int64_t       c0_base;
    int64_t       c1_base;
    int64_t       scale_address;
    // The buffer c1_base is relative to: the codes buffer, or the C1 plane's own.
    uint8_t *c1_origin = packed;
    if (target.ts_k != 0) {
        const int32_t k128 = target.ts_k / kKTile;
        c0_base = ((out_row / 16) * k128 + step) * 1024 + (out_row % 16) * 64 + k_group * 16;
        if (target.c1 != nullptr) {
            c1_origin = target.c1;
            c1_base   = ((out_row / 32) * k128 + step) * 1024 + (out_row % 32) * 32 + k_group * 8;
        } else {
            c1_base = static_cast<int64_t>(target.ts_rows) * (target.ts_k / 2) +
                      ((out_row / 32) * k128 + step) * 1024 + (out_row % 32) * 32 + k_group * 8;
        }
        scale_address = ts_scale_byte(out_row, group, target.ts_is_b != 0, target.ts_k);
    } else {
        const int32_t tile_row  = static_cast<int32_t>(out_row / kTileRows);
        const int32_t rem       = static_cast<int32_t>(out_row % kTileRows);
        const int32_t row_block = rem / 16;
        const int32_t row16     = rem % 16;
        const int32_t block     = row_block * 64 + k_group * 16 + row16;
        const int64_t tile_base =
            (static_cast<int64_t>(tile_row) * target.nk_pad + step) * kPackedTileBytes;
        c0_base                   = tile_base + block * kC0BytesPerBlock;
        c1_base                   = tile_base + kC1PlaneOffset + block * kC1BytesPerBlock;
        const int32_t scale_upper = rem / 128;
        const int32_t scale_sub   = (rem % 128) / 16;
        scale_address = (static_cast<int64_t>(tile_row) * target.nk_pad + step) * kScaleTileBytes +
                        scale_upper * 512 + k_group * 128 + row16 * 8 + scale_sub;
    }
    *reinterpret_cast<uint4_t *>(packed + c0_base) = *reinterpret_cast<const uint4_t *>(&fp6);
    *reinterpret_cast<uint2_t *>(c1_origin + c1_base) =
        *reinterpret_cast<const uint2_t *>(reinterpret_cast<const uint8_t *>(&fp6) + 16);
    packed_scale[scale_address] = scale_exp;
}

/*
 * Quantize one 32-value group, read from LDS at `src` with element stride `stride`, and
 * scatter it into the packed blob: the complete definition of the packer's result for a group.
 *
 * One thread owns the whole group: no cross-lane traffic, and the conversion instruction
 * consumes all 32 values from one lane anyway. Running the five butterfly stages in-lane visits
 * the same additions in the same order as AITER's four-lanes-per-group version, so the results
 * are identical. The row and column directions differ only in `stride` and in what `out_row`
 * and `group` mean.
 *
 * Overflow: AITER rotates first and redoes a group on its overflow-safe path when the rotated
 * amax is not finite. Here the decision is taken on the input amax instead: a group with an
 * input at or above 2^123 (the only groups whose butterfly can overflow) takes the safe path.
 * Where the plain path would not have overflowed the safe path yields the same codes and scales
 * -- its prescale and its 32/sqrt(32) post-multiply are exact powers of two away from the plain
 * path's, and the stored scale is biased back by the same power -- so the result matches
 * AITER's for every group either way. The prescale is a multiply by 1 or 2^-8, both exact, so
 * one rotation serves both paths.
 *
 * The kernel does not run this on every group: mxfp6_emit_group does, bit for bit, at the cost
 * of the plain path alone, and hands the groups it cannot clear back to this function.
 */
template <typename DType>
__device__ __forceinline__ void
mxfp6_emit_group_checked(const uint16_t *src, const int stride, const int64_t out_row,
                         const int32_t group, const PackTarget target, uint8_t *__restrict__ packed,
                         uint8_t *__restrict__ packed_scale) {
    float values[kGroupSize];
    float input_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i) {
        values[i] = to_dot_operand<DType>(src[i * stride]);
        if constexpr (std::is_same_v<DType, bfloat16>)
            input_amax = fmaxf(input_amax, fabsf(values[i]));
    }
    // fp16 tops out at 65504, so only bf16 can reach the threshold. fmaxf drops NaNs, as the
    // rotated amax does in AITER: a NaN group has every rotated value NaN, amax 0, on either path.
    const bool    safe     = input_amax >= kHadamardSafetyThreshold;
    const int32_t shift    = safe ? kHadamardSafetyShift : 0;
    const float   prescale = safe ? kHadamard32SafePrescale : 1.0f;
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i)
        values[i] *= prescale;
    hadamard32_unpaired(values, safe ? kHadamard32SafePostNorm : kHadamard32Norm);
    const float amax = group_amax(values);

    // E8M0 1.0 for an all-zero group; otherwise floor(log2(amax)) - 2, biased back by the safe
    // path's prescale for storage but not for the conversion, which sees prescaled values.
    int32_t scale = 0;
    if (amax != 0.0f) {
        const uint32_t exponent = (__builtin_bit_cast(uint32_t, amax) >> 23) & 0xFFu;
        const int32_t  work     = clamp_scale(
            exponent == 0u ? -127
                           : (exponent == 0xFFu ? 127 : static_cast<int32_t>(exponent) - 129));
        scale = clamp_scale(work + shift);
    }
    const uint8_t scale_exp      = static_cast<uint8_t>(scale + 127);
    const uint8_t conversion_exp = static_cast<uint8_t>(scale - shift + 127);
    mxfp6_store_group(values, amax == 0.0f, scale_exp, conversion_exp, out_row, group, target,
                      packed, packed_scale);
}

/*
 * The per-group emit of the kernel: mxfp6_emit_group_checked's result for every group it
 * returns false for, from the plain path alone. Returns true for a group that the caller has to
 * re-emit with mxfp6_emit_group_checked; for bf16 that is in practice none, for fp16 never.
 *
 * The plain path is computed first and its amax taken with a NaN-propagating maximum. If that
 * amax is below kPlainPathAmaxLimit, no rotated value is a NaN or an infinity, so no input was
 * (a NaN input makes every rotated value NaN, an infinite one every value infinite or NaN), the
 * butterfly did not overflow (an overflowed partial sum leaves an infinity or a NaN in every
 * value that depends on it), and every input was below 2^123 (the rotation is orthonormal, so
 * the largest rotated value is at least the input amax / sqrt(32), less fp32 rounding of a
 * relative 1e-5).
 * Those are exactly the groups on which the checked emit takes the plain path, through the same
 * operations, and on which its fmaxf amax equals this one -- so the stored bytes are the same.
 *
 * Testing the input amax up front instead, as the checked emit does, cost every group a second
 * pass over its 32 inputs and a predicated prescale: ~70 VALU per group and 2 VGPRs, 64 -> 66,
 * which takes the dual packers from 8 to 7 waves per SIMD.
 */
template <typename DType>
__device__ __forceinline__ bool
mxfp6_emit_group(const uint16_t *src, const int stride, const int64_t out_row, const int32_t group,
                 const PackTarget target, uint8_t *__restrict__ packed,
                 uint8_t *__restrict__ packed_scale) {
    float values[kGroupSize];
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i)
        values[i] = to_dot_operand<DType>(src[i * stride]);
    hadamard32(values, kHadamard32Norm);
    // fp16 never takes the safe path (see the checked emit), so its plain path is the result.
    float amax = 0.0f;
    bool  redo = false;
    if constexpr (std::is_same_v<DType, bfloat16>) {
#pragma unroll
        for (int i = 0; i < kGroupSize; ++i)
            amax = __builtin_elementwise_maximum(amax, fabsf(values[i]));
        redo = !(amax < kPlainPathAmaxLimit);
    } else {
        amax = group_amax(values);
    }

    int32_t scale = 0;
    if (amax != 0.0f) {
        const uint32_t exponent = (__builtin_bit_cast(uint32_t, amax) >> 23) & 0xFFu;
        scale                   = clamp_scale(exponent == 0u
                                                  ? -127
                                                  : (exponent == 0xFFu ? 127 : static_cast<int32_t>(exponent) - 129));
    }
    const uint8_t scale_exp = static_cast<uint8_t>(scale + 127);
    mxfp6_store_group(values, amax == 0.0f, scale_exp, scale_exp, out_row, group, target, packed,
                      packed_scale);
    return redo;
}

// ---------------------------------------------------------------------------
// Prologues: an elementwise function applied to the input as it is staged, so the tensor it
// produces never reaches HBM. The result is rounded to DType before it is packed, exactly as
// the unfused epilogue kernel would have stored it, so the packed blob is that of the
// materialised epilogue output (up to the tanh, see below).
// ---------------------------------------------------------------------------

// The exact value of a DType bit pattern, for prologue arithmetic (unlike to_dot_operand, which
// rounds fp16 through bf16 for the Hadamard).
template <typename DType> __device__ __forceinline__ float to_float(const uint16_t bits) {
    if constexpr (std::is_same_v<DType, bfloat16>)
        return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
    else
        return __half2float(__builtin_bit_cast(half, bits));
}

// Round-to-nearest-even to DType, as c10::BFloat16 / __float2half do.
template <typename DType> __device__ __forceinline__ uint16_t from_float(const float value) {
    if constexpr (std::is_same_v<DType, bfloat16>) {
        const uint32_t bits = __builtin_bit_cast(uint32_t, value);
        return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    } else {
        return __builtin_bit_cast(uint16_t, __float2half(value));
    }
}

// The DType-rounded value, still in fp32.
template <typename DType> __device__ __forceinline__ float round_to_dtype(const float value) {
    return to_float<DType>(from_float<DType>(value));
}

/*
 * tanh-approximation GELU and its derivative, without forming tanh.
 *
 * With u = beta (x + kappa x^3) and E = e^{-2u} (one hardware exp2),
 *     1 + tanh(u) = 2 / (1 + E)        1 - tanh(u)^2 = 4E / (1 + E)^2
 * so gelu(x) = x / (1 + E). This is a different rounding of the activation than ATen's, not a
 * less accurate one (the left tail, where 1 + tanh(u) cancels, is better conditioned), and it is
 * what makes the fused prologue cheaper than the separate kernel it replaces: a libm tanh costs
 * more instructions than the rest of the prologue together. u is formed as ATen forms it.
 */
constexpr float kGeluBeta        = 0.7978845608028654f; // sqrt(2/pi)
constexpr float kGeluKappa       = 0.044715f;
constexpr float kGeluNegTwoLog2e = -2.0f * 1.4426950408889634f;
// Below this, tanhf(u) is exactly -1, so the activation and its derivative are exactly zero.
constexpr float kGeluSaturate = -9.02f;

__device__ __forceinline__ float gelu_tanh(const float x) {
    const float inner = kGeluBeta * (x + kGeluKappa * (x * x * x));
    if (inner < kGeluSaturate)
        return 0.0f;
    const float e = __builtin_amdgcn_exp2f(inner * kGeluNegTwoLog2e);
    return x * __builtin_amdgcn_rcpf(1.0f + e);
}

__device__ __forceinline__ float gelu_tanh_backward(const float grad, const float x) {
    const float x_sq  = x * x;
    const float inner = kGeluBeta * (x + kGeluKappa * (x_sq * x));
    if (inner < kGeluSaturate)
        return 0.0f;
    const float e = __builtin_amdgcn_exp2f(inner * kGeluNegTwoLog2e);
    const float d = __builtin_amdgcn_rcpf(1.0f + e); // (1 + tanh) / 2
    // d/dx [0.5 x (1 + tanh u)] = d + 0.5 x (1 - tanh^2) du/dx, with 4E/(1+E)^2 = 4 E d^2.
    const float inner_derivative = 2.0f * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
    return grad * (d + x * e * d * d * inner_derivative);
}

// One element of the prologue. The bias-add is rounded to DType before the activation reads
// it, because in the graph being replaced it is a DType tensor op.
template <typename DType, MXFP6Prologue PROLOGUE, bool HAS_BIAS>
__device__ __forceinline__ uint16_t prologue_element(const uint16_t x_bits, const uint16_t aux_bits,
                                                     const float bias) {
    float x = to_float<DType>(x_bits);
    if constexpr (HAS_BIAS)
        x = round_to_dtype<DType>(x + bias);
    if constexpr (PROLOGUE == MXFP6Prologue::BiasGelu)
        return from_float<DType>(gelu_tanh(x));
    else
        return from_float<DType>(gelu_tanh_backward(to_float<DType>(aux_bits), x));
}

// bf16 pairs, rounded by v_cvt_pk_bf16_f32 (round-to-nearest-even, so identical to from_float
// on every non-NaN value).
using bf16x2_t = __bf16 __attribute__((ext_vector_type(2)));
using float2_t = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t pack_bf16x2(const float lo, const float hi) {
    const float2_t v = {lo, hi};
    return __builtin_bit_cast(uint32_t, __builtin_convertvector(v, bf16x2_t));
}
__device__ __forceinline__ float bf16_lo(const uint32_t w) {
    return __builtin_bit_cast(float, w << 16);
}
__device__ __forceinline__ float bf16_hi(const uint32_t w) {
    return __builtin_bit_cast(float, w & 0xffff0000u);
}

// ---------------------------------------------------------------------------
// MXFP4 (E2M1) direction, in the tilescale layout (MXFP6PackLayout::Fp4Tilescale*).
//
// The quantization is AITER's MXFP4 packer's (32-point Hadamard, then MXFP4), which is not the
// MXFP6 emit with a narrower convert:
//   - the 1/sqrt(32) goes in first, folded into the butterfly's first stage, where the MXFP6
//     emit multiplies the rotated group at the end -- the two orders round differently;
//   - the rotated values are rounded to bf16, and the amax is taken from those;
//   - the E8M0 scale is RCEIL, ceil_pow2(amax / 6), with amax floored at 1e-10 (an all-zero
//     group gets a small finite scale, as in AITER, never byte 0);
//   - the convert rounds to nearest (v_cvt_scalef32_pk_fp4_bf16).
// There is no overflow-safe path: the normalisation ahead of the butterfly keeps every partial
// sum within 32/sqrt(32) of the inputs.
// ---------------------------------------------------------------------------

constexpr float kFp4InvMaxPos = 1.0f / 6.0f; // E2M1's largest finite value is 6

// The normalised Sylvester H32 in the MXFP4 order: the first stage's adds take the even
// element's normalisation as a fused multiply-add, fma(a, c, b * c) and fma(a, c, -(b * c)) --
// spelled out, because left to the compiler the contraction depends on the surrounding code and
// can flip the sign of a zero code -- then the butterflies h = 2, 4, 8, 16.
__device__ __forceinline__ void hadamard32_fp4(float (&values)[kGroupSize]) {
#pragma unroll
    for (int i = 0; i < kGroupSize; i += 2) {
        const float a = values[i];
        const float b = values[i + 1] * kHadamard32Norm;
        values[i]     = __builtin_fmaf(a, kHadamard32Norm, b);
        values[i + 1] = __builtin_fmaf(a, kHadamard32Norm, -b);
    }
#pragma unroll
    for (int stage = 1; stage < 5; ++stage) {
        const int h = 1 << stage;
#pragma unroll
        for (int pair = 0; pair < kGroupSize / 2; ++pair) {
            const int   i0 = (pair / h) * (2 * h) + pair % h;
            const int   i1 = i0 + h;
            const float x0 = values[i0];
            const float x1 = values[i1];
            values[i0]     = x0 + x1;
            values[i1]     = x0 - x1;
        }
    }
}

// Quantize one 32-value group, read from LDS at `src` with element stride `stride`, as MXFP4 and
// store it in the tilescale layout of `target`: 16 code bytes at row `out_row`, byte 16 * group,
// of the row-major [rows, K/2] codes, and the scale byte at its slab position.
template <typename DType>
__device__ __forceinline__ void
mxfp4_emit_group(const uint16_t *src, const int stride, const int64_t out_row, const int32_t group,
                 const PackTarget target, uint8_t *__restrict__ packed,
                 uint8_t *__restrict__ packed_scale) {
    float values[kGroupSize];
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i)
        values[i] = to_dot_operand<DType>(src[i * stride]);
    hadamard32_fp4(values);

    // The group as bf16 pairs from here on: AITER rounds here and takes the amax from the rounded
    // values, and sixteen bf16x2 registers hold what would otherwise be thirty-two f32 ones
    // through the chain of converts below.
    bf16x2_t pairs[kGroupSize / 2];
#pragma unroll
    for (int i = 0; i < kGroupSize / 2; ++i) {
        pairs[i][0] = static_cast<__bf16>(values[2 * i]);
        pairs[i][1] = static_cast<__bf16>(values[2 * i + 1]);
    }
    float amax = 1.0e-10f;
#pragma unroll
    for (int i = 0; i < kGroupSize / 2; ++i) {
        amax = fmaxf(amax, fabsf(static_cast<float>(pairs[i][0])));
        amax = fmaxf(amax, fabsf(static_cast<float>(pairs[i][1])));
    }
    // RCEIL: bump the exponent of amax / 6 whenever a mantissa bit survives the divide.
    const uint32_t scaled   = __builtin_bit_cast(uint32_t, amax *kFp4InvMaxPos);
    uint32_t       exponent = (scaled >> 23) & 0xFFu;
    if (exponent < 0xFFu && (scaled & 0x7FFFFFu))
        exponent += 1;
    const uint8_t scale_exp = static_cast<uint8_t>(exponent);
    // E8M0 byte zero is 2^-127; an f32 with a zero exponent field is zero, so the hardware gets
    // the normal / subnormal boundary instead.
    const float conversion_scale = __builtin_bit_cast(
        float, scale_exp == 0 ? 0x00400000u : static_cast<uint32_t>(scale_exp) << 23);

    // Word w carries values 8w .. 8w + 7. The convert's byte select must be a literal.
    uint4_t words = {0u, 0u, 0u, 0u};
#if defined(__gfx950__)
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int p    = 4 * w;
        uint32_t  word = 0;
        word = __builtin_amdgcn_cvt_scalef32_pk_fp4_bf16(word, pairs[p + 0], conversion_scale, 0);
        word = __builtin_amdgcn_cvt_scalef32_pk_fp4_bf16(word, pairs[p + 1], conversion_scale, 1);
        word = __builtin_amdgcn_cvt_scalef32_pk_fp4_bf16(word, pairs[p + 2], conversion_scale, 2);
        word = __builtin_amdgcn_cvt_scalef32_pk_fp4_bf16(word, pairs[p + 3], conversion_scale, 3);
        words[w] = word;
    }
#endif
    const int64_t address = out_row * (target.ts_k / 2) + static_cast<int64_t>(group) * 16;
    *reinterpret_cast<uint4_t *>(packed + address) = words;
    packed_scale[ts_scale_byte(out_row, group, target.ts_is_b != 0, target.ts_k, target.ts_ilv)] =
        scale_exp;
}

// The prologue over a whole staged tile, in place in LDS. Each thread keeps the same columns
// on every pass, so the bias is read once per thread. The bias test is hoisted into two
// instantiations of the loop; it cannot become an add of zero, as -0 + 0 is +0.
template <typename DType, MXFP6Prologue PROLOGUE, int TILE_N>
__device__ __forceinline__ void
apply_prologue_tile(uint16_t (*s_tile)[TILE_N], const uint16_t (*s_aux)[TILE_N],
                    const uint16_t *__restrict__ bias, const int32_t tile_n, const int32_t N) {
    constexpr int kStep = THREADS_PER_BLOCK * kStageVec;
    static_assert(kStep % TILE_N == 0, "a thread's columns must not move between passes");
    const int local_n = (threadIdx.x * kStageVec) % TILE_N;
    float     bias_f[kStageVec];
    if (bias != nullptr) {
        uint16_t staged[kStageVec];
        stage_vector(staged, bias, 0, tile_n + local_n, N, N);
#pragma unroll
        for (int i = 0; i < kStageVec; ++i)
            bias_f[i] = to_float<DType>(staged[i]);
    }
    const auto run = [&](auto has_bias) {
        constexpr bool kHasBias = decltype(has_bias)::value;
#pragma unroll
        for (int base = threadIdx.x * kStageVec; base < TILE_M * TILE_N; base += kStep) {
            const int local_m = base / TILE_N;
            uint4     in      = *reinterpret_cast<const uint4 *>(&s_tile[local_m][local_n]);
            uint4     g       = {};
            if constexpr (PROLOGUE == MXFP6Prologue::BiasGeluBackward)
                g = *reinterpret_cast<const uint4 *>(&s_aux[local_m][local_n]);
            const uint32_t *w  = reinterpret_cast<const uint32_t *>(&in);
            const uint32_t *gw = reinterpret_cast<const uint32_t *>(&g);
            uint4           out;
            uint32_t       *o = reinterpret_cast<uint32_t *>(&out);
            if constexpr (std::is_same_v<DType, bfloat16>) {
#pragma unroll
                for (int j = 0; j < kStageVec / 2; ++j) {
                    float x0 = bf16_lo(w[j]);
                    float x1 = bf16_hi(w[j]);
                    if constexpr (kHasBias) {
                        const uint32_t r = pack_bf16x2(x0 + bias_f[2 * j], x1 + bias_f[2 * j + 1]);
                        x0               = bf16_lo(r);
                        x1               = bf16_hi(r);
                    }
                    if constexpr (PROLOGUE == MXFP6Prologue::BiasGelu)
                        o[j] = pack_bf16x2(gelu_tanh(x0), gelu_tanh(x1));
                    else
                        o[j] = pack_bf16x2(gelu_tanh_backward(bf16_lo(gw[j]), x0),
                                           gelu_tanh_backward(bf16_hi(gw[j]), x1));
                }
            } else {
                const uint16_t *x16 = reinterpret_cast<const uint16_t *>(w);
                const uint16_t *g16 = reinterpret_cast<const uint16_t *>(gw);
                uint16_t       *o16 = reinterpret_cast<uint16_t *>(o);
#pragma unroll
                for (int i = 0; i < kStageVec; ++i)
                    o16[i] = prologue_element<DType, PROLOGUE, kHasBias>(
                        x16[i], g16[i], kHasBias ? bias_f[i] : 0.0f);
            }
            *reinterpret_cast<uint4 *>(&s_tile[local_m][local_n]) = out;
        }
    };
    if (bias != nullptr)
        run(std::true_type{});
    else
        run(std::false_type{});
}

// Issue the direct-to-LDS loads of a whole TILE_M x TILE_N patch that lies inside the operand.
// The buffer resource is based at the patch's first row, so every offset fits in 32 bits for
// any row stride the host accepts (ld < 2^24). `ld` is the element stride between rows (N for a
// contiguous input); the resource ends with the last row's N elements, which is the old extent
// when ld == N. The caller waits for them.
template <typename DType, int TILE_N>
__device__ __forceinline__ void
issue_full_tile(uint16_t (*s_tile)[TILE_N], const DType *__restrict__ input, const int32_t tile_m,
                const int32_t tile_n, const int32_t N, const int32_t ld) {
    constexpr int kVecsPerRow = TILE_N / kStageVec;
    constexpr int kStageRows  = THREADS_PER_BLOCK / kVecsPerRow; // rows per block-wide load
    constexpr int kStages     = TILE_M / kStageRows;
    constexpr int kWaveRows   = 64 / kVecsPerRow; // rows per wave-wide load
    static_assert(TILE_M % kStageRows == 0);

    const DType   *base  = input + static_cast<int64_t>(tile_m) * ld + tile_n;
    const uint32_t bytes = static_cast<uint32_t>(
        (static_cast<int64_t>(TILE_M - 1) * ld + N - tile_n) * static_cast<int64_t>(sizeof(DType)));
    const int32x4_t resource = make_buffer_resource(base, bytes);
    const int       wave     = threadIdx.x / 64;
    const int       local_m  = threadIdx.x / kVecsPerRow;
    const int       local_n  = (threadIdx.x % kVecsPerRow) * kStageVec;
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        const int byte_offset =
            ((stage * kStageRows + local_m) * ld + local_n) * static_cast<int>(sizeof(DType));
        const uintptr_t lds_base =
            reinterpret_cast<uintptr_t>(&s_tile[stage * kStageRows + wave * kWaveRows][0]);
        llvm_amdgcn_raw_buffer_load_lds(resource, reinterpret_cast<as3_uint32_ptr>(lds_base), 16,
                                        byte_offset, 0, 0, 0);
    }
}

// Stage a patch that overhangs the operand, applying the prologue on the way. Everything
// outside the operand becomes zero, which is what the padded region of the blob must encode:
// the grid covers the operand padded to 256 on both axes, and padding on either axis lands on
// one direction's contraction axis. Rows past M skip the prologue; columns past N stage x, aux
// and bias as zero, and both prologues map that to zero.
template <typename DType, int TILE_N, MXFP6Prologue PROLOGUE>
__device__ __forceinline__ void
stage_partial_tile(uint16_t (*s_tile)[TILE_N], const DType *__restrict__ input,
                   const DType *__restrict__ aux, const DType *__restrict__ bias,
                   const int32_t tile_m, const int32_t tile_n, const int32_t M, const int32_t N,
                   const int32_t ld_in, const int32_t ld_aux) {
    const auto *__restrict__ input_u16 = reinterpret_cast<const uint16_t *>(input);
#pragma unroll
    for (int base = threadIdx.x * kStageVec; base < TILE_M * TILE_N;
         base += THREADS_PER_BLOCK * kStageVec) {
        const int local_m           = base / TILE_N;
        const int local_n           = base % TILE_N;
        const int global_m          = tile_m + local_m;
        const int global_n          = tile_n + local_n;
        uint16_t  staged[kStageVec] = {};
        if (global_m < M) {
            stage_vector(staged, input_u16, global_m, global_n, N, ld_in);
            if constexpr (PROLOGUE != MXFP6Prologue::Identity) {
                uint16_t aux_staged[kStageVec]  = {};
                uint16_t bias_staged[kStageVec] = {};
                if constexpr (PROLOGUE == MXFP6Prologue::BiasGeluBackward)
                    stage_vector(aux_staged, reinterpret_cast<const uint16_t *>(aux), global_m,
                                 global_n, N, ld_aux);
                if (bias != nullptr) {
                    stage_vector(bias_staged, reinterpret_cast<const uint16_t *>(bias), 0, global_n,
                                 N, N);
#pragma unroll
                    for (int i = 0; i < kStageVec; ++i)
                        staged[i] = prologue_element<DType, PROLOGUE, true>(
                            staged[i], aux_staged[i], to_float<DType>(bias_staged[i]));
                } else {
#pragma unroll
                    for (int i = 0; i < kStageVec; ++i)
                        staged[i] = prologue_element<DType, PROLOGUE, false>(staged[i],
                                                                             aux_staged[i], 0.0f);
                }
            }
        }
        *reinterpret_cast<uint4 *>(&s_tile[local_m][local_n]) =
            *reinterpret_cast<const uint4 *>(staged);
    }
}

// ---------------------------------------------------------------------------
// Gate prologues (MXFP6Prologue::GateMul / GateMulRows): input * gate[gate_row(m), n], the
// product in fp32 rounded once to DType. GateMul: row m of the packer input is sbhd row
// s * B + b with B a power of two, so its gate row is the low bits of m. GateMulRows: m % B
// (sbhd) or m / S (bshd) for any B / S, the quotient by a multiply-high. The gate table is
// [B, N] and stays in cache; each pass reads the 16 bytes of it under the thread's columns.
// ---------------------------------------------------------------------------

template <typename DType>
__device__ __forceinline__ uint16_t gate_mul_element(const uint16_t x_bits, const uint16_t g_bits) {
    return from_float<DType>(to_float<DType>(x_bits) * to_float<DType>(g_bits));
}

template <typename DType>
__device__ __forceinline__ int32_t gate_row(const MXFP6GateMulArgs<DType> &args, const int32_t m) {
    return m & args.batch_mask;
}

template <typename DType>
__device__ __forceinline__ int32_t gate_row(const MXFP6GateRowsArgs<DType> &args, const int32_t m) {
    const int32_t q = static_cast<int32_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(m)) * args.magic) >> args.shift);
    return args.bshd ? q : m - q * args.divisor;
}

// The prologue over a whole staged tile, in place in LDS.
template <typename DType, int TILE_N, typename GateArgs>
__device__ __forceinline__ void apply_gate_mul_tile(uint16_t (*s_tile)[TILE_N],
                                                    const GateArgs &args, const int32_t tile_m,
                                                    const int32_t tile_n, const int32_t N) {
    constexpr int kStep = THREADS_PER_BLOCK * kStageVec;
    static_assert(kStep % TILE_N == 0, "a thread's columns must not move between passes");
    const int local_n             = (threadIdx.x * kStageVec) % TILE_N;
    const auto *__restrict__ gate = reinterpret_cast<const uint16_t *>(args.gate);
#pragma unroll
    for (int base = threadIdx.x * kStageVec; base < TILE_M * TILE_N; base += kStep) {
        const int local_m = base / TILE_N;
        uint16_t  g16[kStageVec];
        stage_vector(g16, gate, gate_row(args, tile_m + local_m), tile_n + local_n, N, N);
        const uint4     in = *reinterpret_cast<const uint4 *>(&s_tile[local_m][local_n]);
        const uint32_t *w  = reinterpret_cast<const uint32_t *>(&in);
        const uint32_t *gw = reinterpret_cast<const uint32_t *>(g16);
        uint4           out;
        uint32_t       *o = reinterpret_cast<uint32_t *>(&out);
        if constexpr (std::is_same_v<DType, bfloat16>) {
#pragma unroll
            for (int j = 0; j < kStageVec / 2; ++j)
                o[j] = pack_bf16x2(bf16_lo(w[j]) * bf16_lo(gw[j]), bf16_hi(w[j]) * bf16_hi(gw[j]));
        } else {
            const uint16_t *x16 = reinterpret_cast<const uint16_t *>(w);
            uint16_t       *o16 = reinterpret_cast<uint16_t *>(o);
#pragma unroll
            for (int i = 0; i < kStageVec; ++i)
                o16[i] = gate_mul_element<DType>(x16[i], g16[i]);
        }
        *reinterpret_cast<uint4 *>(&s_tile[local_m][local_n]) = out;
    }
}

// A patch that overhangs the operand: rows past M stage as zero, columns past N stage x and the
// gate as zero (a zero product).
template <typename DType, int TILE_N, typename GateArgs>
__device__ __forceinline__ void
stage_partial_gate_mul_tile(uint16_t (*s_tile)[TILE_N], const DType *__restrict__ input,
                            const GateArgs &args, const int32_t tile_m, const int32_t tile_n,
                            const int32_t M, const int32_t N) {
    const auto *__restrict__ input_u16 = reinterpret_cast<const uint16_t *>(input);
    const auto *__restrict__ gate      = reinterpret_cast<const uint16_t *>(args.gate);
#pragma unroll
    for (int base = threadIdx.x * kStageVec; base < TILE_M * TILE_N;
         base += THREADS_PER_BLOCK * kStageVec) {
        const int local_m           = base / TILE_N;
        const int local_n           = base % TILE_N;
        const int global_m          = tile_m + local_m;
        const int global_n          = tile_n + local_n;
        uint16_t  staged[kStageVec] = {};
        if (global_m < M) {
            uint16_t g16[kStageVec];
            stage_vector(staged, input_u16, global_m, global_n, N, N);
            stage_vector(g16, gate, gate_row(args, global_m), global_n, N, N);
#pragma unroll
            for (int i = 0; i < kStageVec; ++i)
                staged[i] = gate_mul_element<DType>(staged[i], g16[i]);
        }
        *reinterpret_cast<uint4 *>(&s_tile[local_m][local_n]) =
            *reinterpret_cast<const uint4 *>(staged);
    }
}

// Group gi of a staged tile in either direction. Row groups contract along N, TILE_N / 32 of
// them per staged row; column groups contract along M, i.e. they are the rows of x.T. CHECKED
// selects mxfp6_emit_group_checked (returns false) over mxfp6_emit_group.
template <int TILE_N> constexpr int kRowGroups = TILE_M * (TILE_N / kGroupSize);
template <int TILE_N> constexpr int kColGroups = TILE_N * (TILE_M / kGroupSize);

template <typename DType, int TILE_N, bool CHECKED, bool FP4 = false>
__device__ __forceinline__ bool
emit_row_group(const uint16_t (*s_tile)[TILE_N], const int gi, const int32_t tile_m,
               const int32_t tile_n, const PackTarget target, uint8_t *__restrict__ packed,
               uint8_t *__restrict__ packed_scale) {
    constexpr int kBlocksPerRow = TILE_N / kGroupSize;
    const int     local_m       = gi / kBlocksPerRow;
    const int     k_block       = gi % kBlocksPerRow;
    const auto   *src           = &s_tile[local_m][k_block * kGroupSize];
    const int64_t out_row       = tile_m + local_m;
    const int32_t group         = tile_n / kGroupSize + k_block + target.grp_off;
    if constexpr (FP4) { // no redo path: one emit serves every group
        if constexpr (!CHECKED)
            mxfp4_emit_group<DType>(src, 1, out_row, group, target, packed, packed_scale);
        return false;
    } else if constexpr (CHECKED) {
        mxfp6_emit_group_checked<DType>(src, 1, out_row, group, target, packed, packed_scale);
        return false;
    } else {
        return mxfp6_emit_group<DType>(src, 1, out_row, group, target, packed, packed_scale);
    }
}

template <typename DType, int TILE_N, bool CHECKED, bool FP4 = false>
__device__ __forceinline__ bool
emit_col_group(const uint16_t (*s_tile)[TILE_N], const int gi, const int32_t tile_m,
               const int32_t tile_n, const PackTarget target, uint8_t *__restrict__ packed,
               uint8_t *__restrict__ packed_scale) {
    constexpr int kBlocksPerCol = TILE_M / kGroupSize;
    const int     local_n       = gi / kBlocksPerCol;
    const int     k_block       = gi % kBlocksPerCol;
    const auto   *src           = &s_tile[k_block * kGroupSize][local_n];
    const int64_t out_row       = tile_n + local_n + target.row_off;
    const int32_t group         = tile_m / kGroupSize + k_block;
    if constexpr (FP4) {
        if constexpr (!CHECKED)
            mxfp4_emit_group<DType>(src, TILE_N, out_row, group, target, packed, packed_scale);
        return false;
    } else if constexpr (CHECKED) {
        mxfp6_emit_group_checked<DType>(src, TILE_N, out_row, group, target, packed, packed_scale);
        return false;
    } else {
        return mxfp6_emit_group<DType>(src, TILE_N, out_row, group, target, packed, packed_scale);
    }
}

// ---------------------------------------------------------------------------
// QK-norm + RoPE backward prologues (MXFP6Prologue::QkNormRopeBackward / QkNormRopeHalfBackward).
//
// The tile width is head_dim D (128 or 64) and q, k, v of a head are adjacent slices of
// mixed_qkv, so a block lies inside one slice of one head: blockIdx.x = 3 * head + slot (0 q,
// 1 k, 2 v); the host checks the geometry. Per staged row of a q / k block:
//   dn  = rope_backward(g, cos, sin)     interleaved: the rotation pairs 2i and 2i + 1;
//                                        half-split: i and i + D / 2
//   u   = x * rstd                       x = mixed_qkv, the norm's saved input
//   m   = sum_d(dn * w * u) / D
//   dx  = rstd * (dn * w - u * m)        rounded to DType: the value packed
//   dw += dn * u                         the norm weight's gradient, summed over rows
// and a v block stages dv itself. The arithmetic, operation order and dw reduction order are
// fixed, so the packed bytes and the weight gradient partials do not depend on the run: a thread
// keeps one 8-wide column chunk of one row per pass (rows t / C, t / C + 256 / C, ... with
// C = D / 8 lanes per row), the C lanes of a row sum the mean with a butterfly over lane ^ 1 ..
// lane ^ C / 2 (no LDS, no barrier, a fixed order), and the dw partials are combined in LDS in a
// fixed order, one thread per column. The half-split rotation takes its partner columns' g and
// sin from lane ^ C / 2 of the same row (a shuffle).
// ---------------------------------------------------------------------------

constexpr int kQkrTileN = 128; // head_dim of QkNormRopeBackward's first instantiation
template <int D> constexpr int kQkrChunksPerRow = D / kStageVec;
template <int D> constexpr int kQkrDwGroups     = THREADS_PER_BLOCK / kQkrChunksPerRow<D>;
// The width every QK-norm shuffle passes: a row's C lanes are an aligned group inside each
// aligned group of 16, and every shuffle XORs a lane with a mask below C, so it never leaves the
// row and the width bound (16 for head_dim 64 too) never applies. One width keeps every caller
// of the shuffle identical.
constexpr int kQkrShuffleWidth = kQkrChunksPerRow<kQkrTileN>;

// The operands of the prologues that take more than (aux, bias): MXFP6QkNormRopeArgs,
// MXFP6GateMulArgs and MXFP6GateRowsArgs; an empty type on the other instantiations.
struct NoPrologueArgs {};
template <typename DType, MXFP6Prologue PROLOGUE>
using prologue_args_t = std::conditional_t<
    PROLOGUE == MXFP6Prologue::QkNormRopeBackward ||
        PROLOGUE == MXFP6Prologue::QkNormRopeHalfBackward,
    MXFP6QkNormRopeArgs<DType>,
    std::conditional_t<PROLOGUE == MXFP6Prologue::GateMul, MXFP6GateMulArgs<DType>,
                       std::conditional_t<PROLOGUE == MXFP6Prologue::GateMulRows,
                                          MXFP6GateRowsArgs<DType>, NoPrologueArgs>>>;

template <typename DType, int D, bool HALF>
__device__ __forceinline__ void
stage_qk_norm_rope_backward(uint16_t (*s_tile)[D], float *s_dw, const DType *__restrict__ input,
                            const MXFP6QkNormRopeArgs<DType> &args, const int32_t tile_m,
                            const int32_t M, const int32_t N) {
    constexpr int   VEC    = kStageVec;
    constexpr int   ELEMS  = TILE_M * D;
    constexpr int   CHUNKS = kQkrChunksPerRow<D>;
    constexpr int   GROUPS = kQkrDwGroups<D>;
    constexpr float kInvD  = 1.0f / float(D);
    const int32_t   slot   = static_cast<int32_t>(blockIdx.x) % 3;
    const int32_t   head   = static_cast<int32_t>(blockIdx.x) / 3;
    const int32_t   tile_n = static_cast<int32_t>(blockIdx.x) * D;
    const bool      normed = slot < 2;

    const DType *__restrict__ grad     = slot == 0 ? args.dq : (slot == 1 ? args.dk : args.dv);
    const DType *__restrict__ w        = slot == 1 ? args.wk : args.wq;
    const float *__restrict__ rstd_p   = slot == 1 ? args.rstd_k : args.rstd_q;
    const auto *__restrict__ input_u16 = reinterpret_cast<const uint16_t *>(input);
    const auto *__restrict__ grad_u16  = reinterpret_cast<const uint16_t *>(grad);
    const auto *__restrict__ cos_u16   = reinterpret_cast<const uint16_t *>(args.cos);
    const auto *__restrict__ sin_u16   = reinterpret_cast<const uint16_t *>(args.sin);
    const auto *__restrict__ w_u16     = reinterpret_cast<const uint16_t *>(w);
    const int32_t gN                   = args.num_heads * D; // row stride of dq / dk / dv

    float dw_acc[VEC] = {};
#pragma unroll
    for (int base = threadIdx.x * VEC; base < ELEMS; base += THREADS_PER_BLOCK * VEC) {
        const int local_m  = base / D;
        const int local_n  = base % D;
        const int global_m = tile_m + local_m;
        const int global_n = tile_n + local_n;
        // Uniform over the lanes of a row, so they all reach the butterfly (and the half-split
        // shuffle) together.
        const bool live = global_m < M;

        uint16_t staged[VEC] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (live)
            stage_vector(staged, grad_u16, global_m, head * D + local_n, gN, gN);

        if (normed && live) {
            uint16_t x_staged[VEC], c_staged[VEC], s_staged[VEC], w_staged[VEC];
            stage_vector(x_staged, input_u16, global_m, global_n, N, N);
            stage_vector(c_staged, cos_u16, global_m, local_n, D, D);
            stage_vector(s_staged, sin_u16, global_m, local_n, D, D);
            stage_vector(w_staged, w_u16, 0, local_n, D, D);
            const float rstd = rstd_p[static_cast<int64_t>(global_m) * args.num_heads + head];

            float dn[VEC], uh[VEC], wv[VEC];
            if constexpr (HALF) {
                // Columns local_n .. + 7 pair with local_n ^ D / 2 .. + 7, held by lane ^ C / 2.
                uint16_t    g_p[VEC], s_p[VEC];
                const auto *g32  = reinterpret_cast<const uint32_t *>(staged);
                const auto *s32  = reinterpret_cast<const uint32_t *>(s_staged);
                auto       *gp32 = reinterpret_cast<uint32_t *>(g_p);
                auto       *sp32 = reinterpret_cast<uint32_t *>(s_p);
#pragma unroll
                for (int j = 0; j < VEC / 2; ++j) {
                    gp32[j] = static_cast<uint32_t>(
                        __shfl_xor(static_cast<int>(g32[j]), CHUNKS / 2, kQkrShuffleWidth));
                    sp32[j] = static_cast<uint32_t>(
                        __shfl_xor(static_cast<int>(s32[j]), CHUNKS / 2, kQkrShuffleWidth));
                }
                // dx[i] = g[i] cos[i] + g[i + D/2] sin[i + D/2] (i < D/2);
                // dx[i] = g[i] cos[i] - g[i - D/2] sin[i - D/2] (i >= D/2).
                const bool lower = local_n < D / 2;
#pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float gp = to_float<DType>(g_p[i]);
                    dn[i] =
                        __builtin_fmaf(lower ? gp : -gp, to_float<DType>(s_p[i]),
                                       to_float<DType>(staged[i]) * to_float<DType>(c_staged[i]));
                }
            } else {
#pragma unroll
                for (int i = 0; i < VEC; i += 2) {
                    const float g_lo = to_float<DType>(staged[i]);
                    const float g_hi = to_float<DType>(staged[i + 1]);
                    const float c_lo = to_float<DType>(c_staged[i]);
                    const float c_hi = to_float<DType>(c_staged[i + 1]);
                    const float s_lo = to_float<DType>(s_staged[i]);
                    const float s_hi = to_float<DType>(s_staged[i + 1]);
                    dn[i]            = __builtin_fmaf(g_hi, s_hi, g_lo * c_lo);
                    dn[i + 1]        = __builtin_fmaf(-g_lo, s_lo, g_hi * c_hi);
                }
            }
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                uh[i]     = to_float<DType>(x_staged[i]) * rstd;
                wv[i]     = to_float<DType>(w_staged[i]);
                acc       = __builtin_fmaf(dn[i] * wv[i], uh[i], acc);
                dw_acc[i] = __builtin_fmaf(dn[i], uh[i], dw_acc[i]);
            }
#pragma unroll
            for (int h = 1; h < CHUNKS; h <<= 1)
                acc += __shfl_xor(acc, h, kQkrShuffleWidth);
            const float m_row = acc * kInvD;
#pragma unroll
            for (int i = 0; i < VEC; ++i)
                staged[i] = from_float<DType>(rstd * __builtin_fmaf(-uh[i], m_row, dn[i] * wv[i]));
        }
        *reinterpret_cast<uint4 *>(&s_tile[local_m][local_n]) =
            *reinterpret_cast<const uint4 *>(staged);
    }
    __syncthreads();

    // The dw partials: thread t held chunk t % C of row group t / C; one thread per column sums
    // the groups in order and writes partials[tile row, head, column].
    if (normed) {
        const int chunk = threadIdx.x % CHUNKS;
        const int group = threadIdx.x / CHUNKS;
#pragma unroll
        for (int i = 0; i < VEC; ++i)
            s_dw[(chunk * GROUPS + group) * VEC + i] = dw_acc[i];
    }
    __syncthreads();
    if (normed && threadIdx.x < D) {
        const int chunk = threadIdx.x / VEC;
        const int j     = threadIdx.x % VEC;
        float     acc   = 0.0f;
#pragma unroll
        for (int gr = 0; gr < GROUPS; ++gr)
            acc += s_dw[(chunk * GROUPS + gr) * VEC + j];
        float *__restrict__ dst = slot == 0 ? args.dw_q : args.dw_k;
        dst[(static_cast<int64_t>(blockIdx.y) * args.num_heads + head) * D + threadIdx.x] = acc;
    }
}

// ROW_FP4 / COL_FP4: that direction is MXFP4 (its target an Fp4Tilescale* layout).
template <typename DType, bool DO_ROW, bool DO_COL, int TILE_N,
          MXFP6Prologue PROLOGUE = MXFP6Prologue::Identity, bool DO_COL_SUM = false,
          bool ROW_FP4 = false, bool COL_FP4 = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK) void quantize_mxfp6_kernel(
    const DType *__restrict__ input, const DType *__restrict__ aux, const DType *__restrict__ bias,
    uint8_t *__restrict__ row_packed, uint8_t *__restrict__ row_scale,
    uint8_t *__restrict__ col_packed, uint8_t *__restrict__ col_scale, float *__restrict__ col_sum,
    const int32_t M, const int32_t N, const int32_t ld_in, const int32_t ld_aux,
    const PackTarget row_target, const PackTarget col_target,
    const prologue_args_t<DType, PROLOGUE> pargs) {
    static_assert(TILE_N == 64 || TILE_N == 128, "the direct-to-LDS staging assumes these widths");
    static_assert(TILE_M == MXFP6_COL_SUM_TILE_M, "the column-sum buffer has one row per M tile");
    static_assert(TILE_N <= THREADS_PER_BLOCK, "the column sum takes one column per thread");
#if defined(__gfx950__)
    constexpr bool                  kAux = PROLOGUE == MXFP6Prologue::BiasGeluBackward;
    __shared__ alignas(16) uint16_t s_tile[TILE_M][TILE_N];
    // The incoming gradient, for the backward prologue only; one row elsewhere.
    __shared__ alignas(16) uint16_t s_aux[kAux ? TILE_M : 1][TILE_N];

    constexpr bool kQkrHalf = PROLOGUE == MXFP6Prologue::QkNormRopeHalfBackward;
    constexpr bool kQkr     = PROLOGUE == MXFP6Prologue::QkNormRopeBackward || kQkrHalf;
    constexpr bool kGate =
        PROLOGUE == MXFP6Prologue::GateMul || PROLOGUE == MXFP6Prologue::GateMulRows;
    // The QK-norm prologues' tile width is head_dim (TILE_N); their dw partials, one float
    // elsewhere.
    __shared__ float s_dw[kQkr ? kQkrChunksPerRow<TILE_N> * kQkrDwGroups<TILE_N> * kStageVec : 1];

    const int32_t tile_m = blockIdx.y * TILE_M;
    const int32_t tile_n = blockIdx.x * TILE_N;
    if constexpr (kQkr) {
        // Stages d(mixed_qkv) (rows past M as zero; N has no padded tile) and writes dw. It reads
        // its rows with stride N: launch() requires the default placement for this prologue.
        stage_qk_norm_rope_backward<DType, TILE_N, kQkrHalf>(s_tile, s_dw, input, pargs, tile_m, M,
                                                             N);
    } else if (tile_m + TILE_M <= M && tile_n + TILE_N <= N) {
        issue_full_tile<DType, TILE_N>(s_tile, input, tile_m, tile_n, N, ld_in);
        if constexpr (kAux)
            issue_full_tile<DType, TILE_N>(s_aux, aux, tile_m, tile_n, N, ld_aux);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if constexpr (kGate) {
            __syncthreads();
            apply_gate_mul_tile<DType, TILE_N>(s_tile, pargs, tile_m, tile_n, N);
        } else if constexpr (PROLOGUE != MXFP6Prologue::Identity && !kQkr) {
            __syncthreads();
            apply_prologue_tile<DType, PROLOGUE, TILE_N>(
                s_tile, s_aux, reinterpret_cast<const uint16_t *>(bias), tile_n, N);
        }
    } else if constexpr (kGate) {
        stage_partial_gate_mul_tile<DType, TILE_N>(s_tile, input, pargs, tile_m, tile_n, M, N);
    } else if constexpr (!kQkr) {
        stage_partial_tile<DType, TILE_N, PROLOGUE>(s_tile, input, aux, bias, tile_m, tile_n, M, N,
                                                    ld_in, ld_aux);
    }
    __syncthreads();

    // Per-column sums of the staged (post-prologue, pre-Hadamard) tile: the partials of a bias
    // gradient whose source tensor the fusion keeps out of HBM. Rows past M staged as zero.
    if constexpr (DO_COL_SUM) {
        if (threadIdx.x < TILE_N && tile_n + static_cast<int32_t>(threadIdx.x) < N) {
            float acc = 0.0f;
            for (int i = 0; i < TILE_M; ++i)
                acc += to_float<DType>(s_tile[i][threadIdx.x]);
            col_sum[static_cast<int64_t>(blockIdx.y) * N + tile_n + threadIdx.x] = acc;
        }
    }

    // Every thread emits at most one group per direction. The groups the plain path cannot
    // clear are flagged into a wave-wide mask -- a scalar, so nothing extra stays live in VGPRs
    // through the emits -- and re-emitted at the end.
    static_assert(TILE_M * (TILE_N / kGroupSize) <= THREADS_PER_BLOCK, "one group per thread");
    const int wave_base  = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) & ~63);
    uint64_t  redo_lanes = 0;

    // When both directions' groups fit in one pass of the block (TILE_N = 64: 128 + 128), the
    // column groups go to the threads the row groups leave idle. Starting both at the thread
    // index gave threads 0..127 a group of each and left two of the four waves idle through
    // the emits. A group's bytes depend on its position, not on the thread that emits it.
    constexpr int kSlotRows = DO_ROW ? kRowGroups<TILE_N> : 0;
    constexpr int kSlotCols = DO_COL ? kColGroups<TILE_N> : 0;
    constexpr int kColSlot0 = DO_ROW && DO_COL && kSlotRows + kSlotCols <= THREADS_PER_BLOCK
                                  ? kSlotRows
                                  : 0; // thread index of column group 0
    static_assert(kColSlot0 + kSlotCols <= THREADS_PER_BLOCK, "one group per thread");

    // Row direction: contract along N. Each staged row holds TILE_N / 32 groups.
    if constexpr (DO_ROW) {
        const int gi   = threadIdx.x;
        bool      redo = false;
        if (gi < kRowGroups<TILE_N>)
            redo = emit_row_group<DType, TILE_N, false, ROW_FP4>(s_tile, gi, tile_m, tile_n,
                                                                 row_target, row_packed, row_scale);
        redo_lanes |= __builtin_amdgcn_ballot_w64(redo);
    }

    // Column direction: contract along M, i.e. pack the rows of x.T. Same emit, different
    // gather -- this is the transpose that is never materialised.
    if constexpr (DO_COL) {
        const int gi   = static_cast<int>(threadIdx.x) - kColSlot0;
        bool      redo = false;
        if (gi >= 0 && gi < kColGroups<TILE_N>)
            redo = emit_col_group<DType, TILE_N, false, COL_FP4>(s_tile, gi, tile_m, tile_n,
                                                                 col_target, col_packed, col_scale);
        redo_lanes |= __builtin_amdgcn_ballot_w64(redo);
    }

    // The redo pass, wave-uniform and in practice never taken: every group of the wave is
    // re-emitted by mxfp6_emit_group_checked (for the groups that were not flagged it rewrites
    // the same bytes). The thread index is rebuilt from the wave's base and the lane, so that the
    // emits above did not have to keep it live; the memory clobber makes the groups be re-read
    // from LDS rather than kept in registers from the first pass. Same thread-to-group map as
    // above, so every flagged group is re-emitted by the thread that flagged it.
    if (__builtin_expect(redo_lanes != 0, 0)) {
        const int gi =
            wave_base +
            static_cast<int>(__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)));
        asm volatile("" ::: "memory");
        if constexpr (DO_ROW && !ROW_FP4) {
            if (gi < kRowGroups<TILE_N>)
                emit_row_group<DType, TILE_N, true>(s_tile, gi, tile_m, tile_n, row_target,
                                                    row_packed, row_scale);
        }
        if constexpr (DO_COL && !COL_FP4) {
            const int col_gi = gi - kColSlot0;
            if (col_gi >= 0 && col_gi < kColGroups<TILE_N>)
                emit_col_group<DType, TILE_N, true>(s_tile, col_gi, tile_m, tile_n, col_target,
                                                    col_packed, col_scale);
        }
    }
#endif // __gfx950__: other device passes of a multi-arch build get an empty body
}

constexpr int ceil_div(const int x, const int m) {
    return (x + m - 1) / m;
}

struct LaunchGeometry {
    int  row_nk_pad;
    int  col_nk_pad;
    dim3 grid;
};

// The grid covers the operand padded to whole 256-row tiles on both axes: M is the row count of
// the row-direction blob and the K extent of the column-direction one, and vice versa for N.
// Rounding a K extent up to 256 rather than to its own 128 can put one K tile past the blob's
// data region; it lands in the guard tiles, which exist for exactly this and are never read.
template <int TILE_N> LaunchGeometry geometry_for(const int M, const int N) {
    const int m_padded = ceil_div(M, kTileRows) * kTileRows;
    const int n_padded = ceil_div(N, kTileRows) * kTileRows;
    return {ceil_div(N, kKTile) + MXFP6_GUARD_K_TILES, ceil_div(M, kKTile) + MXFP6_GUARD_K_TILES,
            dim3(ceil_div(n_padded, TILE_N), ceil_div(m_padded, TILE_M))};
}

// Where a direction of an [rows, k] operand goes (rows: the packed operand's rows, k: its
// contraction extent). The tilescale layout needs no guard tiles but k a multiple of 256, so the
// grid -- which rounds k up to 256 -- writes exactly its data.
// Role B's scale interleave in an FP4 direction (tilescale.py: ts_b_ilv): 4 when K spans an even
// number, at least 4, of 256-blocks -- what the K-folding A4W4 kernels (FlyDSL's with prepacked
// scales, the tilescale code object) read -- else 0.
int ts_b_ilv(const int k) {
    const int kb = ceil_div(k, kTileRows);
    return kb >= 4 && kb % 2 == 0 ? 4 : 0;
}

PackTarget pack_target(const MXFP6PackLayout layout, const int rows, const int k,
                       const int nk_pad) {
    if (layout == MXFP6PackLayout::Aiter)
        return {nk_pad, 0, 0, 0, 0, 0, 0, 0};
    PRIMUS_TURBO_CHECK(
        k % kTileRows == 0,
        "MXFP6 pack: the tilescale layout needs the contraction extent a multiple of ", kTileRows,
        ", got ", k);
    const bool fp4 =
        layout == MXFP6PackLayout::Fp4TilescaleA || layout == MXFP6PackLayout::Fp4TilescaleB;
    const bool is_b =
        layout == MXFP6PackLayout::TilescaleB || layout == MXFP6PackLayout::Fp4TilescaleB;
    return {nk_pad,
            k,
            ceil_div(rows, kTileRows) * kTileRows,
            is_b ? 1 : 0,
            fp4 && is_b ? ts_b_ilv(k) : 0,
            fp4 ? 1 : 0,
            0,
            0};
}

// The prologues whose stagers read their input rows with stride N (they take no ld_in) and
// whose operand is a whole matrix: they need the default MXFP6Placement.
constexpr bool prologue_needs_default_placement(const MXFP6Prologue prologue) {
    return prologue == MXFP6Prologue::QkNormRopeBackward ||
           prologue == MXFP6Prologue::QkNormRopeHalfBackward ||
           prologue == MXFP6Prologue::GateMul || prologue == MXFP6Prologue::GateMulRows;
}

template <typename DType, bool DO_ROW, bool DO_COL, int TILE_N,
          MXFP6Prologue PROLOGUE = MXFP6Prologue::Identity, bool DO_COL_SUM = false>
void launch(const DType *input, const DType *aux, const DType *bias, uint8_t *row_packed,
            uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale, float *col_sum,
            const int M, const int N, hipStream_t stream, const MXFP6PackLayout row_layout,
            const MXFP6PackLayout col_layout, const MXFP6Placement &placement,
            uint8_t *row_c1 = nullptr, const prologue_args_t<DType, PROLOGUE> pargs = {}) {
    const auto    g      = geometry_for<TILE_N>(M, N);
    const int32_t ld_in  = placement.ld_input != 0 ? static_cast<int32_t>(placement.ld_input) : N;
    const int32_t ld_aux = placement.ld_aux != 0 ? static_cast<int32_t>(placement.ld_aux) : N;
    const bool    joined = placement.k_total != 0;
    // The contraction extent of the row blob, and the rows of the column blob: this pack's N, or
    // the joined operand's.
    const int32_t k_joint = joined ? placement.k_total : N;
    PRIMUS_TURBO_CHECK(ld_in >= N && ld_in % 8 == 0 && ld_aux >= N && ld_aux % 8 == 0 &&
                           ld_in < (1 << 24) && ld_aux < (1 << 24),
                       "MXFP6 pack: the input row stride must be at least N, a multiple of 8 "
                       "elements and below 2^24");
    PRIMUS_TURBO_CHECK(
        !joined || (row_layout != MXFP6PackLayout::Aiter && col_layout != MXFP6PackLayout::Aiter &&
                    placement.k_off % kTileRows == 0 && N % kTileRows == 0 &&
                    placement.k_total % kTileRows == 0 && placement.k_off + N <= placement.k_total),
        "MXFP6 pack: a leg of a joined operand needs tilescale layouts and its "
        "offset, its width and the joined width multiples of ",
        kTileRows, " (offset ", placement.k_off, ", width ", N, ", joined ", placement.k_total,
        ")");
    // The prologues below stage their rows with stride N (their stagers take no ld_in) and pack a
    // whole operand: a strided input or a leg of a joined operand would be read wrongly.
    if constexpr (prologue_needs_default_placement(PROLOGUE)) {
        PRIMUS_TURBO_CHECK(ld_in == N && ld_aux == N && !joined,
                           "MXFP6 pack: the QK-norm + RoPE and gate-mul prologues need the default "
                           "placement (rows of stride N, not a leg of a joined operand)");
    }
    PackTarget row_target = pack_target(row_layout, M, k_joint, g.row_nk_pad); // contracts N
    PackTarget col_target = pack_target(col_layout, k_joint, M, g.col_nk_pad); // contracts M
    row_target.c1         = row_c1;
    if (joined) {
        row_target.grp_off = placement.k_off / kGroupSize;
        col_target.row_off = placement.k_off;
    }
    // Each direction's format is a template parameter: the MXFP4 emit's register use must not
    // weigh on the kernels that do not run it. A direction that is not packed takes the MXFP6 one.
    const auto run = [&](auto row_fp4, auto col_fp4) {
        quantize_mxfp6_kernel<DType, DO_ROW, DO_COL, TILE_N, PROLOGUE, DO_COL_SUM,
                              decltype(row_fp4)::value, decltype(col_fp4)::value>
            <<<g.grid, THREADS_PER_BLOCK, 0, stream>>>(input, aux, bias, row_packed, row_scale,
                                                       col_packed, col_scale, col_sum, M, N, ld_in,
                                                       ld_aux, row_target, col_target, pargs);
    };
    const bool row_fp4 = DO_ROW && row_target.fp4;
    const bool col_fp4 = DO_COL && col_target.fp4;
    if constexpr (DO_ROW && DO_COL) {
        if (row_fp4 && col_fp4)
            run(std::true_type{}, std::true_type{});
        else if (row_fp4)
            run(std::true_type{}, std::false_type{});
        else if (col_fp4)
            run(std::false_type{}, std::true_type{});
        else
            run(std::false_type{}, std::false_type{});
    } else if constexpr (DO_ROW) {
        if (row_fp4)
            run(std::true_type{}, std::false_type{});
        else
            run(std::false_type{}, std::false_type{});
    } else {
        if (col_fp4)
            run(std::false_type{}, std::true_type{});
        else
            run(std::false_type{}, std::false_type{});
    }
}

// The column sum is a template parameter rather than a null check, so a caller who does not
// want it pays nothing for it.
template <typename DType, int TILE_N, MXFP6Prologue PROLOGUE>
void launch_fused(const DType *input, const DType *aux, const DType *bias, uint8_t *row_packed,
                  uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale, float *col_sum,
                  const int M, const int N, hipStream_t stream, const MXFP6PackLayout row_layout,
                  const MXFP6PackLayout col_layout, const MXFP6Placement &placement,
                  const prologue_args_t<DType, PROLOGUE> pargs = {}) {
    if (col_sum != nullptr)
        launch<DType, true, true, TILE_N, PROLOGUE, true>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream,
            row_layout, col_layout, placement, nullptr, pargs);
    else
        launch<DType, true, true, TILE_N, PROLOGUE, false>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, nullptr, M, N, stream,
            row_layout, col_layout, placement, nullptr, pargs);
}

void check_dims(const int M, const int N) {
    PRIMUS_TURBO_CHECK(M > 0 && N > 0 && M % kGroupSize == 0 && N % kGroupSize == 0,
                       "MXFP6 pack needs both dimensions positive multiples of 32");
    PRIMUS_TURBO_CHECK(N < (1 << 24) && M < (1 << 24), "MXFP6 pack supports dimensions below 2^24");
}

} // namespace

template <typename DType>
void quantize_mxfp6_impl(const DType *input, uint8_t *row_packed, uint8_t *row_scale,
                         uint8_t *col_packed, uint8_t *col_scale, const int M, const int N,
                         const MXFP6Direction direction, hipStream_t stream,
                         const MXFP6PackLayout row_layout, const MXFP6PackLayout col_layout,
                         const MXFP6Placement &placement) {
    check_dims(M, N);
    // Tile widths as measured fastest: 128 in every direction. A block then reads 256 contiguous
    // bytes of each staged row and every thread emits one group per direction; at 64 a single
    // direction read 128-byte row segments and its loads were DRAM-page bound (4-10% slower once
    // the operand outgrows the 256 MiB MALL, 3-14% at any size under an all-gather).
    switch (direction) {
    case MXFP6Direction::Row:
        launch<DType, true, false, 128>(input, nullptr, nullptr, row_packed, row_scale, col_packed,
                                        col_scale, nullptr, M, N, stream, row_layout, col_layout,
                                        placement);
        break;
    case MXFP6Direction::Col:
        launch<DType, false, true, 128>(input, nullptr, nullptr, row_packed, row_scale, col_packed,
                                        col_scale, nullptr, M, N, stream, row_layout, col_layout,
                                        placement);
        break;
    case MXFP6Direction::Dual:
        launch<DType, true, true, 128>(input, nullptr, nullptr, row_packed, row_scale, col_packed,
                                       col_scale, nullptr, M, N, stream, row_layout, col_layout,
                                       placement);
        break;
    }
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <typename DType>
void quantize_mxfp6_planes_impl(const DType *input, uint8_t *row_c0, uint8_t *row_c1,
                                uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale,
                                const int M, const int N, hipStream_t stream,
                                const MXFP6PackLayout row_layout,
                                const MXFP6PackLayout col_layout) {
    check_dims(M, N);
    PRIMUS_TURBO_CHECK(
        row_layout == MXFP6PackLayout::TilescaleB && row_c1 != nullptr,
        "MXFP6 plane pack: the row layout is the MXFP6 role-B one and needs a C1 plane");
    // The tile widths of the dual packer (see quantize_mxfp6_impl).
    launch<DType, true, true, 128>(input, nullptr, nullptr, row_c0, row_scale, col_packed,
                                   col_scale, nullptr, M, N, stream, row_layout, col_layout,
                                   MXFP6Placement{}, row_c1);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <typename DType>
void quantize_mxfp6_fused_impl(const DType *input, const DType *aux, const DType *bias,
                               uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                               uint8_t *col_scale, float *col_sum, const int M, const int N,
                               const MXFP6Prologue prologue, hipStream_t stream,
                               const MXFP6PackLayout row_layout, const MXFP6PackLayout col_layout,
                               const MXFP6Placement &placement) {
    check_dims(M, N);
    PRIMUS_TURBO_CHECK((prologue == MXFP6Prologue::BiasGeluBackward) == (aux != nullptr),
                       "MXFP6 fused pack: aux is required by the backward prologue only");
    // Tile widths as measured fastest. The backward prologue stages a second tile, so it runs
    // at the narrower width to keep LDS per block unchanged.
    switch (prologue) {
    case MXFP6Prologue::Identity:
        launch_fused<DType, 128, MXFP6Prologue::Identity>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream,
            row_layout, col_layout, placement);
        break;
    case MXFP6Prologue::BiasGelu:
        launch_fused<DType, 128, MXFP6Prologue::BiasGelu>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream,
            row_layout, col_layout, placement);
        break;
    case MXFP6Prologue::BiasGeluBackward:
        launch_fused<DType, 64, MXFP6Prologue::BiasGeluBackward>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream,
            row_layout, col_layout, placement);
        break;
    default:
        // QkNormRopeBackward and GateMul included: their operands are not (aux, bias), see
        // quantize_mxfp6_qk_norm_rope_bwd_impl / quantize_mxfp6_gate_mul_impl.
        PRIMUS_TURBO_CHECK(false, "MXFP6 fused pack: unknown prologue");
    }
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <typename DType>
void quantize_mxfp6_qk_norm_rope_bwd_impl(
    const DType *input, const MXFP6QkNormRopeArgs<DType> &args, uint8_t *row_packed,
    uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale, float *col_sum, const int M,
    const int N, hipStream_t stream, const MXFP6PackLayout row_layout,
    const MXFP6PackLayout col_layout, const bool rotary_interleaved) {
    check_dims(M, N);
    // The norm's reduction runs over head_dim inside one block, so the tile width is head_dim.
    PRIMUS_TURBO_CHECK(args.head_dim == 128 || args.head_dim == 64,
                       "MXFP6 QK-norm + RoPE pack: head_dim must be 128 or 64, got ",
                       args.head_dim);
    PRIMUS_TURBO_CHECK(N == args.num_heads * 3 * args.head_dim,
                       "MXFP6 QK-norm + RoPE pack: N must be num_heads * 3 * head_dim");
    // blockIdx.x names (head, slot) only if the grid has no padded column tile: N a multiple of
    // 256 (head_dim 128: an even head count; head_dim 64: a multiple of 4 heads).
    const int tiles =
        args.head_dim == 128 ? geometry_for<128>(M, N).grid.x : geometry_for<64>(M, N).grid.x;
    PRIMUS_TURBO_CHECK(tiles == args.num_heads * 3,
                       "MXFP6 QK-norm + RoPE pack: num_heads * 3 * head_dim must be a multiple of "
                       "256 (head_dim 128: an even head count; 64: a multiple of 4 heads)");
    const auto run = [&](auto d, auto prologue) {
        launch_fused<DType, decltype(d)::value, decltype(prologue)::value>(
            input, nullptr, nullptr, row_packed, row_scale, col_packed, col_scale, col_sum, M, N,
            stream, row_layout, col_layout, MXFP6Placement{}, args);
    };
    using Interleaved = std::integral_constant<MXFP6Prologue, MXFP6Prologue::QkNormRopeBackward>;
    using Half = std::integral_constant<MXFP6Prologue, MXFP6Prologue::QkNormRopeHalfBackward>;
    if (args.head_dim == 128) {
        if (rotary_interleaved)
            run(std::integral_constant<int, 128>{}, Interleaved{});
        else
            run(std::integral_constant<int, 128>{}, Half{});
    } else {
        if (rotary_interleaved)
            run(std::integral_constant<int, 64>{}, Interleaved{});
        else
            run(std::integral_constant<int, 64>{}, Half{});
    }
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <typename DType>
void quantize_mxfp6_gate_mul_impl(const DType *input, const MXFP6GateMulArgs<DType> &args,
                                  uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                                  uint8_t *col_scale, float *col_sum, const int M, const int N,
                                  hipStream_t stream, const MXFP6PackLayout row_layout,
                                  const MXFP6PackLayout col_layout) {
    check_dims(M, N);
    const int batch = args.batch_mask + 1;
    PRIMUS_TURBO_CHECK(batch > 0 && (batch & args.batch_mask) == 0,
                       "MXFP6 gate pack: the gate's row count must be a power of two, got ", batch);
    launch_fused<DType, 128, MXFP6Prologue::GateMul>(
        input, nullptr, nullptr, row_packed, row_scale, col_packed, col_scale, col_sum, M, N,
        stream, row_layout, col_layout, MXFP6Placement{}, args);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <typename DType>
void quantize_mxfp6_gate_mul_impl(const DType *input, const MXFP6GateRowsArgs<DType> &args,
                                  uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                                  uint8_t *col_scale, float *col_sum, const int M, const int N,
                                  hipStream_t stream, const MXFP6PackLayout row_layout,
                                  const MXFP6PackLayout col_layout) {
    check_dims(M, N);
    PRIMUS_TURBO_CHECK(args.divisor > 0,
                       "MXFP6 gate pack: the gate's row divisor must be positive, got ",
                       args.divisor);
    launch_fused<DType, 128, MXFP6Prologue::GateMulRows>(
        input, nullptr, nullptr, row_packed, row_scale, col_packed, col_scale, col_sum, M, N,
        stream, row_layout, col_layout, MXFP6Placement{}, args);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template void quantize_mxfp6_gate_mul_impl<bfloat16>(const bfloat16 *,
                                                     const MXFP6GateMulArgs<bfloat16> &, uint8_t *,
                                                     uint8_t *, uint8_t *, uint8_t *, float *,
                                                     const int, const int, hipStream_t,
                                                     const MXFP6PackLayout, const MXFP6PackLayout);
template void quantize_mxfp6_gate_mul_impl<float16>(const float16 *,
                                                    const MXFP6GateMulArgs<float16> &, uint8_t *,
                                                    uint8_t *, uint8_t *, uint8_t *, float *,
                                                    const int, const int, hipStream_t,
                                                    const MXFP6PackLayout, const MXFP6PackLayout);

template void quantize_mxfp6_gate_mul_impl<bfloat16>(const bfloat16 *,
                                                     const MXFP6GateRowsArgs<bfloat16> &, uint8_t *,
                                                     uint8_t *, uint8_t *, uint8_t *, float *,
                                                     const int, const int, hipStream_t,
                                                     const MXFP6PackLayout, const MXFP6PackLayout);
template void quantize_mxfp6_gate_mul_impl<float16>(const float16 *,
                                                    const MXFP6GateRowsArgs<float16> &, uint8_t *,
                                                    uint8_t *, uint8_t *, uint8_t *, float *,
                                                    const int, const int, hipStream_t,
                                                    const MXFP6PackLayout, const MXFP6PackLayout);

template void quantize_mxfp6_qk_norm_rope_bwd_impl<bfloat16>(
    const bfloat16 *, const MXFP6QkNormRopeArgs<bfloat16> &, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, float *, const int, const int, hipStream_t, const MXFP6PackLayout,
    const MXFP6PackLayout, const bool);
template void quantize_mxfp6_qk_norm_rope_bwd_impl<float16>(
    const float16 *, const MXFP6QkNormRopeArgs<float16> &, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, float *, const int, const int, hipStream_t, const MXFP6PackLayout,
    const MXFP6PackLayout, const bool);

template void quantize_mxfp6_fused_impl<bfloat16>(const bfloat16 *, const bfloat16 *,
                                                  const bfloat16 *, uint8_t *, uint8_t *, uint8_t *,
                                                  uint8_t *, float *, const int, const int,
                                                  const MXFP6Prologue, hipStream_t,
                                                  const MXFP6PackLayout, const MXFP6PackLayout,
                                                  const MXFP6Placement &);
template void quantize_mxfp6_fused_impl<float16>(const float16 *, const float16 *, const float16 *,
                                                 uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                                 float *, const int, const int, const MXFP6Prologue,
                                                 hipStream_t, const MXFP6PackLayout,
                                                 const MXFP6PackLayout, const MXFP6Placement &);

template void quantize_mxfp6_planes_impl<bfloat16>(const bfloat16 *, uint8_t *, uint8_t *,
                                                   uint8_t *, uint8_t *, uint8_t *, const int,
                                                   const int, hipStream_t, const MXFP6PackLayout,
                                                   const MXFP6PackLayout);
template void quantize_mxfp6_planes_impl<float16>(const float16 *, uint8_t *, uint8_t *, uint8_t *,
                                                  uint8_t *, uint8_t *, const int, const int,
                                                  hipStream_t, const MXFP6PackLayout,
                                                  const MXFP6PackLayout);

template void quantize_mxfp6_impl<bfloat16>(const bfloat16 *, uint8_t *, uint8_t *, uint8_t *,
                                            uint8_t *, const int, const int, const MXFP6Direction,
                                            hipStream_t, const MXFP6PackLayout,
                                            const MXFP6PackLayout, const MXFP6Placement &);
template void quantize_mxfp6_impl<float16>(const float16 *, uint8_t *, uint8_t *, uint8_t *,
                                           uint8_t *, const int, const int, const MXFP6Direction,
                                           hipStream_t, const MXFP6PackLayout,
                                           const MXFP6PackLayout, const MXFP6Placement &);

} // namespace primus_turbo
