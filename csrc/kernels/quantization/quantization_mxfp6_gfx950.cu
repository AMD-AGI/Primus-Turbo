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

// Coalesced 8-wide read of one row segment, zero-filling past N.
__device__ __forceinline__ void stage_vector(uint16_t (&dst)[kStageVec],
                                             const uint16_t *__restrict__ src, const int32_t row,
                                             const int32_t col, const int32_t N) {
    const int64_t offset = static_cast<int64_t>(row) * N + col;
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

// Convert one rotated group with its scales and scatter it into the packed blob. `out_row` is
// the row of the packed operand and `group` the 32-block index along its contraction axis.
__device__ __forceinline__ void
mxfp6_store_group(const float (&values)[kGroupSize], const bool all_zero, const uint8_t scale_exp,
                  const uint8_t conversion_exp, const int64_t out_row, const int32_t group,
                  const int32_t nk_pad, uint8_t *__restrict__ packed,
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

    const int32_t tile_row  = static_cast<int32_t>(out_row / kTileRows);
    const int32_t rem       = static_cast<int32_t>(out_row % kTileRows);
    const int32_t row_block = rem / 16;
    const int32_t row16     = rem % 16;
    const int32_t step      = group / kGroupsPerKTile;
    const int32_t k_group   = group % kGroupsPerKTile;
    const int32_t block     = row_block * 64 + k_group * 16 + row16;
    const int64_t tile_base = (static_cast<int64_t>(tile_row) * nk_pad + step) * kPackedTileBytes;
    const int64_t c0_base   = tile_base + block * kC0BytesPerBlock;
    const int64_t c1_base   = tile_base + kC1PlaneOffset + block * kC1BytesPerBlock;
    *reinterpret_cast<uint4_t *>(packed + c0_base) = *reinterpret_cast<const uint4_t *>(&fp6);
    *reinterpret_cast<uint2_t *>(packed + c1_base) =
        *reinterpret_cast<const uint2_t *>(reinterpret_cast<const uint8_t *>(&fp6) + 16);

    const int32_t scale_upper = rem / 128;
    const int32_t scale_sub   = (rem % 128) / 16;
    const int64_t scale_address =
        (static_cast<int64_t>(tile_row) * nk_pad + step) * kScaleTileBytes + scale_upper * 512 +
        k_group * 128 + row16 * 8 + scale_sub;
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
                         const int32_t group, const int32_t nk_pad, uint8_t *__restrict__ packed,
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
    mxfp6_store_group(values, amax == 0.0f, scale_exp, conversion_exp, out_row, group, nk_pad,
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
__device__ __forceinline__ bool mxfp6_emit_group(const uint16_t *src, const int stride,
                                                 const int64_t out_row, const int32_t group,
                                                 const int32_t nk_pad, uint8_t *__restrict__ packed,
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
    mxfp6_store_group(values, amax == 0.0f, scale_exp, scale_exp, out_row, group, nk_pad, packed,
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
        stage_vector(staged, bias, 0, tile_n + local_n, N);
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
// any N the host accepts (N < 2^24). The caller waits for them.
template <typename DType, int TILE_N>
__device__ __forceinline__ void
issue_full_tile(uint16_t (*s_tile)[TILE_N], const DType *__restrict__ input, const int32_t tile_m,
                const int32_t tile_n, const int32_t N) {
    constexpr int kVecsPerRow = TILE_N / kStageVec;
    constexpr int kStageRows  = THREADS_PER_BLOCK / kVecsPerRow; // rows per block-wide load
    constexpr int kStages     = TILE_M / kStageRows;
    constexpr int kWaveRows   = 64 / kVecsPerRow; // rows per wave-wide load
    static_assert(TILE_M % kStageRows == 0);

    const DType    *base     = input + static_cast<int64_t>(tile_m) * N + tile_n;
    const uint32_t  bytes    = static_cast<uint32_t>((static_cast<int64_t>(TILE_M) * N - tile_n) *
                                                     static_cast<int64_t>(sizeof(DType)));
    const int32x4_t resource = make_buffer_resource(base, bytes);
    const int       wave     = threadIdx.x / 64;
    const int       local_m  = threadIdx.x / kVecsPerRow;
    const int       local_n  = (threadIdx.x % kVecsPerRow) * kStageVec;
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        const int byte_offset =
            ((stage * kStageRows + local_m) * N + local_n) * static_cast<int>(sizeof(DType));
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
                   const int32_t tile_m, const int32_t tile_n, const int32_t M, const int32_t N) {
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
            stage_vector(staged, input_u16, global_m, global_n, N);
            if constexpr (PROLOGUE != MXFP6Prologue::Identity) {
                uint16_t aux_staged[kStageVec]  = {};
                uint16_t bias_staged[kStageVec] = {};
                if constexpr (PROLOGUE == MXFP6Prologue::BiasGeluBackward)
                    stage_vector(aux_staged, reinterpret_cast<const uint16_t *>(aux), global_m,
                                 global_n, N);
                if (bias != nullptr) {
                    stage_vector(bias_staged, reinterpret_cast<const uint16_t *>(bias), 0, global_n,
                                 N);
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

// Group gi of a staged tile in either direction. Row groups contract along N, TILE_N / 32 of
// them per staged row; column groups contract along M, i.e. they are the rows of x.T. CHECKED
// selects mxfp6_emit_group_checked (returns false) over mxfp6_emit_group.
template <int TILE_N> constexpr int kRowGroups = TILE_M * (TILE_N / kGroupSize);
template <int TILE_N> constexpr int kColGroups = TILE_N * (TILE_M / kGroupSize);

template <typename DType, int TILE_N, bool CHECKED>
__device__ __forceinline__ bool emit_row_group(const uint16_t (*s_tile)[TILE_N], const int gi,
                                               const int32_t tile_m, const int32_t tile_n,
                                               const int32_t nk_pad, uint8_t *__restrict__ packed,
                                               uint8_t *__restrict__ packed_scale) {
    constexpr int kBlocksPerRow = TILE_N / kGroupSize;
    const int     local_m       = gi / kBlocksPerRow;
    const int     k_block       = gi % kBlocksPerRow;
    const auto   *src           = &s_tile[local_m][k_block * kGroupSize];
    const int64_t out_row       = tile_m + local_m;
    const int32_t group         = tile_n / kGroupSize + k_block;
    if constexpr (CHECKED) {
        mxfp6_emit_group_checked<DType>(src, 1, out_row, group, nk_pad, packed, packed_scale);
        return false;
    } else {
        return mxfp6_emit_group<DType>(src, 1, out_row, group, nk_pad, packed, packed_scale);
    }
}

template <typename DType, int TILE_N, bool CHECKED>
__device__ __forceinline__ bool emit_col_group(const uint16_t (*s_tile)[TILE_N], const int gi,
                                               const int32_t tile_m, const int32_t tile_n,
                                               const int32_t nk_pad, uint8_t *__restrict__ packed,
                                               uint8_t *__restrict__ packed_scale) {
    constexpr int kBlocksPerCol = TILE_M / kGroupSize;
    const int     local_n       = gi / kBlocksPerCol;
    const int     k_block       = gi % kBlocksPerCol;
    const auto   *src           = &s_tile[k_block * kGroupSize][local_n];
    const int64_t out_row       = tile_n + local_n;
    const int32_t group         = tile_m / kGroupSize + k_block;
    if constexpr (CHECKED) {
        mxfp6_emit_group_checked<DType>(src, TILE_N, out_row, group, nk_pad, packed, packed_scale);
        return false;
    } else {
        return mxfp6_emit_group<DType>(src, TILE_N, out_row, group, nk_pad, packed, packed_scale);
    }
}

template <typename DType, bool DO_ROW, bool DO_COL, int TILE_N,
          MXFP6Prologue PROLOGUE = MXFP6Prologue::Identity, bool DO_COL_SUM = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK) void quantize_mxfp6_kernel(
    const DType *__restrict__ input, const DType *__restrict__ aux, const DType *__restrict__ bias,
    uint8_t *__restrict__ row_packed, uint8_t *__restrict__ row_scale,
    uint8_t *__restrict__ col_packed, uint8_t *__restrict__ col_scale, float *__restrict__ col_sum,
    const int32_t M, const int32_t N, const int32_t row_nk_pad, const int32_t col_nk_pad) {
    static_assert(TILE_N == 64 || TILE_N == 128, "the direct-to-LDS staging assumes these widths");
    static_assert(TILE_M == MXFP6_COL_SUM_TILE_M, "the column-sum buffer has one row per M tile");
    static_assert(TILE_N <= THREADS_PER_BLOCK, "the column sum takes one column per thread");
#if defined(__gfx950__)
    constexpr bool                  kAux = PROLOGUE == MXFP6Prologue::BiasGeluBackward;
    __shared__ alignas(16) uint16_t s_tile[TILE_M][TILE_N];
    // The incoming gradient, for the backward prologue only; one row elsewhere.
    __shared__ alignas(16) uint16_t s_aux[kAux ? TILE_M : 1][TILE_N];

    const int32_t tile_m = blockIdx.y * TILE_M;
    const int32_t tile_n = blockIdx.x * TILE_N;
    if (tile_m + TILE_M <= M && tile_n + TILE_N <= N) {
        issue_full_tile<DType, TILE_N>(s_tile, input, tile_m, tile_n, N);
        if constexpr (kAux)
            issue_full_tile<DType, TILE_N>(s_aux, aux, tile_m, tile_n, N);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if constexpr (PROLOGUE != MXFP6Prologue::Identity) {
            __syncthreads();
            apply_prologue_tile<DType, PROLOGUE, TILE_N>(
                s_tile, s_aux, reinterpret_cast<const uint16_t *>(bias), tile_n, N);
        }
    } else {
        stage_partial_tile<DType, TILE_N, PROLOGUE>(s_tile, input, aux, bias, tile_m, tile_n, M, N);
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
            redo = emit_row_group<DType, TILE_N, false>(s_tile, gi, tile_m, tile_n, row_nk_pad,
                                                        row_packed, row_scale);
        redo_lanes |= __builtin_amdgcn_ballot_w64(redo);
    }

    // Column direction: contract along M, i.e. pack the rows of x.T. Same emit, different
    // gather -- this is the transpose that is never materialised.
    if constexpr (DO_COL) {
        const int gi   = static_cast<int>(threadIdx.x) - kColSlot0;
        bool      redo = false;
        if (gi >= 0 && gi < kColGroups<TILE_N>)
            redo = emit_col_group<DType, TILE_N, false>(s_tile, gi, tile_m, tile_n, col_nk_pad,
                                                        col_packed, col_scale);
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
        if constexpr (DO_ROW) {
            if (gi < kRowGroups<TILE_N>)
                emit_row_group<DType, TILE_N, true>(s_tile, gi, tile_m, tile_n, row_nk_pad,
                                                    row_packed, row_scale);
        }
        if constexpr (DO_COL) {
            const int col_gi = gi - kColSlot0;
            if (col_gi >= 0 && col_gi < kColGroups<TILE_N>)
                emit_col_group<DType, TILE_N, true>(s_tile, col_gi, tile_m, tile_n, col_nk_pad,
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

template <typename DType, bool DO_ROW, bool DO_COL, int TILE_N,
          MXFP6Prologue PROLOGUE = MXFP6Prologue::Identity, bool DO_COL_SUM = false>
void launch(const DType *input, const DType *aux, const DType *bias, uint8_t *row_packed,
            uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale, float *col_sum,
            const int M, const int N, hipStream_t stream) {
    const auto g = geometry_for<TILE_N>(M, N);
    quantize_mxfp6_kernel<DType, DO_ROW, DO_COL, TILE_N, PROLOGUE, DO_COL_SUM>
        <<<g.grid, THREADS_PER_BLOCK, 0, stream>>>(input, aux, bias, row_packed, row_scale,
                                                   col_packed, col_scale, col_sum, M, N,
                                                   g.row_nk_pad, g.col_nk_pad);
}

// The column sum is a template parameter rather than a null check, so a caller who does not
// want it pays nothing for it.
template <typename DType, int TILE_N, MXFP6Prologue PROLOGUE>
void launch_fused(const DType *input, const DType *aux, const DType *bias, uint8_t *row_packed,
                  uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale, float *col_sum,
                  const int M, const int N, hipStream_t stream) {
    if (col_sum != nullptr)
        launch<DType, true, true, TILE_N, PROLOGUE, true>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream);
    else
        launch<DType, true, true, TILE_N, PROLOGUE, false>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, nullptr, M, N, stream);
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
                         const MXFP6Direction direction, hipStream_t stream) {
    check_dims(M, N);
    // Tile widths as measured fastest: 128 in every direction. A block then reads 256 contiguous
    // bytes of each staged row and every thread emits one group per direction; at 64 a single
    // direction read 128-byte row segments and its loads were DRAM-page bound (4-10% slower once
    // the operand outgrows the 256 MiB MALL, 3-14% at any size under an all-gather).
    switch (direction) {
    case MXFP6Direction::Row:
        launch<DType, true, false, 128>(input, nullptr, nullptr, row_packed, row_scale, col_packed,
                                        col_scale, nullptr, M, N, stream);
        break;
    case MXFP6Direction::Col:
        launch<DType, false, true, 128>(input, nullptr, nullptr, row_packed, row_scale, col_packed,
                                        col_scale, nullptr, M, N, stream);
        break;
    case MXFP6Direction::Dual:
        launch<DType, true, true, 128>(input, nullptr, nullptr, row_packed, row_scale, col_packed,
                                       col_scale, nullptr, M, N, stream);
        break;
    }
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template <typename DType>
void quantize_mxfp6_fused_impl(const DType *input, const DType *aux, const DType *bias,
                               uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                               uint8_t *col_scale, float *col_sum, const int M, const int N,
                               const MXFP6Prologue prologue, hipStream_t stream) {
    check_dims(M, N);
    PRIMUS_TURBO_CHECK((prologue == MXFP6Prologue::BiasGeluBackward) == (aux != nullptr),
                       "MXFP6 fused pack: aux is required by the backward prologue only");
    // Tile widths as measured fastest. The backward prologue stages a second tile, so it runs
    // at the narrower width to keep LDS per block unchanged.
    switch (prologue) {
    case MXFP6Prologue::Identity:
        launch_fused<DType, 128, MXFP6Prologue::Identity>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream);
        break;
    case MXFP6Prologue::BiasGelu:
        launch_fused<DType, 128, MXFP6Prologue::BiasGelu>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream);
        break;
    case MXFP6Prologue::BiasGeluBackward:
        launch_fused<DType, 64, MXFP6Prologue::BiasGeluBackward>(
            input, aux, bias, row_packed, row_scale, col_packed, col_scale, col_sum, M, N, stream);
        break;
    default:
        PRIMUS_TURBO_CHECK(false, "MXFP6 fused pack: unknown prologue");
    }
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

template void quantize_mxfp6_fused_impl<bfloat16>(const bfloat16 *, const bfloat16 *,
                                                  const bfloat16 *, uint8_t *, uint8_t *, uint8_t *,
                                                  uint8_t *, float *, const int, const int,
                                                  const MXFP6Prologue, hipStream_t);
template void quantize_mxfp6_fused_impl<float16>(const float16 *, const float16 *, const float16 *,
                                                 uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                                 float *, const int, const int, const MXFP6Prologue,
                                                 hipStream_t);

template void quantize_mxfp6_impl<bfloat16>(const bfloat16 *, uint8_t *, uint8_t *, uint8_t *,
                                            uint8_t *, const int, const int, const MXFP6Direction,
                                            hipStream_t);
template void quantize_mxfp6_impl<float16>(const float16 *, uint8_t *, uint8_t *, uint8_t *,
                                           uint8_t *, const int, const int, const MXFP6Direction,
                                           hipStream_t);

} // namespace primus_turbo
