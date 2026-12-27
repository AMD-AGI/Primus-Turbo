/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include "primus_turbo/common.h"
#include <hip/hip_runtime.h>
#include <optional>

namespace primus_turbo {

template <typename T>
void compute_scale_from_amax(const T *amax, const T q_max, T *scale, T *scale_inv, const int64_t n,
                             hipStream_t stream, const float eps = 1e-12);

// Whole-tensor abs-amax -> scale / scale_inv for tensorwise quant: two launches
// (nontemporal stream + finalise) vs the generic reduce_row chain's four, output
// bit-identical. `workspace` needs `tensorwise_amax_workspace_elems()` floats.
int64_t tensorwise_amax_workspace_elems();

template <typename FType>
void quantize_tensorwise_amax_scale_impl(const FType *x, const int64_t n, const float q_max,
                                         float *amax, float *scale, float *scale_inv,
                                         float *workspace, hipStream_t stream);

// Finalise a producer's partials instead of re-reading the tensor; a max is exact,
// so the scale is bit-identical to the two-launch path.
void tensorwise_scale_from_partials_impl(const float *partials, const int32_t count,
                                         const float q_max, float *amax, float *scale,
                                         float *scale_inv, hipStream_t stream);

// Row-bounded tensorwise FP8 quant of x [M, K] (bf16/fp16, K % 8 == 0, 16-byte aligned) whose
// rows >= n = clamp(sum(group_lens[0:num_groups]), 0, M) are padding: reads only rows < n, writes
// y rows >= n as zeros; amax, scale = q_max / max(amax, 1e-12) and scale_inv[0] = 1 / scale as if
// the padding were zero. n is computed on device. `workspace` needs
// `quantize_tensorwise_rows_workspace_bytes()` bytes (8-byte aligned), no initialisation.
int64_t quantize_tensorwise_rows_workspace_bytes();

template <typename FType, typename QType>
void quantize_tensorwise_rows_impl(const FType *x, const int32_t *group_lens,
                                   const int64_t num_groups, const int64_t M, const int64_t K,
                                   const float q_max, QType *y, float *scale_inv, void *workspace,
                                   hipStream_t stream);

// *************** Quantize ***************
template <typename FType, typename QType, typename ComputeType = float>
void quantize_tensorwise_impl(const FType *x, const float *scale, QType *y, const int64_t n,
                              hipStream_t stream);

// Tensorwise FP8 quant that K-pads the innermost dim K -> Kp=ceil128(K), columns
// [K, Kp) zeroed; real columns [0, K) byte-identical to quantize_tensorwise_impl.
// Optionally also pads the penultimate dim N -> np_pen (n_pen real rows), and writes
// 1 / scale[0] to scale_inv_out. Nothing is launched, and scale_inv_out is not written, when
// rows or Kp is zero.
template <typename FType, typename QType, typename ComputeType = float>
void quantize_tensorwise_pad_impl(const FType *x, const float *scale, QType *y, const int64_t rows,
                                  const int64_t K, const int64_t Kp, hipStream_t stream,
                                  const int64_t n_pen = 0, const int64_t np_pen = 0,
                                  float *amax_out = nullptr, float *scale_inv_out = nullptr);

// Segment-padded group offsets (each segment rounded up to block_size), on-device.
template <typename IndexType>
void compute_padded_group_offs(const IndexType *group_lens_ptr, IndexType *padded_lens_ptr,
                               IndexType *padded_offs_ptr, const int64_t group_num,
                               const IndexType block_size, hipStream_t stream);

// Fused single-pass row + segment-padded col blockwise FP8 quant (grouped fwd/bwd).
template <typename FType, typename QType>
void quantize_blockwise_segment_m_row_col_impl(const FType *x, QType *y_row, QType *y_col_padded,
                                               float *scales_row, float *scales_col_padded,
                                               const int64_t *group_offs,
                                               const int64_t *padded_group_offs, const int64_t M_in,
                                               const int64_t N, const int64_t M_padded_max,
                                               const int num_groups, const float fp8_max,
                                               hipStream_t stream);

// Blockwise FP8 weight quant: [B, M, N] (or [M, N]), one scalar scale per [128,128] tile.
template <typename FType, typename QType>
void quantize_blockwise_for_weight_impl(const FType *w, QType *w_fp8, float *w_scales_inv,
                                        const int64_t B, const int64_t M, const int64_t N,
                                        const float fp8_max, hipStream_t stream);

template <typename FType, typename QType, typename ComputeType = float,
          bool PreComputeScale = false>
void quantize_rowwise_row_major_impl(const FType *x, float *scale, float *scale_inv, QType *y,
                                     const int64_t outer_len, const int64_t inner_len,
                                     hipStream_t stream);

template <typename FType, typename QType, typename ComputeType = float>
void quantize_rowwise_col_major_impl(const FType *x, float *scale, float *scale_inv, QType *y,
                                     const int64_t batch, const int64_t m, const int64_t n,
                                     hipStream_t stream);

namespace detail {

enum class QuantizeMode { ROWWISE, COLWISE };

// MX format: each scale covers 32 elements
constexpr int MXFP4_BLOCK_SIZE = 32;
constexpr int MXFP8_BLOCK_SIZE = 32;

// Padding alignment expected for the public ``padding_align_size`` op argument.
// Must stay in sync with ``MXFP4_PADDING_ALIGN_SIZE`` / ``MXFP8_PADDING_ALIGN_SIZE``
// declared in ``primus_turbo/pytorch/core/low_precision.py``.
constexpr int MXFP4_K_DIM_PADDING_ALIGN_SIZE = 128;
constexpr int MXFP8_K_DIM_PADDING_ALIGN_SIZE = 128;

constexpr int MXFP8_GROUP_M_PADDING_ALIGN_SIZE = 32;

struct ScalingRecipe {
    bool use_2d_block = false;
    bool use_sr       = false;
    bool use_rht      = false;

    bool shuffle_scale = false;
    bool shuffle_out   = false;
};

constexpr int FP32_MANTISSA_BITS     = 23;
constexpr int FP32_EXPONENT_BITS     = 8;
constexpr int FP32_EXPONENT_EXP_BIAS = 127;

constexpr int FP4_MANTISSA_BITS   = 1;
constexpr int FP4_EXPONENT_BITS   = 2;
constexpr int FP4_TARGET_MAX_POW2 = 2;

constexpr int   FP8E5M2_MANTISSA_BITS   = 2;
constexpr int   FP8E5M2_EXPONENT_BITS   = 5;
constexpr float FP8E5M2_MAX             = 57344.0;
constexpr int   FP8E5M2_TARGET_MAX_POW2 = 15;

constexpr int FP8E4M3_MANTISSA_BITS = 3;
constexpr int FP8E4M3_EXPONENT_BITS = 4;
// NOTE: The max value of fp8 e4m3 ocp is 448.
constexpr float FP8E4M3_MAX             = 448.0;
constexpr int   FP8E4M3_TARGET_MAX_POW2 = 8;
// NOTE: The max value of fp8 e4m3 fnuz is 240.
constexpr float FP8E4M3_FNUZ_MAX             = 240.0;
constexpr int   FP8E4M3_FNUZ_TARGET_MAX_POW2 = 7;

constexpr int E8M0_EXPONENT_BIAS = 127;

inline int mxfp4_scale_rounding_bias(const int64_t mode) {
    constexpr int shift = FP32_MANTISSA_BITS - FP4_MANTISSA_BITS;
    switch (mode) {
    case 0:
        return 1 << (shift - 1);
    case 1:
        return 1 << shift;
    case 2:
        return 3 << (shift - 3);
    default:
        PRIMUS_TURBO_CHECK(false, "scale_rounding_mode must be 0, 1, or 2");
        return 1 << (shift - 1);
    }
}

} // namespace detail

// MXFP4 stochastic-rounding seeds: sr_next_seed() takes one per SR launch, sr_set_base_seed()
// sets the base and restarts the count (see sr_seed.cu).
void     sr_set_base_seed(uint64_t base);
uint32_t sr_next_seed();

template <typename DType>
void quantize_mxfp4_dual_impl(const DType *input, dtype::float4x2_e2m1 *rowwise_output,
                              uint8_t *rowwise_scale, dtype::float4x2_e2m1 *colwise_output,
                              uint8_t *colwise_scale, int G, int M, int N, int M_pad, int N_pad,
                              int rowwise_scale_stride, int colwise_scale_stride,
                              int rowwise_scale_N, int rowwise_scale_M_pad, int rowwise_scale_N_pad,
                              int colwise_scale_M, int colwise_scale_N, int colwise_scale_M_pad,
                              int colwise_scale_N_pad, detail::ScalingRecipe rowwise_recipe,
                              detail::ScalingRecipe colwise_recipe, int scale_rounding_mode,
                              hipStream_t stream);

template <typename DType>
void quantize_mxfp4_impl(const DType *input, dtype::float4x2_e2m1 *output, uint8_t *scale,
                         detail::QuantizeMode mode, int G, int M, int N, int M_pad, int N_pad,
                         int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
                         detail::ScalingRecipe recipe, int scale_rounding_mode, hipStream_t stream);

template <typename IType, typename OType>
void quantize_mxfp8_dual_impl(const IType *input, OType *rowwise_output, uint8_t *rowwise_scale,
                              OType *colwise_output, uint8_t *colwise_scale, int G, int M, int N,
                              int M_pad, int N_pad, int rowwise_scale_stride,
                              int colwise_scale_stride, int rowwise_scale_N,
                              int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
                              int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
                              detail::ScalingRecipe rowwise_recipe,
                              detail::ScalingRecipe colwise_recipe, hipStream_t stream);

template <typename IType, typename OType>
void quantize_mxfp8_impl(const IType *input, OType *output, uint8_t *scale,
                         detail::QuantizeMode mode, int G, int M, int N, int M_pad, int N_pad,
                         int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
                         detail::ScalingRecipe recipe, hipStream_t stream);

template <typename IType, typename OType>
void grouped_quantize_mxfp8_dual_impl(
    const IType *input, OType *rowwise_output, uint8_t *rowwise_scale, OType *colwise_output,
    uint8_t *colwise_scale, const int64_t *group_offs, const int64_t *group_offs_padded_colwise,
    const int64_t *group_offs_padded_rowwise, int G, int total_M, int N, int N_pad,
    int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, detail::ScalingRecipe rowwise_recipe,
    detail::ScalingRecipe colwise_recipe, hipStream_t stream);

template <typename IType, typename OType>
void grouped_quantize_mxfp8_impl(const IType *input, OType *output, uint8_t *scale,
                                 const int64_t *group_offs, const int64_t *group_offs_padded,
                                 detail::QuantizeMode mode, int G, int total_M, int N, int N_pad,
                                 int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
                                 detail::ScalingRecipe recipe, hipStream_t stream);

template <typename DType>
void grouped_quantize_mxfp4_dual_impl(const DType *input, dtype::float4x2_e2m1 *rowwise_output,
                                      uint8_t *rowwise_scale, dtype::float4x2_e2m1 *colwise_output,
                                      uint8_t *colwise_scale, const int64_t *group_offs,
                                      const int64_t *group_offs_padded_colwise, int G, int total_M,
                                      int N, int M_pad_col, int N_pad, int rowwise_scale_stride,
                                      int colwise_scale_stride, int rowwise_scale_N,
                                      int colwise_scale_N, detail::ScalingRecipe rowwise_recipe,
                                      detail::ScalingRecipe colwise_recipe, int scale_rounding_mode,
                                      hipStream_t stream);

// Single-direction (rowwise OR colwise) grouped MXFP4 quant.
template <typename DType>
void grouped_quantize_mxfp4_impl(const DType *input, dtype::float4x2_e2m1 *output, uint8_t *scale,
                                 const int64_t       *group_offs,
                                 const int64_t       *group_offs_padded_colwise,
                                 detail::QuantizeMode mode, int G, int total_M, int N,
                                 int M_pad_col, int N_pad, int scale_stride, int scale_N,
                                 detail::ScalingRecipe recipe, int scale_rounding_mode,
                                 hipStream_t stream);

// *************** Grouped Padded Layout ***************
//
// Computes per-group padded lengths/offsets (rounded up to ``align``) on
// the GPU; results live in device memory so no D2H sync is required.
void compute_padded_layout_gpu(const int64_t *group_lens, int64_t *group_lens_padded,
                               int64_t *group_offs_padded, int G, int64_t align,
                               hipStream_t stream);

// *************** DeQuantize ***************
template <typename FType, typename QType, typename ComputeType = float>
void dequantize_tensorwise_impl(const QType *x, const float *scale_inv, FType *y, const int64_t n,
                                hipStream_t stream);

// Rowwise dequantize when the per-row dim is the innermost (last) dim.
// scale_inv has shape [outer_len] (one scalar per row).
template <typename FType, typename QType, typename ComputeType = float>
void dequantize_rowwise_row_major_impl(const QType *x, const float *scale_inv, FType *y,
                                       const int64_t outer_len, const int64_t inner_len,
                                       hipStream_t stream);

// Rowwise dequantize when the per-row dim is a middle dim.
// Input is viewed as [B, M, N], scale_inv has shape [B, N] (broadcast across M).
template <typename FType, typename QType, typename ComputeType = float>
void dequantize_rowwise_col_major_impl(const QType *x, const float *scale_inv, FType *y,
                                       const int64_t batch, const int64_t m, const int64_t n,
                                       hipStream_t stream);

// *************** MX Block-scaled DeQuantize ***************
template <typename OType, typename QType>
void dequantize_mxfp8_impl(const QType *x, OType *y, const int64_t stride_x_row,
                           const int64_t stride_x_col, const int64_t stride_y_row,
                           const int64_t stride_y_col, const int n_rows, const int n_cols,
                           const uint8_t *scale_inv, const int64_t stride_scale_row,
                           const int64_t stride_scale_col, const int scale_n_rows,
                           const int scale_n_cols, const int block_size, const bool use_rowwise,
                           hipStream_t stream);

template <typename OType, typename QType>
void grouped_dequantize_mxfp8_impl(const QType *x, OType *y, const int64_t stride_x_row,
                                   const int64_t stride_y_row, const int total_M, const int n_rows,
                                   const int n_cols, const uint8_t *scale_inv,
                                   const int64_t stride_scale_row, const int64_t stride_scale_col,
                                   const int scale_n_rows, const int scale_n_cols,
                                   const int64_t *group_offs, const int64_t *group_offs_padded,
                                   int G, int block_size, bool use_rowwise, hipStream_t stream);

template <typename OType>
void dequantize_mxfp4_impl(const uint8_t *x, OType *y, const int64_t stride_x_row,
                           const int64_t stride_x_col, const int64_t stride_y_row,
                           const int64_t stride_y_col, const int n_rows, const int n_cols,
                           const uint8_t *scale_inv, const int64_t stride_scale_row,
                           const int64_t stride_scale_col, const int scale_n_rows,
                           const int scale_n_cols, const int block_size, const bool use_rowwise,
                           hipStream_t stream);

// ---------------------------------------------------------------------------
// MXFP6 (E2M3) quantize + pack into AITER's mxfp6_c0c1_256_padk2 operand layout, the layout
// aiter's A6W6 GEMM (gemm_a6w6) consumes.
//
// There is no strided output tensor: the GEMM reads an opaque re-tiled blob (256-row x 128-K
// tiles, 6-bit codes split over a 16-byte C0 and an 8-byte C1 plane per 32-value group) plus a
// packed E8M0 scale blob, and the logical shape is the caller's to remember. The 32-point
// Hadamard rotation along the contraction axis is part of that operand contract and is applied
// inside the packer, normalised by 1/sqrt(32) at fp32 precision.
// ---------------------------------------------------------------------------

// Trailing K tiles present in every packed blob. Their contents are never read, but the space
// is mandatory: the GEMM derives its row-tile stride from ceil(K / 128) + 2.
constexpr int MXFP6_GUARD_K_TILES = 2;

enum class MXFP6Direction {
    Row,  // contract along the last axis
    Col,  // contract along the first axis, i.e. pack the rows of x.T without materialising it
    Dual, // both, from a single read of the input
};

// The operand layout one direction is packed into.
enum class MXFP6PackLayout {
    Aiter,      // AITER's mxfp6_c0c1_256_padk2 blob (gemm_a6w6)
    TilescaleA, // the tilescale layout (primus_turbo/pytorch/core/tilescale.py), GEMM role A
    TilescaleB, // the tilescale layout, GEMM role B (scale interleave 0)
    // MXFP4 (E2M1) instead of MXFP6, in the tilescale layout: codes row-major [rows, K/2] ("row"),
    // the scale slab of role A, or of role B at the interleave the K-folding kernels read
    // (tilescale.py: ts_b_ilv(K)). This is also the operand layout of the FlyDSL MXFP4 GEMM with
    // prepacked scales. The FP4 quantization is AITER's MXFP4 packer's: the 32-point Hadamard
    // normalised before the butterfly, rounded through bf16, RCEIL E8M0 scale, round to nearest.
    Fp4TilescaleA,
    Fp4TilescaleB,
};

// How a pack reads its input and where it writes its blobs. The default (all zero) is the plain
// pack: input rows contiguous, the pack alone in its blobs.
//   ld_input, ld_aux: elements between input (aux) rows, at least N and a multiple of 8 (16 bytes);
//                     0 means N. A column slice of a wider matrix is read in place with the
//                     slice's row stride.
//   k_total != 0:     this pack is one leg of a joined operand whose contraction extent is
//                     `k_total` (the row blob's K, the column blob's rows): its codes and scales
//                     land at offset `k_off` of the joined blob, byte for byte where packing the
//                     contiguous concatenation of the legs would have put them. Tilescale layouts
//                     only; `k_off`, N and `k_total` multiples of 256, k_off + N <= k_total. The
//                     other legs write the rest of the same blobs.
struct MXFP6Placement {
    int64_t ld_input = 0;
    int64_t ld_aux   = 0;
    int32_t k_off    = 0;
    int32_t k_total  = 0;
};

// Writes (row_packed, row_scale) and/or (col_packed, col_scale) for a [M, N] input according
// to `direction`. Pointers for a direction that is not requested are unused and may be null.
// Each direction goes to its own layout; a tilescale direction needs its contraction extent (N
// for the row direction, M for the column one) a multiple of 256.
// Blob sizes: see mxfp6_pack_sizes on the Python side (or pack_sizes in the torch binding).
template <typename DType>
void quantize_mxfp6_impl(const DType *input, uint8_t *row_packed, uint8_t *row_scale,
                         uint8_t *col_packed, uint8_t *col_scale, const int M, const int N,
                         const MXFP6Direction direction, hipStream_t stream,
                         const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
                         const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter,
                         const MXFP6Placement &placement  = {});

// The dual pack of a [M, N] input, with the forward direction's MXFP6 code planes and every
// other output in buffers of the caller's, as slices of larger plane buffers: row_c0 (M * N / 2
// bytes of the C0 plane of an [M, N] role-B operand) and row_c1 (M * N / 4 bytes of its C1
// plane) rather than one [C0, C1] blob. row_layout is the MXFP6 role-B layout (TilescaleB). Bytes
// are those of quantize_mxfp6_impl(Dual) on the same input and layouts, where M is a multiple of
// 256 (no padded rows), which makes the bytes of rows [r0, r1) of a weight at a 256-row cut those
// of the same rows packed alone (the planes of the range-closed pre-quantized gather).
template <typename DType>
void quantize_mxfp6_planes_impl(const DType *input, uint8_t *row_c0, uint8_t *row_c1,
                                uint8_t *row_scale, uint8_t *col_packed, uint8_t *col_scale,
                                const int M, const int N, hipStream_t stream,
                                const MXFP6PackLayout row_layout, const MXFP6PackLayout col_layout);

// Elementwise function applied to the input while the packer stages it, so the tensor it
// produces never reaches HBM. The result is rounded to the input dtype before packing.
enum class MXFP6Prologue {
    Identity,         // the input unchanged
    BiasGelu,         // gelu_tanh(input + bias)
    BiasGeluBackward, // gelu_tanh'(input + bias) * aux, aux being the incoming gradient
    // The QK-RMSNorm + interleaved-RoPE backward of an attention's QKV projection output, for
    // that projection's dgrad and wgrad. Not elementwise on `input`: the tensor packed is
    // d(mixed_qkv), computed from the operands in MXFP6QkNormRopeArgs, and its q / k part needs
    // a reduction over head_dim. Its own entry point (quantize_mxfp6_qk_norm_rope_bwd_impl).
    QkNormRopeBackward,
    // A per-batch gate on the incoming gradient: input * gate[m & batch_mask, n], the product in
    // fp32 rounded once to the input dtype. For the gradient a DiT block's gated residual
    // (out = x + gate * h) hands the projections that produced h: the packer forms gate * dy while
    // staging, so it never reaches HBM. Rows are sbhd (m = s * B + b) and B is a power of two.
    // Operands in MXFP6GateMulArgs; its own entry point (quantize_mxfp6_gate_mul_impl).
    GateMul,
    // GateMul for any gate row count and either row order: the gate row of packer row m is
    // m % B (sbhd, m = s * B + b) or m / S (bshd, m = b * S + s), the quotient taken with a
    // multiply-high by a host-computed magic number. Operands in MXFP6GateRowsArgs; reached
    // through quantize_mxfp6_gate_mul_impl when GateMul does not serve the gate (B not a power of
    // two, or bshd rows).
    GateMulRows,
    // QkNormRopeBackward with a half-split (rotate_half) RoPE: column i pairs with i + D / 2.
    // Same operands; reached through quantize_mxfp6_qk_norm_rope_bwd_impl(rotary_interleaved =
    // false).
    QkNormRopeHalfBackward,
};

// Operands of MXFP6Prologue::QkNormRopeBackward, all contiguous. `input` (the packer's [M, N])
// is the forward's mixed_qkv, N = num_heads * 3 * head_dim with each head's q, k, v adjacent:
//   dq, dk, dv     [M, num_heads * head_dim]  the gradients reaching the rotated q, k and v
//   cos, sin       [M, head_dim]              the RoPE table, one row per packer row
//   wq, wk         [head_dim]                 the QK-norm weights
//   rstd_q, rstd_k [M * num_heads] fp32       the norm's saved reciprocal RMS, (row, head) order
//   dw_q, dw_k     [mxfp6_col_sum_rows(M), num_heads, head_dim] fp32  out: the norm weights'
//                  gradient partials, to be summed over the first two axes
// q and k:  dn = rope_backward(g), u = x * rstd, dx = rstd * (dn * w - u * mean_d(dn * w * u));
// v:        dx = dv. The rotation pairs 2i with 2i + 1 (rotary_interleaved; QkNormRopeBackward)
// or i with i + head_dim / 2 (half-split; QkNormRopeHalfBackward). head_dim is 128 or 64.
template <typename DType> struct MXFP6QkNormRopeArgs {
    const DType *dq, *dk, *dv;
    const DType *cos, *sin;
    const DType *wq, *wk;
    const float *rstd_q, *rstd_k;
    float       *dw_q, *dw_k;
    int32_t      num_heads;
    int32_t      head_dim;
};

// Operands of MXFP6Prologue::GateMul: `gate` [B, N] contiguous, in the input's dtype; row m of
// the packer's [M, N] input multiplies by gate row m & batch_mask, batch_mask = B - 1 with B a
// power of two (a modulo would cost the inner loop an integer divide; the host checks B).
template <typename DType> struct MXFP6GateMulArgs {
    const DType *gate;
    int32_t      batch_mask;
};

// Operands of MXFP6Prologue::GateMulRows: `gate` [B, N] contiguous, in the input's dtype. Row m
// of the packer's [M, N] input takes gate row m % divisor (sbhd: divisor = B) or m / divisor
// (bshd: divisor = S, the sequence length), with m / divisor = (m * magic) >> shift exact for
// every m < 2^31 (mxfp6_gate_rows_args computes magic and shift).
template <typename DType> struct MXFP6GateRowsArgs {
    const DType *gate;
    uint32_t     magic;
    int32_t      shift;
    int32_t      divisor;
    int32_t      bshd; // 1: gate row m / divisor; 0: m % divisor
};

// The GateMulRows operands for `divisor` (B for sbhd rows, S for bshd rows): the round-up
// multiplier of Granlund and Montgomery for 31-bit dividends, l = ceil(log2(divisor)),
// shift = 31 + l, magic = ceil(2^shift / divisor) (< 2^32).
template <typename DType>
MXFP6GateRowsArgs<DType> mxfp6_gate_rows_args(const DType *gate, const int32_t divisor,
                                              const bool bshd) {
    int32_t l = 0;
    while ((int64_t{1} << l) < divisor)
        ++l;
    const int32_t  shift = 31 + l;
    const uint64_t magic = ((uint64_t{1} << shift) + static_cast<uint64_t>(divisor) - 1) /
                           static_cast<uint64_t>(divisor);
    return {gate, static_cast<uint32_t>(magic), shift, divisor, bshd ? 1 : 0};
}

// M rows per row of the column-sum partial buffer: the packer's M tile.
constexpr int MXFP6_COL_SUM_TILE_M = 64;

// Rows of the column-sum partial buffer for an [M, N] input: one per M tile of the launch
// grid, which covers M padded to whole 256-row tiles.
constexpr int mxfp6_col_sum_rows(const int M) {
    return (M + 255) / 256 * 256 / MXFP6_COL_SUM_TILE_M;
}

// Dual pack (as quantize_mxfp6_impl with Dual) of prologue(input). `bias` is broadcast along N
// and may be null; `aux` is read by BiasGeluBackward only and must be null otherwise. Both have
// the input's dtype, `aux` its shape. `col_sum` may be null; otherwise it receives the
// per-column sums of the prologue's output as [mxfp6_col_sum_rows(M), N] fp32 partials, to be
// summed over the first axis -- how a bias gradient survives the fusion. Each direction goes to
// its own layout, as for quantize_mxfp6_impl; the column sums do not depend on it.
template <typename DType>
void quantize_mxfp6_fused_impl(const DType *input, const DType *aux, const DType *bias,
                               uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                               uint8_t *col_scale, float *col_sum, const int M, const int N,
                               const MXFP6Prologue prologue, hipStream_t stream,
                               const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
                               const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter,
                               const MXFP6Placement &placement  = {});

// Dual pack of d(mixed_qkv) as MXFP6Prologue::QkNormRopeBackward computes it while staging, for
// an [M, N] mixed_qkv `input`; d(mixed_qkv) never reaches HBM. `col_sum` as for
// quantize_mxfp6_fused_impl (the QKV bias gradient), and args.dw_q / dw_k receive the norm
// weights' gradient partials. head_dim 128 with N a multiple of 256 (an even head count), or
// head_dim 64 with N a multiple of 768 (a head count that is a multiple of 4): the launch must
// have no padded column tile. rotary_interleaved: the RoPE pairs 2i with 2i + 1 (true) or i with
// i + head_dim / 2 (false, half-split).
template <typename DType>
void quantize_mxfp6_qk_norm_rope_bwd_impl(const DType                      *input,
                                          const MXFP6QkNormRopeArgs<DType> &args,
                                          uint8_t *row_packed, uint8_t *row_scale,
                                          uint8_t *col_packed, uint8_t *col_scale, float *col_sum,
                                          const int M, const int N, hipStream_t stream,
                                          const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
                                          const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter,
                                          const bool            rotary_interleaved = true);

// Dual pack of input * gate[m & batch_mask] (MXFP6Prologue::GateMul) for an [M, N] `input`, the
// product formed while staging. `col_sum` as for quantize_mxfp6_fused_impl: the column sums of the
// product (a bias gradient taken from the gated gradient). Each direction in its own layout.
template <typename DType>
void quantize_mxfp6_gate_mul_impl(const DType *input, const MXFP6GateMulArgs<DType> &args,
                                  uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                                  uint8_t *col_scale, float *col_sum, const int M, const int N,
                                  hipStream_t           stream,
                                  const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
                                  const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter);

// The same for a gate GateMul does not serve (MXFP6Prologue::GateMulRows): any B, sbhd or bshd
// rows (see MXFP6GateRowsArgs).
template <typename DType>
void quantize_mxfp6_gate_mul_impl(const DType *input, const MXFP6GateRowsArgs<DType> &args,
                                  uint8_t *row_packed, uint8_t *row_scale, uint8_t *col_packed,
                                  uint8_t *col_scale, float *col_sum, const int M, const int N,
                                  hipStream_t           stream,
                                  const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
                                  const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter);

} // namespace primus_turbo
