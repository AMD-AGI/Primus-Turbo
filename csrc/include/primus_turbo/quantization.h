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
                         const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter);

// Elementwise function applied to the input while the packer stages it, so the tensor it
// produces never reaches HBM. The result is rounded to the input dtype before packing.
enum class MXFP6Prologue {
    Identity,         // the input unchanged
    BiasGelu,         // gelu_tanh(input + bias)
    BiasGeluBackward, // gelu_tanh'(input + bias) * aux, aux being the incoming gradient
};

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
                               const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter);

} // namespace primus_turbo
