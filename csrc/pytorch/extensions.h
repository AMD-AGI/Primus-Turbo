/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/miopen/Handle.h>
#include <ATen/native/DispatchStub.h>
#include <c10/macros/Macros.h>
#include <torch/extension.h>
#include <torch/torch.h>

#include <ATen/cuda/CUDAGraphsUtils.cuh>

#include "deep_ep/deep_ep.hpp"
#include "primus_turbo/common.h"

namespace primus_turbo::pytorch {

//==================================================================
//  Quantization
//==================================================================

// Base seed of the MXFP4 stochastic-rounding quantizers (restarts their launch count), and the
// seed of the next SR launch. The 64 bits of `seed` are taken as unsigned.
void    set_sr_seed(const int64_t seed);
int64_t sr_next_seed();

std::tuple<at::Tensor, at::Tensor> quantize_fp8_tensorwise(
    const at::Tensor input, const at::ScalarType dest_dtype, c10::optional<at::Tensor> scale_opt,
    const int64_t padding_align_size, const int64_t pad_penultimate_align_size,
    c10::optional<at::Tensor> amax_partials_opt, c10::optional<at::Tensor> amax_out_opt);

std::tuple<at::Tensor, at::Tensor> quantize_fp8_tensorwise_meta(
    const at::Tensor input, const at::ScalarType dest_dtype, c10::optional<at::Tensor> scale_opt,
    const int64_t padding_align_size, const int64_t pad_penultimate_align_size,
    c10::optional<at::Tensor> amax_partials_opt, c10::optional<at::Tensor> amax_out_opt);

std::vector<at::Tensor> quantize_fp8_blockwise_segment_m_row_col(const at::Tensor     input,
                                                                 const at::ScalarType dest_dtype,
                                                                 const int64_t        block_size,
                                                                 const at::Tensor     group_lens,
                                                                 const at::Tensor     group_offs);

std::vector<at::Tensor> quantize_fp8_blockwise_segment_m_row_col_meta(
    const at::Tensor input, const at::ScalarType dest_dtype, const int64_t block_size,
    const at::Tensor group_lens, const at::Tensor group_offs);

std::vector<at::Tensor> quantize_fp8_blockwise_for_weight(const at::Tensor     input,
                                                          const at::ScalarType dest_dtype,
                                                          const int64_t        block_size);

std::vector<at::Tensor> quantize_fp8_blockwise_for_weight_meta(const at::Tensor     input,
                                                               const at::ScalarType dest_dtype,
                                                               const int64_t        block_size);

std::vector<at::Tensor> quantize_fp8_rowwise(const at::Tensor     input,
                                             const at::ScalarType dest_dtype, const int64_t axis,
                                             c10::optional<at::Tensor> scale_opt);

std::vector<at::Tensor> quantize_fp8_rowwise_meta(const at::Tensor          input,
                                                  const at::ScalarType      dest_dtype,
                                                  const int64_t             axis,
                                                  c10::optional<at::Tensor> scale_opt);

// ********* Transpose *********
at::Tensor transpose_2d(const at::Tensor input, const int64_t dim0, const int64_t dim1);

at::Tensor transpose_2d_meta(const at::Tensor input, const int64_t dim0, const int64_t dim1);

at::Tensor dequantize_fp8_tensorwise(const at::Tensor input, const at::Tensor scale_inv,
                                     const at::ScalarType dest_dtype);

at::Tensor dequantize_fp8_tensorwise_meta(const at::Tensor input, const at::Tensor scale_inv,
                                          const at::ScalarType dest_dtype);

std::vector<at::Tensor>
quantize_mxfp4_dual(const at::Tensor input, const at::ScalarType dest_dtype,
                    const int64_t padding_align_size, const bool rowwise_use_2d_block,
                    const bool rowwise_use_sr, const bool rowwise_use_rht,
                    const bool colwise_use_2d_block, const bool colwise_use_sr,
                    const bool colwise_use_rht, const bool shuffle_rowwise_scale = false,
                    const bool shuffle_rowwise = false, const bool shuffle_colwise_scale = false,
                    const bool shuffle_colwise = false, const int64_t scale_rounding_mode = 0);

at::Tensor dequantize_fp8_rowwise(const at::Tensor input, const at::Tensor scale_inv,
                                  const int64_t axis, const at::ScalarType dest_dtype);

at::Tensor dequantize_fp8_rowwise_meta(const at::Tensor input, const at::Tensor scale_inv,
                                       const int64_t axis, const at::ScalarType dest_dtype);

at::Tensor dequantize_mxfp8(const at::Tensor input, const at::Tensor scale_inv, const int64_t axis,
                            const int64_t block_size, const at::ScalarType dest_dtype);

at::Tensor dequantize_mxfp8_meta(const at::Tensor input, const at::Tensor scale_inv,
                                 const int64_t axis, const int64_t block_size,
                                 const at::ScalarType dest_dtype);

at::Tensor grouped_dequantize_mxfp8(const at::Tensor input, const at::Tensor scale_inv,
                                    const at::Tensor group_offs, const at::Tensor group_offs_padded,
                                    const int64_t axis, const int64_t block_size,
                                    const at::ScalarType   dest_dtype,
                                    c10::optional<int64_t> total_M = c10::nullopt);

at::Tensor grouped_dequantize_mxfp8_meta(const at::Tensor input, const at::Tensor scale_inv,
                                         const at::Tensor group_offs,
                                         const at::Tensor group_offs_padded, const int64_t axis,
                                         const int64_t block_size, const at::ScalarType dest_dtype,
                                         c10::optional<int64_t> total_M = c10::nullopt);

at::Tensor dequantize_mxfp4(const at::Tensor input, const at::Tensor scale_inv, const int64_t axis,
                            const int64_t block_size, const at::ScalarType dest_dtype);

at::Tensor dequantize_mxfp4_meta(const at::Tensor input, const at::Tensor scale_inv,
                                 const int64_t axis, const int64_t block_size,
                                 const at::ScalarType dest_dtype);

std::vector<at::Tensor> quantize_mxfp4_dual_meta(
    const at::Tensor input, const at::ScalarType dest_dtype, const int64_t padding_align_size,
    const bool rowwise_use_2d_block, const bool rowwise_use_sr, const bool rowwise_use_rht,
    const bool colwise_use_2d_block, const bool colwise_use_sr, const bool colwise_use_rht,
    const bool shuffle_rowwise_scale = false, const bool shuffle_rowwise = false,
    const bool shuffle_colwise_scale = false, const bool shuffle_colwise = false,
    const int64_t scale_rounding_mode = 0);

#ifdef BUILD_MXFP6_BACKEND
// MXFP6 (E2M3) quantize + pack into AITER's A6W6 operand layout. Returns (packed, scale) 1-D
// uint8 blobs for one direction (axis 1/-1 contracts columns, 0/-2 rows), or all four for the
// dual form (row packed, row scale, col packed, col scale). The logical shape is not
// recoverable from a blob and stays the caller's to carry.
std::vector<at::Tensor> quantize_mxfp6(const at::Tensor input, const int64_t axis,
                                       const int64_t layout);
std::vector<at::Tensor> quantize_mxfp6_meta(const at::Tensor input, const int64_t axis,
                                            const int64_t layout);
std::vector<at::Tensor> quantize_mxfp6_dual(const at::Tensor input, const int64_t row_layout,
                                            const int64_t col_layout);
std::vector<at::Tensor> quantize_mxfp6_dual_meta(const at::Tensor input, const int64_t row_layout,
                                                 const int64_t col_layout);
// Dual pack into caller-provided plane buffers: the C0 and C1 planes of the MXFP6 role-B forward
// codes, the forward scale slab, and the MXFP4 role-B dgrad codes and scale slab, for a [M, N]
// input of whole 256-row tiles.
void quantize_mxfp6_dual_out(const at::Tensor input, at::Tensor row_c0, at::Tensor row_c1,
                             at::Tensor row_scale, at::Tensor col_packed, at::Tensor col_scale,
                             const int64_t row_layout, const int64_t col_layout);
void quantize_mxfp6_dual_out_meta(const at::Tensor input, at::Tensor row_c0, at::Tensor row_c1,
                                  at::Tensor row_scale, at::Tensor col_packed, at::Tensor col_scale,
                                  const int64_t row_layout, const int64_t col_layout);
// Dual pack of prologue(input), prologue 0 identity, 1 bias + GELU, 2 bias + GELU backward (the
// only one reading aux, the incoming gradient). Returns the four blobs, each direction in its
// layout as for quantize_mxfp6_dual, and the column-sum partials ([mxfp6_col_sum_rows(M), N]
// fp32, empty unless want_col_sum).
std::vector<at::Tensor> quantize_mxfp6_fused_dual(const at::Tensor                input,
                                                  const c10::optional<at::Tensor> aux,
                                                  const c10::optional<at::Tensor> bias,
                                                  const int64_t prologue, const bool want_col_sum,
                                                  const int64_t row_layout,
                                                  const int64_t col_layout);
std::vector<at::Tensor>
quantize_mxfp6_fused_dual_meta(const at::Tensor input, const c10::optional<at::Tensor> aux,
                               const c10::optional<at::Tensor> bias, const int64_t prologue,
                               const bool want_col_sum, const int64_t row_layout,
                               const int64_t col_layout);
// Dual pack of d(mixed_qkv) for an [M, N] QKV projection output `input` (N = heads * 3 * D),
// computed while staging from dq / dk / dv [M, heads * D], cos / sin [M, D], wq / wk [D] (D =
// head_dim, 128 or 64) and rstd_q / rstd_k [M * heads] fp32 (the QK-norm + RoPE backward; the
// RoPE interleaved, or half-split when !rotary_interleaved). Returns the four blobs (layouts as
// for quantize_mxfp6_dual), the column-sum partials (empty unless want_col_sum) and the norm
// weights' gradient partials [mxfp6_col_sum_rows(M), heads, D] x 2.
std::vector<at::Tensor> quantize_mxfp6_qk_norm_rope_bwd(
    const at::Tensor input, const at::Tensor dq, const at::Tensor dk, const at::Tensor dv,
    const at::Tensor cos, const at::Tensor sin, const at::Tensor wq, const at::Tensor wk,
    const at::Tensor rstd_q, const at::Tensor rstd_k, const bool want_col_sum,
    const int64_t row_layout, const int64_t col_layout, const bool rotary_interleaved);
// Dual pack of input * gate[g(m)] for an [M, N] `input` and a [B, N] gate, the product formed
// while staging: g(m) = m % B for sbhd rows (m = s * B + b), m / (M / B) for bshd rows
// (m = b * S + s); M a multiple of B. Returns the four blobs
// (layouts as for quantize_mxfp6_dual) and the column-sum partials of the product (empty unless
// want_col_sum).
std::vector<at::Tensor> quantize_mxfp6_gate_mul(const at::Tensor input, const at::Tensor gate,
                                                const bool want_col_sum, const int64_t row_layout,
                                                const int64_t col_layout, const bool bshd);
std::vector<at::Tensor> quantize_mxfp6_gate_mul_meta(const at::Tensor input, const at::Tensor gate,
                                                     const bool    want_col_sum,
                                                     const int64_t row_layout,
                                                     const int64_t col_layout, const bool bshd);
std::vector<at::Tensor> quantize_mxfp6_qk_norm_rope_bwd_meta(
    const at::Tensor input, const at::Tensor dq, const at::Tensor dk, const at::Tensor dv,
    const at::Tensor cos, const at::Tensor sin, const at::Tensor wq, const at::Tensor wk,
    const at::Tensor rstd_q, const at::Tensor rstd_k, const bool want_col_sum,
    const int64_t row_layout, const int64_t col_layout, const bool rotary_interleaved);
// Dual pack of the joined operand [x0 | prologue(x1, aux, bias)]: two launches writing one set of
// blobs, byte for byte what packing the contiguous matrix would write (tilescale layouts, both
// widths multiples of 256). Inputs may be row-strided views. Returns the four blobs and the
// column-sum partials of x1's leg (empty unless want_col_sum).
std::vector<at::Tensor> quantize_mxfp6_joined_dual(
    const at::Tensor x0, const at::Tensor x1, const c10::optional<at::Tensor> aux1,
    const c10::optional<at::Tensor> bias1, const int64_t prologue1, const bool want_col_sum1,
    const int64_t row_layout, const int64_t col_layout);
std::vector<at::Tensor> quantize_mxfp6_joined_dual_meta(
    const at::Tensor x0, const at::Tensor x1, const c10::optional<at::Tensor> aux1,
    const c10::optional<at::Tensor> bias1, const int64_t prologue1, const bool want_col_sum1,
    const int64_t row_layout, const int64_t col_layout);
#endif // BUILD_MXFP6_BACKEND

std::vector<at::Tensor> quantize_mxfp4(const at::Tensor input, const at::ScalarType dest_dtype,
                                       const int64_t axis, const int64_t padding_align_size,
                                       const bool use_2d_block, const bool use_sr,
                                       const bool use_rht, const bool shuffle_scale = false,
                                       const bool    shuffle_out         = false,
                                       const int64_t scale_rounding_mode = 0);

std::vector<at::Tensor> quantize_mxfp4_meta(const at::Tensor input, const at::ScalarType dest_dtype,
                                            const int64_t axis, const int64_t padding_align_size,
                                            const bool use_2d_block, const bool use_sr,
                                            const bool use_rht, const bool shuffle_scale = false,
                                            const bool    shuffle_out         = false,
                                            const int64_t scale_rounding_mode = 0);

std::vector<at::Tensor>
quantize_mxfp8_dual(const at::Tensor input, const at::ScalarType dest_dtype,
                    const int64_t padding_align_size, const bool rowwise_use_2d_block,
                    const bool colwise_use_2d_block, const bool shuffle_rowwise_scale = false,
                    const bool shuffle_rowwise = false, const bool shuffle_colwise_scale = false,
                    const bool shuffle_colwise = false);

std::vector<at::Tensor> quantize_mxfp8_dual_meta(
    const at::Tensor input, const at::ScalarType dest_dtype, const int64_t padding_align_size,
    const bool rowwise_use_2d_block, const bool colwise_use_2d_block,
    const bool shuffle_rowwise_scale = false, const bool shuffle_rowwise = false,
    const bool shuffle_colwise_scale = false, const bool shuffle_colwise = false);

std::vector<at::Tensor> quantize_mxfp8(const at::Tensor input, const at::ScalarType dest_dtype,
                                       const int64_t axis, const int64_t padding_align_size,
                                       const bool use_2d_block, const bool shuffle_scale = false,
                                       const bool shuffle_out = false);

std::vector<at::Tensor> quantize_mxfp8_meta(const at::Tensor input, const at::ScalarType dest_dtype,
                                            const int64_t axis, const int64_t padding_align_size,
                                            const bool use_2d_block,
                                            const bool shuffle_scale = false,
                                            const bool shuffle_out   = false);

std::vector<at::Tensor> grouped_quantize_mxfp8_dual(
    const at::Tensor input, const at::Tensor group_lens, const at::Tensor group_offs,
    const at::ScalarType dest_dtype, const bool rowwise_use_2d_block,
    const bool colwise_use_2d_block, const bool shuffle_rowwise_scale = false,
    const bool shuffle_rowwise = false, const bool shuffle_colwise_scale = false,
    const bool shuffle_colwise = false);

std::vector<at::Tensor> grouped_quantize_mxfp8_dual_meta(
    const at::Tensor input, const at::Tensor group_lens, const at::Tensor group_offs,
    const at::ScalarType dest_dtype, const bool rowwise_use_2d_block,
    const bool colwise_use_2d_block, const bool shuffle_rowwise_scale = false,
    const bool shuffle_rowwise = false, const bool shuffle_colwise_scale = false,
    const bool shuffle_colwise = false);

std::vector<at::Tensor> grouped_quantize_mxfp8(
    const at::Tensor input, const at::Tensor group_lens, const at::Tensor group_offs,
    const at::ScalarType dest_dtype, const int64_t axis, const int64_t padding_align_size,
    const bool use_2d_block, const bool shuffle_scale = false, const bool shuffle_out = false);

std::vector<at::Tensor> grouped_quantize_mxfp8_meta(
    const at::Tensor input, const at::Tensor group_lens, const at::Tensor group_offs,
    const at::ScalarType dest_dtype, const int64_t axis, const int64_t padding_align_size,
    const bool use_2d_block, const bool shuffle_scale = false, const bool shuffle_out = false);

std::vector<at::Tensor> grouped_quantize_mxfp4_dual(
    const at::Tensor input, const at::Tensor group_lens, const at::Tensor group_offs,
    const at::ScalarType dest_dtype, const bool rowwise_use_2d_block, const bool rowwise_use_sr,
    const bool rowwise_use_rht, const bool colwise_use_2d_block, const bool colwise_use_sr,
    const bool colwise_use_rht, const int64_t scale_rounding_mode = 0);

std::vector<at::Tensor> grouped_quantize_mxfp4_dual_meta(
    const at::Tensor input, const at::Tensor group_lens, const at::Tensor group_offs,
    const at::ScalarType dest_dtype, const bool rowwise_use_2d_block, const bool rowwise_use_sr,
    const bool rowwise_use_rht, const bool colwise_use_2d_block, const bool colwise_use_sr,
    const bool colwise_use_rht, const int64_t scale_rounding_mode = 0);

std::vector<at::Tensor> grouped_quantize_mxfp4(const at::Tensor input, const at::Tensor group_lens,
                                               const at::Tensor     group_offs,
                                               const at::ScalarType dest_dtype, const int64_t axis,
                                               const bool use_2d_block, const bool use_sr,
                                               const bool    use_rht,
                                               const int64_t scale_rounding_mode = 0);

std::vector<at::Tensor>
grouped_quantize_mxfp4_meta(const at::Tensor input, const at::Tensor group_lens,
                            const at::Tensor group_offs, const at::ScalarType dest_dtype,
                            const int64_t axis, const bool use_2d_block, const bool use_sr,
                            const bool use_rht, const int64_t scale_rounding_mode = 0);

//==================================================================
//  Shuffle
//==================================================================

at::Tensor shuffle_scale_impl(const at::Tensor scale, at::IntArrayRef layout);

at::Tensor shuffle_scale_impl_meta(const at::Tensor scale, at::IntArrayRef layout);

at::Tensor shuffle_weight_impl(const at::Tensor weight, at::IntArrayRef layout);

at::Tensor shuffle_weight_impl_meta(const at::Tensor weight, at::IntArrayRef layout);

//==================================================================
//  Weight de-oscillation
//==================================================================

void weight_deosc_qdq(at::Tensor master, at::Tensor previous, at::Tensor previous_qdq,
                      at::Tensor dist, at::Tensor dist_qdq, int64_t rows, int64_t cols,
                      int64_t start, int64_t scale_rounding_mode, bool seed, bool close,
                      double ratio_threshold, double eps, c10::optional<at::Tensor> reset_count,
                      bool grouped);

void weight_deosc_qdq_meta(at::Tensor master, at::Tensor previous, at::Tensor previous_qdq,
                           at::Tensor dist, at::Tensor dist_qdq, int64_t rows, int64_t cols,
                           int64_t start, int64_t scale_rounding_mode, bool seed, bool close,
                           double ratio_threshold, double eps,
                           c10::optional<at::Tensor> reset_count, bool grouped);

void weight_deosc_update(const at::Tensor current, const at::Tensor current_qdq,
                         const at::Tensor previous, const at::Tensor previous_qdq, at::Tensor dist,
                         at::Tensor dist_qdq);

void weight_deosc_update_meta(const at::Tensor current, const at::Tensor current_qdq,
                              const at::Tensor previous, const at::Tensor previous_qdq,
                              at::Tensor dist, at::Tensor dist_qdq);

void weight_deosc_close(at::Tensor master, at::Tensor previous, const at::Tensor current_qdq,
                        at::Tensor dist, at::Tensor dist_qdq, double ratio_threshold, double eps,
                        c10::optional<at::Tensor> reset_count);

void weight_deosc_close_meta(at::Tensor master, at::Tensor previous, const at::Tensor current_qdq,
                             at::Tensor dist, at::Tensor dist_qdq, double ratio_threshold,
                             double eps, c10::optional<at::Tensor> reset_count);

//==================================================================
//  Optimizer
//==================================================================

void flat_adamw(at::Tensor master_fp32, at::Tensor exp_avg, at::Tensor exp_avg_sq,
                const at::Tensor grad_bf16, at::Tensor out_bf16, const at::Tensor step, double lr,
                double beta1, double beta2, double eps, double weight_decay,
                c10::optional<at::Tensor> grad_scale, c10::optional<at::Tensor> found_inf);

void flat_adamw_meta(at::Tensor master_fp32, at::Tensor exp_avg, at::Tensor exp_avg_sq,
                     const at::Tensor grad_bf16, at::Tensor out_bf16, const at::Tensor step,
                     double lr, double beta1, double beta2, double eps, double weight_decay,
                     c10::optional<at::Tensor> grad_scale, c10::optional<at::Tensor> found_inf);

//==================================================================
//  GEMM
//==================================================================

at::Tensor hipblaslt_gemm(at::Tensor A, at::Tensor B, const at::ScalarType out_dtype, bool transA,
                          bool transB, bool transC, const double beta,
                          c10::optional<at::Tensor> out);

at::Tensor hipblaslt_gemm_meta(at::Tensor A, at::Tensor B, const at::ScalarType out_dtype,
                               bool transA, bool transB, bool transC, const double beta,
                               c10::optional<at::Tensor> out);

at::Tensor hipblaslt_gemm_fp8(at::Tensor A, at::Tensor scaleA_inv, at::Tensor B,
                              at::Tensor scaleB_inv, const at::ScalarType out_dtype, bool transA,
                              bool transB, bool transC, const std::string &granularity,
                              const double beta, c10::optional<at::Tensor> out);

at::Tensor hipblaslt_gemm_fp8_meta(at::Tensor A, at::Tensor scaleA_inv, at::Tensor B,
                                   at::Tensor scaleB_inv, const at::ScalarType out_dtype,
                                   bool transA, bool transB, bool transC,
                                   const std::string &granularity, const double beta,
                                   c10::optional<at::Tensor> out);

at::Tensor hipblaslt_gemm_fp4(at::Tensor A, at::Tensor scaleA_inv, at::Tensor B,
                              at::Tensor scaleB_inv, const at::ScalarType out_dtype, bool transA,
                              bool transB, bool transC, const std::string &granularity,
                              const double beta, c10::optional<at::Tensor> out);

at::Tensor hipblaslt_gemm_fp4_meta(at::Tensor A, at::Tensor scaleA_inv, at::Tensor B,
                                   at::Tensor scaleB_inv, const at::ScalarType out_dtype,
                                   bool transA, bool transB, bool transC,
                                   const std::string &granularity, const double beta,
                                   c10::optional<at::Tensor> out);

at::Tensor ck_gemm_fp8(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales, at::Tensor &b_scales,
                       const bool transA, const bool transB, at::ScalarType out_dtype,
                       const std::string &granularity);

at::Tensor ck_gemm_fp8_meta(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                            at::Tensor &b_scales, const bool transA, const bool transB,
                            at::ScalarType out_dtype, const std::string &granularity);

at::Tensor turbo_gemm_fp8(at::Tensor A, at::Tensor scaleA_inv, at::Tensor B, at::Tensor scaleB_inv,
                          const at::ScalarType out_dtype, bool transA, bool transB, bool transC,
                          const std::string &granularity);

at::Tensor turbo_gemm_fp8_meta(at::Tensor A, at::Tensor scaleA_inv, at::Tensor B,
                               at::Tensor scaleB_inv, const at::ScalarType out_dtype, bool transA,
                               bool transB, bool transC, const std::string &granularity);

//==================================================================
//  Grouped GEMM
//==================================================================

at::Tensor ck_grouped_gemm(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                           at::Tensor &group_offs, const bool transA, const bool transB,
                           c10::optional<int64_t> num_cu, const bool work_steal,
                           c10::optional<at::Tensor> ws_counter, int64_t ws_local_per_xcd);

at::Tensor ck_grouped_gemm_meta(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                                at::Tensor &group_offs, const bool transA, const bool transB,
                                c10::optional<int64_t> num_cu, const bool work_steal,
                                c10::optional<at::Tensor> ws_counter, int64_t ws_local_per_xcd);

at::Tensor ck_grouped_gemm_variable_k(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                                      at::Tensor &group_offs, const bool transA, const bool transB,
                                      c10::optional<int64_t> num_cu, const bool work_steal,
                                      c10::optional<at::Tensor> ws_counter,
                                      int64_t                   ws_local_per_xcd);

at::Tensor ck_grouped_gemm_variable_k_meta(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                                           at::Tensor &group_offs, const bool transA,
                                           const bool transB, c10::optional<int64_t> num_cu,
                                           const bool                work_steal,
                                           c10::optional<at::Tensor> ws_counter,
                                           int64_t                   ws_local_per_xcd);

at::Tensor ck_grouped_gemm_fp8(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                               at::Tensor &b_scales, at::Tensor &group_lens, at::Tensor &group_offs,
                               const bool transA, const bool transB, at::ScalarType out_dtype,
                               const std::string &granularity, c10::optional<int64_t> num_cu);

at::Tensor ck_grouped_gemm_fp8_meta(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                                    at::Tensor &b_scales, at::Tensor &group_lens,
                                    at::Tensor &group_offs, const bool transA, const bool transB,
                                    at::ScalarType out_dtype, const std::string &granularity,
                                    c10::optional<int64_t> num_cu);

at::Tensor ck_grouped_gemm_fp8_variable_k(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                                          at::Tensor &b_scales, at::Tensor &group_lens,
                                          at::Tensor &group_offs, const bool transA,
                                          const bool transB, at::ScalarType out_dtype,
                                          const std::string     &granularity,
                                          c10::optional<int64_t> num_cu);

at::Tensor ck_grouped_gemm_fp8_variable_k_meta(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                                               at::Tensor &b_scales, at::Tensor &group_lens,
                                               at::Tensor &group_offs, const bool transA,
                                               const bool transB, at::ScalarType out_dtype,
                                               const std::string     &granularity,
                                               c10::optional<int64_t> num_cu);

at::Tensor hipblaslt_grouped_gemm(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                                  at::Tensor &group_offs, const bool transA, const bool transB,
                                  const bool pre_sync, const double beta,
                                  c10::optional<at::Tensor> out);

at::Tensor hipblaslt_grouped_gemm_meta(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                                       at::Tensor &group_offs, const bool transA, const bool transB,
                                       const bool pre_sync, const double beta,
                                       c10::optional<at::Tensor> out);

at::Tensor hipblaslt_grouped_gemm_fp8(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                                      at::Tensor &b_scales, at::Tensor &group_lens,
                                      at::Tensor &group_offs, const bool transA, const bool transB,
                                      at::ScalarType out_dtype, const std::string &granularity,
                                      const bool pre_sync, const double beta,
                                      c10::optional<at::Tensor> out);

at::Tensor hipblaslt_grouped_gemm_fp8_meta(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                                           at::Tensor &b_scales, at::Tensor &group_lens,
                                           at::Tensor &group_offs, const bool transA,
                                           const bool transB, at::ScalarType out_dtype,
                                           const std::string &granularity, const bool pre_sync,
                                           const double beta, c10::optional<at::Tensor> out);

at::Tensor grouped_gemm_compute_offs(at::Tensor &group_lens);

at::Tensor grouped_gemm_compute_offs_meta(at::Tensor &group_lens);

//==================================================================
//  Permute (MoE token (un)permute)
//==================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
permute_preprocessing(at::Tensor expert_map, int64_t num_local_experts, int64_t num_topk,
                      int64_t pad_multiple, int64_t num_permuted_tokens, int64_t probs_topk_stride);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
permute_preprocessing_meta(at::Tensor expert_map, int64_t num_local_experts, int64_t num_topk,
                           int64_t pad_multiple, int64_t num_permuted_tokens,
                           int64_t probs_topk_stride);

void permute(at::Tensor tokens, at::Tensor output_tokens, c10::optional<at::Tensor> scaling_factor,
             c10::optional<at::Tensor> output_scaling_factor, c10::optional<at::Tensor> probs,
             c10::optional<at::Tensor> output_probs, at::Tensor row_id_map,
             at::Tensor num_dispatched_token_tensor, int64_t pad_multiple,
             int64_t num_local_experts, int64_t hidden_size, int64_t scales_per_token, bool use_fp8,
             bool with_probs, int64_t num_permuted_token, int64_t probs_stride);

void permute_meta(at::Tensor tokens, at::Tensor output_tokens,
                  c10::optional<at::Tensor> scaling_factor,
                  c10::optional<at::Tensor> output_scaling_factor, c10::optional<at::Tensor> probs,
                  c10::optional<at::Tensor> output_probs, at::Tensor row_id_map,
                  at::Tensor num_dispatched_token_tensor, int64_t pad_multiple,
                  int64_t num_local_experts, int64_t hidden_size, int64_t scales_per_token,
                  bool use_fp8, bool with_probs, int64_t num_permuted_token, int64_t probs_stride);

void unpermute(at::Tensor permuted_tokens, at::Tensor output_tokens,
               c10::optional<at::Tensor> permuted_probs, c10::optional<at::Tensor> output_probs,
               at::Tensor row_id_map, at::Tensor num_dispatched_tokens_tensor,
               int64_t num_local_experts, int64_t hidden_size, bool with_probs,
               int64_t probs_stride);

at::Tensor permute_routed_amax(at::Tensor tokens, at::Tensor row_id_map,
                               at::Tensor num_dispatched_token_tensor, int64_t num_local_experts);

at::Tensor permute_routed_amax_meta(at::Tensor tokens, at::Tensor row_id_map,
                                    at::Tensor num_dispatched_token_tensor,
                                    int64_t    num_local_experts);

void unpermute_meta(at::Tensor permuted_tokens, at::Tensor output_tokens,
                    c10::optional<at::Tensor> permuted_probs,
                    c10::optional<at::Tensor> output_probs, at::Tensor row_id_map,
                    at::Tensor num_dispatched_tokens_tensor, int64_t num_local_experts,
                    int64_t hidden_size, bool with_probs, int64_t probs_stride);

//==================================================================
//  Runtime
//==================================================================

int64_t create_stream_with_cu_masks(const int device_id, const std::vector<uint32_t> &cu_masks);

void destroy_stream(const int device_id, const int64_t stream_ptr);

//==================================================================
//  ODC rocSHMEM distributed backends (single-node host + multi-node GDA)
//==================================================================

#ifndef DISABLE_ROCSHMEM
void register_odc_rocshmem_host(pybind11::module_ &m);
void register_odc_rocshmem_gda(pybind11::module_ &m);
#endif

//==================================================================
//  HipKittens attention (gfx950)
//==================================================================
// Only present when the *_gfx950.cu kernels were built; see setup.py.
#ifdef BUILD_HIPKITTENS_BACKEND

void hk_attn_fwd_d64(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, at::Tensor &o,
                     at::Tensor &lse, int64_t Sq, int64_t Skv, int64_t B, int64_t Hq, int64_t Hkv,
                     int64_t window_left, double softmax_scale);

void hk_attn_fwd_d128(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, at::Tensor &o,
                      at::Tensor &lse, int64_t Sq, int64_t Skv, int64_t B, int64_t Hq, int64_t Hkv,
                      int64_t window_left, double softmax_scale);

void hk_attn_bwd_d64(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                     const at::Tensor &o, const at::Tensor &dO, at::Tensor &dq, at::Tensor &dk,
                     at::Tensor &dv, const at::Tensor &lse, at::Tensor &delta, at::Tensor &lneg,
                     at::Tensor &wsk, at::Tensor &wsv, int64_t Sq, int64_t Skv, int64_t B,
                     int64_t Hq, int64_t Hkv, int64_t window_left, double softmax_scale,
                     int64_t n_split_req);

void hk_attn_bwd_d128(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                      const at::Tensor &o, const at::Tensor &dO, at::Tensor &dq, at::Tensor &dk,
                      at::Tensor &dv, const at::Tensor &lse, at::Tensor &delta, at::Tensor &lneg,
                      at::Tensor &wsk, at::Tensor &wsv, int64_t Sq, int64_t Skv, int64_t B,
                      int64_t Hq, int64_t Hkv, int64_t window_left, double softmax_scale,
                      int64_t n_split_req);

void hk_attn_bwd_fused_d64(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                           const at::Tensor &o, const at::Tensor &dO, at::Tensor &dq,
                           at::Tensor &dk, at::Tensor &dv, at::Tensor &ws, const at::Tensor &lse,
                           at::Tensor &delta, int64_t Sq, int64_t Skv, int64_t B, int64_t Hq,
                           int64_t Hkv, int64_t window_left, double softmax_scale);

void hk_attn_bwd_fused_d128(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                            const at::Tensor &o, const at::Tensor &dO, at::Tensor &dq,
                            at::Tensor &dk, at::Tensor &dv, at::Tensor &ws, const at::Tensor &lse,
                            at::Tensor &delta, int64_t Sq, int64_t Skv, int64_t B, int64_t Hq,
                            int64_t Hkv, int64_t window_left, double softmax_scale);

int64_t hk_attn_dkdv_head_split(int64_t head_dim, int64_t Sq, int64_t Skv, int64_t B, int64_t Hq,
                                int64_t Hkv, int64_t window_left);

std::vector<int64_t> hk_attn_block_sizes(int64_t head_dim);

#endif // BUILD_HIPKITTENS_BACKEND

} // namespace primus_turbo::pytorch
