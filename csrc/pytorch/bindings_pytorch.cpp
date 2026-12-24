/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include <torch/extension.h>

#include "extensions.h"

namespace primus_turbo::pytorch {

/********************************************/

TORCH_LIBRARY(primus_turbo_cpp_extension, m) {
    // ********* Gemm *********
    m.def("hipblaslt_gemm(Tensor A, Tensor B, "
          "ScalarType out_dtype, bool transA, bool transB, bool transC,"
          "float beta=0.0, Tensor(a!)? out=None) -> Tensor");
    m.def("hipblaslt_gemm_fp8(Tensor A, Tensor scaleA_inv, Tensor B, Tensor scaleB_inv,"
          "ScalarType out_dtype, bool transA, bool transB, bool transC, str granularity,"
          "float beta=0.0, Tensor(a!)? out=None) -> Tensor");
    m.def("hipblaslt_gemm_fp4(Tensor A, Tensor scaleA_inv, Tensor B, Tensor scaleB_inv,"
          "ScalarType out_dtype, bool transA, bool transB, bool transC, str granularity,"
          "float beta=0.0, Tensor(a!)? out=None) -> Tensor");
    m.def("ck_gemm_fp8(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, bool transA,"
          "bool transB, ScalarType out_dtype, str granularity) -> Tensor");

    m.def(
        "turbo_gemm_fp8(Tensor A, Tensor scaleA_inv, Tensor B, Tensor scaleB_inv,"
        "ScalarType out_dtype, bool transA, bool transB, bool transC, str granularity) -> Tensor");

    // ********* Quantization *********
    m.def("quantize_fp8_tensorwise(Tensor input, ScalarType dest_dtype, Tensor? scale_opt=None, "
          "int padding_align_size=128, int pad_penultimate_align_size=1, "
          "Tensor? amax_partials=None, Tensor(a!)? amax_out=None) -> (Tensor, Tensor)");
    m.def("quantize_fp8_rowwise(Tensor input, ScalarType dest_dtype, int axis, Tensor? "
          "scale_opt=None) -> Tensor[]");
    m.def("quantize_fp8_blockwise_segment_m_row_col(Tensor input, ScalarType dest_dtype, "
          "int block_size, Tensor group_lens, Tensor group_offs) -> Tensor[]");
    m.def("quantize_fp8_blockwise_for_weight(Tensor input, ScalarType dest_dtype, int block_size) "
          "-> Tensor[]");

    // ********* Transpose *********
    m.def("transpose_2d(Tensor input, int dim0, int dim1) -> Tensor");

    m.def("dequantize_fp8_tensorwise(Tensor input, Tensor scale_inv, ScalarType dest_dtype) -> "
          "Tensor");
    m.def("dequantize_fp8_rowwise(Tensor input, Tensor scale_inv, int axis, "
          "ScalarType dest_dtype) -> Tensor");

    // ********* MXFP4 Quantization *********
    m.def("set_sr_seed(int seed) -> ()");
    m.def("sr_next_seed() -> int");
    m.def("quantize_mxfp4_dual(Tensor input, ScalarType dest_dtype, "
          "int padding_align_size, "
          "bool rowwise_use_2d_block, bool rowwise_use_sr, bool rowwise_use_rht, "
          "bool colwise_use_2d_block, bool colwise_use_sr, bool colwise_use_rht, "
          "bool shuffle_rowwise_scale=False, bool shuffle_rowwise=False, "
          "bool shuffle_colwise_scale=False, bool shuffle_colwise=False, "
          "int scale_rounding_mode=0) -> Tensor[]");
    m.def("quantize_mxfp4(Tensor input, ScalarType dest_dtype, int axis, "
          "int padding_align_size, "
          "bool use_2d_block, bool use_sr, bool use_rht, "
          "bool shuffle_scale=False, bool shuffle_out=False, "
          "int scale_rounding_mode=0) -> Tensor[]");
    m.def("dequantize_mxfp4(Tensor input, Tensor scale_inv, int axis, int block_size, "
          "ScalarType dest_dtype) -> Tensor");
    m.def("grouped_quantize_mxfp4_dual(Tensor input, Tensor group_lens, Tensor group_offs, "
          "ScalarType dest_dtype, "
          "bool rowwise_use_2d_block, bool rowwise_use_sr, bool rowwise_use_rht, "
          "bool colwise_use_2d_block, bool colwise_use_sr, bool colwise_use_rht, "
          "int scale_rounding_mode=0) -> Tensor[]");
    m.def("grouped_quantize_mxfp4(Tensor input, Tensor group_lens, Tensor group_offs, "
          "ScalarType dest_dtype, int axis, "
          "bool use_2d_block, bool use_sr, bool use_rht, int scale_rounding_mode=0) -> Tensor[]");

    // ********* MXFP6 Quantization (gfx950) *********
    // Registered only where the *_gfx950.cu packer was built, i.e. where gfx950 is among the
    // offload archs; check_mxfp6_support reports their absence. The outputs are AITER's packed
    // A6W6 operand and scale blobs (1-D uint8), or tilescale packs per direction (layout 1: GEMM
    // role A, 2: role B) from the allocating packers.
#ifdef BUILD_MXFP6_BACKEND
    m.def("quantize_mxfp6(Tensor input, int axis, int layout=0) -> Tensor[]");
    m.def("quantize_mxfp6_dual(Tensor input, int row_layout=0, int col_layout=0) -> Tensor[]");
#endif // BUILD_MXFP6_BACKEND

    // ********* MXFP8 Quantization *********
    m.def("quantize_mxfp8_dual(Tensor input, ScalarType dest_dtype, "
          "int padding_align_size, "
          "bool rowwise_use_2d_block, bool colwise_use_2d_block, "
          "bool shuffle_rowwise_scale=False, bool shuffle_rowwise=False, "
          "bool shuffle_colwise_scale=False, bool shuffle_colwise=False) -> Tensor[]");
    m.def("grouped_quantize_mxfp8_dual(Tensor input, Tensor group_lens, Tensor group_offs, "
          "ScalarType dest_dtype, "
          "bool rowwise_use_2d_block, bool colwise_use_2d_block, "
          "bool shuffle_rowwise_scale=False, bool shuffle_rowwise=False, "
          "bool shuffle_colwise_scale=False, bool shuffle_colwise=False) -> Tensor[]");
    m.def("grouped_quantize_mxfp8(Tensor input, Tensor group_lens, Tensor group_offs, "
          "ScalarType dest_dtype, int axis, int padding_align_size, "
          "bool use_2d_block, bool shuffle_scale=False, bool shuffle_out=False) -> Tensor[]");
    m.def("quantize_mxfp8(Tensor input, ScalarType dest_dtype, int axis, "
          "int padding_align_size, "
          "bool use_2d_block, bool shuffle_scale=False, bool shuffle_out=False) -> Tensor[]");
    m.def("dequantize_mxfp8(Tensor input, Tensor scale_inv, int axis, int block_size, "
          "ScalarType dest_dtype) -> Tensor");
    m.def("grouped_dequantize_mxfp8(Tensor input, Tensor scale_inv, Tensor group_offs, "
          "Tensor group_offs_padded, int axis, int block_size, ScalarType dest_dtype, "
          "int? total_M=None) -> Tensor");

    // ********* Shuffle *********
    m.def("shuffle_scale(Tensor scale, int[] layout) -> Tensor");
    m.def("shuffle_weight(Tensor weight, int[] layout) -> Tensor");

    // ********* Grouped Gemm *********
    m.def("ck_grouped_gemm(Tensor a, Tensor b, Tensor group_lens, Tensor group_offs, bool transA, "
          "bool transB, int? num_cu=None, bool work_steal=False, Tensor? ws_counter=None, "
          "int ws_local_per_xcd=0) -> Tensor");
    m.def("ck_grouped_gemm_variable_k(Tensor a, Tensor b, Tensor group_lens, Tensor group_offs, "
          "bool transA, bool transB, int? num_cu=None, bool work_steal=False, "
          "Tensor? ws_counter=None, int ws_local_per_xcd=0) -> Tensor");
    m.def("ck_grouped_gemm_fp8(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, "
          "Tensor group_lens, Tensor group_offs, bool transA, bool transB, "
          "ScalarType out_dtype, str granularity, int? num_cu) -> Tensor");
    m.def("ck_grouped_gemm_fp8_variable_k(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, "
          "Tensor group_lens, Tensor group_offs, bool transA, bool transB, "
          "ScalarType out_dtype, str granularity, int? num_cu) -> Tensor");
    m.def("hipblaslt_grouped_gemm(Tensor a, Tensor b, Tensor group_lens, Tensor group_offs, "
          "bool transA, bool transB, bool pre_sync,"
          "float beta=0.0, Tensor(a!)? out=None) -> Tensor");
    m.def("hipblaslt_grouped_gemm_fp8(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, "
          "Tensor group_lens, Tensor group_offs, bool transA, bool transB, "
          "ScalarType out_dtype, str granularity, bool pre_sync,"
          "float beta=0.0, Tensor(a!)? out=None) -> Tensor");
    m.def("grouped_gemm_compute_offs(Tensor group_lens) -> Tensor");

}

TORCH_LIBRARY_IMPL(primus_turbo_cpp_extension, CUDA, m) {
    // ********* Gemm *********
    m.impl("hipblaslt_gemm", hipblaslt_gemm);
    m.impl("hipblaslt_gemm_fp8", hipblaslt_gemm_fp8);
    m.impl("hipblaslt_gemm_fp4", hipblaslt_gemm_fp4);
    m.impl("ck_gemm_fp8", ck_gemm_fp8);
    m.impl("turbo_gemm_fp8", turbo_gemm_fp8);
    // ********* Quantization *********
    m.impl("quantize_fp8_tensorwise", quantize_fp8_tensorwise);
    m.impl("transpose_2d", transpose_2d);
    m.impl("dequantize_fp8_tensorwise", dequantize_fp8_tensorwise);
    m.impl("quantize_fp8_rowwise", quantize_fp8_rowwise);
    m.impl("dequantize_fp8_rowwise", dequantize_fp8_rowwise);
    m.impl("quantize_fp8_blockwise_segment_m_row_col", quantize_fp8_blockwise_segment_m_row_col);
    m.impl("quantize_fp8_blockwise_for_weight", quantize_fp8_blockwise_for_weight);

    // ********* MXFP4 Quantization *********
    m.impl("quantize_mxfp4_dual", quantize_mxfp4_dual);
    m.impl("quantize_mxfp4", quantize_mxfp4);
    m.impl("dequantize_mxfp4", dequantize_mxfp4);
    m.impl("grouped_quantize_mxfp4_dual", grouped_quantize_mxfp4_dual);
    m.impl("grouped_quantize_mxfp4", grouped_quantize_mxfp4);

    // ********* MXFP6 Quantization *********
#ifdef BUILD_MXFP6_BACKEND
    m.impl("quantize_mxfp6", quantize_mxfp6);
    m.impl("quantize_mxfp6_dual", quantize_mxfp6_dual);
#endif // BUILD_MXFP6_BACKEND

    // ********* MXFP8 Quantization *********
    m.impl("quantize_mxfp8_dual", quantize_mxfp8_dual);
    m.impl("grouped_quantize_mxfp8_dual", grouped_quantize_mxfp8_dual);
    m.impl("grouped_quantize_mxfp8", grouped_quantize_mxfp8);
    m.impl("quantize_mxfp8", quantize_mxfp8);
    m.impl("dequantize_mxfp8", dequantize_mxfp8);
    m.impl("grouped_dequantize_mxfp8", grouped_dequantize_mxfp8);

    // ********* Shuffle *********
    m.impl("shuffle_scale", shuffle_scale_impl);
    m.impl("shuffle_weight", shuffle_weight_impl);

    // ********* Grouped Gemm *********
    m.impl("ck_grouped_gemm", ck_grouped_gemm);
    m.impl("ck_grouped_gemm_variable_k", ck_grouped_gemm_variable_k);
    m.impl("ck_grouped_gemm_fp8", ck_grouped_gemm_fp8);
    m.impl("ck_grouped_gemm_fp8_variable_k", ck_grouped_gemm_fp8_variable_k);
    m.impl("grouped_gemm_compute_offs", grouped_gemm_compute_offs);
    m.impl("hipblaslt_grouped_gemm", hipblaslt_grouped_gemm);
    m.impl("hipblaslt_grouped_gemm_fp8", hipblaslt_grouped_gemm_fp8);

}

TORCH_LIBRARY_IMPL(primus_turbo_cpp_extension, Meta, m) {
    // ********* Gemm *********
    m.impl("hipblaslt_gemm", hipblaslt_gemm_meta);
    m.impl("hipblaslt_gemm_fp8", hipblaslt_gemm_fp8_meta);
    m.impl("ck_gemm_fp8", ck_gemm_fp8_meta);
    m.impl("turbo_gemm_fp8", turbo_gemm_fp8_meta);

    // ********* Quantization *********
    m.impl("quantize_fp8_tensorwise", quantize_fp8_tensorwise_meta);
    m.impl("transpose_2d", transpose_2d_meta);
    m.impl("dequantize_fp8_tensorwise", dequantize_fp8_tensorwise_meta);
    m.impl("quantize_fp8_rowwise", quantize_fp8_rowwise_meta);
    m.impl("dequantize_fp8_rowwise", dequantize_fp8_rowwise_meta);
    m.impl("quantize_fp8_blockwise_segment_m_row_col",
           quantize_fp8_blockwise_segment_m_row_col_meta);
    m.impl("quantize_fp8_blockwise_for_weight", quantize_fp8_blockwise_for_weight_meta);

    // ********* MXFP4 Quantization *********
    m.impl("quantize_mxfp4_dual", quantize_mxfp4_dual_meta);
    m.impl("quantize_mxfp4", quantize_mxfp4_meta);
    m.impl("dequantize_mxfp4", dequantize_mxfp4_meta);
    m.impl("grouped_quantize_mxfp4_dual", grouped_quantize_mxfp4_dual_meta);
    m.impl("grouped_quantize_mxfp4", grouped_quantize_mxfp4_meta);

    // ********* MXFP6 Quantization *********
#ifdef BUILD_MXFP6_BACKEND
    m.impl("quantize_mxfp6", quantize_mxfp6_meta);
    m.impl("quantize_mxfp6_dual", quantize_mxfp6_dual_meta);
#endif // BUILD_MXFP6_BACKEND

    // ********* MXFP8 Quantization *********
    m.impl("quantize_mxfp8_dual", quantize_mxfp8_dual_meta);
    m.impl("grouped_quantize_mxfp8_dual", grouped_quantize_mxfp8_dual_meta);
    m.impl("grouped_quantize_mxfp8", grouped_quantize_mxfp8_meta);
    m.impl("quantize_mxfp8", quantize_mxfp8_meta);
    m.impl("dequantize_mxfp8", dequantize_mxfp8_meta);
    m.impl("grouped_dequantize_mxfp8", grouped_dequantize_mxfp8_meta);

    // ********* Shuffle *********
    m.impl("shuffle_scale", shuffle_scale_impl_meta);
    m.impl("shuffle_weight", shuffle_weight_impl_meta);

    // ********* Grouped Gemm *********
    m.impl("ck_grouped_gemm", ck_grouped_gemm_meta);
    m.impl("ck_grouped_gemm_variable_k", ck_grouped_gemm_variable_k_meta);
    m.impl("ck_grouped_gemm_fp8", ck_grouped_gemm_fp8_meta);
    m.impl("ck_grouped_gemm_fp8_variable_k", ck_grouped_gemm_fp8_variable_k_meta);
    m.impl("grouped_gemm_compute_offs", grouped_gemm_compute_offs_meta);
    m.impl("hipblaslt_grouped_gemm", hipblaslt_grouped_gemm_meta);
    m.impl("hipblaslt_grouped_gemm_fp8", hipblaslt_grouped_gemm_fp8_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Registers the operators of Primus-Turbo with PyTorch when imported";
}

// Seeds of the MXFP4 stochastic-rounding quantizers: host state, no tensors.
TORCH_LIBRARY_IMPL(primus_turbo_cpp_extension, CompositeExplicitAutograd, m) {
    m.impl("set_sr_seed", set_sr_seed);
    m.impl("sr_next_seed", sr_next_seed);
}

/********************************************/

} // namespace primus_turbo::pytorch
