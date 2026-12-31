/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include <torch/extension.h>

#include "extensions.h"
#include "zero_collective/zero_collective.hpp"
#include "zero_collective_gemm/zero_collective_gemm.hpp"
#include "zero_ep/zero_ep.hpp"
#include "zero_gemm/zero_gemm.hpp"
#ifdef PRIMUS_TURBO_V2_SDMA_QUEUES
#include "primus_turbo/deep_ep/v2_sdma.h"
#endif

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
    m.def("quantize_mxfp6_fused_dual(Tensor input, Tensor? aux, Tensor? bias, int prologue, "
          "bool want_col_sum, int row_layout=0, int col_layout=0) -> Tensor[]");
    // Dual pack of the QK-norm + RoPE backward of a QKV projection output (d(mixed_qkv) is never
    // written): row / col blobs, the QKV bias-gradient partials, the two norm-weight partials.
    m.def("quantize_mxfp6_qk_norm_rope_bwd(Tensor input, Tensor dq, Tensor dk, Tensor dv, "
          "Tensor cos, Tensor sin, Tensor wq, Tensor wk, Tensor rstd_q, Tensor rstd_k, "
          "bool want_col_sum, int row_layout=0, int col_layout=0, bool rotary_interleaved=True) "
          "-> Tensor[]");
    // Dual pack of input * gate[row % B] (sbhd) or gate[row / S] (bshd) (a gated residual's
    // gradient; the product is never written): row / col blobs and the column-sum partials of the
    // product.
    m.def("quantize_mxfp6_gate_mul(Tensor input, Tensor gate, bool want_col_sum, int row_layout=0, "
          "int col_layout=0, bool bshd=False) -> Tensor[]");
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

    // ********* Weight de-oscillation *********
    m.def("weight_deosc_qdq(Tensor(a!) master, Tensor(b!) previous, Tensor(c!) previous_qdq, "
          "Tensor(d!) dist, Tensor(e!) dist_qdq, int rows, int cols, int start, "
          "int scale_rounding_mode, bool seed, bool close, float ratio_threshold, float eps, "
          "Tensor(f!)? reset_count=None, bool grouped=False) -> ()");
    m.def("weight_deosc_update(Tensor current, Tensor current_qdq, Tensor previous, "
          "Tensor previous_qdq, Tensor(a!) dist, Tensor(b!) dist_qdq) -> ()");
    m.def("weight_deosc_close(Tensor(a!) master, Tensor(b!) previous, Tensor current_qdq, "
          "Tensor(c!) dist, Tensor(d!) dist_qdq, float ratio_threshold, float eps, "
          "Tensor(e!)? reset_count=None) -> ()");

    // ********* Permute (MoE token (un)permute) *********
    m.def("permute_preprocessing(Tensor expert_map, int num_local_experts, int num_topk, "
          "int pad_multiple, int num_permuted_tokens, int probs_topk_stride=0) "
          "-> (Tensor, Tensor, Tensor, Tensor)");
    m.def("permute(Tensor tokens, Tensor output_tokens, Tensor? scaling_factor, "
          "Tensor? output_scaling_factor, Tensor? probs, Tensor? output_probs, "
          "Tensor row_id_map, Tensor? num_dispatched_token_tensor, "
          "int pad_multiple, int num_local_experts, int hidden_size, int scales_per_token, "
          "bool use_fp8, bool with_probs, int num_permuted_token, "
          "int probs_stride=0, int num_dispatched_tokens_default=0) -> ()");
    m.def("unpermute(Tensor permuted_tokens, Tensor output_tokens, "
          "Tensor? permuted_probs, Tensor? output_probs, Tensor row_id_map, "
          "Tensor? num_dispatched_tokens_tensor, int num_local_experts, int hidden_size, "
          "bool with_probs, int probs_stride=0, int num_dispatched_tokens_default=0) -> ()");
    m.def("permute_routed_amax(Tensor tokens, Tensor row_id_map, "
          "Tensor? num_dispatched_token_tensor, int num_local_experts, "
          "int num_dispatched_tokens_default=0) -> Tensor");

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

    // ********* HipKittens attention (gfx950) *********
    // Registered only where the *_gfx950.cu kernels were built, i.e. where gfx950 is among the
    // offload archs; hipkittens_attn_supported_impl reports their absence rather than letting the
    // op lookup fail. Even then they are only functional ON gfx950 -- the kernel bodies are guarded
    // on __gfx950__ and the Python layer refuses any other device before launch. The kernels
    // write through their outputs, so these are mutating and return nothing.
#ifdef BUILD_HIPKITTENS_BACKEND
    m.def("hk_attn_fwd_d64(Tensor q, Tensor k, Tensor v, Tensor(a!) o, Tensor(b!) lse, int Sq, "
          "int Skv, int B, int Hq, int Hkv, int window_left, float softmax_scale) -> ()");
    m.def("hk_attn_fwd_d128(Tensor q, Tensor k, Tensor v, Tensor(a!) o, Tensor(b!) lse, int Sq, "
          "int Skv, int B, int Hq, int Hkv, int window_left, float softmax_scale) -> ()");
    m.def("hk_attn_bwd_d64(Tensor q, Tensor k, Tensor v, Tensor o, Tensor dO, Tensor(a!) dq, "
          "Tensor(b!) dk, Tensor(c!) dv, Tensor lse, Tensor(d!) delta, Tensor(e!) lneg, "
          "Tensor(f!) wsk, Tensor(g!) wsv, int Sq, int Skv, int B, int Hq, int Hkv, "
          "int window_left, float softmax_scale, int n_split_req) -> ()");
    m.def("hk_attn_bwd_d128(Tensor q, Tensor k, Tensor v, Tensor o, Tensor dO, Tensor(a!) dq, "
          "Tensor(b!) dk, Tensor(c!) dv, Tensor lse, Tensor(d!) delta, Tensor(e!) lneg, "
          "Tensor(f!) wsk, Tensor(g!) wsv, int Sq, int Skv, int B, int Hq, int Hkv, "
          "int window_left, float softmax_scale, int n_split_req) -> ()");
    m.def("hk_attn_bwd_fused_d64(Tensor q, Tensor k, Tensor v, Tensor o, Tensor dO, "
          "Tensor(a!) dq, Tensor(b!) dk, Tensor(c!) dv, Tensor(d!) ws, Tensor lse, "
          "Tensor(e!) delta, int Sq, int Skv, int B, int Hq, int Hkv, int window_left, "
          "float softmax_scale) -> ()");
    m.def("hk_attn_bwd_fused_d128(Tensor q, Tensor k, Tensor v, Tensor o, Tensor dO, "
          "Tensor(a!) dq, Tensor(b!) dk, Tensor(c!) dv, Tensor(d!) ws, Tensor lse, "
          "Tensor(e!) delta, int Sq, int Skv, int B, int Hq, int Hkv, int window_left, "
          "float softmax_scale) -> ()");
    m.def("hk_attn_dkdv_head_split(int head_dim, int Sq, int Skv, int B, int Hq, int Hkv, "
          "int window_left) -> int");
    m.def("hk_attn_block_sizes(int head_dim) -> int[]");
#endif // BUILD_HIPKITTENS_BACKEND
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
    m.impl("quantize_mxfp6_fused_dual", quantize_mxfp6_fused_dual);
    m.impl("quantize_mxfp6_qk_norm_rope_bwd", quantize_mxfp6_qk_norm_rope_bwd);
    m.impl("quantize_mxfp6_gate_mul", quantize_mxfp6_gate_mul);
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

    // ********* Weight de-oscillation *********
    m.impl("weight_deosc_update", weight_deosc_update);
    m.impl("weight_deosc_qdq", weight_deosc_qdq);
    m.impl("weight_deosc_close", weight_deosc_close);

    // ********* Permute *********
    m.impl("permute_preprocessing", permute_preprocessing);
    m.impl("permute", permute);
    m.impl("unpermute", unpermute);
    m.impl("permute_routed_amax", permute_routed_amax);

    // ********* Grouped Gemm *********
    m.impl("ck_grouped_gemm", ck_grouped_gemm);
    m.impl("ck_grouped_gemm_variable_k", ck_grouped_gemm_variable_k);
    m.impl("ck_grouped_gemm_fp8", ck_grouped_gemm_fp8);
    m.impl("ck_grouped_gemm_fp8_variable_k", ck_grouped_gemm_fp8_variable_k);
    m.impl("grouped_gemm_compute_offs", grouped_gemm_compute_offs);
    m.impl("hipblaslt_grouped_gemm", hipblaslt_grouped_gemm);
    m.impl("hipblaslt_grouped_gemm_fp8", hipblaslt_grouped_gemm_fp8);

    // ********* HipKittens attention (gfx950) *********
#ifdef BUILD_HIPKITTENS_BACKEND
    m.impl("hk_attn_fwd_d64", hk_attn_fwd_d64);
    m.impl("hk_attn_fwd_d128", hk_attn_fwd_d128);
    m.impl("hk_attn_bwd_d64", hk_attn_bwd_d64);
    m.impl("hk_attn_bwd_d128", hk_attn_bwd_d128);
    m.impl("hk_attn_bwd_fused_d64", hk_attn_bwd_fused_d64);
    m.impl("hk_attn_bwd_fused_d128", hk_attn_bwd_fused_d128);
#endif // BUILD_HIPKITTENS_BACKEND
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
    m.impl("quantize_mxfp6_fused_dual", quantize_mxfp6_fused_dual_meta);
    m.impl("quantize_mxfp6_qk_norm_rope_bwd", quantize_mxfp6_qk_norm_rope_bwd_meta);
    m.impl("quantize_mxfp6_gate_mul", quantize_mxfp6_gate_mul_meta);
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

    // ********* Weight de-oscillation *********
    m.impl("weight_deosc_update", weight_deosc_update_meta);
    m.impl("weight_deosc_qdq", weight_deosc_qdq_meta);
    m.impl("weight_deosc_close", weight_deosc_close_meta);

    // ********* Permute *********
    m.impl("permute_preprocessing", permute_preprocessing_meta);
    m.impl("permute", permute_meta);
    m.impl("unpermute", unpermute_meta);
    m.impl("permute_routed_amax", permute_routed_amax_meta);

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
    // ********* DeepEP *********
    auto deep_ep_module =
        m.def_submodule("deep_ep", "DeepEP: an efficient expert-parallel communication library");
    pybind11::class_<primus_turbo::deep_ep::Config>(deep_ep_module, "Config")
        .def(pybind11::init<int, int, int, int, int>(), py::arg("num_sms") = DEFAULT_NUM_CU,
             py::arg("num_max_nvl_chunked_send_tokens")  = DEFAULT_NUM_MAX_XGMI_CHUNKED_SEND_TOKENS,
             py::arg("num_max_nvl_chunked_recv_tokens")  = DEFAULT_NUM_MAX_XGMI_CHUNKED_RECV_TOKENS,
             py::arg("num_max_rdma_chunked_send_tokens") = DEFAULT_NUM_MAX_RDMA_CHUNKED_SEND_TOKENS,
             py::arg("num_max_rdma_chunked_recv_tokens") = DEFAULT_NUM_MAX_RDMA_CHUNKED_RECV_TOKENS)
        // Readable from Python: the FlyDSL intranode backend launches its kernels from there.
        .def_readonly("num_sms", &primus_turbo::deep_ep::Config::num_sms)
        .def_readonly("num_max_nvl_chunked_send_tokens",
                      &primus_turbo::deep_ep::Config::num_max_nvl_chunked_send_tokens)
        .def_readonly("num_max_nvl_chunked_recv_tokens",
                      &primus_turbo::deep_ep::Config::num_max_nvl_chunked_recv_tokens)
        .def_readonly("num_max_rdma_chunked_send_tokens",
                      &primus_turbo::deep_ep::Config::num_max_rdma_chunked_send_tokens)
        .def_readonly("num_max_rdma_chunked_recv_tokens",
                      &primus_turbo::deep_ep::Config::num_max_rdma_chunked_recv_tokens)
        .def("get_nvl_buffer_size_hint", &primus_turbo::deep_ep::Config::get_nvl_buffer_size_hint)
        .def("get_rdma_buffer_size_hint",
             &primus_turbo::deep_ep::Config::get_rdma_buffer_size_hint);

    deep_ep_module.def("get_low_latency_rdma_size_hint",
                       &primus_turbo::deep_ep::get_low_latency_rdma_size_hint);

    pybind11::class_<deep_ep::EventHandle>(deep_ep_module, "EventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &deep_ep::EventHandle::current_stream_wait);

    pybind11::class_<deep_ep::Buffer>(deep_ep_module, "Buffer")
        .def(pybind11::init<int, int, int64_t, int64_t, bool, bool>())
        .def("is_available", &deep_ep::Buffer::is_available)
        .def("get_num_rdma_ranks", &deep_ep::Buffer::get_num_rdma_ranks)
        .def("get_rdma_rank", &deep_ep::Buffer::get_rdma_rank)
        .def("get_root_rdma_rank", &deep_ep::Buffer::get_root_rdma_rank)
        .def("get_local_device_id", &deep_ep::Buffer::get_local_device_id)
        .def("get_local_ipc_handle", &deep_ep::Buffer::get_local_ipc_handle)
        .def("get_local_nvshmem_unique_id", &deep_ep::Buffer::get_local_nvshmem_unique_id)
        .def("get_local_buffer_tensor", &deep_ep::Buffer::get_local_buffer_tensor)
        .def("get_comm_stream", &deep_ep::Buffer::get_comm_stream)
        .def("sync", &deep_ep::Buffer::sync)
        .def("destroy", &deep_ep::Buffer::destroy)
        .def("get_dispatch_layout", &deep_ep::Buffer::get_dispatch_layout)
        .def("intranode_dispatch", &deep_ep::Buffer::intranode_dispatch)
        .def("intranode_combine", &deep_ep::Buffer::intranode_combine)
        .def("internode_dispatch", &deep_ep::Buffer::internode_dispatch)
        .def("internode_combine", &deep_ep::Buffer::internode_combine)
        .def("clean_low_latency_buffer", &deep_ep::Buffer::clean_low_latency_buffer)
        .def("low_latency_dispatch", &deep_ep::Buffer::low_latency_dispatch)
        .def("low_latency_combine", &deep_ep::Buffer::low_latency_combine)
        .def("get_next_low_latency_combine_buffer",
             &deep_ep::Buffer::get_next_low_latency_combine_buffer);

#ifdef BUILD_ZERO_BACKEND
    // ********* ZeroEP (SDMA expert-parallel dispatch) *********
    auto zero_ep_module =
        m.def_submodule("zero_ep", "ZeroEP: MoE dispatch over user-mode SDMA queues");
    pybind11::class_<zero_ep::Engine>(zero_ep_module, "Engine")
        .def(pybind11::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            const std::vector<int64_t> &, const std::vector<int64_t> &, int64_t,
                            const std::vector<int64_t> &, const std::string &>())
        .def("add_routing_buffers", &zero_ep::Engine::add_routing_buffers)
        .def("add_staging_buffers", &zero_ep::Engine::add_staging_buffers)
        .def("reset_staging_buffers", &zero_ep::Engine::reset_staging_buffers)
        .def("num_routing_buffers", &zero_ep::Engine::num_routing_buffers)
        .def("num_staging_buffers", &zero_ep::Engine::num_staging_buffers)
        .def("dispatch", &zero_ep::Engine::dispatch, pybind11::arg("x"), pybind11::arg("topk_idx"),
             pybind11::arg("probs"), pybind11::arg("epoch"), pybind11::arg("rbuf"),
             pybind11::arg("rgen"), pybind11::arg("sbuf"), pybind11::arg("sgen"),
             pybind11::arg("chunks") = 0)
        .def("replay", &zero_ep::Engine::replay, pybind11::arg("x"), pybind11::arg("epoch"),
             pybind11::arg("route_epoch"), pybind11::arg("rbuf"), pybind11::arg("rgen"),
             pybind11::arg("sbuf"), pybind11::arg("sgen"), pybind11::arg("chunks") = 0,
             pybind11::arg("cu_local") = true)
        .def("wait", &zero_ep::Engine::wait)
        .def("received_rows", &zero_ep::Engine::received_rows)
        .def("permuted_probs", &zero_ep::Engine::permuted_probs)
        .def("combine_post", &zero_ep::Engine::combine_post)
        .def("combine_final", &zero_ep::Engine::combine_final)
        .def("placed_layout", &zero_ep::Engine::placed_layout)
        .def("placed_join", &zero_ep::Engine::placed_join)
        .def("set_slot_buffers", &zero_ep::Engine::set_slot_buffers)
        .def("placed_combine_post", &zero_ep::Engine::placed_combine_post)
        .def("placed_combine_final", &zero_ep::Engine::placed_combine_final)
        .def("release", &zero_ep::Engine::release)
        .def("overflow_flag", &zero_ep::Engine::overflow_flag)
        .def("destroy", &zero_ep::Engine::destroy)
        .def_static("routing_buffer_bytes", &zero_ep::Engine::routing_buffer_bytes)
        .def_static("staging_signal_bytes", &zero_ep::Engine::staging_signal_bytes)
        .def_static("combine_ctrl_bytes", &zero_ep::Engine::combine_ctrl_bytes)
        .def_static("staging_chunk_offset", &zero_ep::Engine::staging_chunk_offset)
        .def_static("max_chunks", &zero_ep::Engine::max_chunks)
        .def_static("max_queues", &zero_ep::Engine::max_queues)
        .def_static("kfd_node", &zero_ep::Engine::kfd_node)
        .def_static("arch", &zero_ep::Engine::arch)
        .def_static("rows_uncached", &zero_ep::Engine::rows_uncached)
        .def_static("lane_queues", &zero_ep::Engine::lane_queues);

    // ********* Zero* SDMA collectives (device-issued SDMA pushes) *********
    auto zero_collective_module =
        m.def_submodule("zero_collective", "Zero* collectives: SDMA pushes posted by the GPU");
    pybind11::class_<zero_collective::Poster>(zero_collective_module, "Poster")
        .def(pybind11::init<const std::string &, int64_t, int64_t>(), pybind11::arg("owner"),
             pybind11::arg("num_queues"), pybind11::arg("first_engine") = 0)
        .def(pybind11::init<const std::string &, const std::vector<int64_t> &>(),
             pybind11::arg("owner"), pybind11::arg("engines"))
        .def("post", &zero_collective::Poster::post)
        .def("post_pieces", &zero_collective::Poster::post_pieces, pybind11::arg("chunks"),
             pybind11::arg("chunk_bytes"), pybind11::arg("srcs"), pybind11::arg("dsts"),
             pybind11::arg("flags"), pybind11::arg("polls"), pybind11::arg("poll_ref"),
             pybind11::arg("poll_ge"), pybind11::arg("flag_value"), pybind11::arg("blocks") = 0,
             pybind11::arg("order_rot") = std::vector<int64_t>{}, pybind11::arg("defer") = false,
             pybind11::arg("pair")  = static_cast<zero_collective::Poster *>(nullptr),
             pybind11::arg("chain") = false, pybind11::arg("signal") = true,
             pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
             pybind11::arg("epoch_floor") = 0)
        .def("post_xfers", &zero_collective::Poster::post_xfers, pybind11::arg("chunks"),
             pybind11::arg("xfers"), pybind11::arg("poll_ref"), pybind11::arg("poll_ge"),
             pybind11::arg("flag_value"), pybind11::arg("defer") = false,
             pybind11::arg("pair")       = static_cast<zero_collective::Poster *>(nullptr),
             pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
             pybind11::arg("epoch_floor") = 0)
        .def("join", &zero_collective::Poster::join)
        .def("queue_state", &zero_collective::Poster::queue_state)
        .def("num_queues", &zero_collective::Poster::num_queues)
        .def("destroy", &zero_collective::Poster::destroy);
    zero_collective_module.def("arch", &zero_collective::arch);
    zero_collective_module.def("max_copy_bytes", &zero_collective::max_copy_bytes);
    zero_collective_module.def("kfd_node", &zero_collective::kfd_node, pybind11::arg("device"));
    zero_collective_module.def("link_engine", &zero_collective::link_engine, pybind11::arg("node"),
                               pybind11::arg("peer"));
    zero_collective_module.def("num_engines", &zero_collective::num_engines, pybind11::arg("node"));
    zero_collective_module.def("lane_queues", &zero_collective::lane_queues,
                               pybind11::arg("owner"));
    zero_collective_module.def(
        "reduce", &zero_collective::reduce, pybind11::arg("own"), pybind11::arg("bank"),
        pybind11::arg("out"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("slot_bytes"), pybind11::arg("num_ranks"), pybind11::arg("rank"),
        pybind11::arg("chunks"), pybind11::arg("num_blocks"), pybind11::arg("epoch_word") = 0,
        pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0,
        pybind11::arg("done") = 0, pybind11::arg("tiles") = 0);
    zero_collective_module.def("join_call", &zero_collective::join_call, pybind11::arg("posters"),
                               pybind11::arg("epoch_word"), pybind11::arg("epoch_floor"),
                               pybind11::arg("counters"), pybind11::arg("counts"));

    // ********* Zero GEMM *********
    auto zero_gemm_module =
        m.def_submodule("zero_gemm", "Zero GEMM tile: plain and weight-gradient GEMMs");
    zero_gemm_module.def("gemm_tiles", &zero_gemm::gemm_tiles);
    zero_gemm_module.def("gemm", &zero_gemm::gemm, pybind11::arg("a"), pybind11::arg("b"),
                         pybind11::arg("c"), pybind11::arg("tile"));
    zero_gemm_module.def("gemm_wgrad", &zero_gemm::gemm_wgrad, pybind11::arg("a"),
                         pybind11::arg("b"), pybind11::arg("dw"), pybind11::arg("split"),
                         pybind11::arg("workspace"), pybind11::arg("counters"),
                         pybind11::arg("segments") = std::vector<int64_t>{});

    // ********* Zero collective GEMMs (GEMM tiles fused with the SDMA pushes) *********
    auto zero_collective_gemm_module =
        m.def_submodule("zero_collective_gemm", "Zero collective GEMMs: AG/RS/A2A fused with GEMM");
    zero_collective_gemm_module.def(
        "ag_gemm", &zero_collective_gemm::ag_gemm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("seg_swizzle"), pybind11::arg("tile"), pybind11::arg("epoch_word") = 0,
        pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0);
    zero_collective_gemm_module.def(
        "gemm_rs", &zero_collective_gemm::gemm_rs, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("stage"), pybind11::arg("bank"), pybind11::arg("flags"),
        pybind11::arg("counters"), pybind11::arg("epoch"), pybind11::arg("num_ranks"),
        pybind11::arg("rank"), pybind11::arg("chunks"), pybind11::arg("tile"),
        pybind11::arg("first_tile") = 0, pybind11::arg("num_tiles") = 0,
        pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
        pybind11::arg("epoch_floor") = 0);
    zero_collective_gemm_module.def(
        "a2a_gemm", &zero_collective_gemm::a2a_gemm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("stagger"), pybind11::arg("tile"), pybind11::arg("epoch_word") = 0,
        pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0);
    zero_collective_gemm_module.def(
        "gemm_a2a", &zero_collective_gemm::gemm_a2a, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("stage"), pybind11::arg("counters"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("tile"), pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
        pybind11::arg("epoch_floor") = 0);
#endif

#ifdef PRIMUS_TURBO_V2_SDMA_QUEUES
    // ********* SDMA queues of the FlyDSL DeepEP V2 kernels *********
    auto v2_sdma_module =
        m.def_submodule("deep_ep_v2_sdma",
                        "Per-device user-mode SDMA queues driven by the FlyDSL DeepEP V2 kernels");
    using primus_turbo::deep_ep::v2_sdma::QueuePool;
    pybind11::class_<QueuePool, std::shared_ptr<QueuePool>>(v2_sdma_module, "QueuePool")
        .def_readonly("device_queues", &QueuePool::device_queues)
        .def_readonly("num_queues", &QueuePool::num_queues)
        .def_readonly("ring_bytes", &QueuePool::ring_bytes)
        .def_readonly("engines", &QueuePool::engines);
    v2_sdma_module.def("kfd_node", &primus_turbo::deep_ep::v2_sdma::kfd_node,
                       pybind11::arg("device"));
    v2_sdma_module.def(
        "queue_pool",
        [](int device, const std::vector<int> &peer_nodes) {
            return std::const_pointer_cast<QueuePool>(
                primus_turbo::deep_ep::v2_sdma::queue_pool(device, peer_nodes));
        },
        pybind11::arg("device"), pybind11::arg("peer_nodes"));
#endif

    // ********* Runtime *********
    auto runtime_module = m.def_submodule("runtime", "Runtime utilities");
    runtime_module.def("create_stream_with_cu_masks", &create_stream_with_cu_masks);
    runtime_module.def("destroy_stream", &destroy_stream);

    // ********* ODC rocSHMEM distributed backends *********
#ifndef DISABLE_ROCSHMEM
    register_odc_rocshmem_host(m);
    register_odc_rocshmem_gda(m);
#endif
}

// Seeds of the MXFP4 stochastic-rounding quantizers: host state, no tensors.
TORCH_LIBRARY_IMPL(primus_turbo_cpp_extension, CompositeExplicitAutograd, m) {
    m.impl("set_sr_seed", set_sr_seed);
    m.impl("sr_next_seed", sr_next_seed);
}

// Shape-only HipKittens queries: no tensors, so they answer the same on any device and do not
// belong on a device-specific key.
#ifdef BUILD_HIPKITTENS_BACKEND
TORCH_LIBRARY_IMPL(primus_turbo_cpp_extension, CompositeExplicitAutograd, m) {
    m.impl("hk_attn_dkdv_head_split", hk_attn_dkdv_head_split);
    m.impl("hk_attn_block_sizes", hk_attn_block_sizes);
}
#endif // BUILD_HIPKITTENS_BACKEND

/********************************************/

} // namespace primus_turbo::pytorch
