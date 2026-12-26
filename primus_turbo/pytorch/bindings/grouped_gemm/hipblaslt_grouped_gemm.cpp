/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <mutex>

#include "hipblaslt_gemm.h"
#include "hipblaslt_grouped_gemm.h"
#include "primus_turbo/pytorch/bindings/extensions.h"
#include "primus_turbo/pytorch/bindings/type_traits.h"

namespace primus_turbo::pytorch {

inline at::Tensor resolve_grouped_gemm_out(const c10::optional<at::Tensor> &out,
                                           const std::vector<int64_t>      &c_shape,
                                           const at::TensorOptions &options, const double beta) {
    if (!out.has_value()) {
        PRIMUS_TURBO_CHECK(beta == 0.0, "beta != 0 requires an `out` Tensor to accumulate into.");
        return at::empty(c_shape, options);
    }

    const at::Tensor &c = out.value();
    PRIMUS_TURBO_CHECK(c.is_contiguous(), "out must be contiguous");
    PRIMUS_TURBO_CHECK(is_floating_point_dtype(c.scalar_type()),
                       "out must be a fp16/bf16/fp32 Tensor.");
    PRIMUS_TURBO_CHECK(c.sizes().vec() == c_shape, "out shape mismatch");
    return c;
}

inline HipblasltGroupedGemmParams
make_hipblaslt_grouped_gemm_params(const at::Tensor &a, const at::Tensor &b, at::Tensor &c,
                                   const at::Tensor &group_lens, const at::Tensor &group_offs,
                                   bool transA, bool transB, at::Tensor workspace) {
    HipblasltGroupedGemmParams params;

    params.a_ptr   = reinterpret_cast<void *>(a.data_ptr());
    params.a_type  = get_hipblaslt_dtype(a.scalar_type());
    params.a_shape = a.sizes().vec();

    params.b_ptr   = reinterpret_cast<void *>(b.data_ptr());
    params.b_type  = get_hipblaslt_dtype(b.scalar_type());
    params.b_shape = b.sizes().vec();

    params.c_ptr   = reinterpret_cast<void *>(c.data_ptr());
    params.c_type  = get_hipblaslt_dtype(c.scalar_type());
    params.c_shape = c.sizes().vec();

    params.group_lens_ptr = reinterpret_cast<const int64_t *>(group_lens.data_ptr());
    params.group_offs_ptr = reinterpret_cast<const int64_t *>(group_offs.data_ptr());
    params.transA         = transA;
    params.transB         = transB;
    params.group_num      = group_lens.numel();
    params.stream         = at::cuda::getCurrentCUDAStream();
    params.workspace      = workspace.data_ptr();
    params.handle         = at::cuda::getCurrentCUDABlasLtHandle();
    return params;
}

inline HipblasltGroupedGemmParams make_hipblaslt_grouped_gemm_fp8_params(
    const at::Tensor &a, const at::Tensor &b, at::Tensor &c, const at::Tensor &a_scales,
    const at::Tensor &b_scales, const at::Tensor &group_lens, const at::Tensor &group_offs,
    bool transA, bool transB, hipblasLtMatmulMatrixScale_t scale_mode, at::Tensor workspace) {
    HipblasltGroupedGemmParams params;

    params.a_ptr       = reinterpret_cast<const void *>(a.data_ptr());
    params.a_scale_ptr = reinterpret_cast<const void *>(a_scales.data_ptr());
    params.a_type      = get_hipblaslt_dtype(a.scalar_type());
    params.a_shape     = a.sizes().vec();

    params.b_ptr       = reinterpret_cast<const void *>(b.data_ptr());
    params.b_scale_ptr = reinterpret_cast<const void *>(b_scales.data_ptr());
    params.b_type      = get_hipblaslt_dtype(b.scalar_type());
    params.b_shape     = b.sizes().vec();

    params.c_ptr   = reinterpret_cast<void *>(c.data_ptr());
    params.c_type  = get_hipblaslt_dtype(c.scalar_type());
    params.c_shape = c.sizes().vec();

    params.group_lens_ptr = reinterpret_cast<const int64_t *>(group_lens.data_ptr());
    params.group_offs_ptr = reinterpret_cast<const int64_t *>(group_offs.data_ptr());
    params.transA         = transA;
    params.transB         = transB;
    params.group_num      = group_lens.numel();
    params.stream         = at::cuda::getCurrentCUDAStream();
    params.workspace      = workspace.data_ptr();

    params.use_low_precision = true;

    params.handle     = at::cuda::getCurrentCUDABlasLtHandle();
    params.scale_mode = scale_mode;

    return params;
}

at::Tensor hipblaslt_grouped_gemm(at::Tensor &a, at::Tensor &b, at::Tensor &group_lens,
                                  at::Tensor &group_offs, const bool transA, const bool transB,
                                  const bool pre_sync, const double beta,
                                  c10::optional<at::Tensor> out) {
    // Check
    PRIMUS_TURBO_CHECK(is_16bit_floating_point_dtype(a.scalar_type()),
                       "hipblaslt_grouped_gemm only supports float16 and bfloat16");
    PRIMUS_TURBO_CHECK(is_16bit_floating_point_dtype(b.scalar_type()),
                       "hipblaslt_grouped_gemm only supports float16 and bfloat16");
    PRIMUS_TURBO_CHECK(group_lens.scalar_type() == at::kLong);
    PRIMUS_TURBO_CHECK(group_offs.scalar_type() == at::kLong);
    PRIMUS_TURBO_CHECK(a.scalar_type() == b.scalar_type(), "a and b dtype mismatch");

    // Create output tensor
    std::vector<int64_t> c_shape;
    if (transA) {
        const int64_t bs = group_lens.numel();
        const int64_t m  = a.size(1);
        const int64_t n  = transB ? b.size(0) : b.size(1);
        c_shape          = {bs, m, n};
    } else {
        const int64_t m = a.size(0);
        const int64_t n = transB ? b.size(1) : b.size(2);
        c_shape         = {m, n};
    }
    at::Tensor c = resolve_grouped_gemm_out(out, c_shape, a.options(), beta);

    const int64_t workspace_size = primus_turbo::get_hipblaslt_grouped_gemm_workspace_size();
    at::Tensor    workspace =
        at::empty({workspace_size}, at::TensorOptions().dtype(at::kByte).device(a.device()));

    auto params = make_hipblaslt_grouped_gemm_params(a, b, c, group_lens, group_offs, transA,
                                                     transB, workspace);
    params.beta = static_cast<float>(beta);
    primus_turbo::hipblaslt_grouped_gemm(params, pre_sync);
    return c;
}

at::Tensor hipblaslt_grouped_gemm_fp8(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales,
                                      at::Tensor &b_scales, at::Tensor &group_lens,
                                      at::Tensor &group_offs, const bool transA, const bool transB,
                                      at::ScalarType out_dtype, const std::string &granularity,
                                      const bool pre_sync, const double beta,
                                      c10::optional<at::Tensor> out) {
    // Check
    PRIMUS_TURBO_CHECK(is_8bit_floating_point_dtype(a.scalar_type()));
    PRIMUS_TURBO_CHECK(is_8bit_floating_point_dtype(b.scalar_type()));
    PRIMUS_TURBO_CHECK(group_lens.scalar_type() == at::kLong);
    PRIMUS_TURBO_CHECK(group_offs.scalar_type() == at::kLong);
    PRIMUS_TURBO_CHECK(out_dtype == at::kBFloat16 || out_dtype == at::kHalf,
                       "out_dtype must be kBFloat16 or kHalf");
    PRIMUS_TURBO_CHECK(granularity == "TENSORWISE", "granularity must be 'TENSORWISE'");

    // Scale mode
    hipblasLtMatmulMatrixScale_t scale_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_END;
    if (granularity == "TENSORWISE") {
        scale_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    } else {
        PRIMUS_TURBO_ERROR("Invalid granularity.");
    }

    // Create output tensor
    std::vector<int64_t> c_shape;
    if (transA) {
        const int64_t bs = group_lens.numel();
        const int64_t m  = a.size(1);
        const int64_t n  = transB ? b.size(0) : b.size(1);
        c_shape          = {bs, m, n};
    } else {
        const int64_t m = a.size(0);
        const int64_t n = transB ? b.size(1) : b.size(2);
        c_shape         = {m, n};
    }
    at::Tensor c = resolve_grouped_gemm_out(out, c_shape, a.options().dtype(out_dtype), beta);

    const int64_t workspace_size = primus_turbo::get_hipblaslt_grouped_gemm_workspace_size();
    at::Tensor    workspace =
        at::empty({workspace_size}, at::TensorOptions().dtype(at::kByte).device(a.device()));

    auto params = make_hipblaslt_grouped_gemm_fp8_params(
        a, b, c, a_scales, b_scales, group_lens, group_offs, transA, transB, scale_mode, workspace);
    params.beta = static_cast<float>(beta);
    primus_turbo::hipblaslt_grouped_gemm(params, pre_sync);

    return c;
}

} // namespace primus_turbo::pytorch
