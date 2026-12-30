/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "../extensions.h"
#include "../type_traits.h"
#include "arch.h"
#include "ck_gemm_fp8.h"

namespace primus_turbo::pytorch {

#ifdef BUILD_CK_BACKEND

template <typename AType, typename BType, typename CType, typename ACCType>
inline CKGemmFP8Params<AType, BType, CType, ACCType>
make_ck_gemm_fp8_params(const at::Tensor &a, const at::Tensor &b, at::Tensor &c,
                        const at::Tensor &a_scales, const at::Tensor &b_scales, bool transA,
                        bool transB, int32_t m, int32_t n, int32_t k, hipStream_t stream,
                        const std::string &tile) {
    CKGemmFP8Params<AType, BType, CType, ACCType> params;
    params.a_ptr  = reinterpret_cast<const AType *>(a.data_ptr());
    params.b_ptr  = reinterpret_cast<const BType *>(b.data_ptr());
    params.c_ptr  = reinterpret_cast<CType *>(c.data_ptr());
    params.aq_ptr = reinterpret_cast<const ACCType *>(a_scales.data_ptr());
    params.bq_ptr = reinterpret_cast<const ACCType *>(b_scales.data_ptr());
    params.transA = transA;
    params.transB = transB;
    params.m      = m;
    params.n      = n;
    params.k      = k;
    params.stream = stream;
    params.tile   = tile;
    return params;
}

at::Tensor ck_gemm_fp8(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales, at::Tensor &b_scales,
                       const bool transA, const bool transB, at::ScalarType out_dtype,
                       const std::string &granularity, const std::string &tile,
                       c10::optional<at::Tensor> out) {

    // Check
    PRIMUS_TURBO_CHECK(is_8bit_floating_point_dtype(a.scalar_type()));
    PRIMUS_TURBO_CHECK(is_8bit_floating_point_dtype(b.scalar_type()));
    PRIMUS_TURBO_CHECK(out_dtype == at::kBFloat16 || out_dtype == at::kHalf,
                       "out_dtype must be kBFloat16 or kHalf");
    PRIMUS_TURBO_CHECK(granularity == "TENSORWISE" || granularity == "ROWWISE" ||
                           granularity == "BLOCKWISE",
                       "granularity must be 'TENSORWISE', 'ROWWISE', or 'BLOCKWISE'");

    // Determine output tensor size based on transA and transB
    const int64_t m = transA ? a.size(1) : a.size(0);
    const int64_t k = transA ? a.size(0) : a.size(1);
    const int64_t n = transB ? b.size(0) : b.size(1);

    // For NT or NN layouts, k must be aligned to 128
    if (!transA) {
        PRIMUS_TURBO_CHECK(k % 32 == 0,
                           "For NT or NN layout, k must be a multiple of 32, got k=", k);
    }

    // For BLOCKWISE (ABQuantGrouped), NN and NT layout, k and n must be a multiple of 128
    if (granularity == "BLOCKWISE" && !transA) {
        PRIMUS_TURBO_CHECK(k % 128 == 0,
                           "For BLOCKWISE granularity, k must be a multiple of 128, got k=", k);
        PRIMUS_TURBO_CHECK(n % 128 == 0,
                           "For BLOCKWISE granularity, n must be a multiple of 128, got n=", n);
    }

    if (granularity == "BLOCKWISE") {
        // The ABQuant CompV3 pipeline, built with its default HasHotLoop / TailNum variant,
        // computes at least two K tiles of 128: with a single K tile the second one is out of
        // range and the result is wrong.
        PRIMUS_TURBO_CHECK(k > 128,
                           "For BLOCKWISE granularity, k must be greater than 128, got k=", k);
        a_scales = transA ? a_scales.transpose(-1, -2) : a_scales;
        b_scales = !transB ? b_scales.transpose(-1, -2) : b_scales;
    }

    at::Tensor aq_tensor = a_scales.contiguous();
    at::Tensor bq_tensor = b_scales.contiguous();
    at::Tensor c         = ck_output(out, {m, n}, out_dtype);
    auto       stream    = at::cuda::getCurrentCUDAStream();

    TORCH_SCALAR_TYPE_TO_CK_TILE_TYPE_SWITCH_F16(
        out_dtype, CType,
        TORCH_SCALAR_TYPE_TO_CK_TILE_TYPE_SWITCH_F8(
            a.scalar_type(), AType,
            TORCH_SCALAR_TYPE_TO_CK_TILE_TYPE_SWITCH_F8(
                b.scalar_type(), BType,
                auto params = CKGemmFP8Params<AType, BType, CType, float>(
                    static_cast<const AType *>(a.data_ptr()),
                    static_cast<const BType *>(b.data_ptr()), static_cast<CType *>(c.data_ptr()),
                    static_cast<const float *>(aq_tensor.data_ptr()),
                    static_cast<const float *>(bq_tensor.data_ptr()), transA, transB, m, n, k,
                    stream, tile);
                if (granularity == "TENSORWISE")
                    ck_gemm_fp8_impl<AType, BType, CType, float, ck_tile::QuantType::TensorQuant>(
                        params);
                else if (granularity == "ROWWISE")
                    ck_gemm_fp8_impl<AType, BType, CType, float, ck_tile::QuantType::RowColQuant>(
                        params);
                else // BLOCKWISE
                ck_gemm_fp8_impl<AType, BType, CType, float, ck_tile::QuantType::ABQuantGrouped>(
                    params);)))

    return c;
}

#else // !BUILD_CK_BACKEND : CK GEMM unsupported (CK backend disabled)

at::Tensor ck_gemm_fp8(at::Tensor &a, at::Tensor &b, at::Tensor &a_scales, at::Tensor &b_scales,
                       const bool transA, const bool transB, at::ScalarType out_dtype,
                       const std::string &granularity, const std::string &tile,
                       c10::optional<at::Tensor> out) {
    PRIMUS_TURBO_ERROR("ck_gemm_fp8 is unavailable: CK backend not built (disabled via "
                       "PRIMUS_TURBO_BUILD_CK, or unsupported on gfx1250). "
                       "Rebuild on a supported architecture with PRIMUS_TURBO_BUILD_CK=1.");
}

#endif // BUILD_CK_BACKEND

} // namespace primus_turbo::pytorch
