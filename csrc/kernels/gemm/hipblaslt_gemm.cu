/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "hipblaslt_matmul.h"
#include "primus_turbo/common.h"
#include "primus_turbo/gemm.h"

namespace primus_turbo {

int64_t get_hipblaslt_workspace_size_in_byte() {
    GPUArch arch = get_current_arch();
    switch (arch) {
    case GPUArch::GFX950:
        return 67108864; // 64 MiB
    case GPUArch::GFX942:
    case GPUArch::UNKNOWN:
        // 128 MiB. Some FP8 mixed-precision shapes on MI300X (gfx942) -- e.g.
        // the (M=3072, N=3072, K=8192) E4M3 x E5M2 -> BF16 grad_weight GEMM
        // emitted by the FLUX-12B backward graph -- cause hipBLASLt's
        // heuristic to return an algorithm whose required workspace exceeds
        // the previous 32 MiB cap (~72 MiB observed). hipblasLtMatmul then
        // returns HIPBLAS_STATUS_INVALID_VALUE at execution time (logged by
        // hipBLASLt as "Input workspace size ... is less than the required
        // workspace size ..."). Bumping to 128 MiB covers that case with
        // comfortable headroom for similar-sized algos.
        return 134217728; // 128 MiB
    }
}

void hipblaslt_gemm_impl(const void *A, const hipDataType A_type, const int64_t rows_a,
                         const int64_t cols_a, const int64_t lda, const void *scaleA_inv,
                         hipblasOperation_t transA, const void *B, const hipDataType B_type,
                         const int64_t rows_b, const int64_t cols_b, const int64_t ldb,
                         const void *scaleB_inv, hipblasOperation_t transB, void *D,
                         const hipDataType D_type, const int64_t rows_d, const int64_t cols_d,
                         const int64_t ldd, const float beta, void *workspace,
                         const int64_t workspace_size, const bool use_low_precision,
                         hipblasLtMatmulMatrixScale_t scale_mode, hipblasLtHandle_t handle,
                         hipStream_t stream) {
    if (use_low_precision) {
        if (scale_mode == HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0) {
            PRIMUS_TURBO_CHECK(
                !is_gfx942(),
                "The HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 not support on gfx942.");
        }
        PRIMUS_TURBO_CHECK(scaleA_inv != nullptr);
        PRIMUS_TURBO_CHECK(scaleB_inv != nullptr);
    } else {
        scale_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_END;
    }
    const hipblaslt::Result result =
        hipblaslt::matmul(handle, {A, A_type, rows_a, cols_a, lda, transA, scaleA_inv},
                          {B, B_type, rows_b, cols_b, ldb, transB, scaleB_inv}, D, D_type, rows_d,
                          cols_d, ldd, beta, scale_mode, workspace, workspace_size, stream);
    PRIMUS_TURBO_CHECK(result.ok(), "hipBLASLt: ", result.what, ": ",
                       hipblas_status_to_string(result.status));
}

} // namespace primus_turbo
