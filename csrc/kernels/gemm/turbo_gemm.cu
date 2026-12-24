/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "primus_turbo/gemm.h"
// The kernel and its launch are those of the Kernel Cell gemm/gfx950/mxfp8_nt_4wave_hip.
#include "../../../primus_turbo/kernels/gemm/gfx950/mxfp8_nt_4wave_hip/src/launch.h"
#include <hip/hip_runtime.h>

namespace primus_turbo {

// ── Workspace size ──

size_t turbo_gemm_mxfp8_workspace_size(int32_t m, int32_t n, int32_t k) {
    return turbo::mxfp8_nt_workspace_bytes(m, n, k);
}

// ── Public API ──

template <typename AType, typename BType, typename CType>
void turbo_gemm_mxfp8_impl(const AType *a_ptr, const BType *b_ptr,
                           const dtype::float8_e8m0 *a_scale_ptr,
                           const dtype::float8_e8m0 *b_scale_ptr, CType *c_ptr, int32_t m,
                           int32_t n, int32_t k, void *workspace, size_t workspace_size,
                           hipStream_t stream) {
    PRIMUS_TURBO_CHECK(!primus_turbo::is_gfx1250(),
                       "turbo_gemm_fp8 is unavailable: the turbo backend is not built "
                       "on this architecture (gfx1250 is unsupported).");
    turbo::launch_mxfp8_nt(a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, c_ptr, m, n, k, workspace,
                           stream);
}

// ── Explicit instantiations ──

#define INSTANTIATE_TURBO_GEMM(A, B, C)                                                            \
    template void turbo_gemm_mxfp8_impl<A, B, C>(const A *, const B *, const dtype::float8_e8m0 *, \
                                                 const dtype::float8_e8m0 *, C *, int32_t,         \
                                                 int32_t, int32_t, void *, size_t, hipStream_t);

INSTANTIATE_TURBO_GEMM(dtype::float8_e4m3, dtype::float8_e4m3, dtype::float16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e4m3, dtype::float8_e4m3, dtype::bfloat16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e5m2, dtype::float8_e5m2, dtype::float16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e5m2, dtype::float8_e5m2, dtype::bfloat16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e4m3, dtype::float8_e5m2, dtype::float16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e4m3, dtype::float8_e5m2, dtype::bfloat16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e5m2, dtype::float8_e4m3, dtype::float16)
INSTANTIATE_TURBO_GEMM(dtype::float8_e5m2, dtype::float8_e4m3, dtype::bfloat16)

#undef INSTANTIATE_TURBO_GEMM

} // namespace primus_turbo
