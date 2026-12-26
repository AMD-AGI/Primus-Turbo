/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "arch.h"
#include "dtype.h"
#include "extensions.h"
#include "ffi.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#define REGISTER_FFI_HANDLER(dict, name, fn) dict[#name] = ::primus_turbo::jax::EncapsulateFFI(fn);

namespace primus_turbo::jax {

template <typename T> pybind11::capsule EncapsulateFFI(T *fn) {
    static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
                  "Encapsulated function must be an XLA FFI handler");
    return pybind11::capsule(reinterpret_cast<void *>(fn), "xla._CUSTOM_CALL_TARGET");
}

pybind11::dict Registrations() {
    pybind11::dict dict;

    // Grouped GEMM
    REGISTER_FFI_HANDLER(dict, ck_grouped_gemm, CKGroupedGemmHandler);
    REGISTER_FFI_HANDLER(dict, ck_grouped_gemm_variable_k, CKGroupedGemmVariableKHandler);
    REGISTER_FFI_HANDLER(dict, compute_group_offs, ComputeGroupOffsHandler);
    REGISTER_FFI_HANDLER(dict, zero_rows_from, ZeroRowsFromHandler);
    REGISTER_FFI_HANDLER(dict, hipblaslt_grouped_gemm, HipblasltGroupedGemmHandler);
    REGISTER_FFI_HANDLER(dict, hipblaslt_grouped_gemm_fp8, HipblasltGroupedGemmFp8Handler);

    // Grouped GEMM FP8
    REGISTER_FFI_HANDLER(dict, ck_grouped_gemm_fp8, CKGroupedGemmFP8Handler);
    REGISTER_FFI_HANDLER(dict, ck_grouped_gemm_fp8_variable_k, CKGroupedGemmFP8VariableKHandler);

    // FP8 Quantization
    REGISTER_FFI_HANDLER(dict, quantize_fp8_tensorwise, QuantizeFP8TensorwiseHandler);
    REGISTER_FFI_HANDLER(dict, dequantize_fp8_tensorwise, DequantizeFP8TensorwiseHandler);
    REGISTER_FFI_HANDLER(dict, quantize_fp8_rowwise, QuantizeFP8RowwiseHandler);
    REGISTER_FFI_HANDLER(dict, quantize_fp8_tensorwise_rows, QuantizeFP8TensorwiseRowsHandler);

    return dict;
}

PYBIND11_MODULE(_C, m) {
    m.def("registrations", &Registrations);

    // DType enum
    pybind11::enum_<DType>(m, "DType", pybind11::module_local())
        .value("kByte", DType::kByte)
        .value("kInt16", DType::kInt16)
        .value("kInt32", DType::kInt32)
        .value("kInt64", DType::kInt64)
        .value("kFloat32", DType::kFloat32)
        .value("kFloat16", DType::kFloat16)
        .value("kBFloat16", DType::kBFloat16)
        .value("kFloat8E4M3FN", DType::kFloat8E4M3FN)
        .value("kFloat8E4M3FNUZ", DType::kFloat8E4M3FNUZ)
        .value("kFloat8E5M2", DType::kFloat8E5M2)
        .value("kFloat8E5M2FNUZ", DType::kFloat8E5M2FNUZ)
        .value("kFloat8E8M0", DType::kFloat8E8M0);

    m.def("get_ck_grouped_gemm_workspace_size", &GetCKGroupedGemmWorkspaceSize);
    m.def("get_hipblaslt_grouped_gemm_workspace_size", &GetHipblasltGroupedGemmWorkspaceSize);
    m.def("tune_hipblaslt_grouped_gemm", &TuneHipblasltGroupedGemm);
    m.def("register_hipblaslt_grouped_gemm_algo", &RegisterHipblasltGroupedGemmAlgo);
    m.def("get_ck_grouped_gemm_fp8_workspace_size", &GetCKGroupedGemmFP8WorkspaceSize);
    m.def("get_ck_grouped_gemm_fp8_variable_k_workspace_size",
          &GetCKGroupedGemmFP8VariableKWorkspaceSize);

    m.def("get_quantize_fp8_tensorwise_workspace_size", &GetQuantizeFP8TensorwiseWorkspaceSize);
    m.def("get_quantize_fp8_rowwise_workspace_size", &GetQuantizeFP8RowwiseWorkspaceSize);
    m.def("get_quantize_fp8_tensorwise_rows_workspace_size",
          &GetQuantizeFP8TensorwiseRowsWorkspaceSize);

    m.def("get_device_compute_capability", [](int32_t device_id) -> std::pair<int, int> {
        hipDeviceProp_t prop;
        hipError_t      err = hipGetDeviceProperties(&prop, device_id);
        if (err != hipSuccess) {
            return {0, 0};
        }
        return {prop.major, prop.minor};
    });
    m.def("is_gfx950", &primus_turbo::is_gfx950);
}

} // namespace primus_turbo::jax
