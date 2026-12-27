/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "primus_turbo/flat_adamw.h"
#include "pytorch/extensions.h"
#include <ATen/MemoryOverlap.h>
#include <cmath>

namespace primus_turbo::pytorch {

namespace {

void check_flat_operand(const at::Tensor &tensor, const at::Tensor &reference, at::ScalarType dtype,
                        const char *name) {
    PRIMUS_TURBO_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    PRIMUS_TURBO_CHECK(tensor.device() == reference.device(), name,
                       " must be on the same device as master_fp32");
    PRIMUS_TURBO_CHECK(tensor.scalar_type() == dtype, name, " must be ", c10::toString(dtype),
                       ", got ", c10::toString(tensor.scalar_type()));
    PRIMUS_TURBO_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    PRIMUS_TURBO_CHECK(tensor.numel() == reference.numel(), name,
                       " must have as many elements as master_fp32 (", reference.numel(), "), got ",
                       tensor.numel());
}

void check_device_scalar(const at::Tensor &tensor, const at::Tensor &reference, const char *name) {
    PRIMUS_TURBO_CHECK(tensor.is_cuda() && tensor.device() == reference.device(), name,
                       " must be a CUDA tensor on the device of master_fp32");
    PRIMUS_TURBO_CHECK(tensor.scalar_type() == at::kFloat && tensor.numel() == 1, name,
                       " must be a float32 tensor with one element");
}

} // namespace

void flat_adamw(at::Tensor master_fp32, at::Tensor exp_avg, at::Tensor exp_avg_sq,
                const at::Tensor grad_bf16, at::Tensor out_bf16, const at::Tensor step, double lr,
                double beta1, double beta2, double eps, double weight_decay,
                c10::optional<at::Tensor> grad_scale, c10::optional<at::Tensor> found_inf) {
    check_flat_operand(master_fp32, master_fp32, at::kFloat, "master_fp32");
    check_flat_operand(exp_avg, master_fp32, at::kFloat, "exp_avg");
    check_flat_operand(exp_avg_sq, master_fp32, at::kFloat, "exp_avg_sq");
    check_flat_operand(grad_bf16, master_fp32, at::kBFloat16, "grad_bf16");
    check_flat_operand(out_bf16, master_fp32, at::kBFloat16, "out_bf16");
    check_device_scalar(step, master_fp32, "step");
    if (grad_scale.has_value())
        check_device_scalar(*grad_scale, master_fp32, "grad_scale");
    if (found_inf.has_value())
        check_device_scalar(*found_inf, master_fp32, "found_inf");

    // out_bf16 is a chunk of a larger buffer: the view must lie inside the storage it came from.
    PRIMUS_TURBO_CHECK(
        out_bf16.storage_offset() + out_bf16.numel() <=
            static_cast<int64_t>(out_bf16.storage().nbytes() / out_bf16.element_size()),
        "out_bf16 must lie inside its storage");
    // The four tensors written, and the gradient read, are five different pieces of memory.
    const std::vector<at::Tensor> tensors = {master_fp32, exp_avg, exp_avg_sq, grad_bf16, out_bf16};
    for (size_t i = 0; i < tensors.size(); ++i)
        for (size_t j = i + 1; j < tensors.size(); ++j)
            at::assert_no_overlap(tensors[i], tensors[j]);

    PRIMUS_TURBO_CHECK(std::isfinite(lr) && lr >= 0.0, "lr must be finite and non-negative");
    PRIMUS_TURBO_CHECK(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0,
                       "beta1 and beta2 must be in [0, 1)");
    PRIMUS_TURBO_CHECK(std::isfinite(eps) && eps >= 0.0, "eps must be finite and non-negative");
    PRIMUS_TURBO_CHECK(std::isfinite(weight_decay) && weight_decay >= 0.0,
                       "weight_decay must be finite and non-negative");

    at::cuda::CUDAGuard guard(master_fp32.device());
    primus_turbo::flat_adamw(
        master_fp32.data_ptr<float>(), exp_avg.data_ptr<float>(), exp_avg_sq.data_ptr<float>(),
        reinterpret_cast<const dtype::bfloat16 *>(grad_bf16.data_ptr()),
        reinterpret_cast<dtype::bfloat16 *>(out_bf16.data_ptr()), step.data_ptr<float>(),
        grad_scale.has_value() ? grad_scale->data_ptr<float>() : nullptr,
        found_inf.has_value() ? found_inf->data_ptr<float>() : nullptr, static_cast<float>(lr),
        static_cast<float>(beta1), static_cast<float>(beta2), static_cast<float>(eps),
        static_cast<float>(weight_decay), master_fp32.numel(), at::cuda::getCurrentCUDAStream());
}

} // namespace primus_turbo::pytorch
