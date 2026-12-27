/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "pytorch/extensions.h"

namespace primus_turbo::pytorch {

void flat_adamw_meta(at::Tensor master_fp32, at::Tensor exp_avg, at::Tensor exp_avg_sq,
                     const at::Tensor grad_bf16, at::Tensor out_bf16, const at::Tensor step,
                     double lr, double beta1, double beta2, double eps, double weight_decay,
                     c10::optional<at::Tensor> grad_scale, c10::optional<at::Tensor> found_inf) {}

} // namespace primus_turbo::pytorch
