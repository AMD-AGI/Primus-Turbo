/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#include "primus_turbo/common.h"

namespace primus_turbo {

// One AdamW step over a flat fp32 shard: `master`, `exp_avg` and `exp_avg_sq` are updated in place,
// and the bf16 rounding of the updated `master` is written to `out`, in the same pass.
//
// The arithmetic is torch's fused AdamW kernel (ATen `_fused_adamw_`, fp32 states, AdamW mode,
// no amsgrad, no maximize), operation for operation: `grad` (bf16, read as fp32) is divided by
// `*grad_scale` when `grad_scale` is not null; `*step` is the step count of this update (already
// incremented, as torch's kernel reads it); nothing is touched when `*found_inf == 1`.
// `step`, `grad_scale` and `found_inf` are device scalars, so the call never reads the host.
// The hyper-parameters are rounded to fp32 as torch rounds them.
void flat_adamw(float *master, float *exp_avg, float *exp_avg_sq, const dtype::bfloat16 *grad,
                dtype::bfloat16 *out, const float *step, const float *grad_scale,
                const float *found_inf, float lr, float beta1, float beta2, float eps,
                float weight_decay, int64_t numel, hipStream_t stream);

} // namespace primus_turbo
