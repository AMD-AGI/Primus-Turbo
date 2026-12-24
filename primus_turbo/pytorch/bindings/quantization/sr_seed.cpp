/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "primus_turbo/pytorch/bindings/extensions.h"
#include "quantization.h"

namespace primus_turbo::pytorch {

void set_sr_seed(const int64_t seed) {
    primus_turbo::sr_set_base_seed(static_cast<uint64_t>(seed));
}

int64_t sr_next_seed() {
    return static_cast<int64_t>(primus_turbo::sr_next_seed());
}

} // namespace primus_turbo::pytorch
