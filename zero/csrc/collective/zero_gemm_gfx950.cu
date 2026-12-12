/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The Zero* GEMMs on gfx950 (MI355X): not built yet. The SDMA poster (zero_collective.cu) works on
// gfx950; the GEMM tile (HipKittens CDNA4) comes next. Until then every GEMM entry point reports
// it.
#include "collective/zero_collective.h"

#include "primus_turbo/macros.h"

namespace primus_turbo::zero_collective {

namespace {

[[noreturn]] void not_built(const char *what) {
    PRIMUS_TURBO_ERROR(what, ": the Zero* GEMM tile for gfx950 is not built yet");
}

} // namespace

std::vector<GemmTile> gemm_tiles() {
    return {};
}

void gemm(const void *, const void *, void *, int, int, int, const GemmTile &, hipStream_t) {
    not_built("zero gemm");
}

void ag_gemm(const AgGemmArgs &, const GemmTile &, hipStream_t) {
    not_built("zero ag_gemm");
}

void gemm_rs(const RsGemmArgs &, const GemmTile &, hipStream_t) {
    not_built("zero gemm_rs");
}

void a2a_gemm(const A2aGemmArgs &, const GemmTile &, hipStream_t) {
    not_built("zero a2a_gemm");
}

void gemm_a2a(const GemmA2aArgs &, const GemmTile &, hipStream_t) {
    not_built("zero gemm_a2a");
}

} // namespace primus_turbo::zero_collective
