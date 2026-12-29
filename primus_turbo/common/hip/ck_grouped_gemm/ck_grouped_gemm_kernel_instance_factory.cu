/***************************************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "ck_grouped_gemm_kernel_instance_factory.h"

namespace primus_turbo {
// clang-format off

// The instance of the tile configuration named `tile`, the name of its type without the
// [<ARCH>_]CKGroupedGemmTileCfg_ prefix. Which tiles exist depends on the operand types and the
// quantization; which one a shape takes is the caller's choice.
#define CK_GG_TILE(CFG)                                                                            \
    if (tile == #CFG) {                                                                            \
        using Runner = CKGroupedGemmRunner<ADataType, BDataType, CDataType, ALayout, BLayout,      \
                                           CLayout, CKGroupedGemmTileCfg_##CFG, AccDataType>;      \
        return std::make_unique<Runner>();                                                         \
    }

#define CK_QGG_TILE(ARCH, CFG)                                                                     \
    if (tile == #CFG) {                                                                            \
        using Runner = CKQuantGroupedGemmRunnerWithArch<GPUArch::ARCH, ADataType, BDataType,       \
                                                        CDataType, ALayout, BLayout, CLayout,      \
                                                        ARCH##_CKGroupedGemmTileCfg_##CFG,         \
                                                        QuantMode, AccDataType>;                   \
        return std::make_unique<Runner>();                                                         \
    }

#ifdef PRIMUS_TURBO_GFX942
template <typename ADataType, typename BDataType, typename CDataType, typename AccDataType,
          typename ALayout, typename BLayout, typename CLayout, ck_tile::QuantType QuantMode>
std::unique_ptr<CKGroupedGemmRunnerInterFace>
get_ck_grouped_gemm_instance_gfx942(const std::string &tile) {
    if (get_current_arch() != GPUArch::GFX942) {
        PRIMUS_TURBO_ERROR("Currently Arch != gfx942");
    }

    if constexpr (std::is_same_v<ADataType, ck_tile::half_t> ||
                  std::is_same_v<ADataType, ck_tile::bfloat16_t>)  {
        CK_GG_TILE(128x256x32_32x32x16_2x2x1)
        CK_GG_TILE(128x128x64_16x16x16_2x2x1)
        CK_GG_TILE(128x128x64_16x16x16_2x2x1_padding)
    } else if constexpr ((std::is_same_v<ADataType, ck_tile::bf8_t> ||
                         std::is_same_v<ADataType, ck_tile::fp8_t>) && (std::is_same_v<BDataType, ck_tile::fp8_t> || std::is_same_v<BDataType, ck_tile::bf8_t>)) {
        if constexpr (!std::is_same_v<ADataType, BDataType>) {
            CK_QGG_TILE(GFX942, 256x256x128_32x32x16_2x2x1_padding)
        } else if constexpr (QuantMode == ck_tile::QuantType::ABQuantGrouped) {
            CK_QGG_TILE(GFX942, 128x128x128_32x32x32_2x2x1)
        } else {
            CK_QGG_TILE(GFX942, 256x256x128_32x32x32_2x2x1)
            CK_QGG_TILE(GFX942, 256x128x128_32x32x32_2x2x1)
            CK_QGG_TILE(GFX942, 256x128x128_32x32x32_2x2x1_padding)
        }
    } else {
        PRIMUS_TURBO_ERROR("Grouped Gemm only support fp16/bf16/fp8/bf8");
    }
    PRIMUS_TURBO_ERROR("CK Grouped Gemm has no tile ", tile, " for these operands on gfx942");
}
#endif

#ifdef PRIMUS_TURBO_GFX950
template <typename ADataType, typename BDataType, typename CDataType, typename AccDataType,
          typename ALayout, typename BLayout, typename CLayout, ck_tile::QuantType QuantMode>
std::unique_ptr<CKGroupedGemmRunnerInterFace>
get_ck_grouped_gemm_instance_gfx950(const std::string &tile) {
    if (get_current_arch() != GPUArch::GFX950) {
        PRIMUS_TURBO_ERROR("Currently Arch != gfx950");
    }

    if constexpr (std::is_same_v<ADataType, ck_tile::half_t> ||
                  std::is_same_v<ADataType, ck_tile::bfloat16_t>) {
        CK_GG_TILE(256x256x64_32x32x16_2x2x1)
        CK_GG_TILE(256x128x64_32x32x16_2x2x1)
        CK_GG_TILE(256x128x64_32x32x16_2x2x1_padding)
    } else if constexpr ((std::is_same_v<ADataType, ck_tile::bf8_t> ||
                         std::is_same_v<ADataType, ck_tile::fp8_t>) && (std::is_same_v<BDataType, ck_tile::fp8_t> || std::is_same_v<BDataType, ck_tile::bf8_t>)) {
        if constexpr (QuantMode == ck_tile::QuantType::ABQuantGrouped) {
            CK_QGG_TILE(GFX950, 128x128x128_16x16x128_1x4x1)
        } else {
            CK_QGG_TILE(GFX950, 256x256x128_16x16x128_2x2x1)
            CK_QGG_TILE(GFX950, 256x256x128_16x16x128_2x2x1_padding)
            CK_QGG_TILE(GFX950, 128x128x128_32x32x64_2x2x1)
        }
    } else {
        PRIMUS_TURBO_ERROR("Grouped Gemm only support fp16/bf16/fp8/bf8");
    }
    PRIMUS_TURBO_ERROR("CK Grouped Gemm has no tile ", tile, " for these operands on gfx950");
}
#endif

#undef CK_GG_TILE
#undef CK_QGG_TILE

template <typename ADataType, typename BDataType, typename CDataType, typename AccDataType,
          typename ALayout, typename BLayout, typename CLayout, ck_tile::QuantType QuantMode>
std::unique_ptr<CKGroupedGemmRunnerInterFace> get_ck_grouped_gemm_instance(const std::string &tile) {
    const GPUArch arch = get_current_arch();
    switch (arch) {
#ifdef PRIMUS_TURBO_GFX942
    case GPUArch::GFX942: {
        return get_ck_grouped_gemm_instance_gfx942<ADataType, BDataType, CDataType, AccDataType,
                                                    ALayout, BLayout, CLayout, QuantMode>(tile);
    }
#endif
#ifdef PRIMUS_TURBO_GFX950
    case GPUArch::GFX950: {
        return get_ck_grouped_gemm_instance_gfx950<ADataType, BDataType, CDataType, AccDataType,
                                                   ALayout, BLayout, CLayout, QuantMode>(tile);
    }
#endif
    default:
        PRIMUS_TURBO_ERROR("Unsupported arch in get_ck_grouped_gemm_instance()");
    }
}

#define DECL_GET_CK_GG_INSTANCE(AType, BType, CType, ALayout, BLayout, CLayout, QuantMode)            \
    template std::unique_ptr<CKGroupedGemmRunnerInterFace>                                            \
    get_ck_grouped_gemm_instance<AType, BType, CType, float, ALayout, BLayout, CLayout, QuantMode> (  \
        const std::string &);

// FP16 * FP16 = FP16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::half_t, ck_tile::half_t, ck_tile::half_t)
// BF16 * BF16 = BF16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::bfloat16_t, ck_tile::bfloat16_t, ck_tile::bfloat16_t)
// FP8_E4M3 * FP8_E4M3 = FP16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::half_t)
// FP8_E4M3 * FP8_E4M3 = BF16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::bfloat16_t)
// FP8_E5M2 * FP8_E5M2 = FP16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::half_t)
// FP8_E5M2 * FP8_E5M2 = BF16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::bf8_t, ck_tile::bf8_t, ck_tile::bfloat16_t)
// FP8_E4M3 * FP8_E5M2 = FP16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::half_t)
// FP8_E4M3 * FP8_E5M2 = BF16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::fp8_t, ck_tile::bf8_t, ck_tile::bfloat16_t)
// FP8_E5M2 * FP8_E4M3 = FP16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::half_t)
// FP8_E5M2 * FP8_E4M3 = BF16
APPLY_GET_CK_GG_INSTANCE_ALL_LAYOUT(DECL_GET_CK_GG_INSTANCE, ck_tile::bf8_t, ck_tile::fp8_t, ck_tile::bfloat16_t)

// clang-format on
} // namespace primus_turbo
