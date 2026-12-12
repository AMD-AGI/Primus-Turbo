/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The HipKittens CDNA5 tile types the Zero* GEMM builds on, as the gfx1250 GEMM ladder
// (kernels/cdna5/gemm/bf16fp32/gfx1250) uses them, and the one primitive added here: a TDM fill
// from a tile's own base address. A Zero* schedule hands each workgroup the address of its A rows,
// which may lie in this rank's bank rather than in one global layout.
//
// zero/csrc/hipkittens is an unmodified copy of HipKittens include/cdna5 at aa66af16 (MIT, see its
// LICENSE); refresh it by copying that directory again, not by editing it.
#pragma once

#include <cstdint>

#include "hipkittens/cdna5/includes.cuh"

namespace primus_turbo::zero_collective::hk {

using bf16 = kittens::bf16;

constexpr int kWave = kittens::WARP_THREADS;
// LDS: 320 KB, five 64 KB segments
constexpr int kLdsSegmentBytes = 64 << 10;
constexpr int kLdsSegments     = 5;

// Row-major with 16 B of padding after every 256 B: what the TDM engine deposits, and what
// kittens::load reads WMMA operands from without bank conflicts.
using Padded = kittens::ducks::st_shape::st_16x32_padded<128, 8>;

template <int ROWS, int COLS> using St = kittens::st<bf16, ROWS, COLS, Padded>;

// A wave's WMMA operands of ROWS rows over one 32-wide K step.
template <int ROWS>
using OperandTile =
    kittens::rt<bf16, ROWS, 32, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x32>;

// A wave's fp32 accumulator: lane L holds column L % 16 of each 16x16 block, rows 8 (L / 16) to
// 8 (L / 16) + 7 as four pairs.
template <int ROWS, int COLS>
using AccTile = kittens::rt<float, ROWS, COLS, kittens::ducks::rt_layout::col,
                            kittens::ducks::rt_shape::rt_16x16>;

// One TDM transfer of the ROWS x COLS tile at `src` (row stride `ld` elements) into `dst`; rows
// past rows_left and columns past cols_left read as zero. Issued by one wave, every argument
// wave-uniform; drained with kittens::sync::wait_tdm. count 0 moves nothing: a TDM instruction
// cannot be EXEC-masked, so this is how one is skipped without a branch.
template <class ST>
__device__ __forceinline__ void tdm_load(ST &dst, const bf16 *src, int rows_left, int cols_left,
                                         int64_t ld, uint32_t count = 1) {
    kittens::v4u32 g0;
    kittens::v8u32 g1;
    kittens::build_tdm_descriptor_2d<typename ST::shape, ST::rows, ST::cols, bf16>(
        g0, g1, src, dst.data, rows_left > 0 ? rows_left : 0, cols_left, (int) ld, 0, 0, count);
    kittens::emit_tensor_load_to_lds(g0, g1, kittens::v4u32{0, 0, 0, 0},
                                     kittens::v4u32{0, 0, 0, 0});
}
} // namespace primus_turbo::zero_collective::hk
