/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * MXFP8 Quantization Kernel (CUDA/HIP)
 * =========================================
 *
 * This kernel performs fused casting to MXFP8 format with optional transpose,
 * supporting both rowwise and colwise quantization.
 *
 * Block/Tile Structure:
 * - Block size: 128x32 (BLOCK_M x BLOCK_N)
 * - MXFP8 tile: 32x32 elements per quantization block
 * - Thread block: 256 threads (4 warps of 64 threads each)
 *
 * Memory Layout:
 * - Input: bfloat16 or half matrix (M x N)
 * - Rowwise output: FP8 (M x N) + E8M0 scales (M x N/32)
 * - Colwise output: FP8 (N x M) + E8M0 scales (N x M/32)
 **************************************************************************************************/

#include "primus_turbo/common.h"
#include "primus_turbo/device/reduce.cuh"
#include "primus_turbo/device/shuffle.cuh"
#include "primus_turbo/device/utils.cuh"
#include "primus_turbo/memory_pack.h"
#include "primus_turbo/quantization.h"

// ---- fused Scheme 3 (producer-side operand signs) ----
struct NbSign {
    uint32_t row_key;
    uint32_t col_key;
    int      row_mode; // bit0: row hash, bit1: alternation by 128-column block
    int      col_mode;
};
static NbSign g_nb_sign = {0u, 0u, 0, 0};
extern "C" __attribute__((visibility("default"))) void primus_turbo_nb_set_sign(uint32_t row_key, uint32_t col_key,
                                                                                int row_mode, int col_mode) {
    g_nb_sign = NbSign{row_key, col_key, row_mode, col_mode};
}
extern "C" __attribute__((visibility("default"))) int primus_turbo_nb_pending() {
    return g_nb_sign.row_mode | g_nb_sign.col_mode;
}
static inline NbSign nb_take() {
    NbSign s  = g_nb_sign;
    g_nb_sign = NbSign{0u, 0u, 0, 0};
    return s;
}
__device__ __forceinline__ uint32_t nb_hash_bit(uint32_t idx, uint32_t k) {
    uint32_t x = idx + k;
    x          = ((x >> 16) ^ x) * 0x45D9F3Bu;
    x          = ((x >> 16) ^ x) * 0x45D9F3Bu;
    x          = (x >> 16) ^ x;
    return x & 1u;
}
// sign bits of the 32 rows (columns) of one 32x32 chunk: lane l hashes index base + l, one ballot per chunk
// (8x fewer hashes than one per stored fp8x4 word); wave-uniform call sites only
__device__ __forceinline__ uint32_t nb_chunk_bits(int mode, uint32_t key, uint32_t base, int lane) {
    if (!(mode & 1))
        return 0u;
    return static_cast<uint32_t>(__ballot(nb_hash_bit(base + static_cast<uint32_t>(lane), key)));
}
__device__ __forceinline__ uint32_t nb_alt_bit(int mode, int idx) {
    return (mode & 2) ? ((static_cast<uint32_t>(idx) >> 7) & 1u) : 0u;
}
__device__ __forceinline__ uint32_t nb_sel4(uint32_t b) {
    return (0u - (b & 1u)) & 0x80808080u;
}
// ---- end fused Scheme 3 ----

namespace primus_turbo {

using namespace primus_turbo::dtype;
using namespace primus_turbo::detail;

// ============================================================================
// CONSTANTS - Block and Tile Dimensions
// ============================================================================

// Hardware architecture parameters
constexpr int WARP_SIZE         = THREADS_PER_WARP;
constexpr int WARPS_PER_BLOCK   = 4;
constexpr int THREADS_PER_BLOCK = WARP_SIZE * WARPS_PER_BLOCK;

// Tile dimensions for main kernel loop
constexpr int BLOCK_M = 128; // rows per thread block
constexpr int BLOCK_N = 32;  // cols per thread block

// Derived tile counts
constexpr int NUM_CHUNKS_M = BLOCK_M / MXFP8_BLOCK_SIZE; // 2 chunks in M
constexpr int NUM_CHUNKS_N = BLOCK_N / MXFP8_BLOCK_SIZE; // 2 chunks in N

// Thread work distribution within 32-element rows
constexpr int ELEMS_PER_THREAD = 4; // Elements per thread
constexpr int THREADS_PER_ROW =
    MXFP8_BLOCK_SIZE / ELEMS_PER_THREAD; // Threads cooperating on one row

// Shared memory optimization
constexpr int SMEM_PADDING = 2; // Padding to avoid bank conflicts

// ============================================================================
// QUANTIZATION - E8M0 Scale Computation and FP8 Conversion
// ============================================================================

/*
 * E8M0 Scale Computation
 * ----------------------
 * Computes the E8M0 format scale factor for MXFP8 quantization.
 * E8M0 = 8-bit exponent only (no mantissa), representing powers of 2.
 *
 * Rule = TransformerEngine MXFP8 (cast_mxfp8 + ptx::float_to_e8m0 / exp2f_rcp): the scale is
 * amax / FP8_MAX rounded UP to a power of two, e = ceil(log2(amax / FP8_MAX)), so the block max
 * never clips (|x| / 2^e <= FP8_MAX). With amax = (1 + f) * 2^(E - 127) and FP8_MAX = 1.75 * 2^P
 * (P = 8 for E4M3, 15 for E5M2) that is e + 127 = E - P + (f > 0.75), evaluated on the exponent and
 * mantissa bits (exact). It equals TE's round-up of the fp32 product amax * fl(1 / FP8_MAX) for every
 * BF16 / FP16 amax (checked exhaustively) and every fp32 amax >= FP8_MAX * 2^-126 (below that TE's
 * product is subnormal). The rounded-amax exponent used before (amax rounded to the FP8 mantissa width,
 * then clamped to +-FP8_MAX * 2^e) clipped the block max by up to 9.7% when f in [0.75, 0.9375).
 *   - biased 0 (amax <= FP8_MAX * 2^-127, incl. amax == 0): multiplier 1, as TE's exp2f_rcp(0).
 *   - inf amax: 0xFE, NaN amax: 0xFF (TE's satfinite / NaN encodings); the multiplier is then 0
 *     (a divide by +inf), as TE's exp2f_rcp(0xFE).
 * r_scale_native = 2^e is the divisor of the scaled converter (exact power of two from the bits).
 */
template <typename DType>
__device__ __forceinline__ void compute_tile_scale(float r_amax, float &r_scale_native,
                                                   uint8_t &r_scale_e8m0) {
    using namespace primus_turbo::detail;

    constexpr int hp_mbits = FP32_MANTISSA_BITS;
    constexpr int target_max_pow2 = std::is_same_v<DType, dtype::float8_e5m2>
                                        ? FP8E5M2_TARGET_MAX_POW2
                                        : FP8E4M3_TARGET_MAX_POW2;
    // FP8_MAX = 1.75 * 2^target_max_pow2 for both E4M3 (448) and E5M2 (57344): mantissa 0.75
    constexpr uint32_t max_mant_bits = 0x600000u;

    const uint32_t amax_bits = float_as_uint(r_amax) & 0x7FFFFFFFu;
    const int      exp_field = static_cast<int>(amax_bits >> hp_mbits);
    const uint32_t mant      = amax_bits & ((1u << hp_mbits) - 1u);

    int biased;
    if (exp_field == 0xFF) {
        biased = mant ? 0xFF : 0xFE; // NaN / inf amax
    } else {
        biased = exp_field - target_max_pow2 + (mant > max_mant_bits ? 1 : 0);
        biased = biased > 0 ? biased : 0;
    }

    r_scale_e8m0   = static_cast<uint8_t>(biased);
    r_scale_native = biased == 0     ? 1.0f
                     : biased >= 0xFE ? __builtin_inff()
                                      : uint_as_float(static_cast<uint32_t>(biased) << hp_mbits);
}

/*
 * FP32 to FP8 Conversion
 * ----------------------
 * Converts 4 FP32 values to 4 FP8 values using AMD hardware instruction.
 *
 * v_cvt_scalef32_pk_fp8_f32:
 *   - Converts 4 FP32 inputs to 4 FP8 outputs (packed in 32 bits)
 *   - Scaled conversion uses fval / scale (overflow -> NaN if |fval/scale| > fp8 max; see CK
 * mxf8_utils)
 *   - FP8 format: E4M3 (1 sign bit + 4 exponent bits + 3 mantissa bits)
 *
 * v_cvt_scalef32_pk_bf8_f32:
 *   - Converts 4 FP32 inputs to 4 BF8 outputs (packed in 32 bits)
 *   - Applies scaling during conversion
 *   - BF8 format: E5M2 (1 sign bit + 5 exponent bits + 2 mantissa bits)
 *
 * Reference: AMD CDNA4 ISA, v_cvt_scalef32_pk_fp8_f32, v_cvt_scalef32_pk_bf8_f32 (page 380)
 */
template <typename DType>
__device__ __forceinline__ uint32_t cvt_f32x4_to_fp8x4(float v0, float v1, float v2, float v3,
                                                       float scale) {
#if defined(__gfx950__)
    uint32_t result = 0;
    if constexpr (std::is_same_v<DType, dtype::float8_e4m3>) {
        // If fval / scale > max fp8, returns Nan, Do soft clamping to avoid NaN.
        const float lim = FP8E4M3_MAX * scale;
        const float v0c = fminf(fmaxf(v0, -lim), lim);
        const float v1c = fminf(fmaxf(v1, -lim), lim);
        const float v2c = fminf(fmaxf(v2, -lim), lim);
        const float v3c = fminf(fmaxf(v3, -lim), lim);

        uint16_t tmp0 = 0;
        asm volatile("v_cvt_scalef32_pk_fp8_f32 %0, %1, %2, %3"
                     : "+v"(tmp0)
                     : "v"(v0c), "v"(v1c), "v"(scale));

        uint16_t tmp1 = 0;
        asm volatile("v_cvt_scalef32_pk_fp8_f32 %0, %1, %2, %3"
                     : "+v"(tmp1)
                     : "v"(v2c), "v"(v3c), "v"(scale));

        result = tmp1;
        result = (result << 16) | tmp0;
    } else if constexpr (std::is_same_v<DType, dtype::float8_e5m2>) {
        const float lim  = FP8E5M2_MAX * scale;
        const float v0c  = fminf(fmaxf(v0, -lim), lim);
        const float v1c  = fminf(fmaxf(v1, -lim), lim);
        const float v2c  = fminf(fmaxf(v2, -lim), lim);
        const float v3c  = fminf(fmaxf(v3, -lim), lim);
        uint16_t    tmp0 = 0;
        // Convert first pair (v0, v1) to 16-bit packed BF8 (E5M2)
        asm volatile("v_cvt_scalef32_pk_bf8_f32 %0, %1, %2, %3"
                     : "+v"(tmp0)
                     : "v"(v0c), "v"(v1c), "v"(scale));

        // Convert second pair (v2, v3) to 16-bit packed BF8 (E5M2)
        uint16_t tmp1 = 0;
        asm volatile("v_cvt_scalef32_pk_bf8_f32 %0, %1, %2, %3"
                     : "+v"(tmp1)
                     : "v"(v2c), "v"(v3c), "v"(scale));

        // Combine into 32-bit result: [v0, v1] in low 16 bits, [v2, v3] in high 16 bits
        result = tmp1;
        result = (result << 16) | tmp0;
    }

    return result;
#elif defined(__gfx1250__)
    // gfx1250 (CDNA5) only exposes the PK8 scale converters (8 f32 -> 8 fp8/bf8 with
    // a single per-lane float32 scale). Pad the upper 4 lanes with zeros and keep the
    // low 32 bits (4 fp8). Element i maps to byte i and the scale divides the input --
    // identical semantics to the gfx950 pk_fp8 / pk_bf8 path. Soft-clamp first to
    // preserve the gfx950 behaviour of avoiding NaN on overflow.
    // The PK8 fp8/bf8 converters return a uint2 (8 packed fp8 bytes); the low dword
    // holds our 4 useful values (elements 0..3).
    typedef float    float32x8_t __attribute__((ext_vector_type(8)));
    typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
    if constexpr (std::is_same_v<DType, dtype::float8_e4m3>) {
        const float       lim    = FP8E4M3_MAX * scale;
        const float32x8_t v      = {fminf(fmaxf(v0, -lim), lim),
                                    fminf(fmaxf(v1, -lim), lim),
                                    fminf(fmaxf(v2, -lim), lim),
                                    fminf(fmaxf(v3, -lim), lim),
                                    0.f,
                                    0.f,
                                    0.f,
                                    0.f};
        const uint32x2_t  packed = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(v, scale);
        return packed[0];
    } else if constexpr (std::is_same_v<DType, dtype::float8_e5m2>) {
        const float       lim    = FP8E5M2_MAX * scale;
        const float32x8_t v      = {fminf(fmaxf(v0, -lim), lim),
                                    fminf(fmaxf(v1, -lim), lim),
                                    fminf(fmaxf(v2, -lim), lim),
                                    fminf(fmaxf(v3, -lim), lim),
                                    0.f,
                                    0.f,
                                    0.f,
                                    0.f};
        const uint32x2_t  packed = __builtin_amdgcn_cvt_scalef32_pk8_bf8_f32(v, scale);
        return packed[0];
    }
    return 0;
#else
    __builtin_trap();
    return 0;
#endif
}

/*
 * MXFP8 Single-Direction Quantization Kernel
 * ----------------------------------------------
 * Supports rowwise (horizontal) or colwise (vertical) quantization,
 * selected at compile-time via the MODE template parameter.
 *
 * Template Parameters (compile-time):
 *   IType:          Data type of input (float16 or bfloat16)
 *   OType:          Data type of output (float8_e5m2 or float8_e4m3)
 *   MODE:           QuantizeMode::ROWWISE or QuantizeMode::COLWISE
 *   USE_2D_BLOCK:   Use 2D block (tile-level) r_amax reduction for scale computation
 *
 * Rowwise mode:  reads from registers horizontally, stores FP8 in row-major layout.
 * Colwise mode:  reads from shared memory (transposed), stores FP8 in col-major layout.
 */
template <typename IType, typename OType, QuantizeMode MODE, bool USE_2D_BLOCK = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK, 4) void quantize_mxfp8_kernel(
    const IType *__restrict__ input_base, OType *__restrict__ out_fp8_base,
    uint8_t *__restrict__ out_scale_base, const int M, const int N, const int M_pad,
    const int N_pad, const int scale_stride, const int scale_N, const int scale_M_pad,
    const int scale_N_pad, const bool shuffle_out, const bool shuffle_scale,
    const int64_t input_per_group_stride = 0, const int64_t out_fp8_per_group_stride = 0,
    const int64_t out_scale_per_group_stride = 0) {
    // Per-group (batched) offsets along blockIdx.z; no-op when launched with
    // grid_z == 1 (single-tensor mode) where the strides are 0.
    const int    g         = blockIdx.z;
    const IType *input     = input_base + (int64_t) g * input_per_group_stride;
    OType       *out_fp8   = out_fp8_base + (int64_t) g * out_fp8_per_group_stride;
    uint8_t     *out_scale = out_scale_base + (int64_t) g * out_scale_per_group_stride;
    // ========================================================================
    // Thread and Block Identification
    // ========================================================================
    constexpr bool kIsHalf    = std::is_same_v<IType, dtype::float16>;
    constexpr bool kIsRowwise = (MODE == QuantizeMode::ROWWISE);

    const int tid           = threadIdx.x;
    const int warp_id       = tid / WARP_SIZE;
    const int lane_id       = tid % WARP_SIZE;
    const int row_in_warp   = lane_id / THREADS_PER_ROW;
    const int thread_in_row = lane_id % THREADS_PER_ROW;

    const int block_m = blockIdx.x;
    const int block_n = blockIdx.y;
    const int base_m  = block_m * BLOCK_M;
    const int base_n  = block_n * BLOCK_N;

    // FP8: 1 byte per element. Output stride is the padded dimension.
    // Rowwise: output is [M, N_pad], stride = N_pad
    // Colwise: output is [N, M_pad], stride = M_pad
    const int output_packed_stride = kIsRowwise ? N_pad : M_pad;

    constexpr int ROWS_PER_PASS   = WARP_SIZE / THREADS_PER_ROW;
    constexpr int PASSES_PER_TILE = MXFP8_BLOCK_SIZE / ROWS_PER_PASS;
    constexpr int TOTAL_CHUNKS    = NUM_CHUNKS_M * NUM_CHUNKS_N;

    // Shared memory for colwise transposed reads (minimized for rowwise mode)
    constexpr int       s_tile_DEPTH = kIsRowwise ? 1 : (MXFP8_BLOCK_SIZE + SMEM_PADDING);
    __shared__ uint16_t s_tile[WARPS_PER_BLOCK][MXFP8_BLOCK_SIZE][s_tile_DEPTH];

    // ========================================================================
    // Main Loop - Each Warp Processes One 32x32 Chunk Independently
    // ========================================================================
    for (int round = 0; round < TOTAL_CHUNKS; round += WARPS_PER_BLOCK) {
        const int chunk_index = round + warp_id;
        if (chunk_index >= TOTAL_CHUNKS)
            break;

        const int chunk_m = chunk_index / NUM_CHUNKS_N;
        const int chunk_n = chunk_index % NUM_CHUNKS_N;
        const int tile_m  = base_m + chunk_m * MXFP8_BLOCK_SIZE;
        const int tile_n  = base_n + chunk_n * MXFP8_BLOCK_SIZE;

        // ================================================================
        // Load Tile: Global → registers (+ shared memory for colwise)
        // ================================================================
        uint64_t r_tile[PASSES_PER_TILE];

        {
            const auto *input_as_uint16 = reinterpret_cast<const uint16_t *>(input);
            const int   col_base        = thread_in_row * ELEMS_PER_THREAD;
            const int   global_col      = tile_n + col_base;

#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                uint64_t packed = 0;
                if (global_row < M) {
                    const int64_t row_offset = static_cast<int64_t>(global_row) * N + global_col;
                    if (global_col + ELEMS_PER_THREAD - 1 < N) {
                        packed =
                            __ldg(reinterpret_cast<const uint64_t *>(&input_as_uint16[row_offset]));
                    } else {
                        uint16_t elem0 = (global_col < N) ? __ldg(&input_as_uint16[row_offset]) : 0;
                        uint16_t elem1 =
                            (global_col + 1 < N) ? __ldg(&input_as_uint16[row_offset + 1]) : 0;
                        uint16_t elem2 =
                            (global_col + 2 < N) ? __ldg(&input_as_uint16[row_offset + 2]) : 0;
                        uint16_t elem3 =
                            (global_col + 3 < N) ? __ldg(&input_as_uint16[row_offset + 3]) : 0;
                        packed = (uint64_t) elem0 | ((uint64_t) elem1 << 16) |
                                 ((uint64_t) elem2 << 32) | ((uint64_t) elem3 << 48);
                    }
                }

                // Write data to shared memory for transpose
                if constexpr (!kIsRowwise) {
                    *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base]) =
                        (uint32_t) packed;
                    *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 2]) =
                        (uint32_t) (packed >> 32);
                }

                r_tile[pass] = packed;
            }
        }

        // Synchronize threads to wait for all threads to write to shared memory
        if constexpr (!kIsRowwise) {
            __syncthreads();
        }

        // ================================================================
        // Step 1: Unpack values + Compute absolute max
        // ================================================================
        float r_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_amax[PASSES_PER_TILE];

        {
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                r_vals[pass][0] = r_vals[pass][1] = r_vals[pass][2] = r_vals[pass][3] = 0.f;
                r_amax[pass]                                                          = 0.f;

                if constexpr (kIsRowwise) {
                    // Rowwise: each pass processes one row, read from registers
                    const int global_row = tile_m + pass * ROWS_PER_PASS + row_in_warp;

                    if (global_row < M) {
                        packed_uint16x4_to_floatx4<kIsHalf>(r_tile[pass], r_vals[pass][0],
                                                            r_vals[pass][1], r_vals[pass][2],
                                                            r_vals[pass][3]);

                        float local_amax =
                            fmaxf(fmaxf(fabsf(r_vals[pass][0]), fabsf(r_vals[pass][1])),
                                  fmaxf(fabsf(r_vals[pass][2]), fabsf(r_vals[pass][3])));
                        r_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                    }
                } else {
                    // Colwise: each pass processes one col, read from shared memory (transposed)
                    const int row_base   = thread_in_row * ELEMS_PER_THREAD;
                    const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                    const int global_col = tile_n + local_col;

                    if (global_col < N) {
                        r_vals[pass][0] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base][local_col]);
                        r_vals[pass][1] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + 1][local_col]);
                        r_vals[pass][2] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + 2][local_col]);
                        r_vals[pass][3] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + 3][local_col]);

                        float local_amax =
                            fmaxf(fmaxf(fabsf(r_vals[pass][0]), fabsf(r_vals[pass][1])),
                                  fmaxf(fabsf(r_vals[pass][2]), fabsf(r_vals[pass][3])));
                        r_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                    }
                }
            }
        }

        // ================================================================
        // Step 2: Compute scale — per-group or per-tile (2D Block)
        // ================================================================
        float   r_scale_native[PASSES_PER_TILE];
        uint8_t r_scale_e8m0[PASSES_PER_TILE];

        if constexpr (USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++)
                tile_amax = fmaxf(tile_amax, r_amax[pass]);
            tile_amax = warp_reduce_max_64_dpp(tile_amax);
            float   tile_scale_native;
            uint8_t tile_scale_e8m0;
            compute_tile_scale<OType>(tile_amax, tile_scale_native, tile_scale_e8m0);
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                r_scale_native[pass] = tile_scale_native;
                r_scale_e8m0[pass]   = tile_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++)
                compute_tile_scale<OType>(r_amax[pass], r_scale_native[pass], r_scale_e8m0[pass]);
        }

        // ================================================================
        // Step 3: Quantize + Store FP8 and Scale
        // ================================================================
        {
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                uint32_t fp8x4 =
                    cvt_f32x4_to_fp8x4<OType>(r_vals[pass][0], r_vals[pass][1], r_vals[pass][2],
                                              r_vals[pass][3], r_scale_native[pass]);

                if constexpr (kIsRowwise) {
                    // ---- Rowwise: iterate rows, store FP8 in row-major ----
                    const int col_base   = thread_in_row * ELEMS_PER_THREAD;
                    const int global_col = tile_n + col_base;
                    const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                    const int global_row = tile_m + local_row;

                    if (global_row < M) {
                        if (global_col < N_pad) {
                            if (shuffle_out) {
                                int shuffled_index = compute_shuffled_index<OType>(
                                    global_row, global_col, output_packed_stride);
                                *reinterpret_cast<uint32_t *>(out_fp8 + shuffled_index) = fp8x4;
                            } else {
                                *reinterpret_cast<uint32_t *>(out_fp8 +
                                                              static_cast<int64_t>(global_row) *
                                                                  output_packed_stride +
                                                              global_col) = fp8x4;
                            }
                        }

                        if (thread_in_row == 0) {
                            int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                            if (shuffle_scale) {
                                if (global_row < scale_M_pad && scale_col < scale_N_pad) {
                                    int scale_index = compute_shuffle_scale_index(
                                        global_row, scale_col, scale_N_pad);
                                    // Pad the K-direction (scale_N) with 0 (E8M0 0 => ~0)
                                    // to match AITER's scale-shuffle layout; a neutral 1.0
                                    // fill would weight the padded-K garbage in the GEMM.
                                    out_scale[scale_index] = (scale_col < scale_N)
                                                                 ? r_scale_e8m0[pass]
                                                                 : static_cast<uint8_t>(0);
                                }
                            } else {
                                if (scale_col < scale_N) {
                                    out_scale[global_row * scale_stride + scale_col] =
                                        r_scale_e8m0[pass];
                                }
                            }
                        }
                    }

                    if (shuffle_scale && thread_in_row == 0 && global_row >= M &&
                        global_row < scale_M_pad) {
                        int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                        if (scale_col < scale_N_pad) {
                            int scale_index =
                                compute_shuffle_scale_index(global_row, scale_col, scale_N_pad);
                            // Pad the M-direction (rows >= M) with 0 to match AITER.
                            out_scale[scale_index] = static_cast<uint8_t>(0);
                        }
                    }

                } else {
                    // ---- Colwise: iterate cols, store FP8 in col-major ----
                    const int row_base        = thread_in_row * ELEMS_PER_THREAD;
                    const int global_row_base = tile_m + row_base;
                    const int local_col       = pass * ROWS_PER_PASS + row_in_warp;
                    const int global_col      = tile_n + local_col;

                    if (global_col < N) {
                        if (global_row_base < M_pad) {
                            if (shuffle_out) {
                                int shuffled_index = compute_shuffled_index<OType>(
                                    global_col, global_row_base, output_packed_stride);
                                *reinterpret_cast<uint32_t *>(out_fp8 + shuffled_index) = fp8x4;
                            } else {
                                *reinterpret_cast<uint32_t *>(out_fp8 +
                                                              static_cast<int64_t>(global_col) *
                                                                  output_packed_stride +
                                                              global_row_base) = fp8x4;
                            }
                        }

                        if (thread_in_row == 0) {
                            int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                            if (shuffle_scale) {
                                if (global_col < scale_M_pad && scale_col < scale_N_pad) {
                                    int scale_index = compute_shuffle_scale_index(
                                        global_col, scale_col, scale_N_pad);
                                    // Pad the K-direction (scale_N) with 0 (E8M0 0 => ~0)
                                    // to match AITER's scale-shuffle layout; a neutral 1.0
                                    // fill would weight the padded-K garbage in the GEMM.
                                    out_scale[scale_index] = (scale_col < scale_N)
                                                                 ? r_scale_e8m0[pass]
                                                                 : static_cast<uint8_t>(0);
                                }
                            } else {
                                if (scale_col < scale_N) {
                                    out_scale[global_col * scale_stride + scale_col] =
                                        r_scale_e8m0[pass];
                                }
                            }
                        }
                    }

                    if (shuffle_scale && thread_in_row == 0 && global_col >= N &&
                        global_col < scale_M_pad) {
                        int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                        if (scale_col < scale_N_pad) {
                            int scale_index =
                                compute_shuffle_scale_index(global_col, scale_col, scale_N_pad);
                            // Pad the M-direction (cols >= N) with 0 to match AITER.
                            out_scale[scale_index] = static_cast<uint8_t>(0);
                        }
                    }
                }
            }
        }
    }
}

/*
 * MXFP8 Quantization Kernel with dual mode
 * ----------------------------------------------
 * Template Parameters (compile-time):
 *   IType:                                       Data type of input
 *   OType:                                       Data type of output
 *   ROWWISE_USE_2D_BLOCK / COLWISE_USE_2D_BLOCK: Use 2D block for r_amax reduction
 */
// ``per_group_*_stride`` (in *elements*, not bytes) let the same kernel
// service per-group inputs (``(G, M, N)`` reshape) by offsetting all I/O
// pointers by ``blockIdx.z * <stride>``.  When the launcher uses
// ``grid_z == 1`` (default single-tensor mode) ``blockIdx.z == 0`` so the
// added arithmetic is dead-code-eliminated by the compiler at the call
// site that passes 0 for the strides.  This avoids duplicating the ~700
// LOC kernel body for the per-group variant.
template <typename IType, typename OType, bool ROWWISE_USE_2D_BLOCK = false,
          bool COLWISE_USE_2D_BLOCK = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK, 4) void quantize_mxfp8_dual_kernel(
    const IType *__restrict__ input_base, OType *__restrict__ rowwise_fp8_base,
    uint8_t *__restrict__ rowwise_scale_base, OType *__restrict__ colwise_fp8_base,
    uint8_t *__restrict__ colwise_scale_base, const int M, const int N, const int M_pad,
    const int N_pad, const int rowwise_scale_stride, const int colwise_scale_stride,
    const int rowwise_scale_N, const int rowwise_scale_M_pad, const int rowwise_scale_N_pad,
    const int colwise_scale_M, const int colwise_scale_N, const int colwise_scale_M_pad,
    const int colwise_scale_N_pad, const bool shuffle_rowwise, const bool shuffle_colwise,
    const bool shuffle_rowwise_scale, const bool shuffle_colwise_scale,
    const int64_t input_per_group_stride = 0, const int64_t rowwise_fp8_per_group_stride = 0,
    const int64_t rowwise_scale_per_group_stride = 0,
    const int64_t colwise_fp8_per_group_stride   = 0,
    const int64_t colwise_scale_per_group_stride = 0, const NbSign nb = NbSign{0u, 0u, 0, 0}) {
    // Per-group offsets (no-op when launched with grid_z == 1).
    const int    g             = blockIdx.z;
    const IType *input         = input_base + (int64_t) g * input_per_group_stride;
    OType       *rowwise_fp8   = rowwise_fp8_base + (int64_t) g * rowwise_fp8_per_group_stride;
    uint8_t     *rowwise_scale = rowwise_scale_base + (int64_t) g * rowwise_scale_per_group_stride;
    OType       *colwise_fp8   = colwise_fp8_base + (int64_t) g * colwise_fp8_per_group_stride;
    uint8_t     *colwise_scale = colwise_scale_base + (int64_t) g * colwise_scale_per_group_stride;

    // ========================================================================
    // Thread and Block Identification
    // ========================================================================
    constexpr bool kIshalf = std::is_same_v<IType, dtype::float16>;

    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    // Within each warp: 8 rows, each processed by 8 threads
    const int row_in_warp   = lane_id / THREADS_PER_ROW;
    const int thread_in_row = lane_id % THREADS_PER_ROW;

    // Block indices in the grid
    const int block_m = blockIdx.x;
    const int block_n = blockIdx.y;

    // Base coordinates for this block's tile
    const int base_m = block_m * BLOCK_M;
    const int base_n = block_n * BLOCK_N;

    // FP8: 1 byte per element. Output stride is the padded dimension.
    // Rowwise: output is [M, N_pad], stride = N_pad
    // Colwise: output is [N, M_pad], stride = M_pad
    const int K_packed = N_pad;
    const int M_packed = M_pad;

    constexpr int ROWS_PER_PASS   = WARP_SIZE / THREADS_PER_ROW;
    constexpr int PASSES_PER_TILE = MXFP8_BLOCK_SIZE / ROWS_PER_PASS;
    constexpr int TOTAL_CHUNKS    = NUM_CHUNKS_M * NUM_CHUNKS_N;

    // ========================================================================
    // Shared Memory - Per-Warp 32x32 Tiles
    // ========================================================================
    __shared__ uint16_t s_tile[WARPS_PER_BLOCK][MXFP8_BLOCK_SIZE][MXFP8_BLOCK_SIZE + SMEM_PADDING];
    // LDS buffer for colwise FP8 write coalescing:
    // Layout: [N_chunk][column_within_chunk][m_chunk * 8 + thread_in_row]
    __shared__ uint32_t
        s_colwise_fp8[NUM_CHUNKS_N][MXFP8_BLOCK_SIZE][NUM_CHUNKS_M * THREADS_PER_ROW];
    // LDS buffer for colwise scale write coalescing.
    // Layout: [N_chunk][column_within_chunk][m_chunk]
    __shared__ uint8_t s_colwise_scale[NUM_CHUNKS_N][MXFP8_BLOCK_SIZE][NUM_CHUNKS_M];

    // ========================================================================
    // Main Loop - Each Warp Processes One 32x32 Chunk Independently
    // ========================================================================
    // 4 warps process 4 chunks in parallel.
    for (int round = 0; round < TOTAL_CHUNKS; round += WARPS_PER_BLOCK) {
        const int chunk_idx = round + warp_id;
        if (chunk_idx >= TOTAL_CHUNKS)
            break;

        const int chunk_m = chunk_idx / NUM_CHUNKS_N;
        const int chunk_n = chunk_idx % NUM_CHUNKS_N;
        const int tile_m  = base_m + chunk_m * MXFP8_BLOCK_SIZE;
        const int tile_n  = base_n + chunk_n * MXFP8_BLOCK_SIZE;

        // ================================================================
        // Load Tile: Global → smem + packed regs
        // ================================================================
        uint64_t r_tile[PASSES_PER_TILE];

        {
            const auto *input_u16  = reinterpret_cast<const uint16_t *>(input);
            const int   col_base   = thread_in_row * ELEMS_PER_THREAD;
            const int   global_col = tile_n + col_base;

#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                uint64_t packed = 0;
                if (global_row < M) {
                    const int64_t row_offset = static_cast<int64_t>(global_row) * N + global_col;
                    if (global_col + ELEMS_PER_THREAD - 1 < N) {
                        packed = __ldg(reinterpret_cast<const uint64_t *>(&input_u16[row_offset]));
                    } else {
                        uint16_t s0 = (global_col < N) ? __ldg(&input_u16[row_offset]) : 0;
                        uint16_t s1 = (global_col + 1 < N) ? __ldg(&input_u16[row_offset + 1]) : 0;
                        uint16_t s2 = (global_col + 2 < N) ? __ldg(&input_u16[row_offset + 2]) : 0;
                        uint16_t s3 = (global_col + 3 < N) ? __ldg(&input_u16[row_offset + 3]) : 0;
                        packed = (uint64_t) s0 | ((uint64_t) s1 << 16) | ((uint64_t) s2 << 32) |
                                 ((uint64_t) s3 << 48);
                    }
                }

                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base]) =
                    (uint32_t) packed;
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 2]) =
                    (uint32_t) (packed >> 32);

                r_tile[pass] = packed;
            }
        }

        // ================================================================
        // Rowwise Quantization (Horizontal Processing)
        // Step 1: Unpack values + compute per-row r_amax
        // ================================================================
        float r_rowwise_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_rowwise_amax[PASSES_PER_TILE];

        {
// Repeat PASSES_PER_TILE times for each warp
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int global_row = tile_m + pass * ROWS_PER_PASS + row_in_warp;

                r_rowwise_vals[pass][0] = r_rowwise_vals[pass][1] = r_rowwise_vals[pass][2] =
                    r_rowwise_vals[pass][3]                       = 0.f;
                r_rowwise_amax[pass]                              = 0.f;

                if (global_row < M) {
                    packed_uint16x4_to_floatx4<kIshalf>(
                        r_tile[pass], r_rowwise_vals[pass][0], r_rowwise_vals[pass][1],
                        r_rowwise_vals[pass][2], r_rowwise_vals[pass][3]);

                    float local_amax = fmaxf(
                        fmaxf(fabsf(r_rowwise_vals[pass][0]), fabsf(r_rowwise_vals[pass][1])),
                        fmaxf(fabsf(r_rowwise_vals[pass][2]), fabsf(r_rowwise_vals[pass][3])));
                    r_rowwise_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                }
            }
        }

        // ================================================================
        // Rowwise Quantization (Horizontal Processing)
        // Step 2: Compute scale — per-row or per-tile (2D Block)
        // ================================================================
        float   r_rowwise_scale_native[PASSES_PER_TILE];
        uint8_t r_rowwise_scale_e8m0[PASSES_PER_TILE];

        if constexpr (ROWWISE_USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                tile_amax = fmaxf(tile_amax, r_rowwise_amax[p]);
            tile_amax = warp_reduce_max_64_dpp(tile_amax);
            float   r_scale_native;
            uint8_t r_scale_e8m0;
            compute_tile_scale<OType>(tile_amax, r_scale_native, r_scale_e8m0);
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                r_rowwise_scale_native[p] = r_scale_native;
                r_rowwise_scale_e8m0[p]   = r_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                compute_tile_scale<OType>(r_rowwise_amax[p], r_rowwise_scale_native[p],
                                          r_rowwise_scale_e8m0[p]);
        }

        // ================================================================
        // Rowwise Quantization (Horizontal Processing)
        // Step 3: Quantize from regs + Store FP8 / Scale
        // ================================================================
        {
            const int col_base   = thread_in_row * ELEMS_PER_THREAD;
            const int global_col = tile_n + col_base;

// Repeat PASSES_PER_TILE times for each warp
            const uint32_t nb_ralt  = nb_alt_bit(nb.row_mode, global_col);
            const uint32_t nb_rbits = nb_chunk_bits(nb.row_mode, nb.row_key, static_cast<uint32_t>(tile_m), lane_id);
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                if (global_row < M) {
                    uint32_t fp8x4;
                    fp8x4 = cvt_f32x4_to_fp8x4<OType>(
                        r_rowwise_vals[pass][0], r_rowwise_vals[pass][1], r_rowwise_vals[pass][2],
                        r_rowwise_vals[pass][3], r_rowwise_scale_native[pass]);
                    fp8x4 ^= nb_sel4((nb_rbits >> local_row) ^ nb_ralt); // sign-scheme rowwise sign

                    if (global_col < N_pad) {
                        if (shuffle_rowwise) {
                            int shuffled_idx =
                                compute_shuffled_index<OType>(global_row, global_col, K_packed);
                            *reinterpret_cast<uint32_t *>(rowwise_fp8 + shuffled_idx) = fp8x4;
                        } else {
                            *reinterpret_cast<uint32_t *>(
                                rowwise_fp8 + static_cast<int64_t>(global_row) * K_packed +
                                global_col) = fp8x4;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                        if (shuffle_rowwise_scale) {
                            if (scale_col < rowwise_scale_N && global_row < rowwise_scale_M_pad &&
                                scale_col < rowwise_scale_N_pad) {
                                int idx = compute_shuffle_scale_index(global_row, scale_col,
                                                                      rowwise_scale_N_pad);
                                rowwise_scale[idx] = r_rowwise_scale_e8m0[pass];
                            }
                        } else {
                            if (scale_col < rowwise_scale_N) {
                                rowwise_scale[global_row * rowwise_scale_stride + scale_col] =
                                    r_rowwise_scale_e8m0[pass];
                            }
                        }
                    }
                }
            }
        }

        // Colwise quantization read val from smem. Need  wait smem write to finish.
        __syncthreads();

        // ================================================================
        // Colwise Quantization (Vertical Processing)
        // Step 1: Read smem (transposed) + compute per-col r_amax
        // ================================================================
        float r_colwise_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_colwise_amax[PASSES_PER_TILE];

        {
            const int row_base = thread_in_row * ELEMS_PER_THREAD;

// Repeat PASSES_PER_TILE times for each warp
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_col = tile_n + local_col;

                r_colwise_vals[pass][0] = r_colwise_vals[pass][1] = r_colwise_vals[pass][2] =
                    r_colwise_vals[pass][3]                       = 0.f;
                r_colwise_amax[pass]                              = 0.f;

                if (global_col < N) {
                    r_colwise_vals[pass][0] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base][local_col]);
                    r_colwise_vals[pass][1] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 1][local_col]);
                    r_colwise_vals[pass][2] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 2][local_col]);
                    r_colwise_vals[pass][3] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 3][local_col]);

                    float local_amax = fmaxf(
                        fmaxf(fabsf(r_colwise_vals[pass][0]), fabsf(r_colwise_vals[pass][1])),
                        fmaxf(fabsf(r_colwise_vals[pass][2]), fabsf(r_colwise_vals[pass][3])));
                    r_colwise_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                }
            }
        }

        // ================================================================
        // Colwise Quantization (Vertical Processing)
        // Step 2: Compute scale — per-col or per-tile (2D Block)
        // ================================================================
        float   r_colwise_scale_native[PASSES_PER_TILE];
        uint8_t r_colwise_scale_e8m0[PASSES_PER_TILE];

        if constexpr (COLWISE_USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                tile_amax = fmaxf(tile_amax, r_colwise_amax[p]);
            tile_amax = warp_reduce_max_64_dpp(tile_amax);
            float   r_scale_native;
            uint8_t r_scale_e8m0;
            compute_tile_scale<OType>(tile_amax, r_scale_native, r_scale_e8m0);
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                r_colwise_scale_native[p] = r_scale_native;
                r_colwise_scale_e8m0[p]   = r_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                compute_tile_scale<OType>(r_colwise_amax[p], r_colwise_scale_native[p],
                                          r_colwise_scale_e8m0[p]);
        }

        // ================================================================
        // Colwise Quantization (Vertical Processing)
        // Step 3: Quantize from regs + Store FP8 / Scale
        // ================================================================
        {
            const int row_base        = thread_in_row * ELEMS_PER_THREAD;
            const int global_row_base = tile_m + row_base;

// Repeat PASSES_PER_TILE times for each warp
            const uint32_t nb_calt  = nb_alt_bit(nb.col_mode, global_row_base);
            const uint32_t nb_cbits = nb_chunk_bits(nb.col_mode, nb.col_key, static_cast<uint32_t>(tile_n), lane_id);
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_col = tile_n + local_col;

                if (global_col < N) {
                    // Convert packed FP32 to FP8
                    uint32_t fp8x4 = cvt_f32x4_to_fp8x4<OType>(
                        r_colwise_vals[pass][0], r_colwise_vals[pass][1], r_colwise_vals[pass][2],
                        r_colwise_vals[pass][3], r_colwise_scale_native[pass]);
                    fp8x4 ^= nb_sel4((nb_cbits >> local_col) ^ nb_calt); // sign-scheme colwise sign

                    if (global_row_base < M_pad) {
                        if (shuffle_colwise) {
                            int shuffled_idx = compute_shuffled_index<OType>(
                                global_col, global_row_base, M_packed);
                            *reinterpret_cast<uint32_t *>(colwise_fp8 + shuffled_idx) = fp8x4;
                        } else {
                            s_colwise_fp8[chunk_n][pass * ROWS_PER_PASS + row_in_warp]
                                         [chunk_m * THREADS_PER_ROW + thread_in_row] = fp8x4;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                        if (shuffle_colwise_scale) {
                            if (scale_col < colwise_scale_N && global_col < colwise_scale_M_pad &&
                                scale_col < colwise_scale_N_pad) {
                                int idx = compute_shuffle_scale_index(global_col, scale_col,
                                                                      colwise_scale_N_pad);
                                colwise_scale[idx] = r_colwise_scale_e8m0[pass];
                            }
                        } else {
                            s_colwise_scale[chunk_n][pass * ROWS_PER_PASS + row_in_warp][chunk_m] =
                                (scale_col < colwise_scale_N) ? r_colwise_scale_e8m0[pass]
                                                              : E8M0_EXPONENT_BIAS;
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Coalesced Colwise FP8/Scale Write-out from LDS Buffer (non-shuffle path)
    // ========================================================================
    {
        if (!shuffle_colwise || !shuffle_colwise_scale) {
            __syncthreads();
        }

        if (!shuffle_colwise_scale) {
            constexpr int SCALE_ITEMS = NUM_CHUNKS_N * MXFP8_BLOCK_SIZE * NUM_CHUNKS_M;
            static_assert(SCALE_ITEMS <= THREADS_PER_BLOCK,
                          "Scale write mapping expects <= one item per thread");
            if (tid < SCALE_ITEMS) {
                const int n_chunk      = tid / (MXFP8_BLOCK_SIZE * NUM_CHUNKS_M);
                const int local_tid    = tid % (MXFP8_BLOCK_SIZE * NUM_CHUNKS_M);
                const int col_in_chunk = local_tid / NUM_CHUNKS_M;
                const int m_chunk      = local_tid % NUM_CHUNKS_M;

                const int global_col = base_n + n_chunk * MXFP8_BLOCK_SIZE + col_in_chunk;
                const int scale_col  = block_m * NUM_CHUNKS_M + m_chunk;

                if (scale_col < colwise_scale_N && global_col < N) {
                    const uint8_t scale_val = s_colwise_scale[n_chunk][col_in_chunk][m_chunk];
                    colwise_scale[global_col * colwise_scale_stride + scale_col] = scale_val;
                }
            }
        }

        if (!shuffle_colwise) {
            constexpr int ITEMS_PER_COL = NUM_CHUNKS_M * THREADS_PER_ROW;
            constexpr int SEGS_PER_COL  = ITEMS_PER_COL / 4; // uint4 segments per column
            constexpr int TOTAL_SEGS    = NUM_CHUNKS_N * MXFP8_BLOCK_SIZE * SEGS_PER_COL;
            static_assert(ITEMS_PER_COL % 4 == 0, "ITEMS_PER_COL must be divisible by 4");
            static_assert(TOTAL_SEGS % THREADS_PER_BLOCK == 0,
                          "Thread count must evenly cover all colwise FP8 segments");

#pragma unroll
            for (int item = tid; item < TOTAL_SEGS; item += THREADS_PER_BLOCK) {
                const int n_chunk      = item / (MXFP8_BLOCK_SIZE * SEGS_PER_COL);
                const int local_tid    = item % (MXFP8_BLOCK_SIZE * SEGS_PER_COL);
                const int col_in_chunk = local_tid / SEGS_PER_COL;
                const int seg          = local_tid % SEGS_PER_COL;

                const int global_col = base_n + n_chunk * MXFP8_BLOCK_SIZE + col_in_chunk;
                if (global_col < N) {
                    const uint4 data = *reinterpret_cast<const uint4 *>(
                        &s_colwise_fp8[n_chunk][col_in_chunk][seg * 4]);
                    const int row_start = base_m + seg * (4 * ELEMS_PER_THREAD);
                    if (row_start < M_pad) {
                        *reinterpret_cast<uint4 *>(
                            colwise_fp8 + static_cast<int64_t>(global_col) * M_packed + row_start) =
                            data;
                    }
                }
            }
        }
    }
}

/*
 * MXFP8 Single-Direction Quantization with per-group M-axis zero-padding.
 * -----------------------------------------------------------------------
 * Same as ``quantize_mxfp8_kernel`` but each per-group region is
 * zero-padded along M in the OUTPUT tensors, with no intermediate padded
 * copy of ``input``.  The kernel grid covers the already-padded M extent
 * (``M_pad = total_M_padded``); within each 128-row tile (which by
 * construction is fully contained in a single group when
 * ``group_offs_padded`` is a multiple of BLOCK_M=128):
 *
 *   - Real rows (input row index = ``group_offs[g] + (global_row -
 *     group_offs_padded[g])``) are loaded from ``input``.
 *   - Padded rows (``global_row >= group_offs_padded[g] + M_g``) are
 *     treated as zero data; their per-row / per-32 amax becomes 0 so we
 *     force scale = 1.0 (E8M0_EXPONENT_BIAS) to keep output fp8 = 0
 *     instead of NaN from a 0/0 conversion.
 */
template <typename IType, typename OType, QuantizeMode MODE, bool USE_2D_BLOCK = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK, 4) void grouped_quantize_mxfp8_kernel(
    const IType *__restrict__ input, OType *__restrict__ out_fp8, uint8_t *__restrict__ out_scale,
    const int64_t *__restrict__ group_offs, const int64_t *__restrict__ group_offs_padded,
    const int G, const int N, const int M_pad, const int N_pad, const int scale_stride,
    const int scale_N, const int scale_M_pad, const int scale_N_pad, const bool shuffle_out,
    const bool shuffle_scale) {
    constexpr bool kIsHalf    = std::is_same_v<IType, dtype::float16>;
    constexpr bool kIsRowwise = (MODE == QuantizeMode::ROWWISE);

    const int tid           = threadIdx.x;
    const int warp_id       = tid / WARP_SIZE;
    const int lane_id       = tid % WARP_SIZE;
    const int row_in_warp   = lane_id / THREADS_PER_ROW;
    const int thread_in_row = lane_id % THREADS_PER_ROW;

    const int block_m = blockIdx.x;
    const int block_n = blockIdx.y;
    const int base_m  = block_m * BLOCK_M;
    const int base_n  = block_n * BLOCK_N;

    const int output_packed_stride = kIsRowwise ? N_pad : M_pad;

    constexpr int ROWS_PER_PASS   = WARP_SIZE / THREADS_PER_ROW;
    constexpr int PASSES_PER_TILE = MXFP8_BLOCK_SIZE / ROWS_PER_PASS;
    constexpr int TOTAL_CHUNKS    = NUM_CHUNKS_M * NUM_CHUNKS_N;

    constexpr int64_t  TILE_ALIGN = BLOCK_M; // = 128
    __shared__ int64_t s_group_offs_orig;
    __shared__ int64_t s_group_offs_pad;
    __shared__ int64_t s_group_offs_pad_out;
    __shared__ int64_t s_real_end_in_pad;
    if (tid == 0) {
        int64_t pad_tile = 0; // running 128-aligned prefix (tile space)
        int     g        = -1;
        for (int i = 0; i < G; ++i) {
            const int64_t len   = group_offs[i + 1] - group_offs[i];
            const int64_t ctile = (len + TILE_ALIGN - 1) / TILE_ALIGN * TILE_ALIGN;
            if (base_m >= pad_tile && base_m < pad_tile + ctile) {
                g = i;
                break;
            }
            pad_tile += ctile;
        }
        if (g >= 0) {
            s_group_offs_orig    = group_offs[g];
            s_group_offs_pad     = pad_tile;
            s_group_offs_pad_out = group_offs_padded[g];
            s_real_end_in_pad    = pad_tile + (group_offs[g + 1] - group_offs[g]);
        } else {
            s_group_offs_orig    = 0;
            s_group_offs_pad     = base_m;
            s_group_offs_pad_out = base_m;
            s_real_end_in_pad    = base_m;
        }
    }
    __syncthreads();
    const int64_t group_offs_orig    = s_group_offs_orig;
    const int64_t group_offs_pad     = s_group_offs_pad;
    const int64_t group_offs_pad_out = s_group_offs_pad_out;
    const int64_t real_end_in_pad    = s_real_end_in_pad;

    constexpr int       s_tile_DEPTH = kIsRowwise ? 1 : (MXFP8_BLOCK_SIZE + SMEM_PADDING);
    __shared__ uint16_t s_tile[WARPS_PER_BLOCK][MXFP8_BLOCK_SIZE][s_tile_DEPTH];

    for (int round = 0; round < TOTAL_CHUNKS; round += WARPS_PER_BLOCK) {
        const int chunk_index = round + warp_id;
        if (chunk_index >= TOTAL_CHUNKS)
            break;

        const int chunk_m = chunk_index / NUM_CHUNKS_N;
        const int chunk_n = chunk_index % NUM_CHUNKS_N;
        const int tile_m  = base_m + chunk_m * MXFP8_BLOCK_SIZE;
        const int tile_n  = base_n + chunk_n * MXFP8_BLOCK_SIZE;

        uint64_t r_tile[PASSES_PER_TILE];
        {
            const auto *input_as_uint16 = reinterpret_cast<const uint16_t *>(input);
            const int   col_base        = thread_in_row * ELEMS_PER_THREAD;
            const int   global_col      = tile_n + col_base;

#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                uint64_t packed = 0;
                if (global_row < real_end_in_pad) {
                    const int64_t input_row =
                        group_offs_orig + (static_cast<int64_t>(global_row) - group_offs_pad);
                    const int64_t row_offset = input_row * N + global_col;
                    if (global_col + ELEMS_PER_THREAD - 1 < N) {
                        packed =
                            __ldg(reinterpret_cast<const uint64_t *>(&input_as_uint16[row_offset]));
                    } else {
                        uint16_t elem0 = (global_col < N) ? __ldg(&input_as_uint16[row_offset]) : 0;
                        uint16_t elem1 =
                            (global_col + 1 < N) ? __ldg(&input_as_uint16[row_offset + 1]) : 0;
                        uint16_t elem2 =
                            (global_col + 2 < N) ? __ldg(&input_as_uint16[row_offset + 2]) : 0;
                        uint16_t elem3 =
                            (global_col + 3 < N) ? __ldg(&input_as_uint16[row_offset + 3]) : 0;
                        packed = (uint64_t) elem0 | ((uint64_t) elem1 << 16) |
                                 ((uint64_t) elem2 << 32) | ((uint64_t) elem3 << 48);
                    }
                }

                if constexpr (!kIsRowwise) {
                    *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base]) =
                        (uint32_t) packed;
                    *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 2]) =
                        (uint32_t) (packed >> 32);
                }

                r_tile[pass] = packed;
            }
        }

        if constexpr (!kIsRowwise) {
            __syncthreads();
        }

        float r_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_amax[PASSES_PER_TILE];

        {
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                r_vals[pass][0] = r_vals[pass][1] = r_vals[pass][2] = r_vals[pass][3] = 0.f;
                r_amax[pass]                                                          = 0.f;

                if constexpr (kIsRowwise) {
                    const int global_row = tile_m + pass * ROWS_PER_PASS + row_in_warp;

                    if (global_row < real_end_in_pad) {
                        packed_uint16x4_to_floatx4<kIsHalf>(r_tile[pass], r_vals[pass][0],
                                                            r_vals[pass][1], r_vals[pass][2],
                                                            r_vals[pass][3]);

                        float local_amax =
                            fmaxf(fmaxf(fabsf(r_vals[pass][0]), fabsf(r_vals[pass][1])),
                                  fmaxf(fabsf(r_vals[pass][2]), fabsf(r_vals[pass][3])));
                        r_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                    }
                } else {
                    const int row_base   = thread_in_row * ELEMS_PER_THREAD;
                    const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                    const int global_col = tile_n + local_col;

                    if (global_col < N) {
                        r_vals[pass][0] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base][local_col]);
                        r_vals[pass][1] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + 1][local_col]);
                        r_vals[pass][2] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + 2][local_col]);
                        r_vals[pass][3] =
                            uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + 3][local_col]);

                        float local_amax =
                            fmaxf(fmaxf(fabsf(r_vals[pass][0]), fabsf(r_vals[pass][1])),
                                  fmaxf(fabsf(r_vals[pass][2]), fabsf(r_vals[pass][3])));
                        r_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                    }
                }
            }
        }

        float   r_scale_native[PASSES_PER_TILE];
        uint8_t r_scale_e8m0[PASSES_PER_TILE];

        if constexpr (USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++)
                tile_amax = fmaxf(tile_amax, r_amax[pass]);
            tile_amax = warp_reduce_max_64_dpp(tile_amax);
            float   tile_scale_native;
            uint8_t tile_scale_e8m0;
            if (tile_amax == 0.f) {
                tile_scale_native = 1.0f;
                tile_scale_e8m0   = E8M0_EXPONENT_BIAS;
            } else {
                compute_tile_scale<OType>(tile_amax, tile_scale_native, tile_scale_e8m0);
            }
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                r_scale_native[pass] = tile_scale_native;
                r_scale_e8m0[pass]   = tile_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                if (r_amax[pass] == 0.f) {
                    r_scale_native[pass] = 1.0f;
                    r_scale_e8m0[pass]   = E8M0_EXPONENT_BIAS;
                } else {
                    compute_tile_scale<OType>(r_amax[pass], r_scale_native[pass],
                                              r_scale_e8m0[pass]);
                }
            }
        }

        {
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                uint32_t fp8x4 =
                    cvt_f32x4_to_fp8x4<OType>(r_vals[pass][0], r_vals[pass][1], r_vals[pass][2],
                                              r_vals[pass][3], r_scale_native[pass]);

                if constexpr (kIsRowwise) {
                    const int col_base   = thread_in_row * ELEMS_PER_THREAD;
                    const int global_col = tile_n + col_base;
                    const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                    const int global_row = tile_m + local_row;

                    if (global_row < real_end_in_pad) {
                        const int64_t row_out = group_offs_pad_out +
                                                (static_cast<int64_t>(global_row) - group_offs_pad);
                        if (global_col < N_pad) {
                            if (shuffle_out) {
                                int shuffled_index = compute_shuffled_index<OType>(
                                    static_cast<int>(row_out), global_col, output_packed_stride);
                                *reinterpret_cast<uint32_t *>(out_fp8 + shuffled_index) = fp8x4;
                            } else {
                                *reinterpret_cast<uint32_t *>(
                                    out_fp8 + row_out * output_packed_stride + global_col) = fp8x4;
                            }
                        }

                        if (thread_in_row == 0) {
                            int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                            if (shuffle_scale) {
                                if (row_out < scale_M_pad && scale_col < scale_N_pad) {
                                    int scale_index = compute_shuffle_scale_index(
                                        static_cast<int>(row_out), scale_col, scale_N_pad);
                                    out_scale[scale_index] = (scale_col < scale_N)
                                                                 ? r_scale_e8m0[pass]
                                                                 : static_cast<uint8_t>(0);
                                }
                            } else {
                                if (scale_col < scale_N) {
                                    out_scale[row_out * scale_stride + scale_col] =
                                        r_scale_e8m0[pass];
                                }
                            }
                        }
                    }

                } else {
                    const int row_base        = thread_in_row * ELEMS_PER_THREAD;
                    const int global_row_base = tile_m + row_base;
                    const int local_col       = pass * ROWS_PER_PASS + row_in_warp;
                    const int global_col      = tile_n + local_col;

                    if (global_col < N) {
                        if (global_row_base < M_pad) {
                            if (shuffle_out) {
                                int shuffled_index = compute_shuffled_index<OType>(
                                    global_col, global_row_base, output_packed_stride);
                                *reinterpret_cast<uint32_t *>(out_fp8 + shuffled_index) = fp8x4;
                            } else {
                                *reinterpret_cast<uint32_t *>(out_fp8 +
                                                              static_cast<int64_t>(global_col) *
                                                                  output_packed_stride +
                                                              global_row_base) = fp8x4;
                            }
                        }

                        if (thread_in_row == 0) {
                            int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                            if (shuffle_scale) {
                                if (global_col < scale_M_pad && scale_col < scale_N_pad) {
                                    int scale_index = compute_shuffle_scale_index(
                                        global_col, scale_col, scale_N_pad);
                                    out_scale[scale_index] = (scale_col < scale_N)
                                                                 ? r_scale_e8m0[pass]
                                                                 : static_cast<uint8_t>(0);
                                }
                            } else {
                                if (scale_col < scale_N) {
                                    out_scale[global_col * scale_stride + scale_col] =
                                        r_scale_e8m0[pass];
                                }
                            }
                        }
                    }

                    if (shuffle_scale && thread_in_row == 0 && global_col >= N &&
                        global_col < scale_M_pad) {
                        int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                        if (scale_col < scale_N_pad) {
                            int scale_index =
                                compute_shuffle_scale_index(global_col, scale_col, scale_N_pad);
                            out_scale[scale_index] = static_cast<uint8_t>(0);
                        }
                    }
                }
            }
        }
    }
}

/*
 * MXFP8 Dual Quantization with per-group M-axis zero-padding (fused).
 * --------------------------------------------------------------------
 * Same as ``quantize_mxfp8_dual_kernel`` but each per-group region is
 * zero-padded along M up to a 128 multiple in the OUTPUT tensors, with no
 * intermediate padded copy of ``input``.  The kernel grid covers the
 * already-padded M extent (``M_pad = total_M_padded``); within each
 * 128-row tile (which by construction is fully contained in a single
 * group thanks to ``group_offs_padded_colwise`` being multiple of BLOCK_M=128):
 *
 *   - Real rows (input row index = ``group_offs[g] + (global_row -
 *     group_offs_padded_colwise[g])``) are loaded from ``input``.
 *   - Padded rows (``global_row >= group_offs_padded_colwise[g] + M_g``) are
 *     treated as zero data; their per-row / per-32 amax becomes 0 so we
 *     force scale = 1.0 (E8M0_EXPONENT_BIAS) to keep output fp8 = 0
 *     instead of NaN from a 0/0 conversion.
 */
template <typename IType, typename OType, bool ROWWISE_USE_2D_BLOCK = false,
          bool COLWISE_USE_2D_BLOCK = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK, 4) void grouped_quantize_mxfp8_dual_kernel(
    const IType *__restrict__ input, OType *__restrict__ rowwise_fp8,
    uint8_t *__restrict__ rowwise_scale, OType *__restrict__ colwise_fp8,
    uint8_t *__restrict__ colwise_scale, const int64_t *__restrict__ group_offs,
    const int64_t *__restrict__ group_offs_padded_colwise,
    const int64_t *__restrict__ group_offs_padded_rowwise, const int G, const int N,
    const int M_pad, const int N_pad, const int rowwise_scale_stride,
    const int colwise_scale_stride, const int rowwise_scale_N, const int rowwise_scale_M_pad,
    const int rowwise_scale_N_pad, const int colwise_scale_M, const int colwise_scale_N,
    const int colwise_scale_M_pad, const int colwise_scale_N_pad, const bool shuffle_rowwise,
    const bool shuffle_colwise, const bool shuffle_rowwise_scale,
    const bool shuffle_colwise_scale, const NbSign nb) {
    constexpr bool kIshalf = std::is_same_v<IType, dtype::float16>;

    const int tid           = threadIdx.x;
    const int warp_id       = tid / WARP_SIZE;
    const int lane_id       = tid % WARP_SIZE;
    const int row_in_warp   = lane_id / THREADS_PER_ROW;
    const int thread_in_row = lane_id % THREADS_PER_ROW;

    const int block_m = blockIdx.x;
    const int block_n = blockIdx.y;
    const int base_m  = block_m * BLOCK_M;
    const int base_n  = block_n * BLOCK_N;

    const int K_packed = N_pad;
    const int M_packed = M_pad;

    constexpr int ROWS_PER_PASS   = WARP_SIZE / THREADS_PER_ROW;
    constexpr int PASSES_PER_TILE = MXFP8_BLOCK_SIZE / ROWS_PER_PASS;
    constexpr int TOTAL_CHUNKS    = NUM_CHUNKS_M * NUM_CHUNKS_N;

    // Per-tile group lookup.  base_m and group_offs_padded_colwise are both
    // multiples of BLOCK_M (=128), so the entire 128-row tile lives in
    // exactly one group — or *beyond* the last group when the grid is
    // launched on a host-known upper bound (output tensors are always
    // sized at the conservative ``M_pad_upper``; only
    // ``[0, group_offs_padded_colwise[G])`` rows correspond to real groups).
    //
    // For an OOB tile we still execute the full kernel but force every
    // row to take the zero-pad branch (``real_end_in_pad <= base_m``).
    // Outputs end up as all-zero FP8 with scale = 1.0 (the same
    // convention the kernel already uses for ``amax == 0`` tiles), so
    // downstream consumers (preshuffle + GEMM) are race-free even
    // though they read across the over-allocated region.
    __shared__ int64_t s_group_offs_orig;
    __shared__ int64_t s_group_offs_pad;
    __shared__ int64_t s_group_offs_pad_row;
    __shared__ int64_t s_real_end_in_pad;
    if (tid == 0) {
        int g = -1;
        for (int i = 0; i < G; ++i) {
            if (base_m >= group_offs_padded_colwise[i] &&
                base_m < group_offs_padded_colwise[i + 1]) {
                g = i;
                break;
            }
        }
        if (g >= 0) {
            s_group_offs_orig    = group_offs[g];
            s_group_offs_pad     = group_offs_padded_colwise[g];
            s_group_offs_pad_row = group_offs_padded_rowwise[g];
            s_real_end_in_pad = group_offs_padded_colwise[g] + (group_offs[g + 1] - group_offs[g]);
        } else {
            s_group_offs_orig    = 0;
            s_group_offs_pad     = base_m;
            s_group_offs_pad_row = base_m;
            s_real_end_in_pad    = base_m; // every row falls into zero-pad branch
        }
    }
    __syncthreads();
    const int64_t group_offs_orig    = s_group_offs_orig;
    const int64_t group_offs_pad     = s_group_offs_pad;
    const int64_t group_offs_pad_row = s_group_offs_pad_row;
    const int64_t real_end_in_pad    = s_real_end_in_pad;

    __shared__ uint16_t s_tile[WARPS_PER_BLOCK][MXFP8_BLOCK_SIZE][MXFP8_BLOCK_SIZE + SMEM_PADDING];
    __shared__ uint32_t
        s_colwise_fp8[NUM_CHUNKS_N][MXFP8_BLOCK_SIZE][NUM_CHUNKS_M * THREADS_PER_ROW];
    __shared__ uint8_t s_colwise_scale[NUM_CHUNKS_N][MXFP8_BLOCK_SIZE][NUM_CHUNKS_M];

    for (int round = 0; round < TOTAL_CHUNKS; round += WARPS_PER_BLOCK) {
        const int chunk_idx = round + warp_id;
        if (chunk_idx >= TOTAL_CHUNKS)
            break;

        const int chunk_m = chunk_idx / NUM_CHUNKS_N;
        const int chunk_n = chunk_idx % NUM_CHUNKS_N;
        const int tile_m  = base_m + chunk_m * MXFP8_BLOCK_SIZE;
        const int tile_n  = base_n + chunk_n * MXFP8_BLOCK_SIZE;

        // ---------------- Load tile (input row remap + zero pad) -----------------
        uint64_t r_tile[PASSES_PER_TILE];
        {
            const auto *input_u16  = reinterpret_cast<const uint16_t *>(input);
            const int   col_base   = thread_in_row * ELEMS_PER_THREAD;
            const int   global_col = tile_n + col_base;

#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                uint64_t packed = 0;
                if (global_row < real_end_in_pad) {
                    const int64_t input_row =
                        group_offs_orig + (static_cast<int64_t>(global_row) - group_offs_pad);
                    const int64_t row_offset = input_row * N + global_col;
                    if (global_col + ELEMS_PER_THREAD - 1 < N) {
                        packed = __ldg(reinterpret_cast<const uint64_t *>(&input_u16[row_offset]));
                    } else {
                        uint16_t s0 = (global_col < N) ? __ldg(&input_u16[row_offset]) : 0;
                        uint16_t s1 = (global_col + 1 < N) ? __ldg(&input_u16[row_offset + 1]) : 0;
                        uint16_t s2 = (global_col + 2 < N) ? __ldg(&input_u16[row_offset + 2]) : 0;
                        uint16_t s3 = (global_col + 3 < N) ? __ldg(&input_u16[row_offset + 3]) : 0;
                        packed = (uint64_t) s0 | ((uint64_t) s1 << 16) | ((uint64_t) s2 << 32) |
                                 ((uint64_t) s3 << 48);
                    }
                }

                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base]) =
                    (uint32_t) packed;
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 2]) =
                    (uint32_t) (packed >> 32);

                r_tile[pass] = packed;
            }
        }

        // ---------------- Rowwise: amax + scale (with zero-amax safe path) -------
        float r_rowwise_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_rowwise_amax[PASSES_PER_TILE];

#pragma unroll
        for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
            r_rowwise_vals[pass][0] = r_rowwise_vals[pass][1] = r_rowwise_vals[pass][2] =
                r_rowwise_vals[pass][3]                       = 0.f;
            r_rowwise_amax[pass]                              = 0.f;

            const int global_row = tile_m + pass * ROWS_PER_PASS + row_in_warp;
            if (global_row < real_end_in_pad) {
                packed_uint16x4_to_floatx4<kIshalf>(
                    r_tile[pass], r_rowwise_vals[pass][0], r_rowwise_vals[pass][1],
                    r_rowwise_vals[pass][2], r_rowwise_vals[pass][3]);
                float local_amax =
                    fmaxf(fmaxf(fabsf(r_rowwise_vals[pass][0]), fabsf(r_rowwise_vals[pass][1])),
                          fmaxf(fabsf(r_rowwise_vals[pass][2]), fabsf(r_rowwise_vals[pass][3])));
                r_rowwise_amax[pass] = warp_reduce_max_8_dpp(local_amax);
            }
        }

        float   r_rowwise_scale_native[PASSES_PER_TILE];
        uint8_t r_rowwise_scale_e8m0[PASSES_PER_TILE];

        if constexpr (ROWWISE_USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                tile_amax = fmaxf(tile_amax, r_rowwise_amax[p]);
            tile_amax = warp_reduce_max_64_dpp(tile_amax);
            float   r_scale_native;
            uint8_t r_scale_e8m0;
            if (tile_amax == 0.f) {
                r_scale_native = 1.0f;
                r_scale_e8m0   = E8M0_EXPONENT_BIAS;
            } else {
                compute_tile_scale<OType>(tile_amax, r_scale_native, r_scale_e8m0);
            }
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                r_rowwise_scale_native[p] = r_scale_native;
                r_rowwise_scale_e8m0[p]   = r_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                if (r_rowwise_amax[p] == 0.f) {
                    r_rowwise_scale_native[p] = 1.0f;
                    r_rowwise_scale_e8m0[p]   = E8M0_EXPONENT_BIAS;
                } else {
                    compute_tile_scale<OType>(r_rowwise_amax[p], r_rowwise_scale_native[p],
                                              r_rowwise_scale_e8m0[p]);
                }
            }
        }

        // ---------------- Rowwise: store FP8 + scale (32-padded M layout) -------
        // Rowwise pads each group's M to MXFP8_GROUP_M_PADDING_ALIGN_SIZE (32): the
        // real row at padded-128 position ``global_row`` is scattered to its
        // 32-padded position ``row_out``.  Only real rows (< real_end_in_pad) are
        // written.  Colwise below keeps the 128-padded layout (wgrad K-reduction).
        {
            const int col_base   = thread_in_row * ELEMS_PER_THREAD;
            const int global_col = tile_n + col_base;

            const uint32_t nb_ralt  = nb_alt_bit(nb.row_mode, global_col);
            const uint32_t nb_rbits = nb_chunk_bits(
                nb.row_mode, nb.row_key,
                static_cast<uint32_t>(group_offs_orig + (static_cast<int64_t>(tile_m) - group_offs_pad)), lane_id);
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                if (global_row < real_end_in_pad) {
                    const int64_t row_out =
                        group_offs_pad_row + (static_cast<int64_t>(global_row) - group_offs_pad);
                    uint32_t fp8x4 = cvt_f32x4_to_fp8x4<OType>(
                        r_rowwise_vals[pass][0], r_rowwise_vals[pass][1], r_rowwise_vals[pass][2],
                        r_rowwise_vals[pass][3], r_rowwise_scale_native[pass]);
                    fp8x4 ^= nb_sel4((nb_rbits >> local_row) ^ nb_ralt); // sign-scheme rowwise sign

                    if (global_col < N_pad) {
                        if (shuffle_rowwise) {
                            int shuffled_idx = compute_shuffled_index<OType>(
                                static_cast<int>(row_out), global_col, K_packed);
                            *reinterpret_cast<uint32_t *>(rowwise_fp8 + shuffled_idx) = fp8x4;
                        } else {
                            *reinterpret_cast<uint32_t *>(rowwise_fp8 + row_out * K_packed +
                                                          global_col) = fp8x4;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                        if (shuffle_rowwise_scale) {
                            if (scale_col < rowwise_scale_N && row_out < rowwise_scale_M_pad &&
                                scale_col < rowwise_scale_N_pad) {
                                int idx = compute_shuffle_scale_index(
                                    static_cast<int>(row_out), scale_col, rowwise_scale_N_pad);
                                rowwise_scale[idx] = r_rowwise_scale_e8m0[pass];
                            }
                        } else {
                            if (scale_col < rowwise_scale_N) {
                                rowwise_scale[row_out * rowwise_scale_stride + scale_col] =
                                    r_rowwise_scale_e8m0[pass];
                            }
                        }
                    }
                }
            }
        }

        __syncthreads();

        // ---------------- Colwise: amax + scale (with zero-amax safe path) -------
        float r_colwise_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_colwise_amax[PASSES_PER_TILE];
        {
            const int row_base = thread_in_row * ELEMS_PER_THREAD;
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_col = tile_n + local_col;

                r_colwise_vals[pass][0] = r_colwise_vals[pass][1] = r_colwise_vals[pass][2] =
                    r_colwise_vals[pass][3]                       = 0.f;
                r_colwise_amax[pass]                              = 0.f;

                if (global_col < N) {
                    r_colwise_vals[pass][0] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base][local_col]);
                    r_colwise_vals[pass][1] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 1][local_col]);
                    r_colwise_vals[pass][2] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 2][local_col]);
                    r_colwise_vals[pass][3] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 3][local_col]);

                    float local_amax = fmaxf(
                        fmaxf(fabsf(r_colwise_vals[pass][0]), fabsf(r_colwise_vals[pass][1])),
                        fmaxf(fabsf(r_colwise_vals[pass][2]), fabsf(r_colwise_vals[pass][3])));
                    r_colwise_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                }
            }
        }

        float   r_colwise_scale_native[PASSES_PER_TILE];
        uint8_t r_colwise_scale_e8m0[PASSES_PER_TILE];

        if constexpr (COLWISE_USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                tile_amax = fmaxf(tile_amax, r_colwise_amax[p]);
            tile_amax = warp_reduce_max_64_dpp(tile_amax);
            float   r_scale_native;
            uint8_t r_scale_e8m0;
            if (tile_amax == 0.f) {
                r_scale_native = 1.0f;
                r_scale_e8m0   = E8M0_EXPONENT_BIAS;
            } else {
                compute_tile_scale<OType>(tile_amax, r_scale_native, r_scale_e8m0);
            }
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                r_colwise_scale_native[p] = r_scale_native;
                r_colwise_scale_e8m0[p]   = r_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                if (r_colwise_amax[p] == 0.f) {
                    r_colwise_scale_native[p] = 1.0f;
                    r_colwise_scale_e8m0[p]   = E8M0_EXPONENT_BIAS;
                } else {
                    compute_tile_scale<OType>(r_colwise_amax[p], r_colwise_scale_native[p],
                                              r_colwise_scale_e8m0[p]);
                }
            }
        }

        // ---------------- Colwise: store FP8 + scale ----------------------------
        {
            const int row_base        = thread_in_row * ELEMS_PER_THREAD;
            const int global_row_base = tile_m + row_base;

            const uint32_t nb_calt  = nb_alt_bit(nb.col_mode, global_row_base);
            const uint32_t nb_cbits = nb_chunk_bits(nb.col_mode, nb.col_key, static_cast<uint32_t>(tile_n), lane_id);
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_col = tile_n + local_col;

                if (global_col < N) {
                    uint32_t fp8x4 = cvt_f32x4_to_fp8x4<OType>(
                        r_colwise_vals[pass][0], r_colwise_vals[pass][1], r_colwise_vals[pass][2],
                        r_colwise_vals[pass][3], r_colwise_scale_native[pass]);
                    fp8x4 ^= nb_sel4((nb_cbits >> local_col) ^ nb_calt); // sign-scheme colwise sign

                    if (global_row_base < M_pad) {
                        if (shuffle_colwise) {
                            int shuffled_idx = compute_shuffled_index<OType>(
                                global_col, global_row_base, M_packed);
                            *reinterpret_cast<uint32_t *>(colwise_fp8 + shuffled_idx) = fp8x4;
                        } else {
                            s_colwise_fp8[chunk_n][pass * ROWS_PER_PASS + row_in_warp]
                                         [chunk_m * THREADS_PER_ROW + thread_in_row] = fp8x4;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                        if (shuffle_colwise_scale) {
                            if (scale_col < colwise_scale_N && global_col < colwise_scale_M_pad &&
                                scale_col < colwise_scale_N_pad) {
                                int idx = compute_shuffle_scale_index(global_col, scale_col,
                                                                      colwise_scale_N_pad);
                                colwise_scale[idx] = r_colwise_scale_e8m0[pass];
                            }
                        } else {
                            s_colwise_scale[chunk_n][pass * ROWS_PER_PASS + row_in_warp][chunk_m] =
                                (scale_col < colwise_scale_N) ? r_colwise_scale_e8m0[pass]
                                                              : E8M0_EXPONENT_BIAS;
                        }
                    }
                }
            }
        }
    }

    // Coalesced colwise FP8/scale write-out from LDS (non-shuffle path).
    {
        if (!shuffle_colwise || !shuffle_colwise_scale) {
            __syncthreads();
        }

        if (!shuffle_colwise_scale) {
            constexpr int SCALE_ITEMS = NUM_CHUNKS_N * MXFP8_BLOCK_SIZE * NUM_CHUNKS_M;
            static_assert(SCALE_ITEMS <= THREADS_PER_BLOCK,
                          "Scale write mapping expects <= one item per thread");
            if (tid < SCALE_ITEMS) {
                const int n_chunk      = tid / (MXFP8_BLOCK_SIZE * NUM_CHUNKS_M);
                const int local_tid    = tid % (MXFP8_BLOCK_SIZE * NUM_CHUNKS_M);
                const int col_in_chunk = local_tid / NUM_CHUNKS_M;
                const int m_chunk      = local_tid % NUM_CHUNKS_M;

                const int global_col = base_n + n_chunk * MXFP8_BLOCK_SIZE + col_in_chunk;
                const int scale_col  = block_m * NUM_CHUNKS_M + m_chunk;

                if (scale_col < colwise_scale_N && global_col < N) {
                    const uint8_t scale_val = s_colwise_scale[n_chunk][col_in_chunk][m_chunk];
                    colwise_scale[global_col * colwise_scale_stride + scale_col] = scale_val;
                }
            }
        }

        if (!shuffle_colwise) {
            constexpr int ITEMS_PER_COL = NUM_CHUNKS_M * THREADS_PER_ROW;
            constexpr int SEGS_PER_COL  = ITEMS_PER_COL / 4;
            constexpr int TOTAL_SEGS    = NUM_CHUNKS_N * MXFP8_BLOCK_SIZE * SEGS_PER_COL;
            static_assert(ITEMS_PER_COL % 4 == 0, "ITEMS_PER_COL must be divisible by 4");
            static_assert(TOTAL_SEGS % THREADS_PER_BLOCK == 0,
                          "Thread count must evenly cover all colwise FP8 segments");

#pragma unroll
            for (int item = tid; item < TOTAL_SEGS; item += THREADS_PER_BLOCK) {
                const int n_chunk      = item / (MXFP8_BLOCK_SIZE * SEGS_PER_COL);
                const int local_tid    = item % (MXFP8_BLOCK_SIZE * SEGS_PER_COL);
                const int col_in_chunk = local_tid / SEGS_PER_COL;
                const int seg          = local_tid % SEGS_PER_COL;

                const int global_col = base_n + n_chunk * MXFP8_BLOCK_SIZE + col_in_chunk;
                if (global_col < N) {
                    const uint4 data = *reinterpret_cast<const uint4 *>(
                        &s_colwise_fp8[n_chunk][col_in_chunk][seg * 4]);
                    const int row_start = base_m + seg * (4 * ELEMS_PER_THREAD);
                    if (row_start < M_pad) {
                        *reinterpret_cast<uint4 *>(
                            colwise_fp8 + static_cast<int64_t>(global_col) * M_packed + row_start) =
                            data;
                    }
                }
            }
        }
    }
}

template <typename IType, typename OType>
void grouped_quantize_mxfp8_dual_impl(
    const IType *input, OType *rowwise_output, uint8_t *rowwise_scale, OType *colwise_output,
    uint8_t *colwise_scale, const int64_t *group_offs, const int64_t *group_offs_padded_colwise,
    const int64_t *group_offs_padded_rowwise, int G, int total_M, int N, int N_pad,
    int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(rowwise_recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(colwise_recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(rowwise_recipe.use_sr == false, "MXFP8 not support SR");
    PRIMUS_TURBO_CHECK(colwise_recipe.use_sr == false, "MXFP8 not support SR");

    // Colwise output / tile-iteration M extent is 128 (BLOCK_M) aligned per group;
    // matches the M_pad_col the caller uses to size the colwise output tensor.
    const int total_M_padded = (total_M + G * BLOCK_M + BLOCK_M - 1) / BLOCK_M * BLOCK_M;

    dim3 grid((total_M_padded + BLOCK_M - 1) / BLOCK_M, (N_pad + BLOCK_N - 1) / BLOCK_N);
    dim3 block(warp_size() * WARPS_PER_BLOCK);
    const NbSign nb = nb_take();

#define QUANTIZE_MXFP8_DUAL_GROUPED                                                                \
    input, rowwise_output, rowwise_scale, colwise_output, colwise_scale, group_offs,               \
        group_offs_padded_colwise, group_offs_padded_rowwise, G, N, total_M_padded, N_pad,         \
        rowwise_scale_stride, colwise_scale_stride, rowwise_scale_N, rowwise_scale_M_pad,          \
        rowwise_scale_N_pad, colwise_scale_M, colwise_scale_N, colwise_scale_M_pad,                \
        colwise_scale_N_pad, rowwise_recipe.shuffle_out, colwise_recipe.shuffle_out,               \
        rowwise_recipe.shuffle_scale, colwise_recipe.shuffle_scale, nb

#define QUANTIZE_MXFP8_DUAL_GROUPED_LAUNCH(ROWWISE_USE_2D_BLOCK, COLWISE_USE_2D_BLOCK)             \
    grouped_quantize_mxfp8_dual_kernel<IType, OType, ROWWISE_USE_2D_BLOCK, COLWISE_USE_2D_BLOCK>   \
        <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_DUAL_GROUPED)

    if (rowwise_recipe.use_2d_block) {
        if (colwise_recipe.use_2d_block) {
            QUANTIZE_MXFP8_DUAL_GROUPED_LAUNCH(true, true);
        } else {
            QUANTIZE_MXFP8_DUAL_GROUPED_LAUNCH(true, false);
        }
    } else {
        if (colwise_recipe.use_2d_block) {
            QUANTIZE_MXFP8_DUAL_GROUPED_LAUNCH(false, true);
        } else {
            QUANTIZE_MXFP8_DUAL_GROUPED_LAUNCH(false, false);
        }
    }

#undef QUANTIZE_MXFP8_DUAL_GROUPED_LAUNCH
#undef QUANTIZE_MXFP8_DUAL_GROUPED
}

template void grouped_quantize_mxfp8_dual_impl<dtype::float16, dtype::float8_e5m2>(
    const dtype::float16 *x, dtype::float8_e5m2 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e5m2 *colwise_output, uint8_t *colwise_scale, const int64_t *group_offs,
    const int64_t *group_offs_padded_colwise, const int64_t *group_offs_padded_rowwise, int G,
    int total_M_padded, int N, int N_pad, int rowwise_scale_stride, int colwise_scale_stride,
    int rowwise_scale_N, int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
    int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
    ScalingRecipe rowwise_recipe, ScalingRecipe colwise_recipe, hipStream_t stream);
template void grouped_quantize_mxfp8_dual_impl<dtype::bfloat16, dtype::float8_e5m2>(
    const dtype::bfloat16 *x, dtype::float8_e5m2 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e5m2 *colwise_output, uint8_t *colwise_scale, const int64_t *group_offs,
    const int64_t *group_offs_padded_colwise, const int64_t *group_offs_padded_rowwise, int G,
    int total_M_padded, int N, int N_pad, int rowwise_scale_stride, int colwise_scale_stride,
    int rowwise_scale_N, int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
    int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
    ScalingRecipe rowwise_recipe, ScalingRecipe colwise_recipe, hipStream_t stream);
template void grouped_quantize_mxfp8_dual_impl<dtype::float16, dtype::float8_e4m3>(
    const dtype::float16 *x, dtype::float8_e4m3 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e4m3 *colwise_output, uint8_t *colwise_scale, const int64_t *group_offs,
    const int64_t *group_offs_padded_colwise, const int64_t *group_offs_padded_rowwise, int G,
    int total_M_padded, int N, int N_pad, int rowwise_scale_stride, int colwise_scale_stride,
    int rowwise_scale_N, int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
    int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
    ScalingRecipe rowwise_recipe, ScalingRecipe colwise_recipe, hipStream_t stream);
template void grouped_quantize_mxfp8_dual_impl<dtype::bfloat16, dtype::float8_e4m3>(
    const dtype::bfloat16 *x, dtype::float8_e4m3 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e4m3 *colwise_output, uint8_t *colwise_scale, const int64_t *group_offs,
    const int64_t *group_offs_padded_colwise, const int64_t *group_offs_padded_rowwise, int G,
    int total_M_padded, int N, int N_pad, int rowwise_scale_stride, int colwise_scale_stride,
    int rowwise_scale_N, int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
    int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
    ScalingRecipe rowwise_recipe, ScalingRecipe colwise_recipe, hipStream_t stream);

template <typename IType, typename OType>
void grouped_quantize_mxfp8_impl(const IType *input, OType *output, uint8_t *scale,
                                 const int64_t *group_offs, const int64_t *group_offs_padded,
                                 QuantizeMode mode, int G, int total_M, int N, int N_pad,
                                 int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
                                 ScalingRecipe recipe, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(recipe.use_sr == false, "MXFP8 not support SR");

    const int total_M_padded = (total_M + G * BLOCK_M + BLOCK_M - 1) / BLOCK_M * BLOCK_M;

    dim3 grid((total_M_padded + BLOCK_M - 1) / BLOCK_M, (N_pad + BLOCK_N - 1) / BLOCK_N);
    dim3 block(warp_size() * WARPS_PER_BLOCK);

#define QUANTIZE_MXFP8_GROUPED_ARGS                                                                \
    input, output, scale, group_offs, group_offs_padded, G, N, total_M_padded, N_pad,              \
        scale_stride, scale_N, scale_M_pad, scale_N_pad, recipe.shuffle_out, recipe.shuffle_scale

#define QUANTIZE_MXFP8_GROUPED_LAUNCH(USE_2D_BLOCK)                                                \
    if (mode == QuantizeMode::ROWWISE) {                                                           \
        grouped_quantize_mxfp8_kernel<IType, OType, QuantizeMode::ROWWISE, USE_2D_BLOCK>           \
            <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_GROUPED_ARGS);                             \
    } else {                                                                                       \
        grouped_quantize_mxfp8_kernel<IType, OType, QuantizeMode::COLWISE, USE_2D_BLOCK>           \
            <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_GROUPED_ARGS);                             \
    }

    if (recipe.use_2d_block) {
        QUANTIZE_MXFP8_GROUPED_LAUNCH(true);
    } else {
        QUANTIZE_MXFP8_GROUPED_LAUNCH(false);
    }

#undef QUANTIZE_MXFP8_GROUPED_LAUNCH
#undef QUANTIZE_MXFP8_GROUPED_ARGS
}

template void grouped_quantize_mxfp8_impl<dtype::float16, dtype::float8_e5m2>(
    const dtype::float16 *x, dtype::float8_e5m2 *output, uint8_t *scale, const int64_t *group_offs,
    const int64_t *group_offs_padded, QuantizeMode mode, int G, int total_M_padded, int N,
    int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);
template void grouped_quantize_mxfp8_impl<dtype::bfloat16, dtype::float8_e5m2>(
    const dtype::bfloat16 *x, dtype::float8_e5m2 *output, uint8_t *scale, const int64_t *group_offs,
    const int64_t *group_offs_padded, QuantizeMode mode, int G, int total_M_padded, int N,
    int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);
template void grouped_quantize_mxfp8_impl<dtype::float16, dtype::float8_e4m3>(
    const dtype::float16 *x, dtype::float8_e4m3 *output, uint8_t *scale, const int64_t *group_offs,
    const int64_t *group_offs_padded, QuantizeMode mode, int G, int total_M_padded, int N,
    int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);
template void grouped_quantize_mxfp8_impl<dtype::bfloat16, dtype::float8_e4m3>(
    const dtype::bfloat16 *x, dtype::float8_e4m3 *output, uint8_t *scale, const int64_t *group_offs,
    const int64_t *group_offs_padded, QuantizeMode mode, int G, int total_M_padded, int N,
    int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);

template <typename IType, typename OType>
void quantize_mxfp8_dual_impl(const IType *input, OType *rowwise_output, uint8_t *rowwise_scale,
                              OType *colwise_output, uint8_t *colwise_scale, int G, int M, int N,
                              int M_pad, int N_pad, int rowwise_scale_stride,
                              int colwise_scale_stride, int rowwise_scale_N,
                              int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
                              int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
                              ScalingRecipe rowwise_recipe, ScalingRecipe colwise_recipe,
                              hipStream_t stream) {
    // Batched (G > 1) input is handled by replicating the per-matrix grid along
    // blockIdx.z; each z-slice quantizes one (M, N) group offset by its stride.
    dim3 grid((M_pad + BLOCK_M - 1) / BLOCK_M, (N_pad + BLOCK_N - 1) / BLOCK_N, G);
    dim3 block(warp_size() * WARPS_PER_BLOCK);

    PRIMUS_TURBO_CHECK(rowwise_recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(colwise_recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(rowwise_recipe.use_sr == false, "MXFP8 not support SR");
    PRIMUS_TURBO_CHECK(colwise_recipe.use_sr == false, "MXFP8 not support SR");

    // Per-group strides into the contiguous (G, ...) output/scale buffers. The
    // scale buffers' leading dim is shuffle-padded (M_pad/N rounded to 256) when
    // shuffle_scale is set, otherwise tightly M/N rows.
    const int64_t input_per_group_stride       = (int64_t) M * N;
    const int64_t rowwise_fp8_per_group_stride = (int64_t) M * N_pad;
    const int64_t colwise_fp8_per_group_stride = (int64_t) N * M_pad;
    const int64_t rowwise_scale_per_group_stride =
        (int64_t) (rowwise_recipe.shuffle_scale ? rowwise_scale_M_pad : M) * rowwise_scale_stride;
    const int64_t colwise_scale_per_group_stride =
        (int64_t) (colwise_recipe.shuffle_scale ? colwise_scale_M_pad : colwise_scale_M) *
        colwise_scale_stride;

    const NbSign nb = nb_take();

#define QUANTIZE_MXFP8_DUAL                                                                        \
    input, rowwise_output, rowwise_scale, colwise_output, colwise_scale, M, N, M_pad, N_pad,       \
        rowwise_scale_stride, colwise_scale_stride, rowwise_scale_N, rowwise_scale_M_pad,          \
        rowwise_scale_N_pad, colwise_scale_M, colwise_scale_N, colwise_scale_M_pad,                \
        colwise_scale_N_pad, rowwise_recipe.shuffle_out, colwise_recipe.shuffle_out,               \
        rowwise_recipe.shuffle_scale, colwise_recipe.shuffle_scale, input_per_group_stride,        \
        rowwise_fp8_per_group_stride, rowwise_scale_per_group_stride,                              \
        colwise_fp8_per_group_stride, colwise_scale_per_group_stride, nb

#define QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(ROWWISE_USE_2D_BLOCK, COLWISE_USE_2D_BLOCK)              \
    quantize_mxfp8_dual_kernel<IType, OType, ROWWISE_USE_2D_BLOCK, COLWISE_USE_2D_BLOCK>           \
        <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_DUAL)

#define DISPATCH_QUANTIZE_MXFP8_DUAL_WITH_2D()                                                     \
    if (rowwise_recipe.use_2d_block) {                                                             \
        if (colwise_recipe.use_2d_block) {                                                         \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(true, true);                                         \
        } else {                                                                                   \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(true, false);                                        \
        }                                                                                          \
    } else {                                                                                       \
        if (colwise_recipe.use_2d_block) {                                                         \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(false, true);                                        \
        } else {                                                                                   \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(false, false);                                       \
        }                                                                                          \
    }
    // launch kernel
    DISPATCH_QUANTIZE_MXFP8_DUAL_WITH_2D()

#undef DISPATCH_QUANTIZE_MXFP8_DUAL_WITH_2D
#undef QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL
#undef QUANTIZE_MXFP8_DUAL
}

template void quantize_mxfp8_dual_impl<dtype::float16, dtype::float8_e5m2>(
    const dtype::float16 *x, dtype::float8_e5m2 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e5m2 *colwise_output, uint8_t *colwise_scale, int G, int M, int N, int M_pad,
    int N_pad, int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);
template void quantize_mxfp8_dual_impl<dtype::bfloat16, dtype::float8_e5m2>(
    const dtype::bfloat16 *x, dtype::float8_e5m2 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e5m2 *colwise_output, uint8_t *colwise_scale, int G, int M, int N, int M_pad,
    int N_pad, int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);
template void quantize_mxfp8_dual_impl<dtype::float16, dtype::float8_e4m3>(
    const dtype::float16 *x, dtype::float8_e4m3 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e4m3 *colwise_output, uint8_t *colwise_scale, int G, int M, int N, int M_pad,
    int N_pad, int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);
template void quantize_mxfp8_dual_impl<dtype::bfloat16, dtype::float8_e4m3>(
    const dtype::bfloat16 *x, dtype::float8_e4m3 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e4m3 *colwise_output, uint8_t *colwise_scale, int G, int M, int N, int M_pad,
    int N_pad, int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);

template <typename IType, typename OType>
void quantize_mxfp8_impl(const IType *input, OType *output, uint8_t *scale, QuantizeMode mode,
                         int G, int M, int N, int M_pad, int N_pad, int scale_stride, int scale_N,
                         int scale_M_pad, int scale_N_pad, ScalingRecipe recipe,
                         hipStream_t stream) {
    // Batched (G > 1) input replicates the per-matrix grid along blockIdx.z;
    // each z-slice quantizes one (M, N) group offset by its per-group stride.
    dim3 grid((M_pad + BLOCK_M - 1) / BLOCK_M, (N_pad + BLOCK_N - 1) / BLOCK_N, G);
    dim3 block(warp_size() * WARPS_PER_BLOCK);

    PRIMUS_TURBO_CHECK(recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(recipe.use_sr == false, "MXFP8 not support SR");

    // Per-group strides into the contiguous (G, ...) output / scale buffers.
    // Output layout depends on mode: rowwise (M, N_pad), colwise (N, M_pad).
    // Scale leading dim is shuffle-padded to 256 when shuffle_scale is set,
    // otherwise tightly M (rowwise) / N (colwise) rows.
    const bool    is_rowwise               = (mode == QuantizeMode::ROWWISE);
    const int64_t input_per_group_stride   = (int64_t) M * N;
    const int64_t out_fp8_per_group_stride = is_rowwise ? (int64_t) M * N_pad : (int64_t) N * M_pad;
    const int64_t out_scale_per_group_stride =
        (int64_t) (recipe.shuffle_scale ? scale_M_pad : (is_rowwise ? M : N)) * scale_stride;

#define QUANTIZE_MXFP8_KERNEL_ARGS                                                                 \
    input, output, scale, M, N, M_pad, N_pad, scale_stride, scale_N, scale_M_pad, scale_N_pad,     \
        recipe.shuffle_out, recipe.shuffle_scale, input_per_group_stride,                          \
        out_fp8_per_group_stride, out_scale_per_group_stride

#define QUANTIZE_MXFP8_LAUNCH_KERNEL(USE_2D_BLOCK)                                                 \
    if (mode == QuantizeMode::ROWWISE) {                                                           \
        quantize_mxfp8_kernel<IType, OType, QuantizeMode::ROWWISE, USE_2D_BLOCK>                   \
            <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_KERNEL_ARGS);                              \
    } else {                                                                                       \
        quantize_mxfp8_kernel<IType, OType, QuantizeMode::COLWISE, USE_2D_BLOCK>                   \
            <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_KERNEL_ARGS);                              \
    }

#define DISPATCH_QUANTIZE_MXFP8_WITH_2D()                                                          \
    if (recipe.use_2d_block) {                                                                     \
        QUANTIZE_MXFP8_LAUNCH_KERNEL(true);                                                        \
    } else {                                                                                       \
        QUANTIZE_MXFP8_LAUNCH_KERNEL(false);                                                       \
    }

    // launch kernel
    DISPATCH_QUANTIZE_MXFP8_WITH_2D()

#undef DISPATCH_QUANTIZE_MXFP8_WITH_2D
#undef QUANTIZE_MXFP8_LAUNCH_KERNEL
#undef QUANTIZE_MXFP8_KERNEL_ARGS
}

template void quantize_mxfp8_impl<dtype::float16, dtype::float8_e5m2>(
    const dtype::float16 *x, dtype::float8_e5m2 *output, uint8_t *scale, QuantizeMode mode, int G,
    int M, int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad,
    int scale_N_pad, ScalingRecipe recipe, hipStream_t stream);
template void quantize_mxfp8_impl<dtype::bfloat16, dtype::float8_e5m2>(
    const dtype::bfloat16 *x, dtype::float8_e5m2 *output, uint8_t *scale, QuantizeMode mode, int G,
    int M, int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad,
    int scale_N_pad, ScalingRecipe recipe, hipStream_t stream);
template void quantize_mxfp8_impl<dtype::float16, dtype::float8_e4m3>(
    const dtype::float16 *x, dtype::float8_e4m3 *output, uint8_t *scale, QuantizeMode mode, int G,
    int M, int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad,
    int scale_N_pad, ScalingRecipe recipe, hipStream_t stream);
template void quantize_mxfp8_impl<dtype::bfloat16, dtype::float8_e4m3>(
    const dtype::bfloat16 *x, dtype::float8_e4m3 *output, uint8_t *scale, QuantizeMode mode, int G,
    int M, int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad,
    int scale_N_pad, ScalingRecipe recipe, hipStream_t stream);

// ========================================================================
// Grouped Padded Layout
// ========================================================================
//
// Compute per-group padded lens/offs on the GPU.  Single-thread kernel:
// G is typically 4–64 so the serial loop is negligible relative to the
// avoided D2H sync.

__global__ void compute_padded_layout_kernel(const int64_t *__restrict__ group_lens,
                                             int64_t *__restrict__ group_lens_padded,
                                             int64_t *__restrict__ group_offs_padded, int G,
                                             int64_t align) {
    if (threadIdx.x != 0)
        return;
    int64_t offset       = 0;
    group_offs_padded[0] = 0;
    for (int i = 0; i < G; ++i) {
        int64_t m_pad        = (group_lens[i] + align - 1) / align * align;
        group_lens_padded[i] = m_pad;
        offset += m_pad;
        group_offs_padded[i + 1] = offset;
    }
}

void compute_padded_layout_gpu(const int64_t *group_lens, int64_t *group_lens_padded,
                               int64_t *group_offs_padded, int G, int64_t align,
                               hipStream_t stream) {
    compute_padded_layout_kernel<<<1, 1, 0, stream>>>(group_lens, group_lens_padded,
                                                      group_offs_padded, G, align);
}

} // namespace primus_turbo
