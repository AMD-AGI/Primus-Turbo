/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// XLA FFI handlers for the HIP MoE permute / unpermute kernels (csrc/kernels/moe_permute).
//
// row_id_map is int32 [R + 1, 2L + 1] (R tokens, L local experts). Rows [0, R) are the kernels'
// layout (permute_preprocessing_kernel): per token, the 1-based destination rows of its kept
// (token, expert) pairs in ascending expert order, then the matching top-k columns, then the count.
// Row R holds metadata (kMeta* below) so permute/unpermute need no extra operands:
//   [kMetaNumRows]       R. Passed to the kernels as their dispatched-token bound, so every token
//                        row is walked: the kernels' own count (tokens with at least one routed
//                        expert) is only a valid bound when the routed tokens form a prefix.
//   [kMetaNumDispatched] Tokens with at least one routed expert (preprocessing's count).
//   [kMetaKeptRows]      Kept (token, expert) pairs = sum(group_sizes) = written rows of permute.
//
// Every output is fully written: XLA may read every element of a buffer.

#include "primus_turbo/moe_permute.h"
#include "jax/extensions.h"
#include "primus_turbo/common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace primus_turbo::jax {

using namespace primus_turbo::dtype;

namespace {

constexpr int64_t kMetaNumRows       = 0;
constexpr int64_t kMetaNumDispatched = 1;
constexpr int64_t kMetaKeptRows      = 2;

constexpr int     kZeroTailThreads   = 256;
constexpr int64_t kZeroTailMaxBlocks = 1024;

ffi::Error invalid(const std::string &msg) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, msg);
}

bool is_16bit_float(ffi::DataType t) {
    return t == ffi::DataType::BF16 || t == ffi::DataType::F16;
}

// row_id_map must be [num_tokens + 1, 2 * L + 1]; returns L, or -1 on a bad shape.
int64_t num_local_experts_of(const ffi::Buffer<ffi::S32> &row_id_map, int64_t num_tokens) {
    const auto d = row_id_map.dimensions();
    if (d.size() != 2 || d[0] != num_tokens + 1 || d[1] < 3 || d[1] % 2 == 0)
        return -1;
    return (d[1] - 1) / 2;
}

// Post-preprocessing: int32 group sizes, bool overflow, metadata row.
__global__ void permute_preprocess_finalize_kernel(const int64_t *tokens_per_expert,
                                                   const int *overflow_flag, int num_local_experts,
                                                   int num_tokens, int *meta, int *group_sizes,
                                                   bool *overflow) {
    __shared__ int s_total;
    if (threadIdx.x == 0)
        s_total = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < num_local_experts; e += blockDim.x) {
        const int n    = static_cast<int>(tokens_per_expert[e]);
        group_sizes[e] = n;
        atomicAdd(&s_total, n);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        meta[kMetaNumRows]  = num_tokens;
        meta[kMetaKeptRows] = s_total;
        *overflow           = *overflow_flag != 0;
    }
}

// Zero rows [kept, num_rows) of permuted ([num_rows, row_int4] int4 packs) and of permuted_probs:
// permute_kernel writes exactly rows [0, kept).
__global__ void zero_permuted_tail_kernel(int4 *permuted, float *permuted_probs, const int *meta,
                                          int64_t num_rows, int64_t row_int4) {
    const int64_t k      = meta[kMetaKeptRows];
    const int64_t kept   = k < 0 ? 0 : (k > num_rows ? num_rows : k);
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int4    zero4  = make_int4(0, 0, 0, 0);
    for (int64_t i = kept * row_int4 + tid; i < num_rows * row_int4; i += stride)
        permuted[i] = zero4;
    if (permuted_probs != nullptr) {
        for (int64_t i = kept + tid; i < num_rows; i += stride)
            permuted_probs[i] = 0.0f;
    }
}

} // namespace

//==================================================================
//  Preprocessing
//==================================================================
// topk_idx [R, K] int32: local expert id in [0, L), anything else is unrouted. workspace is int32
// [2L + 2]: tokens_per_expert (int64 [L]) followed by the kernel's int32 overflow flag.
ffi::Error MoEPermutePreprocessFFI(hipStream_t stream, ffi::Buffer<ffi::S32> topk_idx,
                                   int64_t num_local_experts, int64_t capacity,
                                   ffi::Result<ffi::Buffer<ffi::S32>>  row_id_map,
                                   ffi::Result<ffi::Buffer<ffi::S32>>  group_sizes,
                                   ffi::Result<ffi::Buffer<ffi::PRED>> overflow,
                                   ffi::Result<ffi::Buffer<ffi::S32>>  workspace) {
    const auto idx_dims = topk_idx.dimensions();
    if (idx_dims.size() != 2)
        return invalid("moe_permute_preprocess: topk_idx must be 2D [num_tokens, num_topk]");
    const int64_t R = idx_dims[0], K = idx_dims[1], L = num_local_experts;
    if (L <= 0 || L >= 512)
        return invalid("moe_permute_preprocess: num_local_experts must be in [1, 511]");
    if (K <= 0)
        return invalid("moe_permute_preprocess: num_topk must be > 0");
    if (capacity <= 0 || capacity > INT32_MAX)
        return invalid("moe_permute_preprocess: capacity must be in [1, 2^31)");
    if (num_local_experts_of(*row_id_map, R) != L)
        return invalid("moe_permute_preprocess: row_id_map must be [num_tokens + 1, 2L + 1]");
    if (group_sizes->element_count() != static_cast<size_t>(L))
        return invalid("moe_permute_preprocess: group_sizes must be [L]");
    if (overflow->element_count() != 1)
        return invalid("moe_permute_preprocess: overflow must be a scalar");
    if (workspace->element_count() != static_cast<size_t>(2 * L + 2))
        return invalid("moe_permute_preprocess: workspace must be int32 [2L + 2]");

    int     *map               = row_id_map->typed_data();
    int     *meta              = map + R * (2 * L + 1);
    int64_t *tokens_per_expert = reinterpret_cast<int64_t *>(workspace->typed_data());
    int     *overflow_flag     = workspace->typed_data() + 2 * L;

    // The kernel writes only the used slots of each token row and none of the metadata row.
    PRIMUS_TURBO_CHECK_HIP(
        hipMemsetAsync(map, 0, row_id_map->element_count() * sizeof(int), stream));

    // pad_multiple = 0; probs_topk_stride = K so that row_id_map's aux column is the top-k slot k
    // (moe_permute.cu: compact_row), which permute / unpermute use to address [R, K] probs.
    permute_preprocessing_impl<int>(topk_idx.typed_data(), static_cast<int>(K),
                                    meta + kMetaNumDispatched, static_cast<int>(L),
                                    static_cast<int>(R), /*pad_multiple=*/0, tokens_per_expert, map,
                                    overflow_flag, capacity, static_cast<int>(K), stream);

    permute_preprocess_finalize_kernel<<<1, 256, 0, stream>>>(
        tokens_per_expert, overflow_flag, static_cast<int>(L), static_cast<int>(R), meta,
        group_sizes->typed_data(), overflow->typed_data());
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    return ffi::Error::Success();
}

//==================================================================
//  Permute
//==================================================================
// tokens [R, H] bf16/fp16 -> permuted [M, H]; probs [R, K] f32 (or empty) -> permuted_probs [M].
ffi::Error MoEPermuteFFI(hipStream_t stream, ffi::AnyBuffer tokens, ffi::Buffer<ffi::F32> probs,
                         ffi::Buffer<ffi::S32> row_id_map, int64_t capacity,
                         ffi::Result<ffi::AnyBuffer>        permuted,
                         ffi::Result<ffi::Buffer<ffi::F32>> permuted_probs) {
    const auto tok_dims = tokens.dimensions();
    if (tok_dims.size() != 2 || !is_16bit_float(tokens.element_type()))
        return invalid("moe_permute: tokens must be bf16/fp16 [num_tokens, hidden]");
    const int64_t R = tok_dims[0], H = tok_dims[1], M = capacity;
    const int64_t L = num_local_experts_of(row_id_map, R);
    if (L < 0)
        return invalid("moe_permute: row_id_map must be [num_tokens + 1, 2L + 1]");
    if (H % 8 != 0)
        return invalid("moe_permute: hidden must be a multiple of 8");
    const auto out_dims = permuted->dimensions();
    if (out_dims.size() != 2 || out_dims[0] != M || out_dims[1] != H ||
        permuted->element_type() != tokens.element_type())
        return invalid("moe_permute: permuted must be [capacity, hidden] of the tokens dtype");
    const bool with_probs = probs.element_count() > 0;
    int64_t    K          = 0;
    if (with_probs) {
        const auto p_dims = probs.dimensions();
        if (p_dims.size() != 2 || p_dims[0] != R)
            return invalid("moe_permute: probs must be [num_tokens, num_topk]");
        K = p_dims[1];
        if (permuted_probs->element_count() != static_cast<size_t>(M))
            return invalid("moe_permute: permuted_probs must be [capacity]");
    } else if (permuted_probs->element_count() != 0) {
        return invalid("moe_permute: permuted_probs must be empty without probs");
    }
    if (M == 0)
        return ffi::Error::Success();

    const int *map      = row_id_map.typed_data();
    const int *meta     = map + R * (2 * L + 1);
    float     *pp       = with_probs ? permuted_probs->typed_data() : nullptr;
    const auto row_int4 = H / 8;

    // Rows [sum(group_sizes), M) are never written by permute_kernel (it writes one row per kept
    // pair, and kept pairs fill rows [0, sum) contiguously); zero them. Disjoint from the kernel's
    // rows, so the order of the two launches does not matter.
    const int64_t full_blocks = (M * row_int4 + kZeroTailThreads - 1) / kZeroTailThreads;

    const auto blocks = static_cast<unsigned int>(std::min(kZeroTailMaxBlocks, full_blocks));
    zero_permuted_tail_kernel<<<blocks, kZeroTailThreads, 0, stream>>>(
        reinterpret_cast<int4 *>(permuted->untyped_data()), pp, meta, M, row_int4);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());

    if (R == 0)
        return ffi::Error::Success();

    // num_dispatched_tokens_ptr = &meta[kMetaNumRows] (= R): every token row is visited; rows
    // with no kept pair store nothing. pad_multiple = 0, so num_dispatched_max = R.
    permute_impl<uint16_t, float, float>(
        reinterpret_cast<const uint16_t *>(tokens.untyped_data()),
        reinterpret_cast<uint16_t *>(permuted->untyped_data()), /*scaling_factor=*/nullptr,
        /*permuted_scaling_factor=*/nullptr, with_probs ? probs.typed_data() : nullptr, pp, map,
        meta + kMetaNumRows, /*pad_multiple=*/0, static_cast<int>(L), static_cast<int>(H),
        /*scales_per_token=*/0, static_cast<int>(R), static_cast<int>(K), stream);
    return ffi::Error::Success();
}

//==================================================================
//  Unpermute
//==================================================================
// permuted [M, H] -> tokens [R, H]: tokens[t] = sum over t's kept rows (f32 accumulation in the
// kernel, unweighted). permuted_probs [M] f32 (or empty) -> probs [R, num_topk]: probs[t, k] =
// permuted_probs[row of (t, k)], 0 for unkept / unrouted (the gather's transpose).
ffi::Error MoEUnpermuteFFI(hipStream_t stream, ffi::AnyBuffer permuted,
                           ffi::Buffer<ffi::F32> permuted_probs, ffi::Buffer<ffi::S32> row_id_map,
                           int64_t num_tokens, int64_t num_topk, ffi::Result<ffi::AnyBuffer> tokens,
                           ffi::Result<ffi::Buffer<ffi::F32>> probs) {
    const auto in_dims = permuted.dimensions();
    if (in_dims.size() != 2 || !is_16bit_float(permuted.element_type()))
        return invalid("moe_unpermute: permuted must be bf16/fp16 [rows, hidden]");
    const int64_t M = in_dims[0], H = in_dims[1], R = num_tokens;
    const int64_t L = num_local_experts_of(row_id_map, R);
    if (L < 0)
        return invalid("moe_unpermute: row_id_map must be [num_tokens + 1, 2L + 1]");
    if (H % 8 != 0)
        return invalid("moe_unpermute: hidden must be a multiple of 8");
    const auto out_dims = tokens->dimensions();
    if (out_dims.size() != 2 || out_dims[0] != R || out_dims[1] != H ||
        tokens->element_type() != permuted.element_type())
        return invalid("moe_unpermute: tokens must be [num_tokens, hidden] of the permuted dtype");
    const bool with_probs = permuted_probs.element_count() > 0;
    if (with_probs) {
        if (permuted_probs.element_count() != static_cast<size_t>(M) || num_topk <= 0)
            return invalid("moe_unpermute: permuted_probs must be [rows] and num_topk > 0");
        const auto p_dims = probs->dimensions();
        if (p_dims.size() != 2 || p_dims[0] != R || p_dims[1] != num_topk)
            return invalid("moe_unpermute: probs must be [num_tokens, num_topk]");
    } else if (probs->element_count() != 0) {
        return invalid("moe_unpermute: probs must be empty without permuted_probs");
    }
    if (R == 0)
        return ffi::Error::Success();
    if (M == 0) { // nothing can be kept; the kernel is not needed
        PRIMUS_TURBO_CHECK_HIP(hipMemsetAsync(
            tokens->untyped_data(), 0, R * H * ffi::ByteWidth(tokens->element_type()), stream));
        if (with_probs)
            PRIMUS_TURBO_CHECK_HIP(hipMemsetAsync(probs->typed_data(), 0,
                                                  probs->element_count() * sizeof(float), stream));
        return ffi::Error::Success();
    }

    const int *map  = row_id_map.typed_data();
    const int *meta = map + R * (2 * L + 1);
    // num_dispatched_tokens_ptr = &meta[kMetaNumRows] (= R): unpermute_kernel / _e1 then write
    // every token row (zeros where nothing is kept) and every probs row (zeroed, then the kept
    // columns), so no extra zeroing is needed.
    const int    probs_stride = with_probs ? static_cast<int>(num_topk) : 0;
    float       *probs_out    = with_probs ? probs->typed_data() : nullptr;
    const float *pp_in        = with_probs ? permuted_probs.typed_data() : nullptr;
    if (permuted.element_type() == ffi::DataType::BF16) {
        unpermute_impl<bfloat16, float>(reinterpret_cast<const bfloat16 *>(permuted.untyped_data()),
                                        reinterpret_cast<bfloat16 *>(tokens->untyped_data()), pp_in,
                                        probs_out, map, meta + kMetaNumRows, static_cast<int>(L),
                                        static_cast<int>(H), static_cast<int>(R), probs_stride,
                                        stream);
    } else {
        unpermute_impl<float16, float>(reinterpret_cast<const float16 *>(permuted.untyped_data()),
                                       reinterpret_cast<float16 *>(tokens->untyped_data()), pp_in,
                                       probs_out, map, meta + kMetaNumRows, static_cast<int>(L),
                                       static_cast<int>(H), static_cast<int>(R), probs_stride,
                                       stream);
    }
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(MoEPermutePreprocessHandler, MoEPermutePreprocessFFI,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<hipStream_t>>() // stream
                                  .Arg<ffi::Buffer<ffi::S32>>()            // topk_idx
                                  .Attr<int64_t>("num_local_experts")      // num_local_experts
                                  .Attr<int64_t>("capacity")               // capacity
                                  .Ret<ffi::Buffer<ffi::S32>>()            // row_id_map
                                  .Ret<ffi::Buffer<ffi::S32>>()            // group_sizes
                                  .Ret<ffi::Buffer<ffi::PRED>>()           // overflow
                                  .Ret<ffi::Buffer<ffi::S32>>()            // workspace
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(MoEPermuteHandler, MoEPermuteFFI,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<hipStream_t>>() // stream
                                  .Arg<ffi::AnyBuffer>()                   // tokens
                                  .Arg<ffi::Buffer<ffi::F32>>()            // probs
                                  .Arg<ffi::Buffer<ffi::S32>>()            // row_id_map
                                  .Attr<int64_t>("capacity")               // capacity
                                  .Ret<ffi::AnyBuffer>()                   // permuted
                                  .Ret<ffi::Buffer<ffi::F32>>()            // permuted_probs
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(MoEUnpermuteHandler, MoEUnpermuteFFI,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<hipStream_t>>() // stream
                                  .Arg<ffi::AnyBuffer>()                   // permuted
                                  .Arg<ffi::Buffer<ffi::F32>>()            // permuted_probs
                                  .Arg<ffi::Buffer<ffi::S32>>()            // row_id_map
                                  .Attr<int64_t>("num_tokens")             // num_tokens
                                  .Attr<int64_t>("num_topk")               // num_topk
                                  .Ret<ffi::AnyBuffer>()                   // tokens
                                  .Ret<ffi::Buffer<ffi::F32>>()            // probs
);

} // namespace primus_turbo::jax
