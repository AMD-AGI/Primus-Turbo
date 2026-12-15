/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Torch entry points for the MXFP6 packer (csrc/kernels/quantization/quantization_mxfp6_gfx950.cu).
//
// The kernel is built only when gfx950 is an offload arch, so these entry points sit behind the
// same condition (BUILD_MXFP6_BACKEND); otherwise they would reference a kernel nothing defined.

#include "primus_turbo/quantization.h"
#include "pytorch/extensions.h"

#ifdef BUILD_MXFP6_BACKEND

namespace primus_turbo::pytorch {

namespace {

constexpr int64_t kTileRows        = 256;
constexpr int64_t kKTile           = 128;
constexpr int64_t kPackedTileBytes = 24576;
constexpr int64_t kScaleTileBytes  = 1024;
constexpr int64_t kBlockSize       = 32;
constexpr int64_t kMaxDim          = int64_t{1} << 24;

int64_t cdiv(const int64_t x, const int64_t m) {
    return (x + m - 1) / m;
}

// Byte sizes of the (operand, scale) blobs for a [rows, k] operand contracting k. Both include
// the guard tiles: never read, but the GEMM derives its row-tile stride from ceil(k/128) + 2.
std::pair<int64_t, int64_t> pack_sizes(const int64_t rows, const int64_t k) {
    const int64_t row_tiles = cdiv(rows, kTileRows);
    const int64_t k_tiles   = cdiv(k, kKTile) + MXFP6_GUARD_K_TILES;
    return {row_tiles * k_tiles * kPackedTileBytes, row_tiles * k_tiles * kScaleTileBytes};
}

void check_input(const at::Tensor &input) {
    PRIMUS_TURBO_CHECK(input.is_cuda(), "MXFP6 pack: input must be a CUDA tensor");
    PRIMUS_TURBO_CHECK(input.dim() == 2, "MXFP6 pack: input must be 2D, got ", input.dim(), "D");
    PRIMUS_TURBO_CHECK(input.is_contiguous(), "MXFP6 pack: input must be contiguous");
    PRIMUS_TURBO_CHECK(input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kHalf,
                       "MXFP6 pack: input must be BFloat16 or Half");
    // MXFP6 scales per 1x32 along whichever axis is contracted, and the packer can pack both.
    PRIMUS_TURBO_CHECK(input.size(0) > 0 && input.size(1) > 0 && input.size(0) % kBlockSize == 0 &&
                           input.size(1) % kBlockSize == 0,
                       "MXFP6 pack: both dimensions must be positive multiples of ", kBlockSize,
                       ", got [", input.size(0), ", ", input.size(1), "]");
    PRIMUS_TURBO_CHECK(input.size(0) < kMaxDim && input.size(1) < kMaxDim,
                       "MXFP6 pack: dimensions must be below 2^24");
    // The packer reads 16-byte vectors.
    PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0,
                       "MXFP6 pack: input must be 16-byte aligned");
    // The kernel body exists for gfx950 only: on another device of a multi-arch build the launch
    // would run an empty body and return uninitialised blobs.
    const auto *properties = at::cuda::getDeviceProperties(input.get_device());
    PRIMUS_TURBO_CHECK(std::string(properties->gcnArchName).find("gfx950") == 0,
                       "MXFP6 pack: requires a gfx950 device, got ", properties->gcnArchName);
}

// Guard tiles are left uninitialised: they are never read, and zeroing them would add a memset
// over the whole blob to no effect. Anything comparing blobs has to mask them.
at::Tensor empty_blob(const int64_t bytes, const at::Tensor &like) {
    return at::empty({bytes}, like.options().dtype(at::kByte));
}

MXFP6Direction direction_from_axis(const int64_t axis) {
    PRIMUS_TURBO_CHECK(axis == -2 || axis == -1 || axis == 0 || axis == 1,
                       "MXFP6 pack: axis must be 0/-2 (contract rows) or 1/-1 (contract "
                       "columns), got ",
                       axis);
    return (axis == 0 || axis == -2) ? MXFP6Direction::Col : MXFP6Direction::Row;
}

void launch(const at::Tensor &input, uint8_t *row_p, uint8_t *row_s, uint8_t *col_p, uint8_t *col_s,
            const MXFP6Direction direction) {
    const int M      = static_cast<int>(input.size(0));
    const int N      = static_cast<int>(input.size(1));
    auto      stream = at::cuda::getCurrentCUDAStream();
    if (input.scalar_type() == at::kBFloat16) {
        quantize_mxfp6_impl<dtype::bfloat16>(
            reinterpret_cast<const dtype::bfloat16 *>(input.data_ptr()), row_p, row_s, col_p, col_s,
            M, N, direction, stream);
    } else {
        quantize_mxfp6_impl<dtype::float16>(
            reinterpret_cast<const dtype::float16 *>(input.data_ptr()), row_p, row_s, col_p, col_s,
            M, N, direction, stream);
    }
}

MXFP6Prologue prologue_from_int(const int64_t prologue) {
    PRIMUS_TURBO_CHECK(prologue >= 0 && prologue <= 2,
                       "MXFP6 fused pack: prologue must be 0 (identity), 1 (bias + GELU) or 2 "
                       "(bias + GELU backward), got ",
                       prologue);
    return static_cast<MXFP6Prologue>(prologue);
}

// aux and bias: same device and dtype as the input; aux has its shape, bias is [N].
void check_fused_operands(const at::Tensor &input, const c10::optional<at::Tensor> &aux,
                          const c10::optional<at::Tensor> &bias, const MXFP6Prologue prologue) {
    PRIMUS_TURBO_CHECK((prologue == MXFP6Prologue::BiasGeluBackward) == aux.has_value(),
                       "MXFP6 fused pack: aux is required by the backward prologue and unused "
                       "otherwise");
    if (aux.has_value()) {
        PRIMUS_TURBO_CHECK(aux->device() == input.device() &&
                               aux->scalar_type() == input.scalar_type() &&
                               aux->sizes() == input.sizes() && aux->is_contiguous(),
                           "MXFP6 fused pack: aux must be a contiguous tensor with the input's "
                           "device, dtype and shape");
        PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(aux->data_ptr()) % 16 == 0,
                           "MXFP6 fused pack: aux must be 16-byte aligned");
    }
    if (bias.has_value()) {
        PRIMUS_TURBO_CHECK(prologue != MXFP6Prologue::Identity,
                           "MXFP6 fused pack: the identity prologue takes no bias");
        PRIMUS_TURBO_CHECK(bias->device() == input.device() &&
                               bias->scalar_type() == input.scalar_type() && bias->is_contiguous(),
                           "MXFP6 fused pack: bias must be a contiguous tensor with the input's "
                           "device and dtype");
        PRIMUS_TURBO_CHECK(bias->dim() == 1 && bias->size(0) == input.size(1),
                           "MXFP6 fused pack: bias must have one element per column");
        PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(bias->data_ptr()) % 16 == 0,
                           "MXFP6 fused pack: bias must be 16-byte aligned");
    }
}

void launch_fused(const at::Tensor &input, const c10::optional<at::Tensor> &aux,
                  const c10::optional<at::Tensor> &bias, uint8_t *row_p, uint8_t *row_s,
                  uint8_t *col_p, uint8_t *col_s, float *col_sum, const MXFP6Prologue prologue) {
    const int M      = static_cast<int>(input.size(0));
    const int N      = static_cast<int>(input.size(1));
    auto      stream = at::cuda::getCurrentCUDAStream();
    auto      run    = [&](auto type_tag) {
        using T = decltype(type_tag);
        quantize_mxfp6_fused_impl<T>(
            reinterpret_cast<const T *>(input.data_ptr()),
            aux.has_value() ? reinterpret_cast<const T *>(aux->data_ptr()) : nullptr,
            bias.has_value() ? reinterpret_cast<const T *>(bias->data_ptr()) : nullptr, row_p,
            row_s, col_p, col_s, col_sum, M, N, prologue, stream);
    };
    if (input.scalar_type() == at::kBFloat16)
        run(dtype::bfloat16{});
    else
        run(dtype::float16{});
}

std::vector<int64_t> col_sum_shape(const at::Tensor &input, const bool want_col_sum) {
    if (!want_col_sum)
        return {0, 0};
    return {mxfp6_col_sum_rows(static_cast<int>(input.size(0))), input.size(1)};
}

} // namespace

std::vector<at::Tensor> quantize_mxfp6(const at::Tensor input, const int64_t axis) {
    check_input(input);
    const at::cuda::CUDAGuard guard(input.device());
    const MXFP6Direction      direction = direction_from_axis(axis);
    const bool                is_row    = direction == MXFP6Direction::Row;
    const auto [p_bytes, s_bytes]       = is_row ? pack_sizes(input.size(0), input.size(1))
                                                 : pack_sizes(input.size(1), input.size(0));
    at::Tensor packed                   = empty_blob(p_bytes, input);
    at::Tensor scale                    = empty_blob(s_bytes, input);
    uint8_t   *p                        = packed.data_ptr<uint8_t>();
    uint8_t   *s                        = scale.data_ptr<uint8_t>();
    launch(input, is_row ? p : nullptr, is_row ? s : nullptr, is_row ? nullptr : p,
           is_row ? nullptr : s, direction);
    return {packed, scale};
}

std::vector<at::Tensor> quantize_mxfp6_dual(const at::Tensor input) {
    check_input(input);
    const at::cuda::CUDAGuard guard(input.device());
    const auto [rp_bytes, rs_bytes] = pack_sizes(input.size(0), input.size(1)); // contract N
    const auto [cp_bytes, cs_bytes] = pack_sizes(input.size(1), input.size(0)); // contract M
    at::Tensor row_p                = empty_blob(rp_bytes, input);
    at::Tensor row_s                = empty_blob(rs_bytes, input);
    at::Tensor col_p                = empty_blob(cp_bytes, input);
    at::Tensor col_s                = empty_blob(cs_bytes, input);
    launch(input, row_p.data_ptr<uint8_t>(), row_s.data_ptr<uint8_t>(), col_p.data_ptr<uint8_t>(),
           col_s.data_ptr<uint8_t>(), MXFP6Direction::Dual);
    return {row_p, row_s, col_p, col_s};
}

std::vector<at::Tensor> quantize_mxfp6_fused_dual(const at::Tensor                input,
                                                  const c10::optional<at::Tensor> aux,
                                                  const c10::optional<at::Tensor> bias,
                                                  const int64_t prologue, const bool want_col_sum) {
    check_input(input);
    const MXFP6Prologue p = prologue_from_int(prologue);
    check_fused_operands(input, aux, bias, p);
    const at::cuda::CUDAGuard guard(input.device());
    const auto [rp_bytes, rs_bytes] = pack_sizes(input.size(0), input.size(1));
    const auto [cp_bytes, cs_bytes] = pack_sizes(input.size(1), input.size(0));
    at::Tensor row_p                = empty_blob(rp_bytes, input);
    at::Tensor row_s                = empty_blob(rs_bytes, input);
    at::Tensor col_p                = empty_blob(cp_bytes, input);
    at::Tensor col_s                = empty_blob(cs_bytes, input);
    // Always returned so the op has one output signature; empty unless requested.
    at::Tensor col_sum =
        at::empty(col_sum_shape(input, want_col_sum), input.options().dtype(at::kFloat));
    launch_fused(input, aux, bias, row_p.data_ptr<uint8_t>(), row_s.data_ptr<uint8_t>(),
                 col_p.data_ptr<uint8_t>(), col_s.data_ptr<uint8_t>(),
                 want_col_sum ? col_sum.data_ptr<float>() : nullptr, p);
    return {row_p, row_s, col_p, col_s, col_sum};
}

// Meta implementations: shapes are arithmetic on M and N alone.
std::vector<at::Tensor> quantize_mxfp6_meta(const at::Tensor input, const int64_t axis) {
    const bool is_row             = direction_from_axis(axis) == MXFP6Direction::Row;
    const auto [p_bytes, s_bytes] = is_row ? pack_sizes(input.size(0), input.size(1))
                                           : pack_sizes(input.size(1), input.size(0));
    const auto opts               = input.options().dtype(at::kByte);
    return {at::empty({p_bytes}, opts), at::empty({s_bytes}, opts)};
}

std::vector<at::Tensor> quantize_mxfp6_dual_meta(const at::Tensor input) {
    const auto [rp_bytes, rs_bytes] = pack_sizes(input.size(0), input.size(1));
    const auto [cp_bytes, cs_bytes] = pack_sizes(input.size(1), input.size(0));
    const auto opts                 = input.options().dtype(at::kByte);
    return {at::empty({rp_bytes}, opts), at::empty({rs_bytes}, opts), at::empty({cp_bytes}, opts),
            at::empty({cs_bytes}, opts)};
}

std::vector<at::Tensor> quantize_mxfp6_fused_dual_meta(const at::Tensor                input,
                                                       const c10::optional<at::Tensor> aux,
                                                       const c10::optional<at::Tensor> bias,
                                                       const int64_t                   prologue,
                                                       const bool want_col_sum) {
    auto out = quantize_mxfp6_dual_meta(input);
    out.push_back(at::empty(col_sum_shape(input, want_col_sum), input.options().dtype(at::kFloat)));
    return out;
}

} // namespace primus_turbo::pytorch

#endif // BUILD_MXFP6_BACKEND
