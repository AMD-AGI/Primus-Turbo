/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Torch entry points for the MXFP6 packer (csrc/kernels/quantization/quantization_mxfp6_gfx950.cu).
//
// The kernel is built only when gfx950 is an offload arch, so these entry points sit behind the
// same condition (BUILD_MXFP6_BACKEND); otherwise they would reference a kernel nothing defined.

#include <algorithm>
#include <vector>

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

bool is_fp4(const MXFP6PackLayout layout) {
    return layout == MXFP6PackLayout::Fp4TilescaleA || layout == MXFP6PackLayout::Fp4TilescaleB;
}

// Byte sizes of the (operand, scale) blobs for a [rows, k] operand contracting k. AITER's blob
// includes the guard tiles: never read, but the GEMM derives its row-tile stride from
// ceil(k/128) + 2. The tilescale layout has none: rows padded to 256, 3/4 byte per code (1/2 for
// an MXFP4 direction), one scale byte per 32 values.
std::pair<int64_t, int64_t> pack_sizes(const int64_t rows, const int64_t k,
                                       const MXFP6PackLayout layout = MXFP6PackLayout::Aiter) {
    const int64_t row_tiles = cdiv(rows, kTileRows);
    if (is_fp4(layout))
        return {row_tiles * kTileRows * k / 2, row_tiles * kTileRows * k / kBlockSize};
    if (layout != MXFP6PackLayout::Aiter)
        return {row_tiles * kTileRows * k * 3 / 4, row_tiles * kTileRows * k / kBlockSize};
    const int64_t k_tiles = cdiv(k, kKTile) + MXFP6_GUARD_K_TILES;
    return {row_tiles * k_tiles * kPackedTileBytes, row_tiles * k_tiles * kScaleTileBytes};
}

MXFP6PackLayout layout_from_int(const int64_t layout, const int64_t k) {
    PRIMUS_TURBO_CHECK(layout >= 0 && layout <= 4,
                       "MXFP6 pack: layout must be 0 (AITER blob), 1 (tilescale, role A), 2 "
                       "(tilescale, role B), 3 (MXFP4 tilescale, role A) or 4 (MXFP4 tilescale, "
                       "role B), got ",
                       layout);
    PRIMUS_TURBO_CHECK(layout == 0 || k % kTileRows == 0,
                       "MXFP6 pack: the tilescale layout needs the contraction extent a multiple "
                       "of ",
                       kTileRows, ", got ", k);
    return static_cast<MXFP6PackLayout>(layout);
}

// A row-strided 2D operand (a column slice of a wider matrix, say): unit column stride, a row
// stride at least the width, a multiple of 8 elements (the packer reads 16-byte vectors) and
// below 2^24 (its offsets are 32-bit).
void check_row_strided(const at::Tensor &t, const char *name) {
    PRIMUS_TURBO_CHECK(t.stride(1) == 1 && t.stride(0) >= t.size(1) && t.stride(0) % 8 == 0 &&
                           t.stride(0) < kMaxDim,
                       "MXFP6 pack: ", name,
                       " must have unit column stride and a row stride that is at least its "
                       "width, a multiple of 8 elements and below 2^24, got strides [",
                       t.stride(0), ", ", t.stride(1), "]");
}

// `allow_row_stride`: the input may be a row-strided view (read in place); else contiguous.
void check_input(const at::Tensor &input, const bool allow_row_stride = false) {
    PRIMUS_TURBO_CHECK(input.is_cuda(), "MXFP6 pack: input must be a CUDA tensor");
    PRIMUS_TURBO_CHECK(input.dim() == 2, "MXFP6 pack: input must be 2D, got ", input.dim(), "D");
    if (allow_row_stride)
        check_row_strided(input, "input");
    else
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

// `placement`: the input's row stride is taken from the tensor here; the caller sets the joined-leg
// fields (k_off, k_total) only.
void launch(const at::Tensor &input, uint8_t *row_p, uint8_t *row_s, uint8_t *col_p, uint8_t *col_s,
            const MXFP6Direction  direction,
            const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
            const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter,
            MXFP6Placement        placement  = {}) {
    const int M        = static_cast<int>(input.size(0));
    const int N        = static_cast<int>(input.size(1));
    auto      stream   = at::cuda::getCurrentCUDAStream();
    placement.ld_input = input.stride(0);
    if (input.scalar_type() == at::kBFloat16) {
        quantize_mxfp6_impl<dtype::bfloat16>(
            reinterpret_cast<const dtype::bfloat16 *>(input.data_ptr()), row_p, row_s, col_p, col_s,
            M, N, direction, stream, row_layout, col_layout, placement);
    } else {
        quantize_mxfp6_impl<dtype::float16>(
            reinterpret_cast<const dtype::float16 *>(input.data_ptr()), row_p, row_s, col_p, col_s,
            M, N, direction, stream, row_layout, col_layout, placement);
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
                               aux->sizes() == input.sizes(),
                           "MXFP6 fused pack: aux must have the input's device, dtype and shape");
        check_row_strided(*aux, "aux");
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
                  uint8_t *col_p, uint8_t *col_s, float *col_sum, const MXFP6Prologue prologue,
                  const MXFP6PackLayout row_layout = MXFP6PackLayout::Aiter,
                  const MXFP6PackLayout col_layout = MXFP6PackLayout::Aiter,
                  MXFP6Placement        placement  = {}) {
    const int M        = static_cast<int>(input.size(0));
    const int N        = static_cast<int>(input.size(1));
    auto      stream   = at::cuda::getCurrentCUDAStream();
    placement.ld_input = input.stride(0);
    placement.ld_aux   = aux.has_value() ? aux->stride(0) : 0;
    auto run           = [&](auto type_tag) {
        using T = decltype(type_tag);
        quantize_mxfp6_fused_impl<T>(
            reinterpret_cast<const T *>(input.data_ptr()),
            aux.has_value() ? reinterpret_cast<const T *>(aux->data_ptr()) : nullptr,
            bias.has_value() ? reinterpret_cast<const T *>(bias->data_ptr()) : nullptr, row_p,
            row_s, col_p, col_s, col_sum, M, N, prologue, stream, row_layout, col_layout,
            placement);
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

std::vector<at::Tensor> quantize_mxfp6(const at::Tensor input, const int64_t axis,
                                       const int64_t layout) {
    check_input(input);
    const at::cuda::CUDAGuard guard(input.device());
    const MXFP6Direction      direction = direction_from_axis(axis);
    const bool                is_row    = direction == MXFP6Direction::Row;
    const int64_t             rows      = is_row ? input.size(0) : input.size(1);
    const int64_t             k         = is_row ? input.size(1) : input.size(0);
    const MXFP6PackLayout     lay       = layout_from_int(layout, k);
    const auto [p_bytes, s_bytes]       = pack_sizes(rows, k, lay);
    at::Tensor packed                   = empty_blob(p_bytes, input);
    at::Tensor scale                    = empty_blob(s_bytes, input);
    uint8_t   *p                        = packed.data_ptr<uint8_t>();
    uint8_t   *s                        = scale.data_ptr<uint8_t>();
    // The direction that is not packed gets AITER's layout: its target is built but never written,
    // and only a tilescale target checks its contraction extent.
    launch(input, is_row ? p : nullptr, is_row ? s : nullptr, is_row ? nullptr : p,
           is_row ? nullptr : s, direction, is_row ? lay : MXFP6PackLayout::Aiter,
           is_row ? MXFP6PackLayout::Aiter : lay);
    return {packed, scale};
}

std::vector<at::Tensor> quantize_mxfp6_dual(const at::Tensor input, const int64_t row_layout,
                                            const int64_t col_layout) {
    check_input(input, true);
    const at::cuda::CUDAGuard guard(input.device());
    const MXFP6PackLayout     row_lay = layout_from_int(row_layout, input.size(1));
    const MXFP6PackLayout     col_lay = layout_from_int(col_layout, input.size(0));
    const auto [rp_bytes, rs_bytes] =
        pack_sizes(input.size(0), input.size(1), row_lay); // contract N
    const auto [cp_bytes, cs_bytes] =
        pack_sizes(input.size(1), input.size(0), col_lay); // contract M
    at::Tensor row_p = empty_blob(rp_bytes, input);
    at::Tensor row_s = empty_blob(rs_bytes, input);
    at::Tensor col_p = empty_blob(cp_bytes, input);
    at::Tensor col_s = empty_blob(cs_bytes, input);
    launch(input, row_p.data_ptr<uint8_t>(), row_s.data_ptr<uint8_t>(), col_p.data_ptr<uint8_t>(),
           col_s.data_ptr<uint8_t>(), MXFP6Direction::Dual, row_lay, col_lay);
    return {row_p, row_s, col_p, col_s};
}

// Plane-view dual pack: the packs of quantize_mxfp6_dual(input, row_layout, col_layout), written
// into buffers of the caller's (row_c1 is the MXFP6 role-B C1 plane in a buffer of its own). input
// is a [M, N] range of a weight with M and N multiples of 256, so that nothing is padded and every
// output is exactly the range's bytes; see quantize_mxfp6_planes_impl.
void quantize_mxfp6_dual_out(const at::Tensor input, at::Tensor row_c0, at::Tensor row_c1,
                             at::Tensor row_scale, at::Tensor col_packed, at::Tensor col_scale,
                             const int64_t row_layout, const int64_t col_layout) {
    check_input(input);
    const int64_t M = input.size(0), N = input.size(1);
    PRIMUS_TURBO_CHECK(M % kTileRows == 0 && N % kTileRows == 0,
                       "MXFP6 plane pack: both dimensions must be multiples of ", kTileRows,
                       " (a range of whole 256-row tiles packs no padding), got [", M, ", ", N,
                       "]");
    PRIMUS_TURBO_CHECK(row_layout == static_cast<int64_t>(MXFP6PackLayout::TilescaleB),
                       "MXFP6 plane pack: the row layout must be 2 (MXFP6 tilescale, role B), got ",
                       row_layout);
    PRIMUS_TURBO_CHECK(col_layout == static_cast<int64_t>(MXFP6PackLayout::Fp4TilescaleB),
                       "MXFP6 plane pack: the column layout must be 4 (MXFP4 tilescale, role B), "
                       "got ",
                       col_layout);
    const MXFP6PackLayout row_lay = static_cast<MXFP6PackLayout>(row_layout);
    const MXFP6PackLayout col_lay = static_cast<MXFP6PackLayout>(col_layout);

    const auto check_plane = [&](const at::Tensor &t, const char *name, const int64_t bytes,
                                 const bool vec16) {
        PRIMUS_TURBO_CHECK(t.device() == input.device(), "MXFP6 plane pack: ", name,
                           " must be on the input's device");
        PRIMUS_TURBO_CHECK(t.scalar_type() == at::kByte && t.dim() == 1 && t.is_contiguous() &&
                               t.numel() == bytes,
                           "MXFP6 plane pack: ", name, " must be a contiguous 1-D uint8 tensor of ",
                           bytes, " bytes for an [", M, ", ", N, "] input, got ",
                           c10::toString(t.scalar_type()), " with ", t.numel(), " elements");
        PRIMUS_TURBO_CHECK(!vec16 || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                           "MXFP6 plane pack: ", name, " must be 16-byte aligned");
    };
    check_plane(row_c0, "row_c0", M * N / 2, true);
    check_plane(row_c1, "row_c1", M * N / 4, true);
    check_plane(row_scale, "row_scale", M * N / kBlockSize, false);
    check_plane(col_packed, "col_packed", M * N / 2, true);
    check_plane(col_scale, "col_scale", M * N / kBlockSize, false);
    {
        // the pack writes the planes while it reads the input: no two of them may share a byte
        struct Span {
            uintptr_t   begin, end;
            const char *name;
        };
        std::vector<Span> spans;
        const auto        add = [&](const at::Tensor &t, const char *name) {
            const auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
            spans.push_back({begin, begin + t.numel() * t.element_size(), name});
        };
        add(input, "input");
        add(row_c0, "row_c0");
        add(row_c1, "row_c1");
        add(row_scale, "row_scale");
        add(col_packed, "col_packed");
        add(col_scale, "col_scale");
        std::sort(spans.begin(), spans.end(),
                  [](const Span &a, const Span &b) { return a.begin < b.begin; });
        for (size_t i = 0; i + 1 < spans.size(); ++i)
            PRIMUS_TURBO_CHECK(spans[i].end <= spans[i + 1].begin,
                               "MXFP6 plane pack: ", spans[i].name, " and ", spans[i + 1].name,
                               " overlap in memory");
    }
    const at::cuda::CUDAGuard guard(input.device());
    uint8_t                  *c1     = row_c1.data_ptr<uint8_t>();
    auto                      stream = at::cuda::getCurrentCUDAStream();
    if (input.scalar_type() == at::kBFloat16)
        quantize_mxfp6_planes_impl<dtype::bfloat16>(
            reinterpret_cast<const dtype::bfloat16 *>(input.data_ptr()), row_c0.data_ptr<uint8_t>(),
            c1, row_scale.data_ptr<uint8_t>(), col_packed.data_ptr<uint8_t>(),
            col_scale.data_ptr<uint8_t>(), static_cast<int>(M), static_cast<int>(N), stream,
            row_lay, col_lay);
    else
        quantize_mxfp6_planes_impl<dtype::float16>(
            reinterpret_cast<const dtype::float16 *>(input.data_ptr()), row_c0.data_ptr<uint8_t>(),
            c1, row_scale.data_ptr<uint8_t>(), col_packed.data_ptr<uint8_t>(),
            col_scale.data_ptr<uint8_t>(), static_cast<int>(M), static_cast<int>(N), stream,
            row_lay, col_lay);
}

void quantize_mxfp6_dual_out_meta(const at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                  at::Tensor, const int64_t, const int64_t) {}

std::vector<at::Tensor> quantize_mxfp6_fused_dual(const at::Tensor                input,
                                                  const c10::optional<at::Tensor> aux,
                                                  const c10::optional<at::Tensor> bias,
                                                  const int64_t prologue, const bool want_col_sum,
                                                  const int64_t row_layout,
                                                  const int64_t col_layout) {
    check_input(input, true);
    const MXFP6Prologue p = prologue_from_int(prologue);
    check_fused_operands(input, aux, bias, p);
    const at::cuda::CUDAGuard guard(input.device());
    const MXFP6PackLayout     row_lay = layout_from_int(row_layout, input.size(1));
    const MXFP6PackLayout     col_lay = layout_from_int(col_layout, input.size(0));
    const auto [rp_bytes, rs_bytes]   = pack_sizes(input.size(0), input.size(1), row_lay);
    const auto [cp_bytes, cs_bytes]   = pack_sizes(input.size(1), input.size(0), col_lay);
    at::Tensor row_p                  = empty_blob(rp_bytes, input);
    at::Tensor row_s                  = empty_blob(rs_bytes, input);
    at::Tensor col_p                  = empty_blob(cp_bytes, input);
    at::Tensor col_s                  = empty_blob(cs_bytes, input);
    // Always returned so the op has one output signature; empty unless requested.
    at::Tensor col_sum =
        at::empty(col_sum_shape(input, want_col_sum), input.options().dtype(at::kFloat));
    launch_fused(input, aux, bias, row_p.data_ptr<uint8_t>(), row_s.data_ptr<uint8_t>(),
                 col_p.data_ptr<uint8_t>(), col_s.data_ptr<uint8_t>(),
                 want_col_sum ? col_sum.data_ptr<float>() : nullptr, p, row_lay, col_lay);
    return {row_p, row_s, col_p, col_s, col_sum};
}

namespace {

// One operand of the QK-norm + RoPE pack: contiguous, on the input's device, `dtype`, `shape`,
// 16-byte aligned (the packer reads 16-byte vectors).
void check_qkr_operand(const at::Tensor &t, const at::Tensor &input, const char *name,
                       const std::vector<int64_t> &shape, const at::ScalarType dtype) {
    PRIMUS_TURBO_CHECK(t.device() == input.device(), "MXFP6 QK-norm + RoPE pack: ", name,
                       " must be on the input's device");
    PRIMUS_TURBO_CHECK(t.scalar_type() == dtype, "MXFP6 QK-norm + RoPE pack: ", name,
                       " has the wrong dtype");
    PRIMUS_TURBO_CHECK(t.is_contiguous(), "MXFP6 QK-norm + RoPE pack: ", name,
                       " must be contiguous");
    PRIMUS_TURBO_CHECK(t.sizes() == at::IntArrayRef(shape), "MXFP6 QK-norm + RoPE pack: ", name,
                       " has the wrong shape");
    PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                       "MXFP6 QK-norm + RoPE pack: ", name, " must be 16-byte aligned");
}

// (num_heads, head_dim) of an [M, N] QKV output whose norm weight is wq ([head_dim]).
std::pair<int64_t, int64_t> qkr_heads(const at::Tensor &input, const at::Tensor &wq) {
    PRIMUS_TURBO_CHECK(wq.dim() == 1 && wq.size(0) > 0,
                       "MXFP6 QK-norm + RoPE pack: wq must be 1-D");
    const int64_t d = wq.size(0);
    PRIMUS_TURBO_CHECK(input.size(1) % (3 * d) == 0,
                       "MXFP6 QK-norm + RoPE pack: N must be num_heads * 3 * head_dim, got N = ",
                       input.size(1), " and head_dim = ", d);
    return {input.size(1) / (3 * d), d};
}

std::vector<at::Tensor> qkr_outputs(const at::Tensor &input, const int64_t heads, const int64_t d,
                                    const bool want_col_sum, const MXFP6PackLayout row_lay,
                                    const MXFP6PackLayout col_lay) {
    const auto [rp_bytes, rs_bytes] = pack_sizes(input.size(0), input.size(1), row_lay);
    const auto [cp_bytes, cs_bytes] = pack_sizes(input.size(1), input.size(0), col_lay);
    const auto    f32               = input.options().dtype(at::kFloat);
    const int64_t rows              = mxfp6_col_sum_rows(static_cast<int>(input.size(0)));
    return {empty_blob(rp_bytes, input),
            empty_blob(rs_bytes, input),
            empty_blob(cp_bytes, input),
            empty_blob(cs_bytes, input),
            at::empty(col_sum_shape(input, want_col_sum), f32),
            at::empty({rows, heads, d}, f32),
            at::empty({rows, heads, d}, f32)};
}

} // namespace

std::vector<at::Tensor> quantize_mxfp6_qk_norm_rope_bwd(
    const at::Tensor input, const at::Tensor dq, const at::Tensor dk, const at::Tensor dv,
    const at::Tensor cos, const at::Tensor sin, const at::Tensor wq, const at::Tensor wk,
    const at::Tensor rstd_q, const at::Tensor rstd_k, const bool want_col_sum,
    const int64_t row_layout, const int64_t col_layout, const bool rotary_interleaved) {
    check_input(input);
    const auto [heads, d]   = qkr_heads(input, wq);
    const int64_t        M  = input.size(0);
    const at::ScalarType dt = input.scalar_type();
    check_qkr_operand(dq, input, "dq", {M, heads * d}, dt);
    check_qkr_operand(dk, input, "dk", {M, heads * d}, dt);
    check_qkr_operand(dv, input, "dv", {M, heads * d}, dt);
    // One table row per packer row: a batch-shared [S, head_dim] table is rejected, not misread.
    check_qkr_operand(cos, input, "cos", {M, d}, dt);
    check_qkr_operand(sin, input, "sin", {M, d}, dt);
    check_qkr_operand(wq, input, "wq", {d}, dt);
    check_qkr_operand(wk, input, "wk", {d}, dt);
    check_qkr_operand(rstd_q, input, "rstd_q", {M * heads}, at::kFloat);
    check_qkr_operand(rstd_k, input, "rstd_k", {M * heads}, at::kFloat);
    const at::cuda::CUDAGuard guard(input.device());
    const MXFP6PackLayout     row_lay = layout_from_int(row_layout, input.size(1));
    const MXFP6PackLayout     col_lay = layout_from_int(col_layout, input.size(0));
    auto                      out    = qkr_outputs(input, heads, d, want_col_sum, row_lay, col_lay);
    auto                      stream = at::cuda::getCurrentCUDAStream();
    auto                      run    = [&](auto type_tag) {
        using T = decltype(type_tag);
        MXFP6QkNormRopeArgs<T> args{};
        args.dq        = reinterpret_cast<const T *>(dq.data_ptr());
        args.dk        = reinterpret_cast<const T *>(dk.data_ptr());
        args.dv        = reinterpret_cast<const T *>(dv.data_ptr());
        args.cos       = reinterpret_cast<const T *>(cos.data_ptr());
        args.sin       = reinterpret_cast<const T *>(sin.data_ptr());
        args.wq        = reinterpret_cast<const T *>(wq.data_ptr());
        args.wk        = reinterpret_cast<const T *>(wk.data_ptr());
        args.rstd_q    = rstd_q.data_ptr<float>();
        args.rstd_k    = rstd_k.data_ptr<float>();
        args.dw_q      = out[5].data_ptr<float>();
        args.dw_k      = out[6].data_ptr<float>();
        args.num_heads = static_cast<int32_t>(heads);
        args.head_dim  = static_cast<int32_t>(d);
        quantize_mxfp6_qk_norm_rope_bwd_impl<T>(
            reinterpret_cast<const T *>(input.data_ptr()), args, out[0].data_ptr<uint8_t>(),
            out[1].data_ptr<uint8_t>(), out[2].data_ptr<uint8_t>(), out[3].data_ptr<uint8_t>(),
            want_col_sum ? out[4].data_ptr<float>() : nullptr, static_cast<int>(M),
            static_cast<int>(input.size(1)), stream, row_lay, col_lay, rotary_interleaved);
    };
    if (dt == at::kBFloat16)
        run(dtype::bfloat16{});
    else
        run(dtype::float16{});
    return out;
}

std::vector<at::Tensor> quantize_mxfp6_qk_norm_rope_bwd_meta(
    const at::Tensor input, const at::Tensor, const at::Tensor, const at::Tensor, const at::Tensor,
    const at::Tensor, const at::Tensor wq, const at::Tensor, const at::Tensor, const at::Tensor,
    const bool want_col_sum, const int64_t row_layout, const int64_t col_layout, const bool) {
    const auto [heads, d] = qkr_heads(input, wq);
    return qkr_outputs(input, heads, d, want_col_sum, layout_from_int(row_layout, input.size(1)),
                       layout_from_int(col_layout, input.size(0)));
}

namespace {

// The gate of the gate pack: [B, N] contiguous in the input's dtype on its device, M a multiple
// of B, 16-byte aligned (the packer reads 16-byte vectors). Returns B.
int64_t check_gate(const at::Tensor &gate, const at::Tensor &input) {
    PRIMUS_TURBO_CHECK(gate.device() == input.device(),
                       "MXFP6 gate pack: gate must be on the input's device");
    PRIMUS_TURBO_CHECK(gate.scalar_type() == input.scalar_type(),
                       "MXFP6 gate pack: gate must have the input's dtype");
    PRIMUS_TURBO_CHECK(gate.dim() == 2 && gate.size(1) == input.size(1),
                       "MXFP6 gate pack: gate must be [B, N] with the input's N");
    PRIMUS_TURBO_CHECK(gate.is_contiguous(), "MXFP6 gate pack: gate must be contiguous");
    const int64_t b = gate.size(0);
    PRIMUS_TURBO_CHECK(b > 0, "MXFP6 gate pack: the gate must have at least one row");
    PRIMUS_TURBO_CHECK(input.size(0) % b == 0,
                       "MXFP6 gate pack: the input's rows must be a multiple of the gate's B, got ",
                       input.size(0), " rows and B = ", b);
    PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0,
                       "MXFP6 gate pack: gate must be 16-byte aligned");
    return b;
}

std::vector<at::Tensor> gate_mul_outputs(const at::Tensor &input, const bool want_col_sum,
                                         const MXFP6PackLayout row_lay,
                                         const MXFP6PackLayout col_lay) {
    const auto [rp_bytes, rs_bytes] = pack_sizes(input.size(0), input.size(1), row_lay);
    const auto [cp_bytes, cs_bytes] = pack_sizes(input.size(1), input.size(0), col_lay);
    return {empty_blob(rp_bytes, input), empty_blob(rs_bytes, input), empty_blob(cp_bytes, input),
            empty_blob(cs_bytes, input),
            at::empty(col_sum_shape(input, want_col_sum), input.options().dtype(at::kFloat))};
}

} // namespace

std::vector<at::Tensor> quantize_mxfp6_gate_mul(const at::Tensor input, const at::Tensor gate,
                                                const bool want_col_sum, const int64_t row_layout,
                                                const int64_t col_layout, const bool bshd) {
    check_input(input);
    const int64_t             b = check_gate(gate, input);
    const at::cuda::CUDAGuard guard(input.device());
    const MXFP6PackLayout     row_lay = layout_from_int(row_layout, input.size(1));
    const MXFP6PackLayout     col_lay = layout_from_int(col_layout, input.size(0));
    auto                      out     = gate_mul_outputs(input, want_col_sum, row_lay, col_lay);
    auto                      stream  = at::cuda::getCurrentCUDAStream();
    const auto                run     = [&](auto type_tag) {
        using T            = decltype(type_tag);
        const auto *g      = reinterpret_cast<const T *>(gate.data_ptr());
        const auto  launch = [&](const auto &args) {
            quantize_mxfp6_gate_mul_impl<T>(
                reinterpret_cast<const T *>(input.data_ptr()), args, out[0].data_ptr<uint8_t>(),
                out[1].data_ptr<uint8_t>(), out[2].data_ptr<uint8_t>(), out[3].data_ptr<uint8_t>(),
                want_col_sum ? out[4].data_ptr<float>() : nullptr, static_cast<int>(input.size(0)),
                static_cast<int>(input.size(1)), stream, row_lay, col_lay);
        };
        if (!bshd && (b & (b - 1)) == 0) {
            // sbhd rows and B a power of two: the gate row is m & (B - 1) (MXFP6Prologue::GateMul).
            MXFP6GateMulArgs<T> args{};
            args.gate       = g;
            args.batch_mask = static_cast<int32_t>(b - 1);
            launch(args);
        } else {
            // Any B (sbhd: m % B) or bshd rows (m / S, S = M / B): MXFP6Prologue::GateMulRows.
            const int64_t divisor = bshd ? input.size(0) / b : b;
            launch(mxfp6_gate_rows_args<T>(g, static_cast<int32_t>(divisor), bshd));
        }
    };
    if (input.scalar_type() == at::kBFloat16)
        run(dtype::bfloat16{});
    else
        run(dtype::float16{});
    return out;
}

std::vector<at::Tensor> quantize_mxfp6_gate_mul_meta(const at::Tensor input, const at::Tensor,
                                                     const bool       want_col_sum,
                                                     const int64_t    row_layout,
                                                     const int64_t    col_layout, const bool) {
    return gate_mul_outputs(input, want_col_sum, layout_from_int(row_layout, input.size(1)),
                            layout_from_int(col_layout, input.size(0)));
}

// The dual pack of the joined operand [x0 | prologue1(x1, aux1, bias1)] (columns joined), from two
// launches that write one set of blobs: x0 (identity prologue) at offset 0, x1 (the prologue
// asked for) at offset N0. The blobs are byte for byte those of packing the contiguous matrix
// whose second leg is the prologue's output rounded to the input dtype. Either input, and aux1,
// may be a row-strided view (read in place). Tilescale layouts only; both widths multiples of 256.
// Returns (row_packed, row_scale, col_packed, col_scale, col_sum of leg 1 as for the fused pack).
std::vector<at::Tensor> quantize_mxfp6_joined_dual(
    const at::Tensor x0, const at::Tensor x1, const c10::optional<at::Tensor> aux1,
    const c10::optional<at::Tensor> bias1, const int64_t prologue1, const bool want_col_sum1,
    const int64_t row_layout, const int64_t col_layout) {
    check_input(x0, true);
    check_input(x1, true);
    PRIMUS_TURBO_CHECK(x0.device() == x1.device() && x0.scalar_type() == x1.scalar_type() &&
                           x0.size(0) == x1.size(0),
                       "MXFP6 joined pack: both legs need the same device, dtype and row count");
    const MXFP6Prologue p = prologue_from_int(prologue1);
    check_fused_operands(x1, aux1, bias1, p);
    const at::cuda::CUDAGuard guard(x0.device());
    const int64_t             m = x0.size(0), n0 = x0.size(1), n1 = x1.size(1), k = n0 + n1;
    PRIMUS_TURBO_CHECK(k < kMaxDim, "MXFP6 joined pack: the joined width must be below 2^24");
    const MXFP6PackLayout row_lay = layout_from_int(row_layout, k);
    const MXFP6PackLayout col_lay = layout_from_int(col_layout, m);
    PRIMUS_TURBO_CHECK(row_lay != MXFP6PackLayout::Aiter && col_lay != MXFP6PackLayout::Aiter &&
                           n0 % kTileRows == 0 && n1 % kTileRows == 0,
                       "MXFP6 joined pack: tilescale layouts only and both widths multiples of ",
                       kTileRows, ", got ", n0, " and ", n1);
    const auto [rp_bytes, rs_bytes] = pack_sizes(m, k, row_lay);
    const auto [cp_bytes, cs_bytes] = pack_sizes(k, m, col_lay);
    at::Tensor row_p                = empty_blob(rp_bytes, x0);
    at::Tensor row_s                = empty_blob(rs_bytes, x0);
    at::Tensor col_p                = empty_blob(cp_bytes, x0);
    at::Tensor col_s                = empty_blob(cs_bytes, x0);
    at::Tensor col_sum =
        at::empty(col_sum_shape(x1, want_col_sum1), x1.options().dtype(at::kFloat));
    MXFP6Placement leg0;
    leg0.k_off   = 0;
    leg0.k_total = static_cast<int32_t>(k);
    launch(x0, row_p.data_ptr<uint8_t>(), row_s.data_ptr<uint8_t>(), col_p.data_ptr<uint8_t>(),
           col_s.data_ptr<uint8_t>(), MXFP6Direction::Dual, row_lay, col_lay, leg0);
    MXFP6Placement leg1;
    leg1.k_off   = static_cast<int32_t>(n0);
    leg1.k_total = static_cast<int32_t>(k);
    launch_fused(x1, aux1, bias1, row_p.data_ptr<uint8_t>(), row_s.data_ptr<uint8_t>(),
                 col_p.data_ptr<uint8_t>(), col_s.data_ptr<uint8_t>(),
                 want_col_sum1 ? col_sum.data_ptr<float>() : nullptr, p, row_lay, col_lay, leg1);
    return {row_p, row_s, col_p, col_s, col_sum};
}

std::vector<at::Tensor> quantize_mxfp6_joined_dual_meta(
    const at::Tensor x0, const at::Tensor x1, const c10::optional<at::Tensor> aux1,
    const c10::optional<at::Tensor> bias1, const int64_t prologue1, const bool want_col_sum1,
    const int64_t row_layout, const int64_t col_layout) {
    const int64_t k                 = x0.size(1) + x1.size(1);
    const auto [rp_bytes, rs_bytes] = pack_sizes(x0.size(0), k, layout_from_int(row_layout, k));
    const auto [cp_bytes, cs_bytes] =
        pack_sizes(k, x0.size(0), layout_from_int(col_layout, x0.size(0)));
    const auto opts = x0.options().dtype(at::kByte);
    return {at::empty({rp_bytes}, opts), at::empty({rs_bytes}, opts), at::empty({cp_bytes}, opts),
            at::empty({cs_bytes}, opts),
            at::empty(col_sum_shape(x1, want_col_sum1), x0.options().dtype(at::kFloat))};
}

// Meta implementations: shapes are arithmetic on M and N alone.
std::vector<at::Tensor> quantize_mxfp6_meta(const at::Tensor input, const int64_t axis,
                                            const int64_t layout) {
    const bool    is_row          = direction_from_axis(axis) == MXFP6Direction::Row;
    const int64_t rows            = is_row ? input.size(0) : input.size(1);
    const int64_t k               = is_row ? input.size(1) : input.size(0);
    const auto [p_bytes, s_bytes] = pack_sizes(rows, k, layout_from_int(layout, k));
    const auto opts               = input.options().dtype(at::kByte);
    return {at::empty({p_bytes}, opts), at::empty({s_bytes}, opts)};
}

std::vector<at::Tensor> quantize_mxfp6_dual_meta(const at::Tensor input, const int64_t row_layout,
                                                 const int64_t col_layout) {
    const auto [rp_bytes, rs_bytes] =
        pack_sizes(input.size(0), input.size(1), layout_from_int(row_layout, input.size(1)));
    const auto [cp_bytes, cs_bytes] =
        pack_sizes(input.size(1), input.size(0), layout_from_int(col_layout, input.size(0)));
    const auto opts = input.options().dtype(at::kByte);
    return {at::empty({rp_bytes}, opts), at::empty({rs_bytes}, opts), at::empty({cp_bytes}, opts),
            at::empty({cs_bytes}, opts)};
}

std::vector<at::Tensor>
quantize_mxfp6_fused_dual_meta(const at::Tensor input, const c10::optional<at::Tensor> aux,
                               const c10::optional<at::Tensor> bias, const int64_t prologue,
                               const bool want_col_sum, const int64_t row_layout,
                               const int64_t col_layout) {
    auto out = quantize_mxfp6_dual_meta(input, row_layout, col_layout);
    out.push_back(at::empty(col_sum_shape(input, want_col_sum), input.options().dtype(at::kFloat)));
    return out;
}

} // namespace primus_turbo::pytorch

#endif // BUILD_MXFP6_BACKEND
