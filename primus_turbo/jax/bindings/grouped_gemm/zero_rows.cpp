/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// zero_rows_from: zero rows [n, M) of x [M, ...] in place (the result aliases x), with n read on
// the device from offsets[offset_index] (clamped to [0, M]). Grouped GEMMs write only the rows of
// their groups; this defines the rest without the full-buffer memset the host would need otherwise
// (the number of rows is only known on the device).

#include "primus_turbo/jax/bindings/extensions.h"
#include "turbo_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace primus_turbo::jax {

namespace {

constexpr int     kZeroRowsThreads   = 256;
constexpr int64_t kZeroRowsMaxBlocks = 1024;

__global__ void zero_rows_from_kernel(int4 *x, const int *offsets, int64_t offset_index,
                                      int64_t num_rows, int64_t row_int4) {
    const int64_t n      = offsets[offset_index];
    const int64_t first  = n < 0 ? 0 : (n > num_rows ? num_rows : n);
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int4    zero4  = make_int4(0, 0, 0, 0);
    for (int64_t i = first * row_int4 + tid; i < num_rows * row_int4; i += stride)
        x[i] = zero4;
}

} // namespace

ffi::Error ZeroRowsFromFFI(hipStream_t stream, ffi::AnyBuffer x, ffi::Buffer<ffi::S32> offsets,
                           int64_t offset_index, ffi::Result<ffi::AnyBuffer> out) {
    const auto dims = x.dimensions();
    if (dims.size() == 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "zero_rows_from: x must have rank >= 1");
    if (offset_index < 0 || offset_index >= static_cast<int64_t>(offsets.element_count()))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "zero_rows_from: offset_index out of range");
    const int64_t M = dims[0];
    const int64_t bytes =
        static_cast<int64_t>(ffi::ByteWidth(x.element_type()) * x.element_count());
    if (M == 0 || bytes == 0)
        return ffi::Error::Success();
    const int64_t row_bytes = bytes / M;
    if (row_bytes % 16 != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "zero_rows_from: row size must be a multiple of 16 bytes");
    if (out->untyped_data() != x.untyped_data()) // not aliased: start from a copy of x
        PRIMUS_TURBO_CHECK_HIP(hipMemcpyAsync(out->untyped_data(), x.untyped_data(), bytes,
                                              hipMemcpyDeviceToDevice, stream));
    const int64_t row_int4 = row_bytes / 16;
    const int64_t blocks =
        std::min(kZeroRowsMaxBlocks, (M * row_int4 + kZeroRowsThreads - 1) / kZeroRowsThreads);
    zero_rows_from_kernel<<<static_cast<unsigned int>(blocks), kZeroRowsThreads, 0, stream>>>(
        reinterpret_cast<int4 *>(out->untyped_data()), offsets.typed_data(), offset_index, M,
        row_int4);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(ZeroRowsFromHandler, ZeroRowsFromFFI,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<hipStream_t>>() // stream
                                  .Arg<ffi::AnyBuffer>()                   // x
                                  .Arg<ffi::Buffer<ffi::S32>>()            // offsets
                                  .Attr<int64_t>("offset_index")           // offset_index
                                  .Ret<ffi::AnyBuffer>()                   // out (aliases x)
);

} // namespace primus_turbo::jax
