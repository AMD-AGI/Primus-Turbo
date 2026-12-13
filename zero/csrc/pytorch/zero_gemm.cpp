/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_gemm.hpp"

#if defined(PRIMUS_TURBO_GFX1250) || defined(PRIMUS_TURBO_GFX950)

#include <ATen/cuda/CUDAContext.h>

#include "common.hpp"

namespace primus_turbo::pytorch::zero_gemm {

namespace zg = primus_turbo::zero_gemm;
using namespace primus_turbo::pytorch::zero;

std::vector<std::vector<int64_t>> gemm_tiles() {
    std::vector<std::vector<int64_t>> out;
    for (const zg::GemmTile &t : zg::gemm_tiles())
        out.push_back({t.tile_m, t.tile_n, t.tile_k, t.warps_m, t.warps_n});
    return out;
}

void gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
          const std::vector<int64_t> &tile) {
    int64_t M, N, K;
    check_operands(a, b, M, N, K);
    check_matrix(c, "c", M, N);
    zg::gemm(a.data_ptr(), b.data_ptr(), c.data_ptr(), (int) M, (int) N, (int) K, to_tile(tile),
             at::cuda::getCurrentCUDAStream());
}

namespace {
// A bf16 matrix on the current device with unit column stride and 16-byte aligned rows.
void check_rows(const at::Tensor &t, const char *name, int64_t rows, int64_t cols) {
    PRIMUS_TURBO_CHECK(t.is_cuda() && t.get_device() == at::cuda::current_device() &&
                           t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.stride(1) == 1 &&
                           t.stride(0) % 8 == 0 &&
                           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                       name, ": bf16 matrix with unit column stride and 16-byte rows expected");
    PRIMUS_TURBO_CHECK(t.size(0) == rows && t.size(1) == cols, name, " is [", t.size(0), ", ",
                       t.size(1), "], expected [", rows, ", ", cols, "]");
}
} // namespace

void gemm_wgrad(const at::Tensor &a, const at::Tensor &b, const at::Tensor &dw, int64_t split,
                const std::optional<at::Tensor> &workspace,
                const std::optional<at::Tensor> &counters, const std::vector<int64_t> &segments) {
    PRIMUS_TURBO_CHECK(a.dim() == 2 && b.dim() == 2, "zero wgrad: 2-D a and b expected");
    const int64_t nseg = segments.empty() ? 1 : (int64_t) segments.size();
    PRIMUS_TURBO_CHECK(nseg <= zg::kMaxWgradSegs, "zero wgrad: ", nseg, " segments");
    const int64_t K = a.size(0), M = a.size(1) * nseg, N = b.size(1);
    check_rows(a, "a", K, a.size(1));
    check_rows(b, "b", K, N);
    check_rows(dw, "dw", M, N);
    PRIMUS_TURBO_CHECK(K < (1ll << 31) && M < (1ll << 31) && N < (1ll << 31), "zero wgrad: shape");
    zg::WgradArgs args{};
    args.a     = a.data_ptr();
    args.b     = b.data_ptr();
    args.dw    = dw.data_ptr();
    args.lda   = a.stride(0);
    args.ldb   = b.stride(0);
    args.ldd   = dw.stride(0);
    args.M     = (int) M;
    args.N     = (int) N;
    args.K     = (int) K;
    args.split = (int) split;
    if (!segments.empty()) {
        args.seg_cols = (int) a.size(1);
        for (int64_t s = 0; s < nseg; s++) {
            PRIMUS_TURBO_CHECK(segments[s] % 16 == 0, "zero wgrad: segment ", s,
                               " not 16-byte aligned");
            args.segs[s] = reinterpret_cast<const void *>(segments[s]);
        }
    }
    if (split > 1) {
        PRIMUS_TURBO_CHECK(workspace.has_value() && counters.has_value(),
                           "zero wgrad: split > 1 needs a workspace and counters");
        const int64_t tiles = (M / 256) * (N / 256);
        PRIMUS_TURBO_CHECK(workspace->is_cuda() && workspace->scalar_type() == at::kFloat &&
                               workspace->is_contiguous() &&
                               workspace->numel() >= split * tiles * 65536,
                           "zero wgrad: workspace below split * tiles * 65536 floats");
        PRIMUS_TURBO_CHECK(counters->is_cuda() && counters->scalar_type() == at::kLong &&
                               counters->is_contiguous() && counters->numel() >= tiles,
                           "zero wgrad: counters below one int64 per tile");
        args.workspace = workspace->data_ptr<float>();
        args.counters  = reinterpret_cast<uint64_t *>(counters->data_ptr<int64_t>());
    }
    zg::gemm_wgrad(args, at::cuda::getCurrentCUDAStream());
}

} // namespace primus_turbo::pytorch::zero_gemm

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
