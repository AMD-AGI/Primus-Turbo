/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_collective_gemm.hpp"

#if defined(PRIMUS_TURBO_GFX1250) || defined(PRIMUS_TURBO_GFX950)

#include <ATen/hip/HIPContext.h>

#include "common.hpp"
#include "runtime/macros.h"
#include "zero_gemm.hpp"

namespace primus_turbo::pytorch::zero_collective_gemm {

namespace zcg = primus_turbo::zero_collective_gemm;
using namespace primus_turbo::pytorch::zero;
using primus_turbo::pytorch::zero_gemm::to_tile;

void ag_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
             int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             bool seg_swizzle, const std::vector<int64_t> &tile, int64_t epoch_word,
             int64_t bank_bytes, int64_t epoch_floor) {
    int64_t M, N, K;
    check_operands(a, b, M, N, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32), "epoch=", epoch);
    check_matrix(out, "out", num_ranks * M, N);
    zcg::AgGemmArgs args{};
    args.a            = a.data_ptr();
    args.b            = b.data_ptr();
    args.out          = out.data_ptr();
    args.bank         = addr<void>(bank);
    args.flags        = addr<uint64_t>(flags);
    args.epoch        = (uint64_t) epoch;
    args.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
    args.M            = (int) M;
    args.N            = (int) N;
    args.K            = (int) K;
    args.R            = (int) num_ranks;
    args.rank         = (int) rank;
    args.chunks       = (int) chunks;
    args.seg_swizzle  = seg_swizzle;
    zcg::ag_gemm(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

void gemm_rs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
             const std::optional<at::Tensor> &stage, int64_t bank, int64_t flags, int64_t counters,
             int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             const std::vector<int64_t> &tile, int64_t first_tile, int64_t num_tiles,
             int64_t epoch_word, int64_t bank_bytes, int64_t epoch_floor) {
    int64_t rows, N, K;
    check_operands(a, b, rows, N, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(rows % num_ranks == 0, "a has ", rows, " rows, not a multiple of ",
                       num_ranks, " ranks");
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32), "epoch=", epoch);
    const int64_t M = rows / num_ranks;
    check_matrix(out, "out", M, N);
    void *stage_ptr = nullptr;
    if (num_ranks > 1) {
        PRIMUS_TURBO_CHECK(stage.has_value(), "zero_gemm_rs: no staging buffer");
        check_matrix(*stage, "stage", (num_ranks - 1) * M, N);
        stage_ptr = stage->data_ptr();
    }
    zcg::RsGemmArgs args{};
    args.a            = a.data_ptr();
    args.b            = b.data_ptr();
    args.out          = out.data_ptr();
    args.stage        = stage_ptr;
    args.bank         = addr<void>(bank);
    args.flags        = addr<uint64_t>(flags);
    args.counters     = const_cast<uint64_t *>(addr<uint64_t>(counters));
    args.epoch        = (uint64_t) epoch;
    args.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
    args.M            = (int) M;
    args.N            = (int) N;
    args.K            = (int) K;
    args.R            = (int) num_ranks;
    args.rank         = (int) rank;
    args.chunks       = (int) chunks;
    args.first_tile   = (int) first_tile;
    args.num_tiles    = (int) num_tiles;
    zcg::gemm_rs(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

void a2a_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
              int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
              bool stagger, const std::vector<int64_t> &tile, int64_t epoch_word,
              int64_t bank_bytes, int64_t epoch_floor) {
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices");
    const int64_t rows = a.size(0), K = a.size(1), N = b.size(0);
    PRIMUS_TURBO_CHECK(rows % num_ranks == 0, "a has ", rows, " rows, not a multiple of ",
                       num_ranks, " ranks");
    const int64_t M = rows / num_ranks;
    check_matrix(a, "a", rows, K);
    check_matrix(b, "b", N, num_ranks * K);
    check_matrix(out, "out", M, N);
    PRIMUS_TURBO_CHECK(rows < (1ll << 31) && N < (1ll << 31) && num_ranks * K < (1ll << 31),
                       "dimensions must be below 2^31");
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32), "epoch=", epoch);
    zcg::A2aGemmArgs args{};
    args.a            = a.data_ptr();
    args.b            = b.data_ptr();
    args.out          = out.data_ptr();
    args.bank         = addr<void>(bank);
    args.flags        = addr<uint64_t>(flags);
    args.epoch        = (uint64_t) epoch;
    args.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
    args.M            = (int) M;
    args.N            = (int) N;
    args.K            = (int) K;
    args.R            = (int) num_ranks;
    args.rank         = (int) rank;
    args.chunks       = (int) chunks;
    args.stagger      = stagger;
    zcg::a2a_gemm(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

void gemm_a2a(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
              const std::optional<at::Tensor> &stage, int64_t counters, int64_t num_ranks,
              int64_t rank, int64_t chunks, const std::vector<int64_t> &tile, int64_t epoch_word,
              int64_t bank_bytes, int64_t epoch_floor) {
    int64_t M, NR, K;
    check_operands(a, b, M, NR, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(NR % num_ranks == 0, "b has ", NR, " rows, not a multiple of ", num_ranks,
                       " ranks");
    const int64_t N = NR / num_ranks;
    check_matrix(out, "out", num_ranks * M, N);
    void *stage_ptr = nullptr;
    if (num_ranks > 1) {
        PRIMUS_TURBO_CHECK(stage.has_value(), "zero_gemm_a2a: no staging buffer");
        check_matrix(*stage, "stage", (num_ranks - 1) * M, N);
        stage_ptr = stage->data_ptr();
    }
    zcg::GemmA2aArgs args{};
    args.a            = a.data_ptr();
    args.b            = b.data_ptr();
    args.out          = out.data_ptr();
    args.stage        = stage_ptr;
    args.counters     = const_cast<uint64_t *>(addr<uint64_t>(counters));
    args.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
    args.M            = (int) M;
    args.N            = (int) N;
    args.K            = (int) K;
    args.R            = (int) num_ranks;
    args.rank         = (int) rank;
    args.chunks       = (int) chunks;
    zcg::gemm_a2a(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

} // namespace primus_turbo::pytorch::zero_collective_gemm

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
