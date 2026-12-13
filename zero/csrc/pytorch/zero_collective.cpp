/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "zero_collective.hpp"

#if defined(PRIMUS_TURBO_GFX1250) || defined(PRIMUS_TURBO_GFX950)

#include <ATen/cuda/CUDAContext.h>

#include "primus_turbo/macros.h"

namespace primus_turbo::pytorch::zero_collective {

namespace zc = primus_turbo::zero_collective;

namespace {

zc::GemmTile to_tile(const std::vector<int64_t> &t) {
    PRIMUS_TURBO_CHECK(t.size() == 6,
                       "tile is [tile_m, tile_n, tile_k, warps_m, warps_n, group_m], got ",
                       t.size(), " values");
    for (int64_t v : t)
        PRIMUS_TURBO_CHECK(v > 0 && v < (1 << 16), "bad tile value ", v);
    return {(int) t[0], (int) t[1], (int) t[2], (int) t[3], (int) t[4], (int) t[5]};
}

// On the current device: the launch goes to its current stream.
void check_matrix(const at::Tensor &t, const char *name, int64_t rows, int64_t cols) {
    PRIMUS_TURBO_CHECK(t.is_cuda() && t.get_device() == at::cuda::current_device() &&
                           t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous(),
                       name, ": contiguous bf16 matrix on the current device expected");
    PRIMUS_TURBO_CHECK(t.size(0) == rows && t.size(1) == cols, name, " is [", t.size(0), ", ",
                       t.size(1), "], expected [", rows, ", ", cols, "]");
    PRIMUS_TURBO_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
                       ": not 16-byte aligned");
}

// [M, K] of a, [N, K] of b, each below 2^31.
void check_operands(const at::Tensor &a, const at::Tensor &b, int64_t &rows, int64_t &N,
                    int64_t &K) {
    PRIMUS_TURBO_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be matrices");
    rows = a.size(0);
    K    = a.size(1);
    N    = b.size(0);
    check_matrix(a, "a", rows, K);
    check_matrix(b, "b", N, K);
    PRIMUS_TURBO_CHECK(rows < (1ll << 31) && N < (1ll << 31) && K < (1ll << 31), "a [", rows, ", ",
                       K, "], b [", N, ", ", K, "]: dimensions must be below 2^31");
}

template <class T> const T *addr(int64_t p) {
    return reinterpret_cast<const T *>(p);
}

} // namespace

std::vector<std::vector<int64_t>> gemm_tiles() {
    std::vector<std::vector<int64_t>> out;
    for (const zc::GemmTile &t : zc::gemm_tiles())
        out.push_back({t.tile_m, t.tile_n, t.tile_k, t.warps_m, t.warps_n});
    return out;
}

void gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
          const std::vector<int64_t> &tile) {
    int64_t M, N, K;
    check_operands(a, b, M, N, K);
    check_matrix(c, "c", M, N);
    zc::gemm(a.data_ptr(), b.data_ptr(), c.data_ptr(), (int) M, (int) N, (int) K, to_tile(tile),
             at::cuda::getCurrentCUDAStream());
}

void ag_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
             int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             bool seg_swizzle, const std::vector<int64_t> &tile) {
    int64_t M, N, K;
    check_operands(a, b, M, N, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zc::kMaxPeers + 1, "num_ranks=", num_ranks);
    PRIMUS_TURBO_CHECK(epoch >= 0 && epoch < (1ll << 32), "epoch=", epoch);
    check_matrix(out, "out", num_ranks * M, N);
    zc::AgGemmArgs args{};
    args.a           = a.data_ptr();
    args.b           = b.data_ptr();
    args.out         = out.data_ptr();
    args.bank        = addr<void>(bank);
    args.flags       = addr<uint64_t>(flags);
    args.epoch       = (uint64_t) epoch;
    args.M           = (int) M;
    args.N           = (int) N;
    args.K           = (int) K;
    args.R           = (int) num_ranks;
    args.rank        = (int) rank;
    args.chunks      = (int) chunks;
    args.seg_swizzle = seg_swizzle;
    zc::ag_gemm(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

namespace {

zc::RsGemmArgs rs_args(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
                       const std::optional<at::Tensor> &stage, int64_t bank, int64_t flags,
                       int64_t counters, int64_t epoch, int64_t num_ranks, int64_t rank,
                       int64_t chunks, int64_t first_tile, int64_t num_tiles) {
    int64_t rows, N, K;
    check_operands(a, b, rows, N, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zc::kMaxPeers + 1, "num_ranks=", num_ranks);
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
    zc::RsGemmArgs args{};
    args.a          = a.data_ptr();
    args.b          = b.data_ptr();
    args.out        = out.data_ptr();
    args.stage      = stage_ptr;
    args.bank       = addr<void>(bank);
    args.flags      = addr<uint64_t>(flags);
    args.counters   = const_cast<uint64_t *>(addr<uint64_t>(counters));
    args.epoch      = (uint64_t) epoch;
    args.M          = (int) M;
    args.N          = (int) N;
    args.K          = (int) K;
    args.R          = (int) num_ranks;
    args.rank       = (int) rank;
    args.chunks     = (int) chunks;
    args.first_tile = (int) first_tile;
    args.num_tiles  = (int) num_tiles;
    return args;
}

} // namespace

void gemm_rs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
             const std::optional<at::Tensor> &stage, int64_t bank, int64_t flags, int64_t counters,
             int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
             const std::vector<int64_t> &tile, int64_t first_tile, int64_t num_tiles) {
    zc::gemm_rs(rs_args(a, b, out, stage, bank, flags, counters, epoch, num_ranks, rank, chunks,
                        first_tile, num_tiles),
                to_tile(tile), at::cuda::getCurrentCUDAStream());
}

void gemm_rs_multi(const std::vector<at::Tensor> &a, const std::vector<at::Tensor> &b,
                   const std::vector<at::Tensor>                &out,
                   const std::vector<std::optional<at::Tensor>> &stage,
                   const std::vector<int64_t> &bank, const std::vector<int64_t> &flags,
                   const std::vector<int64_t> &counters, int64_t epoch, int64_t num_ranks,
                   int64_t rank, const std::vector<int64_t> &chunks,
                   const std::vector<int64_t> &tile, const std::vector<int64_t> &first_tile,
                   const std::vector<int64_t> &num_tiles) {
    const size_t n = a.size();
    PRIMUS_TURBO_CHECK(n >= 1 && n <= (size_t) zc::kMaxRsMulti && b.size() == n &&
                           out.size() == n && stage.size() == n && bank.size() == n &&
                           flags.size() == n && counters.size() == n && chunks.size() == n &&
                           first_tile.size() == n && num_tiles.size() == n,
                       "zero_gemm_rs_multi: ", n, " ops, unequal argument lists");
    zc::RsGemmArgs args[zc::kMaxRsMulti];
    for (size_t i = 0; i < n; i++)
        args[i] = rs_args(a[i], b[i], out[i], stage[i], bank[i], flags[i], counters[i], epoch,
                          num_ranks, rank, chunks[i], first_tile[i], num_tiles[i]);
    zc::gemm_rs_multi(args, (int) n, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

namespace {

zc::A2aGemmArgs a2a_args(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
                         int64_t bank, int64_t flags, int64_t epoch, int64_t num_ranks,
                         int64_t rank, int64_t chunks, bool stagger) {
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zc::kMaxPeers + 1, "num_ranks=", num_ranks);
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
    zc::A2aGemmArgs args{};
    args.a       = a.data_ptr();
    args.b       = b.data_ptr();
    args.out     = out.data_ptr();
    args.bank    = addr<void>(bank);
    args.flags   = addr<uint64_t>(flags);
    args.epoch   = (uint64_t) epoch;
    args.M       = (int) M;
    args.N       = (int) N;
    args.K       = (int) K;
    args.R       = (int) num_ranks;
    args.rank    = (int) rank;
    args.chunks  = (int) chunks;
    args.stagger = stagger;
    return args;
}

} // namespace

void a2a_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
              int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
              bool stagger, const std::vector<int64_t> &tile) {
    zc::a2a_gemm(a2a_args(a, b, out, bank, flags, epoch, num_ranks, rank, chunks, stagger),
                 to_tile(tile), at::cuda::getCurrentCUDAStream());
}

void gemm_a2a(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
              const std::optional<at::Tensor> &stage, int64_t counters, int64_t num_ranks,
              int64_t rank, int64_t chunks, const std::vector<int64_t> &tile,
              const std::optional<at::Tensor> &split_ws,
              const std::optional<at::Tensor> &split_counters) {
    int64_t M, NR, K;
    check_operands(a, b, M, NR, K);
    PRIMUS_TURBO_CHECK(num_ranks >= 1 && num_ranks <= zc::kMaxPeers + 1, "num_ranks=", num_ranks);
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
    zc::GemmA2aArgs args{};
    args.a        = a.data_ptr();
    args.b        = b.data_ptr();
    args.out      = out.data_ptr();
    args.stage    = stage_ptr;
    args.counters = const_cast<uint64_t *>(addr<uint64_t>(counters));
    args.M        = (int) M;
    args.N        = (int) N;
    args.K        = (int) K;
    args.R        = (int) num_ranks;
    args.rank     = (int) rank;
    args.chunks   = (int) chunks;
    if (split_ws.has_value()) {
        PRIMUS_TURBO_CHECK(split_counters.has_value() && split_ws->is_cuda() &&
                               split_ws->scalar_type() == at::kFloat &&
                               split_counters->scalar_type() == at::kLong,
                           "zero_gemm_a2a: split workspace (fp32) and counters (int64)");
        args.split_ws       = split_ws->data_ptr<float>();
        args.split_counters = reinterpret_cast<uint64_t *>(split_counters->data_ptr<int64_t>());
    }
    zc::gemm_a2a(args, to_tile(tile), at::cuda::getCurrentCUDAStream());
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

namespace {

zc::WgradArgs wgrad_args(const at::Tensor &a, const at::Tensor &b, const at::Tensor &dw,
                         int64_t split, const std::optional<at::Tensor> &workspace,
                         const std::optional<at::Tensor> &counters,
                         const std::vector<int64_t> &segments, const std::vector<int64_t> &arrival,
                         const std::vector<int64_t> &seg_range) {
    PRIMUS_TURBO_CHECK(a.dim() == 2 && b.dim() == 2, "zero wgrad: 2-D a and b expected");
    const int64_t nseg = segments.empty() ? 1 : (int64_t) segments.size();
    PRIMUS_TURBO_CHECK(nseg <= zc::kMaxPeers + 1, "zero wgrad: ", nseg, " segments");
    const int64_t K = a.size(0), M = a.size(1) * nseg, N = b.size(1);
    check_rows(a, "a", K, a.size(1));
    check_rows(b, "b", K, N);
    check_rows(dw, "dw", M, N);
    PRIMUS_TURBO_CHECK(K < (1ll << 31) && M < (1ll << 31) && N < (1ll << 31), "zero wgrad: shape");
    zc::WgradArgs args{};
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
    if (!arrival.empty()) {
        // (flags, epoch, chunks, chunk_unit, own_seg) of the segments still arriving
        PRIMUS_TURBO_CHECK(arrival.size() == 5 && !segments.empty(),
                           "zero wgrad: arrival is (flags, epoch, chunks, chunk_unit, own_seg)");
        args.flags      = reinterpret_cast<const uint64_t *>(arrival[0]);
        args.epoch      = (uint64_t) arrival[1];
        args.chunks     = (int) arrival[2];
        args.chunk_unit = (int) arrival[3];
        args.own_seg    = (int) arrival[4];
    }
    if (!seg_range.empty()) {
        PRIMUS_TURBO_CHECK(seg_range.size() == 2 && !segments.empty(),
                           "zero wgrad: seg_range is (first, count) of the segments");
        args.first_seg = (int) seg_range[0];
        args.num_segs  = (int) seg_range[1];
    }
    return args;
}

} // namespace

void gemm_wgrad(const at::Tensor &a, const at::Tensor &b, const at::Tensor &dw, int64_t split,
                const std::optional<at::Tensor> &workspace,
                const std::optional<at::Tensor> &counters, const std::vector<int64_t> &segments,
                const std::vector<int64_t> &arrival, const std::vector<int64_t> &seg_range) {
    zc::gemm_wgrad(wgrad_args(a, b, dw, split, workspace, counters, segments, arrival, seg_range),
                   at::cuda::getCurrentCUDAStream());
}

void a2a_gemm_wgrad(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t bank,
                    int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank, int64_t chunks,
                    bool stagger, const std::vector<int64_t> &tile, const at::Tensor &wa,
                    const at::Tensor &wb, const at::Tensor &dw,
                    const std::vector<int64_t> &segments, const std::vector<int64_t> &arrival,
                    const std::vector<int64_t> &seg_range, int64_t w_first) {
    zc::a2a_gemm_wgrad(
        a2a_args(a, b, out, bank, flags, epoch, num_ranks, rank, chunks, stagger),
        wgrad_args(wa, wb, dw, 1, std::nullopt, std::nullopt, segments, arrival, seg_range),
        (int) w_first, to_tile(tile), at::cuda::getCurrentCUDAStream());
}

Poster::Poster(const std::string &owner, int64_t num_queues, int64_t first_engine) {
    poster_ = zc::create(owner, (int) num_queues, (int) first_engine);
}

Poster::Poster(const std::string &owner, const std::vector<int64_t> &engines) {
    poster_ = zc::create(owner, std::vector<int>(engines.begin(), engines.end()));
}

std::string arch() {
    return zc::arch();
}

int64_t max_copy_bytes() {
    return (int64_t) zc::max_copy_bytes();
}

int64_t kfd_node(int64_t device) {
    return zc::kfd_node((int) device);
}

int64_t link_engine(int64_t node, int64_t peer) {
    return zc::link_engine((int) node, (int) peer);
}

int64_t num_engines(int64_t node) {
    return zc::num_engines((int) node);
}

Poster::~Poster() {
    destroy();
}

void Poster::destroy() {
    if (poster_ != nullptr) {
        zc::destroy(poster_);
        poster_ = nullptr;
    }
}

void Poster::post(int64_t chunks, int64_t src, int64_t src_peer_stride, int64_t chunk_bytes,
                  const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags,
                  int64_t counters, int64_t counter_target, int64_t flag_value) {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(dsts.size() == flags.size() && !dsts.empty() &&
                           dsts.size() <= (size_t) zc::kMaxPeers,
                       "one destination and one flag per peer, at most ", zc::kMaxPeers);
    PRIMUS_TURBO_CHECK(src_peer_stride >= 0 && counter_target >= 0 &&
                           counter_target < (1ll << 32) && flag_value >= 0 &&
                           flag_value < (1ll << 32),
                       "bad src_peer_stride, counter_target or flag_value");
    std::vector<int64_t> srcs, polls;
    for (size_t j = 0; j < dsts.size(); j++) {
        srcs.push_back(src + (int64_t) j * src_peer_stride);
        polls.push_back(counters);
    }
    post_pieces(chunks, chunk_bytes, srcs, dsts, flags, polls, counter_target, false, flag_value, 0,
                {}, false, nullptr);
}

void Poster::post_pieces(int64_t chunks, int64_t chunk_bytes, const std::vector<int64_t> &srcs,
                         const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags,
                         const std::vector<int64_t> &polls, int64_t poll_ref, bool poll_ge,
                         int64_t flag_value, int64_t blocks, const std::vector<int64_t> &order_rot,
                         bool defer, Poster *pair, bool chain) {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(!deferred_, "this poster holds a deferred post");
    PRIMUS_TURBO_CHECK(!(defer && pair), "a deferred post cannot take a pair");
    PRIMUS_TURBO_CHECK(!(chain && (defer || pair)), "a chained post goes out on its own");
    PRIMUS_TURBO_CHECK(pair == nullptr || (pair != this && pair->deferred_ && pair->poster_),
                       "pair: another poster holding a deferred post");
    PRIMUS_TURBO_CHECK(srcs.size() == dsts.size() && flags.size() == dsts.size() &&
                           polls.size() == dsts.size() && !dsts.empty() &&
                           dsts.size() <= (size_t) zc::kMaxPeers,
                       "one source, destination, flag and poll per peer, at most ", zc::kMaxPeers);
    PRIMUS_TURBO_CHECK(poll_ref >= 0 && poll_ref < (1ll << 32) && flag_value >= 0 &&
                           flag_value < (1ll << 32),
                       "bad poll_ref or flag_value");
    zc::Push p{};
    p.num_peers   = (int) dsts.size();
    p.chunks      = (int) chunks;
    p.chunk_bytes = (uint64_t) chunk_bytes;
    for (size_t j = 0; j < dsts.size(); j++) {
        p.src[j]  = (uint64_t) srcs[j];
        p.dst[j]  = (uint64_t) dsts[j];
        p.flag[j] = (uint64_t) flags[j];
        p.poll[j] = (uint64_t) polls[j];
    }
    p.poll_ref = (uint32_t) poll_ref;
    p.poll_ge  = poll_ge;
    PRIMUS_TURBO_CHECK(blocks >= 0 && blocks < (1ll << 31), "blocks=", blocks);
    PRIMUS_TURBO_CHECK(order_rot.empty() || order_rot.size() == dsts.size(),
                       "order_rot: one per peer or none");
    p.blocks   = (uint32_t) blocks;
    p.per_link = !order_rot.empty();
    for (size_t j = 0; j < order_rot.size(); j++) {
        PRIMUS_TURBO_CHECK(order_rot[j] >= 0 && order_rot[j] < (int64_t) dsts.size(), "order_rot");
        p.order_rot[j] = (int) order_rot[j];
    }
    if (defer) {
        pending_      = p;
        pending_flag_ = (uint32_t) flag_value;
        deferred_     = true;
    } else if (pair != nullptr) {
        pair->deferred_ = false;
        zc::post_pair(pair->poster_, pair->pending_, pair->pending_flag_, poster_, p,
                      (uint32_t) flag_value, at::cuda::getCurrentCUDAStream());
    } else {
        zc::post(poster_, p, (uint32_t) flag_value, at::cuda::getCurrentCUDAStream(), chain);
    }
}

void Poster::join() {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    PRIMUS_TURBO_CHECK(!deferred_, "join with a deferred post outstanding");
    zc::join(poster_, at::cuda::getCurrentCUDAStream());
}

std::vector<std::vector<int64_t>> Poster::queue_state() const {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    std::vector<std::vector<int64_t>> out;
    for (const auto &s : zc::queue_state(poster_))
        out.push_back({(int64_t) s.rptr, (int64_t) s.wptr, (int64_t) s.done});
    return out;
}

int64_t Poster::num_queues() const {
    PRIMUS_TURBO_CHECK(poster_ != nullptr, "poster destroyed");
    return zc::num_queues(poster_);
}

} // namespace primus_turbo::pytorch::zero_collective

#endif // PRIMUS_TURBO_GFX1250 || PRIMUS_TURBO_GFX950
