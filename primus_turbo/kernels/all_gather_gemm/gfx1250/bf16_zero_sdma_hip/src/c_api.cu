/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The C entry of this Cell's library: production's Zero* SDMA poster (zero/collective/
// zero_collective.cu) and collective GEMMs (zero/collective_gemm/), unchanged, behind C functions
// over plain pointers and integers, so that the Cell binds them with ctypes (src/native.py) instead
// of the package's torch extension. It replaces the pybind layer of production
// (csrc/pytorch/zero_collective/zero_collective.cpp, csrc/pytorch/zero_collective_gemm/
// zero_collective_gemm.cpp): the same argument checks and the same deferred / paired posts, with a
// status and a message instead of an exception.
//
// One symbol is exported, zero_symbol(name): the address of the function of that name below (null
// for an unknown name), which src/native.py looks up by name with the C signature it knows. Every
// function returns 0, or with a message in `error` 1 for an invalid argument (a ValueError in Python)
// and 3 for a failure of production's code or of HIP (a RuntimeError).
#include "zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "zero/include/zero_collective.h"
#include "zero/include/zero_collective_gemm.h"
#if defined(PRIMUS_TURBO_ZERO_GFX1250)
#include "zero/gemm/gfx1250/tile_config.cuh"
#else
#include "zero/gemm/gfx950/tile_config.cuh"
#endif

namespace {

namespace zc  = primus_turbo::zero_collective;
namespace zcg = primus_turbo::zero_collective_gemm;
namespace zg  = primus_turbo::zero_gemm;

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, RUNTIME = 3 };

struct BadArgument {
    std::string what;
};

void require(bool ok, const std::string &what) {
    if (!ok)
        throw BadArgument{what};
}

int32_t report(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0)
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    return status;
}

// fn() with its exceptions turned into a status and a message.
template <class F> int32_t guarded(char *error, int64_t error_size, F &&fn) {
    try {
        fn();
        return OK;
    } catch (const BadArgument &e) {
        return report(BAD_ARGUMENT, error, error_size, e.what.c_str());
    } catch (const std::exception &e) {
        return report(RUNTIME, error, error_size, e.what());
    } catch (...) {
        return report(RUNTIME, error, error_size, "unknown exception");
    }
}

template <class T> const T *addr(int64_t p) {
    return reinterpret_cast<const T *>(p);
}

zc::DeviceEpoch device_epoch(int64_t word, int64_t bank_bytes, int64_t floor) {
    require(bank_bytes >= 0 && floor >= 0 && (word != 0 || (bank_bytes == 0 && floor == 0)),
            "bad device epoch");
    return {addr<uint64_t>(word), (uint64_t) bank_bytes, (uint64_t) floor};
}

zg::GemmTile to_tile(const int64_t *t) {
    require(t != nullptr, "tile is [tile_m, tile_n, tile_k, warps_m, warps_n, group_m]");
    for (int i = 0; i < 6; i++)
        require(t[i] > 0 && t[i] < (1 << 16), "bad tile value " + std::to_string(t[i]));
    return {(int) t[0], (int) t[1], (int) t[2], (int) t[3], (int) t[4], (int) t[5]};
}

// production's pytorch::zero_collective::Poster: a poster and the post it holds back (defer) for
// the next post of another poster that names it as its pair.
struct Poster {
    zc::Poster  *poster         = nullptr;
    bool         deferred       = false;
    zc::Push     pending        = {};
    uint32_t     pending_flag   = 0;
    bool         deferred_xfers = false;
    zc::XferPost pending_xfers  = {};
};

hipStream_t as_stream(void *stream) {
    return static_cast<hipStream_t>(stream);
}

} // namespace

extern "C" {

// zc::create(owner, num_queues, first_engine), or with n_engines > 0 zc::create(owner, engines).
static int32_t poster_create(const char *owner, int64_t num_queues, int64_t first_engine,
                             const int64_t *engines, int64_t n_engines, void **out, char *error,
                             int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(owner != nullptr && out != nullptr, "owner and out are given");
        auto *p = new Poster{};
        try {
            if (n_engines > 0)
                p->poster = zc::create(owner, std::vector<int>(engines, engines + n_engines));
            else
                p->poster = zc::create(owner, (int) num_queues, (int) first_engine);
        } catch (...) {
            delete p;
            throw;
        }
        *out = p;
    });
}

static int32_t poster_destroy(void *handle, char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        auto *p = static_cast<Poster *>(handle);
        if (p == nullptr)
            return;
        if (p->poster != nullptr)
            zc::destroy(p->poster);
        delete p;
    });
}

static int32_t poster_post_pieces(void *handle, int64_t chunks, int64_t chunk_bytes,
                                  const int64_t *srcs, const int64_t *dsts, const int64_t *flags,
                                  const int64_t *polls, int64_t n, int64_t poll_ref,
                                  int32_t poll_ge, int64_t flag_value, int64_t blocks,
                                  const int64_t *order_rot, int64_t n_order_rot, int32_t defer,
                                  void *pair_handle, int32_t chain, int32_t signal,
                                  int64_t epoch_word, int64_t bank_bytes, int64_t epoch_floor,
                                  void *stream, char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        auto *self = static_cast<Poster *>(handle);
        auto *pair = static_cast<Poster *>(pair_handle);
        require(self != nullptr && self->poster != nullptr, "poster destroyed");
        require(!self->deferred && !self->deferred_xfers, "this poster holds a deferred post");
        require(!(defer && pair), "a deferred post cannot take a pair");
        require(!(chain && (defer || pair)), "a chained post goes out on its own");
        require(signal || !(defer || pair), "a post without a signal goes out on its own");
        require(pair == nullptr || (pair != self && pair->deferred && pair->poster),
                "pair: another poster holding a deferred post");
        require(n >= 1 && n <= zc::kMaxPeers,
                "one source, destination, flag and poll per peer, at most " +
                    std::to_string(zc::kMaxPeers));
        require(poll_ref >= 0 && poll_ref < (1ll << 32) && flag_value >= 0 &&
                    flag_value < (1ll << 32),
                "bad poll_ref or flag_value");
        zc::Push p{};
        p.num_peers   = (int) n;
        p.chunks      = (int) chunks;
        p.chunk_bytes = (uint64_t) chunk_bytes;
        for (int64_t j = 0; j < n; j++) {
            p.src[j]  = (uint64_t) srcs[j];
            p.dst[j]  = (uint64_t) dsts[j];
            p.flag[j] = (uint64_t) flags[j];
            p.poll[j] = (uint64_t) polls[j];
        }
        p.poll_ref = (uint32_t) poll_ref;
        p.poll_ge  = poll_ge != 0;
        p.epoch    = device_epoch(epoch_word, bank_bytes, epoch_floor);
        require(blocks >= 0 && blocks < (1ll << 31), "blocks=" + std::to_string(blocks));
        require(n_order_rot == 0 || n_order_rot == n, "order_rot: one per peer or none");
        p.blocks   = (uint32_t) blocks;
        p.per_link = n_order_rot > 0;
        for (int64_t j = 0; j < n_order_rot; j++) {
            require(order_rot[j] >= 0 && order_rot[j] < n, "order_rot");
            p.order_rot[j] = (int) order_rot[j];
        }
        if (defer) {
            self->pending      = p;
            self->pending_flag = (uint32_t) flag_value;
            self->deferred     = true;
        } else if (pair != nullptr) {
            pair->deferred = false;
            zc::post_pair(pair->poster, pair->pending, pair->pending_flag, self->poster, p,
                          (uint32_t) flag_value, as_stream(stream));
        } else {
            zc::post(self->poster, p, (uint32_t) flag_value, as_stream(stream), chain != 0,
                     signal != 0);
        }
    });
}

// Each xfer is [src, dst, bytes, poll, poll_stride, nocopy, fence...]: xfer x is the lengths[x]
// values from values + offsets of the ones before.
static int32_t poster_post_xfers(void *handle, int64_t chunks, const int64_t *values,
                                 const int64_t *lengths, int64_t n_xfers, int64_t poll_ref,
                                 int32_t poll_ge, int64_t flag_value, int32_t defer,
                                 void *pair_handle, int64_t epoch_word, int64_t bank_bytes,
                                 int64_t epoch_floor, void *stream, char *error,
                                 int64_t error_size) {
    return guarded(error, error_size, [&] {
        auto *self = static_cast<Poster *>(handle);
        auto *pair = static_cast<Poster *>(pair_handle);
        require(self != nullptr && self->poster != nullptr, "poster destroyed");
        require(!self->deferred && !self->deferred_xfers, "this poster holds a deferred post");
        require(!(defer && pair), "a deferred post cannot take a pair");
        require(pair == nullptr || (pair != self && pair->deferred_xfers && pair->poster),
                "pair: another poster holding a deferred xfer post");
        require(n_xfers >= 0 && n_xfers <= zc::kMaxXfers,
                "at most " + std::to_string(zc::kMaxXfers) + " xfers");
        require(poll_ref >= 0 && poll_ref < (1ll << 32) && flag_value >= 0 &&
                    flag_value < (1ll << 32) && chunks >= 1 && chunks <= zc::kMaxChunks,
                "bad chunks, poll_ref or flag_value");
        zc::XferPost p{};
        p.num_xfers = (int) n_xfers;
        p.chunks    = (int) chunks;
        p.poll_ref  = (uint32_t) poll_ref;
        p.poll_ge   = poll_ge != 0;
        p.epoch     = device_epoch(epoch_word, bank_bytes, epoch_floor);
        const int64_t *v = values;
        for (int64_t x = 0; x < n_xfers; x++) {
            const int64_t len = lengths[x];
            require(len >= 6 && len <= 6 + zc::kMaxPeers,
                    "xfer is [src, dst, bytes, poll, poll_stride, nocopy, fence...]");
            require(v[2] >= 0 && v[4] >= 0 && v[4] < (1ll << 32), "bad bytes or poll_stride");
            zc::Xfer &t   = p.x[x];
            t.src         = (uint64_t) v[0];
            t.dst         = (uint64_t) v[1];
            t.bytes       = (uint64_t) v[2];
            t.poll        = (uint64_t) v[3];
            t.poll_stride = (uint32_t) v[4];
            t.nocopy      = v[5] != 0;
            t.num_fences  = (int) len - 6;
            for (int f = 0; f < t.num_fences; f++)
                t.fence[f] = (uint64_t) v[6 + f];
            v += len;
        }
        if (defer) {
            self->pending_xfers  = p;
            self->pending_flag   = (uint32_t) flag_value;
            self->deferred_xfers = true;
        } else if (pair != nullptr) {
            pair->deferred_xfers = false;
            zc::post_xfers_pair(pair->poster, pair->pending_xfers, pair->pending_flag,
                                self->poster, p, (uint32_t) flag_value, as_stream(stream));
        } else {
            zc::post_xfers(self->poster, p, (uint32_t) flag_value, as_stream(stream));
        }
    });
}

static int32_t poster_join(void *handle, void *stream, char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        auto *self = static_cast<Poster *>(handle);
        require(self != nullptr && self->poster != nullptr, "poster destroyed");
        require(!self->deferred && !self->deferred_xfers, "join with a deferred post outstanding");
        zc::join(self->poster, as_stream(stream));
    });
}

static int32_t poster_num_queues(void *handle, int64_t *out, char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        auto *self = static_cast<Poster *>(handle);
        require(self != nullptr && self->poster != nullptr && out != nullptr, "poster destroyed");
        *out = zc::num_queues(self->poster);
    });
}

// Per queue (at most capacity): engine read pointer, published write pointer, completed post.
static int32_t poster_queue_state(void *handle, int64_t *out, int64_t capacity, int64_t *count,
                                  char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        auto *self = static_cast<Poster *>(handle);
        require(self != nullptr && self->poster != nullptr && count != nullptr, "poster destroyed");
        const auto state = zc::queue_state(self->poster);
        *count           = (int64_t) state.size();
        for (size_t i = 0; i < state.size() && (int64_t) i < capacity; i++) {
            out[3 * i]     = (int64_t) state[i].rptr;
            out[3 * i + 1] = (int64_t) state[i].wptr;
            out[3 * i + 2] = (int64_t) state[i].done;
        }
    });
}

static int32_t join_call(void *const *handles, int64_t n, int64_t epoch_word, int64_t epoch_floor,
                         const int64_t *counters, const int64_t *counts, int64_t n_counters,
                         void *stream, char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        std::vector<zc::Poster *> ps;
        for (int64_t i = 0; i < n; i++) {
            const auto *p = static_cast<const Poster *>(handles[i]);
            require(p != nullptr && p->poster != nullptr, "poster destroyed");
            require(!p->deferred && !p->deferred_xfers, "join with a deferred post outstanding");
            ps.push_back(p->poster);
        }
        std::vector<uint64_t *> cs;
        std::vector<int>        ns;
        for (int64_t k = 0; k < n_counters; k++) {
            cs.push_back(reinterpret_cast<uint64_t *>(counters[k]));
            ns.push_back((int) counts[k]);
        }
        zc::join_call(ps, reinterpret_cast<uint64_t *>(epoch_word), (uint64_t) epoch_floor, cs, ns,
                      as_stream(stream));
    });
}

// what: 0 the most bytes of one COPY_LINEAR; 1 kfd_node(a); 2 link_engine(a, b); 3 num_engines(a);
// 4 lane_queues(owner); 5 the architecture, 1250 or 950.
static int32_t query(int64_t what, int64_t a, int64_t b, const char *owner, int64_t *out,
                     char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(out != nullptr, "out is given");
        switch (what) {
        case 0:
            *out = (int64_t) zc::max_copy_bytes();
            break;
        case 1:
            *out = zc::kfd_node((int) a);
            break;
        case 2:
            *out = zc::link_engine((int) a, (int) b);
            break;
        case 3:
            *out = zc::num_engines((int) a);
            break;
        case 4:
            require(owner != nullptr, "owner is given");
            *out = zc::lane_queues(owner);
            break;
        case 5:
            *out = std::strcmp(zc::arch(), "gfx1250") == 0 ? 1250 : 950;
            break;
        default:
            require(false, "unknown query " + std::to_string(what));
        }
    });
}

// The compiled tile geometry: tile_m, tile_n, tile_k, warps_m, warps_n.
static int32_t gemm_tile(int64_t *out, char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        using Cfg = zg::gemm_tile::TileConfig;
        require(out != nullptr, "out is given");
        const int64_t t[5] = {Cfg::kTileM, Cfg::kTileN, Cfg::kTileK, Cfg::kWarpsM, Cfg::kWarpsN};
        std::memcpy(out, t, sizeof(t));
    });
}

// production's pytorch::zero_collective_gemm::ag_gemm, the operands as pointers and their shape
// (src/native.py checks the tensors): a [M, K], b [N, K], out [R * M, N].
static int32_t ag_gemm(const void *a, const void *b, void *out, int64_t M, int64_t N, int64_t K,
                       int64_t bank, int64_t flags, int64_t epoch, int64_t num_ranks, int64_t rank,
                       int64_t chunks, int32_t seg_swizzle, const int64_t *tile, int64_t epoch_word,
                       int64_t bank_bytes, int64_t epoch_floor, void *stream, char *error,
                       int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks out of range");
        require(epoch >= 0 && epoch < (1ll << 32), "epoch out of range");
        require(M < (1ll << 31) && N < (1ll << 31) && K < (1ll << 31),
                "dimensions must be below 2^31");
        zcg::AgGemmArgs g{};
        g.a            = a;
        g.b            = b;
        g.out          = out;
        g.bank         = addr<void>(bank);
        g.flags        = addr<uint64_t>(flags);
        g.epoch        = (uint64_t) epoch;
        g.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
        g.M            = (int) M;
        g.N            = (int) N;
        g.K            = (int) K;
        g.R            = (int) num_ranks;
        g.rank         = (int) rank;
        g.chunks       = (int) chunks;
        g.seg_swizzle  = seg_swizzle != 0;
        zcg::ag_gemm(g, to_tile(tile), as_stream(stream));
    });
}

// production's pytorch::zero_collective_gemm::gemm_rs: a [R * M, K], b [N, K], out [M, N], stage
// [(R - 1) * M, N] (null for one rank).
static int32_t gemm_rs(const void *a, const void *b, void *out, void *stage, int64_t M, int64_t N,
                       int64_t K, int64_t bank, int64_t flags, int64_t counters, int64_t epoch,
                       int64_t num_ranks, int64_t rank, int64_t chunks, const int64_t *tile,
                       int64_t first_tile, int64_t num_tiles, int64_t epoch_word,
                       int64_t bank_bytes, int64_t epoch_floor, void *stream, char *error,
                       int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks out of range");
        require(epoch >= 0 && epoch < (1ll << 32), "epoch out of range");
        require(num_ranks * M < (1ll << 31) && N < (1ll << 31) && K < (1ll << 31),
                "dimensions must be below 2^31");
        require(num_ranks == 1 || stage != nullptr, "zero_gemm_rs: no staging buffer");
        zcg::RsGemmArgs g{};
        g.a            = a;
        g.b            = b;
        g.out          = out;
        g.stage        = num_ranks > 1 ? stage : nullptr;
        g.bank         = addr<void>(bank);
        g.flags        = addr<uint64_t>(flags);
        g.counters     = const_cast<uint64_t *>(addr<uint64_t>(counters));
        g.epoch        = (uint64_t) epoch;
        g.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
        g.M            = (int) M;
        g.N            = (int) N;
        g.K            = (int) K;
        g.R            = (int) num_ranks;
        g.rank         = (int) rank;
        g.chunks       = (int) chunks;
        g.first_tile   = (int) first_tile;
        g.num_tiles    = (int) num_tiles;
        zcg::gemm_rs(g, to_tile(tile), as_stream(stream));
    });
}

// production's pytorch::zero_collective_gemm::a2a_gemm: a [R * M, K], b [N, R * K], out [M, N].
static int32_t a2a_gemm(const void *a, const void *b, void *out, int64_t M, int64_t N, int64_t K,
                        int64_t bank, int64_t flags, int64_t epoch, int64_t num_ranks,
                        int64_t rank, int64_t chunks, int32_t stagger, const int64_t *tile,
                        int64_t epoch_word, int64_t bank_bytes, int64_t epoch_floor, void *stream,
                        char *error, int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks out of range");
        require(num_ranks * M < (1ll << 31) && N < (1ll << 31) && num_ranks * K < (1ll << 31),
                "dimensions must be below 2^31");
        require(epoch >= 0 && epoch < (1ll << 32), "epoch out of range");
        zcg::A2aGemmArgs g{};
        g.a            = a;
        g.b            = b;
        g.out          = out;
        g.bank         = addr<void>(bank);
        g.flags        = addr<uint64_t>(flags);
        g.epoch        = (uint64_t) epoch;
        g.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
        g.M            = (int) M;
        g.N            = (int) N;
        g.K            = (int) K;
        g.R            = (int) num_ranks;
        g.rank         = (int) rank;
        g.chunks       = (int) chunks;
        g.stagger      = stagger != 0;
        zcg::a2a_gemm(g, to_tile(tile), as_stream(stream));
    });
}

// production's pytorch::zero_collective_gemm::gemm_a2a: a [M, K], b [R * N, K], out [R * M, N],
// stage [(R - 1) * M, N] (null for one rank).
static int32_t gemm_a2a(const void *a, const void *b, void *out, void *stage, int64_t M, int64_t N,
                        int64_t K, int64_t counters, int64_t num_ranks, int64_t rank,
                        int64_t chunks, const int64_t *tile, int64_t epoch_word,
                        int64_t bank_bytes, int64_t epoch_floor, void *stream, char *error,
                        int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(num_ranks >= 1 && num_ranks <= zcg::kMaxPeers + 1, "num_ranks out of range");
        require(M < (1ll << 31) && num_ranks * N < (1ll << 31) && K < (1ll << 31),
                "dimensions must be below 2^31");
        require(num_ranks == 1 || stage != nullptr, "zero_gemm_a2a: no staging buffer");
        zcg::GemmA2aArgs g{};
        g.a            = a;
        g.b            = b;
        g.out          = out;
        g.stage        = num_ranks > 1 ? stage : nullptr;
        g.counters     = const_cast<uint64_t *>(addr<uint64_t>(counters));
        g.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
        g.M            = (int) M;
        g.N            = (int) N;
        g.K            = (int) K;
        g.R            = (int) num_ranks;
        g.rank         = (int) rank;
        g.chunks       = (int) chunks;
        zcg::gemm_a2a(g, to_tile(tile), as_stream(stream));
    });
}

// production's pytorch::zero_collective::reduce (zero_reduce_scatter's and zero_all_reduce's reduce, gfx1250): out
// (dtype 0 bf16, 1 fp32; n elements) = the sum of the own rows at `own` and the bank slots.
static int32_t reduce(int64_t own, int64_t bank, void *out, int64_t n, int32_t dtype, int64_t flags,
                      int64_t epoch, int64_t slot_bytes, int64_t num_ranks, int64_t rank,
                      int64_t chunks, int64_t num_blocks, int64_t epoch_word, int64_t bank_bytes,
                      int64_t epoch_floor, int64_t done, int64_t tiles, void *stream, char *error,
                      int64_t error_size) {
    return guarded(error, error_size, [&] {
        require(out != nullptr && n >= 0 && (dtype == 0 || dtype == 1), "zero reduce: out");
        require(epoch >= 0 && epoch < (1ll << 32) && slot_bytes >= 0, "bad epoch or slot");
        zc::ReduceArgs a{};
        a.own          = addr<void>(own);
        a.bank         = addr<void>(bank);
        a.out          = out;
        a.flags        = addr<uint64_t>(flags);
        a.epoch        = (uint64_t) epoch;
        a.device_epoch = device_epoch(epoch_word, bank_bytes, epoch_floor);
        a.n            = (uint64_t) n;
        a.slot_bytes   = (uint64_t) slot_bytes;
        a.R            = (int) num_ranks;
        a.rank         = (int) rank;
        a.chunks       = (int) chunks;
        a.dtype        = dtype;
        a.num_blocks   = (int) num_blocks;
        a.done         = reinterpret_cast<uint64_t *>(done);
        a.tiles        = reinterpret_cast<uint64_t *>(tiles);
#if defined(ZERO_CELL_REDUCE)
        zc::reduce(a, as_stream(stream));
#else
        (void) stream;
        require(false, "zero reduce: this library has no reduce (the standalone reduce-scatter's, gfx1250)");
#endif
    });
}

__attribute__((visibility("default"))) const void *zero_symbol(const char *name) {
    struct Entry {
        const char *name;
        const void *fn;
    };
    static const Entry table[] = {
        {"poster_create", (const void *) &poster_create},
        {"poster_destroy", (const void *) &poster_destroy},
        {"poster_post_pieces", (const void *) &poster_post_pieces},
        {"poster_post_xfers", (const void *) &poster_post_xfers},
        {"poster_join", (const void *) &poster_join},
        {"poster_num_queues", (const void *) &poster_num_queues},
        {"poster_queue_state", (const void *) &poster_queue_state},
        {"join_call", (const void *) &join_call},
        {"query", (const void *) &query},
        {"gemm_tile", (const void *) &gemm_tile},
        {"ag_gemm", (const void *) &ag_gemm},
        {"gemm_rs", (const void *) &gemm_rs},
        {"a2a_gemm", (const void *) &a2a_gemm},
        {"gemm_a2a", (const void *) &gemm_a2a},
        {"reduce", (const void *) &reduce},
    };
    if (name == nullptr)
        return nullptr;
    for (const Entry &e : table)
        if (std::strcmp(e.name, name) == 0)
            return e.fn;
    return nullptr;
}

} // extern "C"

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
