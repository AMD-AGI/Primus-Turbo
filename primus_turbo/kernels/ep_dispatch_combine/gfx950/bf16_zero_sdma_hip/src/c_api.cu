/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The C entry of this Cell: ZeroEP's host API (zero_ep.h) as C functions over an opaque engine,
// gathered in one table that zero_ep_api() returns (src/bind.py makes the Python context of it).
// Every function returns a status and, for a nonzero one, writes a message into `error`:
//   0  done (work enqueued on `stream`, nothing synchronized unless the function says so);
//   1  an invalid argument (a null pointer, a negative count, an unknown buffer), nothing done;
//   3  the engine refused or failed (a protocol error such as a buffer generation out of order,
//      a HIP or KFD failure); what zero_ep.h's function threw.
// It is new host code; the device code and the Engine are main's, unchanged (ep/zero_ep.cu).

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "zero_ep.h"

namespace {

namespace ep = primus_turbo::zero_ep;

constexpr int32_t kOk = 0, kBadArgument = 1, kFailed = 3;

int32_t fail(int32_t status, char *error, int64_t error_size, const char *message) {
    if (error != nullptr && error_size > 0)
        std::snprintf(error, (size_t) error_size, "%s", message);
    return status;
}

// Runs f, mapping an exception of the engine to kFailed with its message.
template <class F> int32_t guarded(char *error, int64_t error_size, F &&f) {
    try {
        f();
        return kOk;
    } catch (const std::exception &e) {
        return fail(kFailed, error, error_size, e.what());
    } catch (...) {
        return fail(kFailed, error, error_size, "unknown C++ exception");
    }
}

#define ZEP_REQUIRE(cond, message)                                                                 \
    do {                                                                                           \
        if (!(cond))                                                                               \
            return fail(kBadArgument, error, error_size, message);                                 \
    } while (false)

ep::Engine *as_engine(void *engine) {
    return static_cast<ep::Engine *>(engine);
}

ep::Buffer buffer(int64_t index, int64_t gen) {
    return {(int) index, (uint64_t) gen};
}

int32_t create(int64_t rank, int64_t num_ranks, int64_t num_experts, int64_t num_topk,
               int64_t max_tokens, int64_t num_queues, int64_t row_bytes, int64_t capacity,
               const uint64_t *crecv_ptrs, const uint64_t *cctrl_ptrs, uint64_t part_ptr,
               const int64_t *kfd_nodes, const char *group, void **engine, char *error,
               int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && crecv_ptrs != nullptr && cctrl_ptrs != nullptr &&
                    part_ptr != 0 && kfd_nodes != nullptr && group != nullptr,
                "needs every rank's combine receive buffer, control words and KFD node, a partial "
                "buffer, a group name and the engine's address");
    ZEP_REQUIRE(num_ranks >= 1 && num_ranks <= ep::kMaxRanks && rank >= 0 && rank < num_ranks,
                "rank and num_ranks out of range");
    *engine = nullptr;
    return guarded(error, error_size, [&] {
        const ep::Config config{(int) rank,       (int) num_ranks,  (int) num_experts,
                                (int) num_topk,   (int) max_tokens, (int) num_queues,
                                row_bytes,        capacity,         std::string(group)};
        const std::vector<int> nodes(kfd_nodes, kfd_nodes + num_ranks);
        *engine = ep::create(config, crecv_ptrs, cctrl_ptrs, part_ptr, nodes.data());
    });
}

int32_t destroy(void *engine, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr, "no engine");
    return guarded(error, error_size, [&] { ep::destroy(as_engine(engine)); });
}

int32_t add_routing_buffers(void *engine, int64_t count, const uint64_t *ctrl_ptrs, char *error,
                            int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && ctrl_ptrs != nullptr && count > 0,
                "add_routing_buffers needs an engine, a count and every rank's block");
    return guarded(error, error_size,
                   [&] { ep::add_routing_buffers(as_engine(engine), (int) count, ctrl_ptrs); });
}

int32_t add_staging_buffers(void *engine, int64_t count, const uint64_t *rows_ptrs,
                            const uint64_t *signal_ptrs, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rows_ptrs != nullptr && signal_ptrs != nullptr && count > 0,
                "add_staging_buffers needs an engine, a count and every rank's blocks");
    return guarded(error, error_size, [&] {
        ep::add_staging_buffers(as_engine(engine), (int) count, rows_ptrs, signal_ptrs);
    });
}

int32_t reset_staging_buffers(void *engine, int64_t capacity, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr, "no engine");
    return guarded(error, error_size,
                   [&] { ep::reset_staging_buffers(as_engine(engine), capacity); });
}

int32_t num_buffers(void *engine, int64_t *routing, int64_t *staging, char *error,
                    int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && routing != nullptr && staging != nullptr, "no engine");
    return guarded(error, error_size, [&] {
        *routing = ep::num_routing_buffers(as_engine(engine));
        *staging = ep::num_staging_buffers(as_engine(engine));
    });
}

int32_t dispatch(void *engine, int64_t rbuf, int64_t rgen, int64_t sbuf, int64_t sgen,
                 const int64_t *topk_idx, const float *probs, const void *x, int64_t num_tokens,
                 int64_t epoch, void *stream, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1 && sbuf >= 0 && sgen >= 1,
                "dispatch needs an engine and buffers at generations from 1");
    ZEP_REQUIRE(num_tokens >= 0 && num_tokens < (int64_t) 1 << 31, "num_tokens out of range");
    return guarded(error, error_size, [&] {
        ep::dispatch(as_engine(engine), buffer(rbuf, rgen), buffer(sbuf, sgen), topk_idx, probs,
                     x, (int) num_tokens, (uint64_t) epoch, (hipStream_t) stream);
    });
}

int32_t replay(void *engine, int64_t rbuf, int64_t rgen, int64_t sbuf, int64_t sgen,
               const void *x, int64_t num_tokens, int64_t epoch, int64_t route_epoch,
               void *stream, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1 && sbuf >= 0 && sgen >= 1,
                "replay needs an engine and buffers at generations from 1");
    ZEP_REQUIRE(num_tokens >= 0 && num_tokens < (int64_t) 1 << 31, "num_tokens out of range");
    return guarded(error, error_size, [&] {
        ep::replay(as_engine(engine), buffer(rbuf, rgen), buffer(sbuf, sgen), x, (int) num_tokens,
                   (uint64_t) epoch, (uint64_t) route_epoch, (hipStream_t) stream);
    });
}

int32_t wait(void *engine, int64_t rbuf, int64_t rgen, int64_t sbuf, int64_t sgen, int64_t epoch,
             int64_t route_epoch, int64_t *group_lens, int64_t *group_offs, void *out,
             const void *x, void *stream, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1 && sbuf >= 0 && sgen >= 1 &&
                    group_lens != nullptr && group_offs != nullptr,
                "wait needs an engine, buffers at generations from 1 and the count outputs");
    return guarded(error, error_size, [&] {
        ep::wait(as_engine(engine), buffer(rbuf, rgen), buffer(sbuf, sgen), (uint64_t) epoch,
                 (uint64_t) route_epoch, group_lens, group_offs, out, x, (hipStream_t) stream);
    });
}

int32_t received_rows(void *engine, int64_t rbuf, int64_t rgen, int64_t route_epoch,
                      int64_t *rows, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1 && rows != nullptr,
                "received_rows needs an engine and a routing buffer at a generation from 1");
    return guarded(error, error_size, [&] {
        *rows = ep::received_rows(as_engine(engine), buffer(rbuf, rgen), (uint64_t) route_epoch);
    });
}

int32_t permuted_probs(void *engine, int64_t rbuf, int64_t rgen, int64_t route_epoch, float *out,
                       void *stream, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1 && out != nullptr,
                "permuted_probs needs an engine, a routing buffer and out");
    return guarded(error, error_size, [&] {
        ep::permuted_probs(as_engine(engine), buffer(rbuf, rgen), (uint64_t) route_epoch, out,
                           (hipStream_t) stream);
    });
}

int32_t combine_post(void *engine, int64_t rbuf, int64_t rgen, int64_t route_epoch, int64_t seq,
                     const void *y, int32_t weighted, const float *grad_permuted_probs,
                     void *stream, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1,
                "combine_post needs an engine and a routing buffer");  // y is empty without rows
    return guarded(error, error_size, [&] {
        ep::combine_post(as_engine(engine), buffer(rbuf, rgen), (uint64_t) route_epoch,
                         (uint64_t) seq, y, weighted != 0, grad_permuted_probs,
                         (hipStream_t) stream);
    });
}

int32_t combine_final(void *engine, int64_t rbuf, int64_t rgen, int64_t route_epoch, int64_t seq,
                      int64_t num_tokens, void *out, float *grad_probs, void *stream, char *error,
                      int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && rbuf >= 0 && rgen >= 1,
                "combine_final needs an engine and a routing buffer");
    ZEP_REQUIRE(num_tokens >= 0 && num_tokens < (int64_t) 1 << 31 &&
                    (out != nullptr || num_tokens == 0),
                "combine_final needs out for its tokens");
    return guarded(error, error_size, [&] {
        ep::combine_final(as_engine(engine), buffer(rbuf, rgen), (uint64_t) route_epoch,
                          (uint64_t) seq, (int) num_tokens, out, grad_probs,
                          (hipStream_t) stream);
    });
}

int32_t release(void *engine, const int64_t *routing, const int64_t *routing_gens,
                int64_t num_routing, const int64_t *staging, const int64_t *staging_gens,
                int64_t num_staging, void *stream, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && num_routing >= 0 && num_staging >= 0 &&
                    (num_routing == 0 || (routing != nullptr && routing_gens != nullptr)) &&
                    (num_staging == 0 || (staging != nullptr && staging_gens != nullptr)),
                "release needs an engine and one generation per buffer");
    std::vector<ep::Buffer> r, p;
    for (int64_t j = 0; j < num_routing; j++) {
        ZEP_REQUIRE(routing[j] >= 0 && routing_gens[j] >= 1, "a routing buffer to release");
        r.push_back(buffer(routing[j], routing_gens[j]));
    }
    for (int64_t j = 0; j < num_staging; j++) {
        ZEP_REQUIRE(staging[j] >= 0 && staging_gens[j] >= 1, "a staging buffer to release");
        p.push_back(buffer(staging[j], staging_gens[j]));
    }
    return guarded(error, error_size, [&] {
        ep::release(as_engine(engine), r.data(), (int) r.size(), p.data(), (int) p.size(),
                    (hipStream_t) stream);
    });
}

int32_t overflow_flag(void *engine, int32_t **flag, char *error, int64_t error_size) {
    ZEP_REQUIRE(engine != nullptr && flag != nullptr, "no engine");
    return guarded(error, error_size, [&] { *flag = ep::overflow_flag(as_engine(engine)); });
}

int32_t sizes(int64_t num_ranks, int64_t num_experts, int64_t max_tokens, int64_t num_topk,
              int64_t *routing_bytes, int64_t *signal_bytes, int64_t *ctrl_bytes, char *error,
              int64_t error_size) {
    ZEP_REQUIRE(routing_bytes != nullptr && signal_bytes != nullptr && ctrl_bytes != nullptr,
                "no outputs");
    return guarded(error, error_size, [&] {
        *routing_bytes = (int64_t) ep::routing_buffer_bytes((int) num_ranks, (int) num_experts,
                                                            (int) max_tokens, (int) num_topk);
        *signal_bytes  = (int64_t) ep::staging_signal_bytes();
        *ctrl_bytes    = (int64_t) ep::combine_ctrl_bytes();
    });
}

// The KFD node of the calling thread's current HIP device, whether rows must be uncached, the
// queues an engine may have, and the build's architecture.
int32_t device_info(int64_t *kfd_node, int32_t *rows_uncached, int64_t *lane_queues,
                    char *arch, int64_t arch_size, char *error, int64_t error_size) {
    ZEP_REQUIRE(kfd_node != nullptr && rows_uncached != nullptr && lane_queues != nullptr &&
                    arch != nullptr && arch_size > 0,
                "no outputs");
    return guarded(error, error_size, [&] {
        int device;
        if (hipGetDevice(&device) != hipSuccess)
            throw std::runtime_error("hipGetDevice failed");
        *kfd_node      = ep::kfd_node(device);
        *rows_uncached = ep::rows_uncached() ? 1 : 0;
        *lane_queues   = ep::lane_queues();
        std::snprintf(arch, (size_t) arch_size, "%s", ep::arch());
    });
}

} // namespace

// The table zero_ep_api() returns; src/bind.py declares the same struct, field by field.
struct ZeroEpApi {
    int32_t version;
    decltype(&create)                create;
    decltype(&destroy)               destroy;
    decltype(&add_routing_buffers)   add_routing_buffers;
    decltype(&add_staging_buffers)   add_staging_buffers;
    decltype(&reset_staging_buffers) reset_staging_buffers;
    decltype(&num_buffers)           num_buffers;
    decltype(&dispatch)              dispatch;
    decltype(&replay)                replay;
    decltype(&wait)                  wait;
    decltype(&received_rows)         received_rows;
    decltype(&permuted_probs)        permuted_probs;
    decltype(&combine_post)          combine_post;
    decltype(&combine_final)         combine_final;
    decltype(&release)               release;
    decltype(&overflow_flag)         overflow_flag;
    decltype(&sizes)                 sizes;
    decltype(&device_info)           device_info;
};

extern "C" __attribute__((visibility("default"))) const ZeroEpApi *zero_ep_api() {
    static const ZeroEpApi api{1,
                               &create,
                               &destroy,
                               &add_routing_buffers,
                               &add_staging_buffers,
                               &reset_staging_buffers,
                               &num_buffers,
                               &dispatch,
                               &replay,
                               &wait,
                               &received_rows,
                               &permuted_probs,
                               &combine_post,
                               &combine_final,
                               &release,
                               &overflow_flag,
                               &sizes,
                               &device_info};
    return &api;
}
