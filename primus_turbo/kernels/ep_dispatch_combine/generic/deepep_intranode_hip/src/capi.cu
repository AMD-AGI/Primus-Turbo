/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2025 DeepSeek. All rights reserved.
 *
 * Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The C side of the DeepEP intranode (V1, channel rings) Cell: its state, an explicit context the
// caller creates and destroys, and the launches of intranode.cu / runtime.cu on it. The state and
// the host steps are those of Buffer in csrc/pytorch/deep_ep/deep_ep.cpp of the upstream revision
// (its NVL part): an uncached device buffer shared with the peers by HIP IPC, followed by the
// barrier signals and the pointer tables the kernels read, and the host-mapped counters through
// which notify_dispatch reports what a rank receives. src/bind.py reads the function table that
// deepep_intranode_hip_api() returns; src/runtime.py runs the host flow in Python.
//
// Every function returns 0, or with a message in `error`: 1 for an invalid argument, 2 for a call
// outside the contract, 3 for a failure at run time (a HIP error or a failed check of the kernels'
// launchers), 4 for the receive counters not arriving in time.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>

#include "api.h"
#include "configs.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

namespace intranode = primus_turbo::deep_ep::intranode;

constexpr int32_t API_VERSION = 3;

enum Status : int32_t {
    OK              = 0,
    BAD_ARGUMENT    = 1,
    OUT_OF_CONTRACT = 2,
    RUNTIME         = 3,
    TIMEOUT         = 4
};

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0)
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    return status;
}

#define CELL_HIP(expr)                                                                             \
    do {                                                                                           \
        const hipError_t cell_status_ = (expr);                                                    \
        if (cell_status_ != hipSuccess)                                                            \
            return fail(RUNTIME, error, error_size, hipGetErrorString(cell_status_));              \
    } while (false)

// Buffer's NVL state (deep_ep.hpp of the upstream revision), without the RDMA / low-latency parts
struct Context {
    int     device_id     = -1;
    int64_t num_nvl_bytes = 0;
    int     rank = -1, num_ranks = 0;
    bool    opened = false;

    void             *buffer_ptrs[NUM_MAX_NVL_PEERS]         = {};
    int              *barrier_signal_ptrs[NUM_MAX_NVL_PEERS] = {};
    void            **buffer_ptrs_gpu                        = nullptr;
    int             **barrier_signal_ptrs_gpu                = nullptr;
    hipIpcMemHandle_t ipc_handles[NUM_MAX_NVL_PEERS]         = {};

    volatile int *moe_recv_counter               = nullptr;
    int          *moe_recv_counter_mapped        = nullptr;
    volatile int *moe_recv_expert_counter        = nullptr;
    int          *moe_recv_expert_counter_mapped = nullptr;

    // Buffer::maybe_fork_stream / maybe_join_stream: the launch stream waits for the caller's stream
    // before the first launch of a call, the caller's for the launch stream after the last one
    hipEvent_t fork_event = nullptr, join_event = nullptr;
};

bool opened(const Context *ctx) {
    return ctx != nullptr && ctx->opened;
}

// With `wait`, `to` waits for the work enqueued on `from` so far (stream handles; null is the null
// stream).
hipError_t stream_wait(hipEvent_t event, void *from, void *to, int32_t wait) {
    if (!wait || from == to)
        return hipSuccess;
    hipError_t status = hipEventRecord(event, static_cast<hipStream_t>(from));
    return status == hipSuccess ? hipStreamWaitEvent(static_cast<hipStream_t>(to), event, 0) : status;
}

// ---- state ----------------------------------------------------------------------------------

// Buffer::Buffer, NVL part: allocates the shared buffer and the counters on the current device.
// `ipc_handle` receives HIP_IPC_HANDLE_SIZE bytes for the peers.
int32_t create(int64_t num_nvl_bytes, void *stream, void **ctx_out, char *ipc_handle, char *error,
               int64_t error_size) {
    if (ctx_out == nullptr || ipc_handle == nullptr)
        return fail(BAD_ARGUMENT, error, error_size, "null output");
    if (num_nvl_bytes <= 0 || num_nvl_bytes % NUM_BUFFER_ALIGNMENT_BYTES != 0 ||
        num_nvl_bytes > std::numeric_limits<int>::max())
        return fail(OUT_OF_CONTRACT, error, error_size,
                    "num_nvl_bytes is positive, a multiple of 128 and below 2^31");
    auto *ctx          = new Context();
    ctx->num_nvl_bytes = num_nvl_bytes;
    const int64_t barrier_signal_bytes     = NUM_MAX_NVL_PEERS * sizeof(int);
    const int64_t buffer_ptr_bytes         = NUM_MAX_NVL_PEERS * sizeof(void *);
    const int64_t barrier_signal_ptr_bytes = NUM_MAX_NVL_PEERS * sizeof(int *);
    hipError_t    status                   = hipGetDevice(&ctx->device_id);
    if (status == hipSuccess)
        status = hipExtMallocWithFlags(&ctx->buffer_ptrs[0],
                                       num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes +
                                           barrier_signal_ptr_bytes,
                                       hipDeviceMallocUncached);
    if (status != hipSuccess) {
        delete ctx;
        return fail(RUNTIME, error, error_size, hipGetErrorString(status));
    }
    // until open() knows the rank, the local buffer is kept in slot 0
    auto *base                   = static_cast<uint8_t *>(ctx->buffer_ptrs[0]);
    ctx->buffer_ptrs_gpu         = reinterpret_cast<void **>(base + num_nvl_bytes + barrier_signal_bytes);
    ctx->barrier_signal_ptrs_gpu = reinterpret_cast<int **>(
        base + num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes);
    hipIpcMemHandle_t handle;
    status = hipIpcGetMemHandle(&handle, ctx->buffer_ptrs[0]);
    if (status == hipSuccess)
        status = hipMemsetAsync(base + num_nvl_bytes, 0, barrier_signal_bytes,
                                static_cast<hipStream_t>(stream));
    if (status == hipSuccess)
        status = hipHostMalloc(const_cast<int **>(&ctx->moe_recv_counter), sizeof(int64_t),
                               hipHostAllocMapped);
    if (status == hipSuccess)
        status = hipHostGetDevicePointer(reinterpret_cast<void **>(&ctx->moe_recv_counter_mapped),
                                         const_cast<int *>(ctx->moe_recv_counter), 0);
    if (status == hipSuccess)
        status = hipHostMalloc(const_cast<int **>(&ctx->moe_recv_expert_counter),
                               sizeof(int) * NUM_MAX_LOCAL_EXPERTS, hipHostAllocMapped);
    if (status == hipSuccess)
        status = hipHostGetDevicePointer(
            reinterpret_cast<void **>(&ctx->moe_recv_expert_counter_mapped),
            const_cast<int *>(ctx->moe_recv_expert_counter), 0);
    if (status == hipSuccess)
        status = hipEventCreateWithFlags(&ctx->fork_event, hipEventDisableTiming);
    if (status == hipSuccess)
        status = hipEventCreateWithFlags(&ctx->join_event, hipEventDisableTiming);
    if (status != hipSuccess) {
        const char *what = hipGetErrorString(status);
        if (ctx->moe_recv_counter != nullptr)
            (void) hipHostFree(const_cast<int *>(ctx->moe_recv_counter));
        if (ctx->moe_recv_expert_counter != nullptr)
            (void) hipHostFree(const_cast<int *>(ctx->moe_recv_expert_counter));
        if (ctx->fork_event != nullptr)
            (void) hipEventDestroy(ctx->fork_event);
        (void) hipFree(ctx->buffer_ptrs[0]);
        delete ctx;
        return fail(RUNTIME, error, error_size, what);
    }
    *ctx->moe_recv_counter = -1;
    for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++i)
        ctx->moe_recv_expert_counter[i] = -1;
    ctx->ipc_handles[0] = handle;
    std::memcpy(ipc_handle, handle.reserved, HIP_IPC_HANDLE_SIZE);
    *ctx_out = ctx;
    return OK;
}

// Buffer::sync, NVL part: `handles` holds the num_ranks IPC handles gathered from every rank, in
// rank order. Collective in effect: every rank opens the others' buffers.
int32_t open_peers(void *ctx_, int32_t rank, int32_t num_ranks, const char *handles, char *error,
             int64_t error_size) {
    auto *ctx = static_cast<Context *>(ctx_);
    if (ctx == nullptr || handles == nullptr || ctx->opened)
        return fail(BAD_ARGUMENT, error, error_size, "a created context that is not open yet");
    if (!(num_ranks == 2 || num_ranks == 4 || num_ranks == 8) || rank < 0 || rank >= num_ranks)
        return fail(OUT_OF_CONTRACT, error, error_size, "2, 4 or 8 ranks, 0 <= rank < num_ranks");
    if (std::memcmp(ctx->ipc_handles[0].reserved, handles + rank * HIP_IPC_HANDLE_SIZE,
                    HIP_IPC_HANDLE_SIZE) != 0)
        return fail(BAD_ARGUMENT, error, error_size, "the handle of this rank is not its own");
    int current = -1;
    CELL_HIP(hipGetDevice(&current));
    if (current != ctx->device_id)
        return fail(BAD_ARGUMENT, error, error_size, "open on the device of create");
    // the local buffer moves from slot 0 to slot `rank`
    void             *local        = ctx->buffer_ptrs[0];
    hipIpcMemHandle_t local_handle = ctx->ipc_handles[0];
    ctx->buffer_ptrs[0]            = nullptr;
    ctx->buffer_ptrs[rank]         = local;
    ctx->ipc_handles[rank]         = local_handle;
    ctx->rank = rank, ctx->num_ranks = num_ranks;
    for (int i = 0; i < num_ranks; ++i) {
        if (i != rank) {
            std::memcpy(ctx->ipc_handles[i].reserved, handles + i * HIP_IPC_HANDLE_SIZE,
                        HIP_IPC_HANDLE_SIZE);
            const hipError_t status = hipIpcOpenMemHandle(&ctx->buffer_ptrs[i], ctx->ipc_handles[i],
                                                          hipIpcMemLazyEnablePeerAccess);
            if (status != hipSuccess) {
                for (int j = 0; j < i; ++j)
                    if (j != rank)
                        (void) hipIpcCloseMemHandle(ctx->buffer_ptrs[j]);
                for (int j = 0; j < NUM_MAX_NVL_PEERS; ++j)
                    ctx->buffer_ptrs[j] = nullptr;
                ctx->buffer_ptrs[0] = local, ctx->ipc_handles[0] = local_handle;
                return fail(RUNTIME, error, error_size, hipGetErrorString(status));
            }
        }
        ctx->barrier_signal_ptrs[i] = reinterpret_cast<int *>(
            static_cast<uint8_t *>(ctx->buffer_ptrs[i]) + ctx->num_nvl_bytes);
    }
    CELL_HIP(hipMemcpy(ctx->buffer_ptrs_gpu, ctx->buffer_ptrs, sizeof(void *) * NUM_MAX_NVL_PEERS,
                       hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(ctx->barrier_signal_ptrs_gpu, ctx->barrier_signal_ptrs,
                       sizeof(int *) * NUM_MAX_NVL_PEERS, hipMemcpyHostToDevice));
    CELL_HIP(hipDeviceSynchronize());
    ctx->opened = true;
    return OK;
}

// Buffer::destroy, NVL part: a barrier with the peers on `stream`, then the peers' buffers are
// closed and this rank's memory is freed. Collective. A context that was never opened is freed
// without the barrier.
int32_t destroy(void *ctx_, void *stream, char *error, int64_t error_size) {
    auto *ctx = static_cast<Context *>(ctx_);
    if (ctx == nullptr)
        return fail(BAD_ARGUMENT, error, error_size, "null context");
    CELL_HIP(hipDeviceSynchronize());
    int local = 0;
    if (ctx->opened) {
        try {
            intranode::barrier(ctx->barrier_signal_ptrs_gpu, ctx->rank, ctx->num_ranks,
                               static_cast<hipStream_t>(stream));
        } catch (const std::exception &ex) {
            return fail(RUNTIME, error, error_size, ex.what());
        }
        CELL_HIP(hipDeviceSynchronize());
        for (int i = 0; i < ctx->num_ranks; ++i)
            if (i != ctx->rank)
                CELL_HIP(hipIpcCloseMemHandle(ctx->buffer_ptrs[i]));
        local = ctx->rank;
    }
    CELL_HIP(hipFree(ctx->buffer_ptrs[local]));
    CELL_HIP(hipHostFree(const_cast<int *>(ctx->moe_recv_counter)));
    CELL_HIP(hipHostFree(const_cast<int *>(ctx->moe_recv_expert_counter)));
    CELL_HIP(hipEventDestroy(ctx->fork_event));
    CELL_HIP(hipEventDestroy(ctx->join_event));
    delete ctx;
    return OK;
}

// ---- dispatch -------------------------------------------------------------------------------

// Buffer::intranode_dispatch: the CPU waits for the counts notify_dispatch writes to the mapped
// counters (PRIMUS_TURBO_DEEPEP_CPU_TIMEOUT seconds at most, 300 by default).
int32_t wait_recv_counts(Context *ctx, int num_local_experts, int32_t *num_recv_tokens,
                         int32_t *num_recv_tokens_per_expert, char *error, int64_t error_size) {
    const auto start_time = std::chrono::high_resolution_clock::now();
    int        received   = -1;
    while (true) {
        received   = static_cast<int>(*ctx->moe_recv_counter);
        bool ready = received >= 0;
        for (int i = 0; i < num_local_experts and ready; ++i)
            ready &= ctx->moe_recv_expert_counter[i] >= 0;
        if (ready)
            break;
        if (std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::high_resolution_clock::now() - start_time)
                .count() > get_num_cpu_timeout_secs())
            return fail(TIMEOUT, error, error_size, "DeepEP error: CPU recv timeout");
    }
    *num_recv_tokens = received;
    for (int i = 0; i < num_local_experts; ++i)
        num_recv_tokens_per_expert[i] = ctx->moe_recv_expert_counter[i];
    return OK;
}

// Buffer::intranode_dispatch, non-cached: resets the mapped counters and launches notify_dispatch;
// with `wait`, then waits for the receive counts (num_recv_tokens and num_local_experts counts).
int32_t notify_dispatch(void *ctx_, const int *num_tokens_per_rank, const int *num_tokens_per_expert,
                        int32_t num_experts, int32_t num_tokens, const bool *is_token_in_rank,
                        int *channel_prefix_matrix, int *rank_prefix_matrix, int32_t num_memset_int,
                        int32_t expert_alignment, int32_t num_channels, void *stream,
                        void *fork_from, int32_t fork, int32_t wait, int32_t *num_recv_tokens,
                        int32_t *num_recv_tokens_per_expert, char *error, int64_t error_size) {
    auto *ctx = static_cast<Context *>(ctx_);
    if (!opened(ctx))
        return fail(BAD_ARGUMENT, error, error_size, "an open context");
    const int num_local_experts = num_experts / ctx->num_ranks;
    if (num_experts <= 0 || num_experts % ctx->num_ranks != 0 ||
        num_local_experts > NUM_MAX_LOCAL_EXPERTS)
        return fail(OUT_OF_CONTRACT, error, error_size, "num_experts per rank");
    if (wait && (num_recv_tokens == nullptr || num_recv_tokens_per_expert == nullptr))
        return fail(BAD_ARGUMENT, error, error_size, "the outputs of the wait");
    *ctx->moe_recv_counter = -1;
    for (int i = 0; i < num_local_experts; ++i)
        ctx->moe_recv_expert_counter[i] = -1;
    CELL_HIP(stream_wait(ctx->fork_event, fork_from, stream, fork));
    try {
        intranode::notify_dispatch(num_tokens_per_rank, ctx->moe_recv_counter_mapped,
                                   ctx->num_ranks, num_tokens_per_expert,
                                   ctx->moe_recv_expert_counter_mapped, num_experts, num_tokens,
                                   is_token_in_rank, channel_prefix_matrix, rank_prefix_matrix,
                                   num_memset_int, expert_alignment, ctx->buffer_ptrs_gpu,
                                   ctx->barrier_signal_ptrs_gpu, ctx->rank,
                                   static_cast<hipStream_t>(stream), num_channels);
    } catch (const std::exception &ex) {
        return fail(RUNTIME, error, error_size, ex.what());
    }
    CELL_HIP(hipGetLastError());
    if (!wait)
        return OK;
    return wait_recv_counts(ctx, num_local_experts, num_recv_tokens, num_recv_tokens_per_expert,
                            error, error_size);
}

// Buffer::intranode_dispatch: with `cached_rank_prefix_matrix` (a cached dispatch), first
// cached_notify_dispatch, which copies the rank prefix matrix and clears the queues; then the
// dispatch kernel.
int32_t dispatch(void *ctx_, const int *cached_rank_prefix_matrix, int32_t num_memset_int,
                 void *recv_x, float *recv_x_scales, int *recv_src_idx, void *recv_topk_idx,
                 float *recv_topk_weights, int *recv_channel_offset, int *send_head, const void *x,
                 const float *x_scales, const void *topk_idx, int32_t topk_idx_bytes,
                 const float *topk_weights, const bool *is_token_in_rank,
                 const int *channel_prefix_matrix, int32_t num_tokens, int32_t num_worst_tokens,
                 int32_t hidden_int4, int32_t num_topk, int32_t num_experts, int32_t num_scales,
                 int32_t scale_token_stride, int32_t scale_hidden_stride, int32_t num_sms,
                 int32_t num_max_send_tokens, int32_t num_recv_buffer_tokens, void *stream,
                 void *fork_from, int32_t fork, void *join_to, int32_t join, char *error,
                 int64_t error_size) {
    auto *ctx = static_cast<Context *>(ctx_);
    if (!opened(ctx))
        return fail(BAD_ARGUMENT, error, error_size, "an open context");
    if (topk_idx_bytes != 4 && topk_idx_bytes != 8)
        return fail(BAD_ARGUMENT, error, error_size, "topk_idx is int32 or int64");
    const auto s = static_cast<hipStream_t>(stream);
    CELL_HIP(stream_wait(ctx->fork_event, fork_from, stream, fork));
    try {
        if (cached_rank_prefix_matrix != nullptr)
            intranode::cached_notify_dispatch(cached_rank_prefix_matrix, num_memset_int,
                                              ctx->buffer_ptrs_gpu, ctx->barrier_signal_ptrs_gpu,
                                              ctx->rank, ctx->num_ranks, s);
        if (topk_idx_bytes == 8)
            intranode::dispatch<int64_t>(
                recv_x, recv_x_scales, recv_src_idx, static_cast<int64_t *>(recv_topk_idx),
                recv_topk_weights, recv_channel_offset, send_head, x, x_scales,
                static_cast<const int64_t *>(topk_idx), topk_weights, is_token_in_rank,
                channel_prefix_matrix, num_tokens, num_worst_tokens, hidden_int4, num_topk,
                num_experts, num_scales, scale_token_stride, scale_hidden_stride,
                ctx->buffer_ptrs_gpu, ctx->rank, ctx->num_ranks, s, num_sms, num_max_send_tokens,
                num_recv_buffer_tokens);
        else
            intranode::dispatch<int32_t>(
                recv_x, recv_x_scales, recv_src_idx, static_cast<int32_t *>(recv_topk_idx),
                recv_topk_weights, recv_channel_offset, send_head, x, x_scales,
                static_cast<const int32_t *>(topk_idx), topk_weights, is_token_in_rank,
                channel_prefix_matrix, num_tokens, num_worst_tokens, hidden_int4, num_topk,
                num_experts, num_scales, scale_token_stride, scale_hidden_stride,
                ctx->buffer_ptrs_gpu, ctx->rank, ctx->num_ranks, s, num_sms, num_max_send_tokens,
                num_recv_buffer_tokens);
    } catch (const std::exception &ex) {
        return fail(RUNTIME, error, error_size, ex.what());
    }
    CELL_HIP(hipGetLastError());
    CELL_HIP(stream_wait(ctx->join_event, stream, join_to, join));
    return OK;
}

// ---- combine --------------------------------------------------------------------------------

// Buffer::intranode_combine: cached_notify_combine (a barrier, the queue heads and tails cleared,
// send_head patched for the tokens a rank skipped), then the combine kernel. `dtype`: 0 bf16, 1
// fp32 (HIP_R_16BF, HIP_R_32F of the launcher).
int32_t combine(void *ctx_, int32_t dtype, void *recv_x, float *recv_topk_weights, const void *x,
                const float *topk_weights, const void *bias_0, const void *bias_1,
                const int *src_idx, const int *rank_prefix_matrix,
                const int *channel_prefix_matrix, int *send_head, int32_t num_tokens,
                int32_t num_recv_tokens, int32_t hidden, int32_t num_topk, int32_t num_sms,
                int32_t num_max_send_tokens, int32_t num_recv_buffer_tokens, void *stream,
                void *fork_from, int32_t fork, void *join_to, int32_t join, char *error,
                int64_t error_size) {
    auto *ctx = static_cast<Context *>(ctx_);
    if (!opened(ctx))
        return fail(BAD_ARGUMENT, error, error_size, "an open context");
    if (dtype != 0 && dtype != 1)
        return fail(BAD_ARGUMENT, error, error_size, "dtype is 0 (bf16) or 1 (fp32)");
    if (num_sms < 2 || num_sms % 2 != 0)
        return fail(OUT_OF_CONTRACT, error, error_size, "num_sms is even and positive");
    const int  num_channels = num_sms / 2;
    const auto s            = static_cast<hipStream_t>(stream);
    CELL_HIP(stream_wait(ctx->fork_event, fork_from, stream, fork));
    try {
        intranode::cached_notify_combine(ctx->buffer_ptrs_gpu, send_head, num_channels,
                                         num_recv_tokens, num_channels * ctx->num_ranks * 2,
                                         ctx->barrier_signal_ptrs_gpu, ctx->rank, ctx->num_ranks,
                                         s);
        intranode::combine(dtype == 0 ? HIP_R_16BF : HIP_R_32F, recv_x, recv_topk_weights, x,
                           topk_weights, bias_0, bias_1, src_idx, rank_prefix_matrix,
                           channel_prefix_matrix, send_head, num_tokens, num_recv_tokens, hidden,
                           num_topk, ctx->buffer_ptrs_gpu, ctx->rank, ctx->num_ranks, s, num_sms,
                           num_max_send_tokens, num_recv_buffer_tokens);
    } catch (const std::exception &ex) {
        return fail(RUNTIME, error, error_size, ex.what());
    }
    CELL_HIP(hipGetLastError());
    CELL_HIP(stream_wait(ctx->join_event, stream, join_to, join));
    return OK;
}

// What src/bind.py reads: the version, the IPC handle size, then the functions above in order.
struct Api {
    int32_t version;
    int32_t ipc_handle_size;
    void   *create, *open, *destroy, *notify_dispatch, *dispatch, *combine;
};

const Api API = {API_VERSION,
                 HIP_IPC_HANDLE_SIZE,
                 reinterpret_cast<void *>(&create),
                 reinterpret_cast<void *>(&open_peers),
                 reinterpret_cast<void *>(&destroy),
                 reinterpret_cast<void *>(&notify_dispatch),
                 reinterpret_cast<void *>(&dispatch),
                 reinterpret_cast<void *>(&combine)};

} // namespace

// The entry of the Cell: its function table.
CELL_EXPORT const void *deepep_intranode_hip_api() {
    return &API;
}
