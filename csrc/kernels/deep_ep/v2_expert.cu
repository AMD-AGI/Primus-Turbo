/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#if defined(PRIMUS_TURBO_V2_SDMA_QUEUES) && defined(PRIMUS_TURBO_GFX950) &&                        \
    !defined(PRIMUS_TURBO_GFX1250)
#include "kernels/zero/common/arch/target.h"
#ifndef PRIMUS_TURBO_ZERO_SKIP_PASS
#include "primus_turbo/deep_ep/v2_expert.h"
#include <chrono>
#include <hip/hip_runtime.h>
#include <memory>
#include <stdexcept>
#include <thread>

#define PRIMUS_TURBO_DEEP_EP_V2_LAYOUT
#include "kernels/zero/ep/combine.cuh"
#include "kernels/zero/ep/wait.cuh"
#undef PRIMUS_TURBO_DEEP_EP_V2_LAYOUT

namespace primus_turbo::deep_ep::expert {
using namespace primus_turbo::zero_ep;
struct Layout::State {
    uint64_t    validation = 0;
    Args        a{};
    int         cus, rows, tokens;
    ReleaseArgs release{};
    ~State() {
        if (a.rows_host)
            (void) hipHostFree(a.rows_host);
    }
};

namespace {
using Pipeline = Layout::State;
void check_hip(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

std::unique_ptr<Pipeline> v2_init(int rank, int n, int e, int t, int k, int row,
                                  const std::vector<uint64_t> &heap, uint64_t dispatch,
                                  uint64_t combine, const std::vector<uint64_t> &control,
                                  uint64_t queues, uint64_t scratch, uint64_t partial) {
    if ((n != 2 && n != 4 && n != 8) || rank < 0 || rank >= n || e % n || e <= 0 ||
        e > kMaxExperts || t <= 0 || t > 16384 || k != 8 || row % 128 || row <= 0 || row > 32768 ||
        !queues || (int) heap.size() != n || (int) control.size() != n)
        throw std::invalid_argument("Invalid V2 expert layout");
    auto  p = std::make_unique<Pipeline>();
    Args &a = p->a;
    int   dev;
    check_hip(hipGetDevice(&dev));
    check_hip(hipDeviceGetAttribute(&p->cus, hipDeviceAttributeMultiprocessorCount, dev));
    a.me      = rank;
    a.NR      = n;
    a.E       = e;
    a.El      = e / n;
    a.Tmax    = t;
    a.K       = k;
    a.row     = row;
    a.Q       = n - 1;
    a.Qg      = 1;
    a.dq      = (DeviceQueue *) queues;
    a.L       = RoutingLayout(n, e, t, k);
    a.cap     = (int64_t) n * t * k; // expanded output allocated at its exact size, not in V2 slots
    auto ll   = LocalLayout(n, e, t);
    a.idx     = (uint32_t *) (scratch + ll.idx);
    a.cbase   = (uint32_t *) (scratch + ll.cbase);
    a.ccnt    = (uint32_t *) (scratch + ll.ccnt);
    a.ctok    = (uint32_t *) (scratch + ll.ctok);
    a.ready   = (uint64_t *) (scratch + ll.ready);
    a.rovf    = (uint32_t *) (scratch + ll.rovf);
    auto rest = scratch + ll.bytes;
    a.listed  = (uint64_t *) rest;
    a.stored  = a.listed + 1;
    a.overflow = (int *) (rest + 16);
    a.fdone    = (uint32_t *) (rest + 32);
    a.cnt      = (uint32_t *) (rest + 256);
    a.hits     = a.cnt + 2 * e + 2;
    a.part     = partial;
    check_hip(hipHostMalloc((void **) &a.rows_host, (2 + a.El) * 8, hipHostMallocCoherent));
    memset(a.rows_host, 0, (2 + a.El) * 8);
    auto &rel = p->release;
    rel.n     = 2;
    rel.NR    = n;
    for (int i = 0; i < n; i++) {
        a.ctrl_peer[i]  = control[i];
        a.ssig_peer[i]  = control[i] + a.L.bytes;
        a.cctrl_peer[i] = a.ssig_peer[i] + kStagingSignal;
        a.stage_peer[i] = heap[i] + dispatch;
        a.crecv_peer[i] = heap[i] + combine;
        rel.word[0][i]  = a.ctrl_peer[i] + a.L.rcons + rank * kWordStride;
        rel.word[1][i]  = a.ssig_peer[i] + kStagingCons + rank * kWordStride;
    }
    a.crecv = a.crecv_peer[rank];
    return p;
}
// A single block checks this rank's entire top-8 input before any scratch or
// queue is touched. Each source writes its own word on each peer. A rank cannot
// start vote v+2 without seeing every rank's v+1, so two banks suffice even for
// repeated invalid calls. A rejected vote consumes no data or release epoch.
__global__ void validate_routes(Args a, uint64_t vote, const int64_t *idx, int tokens) {
    bool bad = tokens < 0 || tokens > a.Tmax;
    if (!bad) {
        for (int t = threadIdx.x; t < tokens; t += blockDim.x) {
            int64_t ids[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int64_t e = idx[t * 8 + k];
                bad |= e < -1 || e >= a.E;
#pragma unroll
                for (int j = 0; j < k; ++j)
                    bad |= e >= 0 && e == ids[j];
                ids[k] = e;
            }
        }
    }
    int       invalid = __syncthreads_or(bad);
    const int peer    = threadIdx.x;
    bool      reject  = false;
    if (peer < a.NR) {
        const uint64_t offset = kCombineCtrl + (vote & 1) * a.NR * kWordStride;
        store_sys((uint64_t *) (a.cctrl_peer[peer] + offset + a.me * kWordStride),
                  (vote << 32) | (uint32_t) invalid);
        const auto *word = (const uint64_t *) (a.cctrl_peer[a.me] + offset + peer * kWordStride);
        reject           = (uint32_t) load_tagged(word, vote) != 0;
    }
    invalid = __syncthreads_or(reject);
    if (threadIdx.x == 0)
        store_sys(a.rows_host + 1 + a.El, (vote << 32) | (uint32_t) invalid);
}

uint32_t wait_host(const uint64_t *word, uint64_t epoch) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const uint64_t value = __atomic_load_n(word, __ATOMIC_ACQUIRE);
        if ((value >> 32) == epoch)
            return (uint32_t) value;
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(60))
            throw std::runtime_error("V2 expert layout timed out waiting for its peers");
        std::this_thread::yield();
    }
}

int v2_post(Pipeline *p, hipStream_t stream, uint64_t x, uint64_t idx, uint64_t prob, int tokens,
            uint64_t *counts) {
    auto &a = p->a;
    if (a.epoch >= 0x7ffffffe || p->validation >= 0xfffffffe || a.cseq != a.epoch)
        return -2;
    ++p->validation;
    validate_routes<<<1, kThreads, 0, stream>>>(a, p->validation, (const int64_t *) idx, tokens);
    check_hip(hipGetLastError());
    if (wait_host(a.rows_host + 1 + a.El, p->validation))
        return -8;
    ++a.epoch;
    a.rtag = a.rgen = a.sgen = a.epoch;
    a.replay                 = 0;
    a.src                    = x;
    a.T = p->tokens = tokens;
    a.topk          = (const int64_t *) idx;
    a.probs         = (const float *) prob;
    int nb          = std::max(1, (tokens + kThreads - 1) / kThreads);
    a.routed += nb;
    dispatch_kernel<<<std::max(nb, a.Q), kThreads, 0, stream>>>(a, nb);
    check_hip(hipGetLastError());
    p->rows = (int) wait_host(a.rows_host, a.epoch);
    if (p->rows < 0 || p->rows > a.cap)
        return -3;
    for (int e = 0; e < a.El; e++)
        counts[e] = a.rows_host[e + 1];
    return p->rows;
}
int v2_receive(Pipeline *p, hipStream_t stream, uint64_t out, uint64_t prob, int64_t *lens,
               int64_t *offs) {
    Args a = p->a;
    a.out  = out;
    int nl =
        std::max(1, std::min(local_copy_cus(p->cus), (a.T * a.K + kWaitWaves - 1) / kWaitWaves));
    local_copy_kernel<<<nl, kWaitThreads, 0, stream>>>(a);
    check_hip(hipGetLastError());
    int nx = std::min(wait_expand_cus(p->cus), ((a.NR - 1) * a.Tmax + kWaitWaves - 1) / kWaitWaves);
    wait_kernel<<<1 + nx, kWaitThreads, 0, stream>>>(a, a.sgen, lens, offs, nx);
    check_hip(hipGetLastError());
    if (a.replay)
        return 0;
    dim3 grid((a.Tmax * a.K + kThreads - 1) / kThreads, a.NR);
    permuted_probs_kernel<<<grid, kThreads, 0, stream>>>(a, (float *) prob);
    check_hip(hipGetLastError());
    return 0;
}
// The previous combine releases staging. The original route stays in use until
// all ranks release the second generation; no interleaved handles are allowed.
int v2_replay(Pipeline *p, hipStream_t stream, uint64_t dy, uint64_t out, int64_t *lens,
              int64_t *offs) {
    auto &a = p->a;
    if (a.epoch != a.cseq || !a.cseq || a.replay || a.epoch >= 0x7ffffffe)
        return -6;
    ++a.epoch;
    a.rgen = a.sgen = a.epoch;
    a.replay        = 1;
    a.src           = dy;
    replay_kernel<<<a.Q, kThreads, 0, stream>>>(a);
    check_hip(hipGetLastError());
    return v2_receive(p, stream, out, 0, lens, offs);
}
int v2_combine(Pipeline *p, hipStream_t stream, const uint4 *y, uint4 *out, const float *gpp,
               float *gp) {
    auto &a = p->a;
    if (a.cseq + 1 != a.epoch)
        return -5;
    if (p->tokens && (gp != nullptr) != bool(a.replay))
        return -7;
    a.gpp    = gpp;
    a.gprobs = gp;
    a.cseq   = a.epoch;
    int nb   = a.Q * (1 + reduce_chunks(a.NR, a.Q, a.Tmax)) + (a.Tmax + kRedTok - 1) / kRedTok;
    combine_kernel<<<nb, kThreads, 0, stream>>>(a, y);
    check_hip(hipGetLastError());
    int nf = std::max(1, std::min(final_cus(p->cus), (p->tokens + kFinalTok - 1) / kFinalTok));
    if (a.NR == 8)
        combine_final_kernel<8><<<nf, kFinalThreads, 0, stream>>>(a, out, p->tokens);
    else if (a.NR == 4)
        combine_final_kernel<4><<<nf, kFinalThreads, 0, stream>>>(a, out, p->tokens);
    else
        combine_final_kernel<2><<<nf, kFinalThreads, 0, stream>>>(a, out, p->tokens);
    check_hip(hipGetLastError());
    p->release.value[0] = p->release.value[1] = a.epoch;
    release_kernel<<<1, kMaxRelease * kMaxRanks, 0, stream>>>(p->release);
    check_hip(hipGetLastError());
    return 0;
}
} // namespace

uint64_t v2_ctrl_bytes(int n, int e, int t, int k) {
    return RoutingLayout(n, e, t, k).bytes + kStagingSignal + kCombineCtrl + 2 * n * kWordStride;
}
uint64_t v2_local_bytes(int n, int e, int t, int k) {
    return LocalLayout(n, e, t).bytes + 4096 + 4ull * n * t + 8ull * e;
}

Layout::Layout(int rank, int n, int e, int t, int k, int row, const std::vector<U> &heap,
               U dispatch, U combine, const std::vector<U> &control, U queues, U scratch,
               U partial) {
    state =
        v2_init(rank, n, e, t, k, row, heap, dispatch, combine, control, queues, scratch, partial);
}
int Layout::post(U stream, U x, U idx, U weights, int tokens, U counts) {
    return v2_post(state.get(), (hipStream_t) stream, x, idx, weights, tokens, (U *) counts);
}
int Layout::receive(U stream, U out, U weights, U lens, U offs) {
    return v2_receive(state.get(), (hipStream_t) stream, out, weights, (int64_t *) lens,
                      (int64_t *) offs);
}
int Layout::replay(U stream, U dy, U out, U lens, U offs) {
    return v2_replay(state.get(), (hipStream_t) stream, dy, out, (int64_t *) lens,
                     (int64_t *) offs);
}
int Layout::combine(U stream, U y, U out, U gpp, U gp) {
    return v2_combine(state.get(), (hipStream_t) stream, (const uint4 *) y, (uint4 *) out,
                      (const float *) gpp, (float *) gp);
}
} // namespace primus_turbo::deep_ep::expert
#endif
#endif
