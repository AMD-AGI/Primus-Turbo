/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Minimal check of the SDMA packets and kernel-driven user queues of zero/csrc/runtime/sdma on one
// link, with no torch: a kernel on GPU `src` writes COPY_LINEAR packets (one per row) into queues
// on the engine KFD recommends for the src -> dst link, then per queue a FENCE and an ATOMIC add64
// into words on GPU dst and a FENCE into a word of its own, advances the write pointer and rings
// the doorbell, and spins on its own word. The host then checks every row and word. A second kernel
// checks POLL_REGMEM: the engine holds a FENCE until the kernel stores the polled value.
//
// Build in the container from the repository root (gfx950; gfx1250 with -DPRIMUS_TURBO_GFX1250
// --offload-arch=gfx1250), HSAKMT = the ROCm lib directory holding libhsakmt.a:
//   hipcc -O2 -std=c++20 --offload-arch=gfx950 -DPRIMUS_TURBO_GFX950 -Izero/csrc \
//       zero/tests/runtime/sdma_smoke.cu -L$HSAKMT -l:libhsakmt.a -L$HSAKMT/rocm_sysdeps/lib \
//       -Wl,-rpath,$HSAKMT/rocm_sysdeps/lib -ldrm -ldrm_amdgpu -lnuma -o /tmp/sdma_smoke
//   HSA_ENABLE_SDMA=0 /tmp/sdma_smoke <src gpu> <dst gpu> [rows] [row bytes] [queues] [engine]
//   HSA_ENABLE_SDMA=0 /tmp/sdma_smoke a2a [gpus] [rows per link] [row bytes]   (all-to-all time)
//   HSA_ENABLE_SDMA=0 /tmp/sdma_smoke order <src> <dst> <rows> <row bytes> <atomic 0/1> <iters>
//   [pre]
//       pre 1: read the rows before the engine writes them, then system-scope loads after the
//       signal; pre 2: the same with plain loads after the signal; pre 3 / 4: as 1 / 2 with the
//       rows in ordinary (cached) device memory (are the rows there when the receiver sees the
//       signal after them?)
//   HSA_ENABLE_SDMA=0 /tmp/sdma_smoke alternate <dst> <src0> <src1> <rows> <row bytes> <iters>
//       (two engines writing alternate rows that share cache lines: are bytes lost?)
//   HSA_ENABLE_SDMA=0 /tmp/sdma_smoke race <dst> <src0> <src1> <rows> <row bytes> <iters> <delay
//   us>
//       (are source 0's rows right after its FENCE while source 1 writes the rows between them?)
// rows = 0 skips the row copies (signals only); engine -1 (default) = the link's, or a comma
// list of engines for the queues.

#include "runtime/sdma/sdma_queue.cuh"
#include "runtime/sync/sys_sync.cuh"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace primus_turbo::sdma;

namespace {

constexpr int      kThreads = 256;
constexpr uint64_t kTimeout = 200000000ull; // 2 s of the 100 MHz wall clock

struct Times {
    unsigned long long start, posted, done;
    uint32_t           timed_out;
};

__device__ __forceinline__ void ring_doorbell(DeviceQueue &q, uint64_t end_dw) {
    const uint64_t w = end_dw * 4;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    store_sys(q.wptr, w);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    store_sys(q.doorbell, w);
    q.w = w;
}

// Block b: rows [rows b / nq, rows (b + 1) / nq) on queue b, packets per row (or per `chunk` bytes
// when chunk > 0), then FENCE remote_sig[b] = v, ATOMIC remote_ctr[b] += 1, FENCE local_sig[b] = v.
__global__ void __launch_bounds__(kThreads)
    post_rows(DeviceQueue *dq, int nq, uint64_t src, uint64_t dst, uint32_t rows, uint32_t row,
              uint32_t chunk, uint64_t remote_sig, uint64_t remote_ctr, uint32_t *local_sig,
              uint32_t v, Times *times) {
    const int      b    = blockIdx.x;
    DeviceQueue   &q    = dq[b];
    const uint64_t mask = q.ring_bytes / 4 - 1, start = q.w / 4;
    const uint64_t lo = (uint64_t) rows * b / nq, hi = (uint64_t) rows * (b + 1) / nq;
    const uint64_t bytes = (hi - lo) * row;
    const uint64_t n     = chunk ? (bytes + chunk - 1) / chunk : hi - lo; // copy packets
    if (threadIdx.x == 0)
        times[b].start = wall_clock64();
    for (uint64_t j = threadIdx.x; j < n; j += kThreads) {
        const uint64_t off = chunk ? j * chunk : j * row;
        const uint32_t len = chunk ? (uint32_t) min<uint64_t>(chunk, bytes - off) : row;
        put_copy_linear(q.ring, start + j * kCopyDwords, mask, src + lo * row + off,
                        dst + lo * row + off, len);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t at = start + n * kCopyDwords;
        put_fence(q.ring, at, mask, remote_sig + 4ull * b, v);
        at += kFenceDwords;
        put_atomic_add64(q.ring, at, mask, remote_ctr + 8ull * b, 1);
        at += kAtomicDwords;
        put_fence(q.ring, at, mask, (uint64_t) (local_sig + b), v);
        at += kFenceDwords;
        ring_doorbell(q, at);
        times[b].posted             = wall_clock64();
        const unsigned long long t0 = wall_clock64();
        uint32_t                 got;
        while ((got = load_sys(local_sig + b)) != v && wall_clock64() - t0 < kTimeout)
            __builtin_amdgcn_s_sleep(1);
        times[b].done      = wall_clock64();
        times[b].timed_out = got != v;
    }
}

// All-to-all: block b sends `rows` rows (one packet each) from src to dsts[b] on its queue, then a
// FENCE into its own word; thread 0 waits for it.
__global__ void __launch_bounds__(kThreads)
    post_a2a(DeviceQueue *dq, const uint64_t *dsts, uint64_t src, uint32_t rows, uint32_t row,
             uint32_t *local_sig, uint32_t v, Times *times) {
    const int      b    = blockIdx.x;
    DeviceQueue   &q    = dq[b];
    const uint64_t mask = q.ring_bytes / 4 - 1, start = q.w / 4, dst = dsts[b];
    if (threadIdx.x == 0)
        times[b].start = wall_clock64();
    for (uint64_t j = threadIdx.x; j < rows; j += kThreads)
        put_copy_linear(q.ring, start + j * kCopyDwords, mask, src + j * row, dst + j * row, row);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t at = start + (uint64_t) rows * kCopyDwords;
        put_fence(q.ring, at, mask, (uint64_t) (local_sig + b), v);
        ring_doorbell(q, at + kFenceDwords);
        const unsigned long long t0 = wall_clock64();
        uint32_t                 got;
        while ((got = load_sys(local_sig + b)) != v && wall_clock64() - t0 < kTimeout)
            __builtin_amdgcn_s_sleep(1);
        times[b].done      = wall_clock64();
        times[b].timed_out = got != v;
    }
}

// Ordering: block 0 copies `rows` rows from src to dst (another GPU) and then signals flag there
// with a FENCE (atomic = 0) or an ATOMIC add64 (atomic = 1).
__global__ void post_signal(DeviceQueue *dq, uint64_t src, uint64_t dst, uint32_t rows,
                            uint32_t row, uint64_t flag, uint32_t v, int atomic) {
    DeviceQueue   &q    = dq[0];
    const uint64_t mask = q.ring_bytes / 4 - 1, start = q.w / 4;
    for (uint64_t j = threadIdx.x; j < rows; j += blockDim.x)
        put_copy_linear(q.ring, start + j * kCopyDwords, mask, src + j * row, dst + j * row, row);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t at = start + (uint64_t) rows * kCopyDwords;
        if (atomic)
            put_atomic_add64(q.ring, at, mask, flag, 1);
        else
            put_fence(q.ring, at, mask, flag, v);
        ring_doorbell(q, at + (atomic ? kAtomicDwords : kFenceDwords));
    }
}
// On the receiving GPU: spin until the flag shows use v (FENCE: == v; ATOMIC: counter >= v), then
// check every dword of the rows (uncached) against the pattern fill() wrote with `seed`: the
// mismatches seen right after the flag.
__global__ void check_after_flag(const uint32_t *rows, uint64_t n, const uint64_t *flag, uint32_t v,
                                 int atomic, uint32_t seed, unsigned long long *bad, int preread) {
    __shared__ int go;
    // preread: read every row before the engine writes it (a cached copy would then be stale).
    if (preread) {
        uint32_t x = 0;
        for (uint64_t i = threadIdx.x; i < n; i += blockDim.x)
            x ^= rows[i]; // plain loads: they may leave the lines in the caches
        if (x == 0x12345678u)
            atomicAdd(bad, 1ull << 40);
    }
    if (threadIdx.x == 0) {
        const unsigned long long t0 = wall_clock64();
        uint64_t                 f;
        while (((f = load_sys(flag)), atomic ? f < v : (uint32_t) f != v) &&
               wall_clock64() - t0 < kTimeout)
            ;
        go = 1;
    }
    __syncthreads();
    unsigned long long b = 0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x)
        b += (preread == 2 || preread == 4
                  ? ((const uint32_t *) rows)[i]
                  : __hip_atomic_load(rows + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) !=
             ((uint32_t) (i * 2654435761ull) ^ seed);
    atomicAdd(bad, b);
}

// Queue 0: POLL_REGMEM until *word == v, then FENCE *flag = v. The kernel checks that the FENCE has
// not run for ~50 us, then stores v into word and waits for the FENCE. result: 1 = ok, 2 = the
// FENCE ran before the store, 3 = it did not run after it.
__global__ void poll_test(DeviceQueue *dq, uint32_t *word, uint32_t *flag, uint32_t v,
                          uint32_t *result) {
    if (threadIdx.x)
        return;
    DeviceQueue   &q    = dq[0];
    const uint64_t mask = q.ring_bytes / 4 - 1, start = q.w / 4;
    put_poll_regmem(q.ring, start, mask, (uint64_t) word, v, ~0u, kPollEqual, 10);
    put_fence(q.ring, start + kPollDwords, mask, (uint64_t) flag, v);
    ring_doorbell(q, start + kPollDwords + kFenceDwords);
    unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < 5000) // 50 us
        if (load_sys(flag) == v) {
            *result = 2;
            return;
        }
    store_sys(word, v);
    t0 = wall_clock64();
    while (load_sys(flag) != v)
        if (wall_clock64() - t0 > kTimeout) {
            *result = 3;
            return;
        }
    *result = 1;
}

__global__ void fill(uint32_t *p, uint64_t n, uint32_t seed) {
    for (uint64_t i = blockIdx.x * (uint64_t) blockDim.x + threadIdx.x; i < n;
         i += (uint64_t) gridDim.x * blockDim.x)
        p[i] = (uint32_t) (i * 2654435761ull) ^ seed;
}

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));      \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)

} // namespace

// Every GPU of `ngpu` sends `rows` rows to every other at once, on the engine of each link: the
// achievable all-to-all time of the SDMA path.
int a2a(int ngpu, uint32_t rows, uint32_t row) {
    const uint64_t bytes = (uint64_t) rows * row;
    printf("arch %s, all-to-all over %d GPUs, %u rows of %u bytes per link\n",
           primus_turbo::zero_arch::kArchName, ngpu, rows, row);
    std::vector<void *>  src(ngpu), recv(ngpu), sig(ngpu);
    std::vector<Times *> times(ngpu);
    for (int d = 0; d < ngpu; d++) {
        CHECK(hipSetDevice(d));
        for (int p = 0; p < ngpu; p++)
            if (p != d)
                CHECK(hipDeviceEnablePeerAccess(p, 0));
        CHECK(hipMalloc(&src[d], bytes));
        CHECK(hipMalloc(&recv[d], bytes * ngpu));
        CHECK(hipExtMallocWithFlags(&sig[d], 4096, hipDeviceMallocUncached));
        CHECK(hipMemset(sig[d], 0, 4096));
        CHECK(hipHostMalloc((void **) &times[d], sizeof(Times) * ngpu, hipHostMallocCoherent));
        fill<<<1024, 256>>>((uint32_t *) src[d], bytes / 4, 7u * d);
    }
    std::vector<std::shared_ptr<QueuePool>> pools(ngpu);
    std::vector<uint64_t *>                 dsts(ngpu);
    for (int d = 0; d < ngpu; d++) {
        CHECK(hipSetDevice(d));
        std::vector<int>      engines;
        std::vector<uint64_t> to;
        for (int x = 1; x < ngpu; x++) {
            const int p = (d + x) % ngpu;
            const int e = link_engine(kfd_node_of(d), kfd_node_of(p));
            engines.push_back(e < 0 ? 0 : e);
            to.push_back((uint64_t) recv[p] + (uint64_t) d * bytes);
        }
        pools[d] = queue_pool("sdma_smoke_a2a", d, engines, 8ull << 20);
        CHECK(hipMalloc(&dsts[d], 8 * to.size()));
        CHECK(hipMemcpy(dsts[d], to.data(), 8 * to.size(), hipMemcpyHostToDevice));
        CHECK(hipDeviceSynchronize());
    }
    double best = 1e30;
    for (int it = 0; it < 6; it++) {
        for (int d = 0; d < ngpu; d++) {
            CHECK(hipSetDevice(d));
            post_a2a<<<ngpu - 1, kThreads>>>(pools[d]->dq, dsts[d], (uint64_t) src[d], rows, row,
                                             (uint32_t *) sig[d], it + 1, times[d]);
        }
        double worst = 0;
        for (int d = 0; d < ngpu; d++) {
            CHECK(hipSetDevice(d));
            CHECK(hipDeviceSynchronize());
            unsigned long long t0 = ~0ull, t1 = 0;
            for (int b = 0; b < ngpu - 1; b++) {
                if (times[d][b].timed_out) {
                    printf("FAIL: gpu %d queue %d timed out\n", d, b);
                    return 1;
                }
                t0 = std::min(t0, times[d][b].start);
                t1 = std::max(t1, times[d][b].done);
            }
            worst = std::max(worst, (t1 - t0) / 100.0);
        }
        best = std::min(best, worst);
    }
    printf("all-to-all: %.1f us for %.1f MB per link (%.1f GB/s per link, %.1f GB/s out per GPU)\n",
           best, bytes / 1e6, bytes / best / 1e3, bytes * (ngpu - 1) / best / 1e3);
    for (auto &p : pools)
        p.reset();
    printf("PASS\n");
    return 0;
}

// Whether a FENCE (or ATOMIC) after copies can be seen at the receiver before the copies' data.
int order(int sd, int dd, uint32_t rows, uint32_t row, int atomic, int iters, int preread) {
    const uint64_t bytes = (uint64_t) rows * row;
    printf("arch %s, ordering of %s after %u rows of %u bytes, gpu %d -> %d, %d iterations\n",
           primus_turbo::zero_arch::kArchName, atomic ? "ATOMIC" : "FENCE", rows, row, sd, dd,
           iters);
    CHECK(hipSetDevice(dd));
    void               *dst, *flag;
    unsigned long long *bad;
    // pre >= 3: the rows in ordinary (cached) device memory
    if (preread >= 3)
        CHECK(hipMalloc(&dst, bytes));
    else
        CHECK(hipExtMallocWithFlags(&dst, bytes, hipDeviceMallocUncached));
    CHECK(hipExtMallocWithFlags(&flag, 4096, hipDeviceMallocUncached));
    CHECK(hipMemset(flag, 0, 4096));
    CHECK(hipHostMalloc((void **) &bad, 8, hipHostMallocCoherent));
    CHECK(hipDeviceSynchronize());
    CHECK(hipSetDevice(sd));
    CHECK(hipDeviceEnablePeerAccess(dd, 0));
    void *src;
    CHECK(hipMalloc(&src, bytes));
    const uint32_t node = kfd_node_of(sd), peer = kfd_node_of(dd);
    const int      e = link_engine(node, peer);
    auto pool = queue_pool("sdma_smoke_order", sd, std::vector<int>(1, e < 0 ? 0 : e), 4ull << 20);
    hipStream_t ds;
    CHECK(hipSetDevice(dd));
    CHECK(hipStreamCreate(&ds));
    unsigned long long total = 0;
    int                hits  = 0;
    for (int it = 1; it <= iters; it++) {
        const uint32_t seed = 977u * it;
        CHECK(hipSetDevice(sd));
        fill<<<1024, 256>>>((uint32_t *) src, bytes / 4, seed);
        CHECK(hipDeviceSynchronize());
        CHECK(hipSetDevice(dd));
        *bad = 0;
        check_after_flag<<<1, 1024, 0, ds>>>((const uint32_t *) dst, bytes / 4,
                                             (const uint64_t *) flag, it, atomic, seed, bad,
                                             preread);
        CHECK(hipSetDevice(sd));
        post_signal<<<1, 256>>>(pool->dq, (uint64_t) src, (uint64_t) dst, rows, row,
                                (uint64_t) flag, it, atomic);
        CHECK(hipDeviceSynchronize());
        CHECK(hipSetDevice(dd));
        CHECK(hipStreamSynchronize(ds));
        total += *bad;
        hits += *bad != 0;
    }
    printf("%s: %d of %d iterations saw stale dwords right after the signal (%llu dwords)\n",
           atomic ? "ATOMIC" : "FENCE", hits, iters, total);
    pool.reset();
    return 0;
}

// Two GPUs' engines write alternate rows of one buffer on a third GPU at once (row j from source
// j % 2): rows that are not whole 128-byte lines share lines between the engines. Counts the bytes
// that are not what their source wrote.
__global__ void post_alternate(DeviceQueue *dq, uint64_t src, uint64_t dst, uint32_t rows,
                               uint32_t row, int parity, uint32_t *local_sig, uint32_t v) {
    DeviceQueue   &q    = dq[0];
    const uint64_t mask = q.ring_bytes / 4 - 1, start = q.w / 4;
    const uint32_t n = (rows - parity + 1) / 2;
    for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) {
        const uint64_t j = 2 * k + parity;
        put_copy_linear(q.ring, start + k * kCopyDwords, mask, src + j * row, dst + j * row, row);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        put_fence(q.ring, start + (uint64_t) n * kCopyDwords, mask, (uint64_t) local_sig, v);
        ring_doorbell(q, start + (uint64_t) n * kCopyDwords + kFenceDwords);
        while (load_sys(local_sig) != v)
            __builtin_amdgcn_s_sleep(1);
    }
}
// On the destination: once source 0's FENCE (flag) shows use v, read source 0's rows (the even
// ones) `passes` times while source 1 may still write the odd ones, counting dwords that are not
// source 0's pattern.
__global__ void check_even(const uint32_t *dst, uint32_t rows, uint32_t row, const uint32_t *flag,
                           uint32_t v, uint32_t seed, int passes, unsigned long long *bad) {
    if (threadIdx.x == 0)
        while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != v)
            ;
    __syncthreads();
    const uint64_t     rd = row / 4;
    unsigned long long b  = 0;
    for (int p = 0; p < passes; p++)
        for (uint64_t k = threadIdx.x; k < (uint64_t) (rows + 1) / 2 * rd; k += blockDim.x) {
            const uint64_t j = 2 * (k / rd), i = j * rd + k % rd;
            b += __hip_atomic_load(dst + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) !=
                 ((uint32_t) (i * 2654435761ull) ^ seed);
        }
    atomicAdd(bad, b);
}
// Source 0 FENCEs into the destination's flag after its rows; source 1 starts `delay` us later.
__global__ void post_alternate_fence(DeviceQueue *dq, uint64_t src, uint64_t dst, uint32_t rows,
                                     uint32_t row, int parity, uint64_t flag, uint32_t v,
                                     int delay) {
    if (delay) {
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < (unsigned long long) delay * 100)
            ;
    }
    DeviceQueue   &q    = dq[0];
    const uint64_t mask = q.ring_bytes / 4 - 1, start = q.w / 4;
    const uint32_t n = (rows - parity + 1) / 2;
    for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) {
        const uint64_t j = 2 * k + parity;
        put_copy_linear(q.ring, start + k * kCopyDwords, mask, src + j * row, dst + j * row, row);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        put_fence(q.ring, start + (uint64_t) n * kCopyDwords, mask, flag, v);
        ring_doorbell(q, start + (uint64_t) n * kCopyDwords + kFenceDwords);
    }
}
int race(int dd, int s0, int s1, uint32_t rows, uint32_t row, int iters, int delay) {
    const uint64_t bytes = (uint64_t) rows * row;
    printf("arch %s, gpu %d reads gpu %d's even %u-byte rows after its FENCE while gpu %d writes "
           "the odd ones (+%d us), %d iterations\n",
           primus_turbo::zero_arch::kArchName, dd, s0, row, s1, delay, iters);
    CHECK(hipSetDevice(dd));
    void               *dst, *flags;
    unsigned long long *bad;
    CHECK(hipExtMallocWithFlags(&dst, bytes, hipDeviceMallocUncached));
    CHECK(hipExtMallocWithFlags(&flags, 4096, hipDeviceMallocUncached));
    CHECK(hipMemset(flags, 0, 4096));
    CHECK(hipHostMalloc((void **) &bad, 8, hipHostMallocCoherent));
    hipStream_t ds;
    CHECK(hipStreamCreate(&ds));
    const int                  sd[2] = {s0, s1};
    void                      *src[2];
    std::shared_ptr<QueuePool> pool[2];
    for (int p = 0; p < 2; p++) {
        CHECK(hipSetDevice(sd[p]));
        CHECK(hipDeviceEnablePeerAccess(dd, 0));
        CHECK(hipMalloc(&src[p], bytes));
        const int e = link_engine(kfd_node_of(sd[p]), kfd_node_of(dd));
        pool[p] =
            queue_pool("sdma_smoke_race", sd[p], std::vector<int>(1, e < 0 ? 0 : e), 4ull << 20);
        CHECK(hipDeviceSynchronize());
    }
    int                hits = 0;
    unsigned long long tot  = 0;
    for (int it = 1; it <= iters; it++) {
        const uint32_t seed = 31u * it;
        for (int p = 0; p < 2; p++) {
            CHECK(hipSetDevice(sd[p]));
            fill<<<1024, 256>>>((uint32_t *) src[p], bytes / 4, seed + p);
            CHECK(hipDeviceSynchronize());
        }
        CHECK(hipSetDevice(dd));
        CHECK(hipMemset(dst, 0xab, bytes));
        CHECK(hipDeviceSynchronize());
        *bad = 0;
        check_even<<<1, 1024, 0, ds>>>((const uint32_t *) dst, rows, row, (const uint32_t *) flags,
                                       it, seed, 4, bad);
        for (int p = 0; p < 2; p++) {
            CHECK(hipSetDevice(sd[p]));
            post_alternate_fence<<<1, 256>>>(pool[p]->dq, (uint64_t) src[p], (uint64_t) dst, rows,
                                             row, p, (uint64_t) flags + 4 * p, it, p ? delay : 0);
        }
        for (int p = 0; p < 2; p++) {
            CHECK(hipSetDevice(sd[p]));
            CHECK(hipDeviceSynchronize());
        }
        CHECK(hipSetDevice(dd));
        CHECK(hipStreamSynchronize(ds));
        hits += *bad != 0;
        tot += *bad;
    }
    printf("race: %d of %d iterations read wrong even-row dwords after the FENCE (%llu dwords)\n",
           hits, iters, tot);
    return 0;
}

int alternate(int dd, int s0, int s1, uint32_t rows, uint32_t row, int iters) {
    const uint64_t bytes = (uint64_t) rows * row;
    printf("arch %s, gpus %d and %d write alternate %u-byte rows of gpu %d, %d iterations\n",
           primus_turbo::zero_arch::kArchName, s0, s1, row, dd, iters);
    CHECK(hipSetDevice(dd));
    void *dst;
    CHECK(hipExtMallocWithFlags(&dst, bytes, hipDeviceMallocUncached));
    const int                  sd[2] = {s0, s1};
    void                      *src[2], *sig[2];
    std::shared_ptr<QueuePool> pool[2];
    for (int p = 0; p < 2; p++) {
        CHECK(hipSetDevice(sd[p]));
        CHECK(hipDeviceEnablePeerAccess(dd, 0));
        CHECK(hipMalloc(&src[p], bytes));
        CHECK(hipExtMallocWithFlags(&sig[p], 4096, hipDeviceMallocUncached));
        CHECK(hipMemset(sig[p], 0, 4096));
        const int e = link_engine(kfd_node_of(sd[p]), kfd_node_of(dd));
        pool[p] =
            queue_pool("sdma_smoke_alt", sd[p], std::vector<int>(1, e < 0 ? 0 : e), 4ull << 20);
        CHECK(hipDeviceSynchronize());
    }
    std::vector<uint8_t> got(bytes), want(bytes), part(bytes);
    long long            badbytes = 0;
    int                  badit    = 0;
    for (int it = 1; it <= iters; it++) {
        for (int p = 0; p < 2; p++) {
            CHECK(hipSetDevice(sd[p]));
            fill<<<1024, 256>>>((uint32_t *) src[p], bytes / 4, 1000u * it + p);
            CHECK(hipDeviceSynchronize());
        }
        CHECK(hipSetDevice(dd));
        CHECK(hipMemset(dst, 0xab, bytes));
        CHECK(hipDeviceSynchronize());
        for (int p = 0; p < 2; p++) {
            CHECK(hipSetDevice(sd[p]));
            post_alternate<<<1, 256>>>(pool[p]->dq, (uint64_t) src[p], (uint64_t) dst, rows, row, p,
                                       (uint32_t *) sig[p], it);
        }
        for (int p = 0; p < 2; p++) {
            CHECK(hipSetDevice(sd[p]));
            CHECK(hipDeviceSynchronize());
        }
        CHECK(hipMemcpy(got.data(), dst, bytes, hipMemcpyDeviceToHost));
        for (int p = 0; p < 2; p++) {
            CHECK(hipMemcpy(part.data(), src[p], bytes, hipMemcpyDeviceToHost));
            for (uint64_t j = p; j < rows; j += 2)
                memcpy(&want[j * row], &part[j * row], row);
        }
        long long b = 0;
        for (uint64_t i = 0; i < bytes; i++)
            b += got[i] != want[i];
        badbytes += b;
        badit += b != 0;
    }
    printf("alternate rows: %d of %d iterations lost bytes (%lld bytes)\n", badit, iters, badbytes);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "race")
        return race(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), (uint32_t) atoi(argv[5]),
                    (uint32_t) atoi(argv[6]), atoi(argv[7]), atoi(argv[8]));
    if (argc > 1 && std::string(argv[1]) == "alternate")
        return alternate(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), (uint32_t) atoi(argv[5]),
                         (uint32_t) atoi(argv[6]), atoi(argv[7]));
    if (argc > 1 && std::string(argv[1]) == "order")
        return order(atoi(argv[2]), atoi(argv[3]), (uint32_t) atoi(argv[4]),
                     (uint32_t) atoi(argv[5]), atoi(argv[6]), atoi(argv[7]),
                     argc > 8 ? atoi(argv[8]) : 0);
    if (argc > 1 && std::string(argv[1]) == "a2a")
        return a2a(argc > 2 ? atoi(argv[2]) : 8, argc > 3 ? (uint32_t) atoi(argv[3]) : 4000,
                   argc > 4 ? (uint32_t) atoi(argv[4]) : 14336);
    const int      sd   = argc > 1 ? atoi(argv[1]) : 0;
    const int      dd   = argc > 2 ? atoi(argv[2]) : 1;
    const uint32_t rows = argc > 3 ? (uint32_t) atoi(argv[3]) : 2048;
    const uint32_t row  = argc > 4 ? (uint32_t) atoi(argv[4]) : 14336;
    const int      nq   = argc > 5 ? atoi(argv[5]) : 1;
    // engine: one id, or a comma list (queue i on the i-th, cycling)
    std::vector<int> engs;
    for (const char *e = argc > 6 ? argv[6] : "-1"; *e;) {
        engs.push_back(atoi(e));
        while (*e && *e != ',')
            e++;
        if (*e == ',')
            e++;
    }
    const int iters = 8;
    printf("arch %s, gpu %d -> gpu %d, %u rows of %u bytes, %d queue(s)\n",
           primus_turbo::zero_arch::kArchName, sd, dd, rows, row, nq);

    const uint64_t bytes = (uint64_t) rows * row;
    // Destination rows and words on dd.
    CHECK(hipSetDevice(dd));
    void *dst = nullptr, *rsig = nullptr;
    CHECK(hipMalloc(&dst, bytes ? bytes : 16));
    CHECK(hipExtMallocWithFlags(&rsig, 4096, hipDeviceMallocUncached));
    CHECK(hipMemset(rsig, 0, 4096));
    CHECK(hipDeviceSynchronize());
    // Source rows, own words and the queues on sd.
    CHECK(hipSetDevice(sd));
    if (sd != dd)
        CHECK(hipDeviceEnablePeerAccess(dd, 0));
    void *src = nullptr, *lsig = nullptr;
    CHECK(hipMalloc(&src, bytes ? bytes : 16));
    CHECK(hipExtMallocWithFlags(&lsig, 4096, hipDeviceMallocUncached));
    CHECK(hipMemset(lsig, 0, 4096));
    Times    *times;
    uint32_t *result;
    CHECK(hipHostMalloc((void **) &times, sizeof(Times) * nq, hipHostMallocCoherent));
    CHECK(hipHostMalloc((void **) &result, 4, hipHostMallocCoherent));

    const uint32_t   node = kfd_node_of(sd), peer = kfd_node_of(dd);
    std::vector<int> engines;
    for (int i = 0; i < nq; i++) {
        int e = engs[i % engs.size()];
        if (e < 0)
            e = link_engine(node, peer);
        engines.push_back(e < 0 ? 0 : e); // no link (same GPU): a PCIe engine
    }
    printf("KFD node %u -> %u, engine(s)", node, peer);
    for (int e : engines)
        printf(" %d", e);
    printf("\n");
    auto pool = queue_pool("sdma_smoke", sd, engines, 4ull << 20);

    const uint64_t        remote_sig = (uint64_t) rsig, remote_ctr = (uint64_t) rsig + 1024;
    uint32_t             *local_sig = (uint32_t *) lsig;
    std::vector<uint32_t> want(bytes / 4), got(bytes / 4);
    bool                  ok = true;
    for (uint32_t chunk : {0u, 4u << 20}) {
        double best = 1e30;
        for (int it = 0; it < iters; it++) {
            const uint32_t v = (chunk ? 100 : 0) + it + 1;
            fill<<<1024, 256>>>((uint32_t *) src, bytes / 4, v * 7919u);
            CHECK(hipSetDevice(dd));
            CHECK(hipMemset(dst, 0, bytes ? bytes : 16));
            CHECK(hipDeviceSynchronize());
            CHECK(hipSetDevice(sd));
            CHECK(hipDeviceSynchronize());
            post_rows<<<nq, kThreads>>>(pool->dq, nq, (uint64_t) src, (uint64_t) dst, rows, row,
                                        chunk, remote_sig, remote_ctr, local_sig, v, times);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
            unsigned long long t0 = ~0ull, t1 = 0;
            for (int b = 0; b < nq; b++) {
                if (times[b].timed_out) {
                    printf("FAIL: queue %d did not reach its own FENCE (iter %d)\n", b, it);
                    ok = false;
                }
                t0 = std::min(t0, times[b].start);
                t1 = std::max(t1, times[b].done);
            }
            if (!ok)
                break;
            best = std::min(best, (t1 - t0) / 100.0); // us, 100 MHz
            // Rows, remote FENCE words and ATOMIC counters.
            std::vector<uint32_t> sig(nq);
            std::vector<uint64_t> ctr(nq);
            CHECK(hipMemcpy(sig.data(), rsig, 4 * nq, hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(ctr.data(), (char *) rsig + 1024, 8 * nq, hipMemcpyDeviceToHost));
            for (int b = 0; b < nq; b++) {
                if (sig[b] != v) {
                    printf("FAIL: FENCE word %d = %u, want %u\n", b, sig[b], v);
                    ok = false;
                }
                const uint64_t want_ctr = (uint64_t) it + 1 + (chunk ? iters : 0);
                if (ctr[b] != want_ctr) {
                    printf("FAIL: ATOMIC counter %d = %llu, want %llu\n", b,
                           (unsigned long long) ctr[b], (unsigned long long) want_ctr);
                    ok = false;
                }
            }
            if (bytes && (it == 0 || it == iters - 1)) {
                CHECK(hipMemcpy(want.data(), src, bytes, hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(got.data(), dst, bytes, hipMemcpyDeviceToHost));
                size_t bad = 0;
                for (size_t i = 0; i < want.size(); i++)
                    bad += want[i] != got[i];
                if (bad) {
                    printf("FAIL: %zu of %zu dwords differ (chunk %u, iter %d)\n", bad, want.size(),
                           chunk, it);
                    ok = false;
                }
            }
        }
        if (!ok)
            break;
        printf("%s: %.1f us (%.1f GB/s, %.3f us per packet)\n",
               chunk ? "4 MiB copies" : "one copy per row", best, bytes / best / 1e3,
               best / std::max<double>(1, chunk ? (bytes + chunk - 1) / chunk : rows));
    }
    if (ok) {
        CHECK(hipMemset(lsig, 0, 4096));
        CHECK(hipDeviceSynchronize());
        *result = 0;
        poll_test<<<1, 64>>>(pool->dq, local_sig + 512, local_sig + 513, 77, result);
        CHECK(hipDeviceSynchronize());
        printf("POLL_REGMEM: %s\n", *result == 1   ? "ok"
                                    : *result == 2 ? "FAIL (ran before the store)"
                                                   : "FAIL (did not run after the store)");
        ok = *result == 1;
    }
    printf(ok ? "PASS\n" : "FAIL\n");
    pool.reset();
    return ok ? 0 : 1;
}
