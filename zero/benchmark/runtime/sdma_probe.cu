/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// SDMA runtime microbenchmarks for MI455X (gfx1250), no torch: user-mode SDMA queues created
// through the KFD thunk, packet programs built on the host, copied into the rings and started by a
// kernel (or by the host), timed with the engines' own TIMESTAMP_GET_GLOBAL packets. Experiments
// E01-E04 of zero/docs/runtime/03-experiment-plan.md; every result is a line "RESULT {json}".
//
// Build in the container from zero/ (HSAKMT = the ROCm lib directory holding libhsakmt.a):
//   hipcc -O2 -std=c++20 --offload-arch=gfx1250 -DPRIMUS_TURBO_GFX1250 -Icsrc \
//       benchmark/runtime/sdma_probe.cu -L$HSAKMT -l:libhsakmt.a -L$HSAKMT/rocm_sysdeps/lib \
//       -Wl,-rpath,$HSAKMT/rocm_sysdeps/lib -ldrm -ldrm_amdgpu -lnuma -o /tmp/sdma_probe
// Run with HSA_ENABLE_SDMA=0 (see qcap: ROCr's SDMA and these queues do not coexist in a process):
//   sdma_probe calib    <gpu>
//   sdma_probe bw       <gpu> <dst: -1 local | peer gpu[,peer...]> <MiB per queue> <engines e.g.
//   0,1,2>
//                       [ring: dev|host] [iters]
//   sdma_probe bwcheck  <gpu> <dst gpu or -1> <MiB per queue> <queues>
//   sdma_probe mcastbw  <gpu> <peers e.g. 1,2,3> <MiB>
//   sdma_probe rate     <gpu> <dst gpu or -1> <bytes> <queues> <messages per queue> <packet>
//   sdma_probe pingpong <gpu a> <gpu b> <bytes> <rounds> <fence | ws> <local | remote>
//   sdma_probe gran     <gpu> <dst gpu or -1> <engine>
//   sdma_probe post     <gpu> <engine>
//   sdma_probe rtt      <gpu> <engine>
//   sdma_probe poll     <gpu> <engine>
//   sdma_probe hol      <gpu> <engine A> <engine B> <engine C> [poll interval] [flag gpu] [pollers]
//   sdma_probe condexe  <gpu> <engine>
//   sdma_probe qcost    <gpu> <queues>
//   sdma_probe qcap     <gpu> <engine> <warm: 0 | 1 | 2>
//   sdma_probe wrap     <gpu> <posts>
//   sdma_probe load     <gpu> <dsts> <engines> <MiB> <seconds>
//   sdma_probe newpkt   <gpu> <engine> <test: ws | wsind | ib | mcast | ts64>   (unverified
//   packets) sdma_probe streamwait <gpu> <engine>   (hipStreamWaitValue64 gated on a CU or engine
//   write)

#include "runtime/sdma/sdma_queue.cuh"
#include "runtime/sync/sys_sync.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace primus_turbo::sdma;

namespace {

// ---------------------------------------------------------------------------------------------
// Packets (SDMA 7.1: amdgpu sdma_v7_1_0_pkt_open.h; the gfx1250 additions: ROCr sdma_registers.h)
// ---------------------------------------------------------------------------------------------
constexpr uint32_t kBypass = 3; // cache policy with CPV: past L2

struct Prog {
    std::vector<uint32_t> dw;
    void                  put(uint32_t v) { dw.push_back(v); }
    void                  addr(uint64_t a) {
        put((uint32_t) a);
        put((uint32_t) (a >> 32));
    }
    // COPY_LINEAR with src / dst cache policy (npd), as zero/csrc/runtime/sdma/gfx1250/packets.cuh.
    void copy(uint64_t src, uint64_t dst, uint64_t bytes) {
        for (uint64_t o = 0; o < bytes; o += kMaxCopyLinearBytes) {
            const uint64_t n = std::min<uint64_t>(bytes - o, kMaxCopyLinearBytes);
            put(1 | (0 << 8) | (1u << 28));
            put((uint32_t) (n - 1));
            put((kBypass << 18) | (kBypass << 26));
            addr(src + o);
            addr(dst + o);
        }
    }
    void fence(uint64_t a, uint32_t v) {
        put(5 | (kBypass << 24) | (1u << 28));
        addr(a);
        put(v);
    }
    // TIMESTAMP_GET_GLOBAL: the engine writes the 64-bit global timestamp to a (8-byte aligned).
    void ts(uint64_t a) {
        put(13 | (2 << 8));
        put((uint32_t) a & ~7u);
        put((uint32_t) (a >> 32));
    }
    // POLL_REGMEM on memory: wait until (dword at a & mask) func ref; retry 0xfff, cpv + bypass.
    void poll(uint64_t a, uint32_t ref, uint32_t func = 3, uint32_t interval = 0x10,
              uint32_t retry = 0xfff) {
        put(8 | (kBypass << 20) | (1u << 24) | (func << 28) | (1u << 31));
        put((uint32_t) a & ~3u);
        put((uint32_t) (a >> 32));
        put(ref);
        put(~0u);
        put((retry << 16) | (interval & 0xffff));
    }
    // COND_EXE: if the dword at a == ref, execute the next n dwords, else skip them.
    void cond_exe(uint64_t a, uint32_t ref, uint32_t n) {
        put(9 | (kBypass << 24) | (1u << 28));
        addr(a);
        put(ref);
        put(n);
    }
    // INDIRECT: execute the dwords at ib (32-byte aligned).
    void indirect(uint64_t ib, uint32_t dwords) {
        put(4);
        put((uint32_t) ib & ~31u);
        put((uint32_t) (ib >> 32));
        put(dwords);
        put(0);
        put(0);
    }
    // FENCE_64B (gfx1250, subop 2): 64-bit write to a QW-aligned address, system scope.
    void fence64(uint64_t a, uint64_t v) {
        put(5 | (2 << 8) | (3u << 24));
        put((uint32_t) a & ~7u);
        put((uint32_t) (a >> 32));
        addr(v);
    }
    // COPY_LINEAR with WAIT / SIGNAL (gfx1250): wait until the u64 at wait == ref, copy, then
    // u64 at sig -= sub (ROCr's only signal op, 0x70: 64-bit sub). ind_src / ind_dst: src / dst
    // are the addresses of the addresses.
    void copy_ws(uint64_t src, uint64_t dst, uint32_t bytes, uint64_t wait, uint64_t ref,
                 uint64_t sig, uint64_t sub, bool ind_src = false, bool ind_dst = false,
                 uint32_t sig_scope = 3, uint32_t wait_scope = 3) {
        const bool w = wait != 0, s = sig != 0;
        put(1 | (0 << 8) | ((uint32_t) ind_src << 20) | ((uint32_t) ind_dst << 21) |
            ((uint32_t) w << 30) | ((uint32_t) s << 31));
        if (w) {
            put(3 | (wait_scope << 18)); // equal
            put((uint32_t) wait & ~7u);
            put((uint32_t) (wait >> 32));
            addr(ref);
            put(~0u);
            put(~0u);
        }
        put(bytes - 1);
        put((3u << 18) | (3u << 26) | ((ind_src || ind_dst) ? (3u << 10) : 0)); // scopes
        addr(src);
        addr(dst);
        if (s) {
            put(0x70 | (sig_scope << 18));
            put((uint32_t) sig & ~7u);
            put((uint32_t) (sig >> 32));
            addr(sub);
        }
    }
    // COPY_LINEAR multicast (gfx1250, subop 10): src -> each of dsts.
    void copy_mcast(uint64_t src, const std::vector<uint64_t> &dsts, uint32_t bytes) {
        put(1 | (10 << 8));
        put(bytes - 1);
        put((uint32_t) (dsts.size() - 1) | (3u << 18) | (3u << 26));
        addr(src);
        for (uint64_t d : dsts)
            addr(d);
    }
    void nop(uint32_t n = 1) {
        for (uint32_t i = 0; i < n; i++)
            put(0);
    }
};

// ---------------------------------------------------------------------------------------------
// Queues
// ---------------------------------------------------------------------------------------------
constexpr uint64_t kRingBytes = 4ull << 20;

// A user-mode SDMA queue on one engine. Default as zero/csrc/runtime/sdma/sdma_queue.cuh: ring in
// uncached device memory, rptr / wptr in coherent host memory. ring_host: ring in coherent host
// memory (the host can post), as ROCr's blit queues.
struct ProbeQueue {
    int              engine;
    bool             ring_host;
    uint32_t        *ring = nullptr;
    uint64_t        *ptrs = nullptr;
    HsaQueueResource res{};
    DeviceQueue      dq{};
    uint64_t         w = 0; // host copy of the bytes written

    ProbeQueue(uint32_t node, int e, bool host) : engine(e), ring_host(host) {
        if (host) {
            PRIMUS_TURBO_CHECK_HIP(
                hipHostMalloc((void **) &ring, kRingBytes, hipHostMallocCoherent));
            std::memset(ring, 0, kRingBytes);
        } else {
            PRIMUS_TURBO_CHECK_HIP(
                hipExtMallocWithFlags((void **) &ring, kRingBytes, hipDeviceMallocUncached));
            PRIMUS_TURBO_CHECK_HIP(hipMemset(ring, 0, kRingBytes));
        }
        PRIMUS_TURBO_CHECK_HIP(hipHostMalloc((void **) &ptrs, 4096, hipHostMallocCoherent));
        std::memset(ptrs, 0, 4096);
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
        res.QueueRptrValue = (uint64_t) ptrs;
        res.QueueWptrValue = (uint64_t) (ptrs + 8);
        PRIMUS_TURBO_CHECK_HSAKMT(hsaKmtCreateQueueExt(node, HSA_QUEUE_SDMA_BY_ENG_ID, 100,
                                                       HSA_QUEUE_PRIORITY_NORMAL, e, ring,
                                                       kRingBytes, nullptr, &res));
        dq   = {ring,
                kRingBytes,
                (uint64_t *) res.Queue_write_ptr_aql,
                res.Queue_DoorBell_aql,
                (uint64_t *) res.Queue_read_ptr_aql,
                0};
        w    = __atomic_load_n(dq.rptr, __ATOMIC_ACQUIRE);
        dq.w = w;
    }
    ~ProbeQueue() {
        hsaKmtDestroyQueue(res.QueueId);
        if (ring_host)
            (void) hipHostFree(ring);
        else
            (void) hipFree(ring);
        (void) hipHostFree(ptrs);
    }
    // Host posting (ring_host only): packets, wptr, doorbell. doorbell = false: wptr only.
    void host_post(const Prog &p, bool doorbell = true) {
        const uint64_t mask = kRingBytes / 4 - 1, s = w / 4;
        for (size_t i = 0; i < p.dw.size(); i++)
            ring[(s + i) & mask] = p.dw[i];
        w = (s + p.dw.size()) * 4;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        __atomic_store_n(dq.wptr, w, __ATOMIC_RELEASE);
        if (doorbell)
            __atomic_store_n(dq.doorbell, w, __ATOMIC_RELEASE);
    }
};

// Device posting: block b copies program b (dwords [off[b], off[b + 1]) of prog) into queue q[b]'s
// ring, then a system release, the wptr and (doorbell != 0) the doorbell; t_db[b] = the wall clock
// just before the doorbell. delay_ticks: the block first spins that long (staggered posts).
struct PostArgs {
    DeviceQueue    *dq;
    const uint32_t *prog;
    const uint64_t *off;
    uint64_t       *t_db;
    uint64_t       *delay;
    int             doorbell;
};

__global__ void post_kernel(PostArgs a) {
    const int    b = blockIdx.x;
    DeviceQueue &q = a.dq[b];
    if (threadIdx.x == 0 && a.delay && a.delay[b]) {
        const uint64_t t0 = wall_clock64();
        while (wall_clock64() - t0 < a.delay[b]) {
        }
    }
    __syncthreads();
    const uint64_t s = q.w / 4, mask = q.ring_bytes / 4 - 1, n = a.off[b + 1] - a.off[b];
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x)
        q.ring[(s + i) & mask] = a.prog[a.off[b] + i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t w = (s + n) * 4;
        store_sys(q.wptr, w);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        a.t_db[b] = wall_clock64();
        if (a.doorbell)
            store_sys(q.doorbell, w);
        q.w = w;
    }
}

// Waits `delay` ticks, then stores v into *flag at system scope; *t = the wall clock of the store.
__global__ void set_flag_kernel(uint32_t *flag, uint32_t v, uint64_t delay, uint64_t *t) {
    const uint64_t t0 = wall_clock64();
    while (wall_clock64() - t0 < delay) {
    }
    *t = wall_clock64();
    store_sys(flag, v);
}
__global__ void set_flag64_kernel(uint64_t *flag, uint64_t v, uint64_t delay, uint64_t *t) {
    const uint64_t t0 = wall_clock64();
    while (wall_clock64() - t0 < delay) {
    }
    *t = wall_clock64();
    store_sys(flag, v);
}

// Device round trips on one queue, `iters` times in one kernel: write `n` dwords of prog (its last
// packet a FENCE of the iteration number + 1 into *done, patched here), wptr, doorbell, spin until
// *done changes. rtt[i] = ticks from before the ring writes to the observed fence. With
// doorbell_each = 0 all iterations are written first and one doorbell is rung (rtt[0] = all).
__global__ void rtt_kernel(DeviceQueue *dq, const uint32_t *prog, uint32_t n, uint32_t *done,
                           int iters, uint64_t *rtt, uint32_t base) {
    DeviceQueue   &q    = *dq;
    const uint64_t mask = q.ring_bytes / 4 - 1;
    uint64_t       w    = q.w;
    for (int i = 0; i < iters; i++) {
        const uint64_t t0 = wall_clock64();
        const uint64_t s  = w / 4;
        for (uint32_t k = 0; k < n; k++)
            q.ring[(s + k) & mask] = (k == n - 1) ? base + i + 1 : prog[k];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        w = (s + n) * 4;
        store_sys(q.wptr, w);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        store_sys(q.doorbell, w);
        while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) !=
               base + i + 1) {
        }
        rtt[i] = wall_clock64() - t0;
    }
    q.w = w;
}

// K posts of one TIMESTAMP each (ts slot k), each with its own wptr + doorbell, back to back from
// one thread; the last also a FENCE (v into *done).
__global__ void multi_db_kernel(DeviceQueue *dq, uint64_t ts, int K, uint64_t done, uint32_t v) {
    DeviceQueue   &q    = *dq;
    const uint64_t mask = q.ring_bytes / 4 - 1;
    uint64_t       w    = q.w;
    for (int k = 0; k < K; k++) {
        const uint64_t s = w / 4, a = ts + 8 * k;
        uint32_t       n         = 0;
        q.ring[(s + n++) & mask] = 13 | (2 << 8);
        q.ring[(s + n++) & mask] = (uint32_t) a;
        q.ring[(s + n++) & mask] = (uint32_t) (a >> 32);
        if (k == K - 1) {
            q.ring[(s + n++) & mask] = 5 | (3u << 24) | (1u << 28);
            q.ring[(s + n++) & mask] = (uint32_t) done;
            q.ring[(s + n++) & mask] = (uint32_t) (done >> 32);
            q.ring[(s + n++) & mask] = v;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        w = (s + n) * 4;
        store_sys(q.wptr, w);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        store_sys(q.doorbell, w);
    }
    q.w = w;
}

// Everything one GPU's experiments need: its queues' DeviceQueue array, a timestamp / scratch
// buffer in device memory, a done-word array in host memory, a posting stream.
struct Gpu {
    int                                      dev;
    uint32_t                                 node;
    std::vector<std::unique_ptr<ProbeQueue>> qs;
    DeviceQueue                             *dq   = nullptr;
    uint64_t                                *ts   = nullptr; // device, 64K slots
    uint32_t                                *done = nullptr; // host, 4K words
    uint64_t                                *misc = nullptr; // host-visible device-side results
    hipStream_t                              s{}, s2{};
    double                                   tick_us = 0.01; // wall clock: 100 MHz

    explicit Gpu(int d) : dev(d) {
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        node = kfd_node_of(dev);
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&ts, 65536 * 8));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(ts, 0, 65536 * 8));
        PRIMUS_TURBO_CHECK_HIP(hipHostMalloc((void **) &done, 4096 * 4, hipHostMallocCoherent));
        std::memset(done, 0, 4096 * 4);
        PRIMUS_TURBO_CHECK_HIP(hipHostMalloc((void **) &misc, 4096 * 8, hipHostMallocCoherent));
        PRIMUS_TURBO_CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        PRIMUS_TURBO_CHECK_HIP(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
        int khz = 0;
        PRIMUS_TURBO_CHECK_HIP(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
        tick_us = 1e3 / khz;
    }
    void open(const std::vector<int> &engines, bool host_ring = false) {
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        qs.clear();
        for (int e : engines)
            qs.emplace_back(new ProbeQueue(node, e, host_ring));
        std::vector<DeviceQueue> h;
        for (auto &q : qs)
            h.push_back(q->dq);
        if (dq)
            PRIMUS_TURBO_CHECK_HIP(hipFree(dq));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&dq, sizeof(DeviceQueue) * h.size()));
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(dq, h.data(), sizeof(DeviceQueue) * h.size(), hipMemcpyHostToDevice));
    }
    uint64_t tsa(int i) const { return (uint64_t) (ts + i); }
    uint64_t donea(int i) const { return (uint64_t) (done + i); }
    // Posts progs[b] on queue qidx[b] (all in one kernel, one block each). Returns t_db per block.
    std::vector<uint64_t> post(const std::vector<int> &qidx, const std::vector<Prog> &progs,
                               const std::vector<uint64_t> &delay = {}, bool doorbell = true,
                               hipStream_t st = nullptr) {
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        std::vector<uint32_t>    all;
        std::vector<uint64_t>    off{0};
        std::vector<DeviceQueue> sel;
        std::vector<DeviceQueue> cur(qs.size());
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(cur.data(), dq, sizeof(DeviceQueue) * qs.size(), hipMemcpyDeviceToHost));
        for (size_t b = 0; b < progs.size(); b++) {
            all.insert(all.end(), progs[b].dw.begin(), progs[b].dw.end());
            off.push_back(all.size());
        }
        // The blocks post on copies of the DeviceQueues (one block per queue: the same queue
        // twice would race); the advanced w is written back below.
        DeviceQueue *bq;
        uint32_t    *dprog;
        uint64_t    *doff, *dt, *ddelay = nullptr;
        for (int i : qidx)
            sel.push_back(cur[i]);
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&bq, sizeof(DeviceQueue) * sel.size()));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&dprog, std::max<size_t>(all.size(), 1) * 4));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&doff, off.size() * 8));
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&dt, sel.size() * 8));
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(bq, sel.data(), sizeof(DeviceQueue) * sel.size(), hipMemcpyHostToDevice));
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(dprog, all.data(), all.size() * 4, hipMemcpyHostToDevice));
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(doff, off.data(), off.size() * 8, hipMemcpyHostToDevice));
        if (!delay.empty()) {
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&ddelay, delay.size() * 8));
            PRIMUS_TURBO_CHECK_HIP(
                hipMemcpy(ddelay, delay.data(), delay.size() * 8, hipMemcpyHostToDevice));
        }
        PostArgs a{bq, dprog, doff, dt, ddelay, doorbell ? 1 : 0};
        hipLaunchKernelGGL(post_kernel, dim3(sel.size()), dim3(256), 0, st ? st : s, a);
        PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(st ? st : s));
        std::vector<uint64_t> t(sel.size());
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(t.data(), dt, t.size() * 8, hipMemcpyDeviceToHost));
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(sel.data(), bq, sizeof(DeviceQueue) * sel.size(), hipMemcpyDeviceToHost));
        for (size_t b = 0; b < qidx.size(); b++) {
            cur[qidx[b]].w = sel[b].w;
            qs[qidx[b]]->w = sel[b].w;
        }
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(dq, cur.data(), sizeof(DeviceQueue) * qs.size(), hipMemcpyHostToDevice));
        for (void *p : {(void *) bq, (void *) dprog, (void *) doff, (void *) dt, (void *) ddelay})
            if (p)
                PRIMUS_TURBO_CHECK_HIP(hipFree(p));
        return t;
    }
    // Spins until done[i] == v for every i in idx, at most timeout_s. False on timeout.
    bool wait(const std::vector<int> &idx, uint32_t v, double timeout_s = 5) const {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i : idx)
            while (__atomic_load_n(done + i, __ATOMIC_ACQUIRE) != v) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >
                    timeout_s)
                    return false;
            }
        return true;
    }
    std::vector<uint64_t> read_ts(int n) const {
        std::vector<uint64_t> h(n);
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(h.data(), ts, n * 8, hipMemcpyDeviceToHost));
        return h;
    }
    void clear_ts(int n = 65536) const {
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(ts, 0, n * 8));
    }
};

std::vector<int> parse_list(const std::string &s) {
    std::vector<int> v;
    size_t           i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos)
            j = s.size();
        v.push_back(std::stoi(s.substr(i, j - i)));
        i = j + 1;
    }
    return v;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

void *dev_alloc(int dev, size_t bytes, bool uncached = false) {
    void *p = nullptr;
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    if (uncached)
        PRIMUS_TURBO_CHECK_HIP(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
    else
        PRIMUS_TURBO_CHECK_HIP(hipMalloc(&p, bytes));
    PRIMUS_TURBO_CHECK_HIP(hipMemset(p, 0, bytes));
    PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    return p;
}

void enable_peer(int dev, int peer) {
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
        PRIMUS_TURBO_CHECK_HIP(e);
    (void) hipGetLastError();
}

// ---------------------------------------------------------------------------------------------
// Experiments
// ---------------------------------------------------------------------------------------------

// The engines' global timestamp against the CU wall clock: t_db (CU, just before the doorbell) to
// the first packet's timestamp; and the rates of the two clocks over a ~100 ms gap.
void calib(int dev) {
    Gpu g(dev);
    g.open({0});
    std::vector<double> lat;
    uint64_t            first_db = 0, first_ts = 0, last_db = 0, last_ts = 0;
    for (int it = 0; it < 41; it++) {
        g.clear_ts(2);
        Prog p;
        p.ts(g.tsa(0));
        p.fence(g.donea(0), it + 1);
        const auto t = g.post({0}, {p});
        PRIMUS_TURBO_CHECK(g.wait({0}, it + 1), "timeout");
        const uint64_t ts = g.read_ts(1)[0];
        lat.push_back(((double) ts - (double) t[0]) * g.tick_us);
        if (it == 0) {
            first_db = t[0];
            first_ts = ts;
        }
        last_db = t[0];
        last_ts = ts;
        if (it == 20)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    printf(
        "RESULT {\"exp\":\"calib\",\"gpu\":%d,\"wall_clock_mhz\":%.3f,\"db_to_ts_us_median\":%.3f,"
        "\"db_to_ts_us_min\":%.3f,\"rate_ratio_ts_over_wall\":%.6f}\n",
        dev, 1.0 / g.tick_us, median(lat), *std::min_element(lat.begin(), lat.end()),
        (double) (last_ts - first_ts) / (double) (last_db - first_db));
}

// Bandwidth: queue i on engines[i] copies `mib` MiB (local or to the peers, round-robin) between
// two timestamps, all queues started by one kernel. Aggregate = all bytes / (last end - first
// start); per queue = its bytes / its own span.
void bw(int dev, const std::vector<int> &dsts, double mib, const std::vector<int> &engines,
        bool host_ring, int iters) {
    Gpu g(dev);
    g.open(engines, host_ring);
    const uint64_t bytes = (uint64_t) (mib * (1 << 20));
    const int      Q     = (int) engines.size();
    // Per queue a source and a destination region (no two queues share bytes).
    std::vector<uint64_t> src(Q), dst(Q);
    for (int i = 0; i < Q; i++) {
        src[i]       = (uint64_t) dev_alloc(dev, bytes);
        const int dd = dsts[i % dsts.size()];
        if (dd >= 0) {
            enable_peer(dev, dd);
            dst[i] = (uint64_t) dev_alloc(dd, bytes);
        } else {
            dst[i] = (uint64_t) dev_alloc(dev, bytes);
        }
    }
    std::vector<double> agg, per;
    for (int it = 0; it < iters; it++) {
        g.clear_ts(2 * Q);
        std::vector<Prog> progs(Q);
        std::vector<int>  qi;
        for (int i = 0; i < Q; i++) {
            progs[i].ts(g.tsa(2 * i));
            progs[i].copy(src[i], dst[i], bytes);
            progs[i].ts(g.tsa(2 * i + 1));
            progs[i].fence(g.donea(i), it + 1);
            qi.push_back(i);
        }
        g.post(qi, progs);
        std::vector<int> all(Q);
        for (int i = 0; i < Q; i++)
            all[i] = i;
        PRIMUS_TURBO_CHECK(g.wait(all, it + 1, 20), "bw timeout");
        const auto t  = g.read_ts(2 * Q);
        uint64_t   lo = ~0ull, hi = 0;
        double     pq = 0;
        for (int i = 0; i < Q; i++) {
            lo = std::min(lo, t[2 * i]);
            hi = std::max(hi, t[2 * i + 1]);
            pq += bytes / ((t[2 * i + 1] - t[2 * i]) * g.tick_us * 1e3);
        }
        if (it > 0) { // first iteration warms up
            agg.push_back(Q * bytes / ((hi - lo) * g.tick_us * 1e3));
            per.push_back(pq / Q);
        }
    }
    std::string es, ds;
    for (int e : engines)
        es += (es.empty() ? "" : ",") + std::to_string(e);
    for (int d : dsts)
        ds += (ds.empty() ? "" : ",") + std::to_string(d);
    printf("RESULT {\"exp\":\"bw\",\"gpu\":%d,\"dst\":\"%s\",\"engines\":\"%s\",\"queues\":%d,"
           "\"mib_per_queue\":%.3f,\"ring\":\"%s\",\"agg_gbps\":%.1f,\"per_queue_gbps\":%.1f}\n",
           dev, ds.c_str(), es.c_str(), Q, mib, host_ring ? "host" : "dev", median(agg),
           median(per));
}

// Spins until *done == v, then *t = the wall clock (the CU's view of an engine's FENCE).
__global__ void spin_kernel(const uint32_t *done, uint32_t v, uint64_t *t) {
    while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != v) {
    }
    *t = wall_clock64();
}

__global__ void fill_kernel(uint32_t *p, uint64_t n, uint32_t seed) {
    for (uint64_t i = blockIdx.x * (uint64_t) blockDim.x + threadIdx.x; i < n;
         i += (uint64_t) gridDim.x * blockDim.x)
        p[i] = (uint32_t) (i * 2654435761u) ^ seed;
}
__global__ void check_kernel(const uint32_t *p, uint64_t n, uint32_t seed, unsigned *bad) {
    for (uint64_t i = blockIdx.x * (uint64_t) blockDim.x + threadIdx.x; i < n;
         i += (uint64_t) gridDim.x * blockDim.x)
        if (p[i] != ((uint32_t) (i * 2654435761u) ^ seed))
            atomicAdd(bad, 1u);
}

// Is the timestamp after a copy the copy's completion? Q queues on engines (0, 2, 4, ...) each
// copy `mib` MiB from a fresh source (two buffer sets alternate, both larger than the caches)
// to dst (local or a peer), then TS, then FENCE into host memory. A CU spins on the fence words;
// its clock when the last one lands is compared with the last TS. The destination is checked.
void bwcheck(int dev, int dst_dev, double mib, int Q) {
    Gpu              g(dev);
    std::vector<int> engines;
    for (int i = 0; i < Q; i++)
        engines.push_back((2 * i) % 16);
    g.open(engines);
    const uint64_t bytes = (uint64_t) (mib * (1 << 20)), n = bytes / 4;
    const int      ddev = dst_dev >= 0 ? dst_dev : dev;
    if (dst_dev >= 0)
        enable_peer(dev, dst_dev);
    std::vector<uint32_t *> src(2 * Q), dst(2 * Q);
    for (int i = 0; i < 2 * Q; i++) {
        src[i] = (uint32_t *) dev_alloc(dev, bytes);
        dst[i] = (uint32_t *) dev_alloc(ddev, bytes);
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        hipLaunchKernelGGL(fill_kernel, 1024, 256, 0, nullptr, src[i], n, 1000u + i);
    }
    PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    uint64_t *tcu = (uint64_t *) dev_alloc(dev, 64 * 8);
    unsigned *bad = (unsigned *) dev_alloc(ddev, 64);
    for (int it = 0; it < 6; it++) {
        const int set = it % 2;
        g.clear_ts(2 * Q);
        std::vector<Prog> progs(Q);
        std::vector<int>  qi, all;
        for (int i = 0; i < Q; i++) {
            progs[i].ts(g.tsa(2 * i));
            progs[i].copy((uint64_t) src[set * Q + i], (uint64_t) dst[set * Q + i], bytes);
            progs[i].ts(g.tsa(2 * i + 1));
            progs[i].fence(g.donea(i), 500 + it);
            qi.push_back(i);
            all.push_back(i);
        }
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
        for (int i = 0; i < Q; i++)
            hipLaunchKernelGGL(spin_kernel, 1, 1, 0, g.s2, g.done + i, 500u + it, tcu + i);
        g.post(qi, progs);
        PRIMUS_TURBO_CHECK(g.wait(all, 500 + it, 30), "bwcheck timeout");
        PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s2));
        const auto            t = g.read_ts(2 * Q);
        std::vector<uint64_t> c(Q);
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(c.data(), tcu, Q * 8, hipMemcpyDeviceToHost));
        uint64_t lo = ~0ull, hi_ts = 0, hi_cu = 0;
        for (int i = 0; i < Q; i++) {
            lo    = std::min(lo, t[2 * i]);
            hi_ts = std::max(hi_ts, t[2 * i + 1]);
            hi_cu = std::max(hi_cu, c[i]);
        }
        unsigned nbad = 0;
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(ddev));
        PRIMUS_TURBO_CHECK_HIP(hipMemset(bad, 0, 4));
        for (int i = 0; i < Q; i++)
            hipLaunchKernelGGL(check_kernel, 1024, 256, 0, nullptr, dst[set * Q + i], n,
                               1000u + set * Q + i, bad);
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&nbad, bad, 4, hipMemcpyDeviceToHost));
        const double ts_us = (hi_ts - lo) * g.tick_us, cu_us = ((double) hi_cu - lo) * g.tick_us;
        printf("RESULT "
               "{\"exp\":\"bwcheck\",\"gpu\":%d,\"dst\":%d,\"queues\":%d,\"mib_per_queue\":%.0f,"
               "\"iter\":%d,\"ts_span_us\":%.1f,\"cu_seen_fence_us\":%.1f,\"gbps_by_ts\":%.1f,"
               "\"gbps_by_fence\":%.1f,\"bad_words\":%u}\n",
               dev, dst_dev, Q, mib, it, ts_us, cu_us, Q * bytes / (ts_us * 1e3),
               Q * bytes / (cu_us * 1e3), nbad);
        // poison the destination for the next round that uses this set
        PRIMUS_TURBO_CHECK_HIP(hipSetDevice(ddev));
        for (int i = 0; i < Q; i++)
            PRIMUS_TURBO_CHECK_HIP(hipMemset(dst[set * Q + i], 0xab, bytes));
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }
}

// Multicast: one engine sends `mib` MiB to every peer in `peers` with one multicast packet per
// 64 MiB chunk vs one COPY_LINEAR per peer (same queue), and vs one queue per peer on separate
// engines. Engine time by timestamps, destinations checked.
void mcastbw(int dev, const std::vector<int> &peers, double mib) {
    Gpu              g(dev);
    const int        P     = (int) peers.size();
    const uint64_t   bytes = (uint64_t) (mib * (1 << 20)), n = bytes / 4;
    std::vector<int> engines;
    for (int i = 0; i < P; i++)
        engines.push_back((2 * i) % 16);
    g.open(engines);
    uint32_t *src = (uint32_t *) dev_alloc(dev, bytes);
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    hipLaunchKernelGGL(fill_kernel, 1024, 256, 0, nullptr, src, n, 77u);
    std::vector<uint32_t *> dst(P);
    std::vector<unsigned *> bad(P);
    for (int i = 0; i < P; i++) {
        enable_peer(dev, peers[i]);
        dst[i] = (uint32_t *) dev_alloc(peers[i], bytes);
        bad[i] = (unsigned *) dev_alloc(peers[i], 64);
    }
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    uint32_t seq = 0;
    for (int mode = 0; mode < 3; mode++) {
        std::vector<double> gbps;
        unsigned            nbad = 0;
        for (int it = 0; it < 5; it++) {
            for (int i = 0; i < P; i++) {
                PRIMUS_TURBO_CHECK_HIP(hipSetDevice(peers[i]));
                PRIMUS_TURBO_CHECK_HIP(hipMemset(dst[i], 0xab, bytes));
                PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
            }
            g.clear_ts(2 * P);
            ++seq;
            std::vector<Prog> progs(mode == 2 ? P : 1);
            std::vector<int>  qi, wait_idx;
            if (mode == 0) {
                progs[0].ts(g.tsa(0));
                for (uint64_t o = 0; o < bytes; o += kMaxCopyLinearBytes) {
                    std::vector<uint64_t> d;
                    for (int i = 0; i < P; i++)
                        d.push_back((uint64_t) dst[i] + o);
                    progs[0].copy_mcast(
                        (uint64_t) src + o, d,
                        (uint32_t) std::min<uint64_t>(bytes - o, kMaxCopyLinearBytes));
                }
            } else if (mode == 1) {
                progs[0].ts(g.tsa(0));
                for (int i = 0; i < P; i++)
                    progs[0].copy((uint64_t) src, (uint64_t) dst[i], bytes);
            }
            if (mode < 2) {
                progs[0].ts(g.tsa(1));
                progs[0].fence(g.donea(0), seq);
                qi       = {0};
                wait_idx = {0};
            } else {
                for (int i = 0; i < P; i++) {
                    progs[i].ts(g.tsa(2 * i));
                    progs[i].copy((uint64_t) src, (uint64_t) dst[i], bytes);
                    progs[i].ts(g.tsa(2 * i + 1));
                    progs[i].fence(g.donea(i), seq);
                    qi.push_back(i);
                    wait_idx.push_back(i);
                }
            }
            g.post(qi, progs);
            PRIMUS_TURBO_CHECK(g.wait(wait_idx, seq, 30), "mcastbw timeout");
            const int  nt = mode == 2 ? 2 * P : 2;
            const auto t  = g.read_ts(nt);
            uint64_t   lo = ~0ull, hi = 0;
            for (int k = 0; k < nt; k += 2) {
                lo = std::min(lo, t[k]);
                hi = std::max(hi, t[k + 1]);
            }
            gbps.push_back(P * bytes / ((hi - lo) * g.tick_us * 1e3));
            for (int i = 0; i < P; i++) {
                unsigned b = 0;
                PRIMUS_TURBO_CHECK_HIP(hipSetDevice(peers[i]));
                PRIMUS_TURBO_CHECK_HIP(hipMemset(bad[i], 0, 4));
                hipLaunchKernelGGL(check_kernel, 1024, 256, 0, nullptr, dst[i], n, 77u, bad[i]);
                PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&b, bad[i], 4, hipMemcpyDeviceToHost));
                nbad += b;
            }
        }
        static const char *names[] = {"multicast_one_queue", "copy_per_peer_one_queue",
                                      "copy_per_peer_queue_per_engine"};
        std::string        ps;
        for (int p : peers)
            ps += (ps.empty() ? "" : ",") + std::to_string(p);
        printf(
            "RESULT {\"exp\":\"mcastbw\",\"gpu\":%d,\"peers\":\"%s\",\"mib\":%.0f,\"mode\":\"%s\","
            "\"delivered_gbps\":%.1f,\"bad_words\":%u}\n",
            dev, ps.c_str(), mib, names[mode], median(gbps), nbad);
    }
}

// Small-message rate: Q queues on engines 0, 1, ..., each K copies of `bytes` (distinct offsets)
// to dst (local or a peer). Aggregate messages/s and GB/s by timestamps. Per message, `pkt`:
//   linear        COPY_LINEAR
//   ws            WAIT/SIGNAL copy, wait (already satisfied) + signal, system scope
//   w / s         only the wait / only the signal, system scope
//   s_dev / w_dev only the signal / only the wait, device scope
//   fence         COPY_LINEAR + FENCE (counter in local device memory)
//   fence_remote  COPY_LINEAR + FENCE into the destination GPU's memory
//   poll          COPY_LINEAR + POLL_REGMEM (already satisfied, local device memory)
void rate(int dev, int dst_dev, uint32_t bytes, int Q, int K, const std::string &pkt) {
    Gpu              g(dev);
    std::vector<int> engines;
    for (int i = 0; i < Q; i++)
        engines.push_back(i % 16);
    g.open(engines);
    const uint64_t span = (uint64_t) K * bytes;
    if (dst_dev >= 0)
        enable_peer(dev, dst_dev);
    uint64_t *words  = (uint64_t *) dev_alloc(dev, 4096); // words[0] == 0: the wait is satisfied
    uint64_t *rwords = (uint64_t *) dev_alloc(dst_dev >= 0 ? dst_dev : dev, 4096);
    std::vector<uint64_t> src(Q), dst(Q);
    for (int i = 0; i < Q; i++) {
        src[i] = (uint64_t) dev_alloc(dev, span);
        dst[i] = (uint64_t) dev_alloc(dst_dev >= 0 ? dst_dev : dev, span);
    }
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    std::vector<double> mps, gbps;
    for (int it = 0; it < 5; it++) {
        g.clear_ts(2 * Q);
        std::vector<Prog> progs(Q);
        std::vector<int>  qi;
        for (int i = 0; i < Q; i++) {
            progs[i].ts(g.tsa(2 * i));
            for (int k = 0; k < K; k++) {
                const uint64_t s = src[i] + (uint64_t) k * bytes, d = dst[i] + (uint64_t) k * bytes;
                const uint64_t w = (uint64_t) words, c = (uint64_t) (words + 8 + i);
                Prog          &p = progs[i];
                if (pkt == "linear")
                    p.copy(s, d, bytes);
                else if (pkt == "ws")
                    p.copy_ws(s, d, bytes, w, 0, c, ~0ull);
                else if (pkt == "w")
                    p.copy_ws(s, d, bytes, w, 0, 0, 0);
                else if (pkt == "s")
                    p.copy_ws(s, d, bytes, 0, 0, c, ~0ull);
                else if (pkt == "s_dev")
                    p.copy_ws(s, d, bytes, 0, 0, c, ~0ull, false, false, 2);
                else if (pkt == "w_dev")
                    p.copy_ws(s, d, bytes, w, 0, 0, 0, false, false, 3, 2);
                else if (pkt == "fence") {
                    p.copy(s, d, bytes);
                    p.fence((uint64_t) (words + 8 + i), k + 1);
                } else if (pkt == "fence_remote") {
                    p.copy(s, d, bytes);
                    p.fence((uint64_t) (rwords + 8 + i), k + 1);
                } else if (pkt == "poll") {
                    p.copy(s, d, bytes);
                    p.poll(w, 0, 3, 1);
                } else
                    PRIMUS_TURBO_ERROR("unknown packet ", pkt);
            }
            progs[i].ts(g.tsa(2 * i + 1));
            progs[i].fence(g.donea(i), 300 + it);
            qi.push_back(i);
        }
        g.post(qi, progs);
        PRIMUS_TURBO_CHECK(g.wait(qi, 300 + it, 30), "rate timeout");
        const auto t  = g.read_ts(2 * Q);
        uint64_t   lo = ~0ull, hi = 0;
        for (int i = 0; i < Q; i++) {
            lo = std::min(lo, t[2 * i]);
            hi = std::max(hi, t[2 * i + 1]);
        }
        const double us = (hi - lo) * g.tick_us;
        mps.push_back((double) Q * K / us);
        gbps.push_back((double) Q * K * bytes / (us * 1e3));
    }
    std::vector<uint64_t> cnt(Q);
    PRIMUS_TURBO_CHECK_HIP(hipMemcpy(cnt.data(), words + 8, Q * 8, hipMemcpyDeviceToHost));
    printf("RESULT {\"exp\":\"rate\",\"gpu\":%d,\"dst\":%d,\"bytes\":%u,\"queues\":%d,\"k\":%d,"
           "\"packet\":\"%s\",\"mmsg_per_s\":%.2f,\"gbps\":%.1f,\"signal_count_q0\":%llu}\n",
           dev, dst_dev, bytes, Q, K, pkt.c_str(), median(mps), median(gbps),
           (unsigned long long) cnt[0]);
}

// SDMA <-> SDMA ping-pong across two GPUs, no CU: queue A (GPU a) and queue B (GPU b) are both
// pre-posted with N rounds. Round i: A writes `bytes` into b's memory, then a 64-bit signal into
// b's flag (WAIT/SIGNAL copy, or COPY + FENCE); B waits for it (POLL on its local memory), sends
// the same back; A waits. A's timestamps give the round trip. remote_poll: B instead polls a
// flag in a's memory (the flag lives on the writer's side).
void pingpong(int a, int b, uint32_t bytes, int N, bool fused, bool remote_poll) {
    Gpu ga(a), gb(b);
    ga.open({0});
    gb.open({0});
    enable_peer(a, b);
    enable_peer(b, a);
    uint64_t *fa = (uint64_t *) dev_alloc(a, 4096), *fb = (uint64_t *) dev_alloc(b, 4096);
    uint64_t  da = (uint64_t) dev_alloc(a, bytes), db = (uint64_t) dev_alloc(b, bytes);
    uint64_t  sa = (uint64_t) dev_alloc(a, bytes), sb = (uint64_t) dev_alloc(b, bytes);
    // flag B waits on: in b's memory (A writes remotely), or in a's (A writes locally, B polls
    // remotely). Likewise for A.
    uint64_t *wait_b = remote_poll ? fa + 1 : fb, *wait_a = remote_poll ? fb + 1 : fa;
    Prog      pa, pb;
    auto      send = [&](Prog &p, uint64_t src, uint64_t dst, uint64_t *flag, uint64_t v) {
        if (fused) {
            // signal: flag -= -1 (rounds count up)
            p.copy_ws(src, dst, bytes, 0, 0, (uint64_t) flag, ~0ull);
        } else {
            p.copy(src, dst, bytes);
            p.fence64((uint64_t) flag, v);
        }
    };
    auto wait64 = [&](Prog &p, uint64_t *flag, uint64_t v) {
        // POLL_REGMEM on the low dword (rounds < 2^32)
        p.poll((uint64_t) flag, (uint32_t) v, 3, 1);
    };
    pa.ts(ga.tsa(0));
    for (int i = 1; i <= N; i++) {
        send(pa, sa, db, wait_b, i);
        wait64(pa, wait_a, i);
        pa.ts(ga.tsa(i));
    }
    pa.fence(ga.donea(0), 1);
    for (int i = 1; i <= N; i++) {
        wait64(pb, wait_b, i);
        send(pb, sb, da, wait_a, i);
    }
    pb.fence(gb.donea(0), 1);
    gb.post({0}, {pb});
    ga.post({0}, {pa});
    const bool          ok = ga.wait({0}, 1, 10) && gb.wait({0}, 1, 10);
    const auto          t  = ga.read_ts(N + 1);
    std::vector<double> rt;
    for (int i = 2; i <= N; i++)
        rt.push_back((t[i] - t[i - 1]) * ga.tick_us);
    printf("RESULT "
           "{\"exp\":\"pingpong\",\"a\":%d,\"b\":%d,\"bytes\":%u,\"rounds\":%d,\"signal\":\"%s\","
           "\"flag_side\":\"%s\",\"ok\":%s,\"round_trip_us_median\":%.3f,\"min\":%.3f}\n",
           a, b, bytes, N, fused ? "copy_waitsignal" : "copy+fence64",
           remote_poll ? "writer_remote_poll" : "reader_local_poll", ok ? "true" : "false",
           median(rt), rt.empty() ? 0.0 : *std::min_element(rt.begin(), rt.end()));
    if (!ok)
        std::_Exit(3);
}

// Background load for interference runs: queues on `engines` copy `mib` MiB chunks to dst
// (local or peers, round-robin) back to back for `seconds`; prints the achieved bandwidth.
void load(int dev, const std::vector<int> &dsts, const std::vector<int> &engines, double mib,
          double seconds) {
    Gpu g(dev);
    g.open(engines);
    const int             Q     = (int) engines.size();
    const uint64_t        bytes = (uint64_t) (mib * (1 << 20));
    std::vector<uint64_t> src(Q), dst(Q);
    for (int i = 0; i < Q; i++) {
        src[i]       = (uint64_t) dev_alloc(dev, bytes);
        const int dd = dsts[i % dsts.size()];
        if (dd >= 0)
            enable_peer(dev, dd);
        dst[i] = (uint64_t) dev_alloc(dd >= 0 ? dd : dev, bytes);
    }
    printf("LOAD_READY\n");
    fflush(stdout);
    const auto       t0    = std::chrono::steady_clock::now();
    uint32_t         seq   = 0;
    uint64_t         moved = 0;
    std::vector<int> all(Q);
    for (int i = 0; i < Q; i++)
        all[i] = i;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        ++seq;
        std::vector<Prog> progs(Q);
        for (int i = 0; i < Q; i++) {
            for (int r = 0; r < 8; r++)
                progs[i].copy(src[i], dst[i], bytes);
            progs[i].fence(g.donea(i), seq);
        }
        g.post(all, progs);
        PRIMUS_TURBO_CHECK(g.wait(all, seq, 30), "load timeout");
        moved += 8ull * Q * bytes;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("RESULT {\"exp\":\"load\",\"gpu\":%d,\"queues\":%d,\"seconds\":%.2f,\"gbps\":%.1f}\n",
           dev, Q, s, moved / s / 1e9);
}

// Granularity on one queue: K back-to-back copies of `size` bytes between two timestamps (engine
// time per copy), and one copy + timestamp from the doorbell (latency).
void gran(int dev, int dst_dev, int engine) {
    Gpu g(dev);
    g.open({engine});
    const uint64_t maxb = 64ull << 20;
    const uint64_t src  = (uint64_t) dev_alloc(dev, maxb);
    uint64_t       dst;
    if (dst_dev >= 0) {
        enable_peer(dev, dst_dev);
        dst = (uint64_t) dev_alloc(dst_dev, maxb);
    } else {
        dst = (uint64_t) dev_alloc(dev, maxb);
    }
    uint32_t seq = 0;
    for (uint64_t size = 64; size <= maxb; size *= 4) {
        const int K = (int) std::max<uint64_t>(1, std::min<uint64_t>(512, (256ull << 20) / size));
        std::vector<double> per, lat;
        for (int it = 0; it < 6; it++) {
            g.clear_ts(4);
            Prog p;
            p.ts(g.tsa(0));
            for (int k = 0; k < K; k++)
                p.copy(src + (k * size) % maxb, dst + (k * size) % maxb,
                       std::min<uint64_t>(size, maxb));
            p.ts(g.tsa(1));
            p.fence(g.donea(0), ++seq);
            g.post({0}, {p});
            PRIMUS_TURBO_CHECK(g.wait({0}, seq, 20), "gran timeout");
            auto t = g.read_ts(2);
            per.push_back((t[1] - t[0]) * g.tick_us / K);
            Prog p2;
            p2.copy(src, dst, size);
            p2.ts(g.tsa(2));
            p2.fence(g.donea(0), ++seq);
            const auto db = g.post({0}, {p2});
            PRIMUS_TURBO_CHECK(g.wait({0}, seq, 20), "gran timeout");
            t = g.read_ts(3);
            lat.push_back(((double) t[2] - (double) db[0]) * g.tick_us);
        }
        printf(
            "RESULT {\"exp\":\"gran\",\"gpu\":%d,\"dst\":%d,\"engine\":%d,\"bytes\":%llu,\"k\":%d,"
            "\"us_per_copy\":%.4f,\"gbps\":%.1f,\"db_to_done_us\":%.3f}\n",
            dev, dst_dev, engine, (unsigned long long) size, K, median(per),
            size / (median(per) * 1e3), median(lat));
    }
}

// Posting mechanisms on one engine:
//  - engine time per packet: K timestamps back to back (no doorbells in between)
//  - doorbell-to-execution latency of a device post (timestamp - t_db), 1 and 16 dwords
//  - K posts each with its own doorbell from one kernel vs one post with one doorbell
//  - wptr only (no doorbell): does the engine pick it up, and when?
//  - host posting (ring in host memory): host round trip from doorbell to the done word, vs a
//    device-ring queue posted by a kernel (host round trip of the same program)
void post(int dev, int engine) {
    Gpu      g(dev);
    uint32_t seq = 0;
    g.open({engine});
    {
        std::vector<double> per;
        for (int it = 0; it < 6; it++) {
            const int K = 256;
            g.clear_ts(K + 1);
            Prog p;
            for (int k = 0; k < K; k++)
                p.ts(g.tsa(k));
            p.fence(g.donea(0), ++seq);
            g.post({0}, {p});
            PRIMUS_TURBO_CHECK(g.wait({0}, seq), "timeout");
            const auto t = g.read_ts(K);
            per.push_back((t[K - 1] - t[0]) * g.tick_us / (K - 1));
        }
        printf("RESULT {\"exp\":\"post\",\"what\":\"engine_us_per_timestamp_packet\",\"engine\":%d,"
               "\"us\":%.4f}\n",
               engine, median(per));
    }
    for (int pad : {0, 1024}) {
        std::vector<double> lat;
        for (int it = 0; it < 20; it++) {
            g.clear_ts(2);
            Prog p;
            p.nop(pad);
            p.ts(g.tsa(0));
            p.fence(g.donea(0), ++seq);
            const auto db = g.post({0}, {p});
            PRIMUS_TURBO_CHECK(g.wait({0}, seq), "timeout");
            lat.push_back(((double) g.read_ts(1)[0] - (double) db[0]) * g.tick_us);
        }
        printf("RESULT {\"exp\":\"post\",\"what\":\"device_post_db_to_ts_us\",\"engine\":%d,"
               "\"nop_dwords_before\":%d,\"median\":%.3f,\"min\":%.3f}\n",
               engine, pad, median(lat), *std::min_element(lat.begin(), lat.end()));
    }
    {
        // K timestamps in one post: engine span from the first to the last (rtt has the same with
        // K doorbells).
        const int           K = 64;
        std::vector<double> span;
        for (int it = 0; it < 6; it++) {
            g.clear_ts(K);
            Prog p;
            for (int k = 0; k < K; k++)
                p.ts(g.tsa(k));
            p.fence(g.donea(0), ++seq);
            g.post({0}, {p});
            PRIMUS_TURBO_CHECK(g.wait({0}, seq), "timeout");
            const auto t = g.read_ts(K);
            span.push_back((t[K - 1] - t[0]) * g.tick_us);
        }
        printf("RESULT {\"exp\":\"post\",\"what\":\"one_post_one_doorbell\",\"k\":%d,"
               "\"engine_span_us\":%.3f}\n",
               K, median(span));
    }
    {
        // wptr only.
        g.clear_ts(1);
        Prog p;
        p.ts(g.tsa(0));
        p.fence(g.donea(0), ++seq);
        const auto   db = g.post({0}, {p}, {}, false);
        const auto   t0 = std::chrono::steady_clock::now();
        const bool   ok = g.wait({0}, seq, 3);
        const double host_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        double us = -1;
        if (ok)
            us = ((double) g.read_ts(1)[0] - (double) db[0]) * g.tick_us;
        printf("RESULT {\"exp\":\"post\",\"what\":\"wptr_only_no_doorbell\",\"executed\":%s,"
               "\"wptr_to_ts_us\":%.1f,\"host_wait_ms\":%.1f}\n",
               ok ? "true" : "false", us, host_ms);
        if (!ok) { // ring the doorbell so the queue is consistent for what follows
            __atomic_store_n(g.qs[0]->dq.doorbell, g.qs[0]->w, __ATOMIC_RELEASE);
            PRIMUS_TURBO_CHECK(g.wait({0}, seq), "timeout after the late doorbell");
        }
    }
    {
        // Host round trip: device-posted (kernel launch included) vs host-posted, same program.
        std::vector<double> dev_rt, host_rt;
        for (int it = 0; it < 20; it++) {
            Prog p;
            p.fence(g.donea(0), ++seq);
            const auto t0 = std::chrono::steady_clock::now();
            g.post({0}, {p});
            PRIMUS_TURBO_CHECK(g.wait({0}, seq), "timeout");
            dev_rt.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                    .count());
        }
        Gpu h(dev);
        h.open({engine}, true);
        uint32_t hs = 0;
        for (int it = 0; it < 200; it++) {
            Prog p;
            p.fence(h.donea(0), ++hs);
            const auto t0 = std::chrono::steady_clock::now();
            h.qs[0]->host_post(p);
            PRIMUS_TURBO_CHECK(h.wait({0}, hs), "timeout");
            host_rt.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                    .count());
        }
        // Host posting into a device-ring queue is not possible (uncached device memory is not
        // host-mapped here); host-ring + host doorbell is ROCr's blit path.
        printf(
            "RESULT {\"exp\":\"post\",\"what\":\"host_round_trip_us\",\"device_post_incl_launch\":"
            "%.2f,\"host_post_host_ring\":%.2f,\"host_post_host_ring_min\":%.2f}\n",
            median(dev_rt), median(host_rt), *std::min_element(host_rt.begin(), host_rt.end()));
        // Host-ring queue, wptr only.
        Prog p;
        p.fence(h.donea(0), ++hs);
        const auto t0 = std::chrono::steady_clock::now();
        h.qs[0]->host_post(p, false);
        const bool   ok = h.wait({0}, hs, 3);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        printf("RESULT {\"exp\":\"post\",\"what\":\"host_ring_wptr_only_no_doorbell\",\"executed\":"
               "%s,\"host_wait_ms\":%.2f}\n",
               ok ? "true" : "false", ms);
        if (!ok) {
            __atomic_store_n(h.qs[0]->dq.doorbell, h.qs[0]->w, __ATOMIC_RELEASE);
            PRIMUS_TURBO_CHECK(h.wait({0}, hs), "timeout after the late doorbell");
        }
    }
}

// Device round trip (one kernel posts and spins on the fence word) for ring in device / host
// memory and the fence word in host / device memory; device-posted doorbell-to-timestamp for the
// host ring; K doorbells from one kernel vs one.
void rtt(int dev, int engine) {
    for (int host_ring = 0; host_ring < 2; host_ring++) {
        Gpu g(dev);
        g.open({engine}, host_ring);
        uint32_t *done_dev = (uint32_t *) dev_alloc(dev, 4096, true);
        uint64_t *r        = (uint64_t *) dev_alloc(dev, 8 * 512);
        uint32_t  base     = 0;
        for (int done_host = 0; done_host < 2; done_host++) {
            uint32_t *done = done_host ? g.done + 100 : done_dev;
            Prog      p;
            p.fence((uint64_t) done, 0);
            uint32_t *dp = (uint32_t *) dev_alloc(dev, 4096);
            PRIMUS_TURBO_CHECK_HIP(
                hipMemcpy(dp, p.dw.data(), p.dw.size() * 4, hipMemcpyHostToDevice));
            const int iters = 200;
            hipLaunchKernelGGL(rtt_kernel, 1, 1, 0, g.s, g.dq, dp, (uint32_t) p.dw.size(), done,
                               iters, r, base);
            PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s));
            base += iters;
            std::vector<uint64_t> h(iters);
            PRIMUS_TURBO_CHECK_HIP(hipMemcpy(h.data(), r, iters * 8, hipMemcpyDeviceToHost));
            std::vector<double> us;
            for (int i = 10; i < iters; i++)
                us.push_back(h[i] * g.tick_us);
            printf("RESULT {\"exp\":\"rtt\",\"engine\":%d,\"ring\":\"%s\",\"fence_word\":\"%s\","
                   "\"device_round_trip_us_median\":%.3f,\"min\":%.3f}\n",
                   engine, host_ring ? "host" : "dev", done_host ? "host" : "device_uncached",
                   median(us), *std::min_element(us.begin(), us.end()));
        }
        // doorbell -> first timestamp, device post
        std::vector<double> lat;
        for (int it = 0; it < 20; it++) {
            g.clear_ts(1);
            Prog p;
            p.ts(g.tsa(0));
            p.fence(g.donea(0), 1000 + it);
            const auto db = g.post({0}, {p});
            PRIMUS_TURBO_CHECK(g.wait({0}, 1000 + it), "timeout");
            lat.push_back(((double) g.read_ts(1)[0] - (double) db[0]) * g.tick_us);
        }
        printf("RESULT {\"exp\":\"rtt\",\"what\":\"device_post_db_to_ts_us\",\"ring\":\"%s\","
               "\"median\":%.3f}\n",
               host_ring ? "host" : "dev", median(lat));
        // K doorbells in one kernel
        const int K = 64;
        for (int it = 0; it < 4; it++) {
            g.clear_ts(K);
            hipLaunchKernelGGL(multi_db_kernel, 1, 1, 0, g.s, g.dq, g.tsa(0), K, g.donea(1),
                               (uint32_t) (it + 1));
            PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s));
            PRIMUS_TURBO_CHECK(g.wait({1}, it + 1), "timeout");
            const auto t = g.read_ts(K);
            if (it == 3)
                printf(
                    "RESULT {\"exp\":\"rtt\",\"what\":\"k_doorbells_one_kernel\",\"ring\":\"%s\","
                    "\"k\":%d,\"engine_span_us\":%.3f}\n",
                    host_ring ? "host" : "dev", K, (t[K - 1] - t[0]) * g.tick_us);
        }
    }
}

// POLL_REGMEM reaction: the engine polls a flag in device memory a CU stores after ~50 us; the
// timestamp after the poll minus the CU's clock at the store, per poll interval. Also flag in
// host memory.
void poll(int dev, int engine) {
    Gpu g(dev);
    g.open({engine});
    uint32_t *flag_dev = (uint32_t *) dev_alloc(dev, 4096);
    uint32_t *flag_unc = (uint32_t *) dev_alloc(dev, 4096, true);
    uint64_t *tstore   = (uint64_t *) dev_alloc(dev, 64);
    uint32_t  seq      = 0;
    uint32_t  flagv    = 0;
    for (int where = 0; where < 2; where++) {
        uint32_t *flag = where ? flag_unc : flag_dev;
        for (uint32_t interval : {0x1u, 0x10u, 0x100u, 0x1000u}) {
            std::vector<double> lat;
            for (int it = 0; it < 15; it++) {
                ++flagv;
                g.clear_ts(1);
                Prog p;
                p.poll((uint64_t) flag, flagv, 3, interval);
                p.ts(g.tsa(0));
                p.fence(g.donea(0), ++seq);
                g.post({0}, {p});
                hipLaunchKernelGGL(set_flag_kernel, 1, 1, 0, g.s, flag, flagv, 5000, tstore);
                PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s));
                PRIMUS_TURBO_CHECK(g.wait({0}, seq), "poll timeout");
                uint64_t t;
                PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&t, tstore, 8, hipMemcpyDeviceToHost));
                lat.push_back(((double) g.read_ts(1)[0] - (double) t) * g.tick_us);
            }
            printf("RESULT {\"exp\":\"poll\",\"engine\":%d,\"flag\":\"%s\",\"interval\":%u,"
                   "\"store_to_ts_us_median\":%.3f,\"min\":%.3f,\"max\":%.3f}\n",
                   engine, where ? "device_uncached" : "device_cached", interval, median(lat),
                   *std::min_element(lat.begin(), lat.end()),
                   *std::max_element(lat.begin(), lat.end()));
        }
    }
}

// Head-of-line blocking: `npoll` queues on engine ea poll a flag nobody sets for 2 ms (in this
// GPU's memory, or in GPU flag_gpu's); queues B (engine eb) and C (engine ec) each run TS, a 4 MiB
// local copy, TS, posted after the pollers. Then a CU sets the flag. Reports when B and C started
// and finished relative to their post, and how long after the flag the pollers finished.
// ea == eb: a queue on the pollers' engine.
void hol(int dev, int ea, int eb, int ec, uint32_t interval, int flag_gpu, int npoll) {
    Gpu              g(dev);
    std::vector<int> engines(npoll, ea);
    engines.push_back(eb);
    engines.push_back(ec);
    g.open(engines);
    if (flag_gpu >= 0)
        enable_peer(dev, flag_gpu);
    uint32_t      *flag  = (uint32_t *) dev_alloc(flag_gpu >= 0 ? flag_gpu : dev, 4096);
    const uint64_t bytes = 4ull << 20;
    uint64_t       src = (uint64_t) dev_alloc(dev, bytes), dst = (uint64_t) dev_alloc(dev, bytes);
    uint64_t      *tstore = (uint64_t *) dev_alloc(dev, 64);
    g.clear_ts(64);
    std::vector<Prog> pollers(npoll);
    std::vector<int>  pq, all;
    for (int i = 0; i < npoll; i++) {
        pollers[i].poll((uint64_t) flag, 1, 3, interval);
        pollers[i].ts(g.tsa(10 + i));
        pollers[i].fence(g.donea(10 + i), 1);
        pq.push_back(i);
        all.push_back(10 + i);
    }
    Prog b, c;
    for (int k = 0; k < 2; k++) {
        Prog &p = k ? c : b;
        p.ts(g.tsa(2 + 2 * k));
        p.copy(src, dst, bytes);
        p.ts(g.tsa(3 + 2 * k));
        p.fence(g.donea(1 + k), 1);
    }
    all.push_back(1);
    all.push_back(2);
    g.post(pq, pollers);
    const auto tb = g.post({npoll, npoll + 1}, {b, c}, {2000, 2000});
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    hipLaunchKernelGGL(set_flag_kernel, 1, 1, 0, g.s, flag, 1u, 200000ull, tstore);
    PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s));
    const bool ok = g.wait(all, 1, 10);
    const auto t  = g.read_ts(10 + npoll);
    uint64_t   ts, last_poll = 0;
    PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&ts, tstore, 8, hipMemcpyDeviceToHost));
    for (int i = 0; i < npoll; i++)
        last_poll = std::max(last_poll, t[10 + i]);
    auto us = [&](uint64_t x, uint64_t ref) { return ((double) x - (double) ref) * g.tick_us; };
    printf("RESULT {\"exp\":\"hol\",\"pollers\":%d,\"engines\":[%d,%d,%d],\"flag_gpu\":%d,"
           "\"interval\":%u,\"ok\":%s,\"flag_set_after_b_post_us\":%.1f,"
           "\"last_poller_done_after_flag_us\":%.1f,\"b_start_after_post_us\":%.1f,"
           "\"b_end_after_post_us\":%.1f,\"c_start_after_post_us\":%.1f,\"c_end_after_post_us\":%."
           "1f}\n",
           npoll, ea, eb, ec, flag_gpu, interval, ok ? "true" : "false", us(ts, tb[0]),
           us(last_poll, ts), us(t[2], tb[0]), us(t[3], tb[0]), us(t[4], tb[1]), us(t[5], tb[1]));
}

// COND_EXE: [COND_EXE(word == 1, next 3 dwords), TS a, TS b] with word = 1 and word = 0.
void condexe(int dev, int engine) {
    Gpu       g(dev);
    uint32_t *word = (uint32_t *) dev_alloc(dev, 4096);
    g.open({engine});
    for (uint32_t v : {1u, 0u}) {
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(word, &v, 4, hipMemcpyHostToDevice));
        g.clear_ts(2);
        Prog p;
        p.cond_exe((uint64_t) word, 1, 3);
        p.ts(g.tsa(0));
        p.ts(g.tsa(1));
        p.fence(g.donea(0), v + 10);
        g.post({0}, {p});
        const bool ok = g.wait({0}, v + 10, 3);
        const auto t  = g.read_ts(2);
        printf("RESULT {\"exp\":\"condexe\",\"word\":%u,\"completed\":%s,\"guarded_ts_written\":%s,"
               "\"next_ts_written\":%s}\n",
               v, ok ? "true" : "false", t[0] ? "true" : "false", t[1] ? "true" : "false");
    }
}

// Queue creation and destruction cost (host), `n` queues on engines 0..n-1 mod 16.
void qcost(int dev, int n) {
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    const uint32_t node = kfd_node_of(dev);
    for (int round = 0; round < 3; round++) {
        std::vector<std::unique_ptr<ProbeQueue>> qs;
        const auto                               t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++)
            qs.emplace_back(new ProbeQueue(node, i % 16, false));
        const auto t1 = std::chrono::steady_clock::now();
        qs.clear();
        const auto t2 = std::chrono::steady_clock::now();
        printf("RESULT {\"exp\":\"qcost\",\"queues\":%d,\"create_us_per_queue\":%.1f,"
               "\"destroy_us_per_queue\":%.1f}\n",
               n, std::chrono::duration<double, std::micro>(t1 - t0).count() / n,
               std::chrono::duration<double, std::micro>(t2 - t1).count() / n);
    }
}

// Queue capacity: how many SDMA_BY_ENG_ID queues one engine (`engine`) takes, then how many the
// whole GPU takes (engines round-robin). warm != 0: a hipMemcpy D2D first (with
// HSA_ENABLE_SDMA=1 ROCr then creates its own SDMA queues from the same per-GPU pool).
void qcap(int dev, int engine, int warm) {
    PRIMUS_TURBO_CHECK_HIP(hipSetDevice(dev));
    std::unique_ptr<ProbeQueue> early;
    if (warm == 2) { // one queue of ours before ROCr's first copy; does it still work after?
        early.reset(new ProbeQueue(kfd_node_of(dev), 15, false));
        printf("INFO early queue created on engine 15\n");
    }
    if (warm) {
        void *a = dev_alloc(dev, 64 << 20), *b = dev_alloc(dev, 64 << 20);
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(b, a, 64 << 20, hipMemcpyDeviceToDevice));
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(dev_alloc(dev + 1, 64 << 20), a, 64 << 20, hipMemcpyDeviceToDevice));
        PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    }
    if (early) {
        uint32_t *done;
        uint64_t *ts = (uint64_t *) dev_alloc(dev, 4096);
        PRIMUS_TURBO_CHECK_HIP(hipHostMalloc((void **) &done, 4096, hipHostMallocCoherent));
        *done = 0;
        Prog p;
        p.ts((uint64_t) ts);
        p.fence((uint64_t) done, 9);
        const uint64_t        mask = kRingBytes / 4 - 1, s = early->w / 4;
        std::vector<uint32_t> h(p.dw);
        for (size_t i = 0; i < h.size(); i++)
            PRIMUS_TURBO_CHECK_HIP(
                hipMemcpy(early->ring + ((s + i) & mask), &h[i], 4, hipMemcpyHostToDevice));
        early->w = (s + h.size()) * 4;
        __atomic_store_n(early->dq.wptr, early->w, __ATOMIC_RELEASE);
        __atomic_store_n(early->dq.doorbell, early->w, __ATOMIC_RELEASE);
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != 9 &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) {
        }
        printf("INFO early queue still executes after ROCr copies: %s\n",
               *done == 9 ? "true" : "false");
    }
    const uint32_t                           node = kfd_node_of(dev);
    std::vector<std::unique_ptr<ProbeQueue>> held;
    int                                      one = 0;
    for (; one < 16; one++) {
        try {
            held.emplace_back(new ProbeQueue(node, engine, false));
        } catch (const std::exception &e) {
            printf("INFO queue %d on engine %d: %s\n", one, engine, e.what());
            break;
        }
    }
    held.clear();
    std::vector<int> per(16, 0);
    int              total = 0;
    for (int round = 0; round < 8; round++)
        for (int e = 0; e < 16; e++) {
            try {
                held.emplace_back(new ProbeQueue(node, e, false));
                per[e]++;
                total++;
            } catch (...) {
            }
        }
    std::string ps;
    for (int e = 0; e < 16; e++)
        ps += (e ? "," : "") + std::to_string(per[e]);
    printf("RESULT {\"exp\":\"qcap\",\"gpu\":%d,\"hsa_enable_sdma\":\"%s\",\"warm\":%d,"
           "\"queues_on_engine_%d\":%d,\"queues_total\":%d,\"per_engine\":\"%s\"}\n",
           dev, getenv("HSA_ENABLE_SDMA") ? getenv("HSA_ENABLE_SDMA") : "unset", warm, engine, one,
           total, ps.c_str());
}

// Ring wrap: `posts` device posts on one queue (4 MiB ring), post i = m_i copies of 4 KiB (m_i
// varies so that packets straddle the ring end) + FENCE i; the host waits for each fence. The
// copies fill a 64 MiB destination from a patterned source; the destination is checked at the
// end and the ring position reported.
void wrap(int dev, int posts) {
    Gpu g(dev);
    g.open({0});
    const uint64_t bytes = 64ull << 20, n = bytes / 4, chunk = 4096, chunks = bytes / chunk;
    uint32_t *src = (uint32_t *) dev_alloc(dev, bytes), *dst = (uint32_t *) dev_alloc(dev, bytes);
    unsigned *bad = (unsigned *) dev_alloc(dev, 64);
    hipLaunchKernelGGL(fill_kernel, 1024, 256, 0, nullptr, src, n, 5u);
    PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
    uint64_t next = 0, dwords = 0;
    for (int i = 1; i <= posts; i++) {
        const int m = 1000 + (i * 37) % 997;
        Prog      p;
        for (int k = 0; k < m; k++, next = (next + 1) % chunks)
            p.copy((uint64_t) src + next * chunk, (uint64_t) dst + next * chunk, chunk);
        p.fence(g.donea(0), i);
        dwords += p.dw.size();
        g.post({0}, {p});
        PRIMUS_TURBO_CHECK(g.wait({0}, i, 5), "wrap timeout at post ", i);
    }
    PRIMUS_TURBO_CHECK_HIP(hipMemset(bad, 0, 4));
    hipLaunchKernelGGL(check_kernel, 1024, 256, 0, nullptr, dst, n, 5u, bad);
    unsigned nbad = 0;
    PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&nbad, bad, 4, hipMemcpyDeviceToHost));
    printf("RESULT {\"exp\":\"wrap\",\"posts\":%d,\"ring_bytes\":%llu,\"bytes_posted\":%llu,"
           "\"ring_wraps\":%.2f,\"bad_words\":%u}\n",
           posts, (unsigned long long) kRingBytes, (unsigned long long) dwords * 4,
           dwords * 4.0 / kRingBytes, nbad);
}

// Packets the current Zero code does not use, each in its own run (an unsupported encoding can
// fault the queue): the result says whether the program completed and did what it should.
void newpkt(int dev, int engine, const std::string &test) {
    Gpu g(dev);
    g.open({engine});
    const uint32_t       bytes = 1 << 20;
    uint8_t             *src   = (uint8_t *) dev_alloc(dev, bytes);
    uint8_t             *dst   = (uint8_t *) dev_alloc(dev, bytes);
    uint8_t             *dst2  = (uint8_t *) dev_alloc(dev, bytes);
    uint64_t            *words = (uint64_t *) dev_alloc(dev, 4096);
    uint64_t            *tset  = (uint64_t *) dev_alloc(dev, 64);
    std::vector<uint8_t> pat(bytes);
    for (uint32_t i = 0; i < bytes; i++)
        pat[i] = (uint8_t) (i * 7 + 3);
    PRIMUS_TURBO_CHECK_HIP(hipMemcpy(src, pat.data(), bytes, hipMemcpyHostToDevice));
    auto check = [&](uint8_t *d) {
        std::vector<uint8_t> h(bytes);
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(h.data(), d, bytes, hipMemcpyDeviceToHost));
        return h == pat;
    };
    g.clear_ts(4);
    Prog p;
    bool deferred_set = false;
    if (test == "ts64") {
        p.fence64((uint64_t) words, 0x1122334455667788ull);
    } else if (test == "ws") {
        // wait words[0] == 5 (set by a CU 100 us later), copy, words[1] -= -1 (i.e. += 1)
        p.ts(g.tsa(0));
        p.copy_ws((uint64_t) src, (uint64_t) dst, bytes, (uint64_t) words, 5,
                  (uint64_t) (words + 1), ~0ull);
        p.ts(g.tsa(1));
        deferred_set = true;
    } else if (test == "wsind") {
        // indirect src / dst: words[2] holds src, words[3] holds dst; no wait, signal words[1]
        const uint64_t a[2] = {(uint64_t) src, (uint64_t) dst};
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(words + 2, a, 16, hipMemcpyHostToDevice));
        p.copy_ws((uint64_t) (words + 2), (uint64_t) (words + 3), bytes, 0, 0,
                  (uint64_t) (words + 1), ~0ull, true, true);
    } else if (test == "ib") {
        // an indirect buffer in device memory holding [TS ts[0]]
        Prog ib;
        ib.ts(g.tsa(0));
        ib.nop(5); // 8 dwords
        uint32_t *ibm = (uint32_t *) dev_alloc(dev, 4096);
        PRIMUS_TURBO_CHECK_HIP(
            hipMemcpy(ibm, ib.dw.data(), ib.dw.size() * 4, hipMemcpyHostToDevice));
        while ((g.qs[0]->w / 4 + p.dw.size() + 6) % 8)
            p.nop();
        p.indirect((uint64_t) ibm, (uint32_t) ib.dw.size());
        p.ts(g.tsa(1));
    } else if (test == "mcast") {
        p.copy_mcast((uint64_t) src, {(uint64_t) dst, (uint64_t) dst2}, bytes);
    } else {
        PRIMUS_TURBO_ERROR("unknown test ", test);
    }
    p.fence(g.donea(0), 77);
    g.post({0}, {p});
    if (deferred_set) {
        hipLaunchKernelGGL(set_flag64_kernel, 1, 1, 0, g.s, words, 5ull, 10000ull, tset);
        PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s));
    }
    const bool            ok = g.wait({0}, 77, 3);
    std::vector<uint64_t> w(4);
    PRIMUS_TURBO_CHECK_HIP(hipMemcpy(w.data(), words, 32, hipMemcpyDeviceToHost));
    const auto  t = g.read_ts(2);
    std::string detail;
    if (test == "ts64")
        detail = std::string("\"word_ok\":") + (w[0] == 0x1122334455667788ull ? "true" : "false");
    else if (test == "ws" || test == "wsind") {
        uint64_t ts_set = 0;
        PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&ts_set, tset, 8, hipMemcpyDeviceToHost));
        detail = std::string("\"copy_ok\":") + (check(dst) ? "true" : "false") +
                 ",\"signal_word\":" + std::to_string((long long) w[1]);
        if (test == "ws")
            detail += ",\"copy_end_after_flag_us\":" +
                      std::to_string(((double) t[1] - (double) ts_set) * g.tick_us) +
                      ",\"waited\":" + (t[1] > ts_set ? "true" : "false");
    } else if (test == "ib")
        detail = std::string("\"ib_ts_written\":") + (t[0] ? "true" : "false") +
                 ",\"after_ts_written\":" + (t[1] ? "true" : "false");
    else if (test == "mcast")
        detail = std::string("\"dst1_ok\":") + (check(dst) ? "true" : "false") +
                 ",\"dst2_ok\":" + (check(dst2) ? "true" : "false");
    printf("RESULT {\"exp\":\"newpkt\",\"test\":\"%s\",\"engine\":%d,\"completed\":%s,%s}\n",
           test.c_str(), engine, ok ? "true" : "false", detail.c_str());
    if (!ok) {
        printf("WARN: program did not complete; queue left as is (rptr %llu, w %llu)\n",
               (unsigned long long) __atomic_load_n(g.qs[0]->dq.rptr, __ATOMIC_ACQUIRE),
               (unsigned long long) g.qs[0]->w);
        fflush(stdout);
        std::_Exit(3);
    }
}

__global__ void stamp_kernel(uint64_t *t) {
    if (threadIdx.x == 0)
        *t = wall_clock64();
}

// Stream memory wait (command processor, no CU): a stream waits for flag >= v with
// hipStreamWaitValue64, then runs stamp_kernel. The flag is set ~200 us later by a CU kernel on
// another stream, or by an engine (FENCE_64B posted after a 200 us delay). Reports flag write ->
// gated kernel start, both on the 100 MHz clock.
void streamwait(int dev, int engine) {
    Gpu g(dev);
    g.open({engine});
    uint64_t   *flag   = (uint64_t *) dev_alloc(dev, 4096, true);
    uint64_t   *tstore = (uint64_t *) dev_alloc(dev, 64);
    uint64_t   *tstamp = (uint64_t *) dev_alloc(dev, 64);
    hipStream_t sw;
    PRIMUS_TURBO_CHECK_HIP(hipStreamCreateWithFlags(&sw, hipStreamNonBlocking));
    uint64_t v = 0, seq = 0;
    for (int producer = 0; producer < 2; producer++) {
        std::vector<double> lat;
        int                 early = 0;
        for (int it = 0; it < 15; it++) {
            ++v;
            PRIMUS_TURBO_CHECK_HIP(hipMemset(tstamp, 0, 8));
            PRIMUS_TURBO_CHECK_HIP(hipDeviceSynchronize());
            PRIMUS_TURBO_CHECK_HIP(hipStreamWaitValue64(sw, flag, v, hipStreamWaitValueGte, ~0ull));
            hipLaunchKernelGGL(stamp_kernel, 1, 64, 0, sw, tstamp);
            uint64_t tw;
            if (producer == 0) {
                hipLaunchKernelGGL(set_flag64_kernel, 1, 1, 0, g.s, flag, v, 20000ull, tstore);
                PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(g.s));
                PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&tw, tstore, 8, hipMemcpyDeviceToHost));
            } else {
                g.clear_ts(1);
                Prog p;
                p.ts(g.tsa(0));
                p.fence64((uint64_t) flag, v);
                p.fence(g.donea(0), (uint32_t) ++seq);
                g.post({0}, {p}, {20000});
                PRIMUS_TURBO_CHECK(g.wait({0}, (uint32_t) seq), "fence timeout");
                tw = g.read_ts(1)[0];
            }
            PRIMUS_TURBO_CHECK_HIP(hipStreamSynchronize(sw));
            uint64_t ts;
            PRIMUS_TURBO_CHECK_HIP(hipMemcpy(&ts, tstamp, 8, hipMemcpyDeviceToHost));
            if (ts < tw)
                early++;
            lat.push_back(((double) ts - (double) tw) * g.tick_us);
        }
        printf("RESULT {\"exp\":\"streamwait\",\"gpu\":%d,\"engine\":%d,\"producer\":\"%s\","
               "\"flag_to_kernel_us_median\":%.2f,\"min\":%.2f,\"max\":%.2f,\"kernel_before_flag\":"
               "%d}\n",
               dev, engine, producer ? "sdma_fence64" : "cu_store", median(lat),
               *std::min_element(lat.begin(), lat.end()), *std::max_element(lat.begin(), lat.end()),
               early);
    }
    PRIMUS_TURBO_CHECK_HIP(hipStreamDestroy(sw));
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: see the header of sdma_probe.cu\n");
        return 2;
    }
    const std::string cmd = argv[1];
    const int         dev = atoi(argv[2]);
    auto arg = [&](int i, const char *d) { return std::string(argc > i ? argv[i] : d); };
    if (cmd == "calib")
        calib(dev);
    else if (cmd == "bw")
        bw(dev, parse_list(arg(3, "-1")), std::stod(arg(4, "64")), parse_list(arg(5, "0")),
           arg(6, "dev") == "host", std::stoi(arg(7, "4")));
    else if (cmd == "bwcheck")
        bwcheck(dev, std::stoi(arg(3, "-1")), std::stod(arg(4, "1024")), std::stoi(arg(5, "1")));
    else if (cmd == "mcastbw")
        mcastbw(dev, parse_list(arg(3, "1,2,3")), std::stod(arg(4, "256")));
    else if (cmd == "rate")
        rate(dev, std::stoi(arg(3, "-1")), (uint32_t) std::stoul(arg(4, "4096")),
             std::stoi(arg(5, "1")), std::stoi(arg(6, "4096")), arg(7, "linear"));
    else if (cmd == "pingpong")
        pingpong(dev, std::stoi(arg(3, "1")), (uint32_t) std::stoul(arg(4, "4096")),
                 std::stoi(arg(5, "200")), arg(6, "fence") == "ws", arg(7, "local") == "remote");
    else if (cmd == "wrap")
        wrap(dev, std::stoi(arg(3, "400")));
    else if (cmd == "qcap")
        qcap(dev, std::stoi(arg(3, "0")), std::stoi(arg(4, "0")));
    else if (cmd == "load")
        load(dev, parse_list(arg(3, "-1")), parse_list(arg(4, "0")), std::stod(arg(5, "256")),
             std::stod(arg(6, "10")));
    else if (cmd == "gran")
        gran(dev, std::stoi(arg(3, "-1")), std::stoi(arg(4, "0")));
    else if (cmd == "post")
        post(dev, std::stoi(arg(3, "0")));
    else if (cmd == "rtt")
        rtt(dev, std::stoi(arg(3, "0")));
    else if (cmd == "poll")
        poll(dev, std::stoi(arg(3, "0")));
    else if (cmd == "hol")
        hol(dev, std::stoi(arg(3, "0")), std::stoi(arg(4, "0")), std::stoi(arg(5, "1")),
            (uint32_t) std::stoul(arg(6, "16")), std::stoi(arg(7, "-1")), std::stoi(arg(8, "1")));
    else if (cmd == "condexe")
        condexe(dev, std::stoi(arg(3, "0")));
    else if (cmd == "qcost")
        qcost(dev, std::stoi(arg(3, "16")));
    else if (cmd == "newpkt")
        newpkt(dev, std::stoi(arg(3, "0")), arg(4, "ts64"));
    else if (cmd == "streamwait")
        streamwait(dev, std::stoi(arg(3, "0")));
    else {
        fprintf(stderr, "unknown command %s\n", cmd.c_str());
        return 2;
    }
    fflush(stdout);
    return 0;
}
