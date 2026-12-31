/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The reduce of zero_reduce_scatter: the peers' engines push their partials of this rank's rows
// into this rank's bank, each piece followed by a FENCE raising its flag; this kernel adds the own
// rows and the bank slots, in src order 0 .. R - 1 and in fp32, and writes out. It reads and writes
// this GPU's memory only. Workgroups take tiles in address order (tile t on workgroup t mod G), so
// the pieces that land first are reduced first and the reduce trails the arrivals by about a tile
// per workgroup. The bank is read with plain loads after the flags are seen at system scope: on
// gfx1250 a system-scope acquire only invalidates the caches below the L2 (the engines' writes
// reach the L2), and the poisoned-bank tests check it.
#include "kernels/zero/common/arch/target.h"

#if !defined(PRIMUS_TURBO_ZERO_SKIP_PASS)

#include "primus_turbo/zero_collective.h"

#include "kernels/zero/common/sync/sys_sync.cuh"

#include "primus_turbo/macros.h"

#include <algorithm>

namespace primus_turbo::zero_collective {

using namespace primus_turbo::sdma;

namespace {

constexpr int kThreads = 512;

template <class T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float        to_f32<uint16_t>(uint16_t v) {
    return __uint_as_float((uint32_t) v << 16);
}
template <> __device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <class T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ uint16_t from_f32<uint16_t>(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0;
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
template <> __device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

// W bytes, a whole number of elements: one load / store of a lane.
template <int W> struct Word;
template <> struct Word<2> {
    using type = uint16_t;
};
template <> struct Word<4> {
    using type = uint32_t;
};
template <> struct Word<16> {
    using type = __attribute__((ext_vector_type(4))) uint32_t;
};

template <class T, int W>
__device__ __forceinline__ void add_word(float *acc, typename Word<W>::type w) {
    constexpr int E = W / (int) sizeof(T);
#pragma unroll
    for (int e = 0; e < E; e++) {
        T t;
        __builtin_memcpy(&t, (const char *) &w + e * sizeof(T), sizeof(T));
        acc[e] += to_f32<T>(t);
    }
}

template <class T, int W>
__device__ __forceinline__ typename Word<W>::type pack_word(const float *acc) {
    constexpr int          E = W / (int) sizeof(T);
    typename Word<W>::type w;
#pragma unroll
    for (int e = 0; e < E; e++) {
        const T t = from_f32<T>(acc[e]);
        __builtin_memcpy((char *) &w + e * sizeof(T), &t, sizeof(T));
    }
    return w;
}

// Waits until chunks [known, c1] have landed from every peer (the flags at epoch; 0: no waiting).
template <int R>
__device__ __forceinline__ void wait_chunks(const ReduceArgs &a, uint64_t epoch, int &known,
                                            int c1) {
    if (!epoch || c1 < known)
        return;
    const int src = threadIdx.x;
    if (src < R && src != a.rank)
        for (int c = known; c <= c1; c++)
            spin_until_ge(a.flags, src * kMaxChunks + c, epoch, "zero_reduce_scatter");
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    known = c1 + 1;
}

// zero_all_reduce: this workgroup's stores of out bytes [b0, b1) count towards the tiles of every
// piece they overlap, once visible at system scope; a piece's last tile raises its done flag.
template <int kTile>
__device__ __forceinline__ void publish(const ReduceArgs &a, uint64_t epoch, uint64_t b0,
                                        uint64_t b1, uint64_t bytes, uint64_t P) {
    if (a.done == nullptr)
        return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    wait_mem_all();
    __syncthreads();
    const uint64_t c = b0 / P + threadIdx.x;
    if (c > (b1 - 1) / P)
        return;
    const uint64_t lo = c * P, hi = std::min(lo + P, bytes);
    const uint64_t n = (hi - 1) / kTile - lo / kTile + 1;
    const uint64_t before =
        __hip_atomic_fetch_add(a.tiles + c, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
    if (before + 1 == n)
        __hip_atomic_store(a.done + c, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// T elements (uint16_t: bf16 bits), W bytes per lane access, R ranks, UN accesses per lane and
// source per tile, kThreads * W apart (each access instruction of a wave is contiguous).
template <class T, int W, int R>
__global__ void __launch_bounds__(kThreads) reduce_kernel(ReduceArgs a) {
    using U              = typename Word<W>::type;
    constexpr int  E     = W / (int) sizeof(T);
    constexpr int  UN    = W == 16 ? (R <= 4 ? 4 : 2) : 4;
    constexpr int  kTile = kThreads * W * UN;
    const uint64_t bytes = a.n * sizeof(T);
    uint64_t       P, off0;
    xfer_piece(bytes, a.chunks, 0, off0, P);
    uint64_t    epoch = a.epoch;
    const char *bank  = (const char *) a.bank;
    if (a.device_epoch.word != nullptr) {
        epoch = std::max(load_sys(a.device_epoch.word) + 1, a.device_epoch.floor);
        bank  = (const char *) (((uint64_t) a.bank & ~kBanked) +
                               (epoch & 1) * a.device_epoch.bank_bytes);
    }
    const char *src[R];
#pragma unroll
    for (int r = 0; r < R; r++)
        src[r] = r == a.rank ? (const char *) a.own
                             : bank + (uint64_t) ((r - a.rank - 1 + R) % R) * a.slot_bytes;
    char          *out   = (char *) a.out;
    int            known = 0;
    const uint64_t full  = bytes / kTile * kTile;
    for (uint64_t t0 = (uint64_t) blockIdx.x * kTile; t0 < full;
         t0 += (uint64_t) gridDim.x * kTile) {
        wait_chunks<R>(a, epoch, known, (int) ((t0 + kTile - 1) / P));
        U v[R][UN];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int u = 0; u < UN; u++)
                v[r][u] = *(const U *) (src[r] + t0 + ((uint64_t) u * kThreads + threadIdx.x) * W);
#pragma unroll
        for (int u = 0; u < UN; u++) {
            float acc[E] = {};
#pragma unroll
            for (int r = 0; r < R; r++)
                add_word<T, W>(acc, v[r][u]);
            *(U *) (out + t0 + ((uint64_t) u * kThreads + threadIdx.x) * W) = pack_word<T, W>(acc);
        }
        publish<kTile>(a, epoch, t0, t0 + kTile, bytes, P);
    }
    // the partial last tile, on the workgroup whose turn it is, element by element
    if (full < bytes && (int) ((full / kTile) % gridDim.x) == (int) blockIdx.x) {
        wait_chunks<R>(a, epoch, known, (int) ((bytes - 1) / P));
        for (uint64_t b = full + threadIdx.x * sizeof(T); b < bytes; b += kThreads * sizeof(T)) {
            float f = 0.f;
#pragma unroll
            for (int r = 0; r < R; r++)
                f += to_f32<T>(*(const T *) (src[r] + b));
            *(T *) (out + b) = from_f32<T>(f);
        }
        publish<kTile>(a, epoch, full, bytes, bytes, P);
    }
}

template <class T, int W> void launch_r(const ReduceArgs &a, int blocks, hipStream_t stream) {
    switch (a.R) {
#define ZERO_REDUCE_CASE(R)                                                                        \
    case R:                                                                                        \
        reduce_kernel<T, W, R><<<blocks, kThreads, 0, stream>>>(a);                                \
        return;
        ZERO_REDUCE_CASE(2)
        ZERO_REDUCE_CASE(3)
        ZERO_REDUCE_CASE(4)
        ZERO_REDUCE_CASE(5)
        ZERO_REDUCE_CASE(6)
        ZERO_REDUCE_CASE(7)
        ZERO_REDUCE_CASE(8)
#undef ZERO_REDUCE_CASE
    default:
        PRIMUS_TURBO_ERROR("zero reduce: R = ", a.R, " not in [2, 8]");
    }
}

// ~66 GB/s of local traffic per workgroup, so the tail after the last pieces land shrinks with the
// count: 192 cut it ~30% vs 128 at a concurrent GEMM's cost within 1%; 256 cost that GEMM ~3% more
constexpr int kDefaultBlocks = 192;

} // namespace

void reduce(const ReduceArgs &a, hipStream_t stream) {
    PRIMUS_TURBO_CHECK(a.R >= 2 && a.R <= kMaxPeers + 1, "R ", a.R);
    PRIMUS_TURBO_CHECK(a.rank >= 0 && a.rank < a.R, "rank ", a.rank);
    PRIMUS_TURBO_CHECK(a.chunks >= 1 && a.chunks <= kMaxChunks, "chunks ", a.chunks);
    PRIMUS_TURBO_CHECK(a.dtype == 0 || a.dtype == 1, "dtype ", a.dtype);
    PRIMUS_TURBO_CHECK(a.device_epoch.word || !((uint64_t) a.bank & kBanked),
                       "a banked address needs the device epoch");
    PRIMUS_TURBO_CHECK(!a.done || (a.tiles && (a.epoch || a.device_epoch.word)),
                       "done flags need tile counters and an epoch");
    if (a.n == 0)
        return;
    const int      eb    = a.dtype == 0 ? 2 : 4;
    const uint64_t align = (uint64_t) a.own | (uint64_t) a.bank | (uint64_t) a.out | a.slot_bytes |
                           a.device_epoch.bank_bytes;
    const bool     wide   = align % 16 == 0;
    const int      W      = wide ? 16 : eb;
    const uint64_t tile   = (uint64_t) kThreads * W * (wide ? (a.R <= 4 ? 4 : 2) : 4);
    const uint64_t tiles  = (a.n * eb + tile - 1) / tile;
    const int      want   = a.num_blocks > 0 ? a.num_blocks : kDefaultBlocks;
    const int      blocks = (int) std::max<uint64_t>(1, std::min<uint64_t>(tiles, (uint64_t) want));
    if (a.dtype == 0)
        wide ? launch_r<uint16_t, 16>(a, blocks, stream) : launch_r<uint16_t, 2>(a, blocks, stream);
    else
        wide ? launch_r<float, 16>(a, blocks, stream) : launch_r<float, 4>(a, blocks, stream);
    PRIMUS_TURBO_CHECK_HIP(hipGetLastError());
}

} // namespace primus_turbo::zero_collective

#endif // !PRIMUS_TURBO_ZERO_SKIP_PASS
