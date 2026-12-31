/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The operands of the ZeroA2A + GEMM tile (their K walk waits for the peers' pieces) and the flag
// slot of a piece, for the collective GEMMs' schedules and epilogues.
#pragma once

#include "kernels/zero/common/sync/sys_sync.cuh"
#include "kernels/zero/gemm/operand.cuh"
#include "primus_turbo/zero_collective.h"

namespace primus_turbo::zero_collective_gemm::gemm_tile {

using namespace zero_gemm::gemm_tile;

// The flag of rank src's piece `chunk` (the post's flag[j] + 8 c with flag[j] at src * kMaxChunks).
__host__ __device__ __forceinline__ int flag_slot(int src, int chunk) {
    return src * zero_collective::kMaxChunks + chunk;
}

// The call's epoch: with the device epoch (gfx1250, zero_collective::DeviceEpoch) read from it,
// else `epoch` as given (0: no waiting).
__device__ __forceinline__ uint64_t call_epoch(uint64_t                            epoch,
                                               const zero_collective::DeviceEpoch &d) {
    if constexpr (zero_arch::kGfx950)
        return epoch;
    if (d.word == nullptr)
        return epoch;
    const uint64_t e = sdma::load_sys(d.word) + 1;
    return e > d.floor ? e : d.floor;
}

// A bank address of the call of epoch e: with the device epoch `bank` is in bank 0.
template <class T>
__device__ __forceinline__ T *call_bank(T *bank, const zero_collective::DeviceEpoch &d,
                                        uint64_t e) {
    if constexpr (zero_arch::kGfx950)
        return bank;
    return d.word != nullptr ? (T *) ((uintptr_t) bank + (e & 1) * d.bank_bytes) : bank;
}

// The K walk of a ZeroA2A + GEMM tile over R segments of seg_k columns: column k -> segment src and
// column kk within it. Step 0 is the own segment, step i > 0 peer rank + 1 + (i - 1 + rot) mod (R -
// 1).
struct A2aWalk {
    int seg_k, R, rank, rot;

    __device__ __forceinline__ void seg(int k, int &src, int &kk) const {
        const int i = k / seg_k;
        kk          = k - i * seg_k;
        if (i == 0) {
            src = rank;
            return;
        }
        int q = i - 1 + rot;
        q     = q < R - 1 ? q : q - (R - 1);
        src   = rank + 1 + q < R ? rank + 1 + q : rank + 1 + q - R;
    }
};

// B of a ZeroA2A + GEMM tile: walks its K = R * seg_k columns in the A operand's segment order.
struct A2aBOperand {
    const bf16 *base;
    int64_t     ld;
    int         rows;
    A2aWalk     walk;

    __device__ __forceinline__ const bf16 *at(int k) const {
        int src, kk;
        walk.seg(k, src, kk);
        return base + src * walk.seg_k + kk;
    }
    __device__ __forceinline__ int cols(int k, int) const {
        int src, kk;
        walk.seg(k, src, kk);
        return walk.seg_k - kk;
    }
    __device__ __forceinline__ void wait(int) const {}
};

// A of a ZeroA2A + GEMM tile: K is R segments of seg_k columns, segment src rank src's [M, seg_k]
// block, this rank's own from `own`, the peers' from the bank seg_stride elements apart (both at
// the tile's first row, row stride seg_k). The K walk starts at the own segment, which needs no
// waiting, and waits for a peer's piece before the first block of its segment.
struct A2aOperand {
    const bf16     *own;
    const bf16     *bank;
    int64_t         seg_stride;
    int64_t         ld; // seg_k
    int             rows;
    A2aWalk         walk;
    int             chunk;
    const uint64_t *flags; // flag (src, chunk) at flag_slot(src, chunk)
    uint64_t        epoch; // the call's flag value; 0: no waiting

    __device__ __forceinline__ void seg(int k, int &src, int &kk) const { walk.seg(k, src, kk); }
    __device__ __forceinline__ const bf16 *at(int k) const {
        int src, kk;
        seg(k, src, kk);
        return (src == walk.rank ? own : bank + src * seg_stride) + kk;
    }
    __device__ __forceinline__ int cols(int k, int) const {
        int src, kk;
        seg(k, src, kk);
        return walk.seg_k - kk;
    }
    // Every lane of the loading wave spins; the flag load is one request.
    __device__ __forceinline__ void wait(int k) const {
        int src, kk;
        seg(k, src, kk);
        if (kk == 0 && src != walk.rank && epoch != 0) {
            sdma::spin_until_ge(flags, flag_slot(src, chunk), epoch, "zero_a2a_gemm");
            if constexpr (!zero_arch::kGfx950)
                zero_arch::acquire_from_engines();
        }
    }
    __device__ __forceinline__ A2aBOperand b_for(const bf16 *b, int64_t ld_b, int rows_b) const {
        return {b, ld_b, rows_b, walk};
    }
};

} // namespace primus_turbo::zero_collective_gemm::gemm_tile
