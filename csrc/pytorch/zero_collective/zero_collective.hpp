/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once

#ifdef PRIMUS_TURBO_GFX1250

#include <cstdint>
#include <string>
#include <vector>

#include "primus_turbo/zero_collective.h"

namespace primus_turbo::pytorch::zero_collective {

// Posts the SDMA pushes of the Zero* collective GEMMs on the current stream; the buffers and flags
// it copies between are allocated and mapped by the caller
// (primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm).
class Poster {
public:
    Poster(const std::string &owner, int64_t num_queues);
    ~Poster();

    void post(int64_t chunks, int64_t src, int64_t src_peer_stride, int64_t chunk_bytes,
              const std::vector<int64_t> &dsts, const std::vector<int64_t> &flags, int64_t counters,
              int64_t counter_add, int64_t flag_value);
    void join();
    // (engine read pointer, published write pointer, completed post) per queue; waits on nothing.
    std::vector<std::vector<int64_t>> queue_state() const;
    int64_t                           num_queues() const;
    void                              destroy();

private:
    primus_turbo::zero_collective::Poster *poster_ = nullptr;
};

} // namespace primus_turbo::pytorch::zero_collective

#endif // PRIMUS_TURBO_GFX1250
