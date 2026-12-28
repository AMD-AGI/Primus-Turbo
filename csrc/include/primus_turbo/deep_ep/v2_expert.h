/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace primus_turbo::deep_ep::expert {
using U = uint64_t;

U v2_ctrl_bytes(int n, int e, int t, int k);
U v2_local_bytes(int n, int e, int t, int k);

// One in-flight routing generation. The dispatcher owns the V2 heap, stream,
// queues and scratch throughout the handle's lifetime, including replay.
struct Layout {
    Layout(int rank, int n, int e, int t, int k, int row, const std::vector<U> &heap, U dispatch,
           U combine, const std::vector<U> &control, U queues, U scratch, U partial);
    int post(U stream, U x, U idx, U weights, int tokens, U counts);
    int receive(U stream, U out, U weights, U lens, U offs);
    int replay(U stream, U dy, U out, U lens, U offs);
    int combine(U stream, U y, U out, U gpp, U gp);
    struct State;

private:
    std::shared_ptr<State> state;
};
} // namespace primus_turbo::deep_ep::expert
