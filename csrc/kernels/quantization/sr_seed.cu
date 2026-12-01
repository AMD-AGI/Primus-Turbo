/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// Seeds of the MXFP4 stochastic-rounding (SR) quantizer.
//
// SR launch k after the base seed was set takes splitmix64(base ^ splitmix64(k)), top 32 bits.
// k counts the launches that draw a seed, i.e. the MXFP4 quantizer launches with SR on in
// either direction (HIP and FlyDSL). So the SR bits of a launch are a function of (base, k)
// alone:
//   * a trainer that calls set_sr_seed at the start of every step with a hash of (run seed,
//     global rank, iteration) gets bits that differ per rank, run seed and step, and repeat
//     when the run resumes at that step;
//   * without such a call the base is the process's global rank, read from the environment at
//     the first SR launch (not at library load, so a launcher that sets RANK after importing
//     primus_turbo is still seen): RANK, else OMPI_COMM_WORLD_RANK, PMIX_RANK, PMI_RANK,
//     SLURM_PROCID or MV2_COMM_WORLD_RANK, else 0. So data-parallel ranks still draw different
//     bits. Identical bits on every rank would correlate their rounding errors, which then do
//     not average out in the gradient all-reduce.
// The seed is a kernel argument computed on the host: a captured HIP graph freezes it.

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "primus_turbo/quantization.h"

namespace primus_turbo {

namespace {

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// The global rank from the first launcher variable that holds a non-negative integer.
uint64_t default_base_seed() {
    for (const char *name : {"RANK", "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK",
                             "SLURM_PROCID", "MV2_COMM_WORLD_RANK"}) {
        const char *value = std::getenv(name);
        if (value == nullptr || *value < '0' || *value > '9')
            continue;
        char *end                     = nullptr;
        errno                         = 0;
        const unsigned long long rank = std::strtoull(value, &end, 10);
        if (errno == 0 && *end == '\0')
            return rank;
    }
    return 0;
}

// One lock for the base and the launch count, so a launch never pairs the count of one base
// with another base. It is taken once per quantizer launch on the host.
std::mutex g_sr_mutex;
bool       g_sr_base_set = false;
uint64_t   g_sr_base     = 0;
uint64_t   g_sr_launch   = 0;

} // namespace

void sr_set_base_seed(const uint64_t base) {
    std::lock_guard<std::mutex> lock(g_sr_mutex);
    g_sr_base     = base;
    g_sr_base_set = true;
    g_sr_launch   = 0;
}

uint32_t sr_next_seed() {
    std::lock_guard<std::mutex> lock(g_sr_mutex);
    if (!g_sr_base_set) {
        g_sr_base     = default_base_seed();
        g_sr_base_set = true;
    }
    const uint64_t k = g_sr_launch++;
    return static_cast<uint32_t>(splitmix64(g_sr_base ^ splitmix64(k)) >> 32);
}

} // namespace primus_turbo
