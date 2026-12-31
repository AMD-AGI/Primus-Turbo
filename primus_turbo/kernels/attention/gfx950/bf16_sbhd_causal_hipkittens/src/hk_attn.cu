/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The C entry of attention/gfx950/bf16_sbhd_causal_hipkittens: the HipKittens gfx950 flash
// attention, forward and backward, for buffers the caller allocated and padded.
//
// Both functions have two modes. With `query` nonzero they check the shape and write its plan
// (the padded sequence lengths the buffers must have, and for the backward the depth of the dK/dV
// head split, hence the size of its workspaces) to `plan`, touching no buffer. With `query` zero
// they check the shape and the buffers and enqueue the kernels on `stream`. The plan is the
// kernels' own (their tile sizes and split selector), so a caller never restates it.
//
// Buffers are dense, contiguous and bf16 unless said otherwise (fp32: lse, delta, lneg):
//   q, o, dout, dq    [sq_pad, b, hq, d]       (sbhd)
//   k, v, dk, dv      [skv_pad, b, hkv, d]
//   lse, delta, lneg  [b, hq, 1, sq_pad]       fp32; lse natural log, its padded tail zero for
//                                              the backward
//   wsk, wsv          [n_split * skv_pad, b, hkv, d], only when n_split > 1 (else null)
// The rows past sq (skv) of q, k, v, o, dout are zero for the forward and the backward alike.
//
// Status: 0 enqueued; 1 an invalid argument (null buffer, a plan that is not this shape's);
// 2 a shape outside the contract; 3 a failed launch. A message goes to `error` when it fails.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>

#include "attention.h"

#define CELL_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

namespace hk = primus_turbo::hipkittens;

enum Status : int32_t { OK = 0, BAD_ARGUMENT = 1, OUT_OF_CONTRACT = 2, RUNTIME = 3 };

// A buffer descriptor's num_records is 32 bits: a tensor of 4 GiB or more wraps it, and the
// hardware then drops loads and stores silently. Every buffer of a call stays below.
constexpr uint64_t BUFFER_LIMIT = 1ull << 32;

int32_t fail(Status status, char *error, int64_t error_size, const char *what) {
    if (error != nullptr && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", what);
    }
    return status;
}

int64_t round_up(int64_t x, int64_t m) {
    return (x + m - 1) / m * m;
}

struct Plan {
    int64_t sq_pad, skv_pad, n_split;
};

// The padding of the backward, which the forward uses as well, so that one rule decides
// whether a shape fits: the lcm of every tile size the kernels step the sequences by.
void aligns(int64_t d, int64_t *q_align, int64_t *kv_align) {
    int64_t         fwd_q = 0, fwd_kv = 0;
    hk::HkBwdBlocks b{};
    if (d == 64) {
        hk::hk_attn_fwd_d64_blocks(&fwd_q, &fwd_kv);
        hk::hk_attn_bwd_d64_blocks(&b);
    } else {
        hk::hk_attn_fwd_d128_blocks(&fwd_q, &fwd_kv);
        hk::hk_attn_bwd_d128_blocks(&b);
    }
    *q_align  = std::lcm(std::lcm(fwd_q, b.dq_q), std::lcm(b.dkdv_q, b.prep_q));
    *kv_align = std::lcm(std::lcm(fwd_kv, b.dq_kv), b.dkdv_kv);
}

// Why the shape is outside the contract, or null.
const char *shape_error(int64_t sq, int64_t skv, int64_t b, int64_t hq, int64_t hkv, int64_t d,
                        int64_t window_left) {
    if (d != 64 && d != 128) {
        return "the head dim is 64 or 128";
    }
    if (sq < 1 || skv < 1 || b < 1 || hq < 1 || hkv < 1) {
        return "sq, skv, b, hq and hkv are positive";
    }
    if (hq % hkv != 0) {
        return "hq is a multiple of hkv";
    }
    if (sq > skv) {
        return "sq is at most skv (the first sq - skv query rows would see no key)";
    }
    if (window_left < -1 || window_left > INT32_MAX) {
        return "window_left is -1 (no window) or a nonnegative int32";
    }
    if (sq > INT32_MAX || skv > INT32_MAX || b > INT32_MAX || hq > INT32_MAX) {
        return "every padded buffer is below 4 GiB";
    }
    int64_t q_align = 0, kv_align = 0;
    aligns(d, &q_align, &kv_align);
    using wide             = unsigned __int128; // five factors below 2^31 each
    const wide q_bytes     = static_cast<wide>(round_up(sq, q_align)) * b * hq * d * 2;
    const wide kv_bytes    = static_cast<wide>(round_up(skv, kv_align)) * b * hkv * d * 2;
    const wide stats_bytes = static_cast<wide>(round_up(sq, q_align)) * b * hq * 4;
    if (q_bytes >= BUFFER_LIMIT || kv_bytes >= BUFFER_LIMIT || stats_bytes >= BUFFER_LIMIT) {
        return "every padded buffer is below 4 GiB";
    }
    return nullptr;
}

Plan forward_plan(int64_t sq, int64_t skv, int64_t d) {
    int64_t q_block = 0, kv_block = 0;
    if (d == 64) {
        hk::hk_attn_fwd_d64_blocks(&q_block, &kv_block);
    } else {
        hk::hk_attn_fwd_d128_blocks(&q_block, &kv_block);
    }
    return Plan{round_up(sq, q_block), round_up(skv, kv_block), 1};
}

Plan backward_plan(int64_t sq, int64_t skv, int64_t b, int64_t hq, int64_t hkv, int64_t d,
                   int64_t window_left) {
    int64_t q_align = 0, kv_align = 0;
    aligns(d, &q_align, &kv_align);
    Plan      plan{round_up(sq, q_align), round_up(skv, kv_align), 1};
    const int args[6] = {static_cast<int>(sq),  static_cast<int>(skv),
                         static_cast<int>(b),   static_cast<int>(hq),
                         static_cast<int>(hkv), static_cast<int>(window_left)};
    int       n = d == 64 ? hk::hk_attn_bwd_d64_dkdv_head_split(args[0], args[1], args[2], args[3],
                                                                args[4], args[5])
                          : hk::hk_attn_bwd_d128_dkdv_head_split(args[0], args[1], args[2], args[3],
                                                                 args[4], args[5]);
    // The launcher has a case for these splits only; another one would run the one-way kernel
    // against a grid built for n ways.
    const bool instantiated = d == 64 ? (n == 1 || n == 2 || n == 4 || n == 8)
                                      : (n == 1 || n == 2 || n == 4 || n == 5 || n == 8);
    if (!instantiated) {
        n = 1;
    }
    while (n > 1 && static_cast<uint64_t>(n) * plan.skv_pad * b * hkv * d * 2 >= BUFFER_LIMIT) {
        n /= 2;
    }
    plan.n_split = n;
    return plan;
}

} // namespace

// Forward: o = softmax(q k^T * softmax_scale, bottom-right causal, optional left window) v and
// the natural-log LSE. plan: [sq_pad, skv_pad].
CELL_EXPORT int32_t hk_attn_fwd(int64_t *plan, const void *q, const void *k, const void *v, void *o,
                                void *lse, int64_t sq, int64_t skv, int64_t b, int64_t hq,
                                int64_t hkv, int64_t d, int64_t window_left, double softmax_scale,
                                int32_t query, void *stream, char *error, int64_t error_size) {
    if (const char *why = shape_error(sq, skv, b, hq, hkv, d, window_left)) {
        return fail(OUT_OF_CONTRACT, error, error_size, why);
    }
    const Plan p = forward_plan(sq, skv, d);
    if (query) {
        if (plan == nullptr) {
            return fail(BAD_ARGUMENT, error, error_size, "a query writes the plan to plan[2]");
        }
        plan[0] = p.sq_pad;
        plan[1] = p.skv_pad;
        return OK;
    }
    if (q == nullptr || k == nullptr || v == nullptr || o == nullptr || lse == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size, "q, k, v, o and lse are device buffers");
    }
    const int sqp = static_cast<int>(p.sq_pad), skp = static_cast<int>(p.skv_pad);
    const int B = static_cast<int>(b), Hq = static_cast<int>(hq), Hkv = static_cast<int>(hkv);
    const int D = static_cast<int>(d);
    const hk::HkTensorDesc dq{q, sqp, B, Hq, D}, dk{k, skp, B, Hkv, D}, dv{v, skp, B, Hkv, D};
    const hk::HkTensorDesc dout{o, sqp, B, Hq, D}, dlse{lse, B, Hq, 1, sqp};
    const auto             s = static_cast<hipStream_t>(stream);
    if (D == 64) {
        hk::hk_attn_fwd_d64(dq, dk, dv, dout, dlse, static_cast<int>(sq), static_cast<int>(skv), B,
                            Hq, Hkv, static_cast<int>(window_left),
                            static_cast<float>(softmax_scale), s);
    } else {
        hk::hk_attn_fwd_d128(dq, dk, dv, dout, dlse, static_cast<int>(sq), static_cast<int>(skv), B,
                             Hq, Hkv, static_cast<int>(window_left),
                             static_cast<float>(softmax_scale), s);
    }
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "a kernel launch failed");
    }
    return OK;
}

// Backward: dq, dk, dv of the forward above for dout, from its o and lse. plan: [sq_pad,
// skv_pad, n_split]; a launch passes the n_split of its plan, for which wsk and wsv were sized.
CELL_EXPORT int32_t hk_attn_bwd(int64_t *plan, const void *q, const void *k, const void *v,
                                const void *o, const void *dout, void *dq, void *dk, void *dv,
                                const void *lse, void *delta, void *lneg, void *wsk, void *wsv,
                                int64_t sq, int64_t skv, int64_t b, int64_t hq, int64_t hkv,
                                int64_t d, int64_t window_left, double softmax_scale,
                                int64_t n_split, int32_t query, void *stream, char *error,
                                int64_t error_size) {
    if (const char *why = shape_error(sq, skv, b, hq, hkv, d, window_left)) {
        return fail(OUT_OF_CONTRACT, error, error_size, why);
    }
    const Plan p = backward_plan(sq, skv, b, hq, hkv, d, window_left);
    if (query) {
        if (plan == nullptr) {
            return fail(BAD_ARGUMENT, error, error_size, "a query writes the plan to plan[3]");
        }
        plan[0] = p.sq_pad;
        plan[1] = p.skv_pad;
        plan[2] = p.n_split;
        return OK;
    }
    if (q == nullptr || k == nullptr || v == nullptr || o == nullptr || dout == nullptr ||
        dq == nullptr || dk == nullptr || dv == nullptr || lse == nullptr || delta == nullptr ||
        lneg == nullptr) {
        return fail(BAD_ARGUMENT, error, error_size,
                    "q, k, v, o, dout, dq, dk, dv, lse, delta and lneg are device buffers");
    }
    if (n_split != p.n_split) {
        return fail(BAD_ARGUMENT, error, error_size, "n_split is the one of this shape's plan");
    }
    if (n_split > 1 && (wsk == nullptr || wsv == nullptr)) {
        return fail(BAD_ARGUMENT, error, error_size, "a split backward needs wsk and wsv");
    }
    const int sqp = static_cast<int>(p.sq_pad), skp = static_cast<int>(p.skv_pad);
    const int B = static_cast<int>(b), Hq = static_cast<int>(hq), Hkv = static_cast<int>(hkv);
    const int D = static_cast<int>(d);
    const hk::HkTensorDesc tq{q, sqp, B, Hq, D}, tk{k, skp, B, Hkv, D}, tv{v, skp, B, Hkv, D};
    const hk::HkTensorDesc to{o, sqp, B, Hq, D}, tdo{dout, sqp, B, Hq, D};
    const hk::HkTensorDesc tdq{dq, sqp, B, Hq, D}, tdk{dk, skp, B, Hkv, D}, tdv{dv, skp, B, Hkv, D};
    const hk::HkTensorDesc tl{lse, B, Hq, 1, sqp}, tdelta{delta, B, Hq, 1, sqp};
    const hk::HkTensorDesc tlneg{lneg, B, Hq, 1, sqp};
    const int              ws_rows = static_cast<int>(n_split * p.skv_pad);
    // At n_split == 1 the workspaces are never dereferenced; dk and dv stand in for them, as
    // upstream's wrapper passed them.
    const hk::HkTensorDesc twsk = n_split > 1 ? hk::HkTensorDesc{wsk, ws_rows, B, Hkv, D} : tdk;
    const hk::HkTensorDesc twsv = n_split > 1 ? hk::HkTensorDesc{wsv, ws_rows, B, Hkv, D} : tdv;
    const auto             s    = static_cast<hipStream_t>(stream);
    if (D == 64) {
        hk::hk_attn_bwd_d64(tq, tk, tv, to, tdo, tdq, tdk, tdv, tl, tdelta, tlneg, twsk, twsv,
                            static_cast<int>(sq), static_cast<int>(skv), B, Hq, Hkv,
                            static_cast<int>(window_left), static_cast<float>(softmax_scale),
                            static_cast<int>(n_split), s);
    } else {
        hk::hk_attn_bwd_d128(tq, tk, tv, to, tdo, tdq, tdk, tdv, tl, tdelta, tlneg, twsk, twsv,
                             static_cast<int>(sq), static_cast<int>(skv), B, Hq, Hkv,
                             static_cast<int>(window_left), static_cast<float>(softmax_scale),
                             static_cast<int>(n_split), s);
    }
    if (hipGetLastError() != hipSuccess) {
        return fail(RUNTIME, error, error_size, "a kernel launch failed");
    }
    return OK;
}
