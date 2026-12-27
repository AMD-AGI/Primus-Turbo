/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include "primus_turbo/flat_adamw.h"

#include <cmath>

namespace primus_turbo {

namespace {

constexpr int kThreads = 256;
// Elements one thread of the vector kernel owns: two 16-byte fp32 accesses per stream and one
// 16-byte bf16 access.
constexpr int kVec = 8;

// What torch's fused AdamW kernel derives once per block from the fp32 casts of its double
// hyper-parameters and from the device `step`.
struct AdamWScalars {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float step_size;
    float bias_correction2_sqrt;
    float grad_scale;
    bool  has_grad_scale;
};

__device__ __forceinline__ AdamWScalars make_scalars(const float *step, const float *grad_scale,
                                                     float lr, float beta1, float beta2, float eps,
                                                     float weight_decay) {
    AdamWScalars s;
    s.lr                    = lr;
    s.beta1                 = beta1;
    s.beta2                 = beta2;
    s.eps                   = eps;
    s.weight_decay          = weight_decay;
    const float step_count  = *step;
    const float bias_corr1  = 1 - ::pow(beta1, step_count);
    const float bias_corr2  = 1 - ::pow(beta2, step_count);
    s.bias_correction2_sqrt = std::sqrt(bias_corr2);
    s.step_size             = lr / bias_corr1;
    s.has_grad_scale        = grad_scale != nullptr;
    s.grad_scale            = s.has_grad_scale ? *grad_scale : 1.0f;
    return s;
}

// torch's `adam_math<float, float, 4, ADAM_MODE::ADAMW, false>` for one element, in the same order
// with the same `std::fma` calls; the compiler contracts the remaining products as it does there.
__device__ __forceinline__ void adamw_element(float &param, float grad, float &exp_avg,
                                              float &exp_avg_sq, const AdamWScalars &s) {
    if (s.has_grad_scale) {
        grad /= s.grad_scale;
    }
    if (s.weight_decay != 0) {
        param -= s.lr * s.weight_decay * param;
    }
    exp_avg           = std::fma(s.beta1, exp_avg, std::fma(-s.beta1, grad, grad));
    exp_avg_sq        = std::fma(s.beta2, exp_avg_sq, std::fma(-s.beta2, grad * grad, grad * grad));
    const float denom = (std::sqrt(exp_avg_sq) / s.bias_correction2_sqrt) + s.eps;
    param -= s.step_size * exp_avg / denom;
}

__device__ __forceinline__ float bf16_bits_to_float(uint32_t bits) {
    return __uint_as_float(bits << 16);
}

// Round to nearest even, as c10::BFloat16 does (a NaN becomes the quiet NaN 0x7FC0).
__device__ __forceinline__ uint32_t float_to_bf16_bits(float value) {
    if (value != value) {
        return 0x7FC0u;
    }
    const uint32_t bits = __float_as_uint(value);
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return float_to_bf16_bits(lo) | (float_to_bf16_bits(hi) << 16);
}

// kVec elements per thread with 16-byte accesses. The elements after the last whole group (fewer
// than kVec) belong to the one thread after the last group.
__global__ __launch_bounds__(kThreads) void flat_adamw_vector_kernel(
    float *__restrict__ master, float *__restrict__ exp_avg, float *__restrict__ exp_avg_sq,
    const uint16_t *__restrict__ grad, uint16_t *__restrict__ out, const float *step,
    const float *grad_scale, const float *found_inf, float lr, float beta1, float beta2, float eps,
    float weight_decay, int64_t numel) {
    if (found_inf != nullptr && *found_inf == 1) {
        return;
    }
    const int64_t groups = numel / kVec;
    const int64_t t      = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (t > groups) {
        return;
    }
    const AdamWScalars s = make_scalars(step, grad_scale, lr, beta1, beta2, eps, weight_decay);

    if (t < groups) {
        float4        *pm = reinterpret_cast<float4 *>(master) + 2 * t;
        float4        *pa = reinterpret_cast<float4 *>(exp_avg) + 2 * t;
        float4        *pv = reinterpret_cast<float4 *>(exp_avg_sq) + 2 * t;
        const uint4    g  = reinterpret_cast<const uint4 *>(grad)[t];
        const float4   p0 = pm[0], p1 = pm[1], m0 = pa[0], m1 = pa[1], v0 = pv[0], v1 = pv[1];
        float          p[kVec]      = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float          m[kVec]      = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        float          v[kVec]      = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const uint32_t gw[kVec / 2] = {g.x, g.y, g.z, g.w};
#pragma unroll
        for (int i = 0; i < kVec / 2; ++i) {
            adamw_element(p[2 * i], bf16_bits_to_float(gw[i] & 0xFFFFu), m[2 * i], v[2 * i], s);
            adamw_element(p[2 * i + 1], bf16_bits_to_float(gw[i] >> 16), m[2 * i + 1], v[2 * i + 1],
                          s);
        }
        pm[0] = make_float4(p[0], p[1], p[2], p[3]);
        pm[1] = make_float4(p[4], p[5], p[6], p[7]);
        pa[0] = make_float4(m[0], m[1], m[2], m[3]);
        pa[1] = make_float4(m[4], m[5], m[6], m[7]);
        pv[0] = make_float4(v[0], v[1], v[2], v[3]);
        pv[1] = make_float4(v[4], v[5], v[6], v[7]);
        reinterpret_cast<uint4 *>(out)[t] =
            make_uint4(pack_bf16x2(p[0], p[1]), pack_bf16x2(p[2], p[3]), pack_bf16x2(p[4], p[5]),
                       pack_bf16x2(p[6], p[7]));
    } else {
        for (int64_t i = groups * kVec; i < numel; ++i) {
            float p = master[i], m = exp_avg[i], v = exp_avg_sq[i];
            adamw_element(p, bf16_bits_to_float(grad[i]), m, v, s);
            master[i]     = p;
            exp_avg[i]    = m;
            exp_avg_sq[i] = v;
            out[i]        = static_cast<uint16_t>(float_to_bf16_bits(p));
        }
    }
}

// One element per thread, for operands that are not 16-byte aligned.
__global__ __launch_bounds__(kThreads) void flat_adamw_scalar_kernel(
    float *__restrict__ master, float *__restrict__ exp_avg, float *__restrict__ exp_avg_sq,
    const uint16_t *__restrict__ grad, uint16_t *__restrict__ out, const float *step,
    const float *grad_scale, const float *found_inf, float lr, float beta1, float beta2, float eps,
    float weight_decay, int64_t numel) {
    if (found_inf != nullptr && *found_inf == 1) {
        return;
    }
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= numel) {
        return;
    }
    const AdamWScalars s = make_scalars(step, grad_scale, lr, beta1, beta2, eps, weight_decay);
    float              p = master[i], m = exp_avg[i], v = exp_avg_sq[i];
    adamw_element(p, bf16_bits_to_float(grad[i]), m, v, s);
    master[i]     = p;
    exp_avg[i]    = m;
    exp_avg_sq[i] = v;
    out[i]        = static_cast<uint16_t>(float_to_bf16_bits(p));
}

bool aligned16(const void *ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}

} // namespace

void flat_adamw(float *master, float *exp_avg, float *exp_avg_sq, const dtype::bfloat16 *grad,
                dtype::bfloat16 *out, const float *step, const float *grad_scale,
                const float *found_inf, float lr, float beta1, float beta2, float eps,
                float weight_decay, int64_t numel, hipStream_t stream) {
    if (numel == 0)
        return;
    const dim3      block(kThreads);
    const uint16_t *grad16 = reinterpret_cast<const uint16_t *>(grad);
    uint16_t       *out16  = reinterpret_cast<uint16_t *>(out);
    if (aligned16(master) && aligned16(exp_avg) && aligned16(exp_avg_sq) && aligned16(grad16) &&
        aligned16(out16)) {
        const int64_t groups  = numel / kVec;
        const int64_t threads = groups + (numel % kVec != 0 ? 1 : 0);
        const dim3    grid(DIVUP<int64_t>(threads, kThreads));
        flat_adamw_vector_kernel<<<grid, block, 0, stream>>>(
            master, exp_avg, exp_avg_sq, grad16, out16, step, grad_scale, found_inf, lr, beta1,
            beta2, eps, weight_decay, numel);
    } else {
        const dim3 grid(DIVUP<int64_t>(numel, kThreads));
        flat_adamw_scalar_kernel<<<grid, block, 0, stream>>>(
            master, exp_avg, exp_avg_sq, grad16, out16, step, grad_scale, found_inf, lr, beta1,
            beta2, eps, weight_decay, numel);
    }
}

} // namespace primus_turbo
