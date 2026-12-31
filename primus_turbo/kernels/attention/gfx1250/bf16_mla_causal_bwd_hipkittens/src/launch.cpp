/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The host side of the gfx1250 MLA backward on the HipKittens kernels: hk_mla_bwd, a C function that launches the
// three code objects src/build.sh embeds (hsaco_blobs.h) on a stream:
//   k_delta     NL = -log2(e) * lse and ND = -scale * delta, delta = rowsum(dO * O)
//   k_dkdv96ds  dK, dV over 96-row kv blocks, then 64-row tail blocks; stores every bf16 dS^T tile into DS
//   k_dqds_c    dQ = dS K from DS: 384-query workgroups plus one merged 256-query head tile
// The grids and the packed arguments are those of _hk_mla_bwd_plan of main's
// primus_turbo/pytorch/kernels/attention/attention_hipkittens_gfx1250_mla_impl.py (cacd0a7a), which launched the same
// code objects through ctypes; the code objects are loaded with hipModuleLoadData once per device, on first use.
//
//   int32_t hk_mla_bwd(const void *q, const void *k, const void *v, const void *o, const void *dout, const void *lse,
//                      void *nl, void *nd, void *ds, void *dq, void *dk, void *dv,
//                      int64_t b, int64_t sq, int64_t skv, int64_t hq, int64_t hkv, float scale,
//                      void *stream, char *error, int64_t error_size);
//
// q [b, sq, hq, 192], k [b, skv, hkv, 192], v [b, skv, hkv, 128], o / dout [b, sq, hq, 128] contiguous bf16; lse,
// nl, nd [b, hq, sq] fp32; ds the dS scratch (bind.py sizes it); dq / dk / dv shaped like q / k / v. Bottom-right
// causal. Returns 0 after enqueueing, or, with a message in ``error`` and nothing launched: 1 for a null pointer, 2
// for a problem outside the kernels' rules, 3 for a HIP failure (loading or launching; a launch that fails after
// another was enqueued leaves the outputs partly written).
#include <hip/hip_runtime.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <mutex>

#include "hsaco_blobs.h"

namespace {

constexpr int64_t kDQK = 192, kDV = 128;
constexpr int64_t kDkdvRows = 96;                    // k_dkdv96ds kv rows per workgroup
constexpr int64_t kDqRows = 384, kDqHeadRows = 256;  // k_dqds_c queries per workgroup, and of its merged head tile
constexpr int64_t kHeadGroup = 32;                   // head-group target of the k_dkdv96ds / k_dqds_c grids
constexpr int64_t kMaxBHS = 512 * 4096;              // largest batch * heads * seqlen_kv the index math is verified for
constexpr int kMaxDevices = 64;

struct Kernel {
  const char *name;
  const unsigned char *image;
  unsigned block;
};
const Kernel kKernels[3] = {
    {"k_delta", k_delta_hsaco, 256},
    {"k_dkdv96ds", k_dkdv96ds_hsaco, 64},
    {"k_dqds_c", k_dqds_c_hsaco, 128},
};

std::mutex g_lock;
hipFunction_t g_functions[kMaxDevices][3];
bool g_loaded[kMaxDevices];

// ``status``, with printf-formatted text in ``error`` (``size`` bytes, the terminator included).
__attribute__((format(printf, 4, 5))) int fail(char *error, int64_t size, int status, const char *fmt, ...) {
  if (error != nullptr && size > 0) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, (size_t)size, fmt, ap);
    va_end(ap);
  }
  return status;
}

// The functions of the three code objects on the current device, loaded on its first call.
int functions(hipFunction_t **out, char *error, int64_t size) {
  int device = 0;
  hipError_t rc = hipGetDevice(&device);
  if (rc != hipSuccess) return fail(error, size, 3, "hipGetDevice failed: %s", hipGetErrorString(rc));
  if (device < 0 || device >= kMaxDevices) return fail(error, size, 3, "device %d out of range", device);
  std::lock_guard<std::mutex> guard(g_lock);
  if (!g_loaded[device]) {
    for (int i = 0; i < 3; ++i) {
      hipModule_t module;
      rc = hipModuleLoadData(&module, kKernels[i].image);
      if (rc != hipSuccess) return fail(error, size, 3, "loading %s failed: %s", kKernels[i].name, hipGetErrorString(rc));
      rc = hipModuleGetFunction(&g_functions[device][i], module, kKernels[i].name);
      if (rc != hipSuccess) return fail(error, size, 3, "no function %s in its code object: %s", kKernels[i].name, hipGetErrorString(rc));
    }
    g_loaded[device] = true;
  }
  *out = g_functions[device];
  return 0;
}

// The packed argument buffer of a launch: the values at their natural offsets (pointers 8 bytes, the rest 4), as
// struct.pack("<...") laid them out in main.
struct Args {
  unsigned char bytes[160];
  size_t size = 0;
  void ptr(const void *p) {
    memcpy(bytes + size, &p, 8);
    size += 8;
  }
  void f32(float x) {
    memcpy(bytes + size, &x, 4);
    size += 4;
  }
  void i32(int64_t x) {
    int32_t v = (int32_t)x;
    memcpy(bytes + size, &v, 4);
    size += 4;
  }
};

int launch(hipFunction_t fn, const Kernel &k, int64_t gx, int64_t gy, int64_t gz, Args &args, hipStream_t stream,
           char *error, int64_t size) {
  size_t bytes = args.size;
  void *extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args.bytes, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes,
                   HIP_LAUNCH_PARAM_END};
  hipError_t rc = hipModuleLaunchKernel(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz, k.block, 1, 1, 0, stream,
                                        nullptr, extra);
  if (rc != hipSuccess) {
    (void)hipGetLastError();  // clear the error HIP keeps per thread: the framework's next launch check would see it
    return fail(error, size, 3, "launching %s failed: %s", k.name, hipGetErrorString(rc));
  }
  return 0;
}

// Heads per k_dkdv96ds / k_dqds_c grid group: nh up to kHeadGroup, else the largest multiple of 8 (one head's
// workgroups on one XCD) that divides nh and is at most kHeadGroup, else nh (main's _mla_head_group).
int64_t head_group(int64_t nh) {
  if (nh <= kHeadGroup) return nh;
  for (int64_t d = kHeadGroup; d > 7; d -= 8)
    if (nh % d == 0) return d;
  return nh;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int32_t hk_mla_bwd(
    const void *q, const void *k, const void *v, const void *o, const void *dout, const void *lse, void *nl,
    void *nd, void *ds, void *dq, void *dk, void *dv, int64_t b, int64_t sq, int64_t skv, int64_t hq, int64_t hkv,
    float scale, void *stream, char *error, int64_t error_size) {
  const void *pointers[] = {q, k, v, o, dout, lse, nl, nd, ds, dq, dk, dv};
  for (const void *p : pointers)
    if (p == nullptr) return fail(error, error_size, 1, "a null buffer");
  // main's _mla_shape_reason (causal only: the argument is fixed to 1 below)
  if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0)
    return fail(error, error_size, 2, "empty problem");
  if (hq != hkv) return fail(error, error_size, 2, "MHA only (heads_q == heads_kv)");
  if (skv < sq) return fail(error, error_size, 2, "seqlen_kv < seqlen_q");
  if (sq % 32 || skv % 32) return fail(error, error_size, 2, "seqlen_q / seqlen_kv must be multiples of 32");
  if (sq % kDqRows != 0 && sq % kDqRows != kDqHeadRows)
    return fail(error, error_size, 2, "seqlen_q %% 384 must be 0 or 256");
  if (b * hq * skv > kMaxBHS)
    return fail(error, error_size, 2, "batch * heads * seqlen_kv exceeds the verified %lld", (long long)kMaxBHS);
  if (b * hq >= (1 << 16)) return fail(error, error_size, 2, "batch * heads must be under 65536");

  hipFunction_t *fns = nullptr;
  int status = functions(&fns, error, error_size);
  if (status) return status;
  hipStream_t st = (hipStream_t)stream;
  const int64_t causal = 1, G = hq / hkv;
  const int64_t hg_kv = head_group(hkv), hg_q = head_group(hq);
  const int64_t q_off = sq % kDqRows, nhead = q_off > 0 ? 1 : 0, ntile = (sq - q_off) / kDqRows;

  Args delta;  // DO O LSE NL ND, scale, S H
  for (const void *p : {dout, o, lse, (const void *)nl, (const void *)nd}) delta.ptr(p);
  delta.f32(scale);
  delta.i32(sq);
  delta.i32(hq);
  status = launch(fns[0], kKernels[0], sq / 64, b * hq, 1, delta, st, error, error_size);
  if (status) return status;

  Args dkdv;  // Q K V DO NL ND DV DK DS, scale, Sq Skv Hq Hkv G nqt cshift causal B HG ds_mode
  for (const void *p : {q, k, v, dout, (const void *)nl, (const void *)nd, (const void *)dv, (const void *)dk,
                        (const void *)ds})
    dkdv.ptr(p);
  dkdv.f32(scale);
  for (int64_t x : {sq, skv, hq, hkv, G, sq / 16, skv - sq, causal, b, hg_kv, (int64_t)1}) dkdv.i32(x);
  status = launch(fns[1], kKernels[1], hg_kv, (skv + kDkdvRows - 1) / kDkdvRows, b * hkv / hg_kv, dkdv, st, error,
                  error_size);
  if (status) return status;

  Args dqds;  // DS K DQ, Sq Skv Hq Hkv G nkvt cshift causal q_off ntile HG
  for (const void *p : {(const void *)ds, k, (const void *)dq}) dqds.ptr(p);
  for (int64_t x : {sq, skv, hq, hkv, G, skv / 32, skv - sq, causal, q_off, ntile, hg_q}) dqds.i32(x);
  return launch(fns[2], kKernels[2], hg_q, ntile + nhead, b * hq / hg_q, dqds, st, error, error_size);
}
