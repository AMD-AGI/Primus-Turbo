###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Can a join wait on the CP instead of a resident wave? One GPU, hipStreamWaitValue32 through ctypes.

ROCclr runs a stream wait as a blit kernel (__amd_rocclr_streamOpsWait, a resident wave) unless
GPU_STREAMOPS_CP_WAIT=1, which makes it an AQL barrier-value packet that the CP polls.

  check   for each kind of flag memory (uncached = how a Poster allocates done, device, signal, host): a
          wait on stream 1 for flag >= 1, a marker kernel behind it; the flag is raised 50 ms later. Prints
          whether the marker ran early and how long after the raise it ran. Run with AMD_LOG_LEVEL=4 to see
          whether the wait is a "BarrierValue" packet or the streamOpsWait kernel.
  gemm    GEMM 8192^3 bf16 loops of ``SECS`` s each: alone, next to a pending wait (MEM), next to a nap wave
          (one resident wave that mostly sleeps, as a join kernel; overlap_phases.py COMM=nap); ``ROUNDS``
          rounds alternating.
  cost    GPU time of 0-16 waits that are already satisfied, back to back on one stream (MEM).

    GPU_STREAMOPS_CP_WAIT=1 [KINDS=signal] [MEM=uncached] [SECS=3] [ROUNDS=3] python cp_wait_probe.py check|gemm|cost

With GPU_STREAMOPS_CP_WAIT=1 the wait takes signal memory only (MEM=signal); any other memory fails.
"""

import ctypes
import os
import sys
import time

import torch

MEM = os.environ.get("MEM", "uncached")
SECS = float(os.environ.get("SECS", "3"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
WAIT_GTE = 0x0
EXT_UNCACHED, EXT_SIGNAL = 0x3, 0x2


def hip_lib():
    torch.cuda.init()
    with open("/proc/self/maps") as f:
        path = next(line.split()[-1] for line in f if "libamdhip64.so" in line)
    hip = ctypes.CDLL(path)
    hip.hipStreamWaitValue32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint,
        ctypes.c_uint32,
    ]
    hip.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    hip.hipHostMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    hip.hipMemsetD32Async.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    return hip


def check(err, what):
    assert err == 0, f"{what}: hip error {err}"


class Flag:
    """A 32-bit flag (8 bytes allocated) of one memory kind. raise_to writes it from the host (host memory) or
    with a memset on a side stream of its own, never the null stream: a stream blocked by the wait must not
    hold up the write."""

    def __init__(self, hip, kind):
        self.hip, self.kind, self.ptr, self.t = hip, kind, ctypes.c_void_p(), None
        self.side = torch.cuda.Stream()
        if kind == "uncached":
            check(hip.hipExtMallocWithFlags(ctypes.byref(self.ptr), 8, EXT_UNCACHED), "uncached")
        elif kind == "signal":
            check(hip.hipExtMallocWithFlags(ctypes.byref(self.ptr), 8, EXT_SIGNAL), "signal")
        elif kind == "host":
            check(hip.hipHostMalloc(ctypes.byref(self.ptr), 8, 0), "host")
        else:
            assert kind == "device", kind
            self.t = torch.zeros(2, dtype=torch.int32, device="cuda")
            self.ptr = ctypes.c_void_p(self.t.data_ptr())
        self.raise_to(0)

    def raise_to(self, v):
        if self.kind == "host":
            ctypes.c_uint32.from_address(self.ptr.value).value = v
        else:
            check(
                self.hip.hipMemsetD32Async(self.ptr, v, 2, ctypes.c_void_p(self.side.cuda_stream)), "memset"
            )
            self.side.synchronize()

    def wait(self, stream, v):
        check(
            self.hip.hipStreamWaitValue32(
                ctypes.c_void_p(stream.cuda_stream), self.ptr, v, WAIT_GTE, 0xFFFFFFFF
            ),
            "wait",
        )


def run_check(hip):
    s1 = torch.cuda.Stream()
    x = torch.zeros(1, dtype=torch.int32, device="cuda")
    print(f"GPU_STREAMOPS_CP_WAIT={os.environ.get('GPU_STREAMOPS_CP_WAIT')}", flush=True)
    # one kind per process (KINDS=signal): a rejected wait leaves its error for torch's next call
    for kind in os.environ.get("KINDS", "uncached device signal host").split():
        try:
            flag = Flag(hip, kind)
        except AssertionError as e:
            print(f"CHECK {kind:9s} alloc failed: {e}", flush=True)
            continue
        x.zero_()
        torch.cuda.synchronize()
        done = torch.cuda.Event(enable_timing=False)
        with torch.cuda.stream(s1):
            try:
                flag.wait(s1, 1)
            except AssertionError as e:
                print(f"CHECK {kind:9s} {e}", flush=True)
                continue
            x.fill_(7)
            done.record(s1)
        time.sleep(0.05)
        early = done.query()
        t0 = time.perf_counter()
        flag.raise_to(1)
        done.synchronize()
        dt = (time.perf_counter() - t0) * 1e6
        print(
            f"CHECK {kind:9s} ran early: {early}  marker {x.item()}  raise -> marker done {dt:.0f} us (host side)",
            flush=True,
        )


def run_gemm(hip):
    import triton
    import triton.language as tl

    @triton.jit
    def nap_kernel(p, steps):
        v = tl.load(p)
        for _ in range(steps):
            v = tl.inline_asm_elementwise(
                "s_sleep 8\n v_mov_b32 $0, $1", "=v,v", [v], dtype=tl.int32, is_pure=False, pack=1
            )
        tl.store(p, v)

    bf16 = torch.bfloat16
    A = torch.randn(8192, 8192, device="cuda").to(bf16)
    B = torch.randn(8192, 8192, device="cuda").to(bf16)
    D = torch.empty(8192, 8192, dtype=bf16, device="cuda")
    s_gemm, s_load = torch.cuda.Stream(), torch.cuda.Stream()
    nap_buf = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = Flag(hip, MEM)
    target = 0

    with torch.cuda.stream(s_gemm):
        for _ in range(5):
            torch.matmul(A, B.t(), out=D)
    nap_kernel[(1,)](nap_buf, 10, num_warps=1)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(s_gemm):
        e0.record(s_gemm)
        for _ in range(20):
            torch.matmul(A, B.t(), out=D)
        e1.record(s_gemm)
    torch.cuda.synchronize()
    k = int(SECS * 1e3 / (e0.elapsed_time(e1) / 20))
    flop = 2.0 * 8192**3

    for r in range(ROUNDS):
        for mode in ("alone", "cpwait", "nap"):
            torch.cuda.synchronize()
            time.sleep(1.0)
            stop = torch.cuda.Event()
            if mode == "cpwait":
                target += 1
                with torch.cuda.stream(s_load):
                    flag.wait(s_load, target)
                    stop.record(s_load)
            elif mode == "nap":
                with torch.cuda.stream(s_load):
                    for _ in range(int(k * 1.6)):
                        nap_kernel[(1,)](nap_buf, 4000, num_warps=1)
            g0, g1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s_gemm):
                g0.record(s_gemm)
                for _ in range(k):
                    torch.matmul(A, B.t(), out=D)
                g1.record(s_gemm)
            g1.synchronize()
            early = mode == "cpwait" and stop.query()
            if mode == "cpwait":
                flag.raise_to(target)
            torch.cuda.synchronize()
            ms = g0.elapsed_time(g1)
            note = "  WAIT PASSED EARLY" if early else ""
            print(
                f"GEMM round {r} {mode:6s} {flop * k / (ms * 1e-3) / 1e12:7.1f} TFLOP/s ({ms:.0f} ms){note}",
                flush=True,
            )


def run_cost(hip):
    """GPU time of k waits that are already satisfied (each its own flag), back to back on one stream, against
    a join-like kernel; per k the median over 200 repeats."""
    import statistics

    import triton
    import triton.language as tl

    @triton.jit
    def poll_kernel(p):
        tl.load(p)

    s = torch.cuda.Stream()
    flags = [Flag(hip, MEM) for _ in range(16)]
    for f in flags:
        f.raise_to(1)
    buf = torch.zeros(1, dtype=torch.int32, device="cuda")
    with torch.cuda.stream(s):
        poll_kernel[(1,)](buf)
    torch.cuda.synchronize()
    for k in (0, 1, 2, 4, 8, 16):
        ts = []
        for _ in range(200):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s):
                poll_kernel[(1,)](buf)
                e0.record(s)
                for f in flags[:k]:
                    f.wait(s, 1)
                poll_kernel[(1,)](buf)
                e1.record(s)
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        print(
            f"COST waits {k:2d}: {statistics.median(ts):7.1f} us (p90 {sorted(ts)[179]:7.1f}) incl. one tiny kernel",
            flush=True,
        )


def main():
    hip = hip_lib()
    {"check": run_check, "gemm": run_gemm, "cost": run_cost}[sys.argv[1]](hip)


if __name__ == "__main__":
    main()
