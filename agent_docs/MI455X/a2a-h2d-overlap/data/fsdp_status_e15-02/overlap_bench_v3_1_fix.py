#!/usr/bin/env python3
"""Interference matrix v3.1 with the MI455X overlap fixes as switches.

The measurement loop, sizes and the 16 scenarios are overlap_bench_v3_1.py's. Added: the four copy-first
scenarios (kind copy+comm: the copies enqueued before the collective), a CHECK of both collectives'
results (and of one H2D and one D2H when COPY_PATH=hsa) before timing, and these switches, all off by
default, i.e. the bench as shipped:

  COMM_MODE=ce    the all-gather on a communicator with cta_policy=ZERO whose input and output are
                  ncclMemAlloc memory registered as symmetric windows (RCCL's CE path): the copy engines
                  write every peer's chunk straight into the output, no pass through RCCL's scratch buffer
  AG_INPLACE=1    the all-gather input is this rank's chunk of its output, as FSDP2 does
  RS_MODE=a2a     the reduce-scatter as all_to_all_single on that communicator (copy engines) plus a sum
                  of the world received chunks on the comm stream; RCCL 2.32 has no copy-engine
                  reduce-scatter. a2a_nosum / sum_only run only one of the two halves (not a valid
                  reduce-scatter: its CHECK is skipped), to split the cost of RS_MODE=a2a
  RS_MODE=ce      reduce_scatter_tensor on that communicator, input and output registered windows (lets
                  newer RCCL builds pick a copy-engine / symmetric path, e.g. with RCCL_CE_REDUCESCATTER=1)
  COPY_PATH=hsa   H2D / D2H with hsa_amd_memory_async_copy_on_engine on SDMA engine COPY_ENGINE (default
                  3), away from engines 0-2 that the collectives use; HIP puts its copies on engine 0 and
                  cannot pick another. Each copy waits on the previous one's signal, and a component's
                  time runs from the host issue of its first copy to the DMA end of its last, so time
                  queued behind other work on the engine counts.
  FIX=1           COMM_MODE=ce RS_MODE=a2a COPY_PATH=hsa, unless set otherwise

  GEMM_KERNEL=p<G>w<W>  not a fix, a probe: the GEMM on Primus-Turbo's Triton _bf16_persistent_gemm_kernel
                  (256x256x64 tiles, 2 stages, as gemm_triton_kernel launches on gfx1250) with G workgroups and
                  num_warps W, so 256 - G CUs stay free for the communication's kernels. Needs primus_turbo on
                  PYTHONPATH; its result is checked against torch.mm.
"""
import ctypes
import json
import os
import re
import statistics
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

WARMUP = 3
ITERS = 10
NCCL_CTA_POLICY_ZERO = 2
NCCL_WIN_COLL_SYMMETRIC = 1


def env(name, default, fix_value=None):
    if name in os.environ:
        return os.environ[name]
    if fix_value is not None and os.environ.get("FIX") == "1":
        return fix_value
    return default


def loaded_lib(stem, fallback):
    """The library ``stem`` that torch already loaded (its file name differs between packagings)."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            if stem in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL(fallback)


def window(group, numel, dtype):
    """``numel`` elements of ncclMemAlloc memory registered as a symmetric window of ``group``.
    Never freed: on RCCL 2.32 ncclMemFree after ncclCommWindowDeregister corrupts the heap."""
    lib = loaded_lib("librccl", "librccl.so.1")
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.ncclMemAlloc.argtypes = [ctypes.POINTER(vp), sz]
    lib.ncclCommWindowRegister.argtypes = [vp, vp, sz, ctypes.POINTER(vp), ctypes.c_int]
    nbytes = numel * dtype.itemsize
    comm = vp(group._get_backend(torch.device("cuda"))._comm_ptr())
    ptr, win = vp(), vp()
    if lib.ncclMemAlloc(ctypes.byref(ptr), nbytes):
        raise RuntimeError("ncclMemAlloc failed")
    if lib.ncclCommWindowRegister(comm, ptr, nbytes, ctypes.byref(win), NCCL_WIN_COLL_SYMMETRIC):
        raise RuntimeError("ncclCommWindowRegister failed")
    cai = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr.value, False), "version": 3}
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda").view(dtype)


def triton_gemm(spec, a, b, c):
    """c = a @ b on Primus-Turbo's _bf16_persistent_gemm_kernel, ``spec`` = p<G>w<W>."""
    f = re.fullmatch(r"p(\d+)w(\d+)", spec)
    if not f:
        raise ValueError(f"GEMM_KERNEL={spec}: expected p<workgroups>w<num_warps>")
    grid, warps = int(f[1]), int(f[2])
    import primus_turbo.pytorch  # noqa: F401  (gemm_kernel imported first is a circular import)
    import primus_turbo.triton.gemm.gemm_kernel as tk

    tile, bk = 256, 64
    m, k = a.shape
    n = b.shape[1]
    tm, tn = -(-m // tile), -(-n // tile)
    group_m = 8 if min(tm, tn) < 16 else 4
    chunk = min(32, max(1, grid // tk.NUM_XCDS)) if grid < tm * tn else (64 if tm * tn > 1024 else 32)

    def run():
        tk._bf16_persistent_gemm_kernel[(grid,)](
            a, b, c, m, n, k, a.stride(0), b.stride(1), c.stride(0), c.stride(1),
            stride_ak=a.stride(1), stride_bk=b.stride(0),
            BLOCK_SIZE_M=tile, BLOCK_SIZE_N=tile, BLOCK_SIZE_K=bk, GROUP_SIZE_M=group_m,
            NUM_SMS=grid, NUM_XCDS=tk.NUM_XCDS, CHUNK_SIZE=chunk,
            EVEN_K=k % bk == 0, EVEN_M=m % tile == 0, EVEN_N=n % tile == 0,
            A_LOAD_ALIGNED=True, B_LOAD_ALIGNED=True, CACHE_MODIFIER_A=".ca", CACHE_MODIFIER_B=".ca",
            num_warps=warps, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1,
        )

    return run


class CopyTime(ctypes.Structure):
    _fields_ = [("start", ctypes.c_uint64), ("end", ctypes.c_uint64)]


class HsaCopy:
    """Host <-> device copies on one SDMA engine through ROCr, outside any HIP stream.
    hsa_agent_t and hsa_signal_t are one-uint64 structs, passed as plain uint64 (same registers)."""

    def __init__(self, dev, engine):
        lib = loaded_lib("/libhsa-runtime64.so", "libhsa-runtime64.so.1")
        u64, vp = ctypes.c_uint64, ctypes.c_void_p
        self.agent_cb = ctypes.CFUNCTYPE(ctypes.c_int, u64, vp)
        lib.hsa_iterate_agents.argtypes = [self.agent_cb, vp]
        lib.hsa_agent_get_info.argtypes = [u64, ctypes.c_int, vp]
        lib.hsa_system_get_info.argtypes = [ctypes.c_int, vp]
        lib.hsa_amd_signal_create.argtypes = [ctypes.c_int64, ctypes.c_uint32, vp, u64, ctypes.POINTER(u64)]
        lib.hsa_signal_destroy.argtypes = [u64]
        lib.hsa_signal_load_scacquire.argtypes = [u64]
        lib.hsa_signal_load_scacquire.restype = ctypes.c_int64
        # (dst, dst_agent, src, src_agent, size, num_dep_signals, dep_signals, completion_signal,
        #  engine_id mask, force_copy_on_sdma)
        lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
            vp, u64, vp, u64, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(u64), u64, ctypes.c_int, ctypes.c_bool,
        ]
        lib.hsa_amd_profiling_async_copy_enable.argtypes = [ctypes.c_bool]
        lib.hsa_amd_profiling_get_async_copy_time.argtypes = [u64, ctypes.POINTER(CopyTime)]
        self.lib = lib
        self.check(lib.hsa_init())  # HIP has initialized HSA already; this only takes a reference
        self.check(lib.hsa_amd_profiling_async_copy_enable(True))
        freq = u64()
        self.check(lib.hsa_system_get_info(3, ctypes.byref(freq)))  # HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY
        self.ms_per_tick = 1e3 / freq.value
        self.engine_mask = 1 << engine
        self.gpu, self.cpu = self.agents(dev)

    def check(self, status):
        if status not in (0, 1):  # HSA_STATUS_SUCCESS, HSA_STATUS_INFO_BREAK
            raise RuntimeError(f"HSA runtime error 0x{status:x}")

    def info_u32(self, agent, attribute):
        value = ctypes.c_uint32()
        self.check(self.lib.hsa_agent_get_info(agent, attribute, ctypes.byref(value)))
        return value.value

    def agents(self, dev):
        """(GPU agent of torch device ``dev``, matched by PCI location, first CPU agent)."""
        found = []
        cb = self.agent_cb(lambda agent, _: found.append(agent) or 0)
        self.check(self.lib.hsa_iterate_agents(cb, None))
        props = torch.cuda.get_device_properties(dev)
        want = (props.pci_domain_id, props.pci_bus_id, props.pci_device_id)
        gpu = cpu = None
        for agent in found:
            kind = self.info_u32(agent, 17)  # HSA_AGENT_INFO_DEVICE: 0 CPU, 1 GPU
            if kind == 0 and cpu is None:
                cpu = agent
            elif kind == 1:
                bdf = self.info_u32(agent, 0xA006)  # HSA_AMD_AGENT_INFO_BDFID
                domain = self.info_u32(agent, 0xA00F)  # HSA_AMD_AGENT_INFO_DOMAIN
                if (domain, bdf >> 8, (bdf >> 3) & 0x1F) == want:
                    gpu = agent
        if gpu is None or cpu is None:
            raise RuntimeError(f"no HSA agents for device {dev} at PCI {want}")
        return gpu, cpu

    def now(self):
        ts = ctypes.c_uint64()
        self.check(self.lib.hsa_system_get_info(2, ctypes.byref(ts)))  # HSA_SYSTEM_INFO_TIMESTAMP
        return ts.value

    def launch(self, dst, src, h2d, count):
        """Enqueue ``count`` copies src -> dst back to back; returns a function that waits for them and
        returns the ms from the first copy's host issue to the last copy's DMA end."""
        nbytes = src.numel() * src.element_size()
        dst_agent, src_agent = (self.gpu, self.cpu) if h2d else (self.cpu, self.gpu)
        sigs = []
        for _ in range(count):
            s = ctypes.c_uint64()
            self.check(self.lib.hsa_amd_signal_create(1, 0, None, 0, ctypes.byref(s)))
            sigs.append(s.value)
        issued = self.now()
        for i, sig in enumerate(sigs):
            dep = (ctypes.c_uint64 * 1)(sigs[i - 1]) if i else None
            self.check(self.lib.hsa_amd_memory_async_copy_on_engine(
                dst.data_ptr(), dst_agent, src.data_ptr(), src_agent, nbytes,
                1 if i else 0, dep, sig, self.engine_mask, True))

        def finish():
            last = sigs[-1]
            while self.lib.hsa_signal_load_scacquire(last) != 0:
                pass
            # the DMA end timestamp can land a moment after the signal reaches 0
            t, deadline = CopyTime(), time.monotonic() + 1.0
            while True:
                self.check(self.lib.hsa_amd_profiling_get_async_copy_time(last, ctypes.byref(t)))
                if t.end or time.monotonic() > deadline:
                    break
            if not t.end:
                raise RuntimeError("no async-copy end timestamp")
            for sig in sigs:
                self.check(self.lib.hsa_signal_destroy(sig))
            return (t.end - issued) * self.ms_per_tick

        return finish


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    torch.cuda.set_device(local)
    dev = torch.cuda.current_device()

    torch.backends.cuda.matmul.allow_tf32 = True

    # --- sizes ---
    # collective: per-rank shard, bf16
    shard_mb = int(os.environ.get("SHARD_MB", 64))
    shard_el = shard_mb * 1024 * 1024 // 2
    copy_mb = int(os.environ.get("COPY_MB", 256))
    copy_el = copy_mb * 1024 * 1024 // 2
    gemm_n = int(os.environ.get("GEMM_N", 6144))
    inner_comm = int(os.environ.get("INNER_COMM", 8))
    inner_copy = int(os.environ.get("INNER_COPY", 8))
    inner_gemm = int(os.environ.get("INNER_GEMM", 4))
    comm_side = os.environ.get("COMM_STREAM", "side") == "side"

    # --- fixes ---
    comm_mode = env("COMM_MODE", "default", "ce")
    rs_mode = env("RS_MODE", "rccl", "a2a")
    ag_inplace = env("AG_INPLACE", "0") == "1"
    copy_path = env("COPY_PATH", "hip", "hsa")
    copy_engine = int(env("COPY_ENGINE", "3"))
    gemm_kernel = os.environ.get("GEMM_KERNEL", "hipblaslt")
    rs_modes = ("rccl", "ce", "a2a", "a2a_nosum", "sum_only")
    if comm_mode not in ("default", "ce") or rs_mode not in rs_modes or copy_path not in ("hip", "hsa"):
        raise ValueError(f"COMM_MODE={comm_mode} RS_MODE={rs_mode} COPY_PATH={copy_path}")

    dt = torch.bfloat16
    ce = None
    if comm_mode == "ce" or rs_mode != "rccl":
        opts = dist.ProcessGroupNCCL.Options()
        opts.config.cta_policy = NCCL_CTA_POLICY_ZERO
        ce = dist.new_group(backend="nccl", pg_options=opts)
        dist.barrier(group=ce, device_ids=[dev])  # creates the communicator the windows register with
    ag_group = ce if comm_mode == "ce" else None

    def ag_buffer(numel):
        return window(ce, numel, dt) if comm_mode == "ce" else torch.empty(numel, dtype=dt, device=dev)

    # all-gather: input [shard], output [world*shard]
    ag_out = ag_buffer(world * shard_el)
    ag_in = ag_out.narrow(0, rank * shard_el, shard_el) if ag_inplace else ag_buffer(shard_el)
    # reduce-scatter: input [world*shard], output [shard]
    if rs_mode == "ce":
        rs_in = window(ce, world * shard_el, dt)
        rs_out = window(ce, shard_el, dt)
    elif rs_mode != "rccl":
        rs_in = window(ce, world * shard_el, dt)
        rs_recv = window(ce, world * shard_el, dt)
    else:
        rs_in = torch.empty(world * shard_el, dtype=dt, device=dev)
    if rs_mode != "ce":
        rs_out = torch.empty(shard_el, dtype=dt, device=dev)

    host = torch.empty(copy_el, dtype=dt, pin_memory=True)
    host.normal_(0, 0.02)
    devbuf = torch.empty(copy_el, dtype=dt, device=dev)

    a = torch.randn(gemm_n, gemm_n, dtype=dt, device=dev)
    b = torch.randn(gemm_n, gemm_n, dtype=dt, device=dev)
    c = torch.empty(gemm_n, gemm_n, dtype=dt, device=dev)

    s_comm = torch.cuda.Stream() if comm_side else None
    s_copy = torch.cuda.Stream()
    s_comp = torch.cuda.Stream()

    def ag_once():
        dist.all_gather_into_tensor(ag_out, ag_in, group=ag_group)

    def rs_once():
        if rs_mode in ("rccl", "ce"):
            dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM, group=ce if rs_mode == "ce" else None)
            return
        if rs_mode != "sum_only":
            dist.all_to_all_single(rs_recv, rs_in, group=ce)
        if rs_mode != "a2a_nosum":
            torch.sum(rs_recv.view(world, shard_el), dim=0, out=rs_out)

    if gemm_kernel == "hipblaslt":
        def gemm_once():
            torch.mm(a, b, out=c)
    else:
        gemm_once = triton_gemm(gemm_kernel, a, b, c)

    def f_ag():
        for _ in range(inner_comm):
            ag_once()

    def f_rs():
        for _ in range(inner_comm):
            rs_once()

    def f_h2d():
        for _ in range(inner_copy):
            devbuf.copy_(host, non_blocking=True)

    def f_d2h():
        for _ in range(inner_copy):
            host.copy_(devbuf, non_blocking=True)

    def f_gemm():
        for _ in range(inner_gemm):
            gemm_once()

    # --- CHECK: small integers, so every sum is exact in bf16 whatever the order ---
    gen = torch.Generator(device=dev)

    def ints(r, n, salt):
        gen.manual_seed(1000 * salt + r)
        return torch.randint(-8, 9, (n,), generator=gen, dtype=torch.int16, device=dev).to(dt)

    ag_in.copy_(ints(rank, shard_el, 1))
    rs_in.copy_(ints(rank, world * shard_el, 2))
    torch.cuda.synchronize()
    with torch.cuda.stream(s_comm):
        ag_once()
        rs_once()
    torch.cuda.synchronize()
    checks = {"AG": torch.equal(ag_out, torch.cat([ints(r, shard_el, 1) for r in range(world)]))}
    if rs_mode in ("rccl", "ce", "a2a"):
        want = torch.zeros(shard_el, dtype=torch.float32, device=dev)
        for r in range(world):
            want += ints(r, world * shard_el, 2).narrow(0, rank * shard_el, shard_el).float()
        checks["RS"] = torch.equal(rs_out.float(), want)
        del want

    hsa = None
    if copy_path == "hsa":
        hsa = HsaCopy(dev, copy_engine)
        torch.cuda.synchronize()
        hsa.launch(devbuf, host, True, 1)()
        checks["H2D"] = torch.equal(devbuf.cpu(), host)
        devbuf.normal_(0, 0.02)
        torch.cuda.synchronize()
        hsa.launch(host, devbuf, False, 1)()
        checks["D2H"] = torch.equal(host, devbuf.cpu())
    if gemm_kernel != "hipblaslt":
        gemm_once()
        ref = torch.mm(a, b).float()
        checks["GEMM"] = ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2
        del ref
    flags = torch.tensor(list(checks.values()), dtype=torch.int32, device=dev)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    fixes = "comm_mode=%s rs_mode=%s ag_inplace=%d copy_path=%s%s gemm=%s" % (
        comm_mode, rs_mode, ag_inplace, copy_path, " engine=%d" % copy_engine if hsa else "", gemm_kernel)
    passed = bool(flags.all())
    if rank == 0:
        print("CHECK %s %s (%s)" % ("PASS" if passed else "FAIL", fixes,
              " ".join("%s=%s" % (n, "ok" if f else "BAD") for n, f in zip(checks, flags.tolist()))), flush=True)
    if not passed:
        raise SystemExit(1)

    for t in (ag_in, ag_out, rs_in, rs_out):
        t.normal_(0, 0.02)

    # bytes moved per one call (for rate reporting)
    # NCCL busbw convention: AG/RS busbw = algbw * (n-1)/n (NOT the 2(n-1)/n of allreduce)
    ag_bytes = (world - 1) / world * (shard_el * world * 2)
    rs_bytes = (world - 1) / world * (shard_el * world * 2)
    copy_bytes = copy_el * 2
    gemm_flops = 2.0 * gemm_n ** 3

    def on_stream(fn, st):
        """Enqueue fn between two events on st (None: the default stream); returns its ms getter."""
        def launch():
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            if st is None:
                e0.record()
                fn()
                e1.record()
            else:
                with torch.cuda.stream(st):
                    e0.record(st)
                    fn()
                    e1.record(st)
            return lambda: e0.elapsed_time(e1)
        return launch

    if hsa is None:
        l_h2d, l_d2h = on_stream(f_h2d, s_copy), on_stream(f_d2h, s_copy)
    else:
        l_h2d = lambda: hsa.launch(devbuf, host, True, inner_copy)  # noqa: E731
        l_d2h = lambda: hsa.launch(host, devbuf, False, inner_copy)  # noqa: E731

    COMPONENTS = {
        "AG":   (on_stream(f_ag, s_comm), ag_bytes * inner_comm, "GB/s"),
        "RS":   (on_stream(f_rs, s_comm), rs_bytes * inner_comm, "GB/s"),
        "H2D":  (l_h2d, copy_bytes * inner_copy, "GB/s"),
        "D2H":  (l_d2h, copy_bytes * inner_copy, "GB/s"),
        "GEMM": (on_stream(f_gemm, s_comp), gemm_flops * inner_gemm, "TFLOP/s"),
    }

    def measure(names):
        for _ in range(WARMUP):
            done = [COMPONENTS[n][0]() for n in names]
            torch.cuda.synchronize()
            for d in done:
                d()
            dist.barrier()
        ts = {n: [] for n in names}
        for _ in range(ITERS):
            done = {n: COMPONENTS[n][0]() for n in names}
            torch.cuda.synchronize()
            for n in names:
                ts[n].append(done[n]())
            dist.barrier()
        out = {}
        for n in names:
            ms = statistics.median(ts[n])
            _, amount, unit = COMPONENTS[n]
            rate = amount / (ms * 1e-3)
            rate = rate / 1e9 if unit == "GB/s" else rate / 1e12
            out[n] = {"ms": round(ms, 3), "rate": round(rate, 1), "unit": unit}
        return out

    SCENARIOS = [
        ("solo", ["AG"]), ("solo", ["RS"]), ("solo", ["H2D"]),
        ("solo", ["D2H"]), ("solo", ["GEMM"]),
        ("comm+copy", ["AG", "H2D"]), ("comm+copy", ["AG", "D2H"]),
        ("comm+copy", ["RS", "H2D"]), ("comm+copy", ["RS", "D2H"]),
        ("copy+comm", ["H2D", "AG"]), ("copy+comm", ["D2H", "AG"]),
        ("copy+comm", ["H2D", "RS"]), ("copy+comm", ["D2H", "RS"]),
        ("comm+comp", ["AG", "GEMM"]), ("comm+comp", ["RS", "GEMM"]),
        ("comp+copy", ["GEMM", "H2D"]), ("comp+copy", ["GEMM", "D2H"]),
        ("triple", ["AG", "GEMM", "D2H"]),
        ("triple", ["RS", "GEMM", "D2H"]),
        ("triple", ["RS", "GEMM", "H2D"]),
    ]

    kinds = os.environ.get("KINDS", "").strip()
    if kinds:
        keep = set(kinds.split(","))
        scen = [x for x in SCENARIOS if x[0] in keep]
    else:
        scen = SCENARIOS

    results = []
    solo = {}
    for kind, names in scen:
        r = measure(names)
        if kind == "solo":
            solo[names[0]] = r[names[0]]["rate"]
        for n in names:
            base = solo.get(n)
            r[n]["pct_of_solo"] = round(100.0 * r[n]["rate"] / base, 1) if base else None
        results.append({"kind": kind, "combo": "+".join(names), "components": r})
        if rank == 0:
            print("PROG %-10s %-16s %s" % (kind, "+".join(names),
                  "  ".join("%s=%.1f%s %s%%" % (n, r[n]["rate"],
                  "GB/s" if r[n]["unit"] == "GB/s" else "TF",
                  ("%.1f" % r[n]["pct_of_solo"]) if r[n]["pct_of_solo"] else "-") for n in names)),
                  flush=True)

    if rank == 0:
        meta = {"world": world, "shard_mb": shard_mb, "copy_mb": copy_mb,
                "gemm_n": gemm_n, "inner": [inner_comm, inner_copy, inner_gemm],
                "iters": ITERS, "torch": torch.__version__,
                "comm_stream": "side" if comm_side else "default",
                "nc_env": os.environ.get("NCCL_MAX_NCHANNELS", "default"),
                "fix": {"comm_mode": comm_mode, "rs_mode": rs_mode, "ag_inplace": ag_inplace,
                        "copy_path": copy_path, "copy_engine": copy_engine if hsa else None},
                "gemm_kernel": gemm_kernel}
        out = {"meta": meta, "results": results}
        with open(os.environ.get("OUT", "/tmp/overlap.json"), "w") as f:
            json.dump(out, f, indent=1)
        print("WROTE", os.environ.get("OUT", "/tmp/overlap.json"), flush=True)
    dist.barrier()
    # the windows cannot be released on RCCL 2.32, and tearing the communicator down under them crashes
    if ce is None:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
