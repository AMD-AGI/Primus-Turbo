###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""RCCL collectives overlapped with GEMMs on separate streams: how much of the shorter side is hidden,
and how much each side slows the other down.

Every point runs the GEMM work and the communication alone and together (ranks aligned by a barrier,
the launch queued behind a GPU sleep so host time is hidden, median of iterations, max over ranks):

    gemm      the GEMM work alone on a plain stream (us)
    comm      the communication alone on the default communicator (us)
    gemm_v    the GEMM work alone under the variant (its CU-masked stream)
    comm_v    the communication alone under the variant (its communicator)
    ov        both on two streams: the span from the first start to the last end
    gemm@ov   the GEMM work's own start-to-end inside ``ov``; gemm@ov / gemm is its slowdown
    comm@ov   the communication's own start-to-end inside ``ov``; comm@ov / comm is its slowdown
    hidden    (gemm + comm - ov) / (gemm + comm - ideal): the share of the hideable time hidden, where
              ideal is the span without interference (max(gemm, comm) when neither leads)
    speedup   (gemm + comm) / ov
    check     both outputs of an overlapped run match the same work run alone (synthetic, knobs)

``gemm`` and ``comm`` are the default setup run alone, so every variant is scored against the same
serial baseline and pays for whatever it slows down.

Variants (join with ``+``, e.g. ``cta16+cu32``):

    default   the WORLD communicator, the GEMM on a plain stream
    ctaN      a communicator pinned to N CTAs (``ncclConfig`` minCTAs = maxCTAs = N)
    ce        a communicator with ``NCCL_CTA_POLICY_ZERO`` and its buffers registered as its symmetric
              window: AllGather and AllToAll on the copy engines, AllReduce too with
              RCCL_CE_ALLREDUCE=1; ReduceScatter stays on CUs
    hiprio    a communicator on a high-priority stream
    cuN       the GEMM on a stream masked off N CUs (``hipExtStreamCreateWithCUMask``), left to RCCL
    mori      AllGather only: mori's ``AllgatherSdma`` (the amd_mori wheel), one workgroup that posts
              the copies to the SDMA engines and waits for the peers' flags; the result stays in
              mori's symmetric transit buffer. Needs MORI_ENABLE_SDMA=1; in a container without
              /opt/rocm also MORI_DISABLE_TOPO=1 and MORI_RDMA_DEVICES=none

Leads: ``none`` releases both together; ``gemm`` holds the communication back by --lead-frac of the
GEMM time, so it launches into a device the GEMM already fills (the usual order in training);
``comm`` is the reverse. --delay gpu holds the side back behind a GPU sleep on its stream (a
one-workgroup kernel running next to the lead), --delay host by launching it from the host later.

Cases:

    baseline   GEMM TFLOPS on cubes; bus bandwidth of every collective and size per --variants
               communicator and per --cta-sweep CTA count (how many CUs RCCL needs for full bandwidth)
    synthetic  collective x size x GEMM/comm time ratio x variant x lead; the GEMM is
               [M, --gemm-nk] x [--gemm-nk, --gemm-nk] with M fitted to the ratio
    knobs      every --knob-variants on one size per collective at ratio 1
    geometry   collective x size x variant in four overlap shapes, with GEMMs and delays sized to the
               variant's communication time: comm-holds-gemm (the GEMM, half as long, starts a
               quarter into the communication), comm-then-gemm (the communication's second half
               over the GEMM's first), gemm-holds-comm and gemm-then-comm (the same with the sides
               swapped); also both released together at each ratio. Scored against both sides alone
               on the variant, with ``offset`` the measured start of the held side. --gemm-grids
               repeats it on the persistent Triton GEMM pinned to fewer workgroups than CUs, which
               leaves the rest of the CUs to the communication
    tp         Megatron TP + sequence parallel on one --dense-model layer: forward AG->GEMM and
               GEMM->RS serial, chunked over two streams, and the async-TP fused op; backward of the
               column-parallel linears with Transformer Engine's bulk overlap (AG || dgrad, RS || wgrad)
    fsdp       one layer's parameter AG || its forward GEMMs; its gradient RS || its backward GEMMs
    ddp        one --ddp-model layer's gradients all-reduced in buckets || its backward GEMMs
    moe        the EP all-to-all (RCCL, and DeepEP at --deepep-cus) || the local experts' grouped GEMMs
    mla        the MLA Ulysses latent AG-GEMM and GEMM-RS of bench_ag_gemm.py / bench_gemm_rs.py:
               unfused, fused (FlyDSL, MFMA only: not on gfx1250) and stream overlap

Knobs read at process start come from the shell and are recorded in every --jsonl row:
GPU_MAX_HW_QUEUES (streams beyond it share hardware queues and serialize), RCCL_CE_ALLREDUCE.
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=CECOLL shows whether ``ce`` takes the copy-engine path. For clocks
and power run ``amd-smi monitor -p -u -w 1 --csv --file clocks.csv`` alongside.

    torchrun --nproc_per_node 4 benchmark/ops/training/bench_rccl_gemm_overlap.py --cases baseline synthetic --jsonl ov.jsonl
    for q in 2 4 8; do
        GPU_MAX_HW_QUEUES=$q torchrun --nproc_per_node 4 benchmark/ops/training/bench_rccl_gemm_overlap.py --cases knobs --jsonl ov.jsonl
    done
"""

import argparse
import ctypes
import json
import math
import os
import statistics
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from config import DenseModelConfigs, MoEModelConfigs

MB = 1 << 20
NCCL_CTA_POLICY_ZERO = 2
NCCL_WIN_COLL_SYMMETRIC = 1
GEMM_M_ALIGN, GEMM_M_MAX = 128, 1 << 18
COLL_NAMES = {"ag": "AllGather", "rs": "ReduceScatter", "ar": "AllReduce", "a2a": "AllToAll"}
GRAD_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
ENV_KNOB_PREFIXES = ("GPU_MAX_HW_QUEUES", "HIP_FORCE_DEV_KERNARG", "NCCL_", "RCCL_", "TORCH_NCCL_")
DEFAULT_COMM = (None, False, False)
MORI = "mori"
COLUMN_PARALLEL = ("qkv", "gate_up")

PAIR_COLS = (
    "name",
    "variant",
    "lead",
    "gemm",
    "comm",
    "gemm_v",
    "comm_v",
    "ov",
    "gemm@ov",
    "comm@ov",
    "hidden",
    "speedup",
    "check",
)
MLA_COLS = ("name", "gemm", "comm", "floor", "unfused", "fused", "fused/floor")
GEO_COLS = (
    "name",
    "variant",
    "kernel",
    "geometry",
    "gemm",
    "comm",
    "offset",
    "ov",
    "gemm@ov",
    "comm@ov",
    "ideal",
    "hidden",
    "speedup",
    "check",
)
# (shape, GEMM / comm time, lead, the held side's delay as a share of the lead's own time)
GEOMETRIES = (
    ("comm-holds-gemm", 0.5, "comm", 0.25),
    ("comm-then-gemm", 1.0, "comm", 0.5),
    ("gemm-holds-comm", 2.0, "gemm", 0.25),
    ("gemm-then-comm", 1.0, "gemm", 0.5),
)
WIDTH = {"name": 58, "variant": 12, "lead": 6, "geometry": 17, "kernel": 12}
RATIO_COLS = ("speedup", "best/floor", "fused/floor")


def rnd(*shape, dtype=torch.bfloat16):
    return (torch.randn(*shape, device="cuda") * 0.02).to(dtype)


def empty(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, dtype=dtype, device="cuda")


###############################################################################
# Variants, streams, communicators
###############################################################################


class Variant:
    """One ``+``-joined variant spec (see the module docstring)."""

    def __init__(self, spec):
        self.spec, self.cta, self.ce, self.hiprio, self.cu, self.mori = spec, None, False, False, 0, False
        for tok in spec.split("+"):
            if tok == "ce":
                self.ce = True
            elif tok == "mori":
                self.mori = True
            elif tok == "hiprio":
                self.hiprio = True
            elif tok.startswith("cta") and tok[3:].isdigit():
                self.cta = int(tok[3:])
            elif tok.startswith("cu") and tok[2:].isdigit():
                self.cu = int(tok[2:])
            elif tok != "default":
                raise ValueError(f"unknown variant {tok!r} in {spec!r}")

    @property
    def comm_key(self):
        return MORI if self.mori else (self.cta, self.ce, self.hiprio)


def _loaded_lib(stem):
    """The library ``stem`` that torch already loaded (its file name differs between ROCm packagings)."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            if stem in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL(f"{stem}.so")


def _librccl():
    lib = _loaded_lib("librccl")
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.ncclMemAlloc.argtypes = [ctypes.POINTER(vp), sz]
    lib.ncclCommWindowRegister.argtypes = [vp, vp, sz, ctypes.POINTER(vp), ctypes.c_int]
    return lib


def _nccl_check(err, what):
    if err:
        raise RuntimeError(f"{what} returned ncclResult {err}")


class Window:
    """``nbytes`` of ``ncclMemAlloc`` memory registered as a symmetric window of ``group``'s
    communicator, as the byte tensor ``raw``. torch's ``register_mem_pool(symm=True)`` does the same,
    but its NCCL allocator is not built for RCCL. Registering is collective: every rank registers the
    same sizes in the same order."""

    def __init__(self, group, nbytes):
        lib = _librccl()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])  # creates the communicator
        comm = ctypes.c_void_p(group._get_backend(torch.device("cuda"))._comm_ptr())
        self.nbytes, self.ptr, self.win = nbytes, ctypes.c_void_p(), ctypes.c_void_p()
        _nccl_check(lib.ncclMemAlloc(ctypes.byref(self.ptr), nbytes), "ncclMemAlloc")
        _nccl_check(
            lib.ncclCommWindowRegister(
                comm, self.ptr, nbytes, ctypes.byref(self.win), NCCL_WIN_COLL_SYMMETRIC
            ),
            "ncclCommWindowRegister",
        )
        cai = {"shape": (nbytes,), "typestr": "|u1", "data": (self.ptr.value, False), "version": 3}
        self.raw = torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


class WindowPool:
    """The windows of one communicator, leased out as tensors and given back. On RCCL 2.32
    ncclMemFree fails after ncclCommWindowDeregister (ncclUnhandledCudaError) and the process then
    aborts on a corrupted heap, so windows are never freed: a later lease reuses the smallest free
    window that fits, and a process registers about as much as it ever holds at once."""

    def __init__(self, group):
        self.group, self.free, self.leased = group, [], {}

    def lease(self, like):
        """A tensor like ``like``, holding its values, at the start of a window."""
        nbytes = like.numel() * like.element_size()
        fits = [w for w in self.free if w.nbytes >= nbytes]
        if fits:
            win = min(fits, key=lambda w: w.nbytes)
            self.free.remove(win)
        else:
            win = Window(self.group, nbytes)
        t = win.raw[:nbytes].view(like.dtype).view(like.shape)
        t.copy_(like)
        self.leased[t.data_ptr()] = win
        return t

    def give_back(self, t):
        self.free.append(self.leased.pop(t.data_ptr()))


class CommBuffers:
    """The named tensors a collective reads or writes. ``on(group)`` returns them, or on a copy-engine
    communicator leased copies of them in its windows (RCCL takes the copy-engine path only for
    registered buffers); a tensor named twice is leased once. ``release()`` gives the leases back."""

    def __init__(self, env, **tensors):
        self.env, self.own, self._leases = env, tensors, {}

    def on(self, group):
        pool = self.env.pools.get(group)
        if pool is None:
            return SimpleNamespace(**self.own)
        if group not in self._leases:
            leased = {}
            for t in self.own.values():
                if id(t) not in leased:
                    leased[id(t)] = pool.lease(t)
            self._leases[group] = {name: leased[id(t)] for name, t in self.own.items()}
        return SimpleNamespace(**self._leases[group])

    def release(self):
        torch.cuda.synchronize()
        for group, leased in self._leases.items():
            for t in dict.fromkeys(leased.values()):
                self.env.pools[group].give_back(t)
        self._leases.clear()


def cu_masked_stream(reserve, num_cus):
    """A stream whose kernels stay off ``reserve`` CUs. The bit-to-CU mapping across XCDs and shader
    engines belongs to the runtime, so the masked-off bits are spread evenly rather than contiguous."""
    off = {int((j + 0.5) * num_cus / reserve) for j in range(reserve)}
    words = [0] * ((num_cus + 31) // 32)
    for cu in range(num_cus):
        if cu not in off:
            words[cu // 32] |= 1 << (cu % 32)
    hip = _loaded_lib("libamdhip64")
    hip.hipExtStreamCreateWithCUMask.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    stream = ctypes.c_void_p()
    err = hip.hipExtStreamCreateWithCUMask(
        ctypes.byref(stream), len(words), (ctypes.c_uint32 * len(words))(*words)
    )
    if err:
        raise RuntimeError(f"hipExtStreamCreateWithCUMask returned {err}")
    return torch.cuda.ExternalStream(stream.value)


def _sleep_cycles_per_us(cycles=10_000_000):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(2):
        start.record()
        torch.cuda._sleep(cycles)
        end.record()
    torch.cuda.synchronize()
    return cycles / (start.elapsed_time(end) * 1e3)


class Env:
    """Process-wide state: a communicator and a GEMM stream per variant, the comm stream, the sleep
    calibration. Every rank asks for the same variants in the same order, as ``new_group`` needs."""

    def __init__(self, args):
        self.args = args
        self.world = dist.group.WORLD
        self.n, self.rank = self.world.size(), self.world.rank()
        self.num_cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self.comm_stream = torch.cuda.Stream()
        self.streams = {0: torch.cuda.Stream()}
        self.groups = {DEFAULT_COMM: self.world}
        self.pools = {}
        self.cycles_per_us = _sleep_cycles_per_us()
        self.launch_sleep = int(args.launch_sleep_us * self.cycles_per_us)
        self._rate = None
        self._async_tp_streams = None

    def group(self, v):
        """The communicator of ``v``; for ``mori`` the MORI marker, once mori's shmem is up."""
        if v.mori and MORI not in self.groups:
            from mori import shmem

            boot = dist.new_group(backend="gloo")
            torch._C._distributed_c10d._register_process_group(MORI, boot)
            shmem.shmem_torch_process_group_init(MORI)
            self.groups[MORI] = MORI
        if v.comm_key not in self.groups:
            opts = dist.ProcessGroupNCCL.Options()
            if v.cta:
                opts.config.min_ctas = v.cta
                opts.config.max_ctas = v.cta
            if v.ce:
                opts.config.cta_policy = NCCL_CTA_POLICY_ZERO
            opts.is_high_priority_stream = v.hiprio
            self.groups[v.comm_key] = dist.new_group(backend="nccl", pg_options=opts)
            if v.ce:
                self.pools[self.groups[v.comm_key]] = WindowPool(self.groups[v.comm_key])
        return self.groups[v.comm_key]

    def gemm_stream(self, v=None):
        cu = v.cu if v is not None else 0
        if cu not in self.streams:
            self.streams[cu] = cu_masked_stream(cu, self.num_cus)
        return self.streams[cu]

    def gemm_rate(self):
        """FLOP/us of the --gemm-nk cube, the yardstick that sizes the synthetic GEMMs."""
        if self._rate is None:
            nk = self.args.gemm_nk
            g = Gemm(nk, nk, nk, self.args.gemm_dtype, self.args.rotate)
            self._rate = g.flops / measure(self, gemm=g)["g"]
        return self._rate

    def async_tp_streams(self):
        if self._async_tp_streams is None:
            self._async_tp_streams = SimpleNamespace(
                ag_comm=[torch.cuda.Stream() for _ in range(self.n - 1)],
                copy=[torch.cuda.Stream()],
                rs_comm=[torch.cuda.Stream() for _ in range(self.n)],
            )
        return self._async_tp_streams


###############################################################################
# Timing
###############################################################################


def measure(env, gemm=None, comm=None, gstream=None, lead="none", delay_us=0.0, warmup=None, iters=None):
    """Time ``gemm`` on ``gstream`` and ``comm`` on the comm stream, both released by one event (the
    side ``lead`` names first, the other ``delay_us`` later). The host issues the GEMM side first, so a
    communication that blocks the host (DeepEP's notify) cannot hold the GEMM back. With --delay gpu
    the held side waits behind a GPU sleep on its stream, a one-workgroup kernel spinning next to the
    lead; with --delay host the lead is issued first and the host launches the held side once the event
    has fired and the delay has passed, less the launch latency measured in the iterations so far.
    Returns each side's own start-to-end (``g``, ``c``), the span from the first start to the last end
    (``span``) and, when a side leads, the held side's start after the lead's (``offset``), in us,
    median over iterations, max over ranks."""
    args = env.args
    warmup = args.warmup if warmup is None else warmup
    iters = args.iters if iters is None else iters
    main = torch.cuda.current_stream()
    sides = [
        (key, fn, stream, held)
        for key, fn, stream, held in (
            ("g", gemm, gstream if gstream is not None else env.gemm_stream(), lead == "comm"),
            ("c", comm, env.comm_stream, lead == "gemm"),
        )
        if fn is not None
    ]
    host = args.delay == "host" and lead != "none" and delay_us > 0
    if host:
        sides.sort(key=lambda side: side[3])
    delay = int(delay_us * env.cycles_per_us)
    keys = [key for key, *_ in sides]
    staggered = lead != "none" and len(sides) == 2
    samples, latency = [], []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier(group=env.world, device_ids=[torch.cuda.current_device()])
        start = torch.cuda.Event(enable_timing=True)
        marks, wait = [], 0.0
        torch.cuda._sleep(env.launch_sleep)
        start.record(main)
        for _, fn, stream, held in sides:
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if held and host:
                wait = max(0.0, delay_us - (statistics.median(latency) if latency else 0.0))
                while not start.query():
                    pass
                until = time.perf_counter() + wait * 1e-6
                while time.perf_counter() < until:
                    pass
            stream.wait_event(start)
            with torch.cuda.stream(stream):
                if held and delay and not host:
                    torch.cuda._sleep(delay)
                t0.record(stream)
                fn()
                t1.record(stream)
            main.wait_stream(stream)
            marks.append((t0, t1, held))
        torch.cuda.synchronize()
        spans = [(start.elapsed_time(t0) * 1e3, start.elapsed_time(t1) * 1e3, held) for t0, t1, held in marks]
        offset = None
        if staggered:
            offset = next(a for a, _, h in spans if h) - next(a for a, _, h in spans if not h)
            if host:
                latency.append(offset - wait)
        if it >= warmup:
            durations = [b - a for a, b, _ in spans]
            span = max(b for _, b, _ in spans) - min(a for a, _, _ in spans)
            samples.append([*durations, span] + ([offset] if staggered else []))
    med = torch.tensor([statistics.median(col) for col in zip(*samples)], device="cuda")
    dist.all_reduce(med, op=dist.ReduceOp.MAX, group=env.world)
    vals = med.tolist()
    out = {**dict(zip(keys, vals)), "span": vals[len(keys)]}
    if staggered:
        out["offset"] = vals[-1]
    return out


def overlap(env, gemm, comm, gstream, lead, tg, tc):
    """The overlapped columns of one pair against its alone times ``tg`` / ``tc``."""
    delay = {"none": 0.0, "gemm": env.args.lead_frac * tg, "comm": env.args.lead_frac * tc}[lead]
    m = measure(env, gemm=gemm, comm=comm, gstream=gstream, lead=lead, delay_us=delay)
    serial = tg + tc
    ideal = {"none": max(tg, tc), "gemm": max(tg, delay + tc), "comm": max(tc, delay + tg)}[lead]
    return {
        "ov": m["span"],
        "gemm@ov": m["g"],
        "comm@ov": m["c"],
        "hidden": (serial - m["span"]) / (serial - ideal) if serial > ideal else float("nan"),
        "speedup": serial / m["span"],
        "lead_us": delay,
    }


def run_pairs(
    env,
    name,
    gemm,
    comm_of,
    variants,
    leads,
    tg=None,
    tc=None,
    check=None,
    flops=None,
    busbw=None,
    extra=None,
):
    """Rows of one GEMM workload against one communication workload: alone, then overlapped per
    variant and lead. ``comm_of(group)`` returns the communication callable on that communicator."""
    tg = measure(env, gemm=gemm)["g"] if tg is None else tg
    tc = measure(env, comm=comm_of(env.world))["c"] if tc is None else tc
    gemm_v, comm_v, rows = {0: tg}, {DEFAULT_COMM: tc}, []
    for v in variants:
        comm, gs = comm_of(env.group(v)), env.gemm_stream(v)
        if v.comm_key not in comm_v:
            comm_v[v.comm_key] = measure(env, comm=comm)["c"]
        if v.cu not in gemm_v:
            gemm_v[v.cu] = measure(env, gemm=gemm, gstream=gs)["g"]
        ok = check(comm, gs) if check else None
        for lead in leads:
            row = {
                "name": name,
                "variant": v.spec,
                "lead": lead,
                "gemm": tg,
                "comm": tc,
                "gemm_v": gemm_v[v.cu],
                "comm_v": comm_v[v.comm_key],
                **overlap(env, gemm, comm, gs, lead, tg, tc),
                "check": ok,
            }
            if flops:
                row["TFLOPS@ov"] = flops / row["gemm@ov"] / 1e6
            if busbw:
                row["busbw@ov"] = busbw(row["comm@ov"])
            rows.append({**row, **(extra or {})})
    return rows


def check_pair(env, gemm, comm, gstream):
    """One overlapped run of the pair; both outputs compared with the same work run alone."""
    measure(env, gemm=gemm, comm=comm, gstream=gstream, warmup=0, iters=1)
    got = comm.out.clone()
    out, ref = gemm.last()
    comm()
    torch.cuda.synchronize()
    ok = torch.allclose(out, ref, rtol=1e-2, atol=1e-2) and torch.allclose(
        got, comm.out, rtol=1e-2, atol=1e-2
    )
    flag = torch.tensor([float(ok)], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=env.world)
    return "PASS" if flag.item() else "FAIL"


###############################################################################
# Workloads
###############################################################################


class Coll:
    """One collective on fixed buffers (``bufs``: ``inp`` and ``out``). ``nbytes`` is the AllGather
    output, the ReduceScatter input, the AllReduce buffer or the per-rank AllToAll send buffer."""

    def __init__(self, env, kind, nbytes, dtype=torch.bfloat16):
        n = env.n
        numel = max(nbytes // dtype.itemsize // n, 1) * n
        self.env, self.kind, self.n, self.nbytes = env, kind, n, numel * dtype.itemsize
        if kind == "ag":
            inp, out = rnd(numel // n, dtype=dtype), empty(numel, dtype=dtype)
        elif kind == "rs":
            inp, out = rnd(numel, dtype=dtype), empty(numel // n, dtype=dtype)
        elif kind == "ar":
            # reduced in place: zeros stay finite however many times they are summed
            inp = out = torch.zeros(numel, dtype=dtype, device="cuda")
        else:
            inp, out = rnd(numel, dtype=dtype), empty(numel, dtype=dtype)
        self.bufs = CommBuffers(env, inp=inp, out=out)

    def fn(self, group):
        """The collective on ``group``; ``.out`` is the buffer it writes."""
        if group == MORI:
            return self._mori()
        b = self.bufs.on(group)
        call = {
            "ag": lambda: dist.all_gather_into_tensor(b.out, b.inp, group=group),
            "rs": lambda: dist.reduce_scatter_tensor(b.out, b.inp, group=group),
            "ar": lambda: dist.all_reduce(b.out, group=group),
            "a2a": lambda: dist.all_to_all_single(b.out, b.inp, group=group),
        }[self.kind]
        call.out = b.out
        return call

    def _mori(self):
        if self.kind != "ag":
            raise ValueError(f"variant mori runs AllGather only, not {COLL_NAMES[self.kind]}")
        if getattr(self, "_mori_op", None) is None:
            # mori.ccl's __init__ also re-exports AllGatherIntoTensor, missing from the 1.2.5 wheel, and then
            # hides every collective
            from mori.ccl.collective import AllgatherSdma

            inp = self.bufs.own["inp"]
            nbytes = inp.numel() * inp.element_size()
            self._mori_op = AllgatherSdma(
                self.env.rank,
                self.n,
                input_buffer_size=nbytes,
                output_buffer_size=nbytes * self.n,
                copy_output_to_user=False,
            )
        op, inp = self._mori_op, self.bufs.own["inp"]
        out = op.get_output_transit_buffer(inp.dtype)[: inp.numel() * self.n]

        def call():
            op(inp, out, inp.numel(), stream=torch.cuda.current_stream(), capturing=True)

        call.out = out
        return call

    def release(self):
        self.bufs.release()
        self._mori_op = None

    def busbw(self, us):
        """nccl-tests bus bandwidth, GB/s."""
        factor = 2 * (self.n - 1) / self.n if self.kind == "ar" else (self.n - 1) / self.n
        return self.nbytes * factor / (us * 1e3)


def triton_gemm(grid):
    """C = A @ B^T on Primus-Turbo's persistent Triton BF16 kernel, pinned to ``grid`` workgroups in
    place of the grid its heuristic picks."""
    import primus_turbo.pytorch  # noqa: F401  (gemm_kernel imported first is a circular import)
    import primus_turbo.triton.gemm.gemm_kernel as tk

    select = tk.offline_select_bf16

    def pinned(*args):
        bm, bn, bk, gm, _, _, ca, cb = select(*args)
        return bm, bn, bk, gm, grid, min(32, max(1, grid // tk.NUM_XCDS)), ca, cb

    def fn(a, b, out):
        tk.offline_select_bf16 = pinned
        try:
            tk.gemm_triton_kernel(a, b, trans_b=True, out=out)
        finally:
            tk.offline_select_bf16 = select

    return fn


class Gemm:
    """C = A @ B^T on [M, K] x [N, K], cycling over ``rotate`` copies of A and C so back-to-back calls
    do not find their operands in cache. fp8 is Primus-Turbo tensorwise E4M3, quantization included.
    ``grid`` > 0 runs bf16 on the persistent Triton kernel with that many workgroups (triton_gemm)."""

    def __init__(self, M, N, K, dtype="bf16", rotate=1, grid=0):
        self.M, self.N, self.K, self.dtype, self.grid = M, N, K, dtype, grid
        self.flops = 2 * M * N * K
        self.a = [rnd(M, K) for _ in range(rotate)]
        self.b = rnd(N, K)
        self.c = [empty(M, N) for _ in range(rotate)]
        self.calls = 0
        if grid:
            assert dtype == "bf16", "the Triton grid override is bf16 only"
            self._triton = triton_gemm(grid)
        if dtype == "fp8":
            from primus_turbo.pytorch.core.low_precision import (
                Float8QuantConfig,
                Format,
                ScalingGranularity,
            )
            from primus_turbo.pytorch.ops import gemm_fp8

            config = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.TENSORWISE)
            self._fp8 = lambda a: gemm_fp8(a, self.b, trans_b=True, config=config)

    def __call__(self):
        j = self.calls % len(self.a)
        self.calls += 1
        if self.dtype == "fp8":
            self.c[j] = self._fp8(self.a[j])
        elif self.grid:
            self._triton(self.a[j], self.b, self.c[j])
        else:
            torch.matmul(self.a[j], self.b.t(), out=self.c[j])

    def last(self):
        """The last call's output and the same product recomputed now."""
        j = (self.calls - 1) % len(self.a)
        out = self.c[j].clone()
        return out, (self._fp8(self.a[j]) if self.dtype == "fp8" else self.a[j] @ self.b.t())


def fit_gemm(env, target_us, rate, grid=0):
    """A [M, nk] x [nk, nk] GEMM (``grid``: see Gemm) with M fitted to run about ``target_us``, refined
    once on its measured time (the measured time is the max over ranks, so every rank picks the same M)."""
    args, nk = env.args, env.args.gemm_nk

    def build(m):
        m = min(max(GEMM_M_ALIGN, math.ceil(m / GEMM_M_ALIGN) * GEMM_M_ALIGN), GEMM_M_MAX)
        g = Gemm(m, nk, nk, args.gemm_dtype, args.rotate, grid)
        return g, measure(env, gemm=g)["g"]

    gemm, t = build(target_us * rate / (2 * nk * nk))
    if abs(t / target_us - 1) > 0.1:
        m = gemm.M * target_us / t
        gemm = None
        torch.cuda.empty_cache()
        gemm, t = build(m)
    return gemm, t


def dense_linears(cfg, tp):
    """(K, N) of a layer's linears on one TP rank: QKV and gate+up column-parallel, out and down
    row-parallel."""
    h, d, ffn = cfg["hidden_size"], cfg["head_dim"], cfg["intermediate_size"]
    hq, hkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    return {
        "qkv": (h, (hq + 2 * hkv) * d // tp),
        "out": (hq * d // tp, h),
        "gate_up": (h, 2 * ffn // tp),
        "down": (ffn // tp, h),
    }


class DenseLayer:
    """A layer's linear GEMMs on T tokens (attention and activations left out): forward y = x W^T,
    backward dx = dy W and dW = dy^T x."""

    def __init__(self, linears, T):
        self.ops = [
            (rnd(T, K), rnd(N, K), empty(T, N), rnd(T, N), empty(T, K), empty(N, K))
            for K, N in linears.values()
        ]
        self.params = sum(K * N for K, N in linears.values())
        self.flops = 2 * T * self.params

    def fwd(self):
        for x, w, y, *_ in self.ops:
            torch.matmul(x, w.t(), out=y)

    def bwd(self):
        for x, w, _, dy, dx, dw in self.ops:
            torch.matmul(dy, w, out=dx)
            torch.matmul(dy.t(), x, out=dw)


class AgGemm:
    """Forward of a column-parallel linear under sequence parallelism: all-gather the [T/n, K] input,
    then [T, K] x [K, N]."""

    label = "AG->GEMM"

    def __init__(self, env, T_l, K, N, chunks):
        n = env.n
        self.env, self.w, self.y = env, rnd(N, K), empty(n * T_l, N)
        gathered = {f"g{k}": empty(k, n * T_l // k, K) for k in chunks}
        self.bufs = CommBuffers(env, x=rnd(T_l, K), full=empty(n * T_l, K), **gathered)
        self.ys = {k: empty(k, n * T_l // k, N) for k in chunks}
        self.events = {k: [torch.cuda.Event() for _ in range(k)] for k in chunks}

    def gemm(self):
        torch.matmul(self.bufs.own["full"], self.w.t(), out=self.y)

    def comm(self, group):
        b = self.bufs.on(group)
        return lambda: dist.all_gather_into_tensor(b.full, b.x, group=group)

    def serial(self, group):
        b, ag = self.bufs.on(group), self.comm(group)

        def fn():
            ag()
            torch.matmul(b.full, self.w.t(), out=self.y)

        return fn

    def pipelined(self, group, k):
        """k row chunks: the all-gathers on the comm stream, each chunk's GEMM once its rows land."""
        b, cs, w = self.bufs.on(group), self.env.comm_stream, self.w
        xs, gs, ys, events = b.x.view(k, -1, b.x.shape[-1]), getattr(b, f"g{k}"), self.ys[k], self.events[k]

        def fn():
            cur = torch.cuda.current_stream()
            cs.wait_stream(cur)
            with torch.cuda.stream(cs):
                for j in range(k):
                    dist.all_gather_into_tensor(gs[j], xs[j], group=group)
                    events[j].record(cs)
            for j in range(k):
                cur.wait_event(events[j])
                torch.matmul(gs[j], w.t(), out=ys[j])

        return fn

    def fused(self, ops, k):
        x, w_kn = self.bufs.own["x"], self.w.t().contiguous()
        streams, name = self.env.async_tp_streams(), self.env.world.group_name

        def fn():
            ops.ag(
                x,
                [w_kn],
                ["NN"],
                0,
                name,
                [torch.cuda.current_stream()],
                streams.ag_comm,
                streams.copy,
                comm_method="pipeline",
                num_splits=k,
            )

        return fn


class GemmRs:
    """Forward of a row-parallel linear under sequence parallelism: [T, K] x [K, N] partials, then
    their reduce-scatter to [T/n, N]."""

    label = "GEMM->RS"

    def __init__(self, env, T, K, N, chunks):
        n = env.n
        self.env, self.n, self.a, self.w = env, n, rnd(T, K), rnd(N, K)
        self.bufs = CommBuffers(env, part=empty(T, N), out=empty(T // n, N))
        self.events = {k: [torch.cuda.Event() for _ in range(k)] for k in chunks}

    def gemm(self):
        torch.matmul(self.a, self.w.t(), out=self.bufs.own["part"])

    def comm(self, group):
        b = self.bufs.on(group)
        return lambda: dist.reduce_scatter_tensor(b.out, b.part, group=group)

    def serial(self, group):
        b, rs = self.bufs.on(group), self.comm(group)

        def fn():
            torch.matmul(self.a, self.w.t(), out=b.part)
            rs()

        return fn

    def pipelined(self, group, k):
        """k row chunks, rows relabelled so chunk j holds slice j of every rank's output block: each
        chunk's reduce-scatter on the comm stream under the next chunk's GEMM."""
        b, cs, w, n = self.bufs.on(group), self.env.comm_stream, self.w, self.n
        c = self.a.shape[0] // k
        chunks = [
            (
                self.a[j * c : (j + 1) * c],
                b.part[j * c : (j + 1) * c],
                b.out[j * c // n : (j + 1) * c // n],
                ev,
            )
            for j, ev in enumerate(self.events[k])
        ]

        def fn():
            cur = torch.cuda.current_stream()
            for a, p, o, ev in chunks:
                torch.matmul(a, w.t(), out=p)
                ev.record(cur)
                cs.wait_event(ev)
                with torch.cuda.stream(cs):
                    dist.reduce_scatter_tensor(o, p, group=group)
            cur.wait_stream(cs)

        return fn

    def fused(self, ops, k):
        a, out, w_kn = self.a, self.bufs.own["out"], self.w.t().contiguous()
        streams, name = self.env.async_tp_streams(), self.env.world.group_name

        def fn():
            ops.rs(
                a,
                w_kn,
                "NN",
                "sum",
                0,
                name,
                [torch.cuda.current_stream()],
                streams.rs_comm,
                comm_method="pipeline",
                num_splits=k,
                rs_out=out,
            )

        return fn


class TpBulk:
    """Backward of a column-parallel linear as Transformer Engine's bulk overlap runs it under sequence
    parallelism: the input's all-gather under dgrad = dy W, then dgrad's reduce-scatter under
    wgrad = dy^T x."""

    def __init__(self, T, K, N):
        self.x, self.w, self.dy = rnd(T, K), rnd(N, K), rnd(T, N)
        self.dx, self.dw = empty(T, K), empty(N, K)

    def dgrad(self):
        torch.matmul(self.dy, self.w, out=self.dx)

    def wgrad(self):
        torch.matmul(self.dy.t(), self.x, out=self.dw)


class Experts:
    """The local experts' grouped GEMMs on balanced routing, activation left out: gate+up
    [rows, h] x [G, 2*inter, h]^T, then down [rows, inter] x [G, h, inter]^T. Backward is the dgrad and
    the variable-K wgrad of both, called directly so they run on the caller's stream (autograd would
    run them on the forward's)."""

    def __init__(self, G, rows, h, inter):
        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
            grouped_gemm_impl,
            grouped_gemm_variable_k_impl,
        )
        from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
            group_offs_from_lens,
        )
        from primus_turbo.pytorch.ops import grouped_gemm

        lens = torch.full((G,), rows // G, dtype=torch.int64, device="cuda")
        offs = group_offs_from_lens(lens)
        backend = BackendType.TRITON.value
        self.layers = [
            (rnd(rows, h), rnd(G, 2 * inter, h), rnd(rows, 2 * inter)),
            (rnd(rows, inter), rnd(G, h, inter), rnd(rows, h)),
        ]
        self.flops = 2 * rows * h * 2 * inter + 2 * rows * inter * h
        self._fwd = lambda a, b: grouped_gemm(a, b, lens, offs, trans_b=True)
        self._dgrad = lambda dy, b: grouped_gemm_impl(
            dy, b, lens, offs, trans_a=False, trans_b=False, num_cu=None, default_backend=backend
        )
        self._wgrad = lambda a, dy: grouped_gemm_variable_k_impl(
            a, dy, lens, offs, trans_a=True, trans_b=False, trans_c=True, num_cu=None, default_backend=backend
        )

    def fwd(self):
        for a, b, _ in self.layers:
            self._fwd(a, b)

    def bwd(self):
        for a, b, dy in self.layers:
            self._dgrad(dy, b)
            self._wgrad(a, dy)


class DeepEP:
    """Primus-Turbo intranode DeepEP as training calls it: layout and dispatch without a cached handle,
    and combine, on uniform random top-k routing."""

    def __init__(self, env, T, h, E, topk, max_cus):
        from primus_turbo.pytorch.deep_ep import Buffer

        n, hidden_bytes = env.n, h * 2
        Buffer.set_num_sms(max_cus)
        nvl = max(
            cfg.get_nvl_buffer_size_hint(hidden_bytes, n)
            for cfg in (Buffer.get_dispatch_config(n), Buffer.get_combine_config(n))
        )
        nvl = max(Buffer.get_token_buffer_size_hint(T, hidden_bytes, n, topk), nvl)
        self.Buffer, self.n, self.E = Buffer, n, E
        self.buffer = Buffer(env.world, nvl, 0, explicitly_destroy=True)
        self.x = rnd(T, h)
        self.topk_idx = torch.rand(T, E, device="cuda").topk(topk, dim=-1).indices
        self.topk_weights = torch.full((T, topk), 1.0 / topk, device="cuda")
        self.state = {}

    def dispatch(self, cus):
        def fn():
            self.Buffer.set_num_sms(cus)
            per_rank, _, per_expert, in_rank, _ = self.buffer.get_dispatch_layout(self.topk_idx, self.E)
            recv_x, _, recv_weights, _, handle, _ = self.buffer.dispatch(
                self.x,
                topk_idx=self.topk_idx,
                topk_weights=self.topk_weights,
                num_tokens_per_rank=per_rank,
                is_token_in_rank=in_rank,
                num_tokens_per_expert=per_expert,
                config=self.Buffer.get_dispatch_config(self.n),
            )
            self.state.update(recv_x=recv_x, recv_weights=recv_weights, handle=handle)

        return fn

    def combine(self, cus):
        self.dispatch(cus)()
        torch.cuda.synchronize()

        def fn():
            self.Buffer.set_num_sms(cus)
            self.buffer.combine(
                self.state["recv_x"],
                self.state["handle"],
                topk_weights=self.state["recv_weights"],
                config=self.Buffer.get_combine_config(self.n),
            )

        return fn

    def destroy(self):
        self.buffer.destroy()


###############################################################################
# Report
###############################################################################


def _cell(col, v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        s = "-"
    elif isinstance(v, str):
        s = v
    elif col == "hidden":
        s = f"{v:.0%}"
    elif col in RATIO_COLS:
        s = f"{v:.2f}x"
    elif col in ("TFLOPS", "busbw"):
        s = f"{v:.0f}"
    else:
        s = f"{v:.1f}"
    w = WIDTH.get(col, max(10, len(col) + 2))
    return f"{s:<{w}}" if col in WIDTH else f"{s:>{w}}"


class Report:
    """Prints rows on rank 0, with a header whenever the table changes, and appends them to --jsonl."""

    def __init__(self, env):
        self.env, self.table = env, None
        self.knobs = {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_KNOB_PREFIXES)}
        self.file = open(env.args.jsonl, "a") if env.args.jsonl and env.rank == 0 else None

    def emit(self, case, cols, row):
        if self.env.rank != 0:
            return
        if (case, cols) != self.table:
            self.table = (case, cols)
            print(f"\n== {case}  (us, max over ranks, {self.env.n} ranks)")
            print("".join(_cell(c, c) for c in cols))
        print("".join(_cell(c, row.get(c)) for c in cols), flush=True)
        if self.file:
            self.file.write(json.dumps({"case": case, "ranks": self.env.n, **row, "env": self.knobs}) + "\n")
            self.file.flush()

    def note(self, msg):
        if self.env.rank == 0:
            print(msg, flush=True)


###############################################################################
# Cases
###############################################################################


def _variants(specs):
    return [Variant(s) for s in specs]


def case_baseline(env, rep):
    args = env.args
    for nk in args.baseline_gemm:
        g = Gemm(nk, nk, nk, args.gemm_dtype, args.rotate)
        t = measure(env, gemm=g)["g"]
        row = {"name": f"GEMM {args.gemm_dtype} {nk}^3", "us": t, "TFLOPS": g.flops / t / 1e6, "M": nk}
        rep.emit("baseline", ("name", "us", "TFLOPS"), row)
        del g
    variants = _variants(dict.fromkeys(["default", *args.variants, *(f"cta{c}" for c in args.cta_sweep)]))
    for kind in args.colls:
        for mb in args.sizes_mb:
            coll = Coll(env, kind, mb * MB)
            for v in variants:
                t = measure(env, comm=coll.fn(env.group(v)))["c"]
                row = {
                    "name": f"{COLL_NAMES[kind]} {mb}MB",
                    "variant": v.spec,
                    "us": t,
                    "busbw": coll.busbw(t),
                }
                rep.emit("baseline", ("name", "variant", "us", "busbw"), {**row, "coll": kind, "size_mb": mb})
            coll.release()
            del coll
            torch.cuda.empty_cache()


def sweep(env, rep, case, sizes_mb, ratios, variants, leads):
    """Every --colls collective at each size against a GEMM fitted to each GEMM/comm time ratio."""
    args, rate = env.args, env.gemm_rate()
    for kind in args.colls:
        for mb in sizes_mb:
            coll = Coll(env, kind, mb * MB)
            tc = measure(env, comm=coll.fn(env.world))["c"]
            for ratio in ratios:
                gemm, tg = fit_gemm(env, ratio * tc, rate)
                extra = {
                    "coll": kind,
                    "size_mb": mb,
                    "ratio_target": ratio,
                    "ratio": tg / tc,
                    "M": gemm.M,
                    "N": gemm.N,
                    "K": gemm.K,
                    "gemm_dtype": gemm.dtype,
                    "TFLOPS": gemm.flops / tg / 1e6,
                    "busbw": coll.busbw(tc),
                }

                def check(comm, gs, gemm=gemm):
                    return check_pair(env, gemm, comm, gs)

                name = f"{COLL_NAMES[kind]} {mb}MB x{ratio:g} (M={gemm.M})"
                rows = run_pairs(
                    env,
                    name,
                    gemm,
                    coll.fn,
                    variants,
                    leads,
                    tg=tg,
                    tc=tc,
                    check=check if args.check else None,
                    flops=gemm.flops,
                    busbw=coll.busbw,
                    extra=extra,
                )
                for row in rows:
                    rep.emit(case, PAIR_COLS, row)
                del gemm
                torch.cuda.empty_cache()
            coll.release()
            del coll


def case_synthetic(env, rep):
    args = env.args
    sweep(env, rep, "synthetic", args.sizes_mb, args.ratios, _variants(args.variants), args.leads)


def case_knobs(env, rep):
    args = env.args
    sweep(env, rep, "knobs", [args.knob_size_mb], [1.0], _variants(args.knob_variants), args.scenario_leads)


def case_geometry(env, rep):
    """Every --colls collective at each size, per variant and --gemm-grids GEMM kernel, in the four
    overlap shapes of GEOMETRIES and released together at each of their time ratios. The GEMMs and
    delays are sized to the variant's own communication time, and each point is scored against both
    sides alone, measured on the variant just before it; ``ideal`` counts the measured offset."""
    args, rate = env.args, env.gemm_rate()
    ratios = sorted({ratio for _, ratio, _, _ in GEOMETRIES})
    shapes = [(f"together-x{r:g}", r, "none", 0.0) for r in ratios] + list(GEOMETRIES)
    for kind in args.colls:
        for mb in args.sizes_mb:
            coll = Coll(env, kind, mb * MB)
            for v in _variants(args.variants):
                comm, gs = coll.fn(env.group(v)), env.gemm_stream(v)
                tc0 = measure(env, comm=comm)["c"]
                for grid in args.gemm_grids:
                    gemms = {r: fit_gemm(env, r * tc0, rate, grid)[0] for r in ratios}
                    checks = {r: check_pair(env, g, comm, gs) for r, g in gemms.items()} if args.check else {}
                    for shape, ratio, lead, frac in shapes:
                        gemm = gemms[ratio]
                        tg = measure(env, gemm=gemm, gstream=gs)["g"]
                        tc = measure(env, comm=comm)["c"]
                        first, second = (tg, tc) if lead == "gemm" else (tc, tg)
                        m = measure(env, gemm=gemm, comm=comm, gstream=gs, lead=lead, delay_us=frac * first)
                        offset = m.get("offset", 0.0)
                        ideal = max(tg, tc) if lead == "none" else max(first, offset + second)
                        serial = tg + tc
                        row = {
                            "name": f"{COLL_NAMES[kind]} {mb}MB (M={gemm.M})",
                            "variant": v.spec,
                            "kernel": f"triton-{grid}" if grid else "hipblaslt",
                            "geometry": shape,
                            "gemm": tg,
                            "comm": tc,
                            "offset": offset,
                            "ov": m["span"],
                            "gemm@ov": m["g"],
                            "comm@ov": m["c"],
                            "ideal": ideal,
                            "hidden": (serial - m["span"]) / (serial - ideal) if serial > ideal else math.nan,
                            "speedup": serial / m["span"],
                            "check": checks.get(ratio),
                        }
                        extra = {
                            "coll": kind,
                            "size_mb": mb,
                            "ratio_target": ratio,
                            "lead": lead,
                            "lead_frac": frac,
                            "delay": args.delay,
                            "gemm_grid": grid,
                            "M": gemm.M,
                            "N": gemm.N,
                            "K": gemm.K,
                        }
                        rep.emit("geometry", GEO_COLS, {**row, **extra})
                    del gemms
                    torch.cuda.empty_cache()
            coll.release()
            del coll
            torch.cuda.empty_cache()


def _async_tp_ops(rep):
    try:
        from primus_turbo.pytorch.ops import (
            fused_all_gather_matmul,
            fused_matmul_reduce_scatter,
        )
    except ImportError as e:
        rep.note(f"async-TP fused ops unavailable ({e}), skipped")
        return None
    return SimpleNamespace(ag=fused_all_gather_matmul, rs=fused_matmul_reduce_scatter)


def case_tp(env, rep):
    args, n = env.args, env.n
    T = args.dense_seq * args.mbs
    if T % n:
        rep.note(f"tp: {T} tokens do not divide by {n} ranks, skipped")
        return
    variants = _variants(args.variants)
    chunks = [k for k in args.chunks if (T // n) % k == 0]
    fused = None if args.skip_fused else _async_tp_ops(rep)
    stages = ["serial", *(f"pipe{k}" for k in chunks), *(f"fused{k}" for k in chunks if fused)]
    cols = ("name", "variant", "gemm", "comm", "floor", *stages, "best/floor")
    linears = dense_linears(DenseModelConfigs[args.dense_model], n)
    tag = f"{args.dense_model} tp={n} seq={args.dense_seq}"
    for name, (K, N) in linears.items():
        op = AgGemm(env, T // n, K, N, chunks) if name in COLUMN_PARALLEL else GemmRs(env, T, K, N, chunks)
        tg = measure(env, gemm=op.gemm)["g"]
        tc = measure(env, comm=op.comm(env.world))["c"]
        for v in variants:
            group, gs = env.group(v), env.gemm_stream(v)
            row = {"name": f"{tag} fwd {name} {op.label}", "variant": v.spec, "gemm": tg, "comm": tc}
            row.update(floor=max(tg, tc), M=T, N=N, K=K)
            row["serial"] = measure(env, gemm=op.serial(group), gstream=gs)["g"]
            for k in chunks:
                row[f"pipe{k}"] = measure(env, gemm=op.pipelined(group, k), gstream=gs)["g"]
                if fused and v.spec == "default":
                    try:
                        row[f"fused{k}"] = measure(env, gemm=op.fused(fused, k))["g"]
                    except Exception as e:
                        rep.note(f"tp: async-TP fused {name} num_splits={k} failed ({e}), skipped")
            row["best/floor"] = min(row[s] for s in stages if row.get(s) is not None) / row["floor"]
            rep.emit("tp", cols, row)
        op.bufs.release()
        del op
        torch.cuda.empty_cache()
    for name in COLUMN_PARALLEL:
        K, N = linears[name]
        bulk = TpBulk(T, K, N)
        for label, gemm, kind in (
            ("AG(x) || dgrad", bulk.dgrad, "ag"),
            ("RS(dx) || wgrad", bulk.wgrad, "rs"),
        ):
            coll = Coll(env, kind, T * K * 2)
            rows = run_pairs(
                env,
                f"{tag} bwd {name} {label}",
                gemm,
                coll.fn,
                variants,
                args.scenario_leads,
                flops=2 * T * K * N,
                busbw=coll.busbw,
            )
            for row in rows:
                rep.emit("tp", PAIR_COLS, row)
            coll.release()
            del coll
        del bulk
        torch.cuda.empty_cache()


def case_fsdp(env, rep):
    args, n = env.args, env.n
    T = args.dense_seq * args.mbs
    layer = DenseLayer(dense_linears(DenseModelConfigs[args.dense_model], 1), T)
    gd = GRAD_DTYPES[args.grad_dtype]
    ag, rs = Coll(env, "ag", layer.params * 2), Coll(env, "rs", layer.params * gd.itemsize, gd)
    tag = f"{args.dense_model} fsdp={n} tokens={T}"
    for label, gemm, flops, coll in (
        ("fwd: param AG || GEMMs", layer.fwd, layer.flops, ag),
        ("bwd: grad RS || GEMMs", layer.bwd, 2 * layer.flops, rs),
    ):
        rows = run_pairs(
            env,
            f"{tag} {label}",
            gemm,
            coll.fn,
            _variants(args.variants),
            args.scenario_leads,
            flops=flops,
            busbw=coll.busbw,
            extra={"params": layer.params, "tokens": T},
        )
        for row in rows:
            rep.emit("fsdp", PAIR_COLS, row)
    ag.release()
    rs.release()
    del layer, ag, rs
    torch.cuda.empty_cache()


def case_ddp(env, rep):
    args, n = env.args, env.n
    cfg = DenseModelConfigs[args.ddp_model]
    T = cfg["seqlen"] * args.mbs
    layer = DenseLayer(dense_linears(cfg, 1), T)
    gd = GRAD_DTYPES[args.grad_dtype]
    grads = Coll(env, "ar", layer.params * gd.itemsize, gd)

    for mb in args.ddp_buckets_mb:
        count = math.ceil(grads.nbytes / (mb * MB))

        def comm_of(group, mb=mb, grads=grads):
            buckets = grads.bufs.on(group).out.split(mb * MB // gd.itemsize)

            def fn():
                for b in buckets:
                    dist.all_reduce(b, group=group)

            return fn

        name = f"{args.ddp_model} ddp={n} tokens={T} bwd: {count}x{mb}MB AR || GEMMs"
        rows = run_pairs(
            env,
            name,
            layer.bwd,
            comm_of,
            _variants(args.variants),
            args.scenario_leads,
            flops=2 * layer.flops,
            busbw=grads.busbw,
            extra={"params": layer.params, "bucket_mb": mb},
        )
        for row in rows:
            rep.emit("ddp", PAIR_COLS, row)
    grads.release()
    del layer, grads
    torch.cuda.empty_cache()


def case_moe(env, rep):
    args, n = env.args, env.n
    for model in args.moe_models:
        cfg = MoEModelConfigs[model]
        E, topk = cfg["n_routed_experts"], cfg["num_topk"]
        h, inter = cfg["hidden_size"], cfg["moe_intermediate_size"]
        if E % n:
            rep.note(f"moe: {model} has {E} experts, which do not divide by {n} ranks, skipped")
            continue
        G = E // n
        rows = args.moe_tokens * topk // G * G
        experts = Experts(G, rows, h, inter)
        a2a = Coll(env, "a2a", rows * h * 2)
        tag = f"{model} ep={n} tokens={args.moe_tokens}"
        extra = {"experts_per_rank": G, "rows": rows}
        stages = (
            ("fwd: dispatch A2A || experts", experts.fwd, experts.flops),
            ("bwd: A2A || experts dgrad+wgrad", experts.bwd, 2 * experts.flops),
        )
        for label, gemm, flops in stages:
            pairs = run_pairs(
                env,
                f"{tag} {label}",
                gemm,
                a2a.fn,
                _variants(args.variants),
                args.scenario_leads,
                flops=flops,
                busbw=a2a.busbw,
                extra=extra,
            )
            for row in pairs:
                rep.emit("moe", PAIR_COLS, row)
        a2a.release()
        del a2a
        if args.deepep_cus:
            try:
                deepep = DeepEP(env, args.moe_tokens, h, E, topk, max(args.deepep_cus))
            except ImportError as e:
                rep.note(f"moe: DeepEP unavailable ({e}), skipped")
                deepep = None
            for cus in args.deepep_cus if deepep else ():
                stages = (
                    (f"fwd: DeepEP dispatch {cus}CU || experts", experts.fwd, experts.flops, deepep.dispatch),
                    (
                        f"bwd: DeepEP combine {cus}CU || experts",
                        experts.bwd,
                        2 * experts.flops,
                        deepep.combine,
                    ),
                )
                for label, gemm, flops, make in stages:
                    pairs = run_pairs(
                        env,
                        f"{tag} {label}",
                        gemm,
                        lambda group, make=make, cus=cus: make(cus),
                        _variants(["default", f"cu{cus}"]),
                        args.scenario_leads,
                        flops=flops,
                        extra={**extra, "deepep_cus": cus},
                    )
                    for row in pairs:
                        rep.emit("moe", PAIR_COLS, row)
            if deepep:
                deepep.destroy()
        del experts
        torch.cuda.empty_cache()


def case_mla(env, rep):
    import bench_ag_gemm
    import bench_gemm_rs

    from primus_turbo.pytorch.core.utils import is_gfx1250

    args, n, mbs = env.args, env.n, env.args.mbs
    skip_fused = args.skip_fused
    if not skip_fused and is_gfx1250():
        rep.note("mla: the FlyDSL fused kernels are built on MFMA (gfx942/gfx950), skipped on gfx1250")
        skip_fused = True
    pairs = []
    for model in args.mla_models:
        cfg = bench_ag_gemm.MODELS[model]
        width = cfg["cq"] + cfg["ckv"] + cfg["dr"]
        for seq in args.mla_seq:
            if seq % n or cfg["heads"] % n:
                rep.note(f"mla: {model} seq={seq}: heads or seq do not divide by {n} ranks, skipped")
                continue
            tag = f"{model} ulysses={n} seq={seq}"
            builds = [
                ("fwd AG-GEMM", "ag", lambda cfg=cfg, seq=seq: bench_ag_gemm.build(cfg, seq, mbs, env.world))
            ]
            builds += [
                (
                    op,
                    "rs",
                    lambda cfg=cfg, seq=seq, wgrad=op != bench_gemm_rs.OPS[0]: bench_gemm_rs.build(
                        cfg, seq, mbs, env.world, wgrad
                    ),
                )
                for op in bench_gemm_rs.OPS
            ]
            for label, kind, build in builds:
                gemm, _, unfused, fused = build()
                coll = Coll(env, kind, seq * mbs * width * 2)
                tg = measure(env, gemm=gemm)["g"]
                tc = measure(env, comm=coll.fn(env.world))["c"]
                row = {"name": f"{tag} {label}", "gemm": tg, "comm": tc, "floor": max(tg, tc)}
                row["unfused"] = measure(env, gemm=unfused)["g"]
                if not skip_fused:
                    row["fused"] = measure(env, gemm=fused)["g"]
                    row["fused/floor"] = row["fused"] / row["floor"]
                rep.emit("mla", MLA_COLS, row)
                pairs += run_pairs(
                    env,
                    f"{tag} {label}",
                    gemm,
                    coll.fn,
                    _variants(args.variants),
                    args.scenario_leads,
                    tg=tg,
                    tc=tc,
                    busbw=coll.busbw,
                )
                coll.release()
                del gemm, unfused, fused, coll
                torch.cuda.empty_cache()
    for row in pairs:
        rep.emit("mla", PAIR_COLS, row)


CASES = {
    "baseline": case_baseline,
    "synthetic": case_synthetic,
    "knobs": case_knobs,
    "geometry": case_geometry,
    "tp": case_tp,
    "fsdp": case_fsdp,
    "ddp": case_ddp,
    "moe": case_moe,
    "mla": case_mla,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--colls", nargs="+", default=list(COLL_NAMES), choices=list(COLL_NAMES))
    parser.add_argument("--sizes-mb", nargs="+", type=int, default=[4, 16, 64, 256, 1024])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.5, 1.0, 2.0], help="GEMM / comm time")
    parser.add_argument("--variants", nargs="+", default=["default", "ce"], help="all cases but knobs")
    parser.add_argument(
        "--leads", nargs="+", default=["none", "gemm", "comm"], choices=["none", "gemm", "comm"]
    )
    parser.add_argument(
        "--scenario-leads", nargs="+", default=["none", "gemm"], choices=["none", "gemm", "comm"]
    )
    parser.add_argument("--lead-frac", type=float, default=0.25)
    parser.add_argument(
        "--delay", default="gpu", choices=["gpu", "host"], help="how the held side waits (see measure())"
    )
    parser.add_argument("--knob-size-mb", type=int, default=256)
    parser.add_argument(
        "--knob-variants",
        nargs="+",
        default=[
            "default",
            "cta4",
            "cta8",
            "cta16",
            "cta32",
            "ce",
            "hiprio",
            "cu16",
            "cu32",
            "cu64",
            "cta16+cu32",
        ],
    )
    parser.add_argument("--cta-sweep", nargs="*", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--baseline-gemm", nargs="+", type=int, default=[4096, 8192, 16384])
    parser.add_argument("--gemm-nk", type=int, default=8192)
    parser.add_argument("--gemm-dtype", default="bf16", choices=["bf16", "fp8"])
    parser.add_argument(
        "--gemm-grids",
        nargs="+",
        type=int,
        default=[0],
        help="geometry: 0 = torch.matmul (hipBLASLt), N = the persistent Triton GEMM on N workgroups",
    )
    parser.add_argument("--rotate", type=int, default=2, help="copies of the synthetic GEMM's A and C")
    parser.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dense-model", default="Llama-2-70B", choices=sorted(DenseModelConfigs))
    parser.add_argument("--dense-seq", type=int, default=8192)
    parser.add_argument("--ddp-model", default="Llama-3.1-8B", choices=sorted(DenseModelConfigs))
    parser.add_argument("--mbs", type=int, default=1)
    parser.add_argument("--chunks", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--ddp-buckets-mb", nargs="+", type=int, default=[25, 100])
    parser.add_argument("--grad-dtype", default="bf16", choices=sorted(GRAD_DTYPES))
    parser.add_argument(
        "--moe-models", nargs="+", default=["DeepSeek-V3", "Kimi-K2"], choices=sorted(MoEModelConfigs)
    )
    parser.add_argument("--moe-tokens", type=int, default=4096, help="tokens per rank")
    parser.add_argument("--deepep-cus", nargs="*", type=int, default=[32, 64], help="none to skip DeepEP")
    parser.add_argument("--mla-models", nargs="+", default=["deepseek-v3", "kimi-k2"])
    parser.add_argument("--mla-seq", nargs="+", type=int, default=[32768])
    parser.add_argument("--skip-fused", action="store_true", help="skip the async-TP and FlyDSL fused ops")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--launch-sleep-us", type=float, default=1000.0)
    parser.add_argument("--jsonl", help="append one JSON row per printed row (rank 0)")
    args = parser.parse_args()
    for spec in (*args.variants, *args.knob_variants):
        Variant(spec)

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    env = Env(args)
    rep = Report(env)
    rccl = ".".join(map(str, torch.cuda.nccl.version()))
    rep.note(
        f"{torch.cuda.get_device_name()} x{env.n}, {env.num_cus} CUs, torch {torch.__version__}, RCCL {rccl}"
    )
    rep.note("env: " + (" ".join(f"{k}={v}" for k, v in rep.knobs.items()) or "-"))
    for case in args.cases:
        CASES[case](env, rep)
        torch.cuda.empty_cache()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
