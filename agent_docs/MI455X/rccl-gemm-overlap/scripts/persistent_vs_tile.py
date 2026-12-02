"""Persistent vs non-persistent GEMM next to a ce (copy-engine) collective.

The 2026-12-01 report (agent_docs/MI455X/rccl-gemm-overlap, section 6) saw a two-level GEMM time next to
ce AllGather / AllToAll 256MB: hipBLASLt's 256-workgroup kernel (one per CU, looping over tiles) ran 1.6x
its solo time in 28-48% of the iterations, when the collective's one-workgroup handshake kernel landed
while the GEMM was still placing workgroups. If a CU taken by the handshake is the cause, a GEMM whose
workgroups each run one tile (grid = tiles) should lose only that CU's share, not a whole workgroup's.
The handshake is one wave with 8 VGPRs, so it can only take a CU the GEMM leaves no registers free on.

Kernels (all 256x256 output tiles; the Triton ones are Primus-Turbo's _bf16_persistent_gemm_kernel):
  hipblaslt          torch.matmul (MT256x256x128 family: 128 threads, 512 VGPRs)
  p<G>w<W>[k<BK>][s<S>]  Triton, persistent with G workgroups, num_warps W, BLOCK_K BK (64), S stages (2)
  npw<W>[k<BK>][s<S>]    Triton, one workgroup per tile
  e.g. p256w8 (as gemm_triton_kernel launches, 2x248 VGPRs per SIMD), p256w4k128s2 (512 VGPRs).
Per iteration GEMM and collective are released by one event (GEMM issued first, as the bench does);
every rank's per-iteration GEMM time is kept, and written to $OUT as JSON.
"""

import json
import os
import statistics
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "benchmark/ops/training")
)
import bench_rccl_gemm_overlap as B  # noqa: E402

N = K = 8192
TILE = 256


def tiles(m):
    return -(-m // TILE) * -(-N // TILE)


class TritonGemm:
    """C = A @ B^T on Primus-Turbo's _bf16_persistent_gemm_kernel, launched here with the wrapper's own
    gfx1250 constexprs (256x256x64 tiles, 2 stages) but a chosen grid and num_warps: num_warps=8 is what
    gemm_triton_kernel launches; num_warps=4 puts one wave per SIMD holding a quarter of the 256x256
    accumulator, the footprint of hipBLASLt's MT256x256 kernel (128 threads, 512 VGPRs)."""

    def __init__(self, m, grid, warps, bk=64, stages=2, rotate=2):
        import primus_turbo.pytorch  # noqa: F401  (gemm_kernel imported first is a circular import)
        import primus_turbo.triton.gemm.gemm_kernel as tk

        self.tk, self.M, self.grid, self.warps, self.bk, self.stages = tk, m, grid, warps, bk, stages
        self.a = [B.rnd(m, K) for _ in range(rotate)]
        self.b = B.rnd(N, K)
        self.c = [B.empty(m, N) for _ in range(rotate)]
        self.calls = 0
        tm, tn = -(-m // TILE), -(-N // TILE)
        self.group_m = 8 if min(tm, tn) < 16 else 4
        self.chunk = (
            min(32, max(1, grid // tk.NUM_XCDS)) if grid < tm * tn else (64 if tm * tn > 1024 else 32)
        )

    def __call__(self):
        j = self.calls % len(self.a)
        self.calls += 1
        a, bt, c = self.a[j], self.b.T, self.c[j]
        self.tk._bf16_persistent_gemm_kernel[(self.grid,)](
            a,
            bt,
            c,
            self.M,
            N,
            K,
            a.stride(0),
            bt.stride(1),
            c.stride(0),
            c.stride(1),
            stride_ak=a.stride(1),
            stride_bk=bt.stride(0),
            BLOCK_SIZE_M=TILE,
            BLOCK_SIZE_N=TILE,
            BLOCK_SIZE_K=self.bk,
            GROUP_SIZE_M=self.group_m,
            NUM_SMS=self.grid,
            NUM_XCDS=self.tk.NUM_XCDS,
            CHUNK_SIZE=self.chunk,
            EVEN_K=K % self.bk == 0,
            EVEN_M=self.M % TILE == 0,
            EVEN_N=N % TILE == 0,
            A_LOAD_ALIGNED=True,
            B_LOAD_ALIGNED=True,
            CACHE_MODIFIER_A=".ca",
            CACHE_MODIFIER_B=".ca",
            num_warps=self.warps,
            num_stages=self.stages,
            waves_per_eu=0,
            matrix_instr_nonkdim=16,
            kpack=1,
        )

    def last(self):
        j = (self.calls - 1) % len(self.a)
        return self.c[j].clone(), self.a[j] @ self.b.t()


def make_gemm(kind, m):
    """hipblaslt | p<grid>w<warps>[k<BK>][s<stages>] (persistent, that grid) | npw<warps>[k..][s..] (one
    workgroup per tile)."""
    if kind == "hipblaslt":
        return B.Gemm(m, N, K, "bf16", 2), 0
    import re

    f = re.fullmatch(r"(np|p(\d+))w(\d+)(?:k(\d+))?(?:s(\d+))?", kind)
    grid = tiles(m) if f[1] == "np" else int(f[2])
    return TritonGemm(m, grid, int(f[3]), int(f[4] or 64), int(f[5] or 2)), grid


def run(env, gemm, comm, iters, warmup):
    """Per-iteration (gemm us, comm us) on this rank; either may be None."""
    main = torch.cuda.current_stream()
    out = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        start = torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(env.launch_sleep)
        start.record(main)
        marks = []
        for fn, stream in ((gemm, env.streams[0]), (comm, env.comm_stream)):
            if fn is None:
                marks.append(None)
                continue
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream.wait_event(start)
            with torch.cuda.stream(stream):
                t0.record(stream)
                fn()
                t1.record(stream)
            main.wait_stream(stream)
            marks.append((t0, t1))
        torch.cuda.synchronize()
        if it >= warmup:
            out.append(tuple(None if m is None else m[0].elapsed_time(m[1]) * 1e3 for m in marks))
    return out


def gather(xs):
    allx = [None] * dist.get_world_size()
    dist.all_gather_object(allx, xs)
    return allx


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    iters, warmup = int(os.environ.get("ITERS", 60)), int(os.environ.get("WARMUP", 5))
    ms = [int(x) for x in os.environ.get("MS", "2048,4096,6144").split(",")]
    colls = os.environ.get("COLLS", "ag,a2a").split(",")
    kernels = os.environ.get("KERNELS", "hipblaslt,p256w8,npw8,p256w4,npw4").split(",")
    args = SimpleNamespace(launch_sleep_us=1000.0, gemm_nk=N, gemm_dtype="bf16", rotate=2)
    env = B.Env(args)
    rank = env.rank
    group = env.group(B.Variant("ce"))
    if rank == 0:
        rccl = ".".join(map(str, torch.cuda.nccl.version()))
        print(
            f"{torch.cuda.get_device_name()} x{env.n}, {env.num_cus} CUs, torch {torch.__version__}, RCCL {rccl}",
            flush=True,
        )
        print(
            "coll  M      kernel     grid  tiles | GEMM solo us | overlapped: GEMM med  p90   >1.3x solo"
            "  (per rank)            | comm solo  comm med",
            flush=True,
        )
    records = []
    for coll in colls:
        c = B.Coll(env, coll, 256 << 20)
        comm = c.fn(group)
        c_solo = statistics.median(x[1] for x in run(env, None, comm, iters, warmup))
        for m in ms:
            for k in kernels:
                try:
                    g, grid = make_gemm(k, m)
                    g()
                    torch.cuda.synchronize()
                except Exception as e:  # Triton out of resources: the same on every rank
                    if rank == 0:
                        print(f"{coll:4s} {m:6d} {k:9s} skipped: {str(e).splitlines()[0][:120]}", flush=True)
                    continue
                g_solo = statistics.median(x[0] for x in run(env, g, None, iters, warmup))
                ov = run(env, g, comm, iters, warmup)
                g_ov = [x[0] for x in ov]
                c_ov = [x[1] for x in ov]
                ref, got = g.last()
                ok = torch.allclose(ref, got, rtol=1e-2, atol=1e-2)
                stats = gather((g_solo, g_ov, statistics.median(c_ov), ok))
                if rank == 0:
                    solo = max(s[0] for s in stats)
                    allv = [v for s in stats for v in s[1]]
                    slow = [sum(v > 1.3 * s[0] for v in s[1]) / len(s[1]) for s in stats]
                    q = statistics.quantiles(allv, n=10)
                    print(
                        f"{coll:4s} {m:6d} {k:9s} {grid:5d} {tiles(m):6d} | {solo:12.1f} | "
                        f"{statistics.median(allv):10.1f} {q[8]:6.1f}  {100 * sum(slow) / len(slow):5.1f}% "
                        f"({' '.join(f'{100 * x:3.0f}%' for x in slow)}) | {c_solo:9.1f} "
                        f"{max(s[2] for s in stats):9.1f}"
                        + ("" if all(s[3] for s in stats) else "  CHECK FAIL"),
                        flush=True,
                    )
                    records.append(
                        dict(
                            coll=coll,
                            M=m,
                            kernel=k,
                            grid=grid,
                            tiles=tiles(m),
                            comm_solo_us=c_solo,
                            gemm_solo_us=[s[0] for s in stats],
                            gemm_overlap_us=[s[1] for s in stats],
                            comm_overlap_med_us=[s[2] for s in stats],
                            check=all(s[3] for s in stats),
                        )
                    )
                del g
                torch.cuda.empty_cache()
        c.release()
    if rank == 0 and os.environ.get("OUT"):
        with open(os.environ["OUT"], "w") as f:
            json.dump(
                dict(
                    device=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    iters=iters,
                    warmup=warmup,
                    records=records,
                ),
                f,
            )
        print("WROTE", os.environ["OUT"], flush=True)
    dist.barrier()
    if os.environ.get("SKIP_DESTROY") != "1":
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
