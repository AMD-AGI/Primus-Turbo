###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Scheme 4 on the dense dsv4up GEMM with ONE main loop (NB_TS=1 tile sign, NB_TS=3 one sign per launch).

The tile sign sigma folds into the wave-uniform A masks of the single plain / Scheme 1 main loop: the mask of 128-K
block k is parity(k) ^ sigma. The old form ran two copies of the main loop behind a sigma branch (NB_TS=4, kept as a
perf control). Co-resident CTAs with different sigma then ran different copies, about 40-130 KB of code apart, and
the dense qkv dgrad GEMM of GPT-OSS was 1.15x the in-kernel Scheme 1.

Checks:
  - source (host-only): in _gemm_tile only the perf controls NB_TS 2 / 4 call the loop copy _nb_mainloop;
  - gfx1250: NB_TS=1 matches bit for bit both the definition where(sigma_tile, -S1(-A), S1(A)), with S1 the presigned
    Scheme 1, and the two-copy NB_TS=4. Both sigma values occur in every multi-tile launch.
  - gfx1250: NB_TS=3 matches the definition with the grid sigma, and both sigma values occur over the seeds.
  - gfx1250: a CUDA-graph replay with a new device seed matches eager under that seed and differs from the
    capture seed's output.
  - gfx1250: the compiled NB_TS=1 kernel has at most one loop. It has no 16-bit SWAR code (the i8 XOR -> i32 hook
    builds the runtime mask from the scalar), no spills and no scratch. The NB_TS=4 control has two loops, which
    checks the loop count.
The shapes cover every main-loop form: K = 1024 (the guard minimum, no pipelined trip), 1536 (one cleanup pair),
3584 (one trip and two cleanup pairs), and 5120 (two trips and two cleanup pairs).

scheme2 reads NUMBUG_* at import, so the GPU checks run in a subprocess. It uses a fresh Triton cache, so the stage
hooks run on every compile.
"""

import ast
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
KERNEL_SRC = ROOT / "primus_turbo" / "gluon" / "gemm" / "gemm_fp8blk_kernel.py"
SHAPES = [(512, 512, 1024), (1024, 768, 1536), (1024, 1024, 3584), (512, 768, 5120)]


def _worker() -> None:  # noqa: C901
    import torch

    import primus_turbo.common.envs as envs
    from primus_turbo import triton_stage_hooks as tsh
    from primus_turbo.gluon.gemm import gemm_fp8blk_kernel as gk
    from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
    from primus_turbo.pytorch.ops import scheme2 as s2

    assert s2.SCHEME == "" and not s2.TILE and not s2.INKERNEL, (s2.SCHEME, s2.TILE, s2.INKERNEL)
    BF, F8, M32 = torch.bfloat16, torch.float8_e4m3fn, 0xFFFFFFFF
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32}
    envs.set_env("PRIMUS_TURBO_DSV4UP_SMALLTILE", "")
    cur, asm = {"ts": None}, []

    def tap(src):
        if "dsv4up_gemm_kernel" in src and s2._CNEG_COMPILING and cur["ts"] is not None:
            asm.append((cur["ts"], cur["K"], src))
        return src

    tsh.register_amdgcn("zz_test_scheme4_onecopy_tap", tap)

    def bits(t):
        return t.contiguous().view(ints[t.element_size()])

    def ndiff(a, b):
        return -1 if (a.shape != b.shape or a.dtype != b.dtype) else int((bits(a) != bits(b)).sum().item())

    def neg8(x):
        return (x.contiguous().view(torch.uint8) ^ 0x80).view(x.dtype)

    def negbits(t):
        return (bits(t) ^ torch.tensor(-(1 << 15), dtype=torch.int16, device=t.device)).view(t.dtype)

    def operands(M, N, K, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        a, pa, _, _ = mx_quant_dual(torch.randn(M, K, device="cuda", generator=gen).to(BF), F8, col=False)
        b, pb, _, _ = mx_quant_dual((torch.randn(N, K, device="cuda", generator=gen) * 0.05).to(BF), F8, col=False)
        return a, b, pa, pb

    def s1(a, b, pa, pb, c):  # validated presigned Scheme 1 (host-signed A, C-neg compile, output sign)
        cur["ts"] = None
        return s2.dense_gemm(g._gemm_nt_raw, a, b, pa, pb, BF, c, rows=0, alt=True, fused=True)

    def s4(a, b, pa, pb, c, ts):
        cur["ts"], cur["K"] = ts, a.shape[1]
        nb = dict(s2.dense_nb(c, a.shape[1], 0, True, ts=True, dev=a.device), NB_TS=ts)
        s2.CNEG_NOW = True
        try:
            with s2.raw():
                return g._gemm_nt_raw(a, b, pa, pb, BF, nb=nb)
        finally:
            s2.CNEG_NOW = False
            cur["ts"] = None

    def tkey(c):
        return (s2.i32(s2.ts_key(c)) ^ int(s2.dseed("cuda").item())) & M32

    def sigma_tiles(M, N, K, c):  # per-element sigma map and the per-tile bits (dense dsv4up, cluster edge cl)
        cl = gk.cluster_of(M, N, K, 0, 0)
        bm = 256 * cl
        z = torch.zeros((), dtype=torch.int64, device="cuda")
        tm = (torch.arange(M, device="cuda") // bm) * cl
        tn = (torch.arange(N, device="cuda") // bm) * cl
        sg = s2.tile_bits(z, tm[:, None], tn[None, :], tkey(c)).bool()
        tiles = s2.tile_bits(z, torch.arange(0, M, bm, device="cuda")[:, None] // bm * cl,
                             torch.arange(0, N, bm, device="cuda")[None, :] // bm * cl, tkey(c))
        return sg, tiles

    def grid_sigma(c):
        z = torch.zeros((), dtype=torch.int64, device="cuda")
        return int(s2.tile_bits(z, z, z, tkey(c)).item())

    fails, calls = [], [900]
    for ci, (M, N, K) in enumerate(SHAPES, 1):
        assert g.small_tile_of(M, N, K, False) == "", (M, N, K)
        it = 61000 + ci
        s2.set_iteration(it)
        a, b, pa, pb = operands(M, N, K, ci)
        calls[0] += 1
        c = calls[0]
        v = s2.dseed_value(it)
        for j in range(64):  # a device seed that gives both tile sigma values
            s2.set_dseed(v + j * 0x9E3779B1)
            sg, tiles = sigma_tiles(M, N, K, c)
            if tiles.numel() < 2 or 0 < int(tiles.sum()) < tiles.numel():
                break
        sp, sn = s1(a, b, pa, pb, c), s1(neg8(a), b, pa, pb, c)
        o1, o4 = s4(a, b, pa, pb, c, 1), s4(a, b, pa, pb, c, 4)
        torch.cuda.synchronize()
        rec = dict(check="ts1", M=M, N=N, K=K, tiles=tiles.numel(), neg_tiles=int(tiles.sum()),
                   vs_definition=ndiff(o1, torch.where(sg, negbits(sn), sp)), vs_two_copy=ndiff(o1, o4),
                   arms_differ=ndiff(sp, sn))
        print("record", rec, flush=True)
        if (rec["vs_definition"] or rec["vs_two_copy"] or not rec["arms_differ"]
                or (rec["tiles"] >= 2 and not 0 < rec["neg_tiles"] < rec["tiles"])):
            fails.append(rec)
        sigs = []
        for j in range(2):  # one sigma per launch: one seed per sigma value
            for t in range(64):
                s2.set_dseed(v + (j * 64 + t) * 0x6C8E9CF5)
                if grid_sigma(c) == j:
                    break
            o3 = s4(a, b, pa, pb, c, 3)
            torch.cuda.synchronize()
            rec = dict(check="ts3", M=M, N=N, K=K, sigma=grid_sigma(c),
                       vs_definition=ndiff(o3, negbits(sn) if grid_sigma(c) else sp))
            print("record", rec, flush=True)
            sigs.append(rec["sigma"])
            if rec["vs_definition"]:
                fails.append(rec)
        if sorted(sigs) != [0, 1]:
            fails.append(dict(check="ts3_both_sigma", M=M, N=N, K=K, sigmas=sigs))

    # graph replay with a new device seed (tile sigma): the kernel reads the seed at replay
    M, N, K = 1024, 1024, 3584
    s2.set_iteration(62000)
    a, b, pa, pb = operands(M, N, K, 77)
    a2, _, _, _ = operands(M, N, K, 78)
    calls[0] += 1
    c = calls[0]
    v1 = s2.dseed_value(62000)
    s2.set_dseed(v1)
    t1 = sigma_tiles(M, N, K, c)[1]
    sa, res = a.clone(), {}
    s4(sa, b, pa, pb, c, 1)  # compile + warm outside the capture
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        res["o"] = s4(sa, b, pa, pb, c, 1)
    sa.copy_(a2)
    for j in range(1, 257):
        v2 = (v1 * 0x2545F491 + 12345 * j) & M32
        s2.set_dseed(v2)
        if not torch.equal(sigma_tiles(M, N, K, c)[1], t1):
            break
    gr.replay()
    torch.cuda.synchronize()
    eager_new = s4(a2, b, pa, pb, c, 1)
    s2.set_dseed(v1)
    eager_old = s4(a2, b, pa, pb, c, 1)
    torch.cuda.synchronize()
    rec = dict(check="graph", vs_eager_new_seed=ndiff(res["o"], eager_new),
               vs_eager_capture_seed=ndiff(res["o"], eager_old))
    print("record", rec, flush=True)
    if rec["vs_eager_new_seed"] or not rec["vs_eager_capture_seed"]:
        fails.append(rec)
    del gr

    # ISA of every C-neg dsv4up compile of a Scheme 4 launch (the tap sees the final amdgcn)
    for ts, k, src in asm:
        loops = len(re.findall(r"Inner Loop Header", src))
        rec = dict(check="isa", NB_TS=ts, K=k, loops=loops,
                   swar16=len(re.findall(r"^\s*v_\w+_(?:b16|u16|i16)\b", src, re.M)),
                   vgpr_spill=int((re.search(r"\.vgpr_spill_count:\s+(\d+)", src) or [0, 0])[1]),
                   sgpr_spill=int((re.search(r"\.sgpr_spill_count:\s+(\d+)", src) or [0, 0])[1]),
                   scratch=int((re.search(r"ScratchSize:\s+(\d+)", src) or [0, 0])[1]),
                   code_bytes=int((re.search(r"codeLenInByte\s*=\s*(\d+)", src) or [0, 0])[1]))
        print("record", rec, flush=True)
        rec["trips"] = (k // 256 - 4) // 6  # pipelined trips; a 1-trip loop is canonicalized away
        if ts in (1, 3) and (loops > 1 or rec["swar16"] or rec["vgpr_spill"] or rec["sgpr_spill"] or rec["scratch"]):
            fails.append(rec)
        if ts == 4 and rec["trips"] >= 2 and loops != 2:  # the loop count sees the two copies of the control
            fails.append(rec)
    long_k = [(ts, k, len(re.findall(r"Inner Loop Header", src))) for ts, k, src in asm if (k // 256 - 4) // 6 >= 2]
    if not any(ts == 1 and n == 1 for ts, _, n in long_k) or not any(ts == 4 and n == 2 for ts, _, n in long_k):
        fails.append(dict(check="isa_tap", compiles=[(ts, k) for ts, k, _ in asm], long_k=long_k))
    print("i8xor_stats", s2.I8XOR_STATS, flush=True)
    if not s2.I8XOR_STATS.get("scalar_mask"):
        fails.append(dict(check="i8xor_scalar_mask", stats=s2.I8XOR_STATS))
    if fails:
        raise SystemExit(f"FAIL {fails}")
    print("WORKER_OK", flush=True)


def _run() -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("NUMBUG_")}
    env.update(NUMBUG_CNEG_HOOK="1")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory(prefix="primus-s4-onecopy-") as cache:
        env["TRITON_CACHE_DIR"] = cache
        return subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker"], env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1800, check=False)


def _ts_values(test: ast.expr) -> set:
    """NB_TS values for which an if-test `NB_TS == a or NB_TS == b ...` holds (empty if it has another form)."""
    vals = set()
    for t in (test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) else [test]):
        if not (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "NB_TS"
                and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and isinstance(t.comparators[0], ast.Constant)):
            return set()
        vals.add(t.comparators[0].value)
    return vals


def test_dense_scheme4_one_main_loop_source():
    """In _gemm_tile only the two-loop perf controls (NB_TS 2 / 4) call _nb_mainloop. Production NB_TS 1 / 3 runs
    the single inline loop."""
    tree = ast.parse(KERNEL_SRC.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_gemm_tile")
    parents = {}
    for node in ast.walk(fn):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node
    sites = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_nb_mainloop"]
    assert sites, "no _nb_mainloop call left in _gemm_tile (update this test with the controls)"
    for call in sites:
        node, guard = call, None
        while node in parents:
            child, node = node, parents[node]
            if isinstance(node, ast.If) and child in node.body and _ts_values(node.test):
                guard = _ts_values(node.test)
                break
        assert guard and guard <= {2, 4}, (call.lineno, guard)
    # one inline pipelined loop (`for _ in range(0, (iter_max - 4) // 6)`) outside the controls' branch
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
             and getattr(n.iter.func, "id", "") == "range" and "iter_max" in ast.unparse(n.iter)]
    assert len(loops) == 1, [n.lineno for n in loops]


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
elif __name__ != "__main__":
    from tests.pytorch.ops.gfx1250_helper import requires_gfx1250

    @requires_gfx1250
    def test_dense_scheme4_one_main_loop_gfx1250():
        p = _run()
        tail = p.stdout[-8000:]
        assert p.returncode == 0 and "WORKER_OK" in p.stdout, tail
        assert "with a scalar runtime mask" in p.stdout, tail  # the i8 XOR hook built the runtime masks from scalars
        n_rec = p.stdout.count("record {'check': 'ts1'")
        assert n_rec == len(SHAPES), tail
        assert p.stdout.count("record {'check': 'ts3'") == 2 * len(SHAPES), tail
        assert "record {'check': 'graph'" in p.stdout, tail
