###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""probe_ag_ts.py M N K CHUNKS SEG [SLEEP]: SLEEP is the spin's s_sleep count (op: 1); per-tile clock stamps of ag_gemm_sdma (a copy of the launcher): tile start,
after the flag wait, end. SEG 1: GROUP_M super-tiles inside each arrival segment (own rows, then each chunk),
0: over all m-blocks (the op). Per class (own / chunk c): start, wait, main loop + epilogue, end (µs from the
earliest tile start), rank 0, second call of each parts mode."""

import os
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import Constexpr, T

from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import ag_gemm_kernel as ag
from primus_turbo.flydsl.fused_collective_gemm.gfx1250.ag_gemm_kernel import (
    EB,
    WAVE,
    _addr,
    _check_arena,
    nt_gemm_tile,
)
from primus_turbo.flydsl.fused_collective_gemm.gfx1250.gemm_rs_kernel import _tile_mn
from primus_turbo.flydsl.mega.gfx1250.prims import ld, read_clock, st, wait_mem_all


@ASTRewriter.transform
def spin_sleep(flag_base, flag_idx, expected, sleep: int):
    wait_mem_all()
    flag = ld(flag_base, flag_idx, scope="sys", dtype=fx.T.i64)
    while flag < expected:
        fx.rocdl.s_sleep(fx.Int32(sleep))
        wait_mem_all()
        flag = ld(flag_base, flag_idx, scope="sys", dtype=fx.T.i64)


@flyc.jit
def _probe_ag(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i64_bank: fx.Int64,
    i64_flags: fx.Int64,
    i64_epoch: fx.Int64,
    i64_dbg: fx.Int64,
    M: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    NUM_RANKS: Constexpr[int],
    RANK: Constexpr[int],
    CHUNKS: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    group_m: Constexpr[int],
    issue_first: Constexpr[int],
    lds_cosched: Constexpr[int],
    SEG: Constexpr[int],
    SLEEP: Constexpr[int],
):
    block = m_warp * n_warp * WAVE
    arena_bytes = _check_arena(tile_m, tile_n, tile_k)
    mb_local = M // tile_m
    mb_chunk = mb_local // CHUNKS
    m_blocks = NUM_RANKS * mb_local
    n_blocks = (N + tile_n - 1) // tile_n
    tiles = m_blocks * n_blocks
    peers = NUM_RANKS - 1

    @flyc.kernel(name="probe_ag_ts", known_block_size=[block, 1, 1])
    def k(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i64_bank: fx.Int64,
        i64_flags: fx.Int64,
        i64_epoch: fx.Int64,
        i64_dbg: fx.Int64,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        t0 = read_clock()
        pid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        if const_expr(SEG):
            own_tiles = fx.Int32(mb_local * n_blocks)
            seg = fx.Int32(peers * mb_chunk * n_blocks)
            own = pid < own_tiles
            r = own.select(fx.Int32(0), pid - own_tiles)
            lo, nbo = _tile_mn(pid, mb_local, n_blocks, group_m)
            q, nbp = _tile_mn(r % seg, peers * mb_chunk, n_blocks, group_m)
            chunk = own.select(fx.Int32(0), r // seg)
            block_n = own.select(nbo, nbp)
            lm = own.select(lo, fx.Int32(mb_local) + chunk * fx.Int32(peers * mb_chunk) + q)
        else:
            num_pid_in_group = fx.Int32(group_m * n_blocks)
            first_m = (pid // num_pid_in_group) * fx.Int32(group_m)
            rest_m = fx.Int32(m_blocks) - first_m
            group_size_m = (rest_m < fx.Int32(group_m)).select(rest_m, fx.Int32(group_m))
            pid_in_group = pid % num_pid_in_group
            lm = rocdl.readfirstlane(T.i32, first_m + pid_in_group % group_size_m)
            block_n = rocdl.readfirstlane(T.i32, pid_in_group // group_size_m)
        own = lm < fx.Int32(mb_local)
        r = own.select(fx.Int32(0), lm - fx.Int32(mb_local))
        per_chunk = fx.Int32(peers * mb_chunk)
        chunk = r // per_chunk
        q = r % per_chunk
        peer = (fx.Int32(RANK + 1) + q // fx.Int32(mb_chunk)) % fx.Int32(NUM_RANKS)
        src = own.select(fx.Int32(RANK), peer)
        mb_src = own.select(lm, chunk * fx.Int32(mb_chunk) + q % fx.Int32(mb_chunk))
        m_row = src * fx.Int32(M) + mb_src * fx.Int32(tile_m)
        rec = i64_dbg + fx.Int64(pid) * fx.Int64(64)
        if tid == fx.Int32(0):
            st(rec, 0, t0, scope="agent")
            st(rec, 4, fx.Int64(own.select(fx.Int32(-1), chunk)), scope="agent")
        if (tid < fx.Int32(1)) & (lm >= fx.Int32(mb_local)):
            spin_sleep(i64_flags, src * fx.Int32(CHUNKS) + chunk, i64_epoch, SLEEP)
        fx.gpu.barrier()
        if tid == fx.Int32(0):
            st(rec, 1, read_clock(), scope="agent")
        row_bytes = fx.Int64(K * EB)
        a_off = own.select(
            fx.Int64(mb_src * fx.Int32(tile_m)) * row_bytes,
            i64_bank - _addr(arg_a) + fx.Int64(m_row) * row_bytes,
        )
        blk_n = block_n * fx.Int32(tile_n)
        c_addr = _addr(arg_c) + (fx.Int64(m_row) * fx.Int64(N) + fx.Int64(blk_n)) * fx.Int64(EB)
        nt_gemm_tile(
            arena.base_ptr,
            gA_base=fx.recast_iter(fx.Int8, arg_a),
            lda=K,
            a_row0=m_row,
            a_rows=fx.Int32(NUM_RANKS * M),
            row_idx_table=None,
            row_idx_base=None,
            gB_base=fx.recast_iter(fx.Int8, arg_b),
            ldb=K,
            b_slab=fx.Int64(0),
            blk_n=blk_n,
            c_addr=c_addr,
            ldc=N,
            m_rows=fx.Int32(tile_m),
            n_valid=fx.Int32(N) - blk_n,
            i32_k=fx.Int32(K),
            live=pid >= fx.Int32(0),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            gather=False,
            issue_first=bool(issue_first),
            lds_cosched=bool(lds_cosched),
            a_byte_off=a_off,
        )
        fx.gpu.barrier()
        if tid == fx.Int32(0):
            st(rec, 2, read_clock(), scope="agent")

    k(arg_c, arg_a, arg_b, i64_bank, i64_flags, i64_epoch, i64_dbg).launch(
        grid=(tiles, 1, 1), block=(block, 1, 1), stream=stream
    )


_probe_ag.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
g = dist.group.WORLD
rank, R = g.rank(), g.size()
M, N, K, CH, SEG = (int(x) for x in sys.argv[1:6])
SLEEP = int(sys.argv[6]) if len(sys.argv) > 6 else 1
torch.manual_seed(rank)
a = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
b = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()
tiles = R * (M // 256) * ((N + 255) // 256)
dbg = torch.zeros(tiles, 8, dtype=torch.int64, device="cuda")
orig = ag._launch


def launch(launcher, args, n):
    if launcher is ag._launch_ag_gemm_sdma:
        args = args[:7] + (dbg.data_ptr(),) + args[7:-1] + (SEG, SLEEP)
        key = args[-(n + 1) :]
        fn = launch.cache.get(key)
        if fn is None:
            launch.cache[key] = flyc.compile(_probe_ag, *args)
        else:
            fn(*args)
    else:
        orig(launcher, args, n)


launch.cache = {}
ag._launch = launch

from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import sdma as _sdma

EVS = []
_begin, _batch = _sdma.SdmaPusher.begin, _sdma.SdmaPusher._batch


def begin(self):
    ep = _begin(self)
    EVS.clear()
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    EVS.append(("kernel_q", e))
    return ep


def batch(self, dsts, srcs, nbytes):
    _batch(self, dsts, srcs, nbytes)
    e = torch.cuda.Event(enable_timing=True)
    e.record(self.stream)
    EVS.append(("flags" if nbytes == 8 else "data", e))


_sdma.SdmaPusher.begin, _sdma.SdmaPusher._batch = begin, batch
for parts in ("all", "comm", "all", "gemm"):
    for it in range(4):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda._sleep(1_000_000)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        ag.ag_gemm_sdma(a, b, g, chunks=CH, parts=parts)
        e.record()
        torch.cuda.synchronize()
    if EVS and parts != "gemm":
        t0 = EVS[0][1]
        tl = " ".join(f"{n}@{t0.elapsed_time(e) * 1e3:.0f}" for n, e in EVS[1:])
        lines = [None] * R
        dist.all_gather_object(lines, tl)
        if rank == 0:
            for r_, l_ in enumerate(lines):
                print(f"RESULT   copies parts {parts} rank {r_}: {l_}", flush=True)
    if parts == "comm":
        continue
    d = dbg.cpu()
    base = d[:, 0].min().item()
    us = (d[:, :3] - base).double() / 100.0
    if rank == 0:
        print(
            f"RESULT seg {SEG} sleep {SLEEP} parts {parts} chunks {CH} M {M} N {N} K {K}: call {s.elapsed_time(e) * 1e3:.0f} us, last tile end {us[:, 2].max():.0f} us",
            flush=True,
        )
        for c in [-1] + list(range(CH)):
            idx = (d[:, 4] == c).nonzero().flatten()
            u = us[idx]
            wait = u[:, 1] - u[:, 0]
            body = u[:, 2] - u[:, 1]
            name = "own " if c < 0 else f"c{c}  "
            print(
                f"RESULT   {name}: n {len(idx):4d} start med {u[:, 0].median():6.0f} max {u[:, 0].max():6.0f} | wait med {wait.median():5.0f} max {wait.max():5.0f} | body med {body.median():5.0f} | end max {u[:, 2].max():6.0f}",
                flush=True,
            )
dist.barrier()
torch.cuda.synchronize()
sys.stdout.flush()
os._exit(0)
