###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Scheme 4 grouped MXFP8 GEMMs with the K-block sign XOR after the LDS read (NUMBUG_S4_XPOST=1, nb_xpost.py).

On hand-picked group sizes, every Scheme 4 launch with NB_XPOST=1 must match two references bit for bit:
  - the same launch with the sign XOR at the global load (NB_XPOST=0);
  - the Scheme 4 definition where(sigma_tile, -S1(A ^ 0x80), S1(A)), with S1 the in-kernel Scheme 1 of the same kernel.
The group sizes are the pipeline edge cases. A 1-block group (variable-K loop_k = 1) runs no pipelined iteration and
computes its only block in the first peeled iteration. This case once computed the wrong K-block sign on every
1-block group. The other cases are 2-block groups, groups that start at odd global 128-blocks, empty groups and
1-token groups. Covered: persistent fwd / dgrad and variable-K wgrad, with both variable-K fragment choices
(NUMBUG_S4_XPOST_VK=a|b).

scheme2 reads NUMBUG_* at import, so each check runs in a subprocess with its own environment. The subprocess also
uses a fresh Triton cache, so the stage hooks (and their pipeline-shape guard) run on every compile.
"""

import os
import pathlib
import subprocess
import sys
import tempfile

import pytest

# (name, group sizes, N, K): 1-block groups (one also 1 token), 2-block groups, odd block starts, an empty group
CASES = [
    ("j1_odd_starts", [100, 1, 130, 257, 128, 383], 768, 1024),
    ("j1_empty_group", [129, 64, 0, 200, 50], 768, 1024),
    ("j2_odd_starts", [256, 128, 129, 255], 2880, 2880),
    ("tiny_groups", [1, 127, 129], 768, 1024),
]
KERNELS = ("_grouped_mxfp8_persistent_gemm_kernel", "_grouped_mxfp8_variable_k_gemm_kernel")


def _worker(vk: str) -> None:  # noqa: C901
    import importlib

    import torch

    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.core.low_precision import ScalingRecipe as R
    from primus_turbo.pytorch.ops import scheme2 as s2
    from primus_turbo.pytorch.ops.quantization import grouped_quantize_fp8_with_trans, quantize_fp8_with_trans
    from primus_turbo.triton.grouped_gemm import nb_xpost

    gg = importlib.import_module("primus_turbo.pytorch.ops.grouped_gemm_fp8")  # the package exports a same-named op
    assert s2.SCHEME == "" and s2.XPOST and s2.GRAN == "tile", (s2.SCHEME, s2.XPOST, s2.GRAN)
    BF, F8, MX = torch.bfloat16, torch.float8_e4m3fn, ScalingGranularity.MX_BLOCKWISE
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32}

    def bits(t):
        return t.contiguous().view(ints[t.element_size()])

    def ndiff(a, b):
        return -1 if (a.shape != b.shape or a.dtype != b.dtype) else int((bits(a) != bits(b)).sum().item())

    def neg8(x):
        return (x.contiguous().view(torch.uint8) ^ 0x80).view(x.dtype)

    def negbits(t):
        i = bits(t)
        return (i ^ torch.tensor(-(1 << (8 * t.element_size() - 1)), dtype=i.dtype, device=t.device)).view(t.dtype)

    def launch(name, nb, fn, xpost=True):
        s2.XPOST = xpost
        try:
            with s2.grouped_launch(True, name, nb):
                return fn()
        finally:
            s2.XPOST = True

    fails, calls = [], [700]
    for ci, (case, lens_l, N, K) in enumerate(CASES, 1):
        seed = 900 + ci
        G, T = len(lens_l), sum(lens_l)
        lens = torch.tensor(lens_l, dtype=torch.int64, device="cuda")
        offs = torch.zeros(G + 1, dtype=torch.int64, device="cuda")
        offs[1:] = torch.cumsum(lens, 0)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(T, K, device="cuda", generator=gen).to(BF)
        dy = (torch.randn(T, N, device="cuda", generator=gen) * 0.01).to(BF)
        w = (torch.randn(G, N, K, device="cuda", generator=gen) * 0.05).to(BF)

        def gq(t):
            return grouped_quantize_fp8_with_trans(t, F8, MX, lens, offs, block_size=32, scaling_recipe=R(),
                                                   scaling_recipe_for_trans=R())

        xq, gq_ = gq(x), gq(dy)
        wq = quantize_fp8_with_trans(w, F8, MX, block_size=32, scaling_recipe=R(use_2d_block=True),
                                     scaling_recipe_for_trans=R(use_2d_block=True))
        a_row, a_srow, a_col, a_scol, _, offs_pad_row, _, _ = xq
        g_row, g_srow, g_col, g_scol, _, goffs_pad_row, lens_pc, offs_pc = gq_
        b_row, b_srow, b_col, b_scol = wq
        s2.set_iteration(40000 + seed)
        s2.set_dseed(s2.dseed_value(40000 + seed))

        def tkey(c):
            return (s2.i32(s2.key(c, "A")) ^ int(s2.dseed("cuda").item())) & 0xFFFFFFFF

        def check(kernel, out, out_load, ref, tiles):
            n, k = tiles.numel(), int(tiles.sum())
            rec = dict(case=case, kernel=kernel, vs_definition=ndiff(out, ref), vs_load_site=ndiff(out, out_load),
                       tiles=n, neg_tiles=k)
            print("record", rec, flush=True)
            if rec["vs_definition"] or rec["vs_load_site"] or (n >= 8 and not 0 < k < n):
                fails.append(rec)

        # persistent fwd / dgrad: 256 x 256 tiles of group-local rows
        for gtype, A, sA, B, sB, offs_pad, ncols in [("fwd", a_row, a_srow, b_row, b_srow, offs_pad_row, N),
                                                     ("dgrad", g_row, g_srow, b_col, b_scol, goffs_pad_row, K)]:
            calls[0] += 1
            c = calls[0]
            glob = s2.epi_glob(A.shape[1])

            def pers(a, nb, xpost=True):
                return launch(KERNELS[0], nb, lambda: gg.grouped_gemm_fp8_impl(
                    a, B, sA, sB, lens, offs_pad, trans_a=False, trans_b=True, out_dtype=BF, granularity=MX.value,
                    num_cu=None, default_backend=BackendType.FLYDSL.value, group_offs_out=offs)[:T], xpost)

            def s1nb():
                return s2.grouped_nb(0, 0, False, True, glob=glob, ops=1, ts=False)

            def s4nb():
                return s2.grouped_nb(s2.key(c, "A"), 0, False, True, glob=glob, ops=1, ts=True)

            sp, sn = pers(A, s1nb()), pers(neg8(A), s1nb())
            out, out_load = pers(A, s4nb()), pers(A, s4nb(), xpost=False)
            k = tkey(c)
            r = torch.arange(T, device="cuda")
            gi = torch.searchsorted(offs[1:].contiguous(), r, right=True)
            tn = torch.arange(ncols, device="cuda") // 256
            sg = s2.tile_bits(gi[:, None], ((r - offs[gi]) // 256)[:, None], tn[None, :], k).bool()
            tiles = [s2.tile_bits(torch.tensor(g), torch.arange(-(-lens_l[g] // 256))[:, None],
                                  torch.arange(-(-ncols // 256))[None, :], k).flatten() for g in range(G) if lens_l[g]]
            torch.cuda.synchronize()
            check("persistent_" + gtype, out, out_load, torch.where(sg, negbits(sn), sp), torch.cat(tiles))

        # variable-K wgrad: LHS = dY colwise [N, T_pad], RHS = x colwise [K, T_pad] -> [G, N, K], 256 x 128 tiles
        calls[0] += 1
        c = calls[0]

        def vark(lhs, nb, xpost=True):
            return launch(KERNELS[1], nb, lambda: gg._grouped_gemm_fp8_variable_k_impl_wrapper(
                lhs, a_col, g_scol, a_scol, lens_pc, offs_pc, trans_a=False, trans_b=False, trans_c=False,
                out_dtype=BF, granularity=MX.value, num_cu=None, default_backend=BackendType.FLYDSL.value), xpost)

        def s1nb_v():
            return s2.grouped_nb(0, 0, False, True, gglob=True, ops=1, ts=False)

        def s4nb_v():
            return s2.grouped_nb(s2.key(c, "A"), 0, False, True, gglob=True, ops=1, ts=True)

        sp, sn = vark(g_col, s1nb_v()), vark(neg8(g_col), s1nb_v())
        out, out_load = vark(g_col, s4nb_v()), vark(g_col, s4nb_v(), xpost=False)
        k = tkey(c)
        gi = torch.arange(G, device="cuda")[:, None, None]
        tm = (torch.arange(N, device="cuda") // 256)[None, :, None]
        tn = (torch.arange(K, device="cuda") // 128)[None, None, :]
        sg = s2.tile_bits(gi, tm, tn, k).bool()
        tiles = s2.tile_bits(torch.arange(G)[:, None, None], torch.arange(-(-N // 256))[None, :, None],
                             torch.arange(-(-K // 128))[None, None, :], k)
        torch.cuda.synchronize()
        check("variable_k_wgrad", out, out_load, torch.where(sg, negbits(sn), sp), tiles)

    print("xpost_stats", nb_xpost.XPOST_STATS, flush=True)
    if fails:
        raise SystemExit(f"FAIL {fails}")
    print("WORKER_OK", flush=True)


def _run(vk: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("NUMBUG_")}
    env.update(NUMBUG_S4_XPOST="1", NUMBUG_S4_XPOST_VK=vk, NUMBUG_CNEG_HOOK="1")
    root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory(prefix=f"primus-s4-xpost-{vk}-") as cache:
        env["TRITON_CACHE_DIR"] = cache
        return subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", vk], env=env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1800, check=False)


if __name__ != "__main__":
    from tests.pytorch.ops.gfx1250_helper import requires_gfx1250

    @requires_gfx1250
    @pytest.mark.parametrize("vk", ["a", "b"])
    def test_scheme4_xpost_grouped_edge_groups(vk):
        p = _run(vk)
        tail = p.stdout[-6000:]
        assert p.returncode == 0 and "WORKER_OK" in p.stdout, tail
        for name in KERNELS:  # the hook rewrote both kernels (no silent fallback to an unsigned operand)
            assert f"nb_xpost: {name}: sign XOR" in p.stdout, (name, tail)
            assert f"nb_xpost llir: {name}:" in p.stdout, (name, tail)
        assert p.stdout.count("record {") == 3 * len(CASES), tail


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    _worker(sys.argv[2])
