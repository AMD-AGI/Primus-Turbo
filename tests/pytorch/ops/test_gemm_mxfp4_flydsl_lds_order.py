###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""LDS read / refill order of the MXFP4 FlyDSL GEMMs' K loops. Compile only, no GPU.

Covered: the stock dense GEMM (``_MXFP4_DENSE_ELGK``), the dense GLU / dGLU kernels (``_glu_quant_entry``, same
constant), the Flux (P3) dense kernel that ``FLUX_FP4_PASSES`` selects, and the grouped kernels (``_GMXFP4_ELGK``):
NT in bf16 and fp16, variable-K wgrad in both, and the fused GLU / dGLU.

The K loop refills an LDS buffer with LDS-DMA (``buffer_load ... lds``) while other waves may still be reading it
with ``ds_read``. Only a barrier orders a wave's read before another wave's refill, and a barrier does not wait for
a read that is still in flight: that needs ``s_waitcnt lgkmcnt`` before it. Two rules are pinned on the built ISA:

* ``_late_reads``: no ``s_barrier`` that is followed by an LDS refill (before the next ``s_barrier``) is passed with
  LDS reads still in flight.
* ``_unwaited_register_reads``: no instruction reads the destination registers of a ``ds_read`` before an
  ``s_waitcnt lgkmcnt`` has retired that read (LDS returns data in issue order, so ``lgkmcnt(k)`` retires all but
  the ``k`` youngest LDS operations, writes included).

Both are sufficient conditions for these kernels' structure, checked on one wave's instruction stream in program
order (each K loop body walked twice). They do not model a barrier-count difference between waves (none of these
kernels has a wave-dependent branch), and they are not a general checker: a read that is a whole barrier too late is
not seen. They never look at an address, so the grouped kernels' A-fragment base, which depends on the parity of a
workgroup-uniform runtime value, does not enter: a barrier that is passed with a read in flight is reported whichever
bytes that read fetches.

Mutation tests show the rules fire: a build with the old phase-barrier depth (``elgk = 9``) of each family, and the
coop build with the prologue's last barrier deleted. The P3 kernel's launch is built the same way, over its own
variants (the scale layout, the epilogue twins, the output dtype, accumulate, bias, a padded or odd K, a half-width N
tail, split-K). Its timed tuner, which once raced a deeper pipe, is checked without a build.

The P3 builds are also pinned on the ``vmcnt`` side of the phase barrier, which the regex rules cannot see: the next
phase reads the block this phase's LDS-DMA staged, so the barrier must wait for it (a full drain, or the deferred B
drain of the stock kernel's #810, whose counts are checked against the loads the loop issues).
"""

import json
import os
import re
import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("flydsl")

# One compile-only build of the dense GEMM. argv: elgk ("D": the shipped _MXFP4_DENSE_ELGK) M N K block_n variant.
_BUILD_DENSE = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G

    class _Stream:
        cuda_stream = 0

    G._mxfp4_ncu = lambda: 256  # MI355X; no GPU here
    elgk = G._MXFP4_DENSE_ELGK if sys.argv[1] == "D" else int(sys.argv[1])
    M, N, K, bn = map(int, sys.argv[2:6])
    variant = sys.argv[6]
    gm, gn, xcd = G._mxfp4_nt_config(M, N, K)
    pre = variant == "prepacked"
    launch = G._compile_mxfp4_fused(
        K, gm, xcd, gn, 10, elgk, prepacked=pre, taccw=variant == "taccw", coop=variant == "coop",
        n_tail=N % bn, mn=G._mxfp4_mn_specialise(M, N, bn, 256), block_n=bn, block_m=256,
    )
    i8 = lambda *s: torch.zeros(*s, dtype=torch.int8)
    i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)
    C = torch.zeros(M, N, dtype=torch.bfloat16)
    if pre:
        flyc.compile(launch, i8(M, K // 2), i8(N, K // 2), C, i32(M * K // 128), i32(N * K // 128), M, N, _Stream())
    else:
        flyc.compile(
            launch, i8(M, K // 2), i8(N, K // 2), C, i32(M, K // 128), i32(N, K // 128),
            i32(M * K // 128), i32(N * K // 128), M, N, C, C, _Stream(),
        )
    """
)

# One compile-only build of a grouped kernel or of the dense GLU / dGLU kernel, 8 groups. argv: elgk, kind, flags.
# "D" builds with what the shipped call sites pass: the GLU and dGLU kernels through the entries that build them
# (``_glu_entry``, ``_glu_quant_entry``), the plain NT and wgrad through ``_GMXFP4_ELGK``, which their public
# functions pass. A number patches the constants every call site reads, to build with an old phase-barrier depth.
# kind: nt (grouped NT forward / dgrad), wgrad (variable-K), gglu / gdglu (grouped GLU / dGLU with the epilogue
# quant), dglu / ddglu (the dense GLU / dGLU kernels). flags: fp16 (output dtype), beta (wgrad accumulates), kreal
# (the K of the grouped GLU forward, 128 short of the padded K).
_BUILD_OTHER = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G
    import primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp4_glu_kernel as GLU
    import primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp4_kernel as GK

    class _Stream:
        cuda_stream = 0

    G._mxfp4_ncu = lambda: 256  # MI355X; no GPU here
    if sys.argv[1] != "D":
        G._MXFP4_DENSE_ELGK = GK._GMXFP4_ELGK = GLU._GMXFP4_ELGK = int(sys.argv[1])
    kind, flags = sys.argv[2], set(sys.argv[3].split(","))
    fp16 = "fp16" in flags
    i8 = lambda *s: torch.zeros(*s, dtype=torch.int8)
    u8 = lambda *s: torch.zeros(*s, dtype=torch.uint8)
    i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)
    f32 = lambda *s: torch.zeros(*s, dtype=torch.float32)
    bf = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)
    E = 8
    if kind == "nt":
        N, M, K = 3072, 4096, 3072
        kreal = 2944 if "kreal" in flags else K
        gm, xcd, gn, span, ntf = GK._GMXFP4_NT_CFG
        launch, _ = GK._compile_grouped_mxfp4_nt_fused(
            K, E, N, gm, xcd, gn, 10, GK._GMXFP4_ELGK, fp16, k_real=kreal, span=span, cst_nt=ntf
        )
        C = torch.zeros(M, N, dtype=torch.float16 if fp16 else torch.bfloat16)
        flyc.compile(
            launch, i8(M, kreal // 2), i8(E, N, kreal // 2), C, i32(M * K // 128), i32(E * N * K // 128),
            i32(1024), i32(1024), i32(2 * E + 2), M, N, 4096, 1, 1, _Stream(),
        )
    elif kind == "wgrad":
        N, Mt = 3072, 8192
        gm, xcd, gn, ntf, wgt = GK._GMXFP4_WGRAD_CFG
        launch, _ = GK._compile_grouped_mxfp4_wgrad_fused(
            N, N, E, gm, xcd, gn, ntf, wgt, 10, GK._GMXFP4_ELGK, fp16, "beta" in flags
        )
        C = torch.zeros(E, N, N, dtype=torch.float16 if fp16 else torch.bfloat16)
        flyc.compile(
            launch, i8(N, Mt // 2), i8(N, Mt // 2), C, i32(N * Mt // 32 // 4), i32(N * Mt // 32 // 4),
            i32(1024), i32(1024), i32(2 * E + 2), Mt, _Stream(),
        )
    elif kind in ("gglu", "gdglu"):
        M, K256, I = 4096, 3072, 1536
        glu = kind == "gglu"
        kreal = 2944 if glu else K256
        cfg = GK._select_gmxfp4_nt_cfg(M, E)
        key = GLU._glu_key(K256, kreal, E, I, False, cfg, epi_act_quant=glu, dglu_epi_quant=not glu)
        launch = GLU._glu_entry(cfg, key, glu).raw
        col_rows = 256 * 8
        if glu:
            flyc.compile(
                launch, i8(M, kreal // 2), i8(E, 2 * I, kreal // 2), bf(M, 2 * I), f32(M), i32(M * K256 // 128),
                i32(E * 2 * I * K256 // 128), i32(1024), i32(1024), i32(2 * E + 2), M, I, 4096, 1, 1,
                i32(M * I // 8), u8(M * I // 32), i32(M * I // 8), u8(M * I // 32), col_rows, 0, _Stream(),
            )
        else:
            flyc.compile(
                launch, i8(M, kreal // 2), i8(E, I, kreal // 2), bf(M, 2 * I), f32(M), f32(M, 8),
                i32(M * K256 // 128), i32(E * I * K256 // 128), i32(1024), i32(1024), i32(2 * E + 2), M, I, 4096, M,
                1, 1, i32(M * 2 * I // 8), u8(M * 2 * I // 32), i32(M * 2 * I // 8), u8(M * 2 * I // 32),
                col_rows, 0, _Stream(),
            )
    else:
        glu = kind == "dglu"
        M, I, K = 4096, 1536, 3072
        cfg = G._mxfp4_nt_config(M, I, K)
        launch = G._glu_quant_entry(cfg, (M, I, K, None, False, False, "silu", None), glu).raw
        bn = 2 * I if glu else I
        probs = f32(M)
        args = [i8(M, K // 2), i8(bn, K // 2), bf(M, 2 * I if glu else I), i8(M * K // 32), i8(bn * K // 32),
                i32(M * K // 128), i32(bn * K // 128), M, I, probs]
        if not glu:
            args.append(probs)
        args += [i32(M * I // 4), i8(M * I // 32), i32(M * I // 4), i8(M * I // 32), M, 0, 0, _Stream()]
        flyc.compile(launch, *args)
    """
)

# The same for the P3 dense GEMM. argv: elgk ("D": the shipped _MXFP4_DENSE_ELGK) M N K options (JSON: "variant" is
# prepacked / raw / taccw / coop; the rest are _compile_mxfp4_fused options). K is the true contraction: the loop
# extent is rounded up to 256 and the operands' row stride defaults to K / 2, as the public entry point does.
_BUILD_P3 = textwrap.dedent(
    """
    import json
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_p3 as G

    class _Stream:
        cuda_stream = 0

    G._MXFP4_NCU[:] = [256]  # MI355X; no GPU here
    elgk = G._MXFP4_DENSE_ELGK if sys.argv[1] == "D" else int(sys.argv[1])
    M, N, K = map(int, sys.argv[2:5])
    opts = json.loads(sys.argv[5])
    variant = opts.pop("variant")
    row_bytes = opts.pop("row_bytes", None)
    Kw = (K + 255) // 256 * 256
    gm, gn, xcd = G._mxfp4_nt_config(M, N, Kw)
    launch, _ = G._compile_mxfp4_fused(
        Kw, gm, xcd, gn, 10, elgk, prepacked=variant == "prepacked", taccw=variant == "taccw", coop=variant == "coop",
        n_tail=N % 256, k_real=None if K == Kw else K, row_bytes=row_bytes, mn=G._mxfp4_mn_specialise(M, N), **opts,
    )
    u8 = lambda *s: torch.zeros(*s, dtype=torch.uint8)
    i8 = lambda *s: torch.zeros(*s, dtype=torch.int8)
    i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)
    rows = lambda x: (x + 255) // 256 * 256
    C = torch.zeros(M * opts.get("ksplit", 1), N, dtype=torch.float16 if opts.get("out_fp16") else torch.bfloat16)
    bias = torch.zeros(N, dtype=torch.float32) if opts.get("has_bias") else u8(M * K // 32)
    flyc.compile(
        launch, i8(M, row_bytes or K // 2), i8(N, row_bytes or K // 2), C, u8(M * K // 32), u8(N * K // 32),
        i32(rows(M) * Kw // 128), i32(rows(N) * Kw // 128), bias, M, N, _Stream(),
    )
    """
)

# The checkout under test. The builds run in child processes in a temporary directory, so put the checkout first
# on their path: otherwise they import an installed ``primus_turbo``, which may predate the constants built here.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class _Build:
    """One compile-only build: the child script, its arguments after the elgk, and the kernel whose ISA is checked."""

    def __init__(self, script, args, kernel):
        self.script, self.args, self.kernel = script, tuple(map(str, args)), kernel


def _dense(M, N, K, block_n, variant):
    return _Build(_BUILD_DENSE, (M, N, K, block_n, variant), "kernel_gemm_4w")


# The dense GEMM at the Flux backward shapes and its builds. "prepacked" is the default build, "raw" repacks the
# scales in the kernel, "taccw" / "coop" are the epilogue twins, block_n = 192 is the narrow tile, N = 3136 has a
# half-width tail tile.
_DENSE = {
    "prepacked-3072x3072x16384": _dense(3072, 3072, 16384, 256, "prepacked"),
    "prepacked-16384x12288x3072": _dense(16384, 12288, 3072, 256, "prepacked"),
    "prepacked-16384x3072x12288": _dense(16384, 3072, 12288, 256, "prepacked"),
    "raw": _dense(3072, 3072, 16384, 256, "raw"),
    "taccw": _dense(3072, 3072, 16384, 256, "taccw"),
    "coop": _dense(3072, 3072, 16384, 256, "coop"),
    "block_n192": _dense(3072, 3072, 16384, 192, "prepacked"),
    "half_n_tail": _dense(4096, 3136, 3072, 256, "prepacked"),
}

# The grouped kernels and the dense GLU / dGLU, as the MoE and MLP ops build them (see _BUILD_OTHER). The wgrad
# builds cover both output dtypes and the accumulating (beta = 1) epilogue.
_OTHER = {
    "grouped_nt-bf16": _Build(_BUILD_OTHER, ("nt", "bf16"), "kernel_grouped_mxfp4_nt"),
    "grouped_nt-fp16": _Build(_BUILD_OTHER, ("nt", "fp16"), "kernel_grouped_mxfp4_nt"),
    "grouped_nt-bf16-kreal": _Build(_BUILD_OTHER, ("nt", "bf16,kreal"), "kernel_grouped_mxfp4_nt"),
    "grouped_wgrad-bf16": _Build(_BUILD_OTHER, ("wgrad", "bf16"), "kernel_grouped_mxfp4_wgrad"),
    "grouped_wgrad-fp16": _Build(_BUILD_OTHER, ("wgrad", "fp16"), "kernel_grouped_mxfp4_wgrad"),
    "grouped_wgrad-fp16-beta": _Build(_BUILD_OTHER, ("wgrad", "fp16,beta"), "kernel_grouped_mxfp4_wgrad"),
    "grouped_glu": _Build(_BUILD_OTHER, ("gglu", "bf16"), "kernel_grouped_mxfp4_nt_glu_quant"),
    "grouped_dglu": _Build(_BUILD_OTHER, ("gdglu", "bf16"), "kernel_grouped_mxfp4_nt_dglu_quant"),
    "dense_glu": _Build(_BUILD_OTHER, ("dglu", "bf16"), "kernel_gemm_4w_glu_quant"),
    "dense_dglu": _Build(_BUILD_OTHER, ("ddglu", "bf16"), "kernel_gemm_4w_dglu_quant"),
}

_CLEAN = {**_DENSE, **_OTHER}


def _p3(M, N, K, **opts):
    return _Build(_BUILD_P3, (M, N, K, json.dumps(opts, sort_keys=True)), "kernel_gemm_4w")


# The P3 dense GEMM. "prepacked" is the default build and "raw" repacks the scales in the kernel; the other lines are
# the variants whose phase structure differs: the epilogue twins, an fp16 output (no folded C store), accumulate,
# bias, a compile-time tile decode (more tiles than CUs), a half-width N tail, an odd trip count, a trip count of
# two, a K padded to 256 (odd and even trip count; the row stride off the 128-byte line, and an allocated stride on
# it), and split-K.
_CLEAN_P3 = {
    "prepacked-3072x3072x16384": _p3(3072, 3072, 16384, variant="prepacked"),
    "prepacked-16384x12288x3072": _p3(16384, 12288, 3072, variant="prepacked"),
    "prepacked-16384x3072x12288": _p3(16384, 3072, 12288, variant="prepacked"),
    "raw": _p3(3072, 3072, 16384, variant="raw"),
    "taccw": _p3(3072, 3072, 16384, variant="taccw"),
    "coop": _p3(3072, 3072, 16384, variant="coop"),
    "out_fp16": _p3(3072, 3072, 16384, variant="prepacked", out_fp16=True),
    "beta_is_one": _p3(3072, 3072, 16384, variant="prepacked", beta_is_one=True),
    "bias": _p3(3072, 3072, 16384, variant="prepacked", has_bias=True),
    "half_n_tail": _p3(4096, 3136, 3072, variant="prepacked"),
    "odd_trip_count": _p3(3072, 3072, 2816, variant="prepacked"),
    "two_trips": _p3(3072, 3072, 512, variant="prepacked"),
    "padded_k_odd_trips": _p3(3072, 3072, 3200, variant="raw"),
    "padded_k_row_stride": _p3(3072, 3072, 3200, variant="raw", row_bytes=1664),
    "padded_k_even_trips_fp16": _p3(3072, 3072, 2944, variant="raw", out_fp16=True),
    "split_k": _p3(3072, 3072, 16384, variant="prepacked", ksplit=4),
}

_cache = {}


def _isa(tmp_path_factory, build, elgk="D"):
    """The kernel's final ISA (the scale preshuffle kernels that share its file are cut away)."""
    key = (build.script, build.args, build.kernel, elgk)
    if key not in _cache:
        out = tmp_path_factory.mktemp("isa")
        env = dict(os.environ)
        env.update(
            COMPILE_ONLY="1",
            FLYDSL_COMPILE_COMPILE_ONLY="1",
            ARCH="gfx950",
            FLYDSL_COMPILE_ARCH="gfx950",
            FLYDSL_GPU_ARCH="gfx950",
            FLYDSL_DUMP_IR="1",
            FLYDSL_DUMP_DIR=str(out),
            FLYDSL_RUNTIME_ENABLE_CACHE="0",
            PYTHONPATH=os.pathsep.join(p for p in (_REPO_ROOT, os.environ.get("PYTHONPATH")) if p),
        )
        subprocess.run(
            [sys.executable, "-c", build.script, str(elgk), *build.args],
            env=env,
            check=True,
            cwd=out,
        )
        found = sorted(
            p for d, _, fs in os.walk(out) for f in fs if f == "22_final_isa.s" for p in [os.path.join(d, f)]
        )
        assert len(found) == 1, found
        with open(found[0]) as f:
            _cache[key] = _kernel_lines(f.read(), build.kernel)
    return _cache[key]


def _kernel_lines(isa, kernel):
    """The kernel's instructions (comments stripped), from its label (which may carry a numeric suffix) to its last
    ``s_endpgm``."""
    lines = [ln.split(";")[0].strip() for ln in isa.splitlines()]
    begin = next(i for i, ln in enumerate(lines) if re.fullmatch(re.escape(kernel) + r"(_\d+)?:", ln))
    stop = next(i for i in range(begin, len(lines)) if lines[i].startswith(".Lfunc_end"))
    end = max(i for i in range(begin, stop) if lines[i] == "s_endpgm")
    return [ln for ln in lines[begin + 1 : end + 1] if ln]


def _walks(lines):
    """Program order, once per K loop: the loop body (a numeric label up to its back branch, holding an
    ``s_barrier``) walked a second time. The wgrad kernels have more than one such loop."""
    walks = []
    for i, ln in enumerate(lines):
        m = re.match(r"s_c?branch\w* (\d+)b$", ln)
        if m:
            begin = max(k for k in range(i) if lines[k] == m.group(1) + ":")
            if "s_barrier" in lines[begin:i]:
                walks.append(lines[: i + 1] + lines[begin + 1 :])
    assert walks, "no K loop with a barrier"
    return walks


def _is_lds_refill(ln):
    return ln.startswith(("buffer_load", "global_load")) and re.search(r"\blds\b", ln) is not None


def _lgkm_wait(inflight, ln):
    """``inflight`` (every LDS operation not yet retired, oldest first) after ``ln``: ``lgkmcnt(k)`` retires all
    but the ``k`` youngest, as LDS returns in issue order."""
    m = re.match(r"s_waitcnt\b.*\blgkmcnt\((\d+)\)", ln)
    return inflight[len(inflight) - min(len(inflight), int(m.group(1))) :] if m else inflight


def _late_reads(lines):
    """The barriers passed with LDS reads in flight that are followed, before the next barrier, by an LDS refill.

    Returns (reads in flight, the line before the barrier) for each."""
    late = []
    for walk in _walks(lines):
        inflight, bars = [], []  # inflight: one entry per LDS operation, True for a read
        for ln in walk:
            inflight = _lgkm_wait(inflight, ln)
            if ln.startswith("ds_"):
                inflight.append(ln.startswith("ds_read"))
            if ln == "s_barrier":
                bars.append([sum(inflight), False, ln])
            elif _is_lds_refill(ln) and bars:
                bars[-1][1] = True
        late += [(n, why) for n, refill, why in bars if refill and n > 0]
    return late


_REG = re.compile(r"\b([av])\[(\d+):(\d+)\]|\b([av])(\d+)\b")


def _regs(text):
    out = set()
    for m in _REG.finditer(text):
        if m.group(1):
            out |= {(m.group(1), k) for k in range(int(m.group(2)), int(m.group(3)) + 1)}
        else:
            out.add((m.group(4), int(m.group(5))))
    return out


def _unwaited_register_reads(lines):
    """The instructions that read a ``ds_read`` destination while that read may still be in flight.

    Vector ALU / MFMA sources and stored registers count as reads."""
    bad = []
    for walk in _walks(lines):
        inflight = []  # (destination registers of a read, the line), oldest first, for every LDS operation
        for ln in walk:
            inflight = _lgkm_wait(inflight, ln)
            mn, _, rest = ln.partition(" ")
            if mn.startswith("v_") or mn.startswith(("ds_write", "buffer_store", "global_store")):
                srcs = _regs(rest.partition(",")[2] if mn.startswith("v_") else rest)
                hit = [p for p in inflight if p[0] & srcs]
                bad += [(p[1], ln) for p in hit]
                inflight = [(set(), p[1]) if p in hit else p for p in inflight]  # reported once
            if mn.startswith("ds_"):
                inflight.append((_regs(rest.partition(",")[0]) if mn.startswith("ds_read") else set(), ln))
    return bad


@pytest.fixture(scope="module")
def isa_of(tmp_path_factory):
    return lambda build, elgk="D": _isa(tmp_path_factory, build, elgk)


@pytest.mark.parametrize("name", list(_CLEAN))
def test_no_late_read_at_a_refill_barrier(isa_of, name):
    isa = isa_of(_CLEAN[name])
    assert _late_reads(isa) == []
    assert _unwaited_register_reads(isa) == []


def test_old_phase_barrier_depth_is_caught(isa_of):
    """With ``elgk = 9`` the phase barrier leaves the last nine reads in flight: the rules must report it."""
    isa = isa_of(_DENSE["prepacked-3072x3072x16384"], 9)
    late = _late_reads(isa)
    assert [n for n, _ in late] == [9, 9, 9, 9], late
    assert _unwaited_register_reads(isa)


@pytest.mark.parametrize("name", list(_OTHER))
def test_old_phase_barrier_depth_is_caught_in_the_grouped_and_glu_kernels(isa_of, name):
    """The same mutation on every other family: each call site's constant at 9 is caught, nothing at the shipped 0."""
    isa = isa_of(_OTHER[name], 9)
    late = _late_reads(isa)
    assert late and {n for n, _ in late} == {9}, late
    assert _unwaited_register_reads(isa)


def test_coop_prologue_barrier_is_needed(isa_of):
    """The coop prologue's last barrier puts every wave's scale / operand reads before the loop's first refill.
    Without it the loop's first refill follows a barrier that waits for no LDS read (32 reads in flight)."""
    isa = list(isa_of(_DENSE["coop"]))
    assert _late_reads(isa) == []
    i = isa.index("1:")
    assert isa[i - 1] == "s_barrier" and isa[i - 2] == "s_waitcnt lgkmcnt(0)", isa[i - 3 : i]
    del isa[i - 1]
    late = _late_reads(isa)
    assert [n for n, _ in late] == [32], late


def test_grouped_call_sites_pass_the_drain_constant():
    """The grouped NT and wgrad launches take their phase-barrier depth from ``_GMXFP4_ELGK``; the GLU and dense
    GLU entries are built above with the constants they read, so their call sites are covered by those builds."""
    import primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp4_kernel as GK

    assert GK._GMXFP4_ELGK == 0
    for fn in (GK.grouped_gemm_mxfp4_flydsl_kernel, GK.grouped_gemm_mxfp4_variable_k_flydsl_kernel):
        assert "_GMXFP4_ELGK" in fn.__code__.co_names, fn.__name__


# ── The P3 dense GEMM ────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(_CLEAN_P3))
def test_p3_no_late_read_at_a_refill_barrier(isa_of, name):
    isa = isa_of(_CLEAN_P3[name])
    assert _late_reads(isa) == []
    assert _unwaited_register_reads(isa) == []


def test_p3_old_phase_barrier_depth_is_caught(isa_of):
    """With ``elgk = 9`` the phase barrier leaves the last nine reads in flight: the rules must report it."""
    isa = isa_of(_CLEAN_P3["prepacked-3072x3072x16384"], 9)
    late = _late_reads(isa)
    assert [n for n, _ in late] == [9, 9, 9, 9], late
    assert _unwaited_register_reads(isa)


def test_p3_coop_prologue_barrier_is_needed(isa_of):
    """The coop prologue's last barrier puts every wave's scale / operand reads before the loop's first refill.
    Without it the loop's first refill follows a barrier that waits for no LDS read (32 reads in flight)."""
    isa = list(isa_of(_CLEAN_P3["coop"]))
    assert _late_reads(isa) == []
    i = isa.index("1:")
    assert isa[i - 1] == "s_barrier" and isa[i - 2] == "s_waitcnt lgkmcnt(0)", isa[i - 3 : i]
    del isa[i - 1]
    late = _late_reads(isa)
    assert [n for n, _ in late] == [32], late


# The vmcnt side of the P3 phase barrier. The next phase ds_reads the block this phase's LDS-DMA staged, from chunks
# other waves issued, so the barrier has to wait for those loads as well. ``vmcnt`` counts one wave's loads and they
# retire in issue order, so ``vmcnt(n)`` leaves exactly the ``n`` youngest in flight; the regex rules above cannot see
# this, since they do not tell the LDS buffers apart. Each phase issues 18 loads: 2 scale loads, 8 A g2s, 4 + 4 B g2s
# (BL, BR).
#
# * The full-tile body defers its B drain, as the stock kernel does (``_MXFP4_DEFER_B_DRAIN``): the phase barrier waits
#   ``vmcnt(8)`` (every A g2s has landed, the 8 B g2s stay in flight), and the next phase reads B last, behind its own
#   ``vmcnt(18)`` + ``s_barrier`` (all 18 of its loads are younger than the previous phase's B g2s). The loop exit
#   drains the last phase's B g2s once, with a barrier.
# * The other bodies keep the full drain (``vmcnt(0)`` at the phase barrier): the coop twin, the half-width N tail body
#   and the parity-split ring of an odd row pitch (the two padded-K builds with a 64 (mod 128) byte pitch).
#
# This pins the counts and the loads they are taken over. It does not place the ``vmcnt(18)`` wait against the
# ``ds_read``s (that takes the LDS addresses): it is the ``_bwait`` of ``emit_inplace`` that puts it before the first B
# refill.
_P3_FULL_DRAIN = ("coop", "padded_k_odd_trips", "padded_k_even_trips_fp16")


def _k_loop(lines, label):
    """The K loop with the given label: its lines (label to back branch), the two lines after it, and the last vm
    wait before it (the phase barrier of the peeled first phase)."""
    begin = lines.index(f"{label}:")
    end = next(
        i
        for i in range(begin, len(lines))
        if lines[i].startswith("s_cbranch") and lines[i].endswith(f" {label}b")
    )
    head = next(ln for ln in reversed(lines[:begin]) if re.match(r"s_waitcnt\b.*\bvmcnt", ln))
    return lines[begin:end], lines[end + 1 : end + 3], head


def _phases(loop):
    """The loop body's phases, each from the previous phase barrier to its own: the ``buffer_load`` lines and the vm
    waits ``(vmcnt, ends the phase)``, in order. A phase barrier is the wait that carries ``lgkmcnt``."""
    out, cur = [], []
    for i, ln in enumerate(loop):
        m = re.match(r"s_waitcnt vmcnt\((\d+)\)", ln)
        if ln.startswith("buffer_load"):
            cur.append(ln)
        elif m:
            assert loop[i + 1] == "s_barrier", f"{ln} is not followed by s_barrier"
            cur.append((int(m.group(1)), "lgkmcnt" in ln))
            if "lgkmcnt" in ln:
                out.append(cur)
                cur = []
    assert not cur, cur
    return out


def _resource(load):
    return re.search(r"s\[\d+:\d+\]", load).group(0)


def _vm_violations(lines, kinds):
    """What is wrong with the vm waits of the K loops in ``kinds`` ({label: "deferred" | "full"})."""
    bad = []
    for label, kind in kinds.items():
        loop, after, head = _k_loop(lines, label)
        phases = _phases(loop)
        if len(phases) != 2:
            bad.append(f"loop {label}: {len(phases)} phases")
        # The wait before the loop is the peeled first phase's barrier, or the prologue's full drain.
        want = (0,) if kind == "full" else (0, 8)
        if int(re.search(r"vmcnt\((\d+)\)", head).group(1)) not in want:
            bad.append(f"loop {label}: first phase barrier {head}")
        for ph in phases:
            loads = [x for x in ph if isinstance(x, str)]
            waits = [x for x in ph if not isinstance(x, str)]
            if kind == "full":
                if waits != [(0, True)]:
                    bad.append(f"loop {label}: waits {waits}")
                continue
            # The first wait counts the loads the phase issued before it, so it retires every older load (the previous
            # phase's B g2s); the phase barrier leaves the 8 youngest in flight.
            issued = [x for x in ph[: ph.index(waits[0])] if isinstance(x, str)] if waits else []
            if len(loads) != 18 or waits != [(len(issued), False), (8, True)]:
                bad.append(f"loop {label}: {len(loads)} loads, waits {waits} after {len(issued)} loads")
            # The loads the phase barrier leaves in flight are one buffer resource's B g2s, not the A g2s before them.
            elif len({_resource(x) for x in loads[-8:]}) != 1 or _resource(loads[-8]) == _resource(loads[-9]):
                bad.append(f"loop {label}: the 8 youngest loads are not the B g2s")
        if kind == "deferred" and not (after[0].startswith("s_waitcnt vmcnt(0)") and after[1] == "s_barrier"):
            bad.append(f"loop {label}: exit {after}")
    return bad


def _p3_loops(name):
    """The K loops of a build and how each drains: label 1 is the full-tile body, label 2 the half-width tail body."""
    kinds = {"1": "full" if name in _P3_FULL_DRAIN else "deferred"}
    if name == "half_n_tail":
        kinds["2"] = "full"
    return kinds


@pytest.mark.parametrize("name", list(_CLEAN_P3))
def test_p3_phase_barrier_waits_for_the_g2s_the_next_phase_reads(isa_of, name):
    assert _vm_violations(isa_of(_CLEAN_P3[name]), _p3_loops(name)) == []


def test_p3_phase_barrier_vmcnt_is_pinned(isa_of):
    """Mutations of the built ISA, each of which must be reported: the old depth ``vmcnt(10)`` (it leaves A g2s #7 and
    #8 in flight past the barrier, and the next phase ds_reads them before any vm wait), a missing ``vmcnt(18)`` +
    ``s_barrier`` before the first B refill (the next phase reads B behind no wait), and a missing exit drain."""
    name = "prepacked-3072x3072x16384"
    isa, kinds = isa_of(_CLEAN_P3[name]), _p3_loops(name)
    assert _vm_violations(isa, kinds) == []
    depth10 = [ln.replace("vmcnt(8) lgkmcnt", "vmcnt(10) lgkmcnt") for ln in isa]
    assert depth10 != isa and _vm_violations(depth10, kinds)
    i = isa.index("s_waitcnt vmcnt(18)")
    assert isa[i + 1] == "s_barrier"
    assert _vm_violations(isa[:i] + isa[i + 2 :], kinds)
    j = isa.index("s_cbranch_scc1 1b")
    assert isa[j + 1].startswith("s_waitcnt vmcnt(0)") and isa[j + 2] == "s_barrier"
    assert _vm_violations(isa[: j + 1] + isa[j + 3 :], kinds)


@pytest.mark.parametrize("K", [3072, 16384])
def test_p3_tuner_builds_only_the_drained_depth(monkeypatch, K):
    """The timed tuner builds a launch per candidate and falls back to a static config. Every one of them has the
    phase barrier at depth ``_MXFP4_DENSE_ELGK``: the deeper whole-loop pipe it once raced for K >= 8192 left
    fifteen reads in flight. No GPU: the builds are recorded and refused."""
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_p3 as P

    built = []

    def refuse(K, gm, xcd, gn, wlv, elgk, **kw):
        built.append((wlv, elgk))
        raise RuntimeError("no build here")

    monkeypatch.setattr(P, "_get_mxfp4_fused_launch", refuse)
    monkeypatch.setattr(P, "_mxfp4_mn_specialise", lambda M, N: None)
    monkeypatch.setattr(P, "_MXFP4_CFG_CACHE", {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    depth = (10, P._MXFP4_DENSE_ELGK)
    for capturing in (False, True):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda c=capturing: c)
        cfg = P._autotune_mxfp4_config(3072, 3072, K, (), False)
        assert cfg[3:5] == depth, cfg
        P._MXFP4_CFG_CACHE.clear()
    assert built and set(built) == {depth}, built
