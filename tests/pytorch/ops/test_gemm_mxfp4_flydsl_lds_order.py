###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""LDS read / refill order of the MXFP4 FlyDSL GEMMs' K loops. Compile only, no GPU.

Covered: the dense GEMM (``_MXFP4_DENSE_ELGK``) and the grouped kernels (``_GMXFP4_ELGK``): NT in bf16 and fp16, and
variable-K wgrad in both.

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
coop build with the prologue's last barrier deleted.
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("flydsl")

# One compile-only build of the dense GEMM. argv: elgk ("D": the shipped _MXFP4_DENSE_ELGK) M N K block_n variant.
_BUILD_DENSE = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel as G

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

# One compile-only build of a grouped kernel, 8 groups. argv: elgk, kind, flags. "D" builds with ``_GMXFP4_ELGK``, which
# the public functions pass; a number patches it, to build with an old phase-barrier depth. kind: nt (grouped NT
# forward / dgrad) or wgrad (variable-K). flags: fp16 (output dtype), beta (wgrad accumulates), kreal (a K 128 short
# of the padded K).
_BUILD_OTHER = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel as G
    import primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp4_kernel as GK

    class _Stream:
        cuda_stream = 0

    G._mxfp4_ncu = lambda: 256  # MI355X; no GPU here
    if sys.argv[1] != "D":
        GK._GMXFP4_ELGK = int(sys.argv[1])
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
    else:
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

# The grouped kernels, as the grouped ops build them (see _BUILD_OTHER). The wgrad
# builds cover both output dtypes and the accumulating (beta = 1) epilogue.
_OTHER = {
    "grouped_nt-bf16": _Build(_BUILD_OTHER, ("nt", "bf16"), "kernel_grouped_mxfp4_nt"),
    "grouped_nt-fp16": _Build(_BUILD_OTHER, ("nt", "fp16"), "kernel_grouped_mxfp4_nt"),
    "grouped_nt-bf16-kreal": _Build(_BUILD_OTHER, ("nt", "bf16,kreal"), "kernel_grouped_mxfp4_nt"),
    "grouped_wgrad-bf16": _Build(_BUILD_OTHER, ("wgrad", "bf16"), "kernel_grouped_mxfp4_wgrad"),
    "grouped_wgrad-fp16": _Build(_BUILD_OTHER, ("wgrad", "fp16"), "kernel_grouped_mxfp4_wgrad"),
    "grouped_wgrad-fp16-beta": _Build(_BUILD_OTHER, ("wgrad", "fp16,beta"), "kernel_grouped_mxfp4_wgrad"),
}

_CLEAN = {**_DENSE, **_OTHER}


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
            os.path.join(d, f) for d, _, fs in os.walk(out) for f in fs if f.endswith("_final_isa.s")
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
def test_old_phase_barrier_depth_is_caught_in_the_grouped_kernels(isa_of, name):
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
    """The grouped NT and wgrad launches take their phase-barrier depth from ``_GMXFP4_ELGK``."""
    import primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp4_kernel as GK

    assert GK._GMXFP4_ELGK == 0
    for fn in (GK.grouped_gemm_mxfp4_flydsl_kernel, GK.grouped_gemm_mxfp4_variable_k_flydsl_kernel):
        assert "_GMXFP4_ELGK" in fn.__code__.co_names, fn.__name__
