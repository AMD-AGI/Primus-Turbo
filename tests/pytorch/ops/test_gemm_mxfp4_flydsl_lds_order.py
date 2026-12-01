###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""LDS read / refill order of the dense MXFP4 FlyDSL GEMM's K loop (``_MXFP4_DENSE_ELGK``). Compile only, no GPU.

The K loop refills an LDS buffer with LDS-DMA (``buffer_load ... lds``) while other waves may still be reading it
with ``ds_read``. Only a barrier orders a wave's read before another wave's refill, and a barrier does not wait for
a read that is still in flight: that needs ``s_waitcnt lgkmcnt`` before it. Two rules are pinned on the built ISA:

* ``_late_reads``: no ``s_barrier`` that is followed by an LDS refill (before the next ``s_barrier``) is passed with
  LDS reads still in flight.
* ``_unwaited_register_reads``: no instruction reads the destination registers of a ``ds_read`` before an
  ``s_waitcnt lgkmcnt`` has retired that read (LDS returns data in issue order, so ``lgkmcnt(k)`` retires all but
  the ``k`` youngest reads).

Both are sufficient conditions for this kernel's structure, checked on one wave's instruction stream in program
order (the K loop body walked twice). They do not model a barrier-count difference between waves (the dense kernel
has no wave-dependent branch), and they are not a general checker: a read that is a whole barrier too late is not
seen.

Mutation tests show the rules fire: a build with the old phase-barrier depth (``elgk = 9``), and the coop build
with the prologue's last barrier deleted.
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("flydsl")

# One compile-only build of the dense GEMM. argv: M N K block_n elgk ("D": the shipped _MXFP4_DENSE_ELGK) variant.
_BUILD = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G

    class _Stream:
        cuda_stream = 0

    G._mxfp4_ncu = lambda: 256  # MI355X; no GPU here
    M, N, K, bn = map(int, sys.argv[1:5])
    elgk = G._MXFP4_DENSE_ELGK if sys.argv[5] == "D" else int(sys.argv[5])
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

# (M, N, K, block_n, variant): the dense GEMM at the Flux backward shapes and its builds. "prepacked" is the
# default build, "raw" repacks the scales in the kernel, "taccw" / "coop" are the epilogue twins, block_n = 192 is
# the narrow tile, N = 3136 has a half-width tail tile.
_CLEAN = {
    "prepacked-3072x3072x16384": (3072, 3072, 16384, 256, "prepacked"),
    "prepacked-16384x12288x3072": (16384, 12288, 3072, 256, "prepacked"),
    "prepacked-16384x3072x12288": (16384, 3072, 12288, 256, "prepacked"),
    "raw": (3072, 3072, 16384, 256, "raw"),
    "taccw": (3072, 3072, 16384, 256, "taccw"),
    "coop": (3072, 3072, 16384, 256, "coop"),
    "block_n192": (3072, 3072, 16384, 192, "prepacked"),
    "half_n_tail": (4096, 3136, 3072, 256, "prepacked"),
}

_cache = {}


def _isa(tmp_path_factory, shape, elgk="D"):
    """The dense GEMM kernel's final ISA (the scale preshuffle kernel of the raw builds is cut away)."""
    key = (shape, elgk)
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
        )
        subprocess.run(
            [sys.executable, "-c", _BUILD, *map(str, shape[:4]), str(elgk), shape[4]],
            env=env,
            check=True,
            cwd=out,
        )
        found = sorted(
            p for d, _, fs in os.walk(out) for f in fs if f == "22_final_isa.s" for p in [os.path.join(d, f)]
        )
        assert len(found) == 1, found
        with open(found[0]) as f:
            _cache[key] = _kernel_lines(f.read())
    return _cache[key]


def _kernel_lines(isa):
    """The GEMM kernel's instructions (comments stripped), from its label to its ``s_endpgm``."""
    lines = [ln.split(";")[0].strip() for ln in isa.splitlines()]
    begin = lines.index("kernel_gemm_4w:")
    end = next(i for i in range(begin, len(lines)) if lines[i] == "s_endpgm")
    return [ln for ln in lines[begin + 1 : end + 1] if ln]


def _walk(lines):
    """Program order, with the K loop body (label ``1:`` to its back branch) walked a second time."""
    begin = lines.index("1:")
    end = next(
        i for i in range(begin, len(lines)) if lines[i].startswith("s_cbranch") and lines[i].endswith(" 1b")
    )
    return lines[: end + 1] + lines[begin + 1 :]


def _is_lds_refill(ln):
    return ln.startswith(("buffer_load", "global_load")) and re.search(r"\blds\b", ln) is not None


def _late_reads(lines):
    """The barriers passed with LDS reads in flight that are followed, before the next barrier, by an LDS refill.

    Returns (reads in flight, the line before the barrier) for each."""
    inflight, bars = 0, []
    for ln in _walk(lines):
        if ln.startswith("ds_read"):
            inflight += 1
        m = re.match(r"s_waitcnt\b.*\blgkmcnt\((\d+)\)", ln)
        if m:
            inflight = min(inflight, int(m.group(1)))
        if ln == "s_barrier":
            bars.append([inflight, False, ln])
        elif _is_lds_refill(ln) and bars:
            bars[-1][1] = True
    return [(n, why) for n, refill, why in bars if refill and n > 0]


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
    pending, bad = [], []  # pending: (destination registers, the ds_read line), oldest first
    for ln in _walk(lines):
        m = re.match(r"s_waitcnt\b.*\blgkmcnt\((\d+)\)", ln)
        if m:
            pending = pending[len(pending) - min(len(pending), int(m.group(1))) :]
        mn, _, rest = ln.partition(" ")
        if mn.startswith("v_") or mn.startswith(("ds_write", "buffer_store", "global_store")):
            srcs = _regs(rest.partition(",")[2] if mn.startswith("v_") else rest)
            hit = [p for p in pending if p[0] & srcs]
            bad += [(p[1], ln) for p in hit]
            pending = [p for p in pending if p not in hit]
        if mn.startswith("ds_read"):
            pending.append((_regs(rest.partition(",")[0]), ln))
    return bad


@pytest.fixture(scope="module")
def isa_of(tmp_path_factory):
    return lambda shape, elgk="D": _isa(tmp_path_factory, shape, elgk)


@pytest.mark.parametrize("name", list(_CLEAN))
def test_no_late_read_at_a_refill_barrier(isa_of, name):
    isa = isa_of(_CLEAN[name])
    assert _late_reads(isa) == []
    assert _unwaited_register_reads(isa) == []


def test_old_phase_barrier_depth_is_caught(isa_of):
    """With ``elgk = 9`` the phase barrier leaves the last nine reads in flight: the rules must report it."""
    isa = isa_of(_CLEAN["prepacked-3072x3072x16384"], 9)
    late = _late_reads(isa)
    assert [n for n, _ in late] == [9, 9, 9, 9], late
    assert _unwaited_register_reads(isa)


def test_coop_prologue_barrier_is_needed(isa_of):
    """The coop prologue's last barrier puts every wave's scale / operand reads before the loop's first refill.
    Without it the loop's first refill follows a barrier that waits for no LDS read (32 reads in flight)."""
    isa = list(isa_of(_CLEAN["coop"]))
    assert _late_reads(isa) == []
    i = isa.index("1:")
    assert isa[i - 1] == "s_barrier" and isa[i - 2] == "s_waitcnt lgkmcnt(0)", isa[i - 3 : i]
    del isa[i - 1]
    late = _late_reads(isa)
    assert [n for n, _ in late] == [32], late
