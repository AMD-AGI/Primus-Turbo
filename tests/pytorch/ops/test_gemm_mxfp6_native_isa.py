###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Final ISA of the native FlyDSL MXFP6 GEMM, compile only (gfx950, no GPU needed).

The kernel is meant to be what LLVM makes of plain FlyDSL, so the checks are bounds on its
structure, not exact instruction counts (those move with the compiler):

* no inline asm, no scratch (no spills, no private segment), no AGPR, no ``v_accvgpr_*``;
* no ``ds_read2`` (a merged C1 read would split the 6-VGPR FP6 operands), no ``s_setprio``;
* VGPRs within the 256 of two waves per SIMD;
* one ``s_barrier`` per K128 step: the loop body holds ``nstage`` steps and ``nstage`` barriers
  and 32 MFMAs per step, and the unrolled steps add one each;
* the code size does not depend on K (K 3072 and K 12288 have the same loop and the same
  unrolled tail).
"""

import os
import re
import subprocess
import sys

import pytest

pytest.importorskip("flydsl")

_SCRIPT = r"""
import sys
import flydsl.compiler as flyc
import torch
import primus_turbo.flydsl.gemm.gemm_mxfp6_native_kernel as N6

M, N, K, bias, nstage = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1", int(sys.argv[5])


class _Stream:
    cuda_stream = 0


launch = N6._get_launch(-(-K // 128), 4, 8, 0, N % 256 == 0, nstage=nstage, has_bias=bias)
nbA, nsA = N6.mxfp6_c0c1_pack_sizes(M, K)
nbB, nsB = N6.mxfp6_c0c1_pack_sizes(N, K)
u8 = lambda *s: torch.zeros(*s, dtype=torch.uint8)  # noqa: E731
flyc.compile(
    launch,
    u8(nbA // N6._UNIT, N6._UNIT).view(torch.int8),
    u8(nbB // N6._UNIT, N6._UNIT).view(torch.int8),
    torch.zeros(M, N, dtype=torch.bfloat16),
    u8(nsA // 1024, 1024),
    u8(nsB // 1024, 1024),
    torch.zeros(1, N, dtype=torch.bfloat16) if bias else u8(nsB // 1024, 1024),
    M,
    N,
    -(-M // 256) * -(-N // 256),
    _Stream(),
)
"""

_MFMA_PER_STEP = 32  # 4 quadrants of 4 x 2 fragments


def _compile(tmp_path, M, N, K, bias, nstage):
    env = dict(
        os.environ,
        COMPILE_ONLY="1",
        FLYDSL_COMPILE_COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_DUMP_IR="1",
        FLYDSL_DUMP_DIR=str(tmp_path),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(M), str(N), str(K), str(int(bias)), str(nstage)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    isa = sorted(tmp_path.rglob("*final_isa.s"))
    assert isa, f"no ISA dumped under {tmp_path}"
    return isa[-1].read_text()


def _meta(raw, key):
    m = re.search(rf"\.{key}:\s+(\d+)", raw)
    return int(m.group(1)) if m else 0


def _instructions(raw):
    out = []
    for ln in raw.splitlines():
        ln = ln.split(";")[0].strip()
        if ln and not ln.startswith("."):
            out.append(ln)
        elif ln.endswith(":") and ln.startswith(".L"):
            out.append(ln)
    return out


def _loop(lines):
    """(first, last) line of the one backward branch's loop (label .. branch)."""
    labels = {ln[:-1]: i for i, ln in enumerate(lines) if ln.endswith(":")}
    found = [
        (labels[ln.split()[-1]], i)
        for i, ln in enumerate(lines)
        if ln.startswith("s_cbranch") and ln.split()[-1] in labels and labels[ln.split()[-1]] < i
    ]
    assert len(found) == 1, found
    return found[0]


def _steps(k128, nstage):
    """(steps in the loop body, iterations, unrolled steps) as the kernel builds them."""
    d = nstage - 1
    n = (k128 - d) // nstage
    n = n if n >= 2 else 0
    return (nstage if n else 0), n, k128 - n * nstage


@pytest.mark.parametrize(
    "M,N,K,bias,nstage",
    [
        (4096, 4096, 3072, False, 3),
        (4096, 4096, 3072, True, 3),
        (4096, 4096, 3072, False, 2),
        (4096, 3000, 3072, True, 3),  # masked store (N not a multiple of 256)
        (4096, 4096, 12288, False, 3),
        (4096, 4096, 384, False, 3),  # three steps: too short for the loop, fully unrolled
    ],
    ids=["k3072", "k3072-bias", "k3072-2stage", "k3072-masked-bias", "k12288", "k384"],
)
def test_native_isa_structure(tmp_path, M, N, K, bias, nstage):
    raw = _compile(tmp_path, M, N, K, bias, nstage)
    lines = _instructions(raw)
    # no inline asm, no scratch, no accumulator traffic
    assert "ASMSTART" not in raw
    assert _meta(raw, "agpr_count") == 0
    assert _meta(raw, "vgpr_spill_count") == 0 and _meta(raw, "sgpr_spill_count") == 0
    assert _meta(raw, "private_segment_fixed_size") == 0
    assert not [ln for ln in lines if ln.startswith("scratch_")]
    assert not [ln for ln in lines if ln.startswith("v_accvgpr")]
    # 6-VGPR operands stay whole: no merged C1 reads; no priority games
    assert not [ln for ln in lines if ln.startswith("ds_read2")]
    assert not [ln for ln in lines if ln.startswith("s_setprio")]
    # two waves per SIMD need <= 256 VGPRs per wave
    assert _meta(raw, "vgpr_count") <= 256, _meta(raw, "vgpr_count")
    # one barrier per K128 step
    k128 = -(-K // 128)
    body_steps, n_iter, unrolled = _steps(k128, nstage)
    barriers = [ln for ln in lines if ln.startswith("s_barrier")]
    assert len(barriers) == body_steps + unrolled, (len(barriers), body_steps, unrolled)
    mfma = [ln for ln in lines if ln.startswith("v_mfma")]
    assert len(mfma) == _MFMA_PER_STEP * (body_steps + unrolled)
    if n_iter:
        first, last = _loop(lines)
        body = lines[first : last + 1]
        assert sum(ln.startswith("s_barrier") for ln in body) == nstage
        assert sum(ln.startswith("v_mfma") for ln in body) == _MFMA_PER_STEP * nstage
        assert not [ln for ln in body if ln.startswith(("v_accvgpr", "scratch_", "ds_read2"))]
    else:
        with pytest.raises(AssertionError):
            _loop(lines)


def test_native_code_size_does_not_depend_on_k(tmp_path):
    """K 3072 (24 steps) and K 12288 (96 steps) are both seven / 31 iterations of three steps plus
    three unrolled: the same code, to a few instructions of address arithmetic."""
    sizes = [len(_instructions(_compile(tmp_path / f"k{K}", 4096, 4096, K, False, 3))) for K in (3072, 12288)]
    assert abs(sizes[0] - sizes[1]) <= 0.02 * sizes[0], sizes
