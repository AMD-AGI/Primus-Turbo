###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Compile-only ISA budget of the MXFP6 GEMMs whose hot loop is one generated inline-asm block (no GPU needed).

Each kernel is built for gfx950 with FlyDSL's compile-only switches (as the MXFP4 deferred-drain ISA tests do) and its
final ISA is read: no scratch memory and no spills, registers and LDS within the stated budget, the share of the
instructions that sit in the asm block above a floor (the block is the kernel: a falling share means the compiler
started emitting what the generator used to), the instruction count of the asm block exactly, and the static
instruction count of the whole kernel within a band of the recorded one. The no-spill, register and LDS checks do not
depend on the FlyDSL version, and neither does the asm block: it is the generator's own text, which the compiler emits
as it is, so a changed generator shows as a changed count and the pin is exact. The kernel's total includes the shell
FlyDSL compiles; the version of the CI image is not known and ``setup.py`` admits ``>=0.3.4.1,!=0.4.*,<0.6``, so the
total is a band (``_COUNT_BAND``): it catches a kernel that grows or shrinks by more than that, not a one-instruction
drift of the shell. The recorded counts were measured on FlyDSL 0.3.4.1 and 0.5.0 (identical on both, the two cat
variants included). A change that moves a count deliberately updates the table below with its commit message saying why
(the counts are those of the computed wait states: the asm block carries only the padding ``asm_block.fill_hazards``
computes). The test needs FlyDSL and the ROCm LLVM only: it compiles, it never launches, so it runs on any runner (the
gfx950 GEMM tests skip on a gfx942 runner, this one does not).

Variants: the aiter-layout / kblk entry (``gemm_mxfp6_hybrid_kernel``: with and without a bias, short and deep K), the
tilescale generic kernels (``ts_gemm_hybrid_kernel``: K-loop classes 0, 4 and 8, each with and without a bias) and the
two-segment (cat) kernel at Flux.1's single block (a gate table of 32 rows, preloaded, and of 64, one gate row loaded
per store unit).
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("flydsl")

# the band of the recorded static instruction count of the kernel (the asm block is pinned exactly): wide enough for
# a FlyDSL release between 0.3.4.1 and 0.5.x to shift a few instructions of the shell, narrow enough for a changed
# generator to show
_COUNT_BAND = 0.05

# name -> (builder arguments, instructions in the kernel, instructions in its asm block) on FlyDSL 0.3.4.1 / 0.5.0
# (the same on both, the cat variants included).
_ENTRY = "entry"
_TS = "ts"
_CAT = "cat"
_VARIANTS = {
    "aiter": ((_ENTRY, "aiter", False, 4096, 4096, 3072), 3856, 3777),
    "aiter_bias": ((_ENTRY, "aiter", True, 4096, 4096, 3072), 4030, 3945),
    "aiter_deep_k": ((_ENTRY, "aiter", False, 3072, 3072, 16384), 3335, 3249),
    "kblk": ((_ENTRY, "kblk", False, 4096, 4096, 3072), 3853, 3729),
    "tilescale_kc0": ((_TS, 0, False), 3153, 2947),
    "tilescale_kc0_bias": ((_TS, 0, True), 3327, 3116),
    "tilescale_kc4": ((_TS, 4, False), 3152, 2946),
    "tilescale_kc4_bias": ((_TS, 4, True), 3326, 3115),
    "tilescale_kc8": ((_TS, 8, False), 3153, 2947),
    "tilescale_kc8_bias": ((_TS, 8, True), 3327, 3116),
    # the two-segment kernel of the cat dispatcher's FLYDSL_HYBRID entry: (M, N, K, K2, gate rows); a table of at most
    # 32 rows is preloaded, a larger one loads a gate row per store unit
    "cat_flux_g32": ((_CAT, 16384, 3072, 3072, 12288, 32), 9253, 9064),
    "cat_flux_g64": ((_CAT, 16384, 3072, 3072, 12288, 64), 9325, 9136),
}

# one compile-only build in a fresh process, final ISA dumped to the directory given
_BUILD = textwrap.dedent(
    """
    import json, os, sys
    import flydsl.compiler as flyc

    class _Stream:
        cuda_stream = 0

    kind, *a = json.loads(sys.argv[1])
    base = 1 << 40
    if kind == "entry":
        layout, bias, M, N, K = a
        from primus_turbo.flydsl.gemm import gemm_mxfp6_hybrid_kernel as M6
        gm, gn, xcd = M6._tile_order(M, N, K)
        launch = M6._build_mxfp6_hybrid_kernel(
            K=K, mn=(M, N), group_m=gm, num_xcds=xcd, group_n=gn, bias=bias, layout=layout
        )
        args = (base,) * 7 + (M, N) + ((base,) if bias else ()) + (_Stream(),)
    elif kind == "cat":
        M, N, k, k2, batch = a
        from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_kernel as K
        launch = K._cat_launch(M, N, k, k2, batch)
        # A0 A1 B0 B1 C A_scale B_scale c_m c_n A2 B20 B21 SA2 SB2 X G Bias H ldg stream
        args = (base,) * 7 + (M, N) + (base,) * 9 + (N, 0)
    else:
        kcls, bias = a
        from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_kernel as K
        from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_asm import generic_kmin
        M = N = 512
        k = generic_kmin(kcls, bias=bias)
        launch = K._generic_launch(kcls, bias)
        args = (base, base + M * k // 2, base, base + N * k // 2, base, base, base, M, N, k)
        args += ((base,) if bias else ()) + ((M // 256) * (N // 256), 0)
    flyc.compile(launch, *args)
    """
)


def _compile(tmp_path, builder):
    import json

    tmp_path.mkdir()
    env = dict(os.environ)
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_COMPILE_COMPILE_ONLY="1",
        ARCH="gfx950",
        FLYDSL_COMPILE_ARCH="gfx950",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_DUMP_IR="1",
        FLYDSL_DUMP_DIR=str(tmp_path),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    subprocess.run(
        [sys.executable, "-c", _BUILD, json.dumps(list(builder))], env=env, check=True, cwd=tmp_path
    )
    found = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs if f.endswith("_final_isa.s")]
    assert len(found) == 1, found
    with open(found[0]) as f:
        return f.read()


def _kernel_stats(isa: str):
    """(instructions in the kernel body, instructions inside its asm blocks, metadata dict) of a final ISA."""
    lines = [ln.strip() for ln in isa.splitlines()]
    start = next(
        i for i, ln in enumerate(lines) if re.match(r"^[\w.$]+:$", ln) and not ln.startswith((".", "%"))
    )
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("s_endpgm"))
    inasm, total, asm = False, 0, 0
    for ln in lines[start : end + 1]:
        if ln.startswith(";;#ASMSTART"):
            inasm = True
            continue
        if ln.startswith(";;#ASMEND"):
            inasm = False
            continue
        code = re.split(r"\s*(;|//)", ln)[0].strip()
        if not code or code.endswith(":") or code.startswith("."):
            continue
        total += 1
        asm += inasm
    meta = {
        k: int(v)
        for k, v in re.findall(
            r"^\s*(?:- )?\.(vgpr_count|agpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|group_segment_fixed_size|private_segment_fixed_size):\s+(\d+)",
            isa,
            re.M,
        )
    }
    return total, asm, meta


def _after_block(isa: str):
    """The instructions of the kernel after its last asm block (labels, directives and comments dropped)."""
    lines = [ln.strip() for ln in isa.splitlines()]
    end = max(i for i, ln in enumerate(lines) if ln.startswith(";;#ASMEND"))
    out = []
    for ln in lines[end + 1 :]:
        code = re.split(r"\s*(;|//)", ln)[0].strip()
        if not code or code.endswith(":") or code.startswith("."):
            continue
        out.append(code)
        if code.startswith("s_endpgm"):
            break
    return out


@pytest.mark.parametrize("name", list(_VARIANTS))
def test_isa_budget(tmp_path, name):
    builder, want_total, want_asm = _VARIANTS[name]
    isa = _compile(tmp_path / name, builder)
    total, asm, meta = _kernel_stats(isa)
    # no scratch, no spills: a spill in a hand-scheduled block means a register budget was blown
    assert meta["private_segment_fixed_size"] == 0, meta
    assert meta["vgpr_spill_count"] == 0 and meta["sgpr_spill_count"] == 0, meta
    # registers and LDS: the 256-thread, one-workgroup-per-CU budget of these kernels (512 VGPRs shared with AGPRs, 144 KiB)
    # (the two-segment kernel's epilogue holds the gate rows and the packed-fma temporaries on top of the accumulators:
    # it uses the whole 512-register file, no spill, so its cap is the hardware's)
    vgpr_cap = 512 if builder[0] == _CAT else 480
    assert meta["agpr_count"] <= 256 and meta["vgpr_count"] <= vgpr_cap, meta
    assert meta["group_segment_fixed_size"] == 147456, meta
    # nothing runs after the block: the block writes M0 (LLVM reserves it and refuses it as a clobber), which is safe
    # only while no code of the compiler's follows it. A FlyDSL that starts emitting an epilogue after the block (a
    # store, an LDS-DMA, anything reading M0) fails here, not on a GPU
    assert _after_block(isa) == ["s_endpgm"], _after_block(isa)
    # the asm block is the kernel: its share of the instructions stays within 1 % of the recorded one (a falling share
    # means the compiler started emitting what the generator used to), a floor per variant, as the shares differ
    assert asm / total >= want_asm / want_total - 0.01, (asm, total, want_asm / want_total)
    # static instruction count of the kernel within the band of the recorded one; the asm block is exact
    assert abs(total - want_total) <= _COUNT_BAND * want_total, (total, want_total)
    assert asm == want_asm, (asm, want_asm)  # the generator's own output: exact, whatever the FlyDSL version
