###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP4 whole-K-loop asm must retire its own LDS reads before it hands registers back (AIMA-354).

The loop's last phase still prefetches the next k-block's operands, and its phase barrier waits only down to
``lgkmcnt(elgk)``. The backend cannot see LDS traffic an opaque asm block started, so it treats those
destination VGPRs as free at the block's end; whatever it computes into them next is overwritten when a late
read lands. A kernel that quantizes in its epilogue once wrote a wrong tile this way whenever a
memory-bound kernel ran next to it.

``test_wholeloop_asm_exit_drained`` compiles the kernels and checks the ISA: no LDS read may be in flight when
any K-loop asm block ends.
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest
import torch


def _gfx950():
    try:
        return torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False


_SCRIPT = textwrap.dedent(
    """
    import torch
    from primus_turbo.pytorch.ops import gemm_fp4

    torch.manual_seed(0)
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(512, 4096, **bf16).requires_grad_()  # 16 k-blocks keep the full loop + peel structure
    w = torch.randn(512, 4096, **bf16).requires_grad_()  # M, N two tiles
    out = gemm_fp4(x, w, trans_b=True)
    out.backward(torch.randn_like(out))  # forward, dgrad and wgrad
    torch.cuda.synchronize()
    """
)

# Per counter: every op of that kind, and the ones among them that write registers (LDS-DMA `... lds` loads
# write LDS, not registers, and stay in flight on purpose: the caller drains them before reusing the pools).
_COUNTERS = {
    "lgkmcnt": (re.compile(r"^(ds_\w+|s_load\w*|s_buffer_load\w*)\b"),
                re.compile(r"^(ds_read\w*|ds_load\w*|s_load\w*|s_buffer_load\w*)\b")),
    "vmcnt": (re.compile(r"^(buffer_\w+|global_\w+|flat_\w+)\b"),
              re.compile(r"^(buffer_load\w*|global_load\w*|flat_load\w*)\b(?!.*\blds\b)")),
}  # fmt: skip


def _register_loads_in_flight_at_exit(body, counter):
    """Register-writing loads an asm block can leave outstanding on its fall-through exit.

    A ``s_waitcnt <counter>(N)`` leaves the N most recently issued ops of that counter outstanding (they retire
    in order); every op issued after the block's last such wait is outstanding too.
    """
    any_op, reg_load = _COUNTERS[counter]
    ins = [ln.split(";")[0].strip() for ln in body]
    ins = [s for s in ins if s and not s.endswith(":")]
    last = None
    for i, s in enumerate(ins):
        m = re.match(rf"s_waitcnt\b.*\b{counter}\((\d+)\)", s)
        if m:
            last = (i, int(m.group(1)))
    ops = [i for i, s in enumerate(ins) if any_op.match(s)]
    if last is not None:
        i, n = last
        ops = ([x for x in ops if x < i][-n:] if n else []) + [x for x in ops if x > i]
    return sum(1 for x in ops if reg_load.match(ins[x]))


@pytest.mark.skipif(not _gfx950(), reason="MXFP4 FlyDSL GEMMs need gfx950")
def test_wholeloop_asm_exit_drained(tmp_path):
    """No K-loop asm block of the dense MXFP4 kernels ends with a register-writing load in flight."""
    env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=str(tmp_path), FLYDSL_RUNTIME_ENABLE_CACHE="0",
               PRIMUS_TURBO_GEMM_BACKEND="flydsl")  # fmt: skip
    r = subprocess.run([sys.executable, "-c", _SCRIPT], env=env, capture_output=True,
                       text=True, timeout=1800)  # fmt: skip
    assert r.returncode == 0, r.stderr[-4000:]
    isa = sorted(tmp_path.rglob("*final_isa.s"))
    assert isa, f"no ISA dumped under {tmp_path}"
    blocks = 0
    for f in isa:
        lines = f.read_text().splitlines()
        i = 0
        while i < len(lines):
            if ";;#ASMSTART" in lines[i]:
                j = next(k for k in range(i + 1, len(lines)) if ";;#ASMEND" in lines[k])
                body = lines[i + 1 : j]
                if any("v_mfma_scale_f32_16x16x128_f8f6f4" in ln for ln in body):  # an MXFP4 K-loop
                    blocks += 1
                    for counter, what in (("lgkmcnt", "LDS reads"), ("vmcnt", "register loads")):
                        left = _register_loads_in_flight_at_exit(body, counter)
                        assert left == 0, (
                            f"{f}: K-loop asm at line {i + 1} exits with {left} {what} in flight"
                        )
                i = j
            i += 1
    assert blocks, "no MXFP4 K-loop asm block found in the dumped ISA"
