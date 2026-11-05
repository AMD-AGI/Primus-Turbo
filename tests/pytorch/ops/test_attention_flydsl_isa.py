###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The built ISA of the non-causal gfx950 FlyDSL attention (compile only, no GPU): the backward bodies (the Flux
band's and the long bands' double-buffered one) and the forward at the Flux shape, contiguous and fused-QKV strided,
keep their register file -- no VGPR / SGPR spills, no scratch, within the 512-register (VGPRs + AGPRs) and 160 KiB
LDS budgets -- and the backward stores dK / dV as whole rows.

The compiler is free to meet a register budget by spilling or by serialising loads; neither shows up in a
correctness test, so the final ISA is checked directly.
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("flydsl")

_BUILD = textwrap.dedent(
    """
    import os, sys
    import torch
    import primus_turbo.flydsl.attention.flash_attn_bwd_stock as FB
    from primus_turbo.flydsl.attention.flash_attn_fwd_stock import build_flash_attn_dualwave_swp_module

    class _Stream:
        cuda_stream = 0

    kind, layout, qdo_db = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
    B, S, H, D = 32, 512, 24, 128
    n = S * B * H * D
    qkv = layout == "qkv"
    st = (B * 3 * H * D, 3 * H * D, D)
    m = 3 * n if qkv else n
    bf = lambda k=n: torch.empty(k, dtype=torch.bfloat16)
    f32 = lambda k: torch.empty(k, dtype=torch.float32)
    if kind == "fwd":
        mod = build_flash_attn_dualwave_swp_module(
            num_heads=H, head_dim=D, causal=False, dtype_str="bf16", num_kv_heads=H, emit_lse=True, sbhd=True,
            waves_per_eu=2, dualwave_swp_enable_stagger=False, block_m=128, in_strides=(st, st, st) if qkv else None,
        )
        mod.compile(bf(m), bf(m), bf(m), bf(), B, S, B * H * D, B * H * D, debug_counts=f32(B * S * H),
                    seq_len_kv=S, stream=_Stream())
    else:
        ins = (st, st, st, (B * H * D, H * D, D)) if qkv else None
        dkdv, _ = FB._get_bwd(H, H, D, D**-0.5, -1, FB._A16_NC_Q_SPLIT, FB._A16_BLOCK_KV, batch_size=B, sbhd=True,
                              square=True, wsq_ilv=1, wsq_ring=1, wsq_pair=0, band_span=0, a16=True, causal=False,
                              in_strides=ins, qdo_db=qdo_db)
        ph = torch.empty(1, dtype=torch.int32)
        dkdv.compile(bf(m), bf(m), bf(m), bf(), f32(B * H * S), f32(B * H * S), bf(), bf(), ph, ph, bf(), B, S, S, 0,
                     _Stream())
    """
)


def _isa(tmp_path, kind, layout, qdo_db=False):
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
        [sys.executable, "-c", _BUILD, kind, layout, str(int(qdo_db))], env=env, check=True, cwd=tmp_path
    )
    found = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs if f == "22_final_isa.s"]
    assert len(found) == 1, found
    return open(found[0]).read()


def _meta(isa, key):
    m = re.search(rf"^\s+\.{key}:\s+(\d+)", isa, re.M)
    assert m, key
    return int(m.group(1))


@pytest.mark.parametrize("layout", ["contiguous", "qkv"])
@pytest.mark.parametrize("kind", ["fwd", "bwd", "bwd_long"])
def test_noncausal_isa_budget(tmp_path, kind, layout):
    """bwd_long: the double-buffered body long bands take (flash_attn_bwd._QDO_DB_MIN_S), built at the same shape."""
    isa = _isa(tmp_path, kind.split("_")[0], layout, qdo_db=kind == "bwd_long")
    assert _meta(isa, "vgpr_spill_count") == 0
    assert _meta(isa, "sgpr_spill_count") == 0
    assert _meta(isa, "private_segment_fixed_size") == 0, "scratch"
    assert _meta(isa, "vgpr_count") <= 512  # the unified file (VGPRs + AGPRs)
    assert _meta(isa, "group_segment_fixed_size") <= 160 * 1024
    assert "scratch_" not in isa
    if kind != "fwd":
        # dK / dV leave through LDS as whole rows: 16 B per lane, 32 store instructions per wave
        assert len(re.findall(r"^\s+buffer_store_dwordx4\b", isa, re.M)) == 32
        assert not re.search(r"^\s+buffer_store_dwordx2\b", isa, re.M)
