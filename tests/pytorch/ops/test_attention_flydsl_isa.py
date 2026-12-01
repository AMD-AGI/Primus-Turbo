###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The built ISA of the non-causal gfx950 FlyDSL attention (compile only, no GPU): the backward bodies (the Flux
band's and the long bands' double-buffered one) and the forward at the Flux shape, contiguous and fused-QKV strided,
keep their register file -- no VGPR / SGPR spills, no scratch (the forward: a bounded drain-tail spill, see
below), within the 512-register (VGPRs + AGPRs) and 160 KiB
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

    kind, layout, qdo_db, D = sys.argv[1], sys.argv[2], sys.argv[3] == "1", int(sys.argv[4])
    emit_lse = sys.argv[5] == "1"
    B, S, H = 32, 512, 24
    n = S * B * H * D
    qkv = layout == "qkv"
    st = (B * 3 * H * D, 3 * H * D, D)
    m = 3 * n if qkv else n
    bf = lambda k=n: torch.empty(k, dtype=torch.bfloat16)
    f32 = lambda k: torch.empty(k, dtype=torch.float32)
    if kind == "fwd":
        mod = build_flash_attn_dualwave_swp_module(
            num_heads=H, head_dim=D, causal=False, dtype_str="bf16", num_kv_heads=H, emit_lse=emit_lse, sbhd=True,
            waves_per_eu=2, dualwave_swp_enable_stagger=False, block_m=64 if D == 64 else 128, in_strides=(st, st, st) if qkv else None,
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


def _isa(tmp_path, kind, layout, qdo_db=False, head_dim=128, emit_lse=True):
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
        [sys.executable, "-c", _BUILD, kind, layout, str(int(qdo_db)), str(head_dim), str(int(emit_lse))],
        env=env,
        check=True,
        cwd=tmp_path,
    )
    found = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs if f == "22_final_isa.s"]
    assert len(found) == 1, found
    return open(found[0]).read()


def _meta(isa, key):
    m = re.search(rf"^\s+\.{key}:\s+(\d+)", isa, re.M)
    assert m, key
    return int(m.group(1))


def _loop_bodies(isa):
    """The text of every loop in the kernel: from a label to a later branch back to it."""
    lines = isa.splitlines()
    label_at = {m.group(1): i for i, l in enumerate(lines) if (m := re.match(r"^(\.LBB\w+):", l))}
    bodies = []
    for i, l in enumerate(lines):
        m = re.match(r"^\s+s_cbranch\w*\s+(\.LBB\w+)", l)
        if m and label_at.get(m.group(1), i + 1) <= i:
            bodies.append("\n".join(lines[label_at[m.group(1)] : i + 1]))
    return bodies


# The forward keeps an fp32 row sum of the unrounded P next to the MFMA one (the LSE the backward reads, see
# LSE_FP32_SUM), which pushes the D128 forward's drain tail (the unrolled last tiles, run once per work-group) past
# the 256-register budget: spilled VGPRs / bytes of scratch there, none in the main loop (checked below from the
# loop bodies). Pinned to what is measured at the Flux shape (D64 does not spill), so one more spilled register
# fails the test and the bound is revisited rather than drifting; the backward bodies stay at 0.
_FWD_SPILL_BOUND = {
    (128, "contiguous"): (14, 52),
    (128, "qkv"): (16, 56),
    (64, "contiguous"): (0, 0),
    (64, "qkv"): (0, 0),
}


@pytest.mark.parametrize("layout", ["contiguous", "qkv"])
@pytest.mark.parametrize(
    "kind,head_dim",
    [("fwd", 128), ("fwd", 64), ("fwd_nolse", 128), ("fwd_nolse", 64), ("bwd", 128), ("bwd_long", 128)],
)
def test_noncausal_isa_budget(tmp_path, kind, head_dim, layout):
    """bwd_long: the double-buffered body long bands take (flash_attn_bwd._QDO_DB_MIN_S), built at the same shape.
    fwd_nolse: the forward that records no LSE (no fp32 row sum): the old budget, no spill at all."""
    isa = _isa(
        tmp_path,
        kind.split("_")[0],
        layout,
        qdo_db=kind == "bwd_long",
        head_dim=head_dim,
        emit_lse=kind != "fwd_nolse",
    )
    fwd = kind.startswith("fwd")
    max_spill, max_scratch = _FWD_SPILL_BOUND[(head_dim, layout)] if kind == "fwd" else (0, 0)
    assert _meta(isa, "vgpr_spill_count") <= max_spill
    assert _meta(isa, "sgpr_spill_count") == 0
    assert _meta(isa, "private_segment_fixed_size") <= max_scratch, "scratch"
    assert _meta(isa, "vgpr_count") <= 512  # the unified file (VGPRs + AGPRs)
    assert _meta(isa, "group_segment_fixed_size") <= 160 * 1024
    if not fwd:
        assert "scratch_" not in isa
    else:
        loops = _loop_bodies(isa)
        assert loops, "no loop found in the forward's ISA (the parser needs an update)"
        assert not any("scratch_" in b for b in loops), "scratch in the forward's main loop"
    if not fwd:
        # dK / dV leave through LDS as whole rows: 16 B per lane, 32 store instructions per wave
        assert len(re.findall(r"^\s+buffer_store_dwordx4\b", isa, re.M)) == 32
        assert not re.search(r"^\s+buffer_store_dwordx2\b", isa, re.M)


@pytest.mark.parametrize(
    "kw,want",
    [
        (dict(head_dim=128, causal=False, emit_lse=True, raw_q_scores=True), True),
        (dict(head_dim=64, causal=False, emit_lse=True, raw_q_scores=True), True),
        # a forward that records no LSE keeps the plain MFMA row sum (an inference call pays nothing for the fix)
        (dict(head_dim=128, causal=False, emit_lse=False, raw_q_scores=True), False),
        (dict(head_dim=128, causal=True, emit_lse=True), False),
        # the 16x16 score / P*V layouts (D192 MLA) do not carry the 32x32 halves the sum is formed from
        (
            dict(head_dim=192, head_dim_v=128, causal=False, emit_lse=True, qk_mfma16=None, pv_mfma16=None),
            False,
        ),
    ],
)
def test_lse_fp32_sum_trait(kw, want):
    from primus_turbo.flydsl.utils.attn_helper_stock import _make_dualwave_swp_traits

    traits = _make_dualwave_swp_traits(
        24,
        24,
        kw.pop("head_dim"),
        waves_per_eu=2,
        dualwave_swp_enable_stagger=False,
        block_m=128,
        sbhd=True,
        **kw,
    )
    assert traits.LSE_FP32_SUM is want
