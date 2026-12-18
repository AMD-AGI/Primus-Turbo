###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""The CWSR-safe TDM issue hook (primus_turbo/gluon/tdm_cwsr.py): the amdgcn text transform per
PRIMUS_TURBO_GEMM_TDM_DUP mode, the settings parser and the hook name (Triton cache key). Host-only, no GPU work."""

import pytest

pytest.importorskip("triton")

import primus_turbo.common.envs as envs  # noqa: E402
from primus_turbo import triton_stage_hooks  # noqa: E402
from primus_turbo.gluon import tdm_cwsr  # noqa: E402

LOAD = "\ttensor_load_to_lds s[8:11], s[12:19]"
STORE = "\ttensor_store_from_lds s[20:23], s[24:31]"
SRC = "\n".join([
    "\t.globl\tk_test",
    "k_test:",
    "\ts_mov_b32 s0, 0",
    LOAD,
    "\ts_add_nc_u64 s[8:9], s[8:9], 64",
    STORE,
    "\ts_wait_tensorcnt 0x1",
    "\ts_wait_tensorcnt 6",
    "\ts_wait_tensorcnt 0x0",
    "\ts_endpgm",
])
NOPS = ["\ts_nop 0xf"] * 4


def _body(src):
    return src.split("\n")[2:]


def _expected(load_seq, store_seq, waits):
    return ["\ts_mov_b32 s0, 0", *load_seq, "\ts_add_nc_u64 s[8:9], s[8:9], 64", *store_seq,
            *[f"\ts_wait_tensorcnt {w}" for w in waits], "\ts_endpgm"]


DOUBLED = ("0x2", "0xa", "0x0")  # min(2 n, max(cap 10, n)): 1 -> 2, 6 -> 10 (capped), 0 stays
SAME = ("0x1", "6", "0x0")


@pytest.mark.parametrize(
    "vnop, dup, gap, load_seq, store_seq, waits",
    [
        # DUPNOP (the dup default): TDM, 4 x s_nop 0xf, TDM, v_nop
        (True, "all", 4, [LOAD, *NOPS, LOAD, "\tv_nop"], [STORE, *NOPS, STORE, "\tv_nop"], DOUBLED),
        # the original DUP: copies back to back
        (True, "all", 0, [LOAD, LOAD, "\tv_nop"], [STORE, STORE, "\tv_nop"], DOUBLED),
        # loads only: the store keeps one copy
        (True, "loads", 4, [LOAD, *NOPS, LOAD, "\tv_nop"], [STORE, "\tv_nop"], DOUBLED),
        (True, "loads", 0, [LOAD, LOAD, "\tv_nop"], [STORE, "\tv_nop"], DOUBLED),
        # VNOP only: waits unchanged
        (True, "", 4, [LOAD, "\tv_nop"], [STORE, "\tv_nop"], SAME),
        # DUPNOP without the v_nop
        (False, "all", 4, [LOAD, *NOPS, LOAD], [STORE, *NOPS, STORE], DOUBLED),
    ],
)
def test_transform(vnop, dup, gap, load_seq, store_seq, waits):
    got = _body(tdm_cwsr.transform(SRC, vnop, dup, 10, gap))
    assert got == _expected(load_seq, store_seq, waits)


def test_transform_default_gap_is_dupnop():
    assert tdm_cwsr.transform(SRC, True, "all", 10) == tdm_cwsr.transform(SRC, True, "all", 10, 4)


def test_transform_no_tdm_unchanged():
    src = "\t.globl\tk\nk:\n\ts_wait_tensorcnt 0x1\n\ts_endpgm"
    assert tdm_cwsr.transform(src, True, "all", 10, 4) == src


@pytest.mark.parametrize(
    "value, want",
    [
        ("0", ("", 0)), ("", ("", 0)), ("off", ("", 0)),
        ("1", ("all", 4)), ("all", ("all", 4)), ("nop", ("all", 4)), ("dupnop", ("all", 4)),
        ("loads", ("loads", 4)), ("nop_loads", ("loads", 4)),
        ("b2b", ("all", 0)), ("b2b_loads", ("loads", 0)),
    ],
)
def test_settings(monkeypatch, value, want):
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_TDM_DUP", value)
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_TDM_VNOP", "1")
    monkeypatch.delenv("PRIMUS_TURBO_GEMM_TDM_WAITCAP", raising=False)
    envs.reset_cache()
    assert tdm_cwsr.settings() == (True, want[0], want[1], 10)


@pytest.mark.parametrize("value", ["2", "yes", "dupw", "load"])
def test_settings_rejects_unknown(monkeypatch, value):
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_TDM_DUP", value)
    envs.reset_cache()
    with pytest.raises(ValueError, match="PRIMUS_TURBO_GEMM_TDM_DUP"):
        tdm_cwsr.settings()


def test_hook_names():
    n = tdm_cwsr.hook_name
    dupnop, dup, vnop_only = n(True, "all", 10, 4), n(True, "all", 10, 0), n(True, "", 10, 4)
    assert dupnop == "cwsr_tdm_v2_n1_dall_g4_c10"
    assert dup == "cwsr_tdm_v2_n1_dall_g0_c10"
    assert vnop_only == "cwsr_tdm_v2_n1_d0_g0_c10" == n(True, "", 10, 0)
    # every setting that changes the code has its own name (Triton cache key); v1 names (no gap) are never reused
    combos = [(v, d, c, g) for v in (False, True) for d in ("all", "loads") for c in (8, 10) for g in (0, 4)]
    combos += [(True, "", c, 0) for c in (8, 10)]  # no dup: the gap is irrelevant
    names = {n(*x) for x in combos}
    assert len(names) == len(combos) and all(x.startswith("cwsr_tdm_v2_") for x in names)
    # applied before the numbug / sign-scheme ISA taps, which must see the final text
    assert dupnop < "fp8_attn_negasm" < "numbug_asm_tap"


@pytest.mark.parametrize("value, gap", [("1", 4), ("b2b", 0)])
def test_install_registers_named_hook(monkeypatch, value, gap):
    name = f"cwsr_tdm_v2_n1_dall_g{gap}_c10"
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_TDM_DUP", value)
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_TDM_VNOP", "1")
    monkeypatch.delenv("PRIMUS_TURBO_GEMM_TDM_WAITCAP", raising=False)
    envs.reset_cache()
    had = name in triton_stage_hooks._AMDGCN
    try:
        tdm_cwsr.install()
        assert name in triton_stage_hooks._AMDGCN
        assert "asm:" + name in triton_stage_hooks._key()[0]
        assert triton_stage_hooks._AMDGCN[name](SRC) == tdm_cwsr.transform(SRC, True, "all", 10, gap)
    finally:
        if not had:
            triton_stage_hooks._AMDGCN.pop(name, None)
