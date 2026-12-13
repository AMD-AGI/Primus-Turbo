###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL GPT-OSS attention (gfx1250_oss): 64-bit address arithmetic in the hand-generated ISA.

k_oss_bwd_dq walks an item's kv tiles from the diagonal down (a negative tile stride). Its INIT built ring tile 1's
TDM address as s_add_co_u32 lo / s_ashr_i32 (the offset's sign) / s_add_co_ci_u32 hi: the s_ashr_i32 overwrote the
carry (SCC = result != 0), so tile 1 was read 4 GiB too high whenever a wave's tile-0 K / V address had its low word
below 32 KiB, and that item's dQ (one q block, every head) came out NaN / inf / huge or silently wrong.

- test_generated_scc_producers (CPU): in every generated region of the gfx1250_oss kernels, each SCC reader's last
  SCC writer is one meant to produce it (carry readers: an add / sub with carry-out; selects / branches: a compare
  or a logical op); a negative control checks that the scan flags the old sequence.
- test_dq_4gib_boundary (gfx1250): K or V placed so that some item's tile 0 sits 0x3000 above a 4 GiB boundary give
  dQ / dK / dV bit-identical to the same inputs far from any boundary. Every wrong read of the old code stays inside
  the test's own pool (8 GiB + 64 MiB, NaN-filled), so a regression shows as NaN, not as a page fault.
"""

import os
import re
import subprocess
import sys

import pytest
import torch

# SALU that do not write SCC; every other s_ instruction is taken to write it
_NO_SCC = re.compile(
    r"^s_(mov|cmov|cselect|mul_i32|mul_hi|movk|bitset[01]|getpc|setpc|swappc|load|store|buffer|wait|barrier|branch|"
    r"cbranch|nop|set_vgpr_msb|prefetch|endpgm|sleep|sendmsg|setprio|add_nc_u64|sub_nc_u64|delay_alu|setreg|getreg|"
    r"dcache|icache|trap|clause|fmac|fmaak|fmamk|cvt|pack|sext)"
)
_CARRY_IN = re.compile(r"^s_(add_co_ci_u32|sub_co_ci_u32|addc_u32|subb_u32)$")
_CARRY_OUT = re.compile(r"^s_(add_co_u32|sub_co_u32|add_co_ci_u32|sub_co_ci_u32|add_u32|sub_u32|addc_u32|subb_u32)$")
_COND_IN = re.compile(r"^s_(cselect_b(32|64)|cbranch_scc[01]|cmov_b(32|64))$")
_COND_OUT = re.compile(r"^s_(cmp_|cmpk_|bitcmp[01]_|and_b|or_b|andn2_b|orn2_b|and_not1_b|or_not1_b)")


def scc_violations(lines):
    """[(line, instruction, the last SCC writer before it in its basic block or None)] for every SCC reader whose
    last writer is not one that is meant to produce what it reads."""
    bad, last = [], None
    for i, raw in enumerate(lines):
        t = raw.strip()
        if not t or t.startswith(("//", ";", ".", "#")):
            continue
        if t.endswith(":"):
            last = None  # SCC is not followed across labels: a reader needs its producer in its own block
            continue
        op = t.split()[0]
        if not op.startswith("s_"):
            continue
        if _CARRY_IN.match(op) and (last is None or not _CARRY_OUT.match(last[0])):
            bad.append((i, t, last))
        if _COND_IN.match(op) and (last is None or not _COND_OUT.match(last[0])):
            bad.append((i, t, last))
        if not _NO_SCC.match(op):
            last = (op, t)
    return bad


def _regions():
    from primus_turbo.flydsl.attention.gfx1250_oss import bwd_dkdv_sched, bwd_dq_sched, fwd_sched

    out = {}
    for mod in (bwd_dq_sched, bwd_dkdv_sched):
        for name, lines in mod.all_regions().items():
            out[f"{mod.__name__.rsplit('.', 1)[1]}.{name}"] = lines
    for name in fwd_sched.OPERANDS:
        out[f"fwd_sched.{name}"] = [x for l in fwd_sched.region_asm(name)[0].split("\n") for x in l.split(";")]
    return out


def test_scc_scan_flags_clobbered_carry():
    old = [
        "s_mul_i32 s103, s104, s46",
        "s_add_co_u32 s74, s24, s103",
        "s_ashr_i32 s103, s103, 31",
        "s_add_co_ci_u32 s75, s25, s103",
    ]
    new = [
        "s_mul_i32 s103, s104, s46",
        "s_add_co_u32 s74, s24, s103",
        "s_add_co_ci_u32 s75, s25, 0",
        "s_ashr_i32 s103, s103, 31",
        "s_add_co_i32 s75, s75, s103",
    ]
    assert [v[1] for v in scc_violations(old)] == [old[3]]
    assert scc_violations(new) == []
    assert scc_violations(["s_cmp_gt_i32 s0, 1", "s_add_co_i32 s1, s1, 1", "s_cselect_b32 s2, 1, 0"])


def test_generated_scc_producers():
    regions = _regions()
    assert any(k.startswith("bwd_dq_sched") for k in regions) and len(regions) >= 3
    readers = 0
    for name, lines in regions.items():
        bad = scc_violations(lines)
        assert not bad, f"{name}: SCC readers without their producer: {bad[:4]}"
        readers += sum(1 for l in lines if _CARRY_IN.match(l.strip().split(" ")[0] if l.strip() else ""))
    assert readers > 0  # the scan saw the 64-bit adds


def _is_gfx1250():
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1250")


_RUN = r"""
import torch
from primus_turbo.flydsl.attention.gfx1250_oss.bwd import flash_attn_oss_bwd
from primus_turbo.flydsl.attention.gfx1250_oss.fwd import flash_attn_oss_fwd
torch.manual_seed(0)
B, S, H, HK, D = 1, 1024, 64, 8, 64  # 3 q blocks (the last one partial), each with >= 2 kv tiles
assert S % 128 == 0, "the kernels need seqlen % 128 == 0"
ROWS, G4, dev = 384, 1 << 32, "cuda"
KVB = B * S * HK * D * 2
q = torch.randn(B, S, H, D, device=dev).bfloat16()
k0 = torch.randn(B, S, HK, D, device=dev).bfloat16()
v0 = torch.randn(B, S, HK, D, device=dev).bfloat16()
do = (torch.randn(B, S, H, D, device=dev) * 1e-3).bfloat16()
sink = torch.randn(H, device=dev)
sc = D ** -0.5
o, lse = flash_attn_oss_fwd(q, k0, v0, sink, sc, H)
POOL = (8 << 30) + (64 << 20)  # a 4 GiB boundary B4 with 16 MiB below it and 4 GiB + 16 MiB above it
pool = torch.empty(POOL, dtype=torch.uint8, device=dev)
pool.view(torch.int16).fill_(0x7FC0)  # NaN: what a read 4 GiB off the tensor would see
P0 = pool.data_ptr()
B4 = (P0 + (16 << 20) + G4 - 1) // G4 * G4
def at(addr):
    off = addr - P0
    assert off % 256 == 0 and off >= 0 and off + G4 + KVB + (1 << 16) <= POOL
    return pool[off:off + KVB].view(torch.bfloat16).view(B, S, HK, D)
def run(kp, vp):
    kk, vv = at(kp), at(vp)
    kk.copy_(k0); vv.copy_(v0)
    r = flash_attn_oss_bwd(do, q, kk, vv, o, lse, sink, sc, H)[:3]
    torch.cuda.synchronize()
    return [x.clone() for x in r]
ref = run(B4 + (8 << 20), B4 + (4 << 20))  # far from a boundary
n = 0
for t in "KV":
    for qb in range(-(-S // ROWS)):
        last = (min((qb + 1) * ROWS, S) - 1) // 32
        for w in (0, 3):
            a = B4 + 0x3000 - (8 * w + 32 * last) * HK * 2 * D  # wave w's tile 0 (kv head 0) 0x3000 above B4
            kp, vp = (a, B4 + (8 << 20)) if t == "K" else (B4 - (12 << 20), a)
            got = run(kp, vp)
            for name, x, y in zip(("dq", "dk", "dv"), got, ref):
                assert torch.equal(x.view(torch.int16), y.view(torch.int16)), (t, qb, w, name, int((x != y).sum()))
            n += 1
print("RESULT ok", n)
"""


@pytest.mark.skipif(not _is_gfx1250(), reason="needs a gfx1250 (MI455X) card")
def test_dq_4gib_boundary():
    free, _ = torch.cuda.mem_get_info()
    if free < (12 << 30):
        pytest.skip("needs ~9 GiB of free device memory (the boundary pool)")
    r = subprocess.run([sys.executable, "-c", _RUN], env=dict(os.environ), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    assert "RESULT ok 12" in r.stdout, r.stdout[-2000:]
