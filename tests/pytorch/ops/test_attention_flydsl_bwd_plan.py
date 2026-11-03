###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host-side (no GPU) checks of the gfx950 FlyDSL attention backward's dispatch decisions."""

import math

import pytest
import torch

FB = pytest.importorskip("primus_turbo.flydsl.attention.flash_attn_bwd_stock")


@pytest.mark.parametrize(
    "B, S, Hq, Hkv, D, want",
    [
        (32, 512, 24, 24, 128, 1),  # Flux: 1536 band work-groups = 6 passes -> no split, no slot fold
        (8, 1024, 32, 32, 128, 1),  # 1024 work-groups = 4 passes
        (4, 1024, 32, 32, 128, 2),  # 512: too short to balance on its own
        (1, 4096, 8, 8, 128, 2),
        (2, 1024, 16, 2, 128, 8),  # GQA group 8 keeps its own widening rule
        (32, 512, 24, 24, 64, 2),  # D64: occupancy-2 body, rule unchanged
    ],
)
def test_causal_a16_qsplit(B, S, Hq, Hkv, D, want):
    assert FB._a16_qsplit(Hq, Hkv, D, B, S) == want


def test_prescale_lse_is_minus_lse_over_scale():
    """The score GEMM's C-init with raw Q is -lse/sm (it used to be -lse*log2e against a Q
    prescaled by sm*log2e); the fallback path (no LDS-tiled transpose) is checked on the host."""
    sm = 1.0 / math.sqrt(128)
    lse = torch.randn(2, 4, 48, dtype=torch.float32)  # contiguous [B, Hq, Sq]: the plain-mul path
    out = FB._prescale_lse(lse, None, sm)
    torch.testing.assert_close(out, -lse / sm)
    assert out.is_contiguous()


def test_prescale_lse_without_sm_scale_is_the_prescaled_q_form():
    """Callers that feed a bf16-prescaled Q (every causal one) get -log2e * lse, as before."""
    lse = torch.randn(2, 4, 48, dtype=torch.float32)
    torch.testing.assert_close(FB._prescale_lse(lse, None), -lse * FB._LOG2E)


def test_prescale_lse_bias():
    """Under ds_sm the C-init carries ln(sm)/sm on top of -lse/sm (see ds_sm)."""
    sm = 1.0 / math.sqrt(128)
    lse = torch.randn(2, 4, 48, dtype=torch.float32)
    bias = math.log(sm) / sm
    torch.testing.assert_close(FB._prescale_lse(lse, None, sm, bias), -lse / sm + bias)


@pytest.mark.parametrize("causal", [True, False])
def test_ds_sm_c_init_gives_sm_p(causal):
    """The body's P is exp2(sm*log2e * (S + C)) on the raw score S = q.k; with C = (ln(sm) - lse)/sm
    that is sm * softmax(sm*S), so dS = P (dP - D) carries sm and dQ = dS.K needs no scale."""
    D, S = 128, 64
    sm = 1.0 / math.sqrt(D)
    g = torch.Generator().manual_seed(0)
    q, k = (torch.randn(S, D, generator=g, dtype=torch.float64) for _ in range(2))
    s = q @ k.T
    if causal:
        s = s.masked_fill(~torch.ones(S, S, dtype=torch.bool).tril(), -float("inf"))
    lse = torch.logsumexp(sm * s, -1, keepdim=True)
    c_init = FB._prescale_lse(lse.squeeze(-1), None, sm, math.log(sm) / sm).unsqueeze(-1)
    p = torch.exp2(sm * FB._LOG2E * (s + c_init))
    torch.testing.assert_close(p, sm * torch.softmax(sm * s, -1))


def _a16_walk(S, kv_tile, split, q_split, block_q, block_kv, causal, rot_r):
    """The dkdv body's q walk for one work-group (square SBHD a16, no window): the masked
    diagonal walk, then the descending unmasked walk with c51c7725's rotation."""
    step = q_split * block_q
    kv_start = kv_tile * block_kv
    first = kv_start if causal else 0
    if FB._qsp_absolute(128, block_kv, q_split, block_q):
        ph = (first // block_q) % q_split
        q0 = first + ((split + q_split - ph) % q_split) * block_q
    else:
        q0 = first + split * block_q
    kv_end = min(kv_start + block_kv, S)
    out = []
    if causal:
        unmask = q0 + ((max(kv_end - q0, 0) + step - 1) // step) * step
        out += [(q, True) for q in range(q0, kv_end, step)]
    else:
        unmask = q0
    trips = (max(S - unmask, 0) + step - 1) // step
    nb = max(trips, 1)
    top = unmask + (nb - 1) * step
    rot = (kv_tile % rot_r) % nb

    def desc(t):
        x = t + rot
        return top - (x - nb if x >= nb else x) * step

    for t in range(nb + 1):  # the last trip prefetches trip nb
        assert desc(t) == top - ((t + kv_tile % rot_r) % nb) * step  # == the old 64-bit modulo
    return out + [(desc((q - unmask) // step), False) for q in range(unmask, S, step)]


@pytest.mark.parametrize(
    "B, S, Hq, Hkv, causal, q_split, lpt",
    [
        (32, 512, 24, 24, True, None, True),  # Flux default: q_split 1, heaviest band first
        (32, 512, 24, 24, True, 1, False),
        (32, 512, 24, 24, True, 2, True),  # q_split 2: no LPT at q_split 2
        (32, 512, 24, 24, False, None, True),
        (2, 1024, 8, 8, True, None, True),
        (1, 4096, 8, 8, True, None, True),
        (2, 1024, 16, 2, True, None, True),  # GQA 8: q_split 8, plain decode
        (8, 1024, 32, 32, True, None, True),
        (2, 1024, 8, 8, False, None, True),
    ],
)
def test_a16_plan_covers_every_causal_pair_once(B, S, Hq, Hkv, causal, q_split, lpt):
    """Earlier dQ failures were not coverage, and this keeps it that way: the work-group
    decode (XCD-major; kv tile slowest under band_lpt) plus each work-group's q walk visits every
    (batch, kv head, kv tile, q block) the mask keeps exactly once, masked exactly on the diagonal."""
    D = 128
    block_kv, block_q, xcd = FB._A16_BLOCK_KV, FB._a16_block_q(D), FB._NUM_XCD
    if q_split is None:
        q_split = FB._a16_qsplit(Hq, Hkv, D, B, S) if causal else FB._A16_NC_Q_SPLIT
    band_lpt = q_split == 1 and lpt and Hkv % xcd == 0  # _dense_plan's gate
    n_kv = (S + block_kv - 1) // block_kv
    grid = B * n_kv * Hkv * q_split
    seen = {}
    for bid in range(grid):
        if Hkv % xcd == 0:
            x, slot = bid % xcd, bid // xcd
            split, slot = (slot % q_split, slot // q_split) if q_split > 1 else (0, slot)
            if band_lpt:
                n_u = grid // (xcd * q_split) // n_kv
                kv_tile, u = slot // n_u, slot % n_u
            else:
                kv_tile, u = slot % n_kv, slot // n_kv
            bkv = u * xcd + x
            kvh, b = bkv % Hkv, bkv // Hkv
        else:
            kvh, rest = bid % Hkv, bid // Hkv
            split, rest = (rest % q_split, rest // q_split) if q_split > 1 else (0, rest)
            kv_tile, b = rest % n_kv, rest // n_kv
        assert b < B
        for q, masked in _a16_walk(S, kv_tile, split, q_split, block_q, block_kv, causal, 2):
            assert q % block_q == 0 and 0 <= q < S
            assert masked == (causal and q < (kv_tile + 1) * block_kv)
            key = (b, kvh, kv_tile, q // block_q)
            seen[key] = seen.get(key, 0) + 1
    want = {
        (b, h, t, qb)
        for b in range(B)
        for h in range(Hkv)
        for t in range(n_kv)
        for qb in range(S // block_q)
        if not causal or (qb + 1) * block_q > t * block_kv
    }
    assert set(seen) == want, f"missing {len(want - set(seen))}, outside the mask {len(set(seen) - want)}"
    assert all(n == 1 for n in seen.values()), "a (kv tile, q block) pair is visited twice"
