###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Config selection of the gfx1250 MXFP8 routed-expert GEMMs (``pick_grouped_config``), host only: the measured
Kimi K3.1 Pro and MiniMax-M3 configs serve their six expert GEMMs by rows per expert (Kimi at any expert count,
MiniMax up to 3072 rows with at most 32 local experts), and every other call keeps the rule's pick."""

import pytest

from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src import config as grouped_m
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src import config as variable_k

GROUPED_M, VARIABLE_K = 0, 1


def pick_grouped_config(mode, N, K, bf16_out=True, M=0, G=0, beta1=False):
    """The configuration of the Cell that runs the call; variable-K: ``K`` = the token bound, ``M`` = the out rows."""
    if mode == GROUPED_M:
        assert not beta1, "the forward and the dgrad do not accumulate"
        return grouped_m.pick_config(N, K, bf16_out, M, G)
    return variable_k.pick_config(M, N, K, bf16_out, G, beta1)


G = 224  # Kimi K3.1 Pro's local experts: 896 at EP 4
FC1, FC2 = (6144, 3584), (3584, 3072)  # (N_out, K_in)
ROWS = (293, 585, 1170)  # rows per expert at micro-batch 1 / 2 / 4
RULE_ABOVE_1536 = {(3584, 6144), (3584, 3072), (3072, 3584)}  # grouped-M fc1 dgrad, fc2 fwd and dgrad (N, K)
MM_G = 32  # MiniMax-M3's local experts
MM_FC1, MM_FC2 = (6144, 6144), (6144, 3072)  # (N_out, K_in)
MM_ROWS = (512, 1024, 2048)  # rows per expert at micro-batch 1 / 2 / 4
MM_LAST = 3072  # the MiniMax table's last row bound
# the tabled expert linears: id -> (local experts, (N_out, K_in), rows per expert)
TABLED = {
    f"{model}-{proj}-{rows}": (g, n_k, rows)
    for model, g, linears, all_rows in (
        ("kimi", G, {"fc1": FC1, "fc2": FC2}, ROWS),
        ("minimax", MM_G, {"fc1": MM_FC1, "fc2": MM_FC2}, MM_ROWS),
    )
    for proj, n_k in linears.items()
    for rows in all_rows
}


def _served(g, mode, N, K, rows):
    """Whether the table serves a tabled expert GEMM call at ``rows`` routed rows per expert (``g``: its measured
    expert count): MiniMax's up to 3072 rows; Kimi's at any rows, but its grouped-M fc1 dgrad and fc2 fwd / dgrad
    only up to 1536."""
    if g == MM_G:
        return rows <= MM_LAST
    return not (mode == GROUPED_M and rows > 1536 and (N, K) in RULE_ABOVE_1536)


def _calls(n_out, k_in, rows, g=G):
    """The entry points' (mode, N, K, M) of an expert linear's fwd, dgrad and wgrad at ``rows`` routed rows per
    expert, for the least and the most padding the quantizers add: grouped-M m_out = the row copies' rows (32-row
    padding per expert), variable-K T = the column copies' tokens (128-row padding per expert)."""
    calls = []
    for pad_m, pad_t in ((0, 0), (31, 127)):
        m_out, t = g * (rows + pad_m), g * (-(-(rows + pad_t) // 128) * 128)
        calls += [
            (GROUPED_M, n_out, k_in, m_out),
            (GROUPED_M, k_in, n_out, m_out),
            (VARIABLE_K, k_in, t, n_out),
        ]
    return calls


def _rule(mode, N, K, bf16, M):
    return pick_grouped_config(mode, N, K, bf16, M)


@pytest.mark.parametrize("g, proj, rows", TABLED.values(), ids=TABLED)
def test_tabled_linears_take_the_table(g, proj, rows):
    """Each tabled expert GEMM into bf16 without accumulation takes its measured config, the same one for the least
    and the most padding, and not the rule's."""
    calls = _calls(*proj, rows, g)
    for i, (mode, N, K, M) in enumerate(calls[:3]):
        cfg = pick_grouped_config(mode, N, K, True, M, G=g)
        assert (cfg != _rule(mode, N, K, True, M)) == _served(g, mode, N, K, rows)
        mode_p, N_p, K_p, M_p = calls[3 + i]
        assert pick_grouped_config(mode_p, N_p, K_p, True, M_p, G=g) == cfg


@pytest.mark.parametrize("g, proj, rows", TABLED.values(), ids=TABLED)
def test_table_needs_its_conditions(g, proj, rows):
    """The table serves calls written to bf16 without accumulation: an fp32 out or beta = 1 (a wgrad into
    main_grad) takes the rule."""
    for mode, N, K, M in _calls(*proj, rows, g):
        assert pick_grouped_config(mode, N, K, False, M, G=g) == _rule(mode, N, K, False, M)
        for bf16 in (True, False) if mode == VARIABLE_K else ():
            assert pick_grouped_config(mode, N, K, bf16, M, G=g, beta1=True) == _rule(mode, N, K, bf16, M)


@pytest.mark.parametrize("g, proj, rows", TABLED.values(), ids=TABLED)
def test_table_any_expert_count(g, proj, rows):
    """The entry follows the rows per expert: half as many experts (Kimi: 112, 448 at EP 4, or one GPU), one fewer
    or twice as many take the config of the measured count, but MiniMax with more than 32 experts takes the rule's
    pick."""
    at_g = [pick_grouped_config(mode, N, K, True, M, G=g) for mode, N, K, M in _calls(*proj, rows, g)]
    for g2 in (g // 2, g - 1, 2 * g):
        calls = _calls(*proj, rows, g2)
        want = [_rule(*c[:3], True, c[3]) if g == MM_G and g2 > 32 else cfg for cfg, c in zip(at_g, calls)]
        assert [pick_grouped_config(mode, N, K, True, M, G=g2) for mode, N, K, M in calls] == want


@pytest.mark.parametrize("g", [33, 64, 128, 256])
@pytest.mark.parametrize("rows", [256, 512, 1024, 2048])
def test_minimax_up_to_32_experts(g, rows):
    """MiniMax's entries serve at most 32 local experts (their persistent 256 x 384 tiles run with no more): with
    more (e.g. 128 at 256 rows per expert on one GPU) every MiniMax call takes the rule's pick, at row counts the
    table serves at 32 experts."""
    for proj in (MM_FC1, MM_FC2):
        for (m32, n32, k32, M32), (mode, N, K, M) in zip(_calls(*proj, rows, MM_G), _calls(*proj, rows, g)):
            assert pick_grouped_config(m32, n32, k32, True, M32, G=MM_G) != _rule(m32, n32, k32, True, M32)
            assert pick_grouped_config(mode, N, K, True, M, G=g) == _rule(mode, N, K, True, M)


# Other models' expert linears, and MiniMax-M3's above 3072 rows per expert or with 128 local experts (N_out, K_in,
# local experts, rows per expert): the table must not serve them
OTHERS = [
    (4096, 7168, 32, 2048),  # DeepSeek-V3
    (7168, 2048, 32, 2048),
    (6144, 6144, 32, 4096),  # MiniMax-M3, 4096 rows
    (6144, 3072, 32, 4096),
    (6144, 6144, 128, 256),  # MiniMax-M3 on one GPU
    (6144, 3072, 128, 256),
    (4096, 4096, 32, 1536),  # DeepSeek-V4-flash
    (6144, 7168, 48, 1024),  # DeepSeek-V4-pro
    (5760, 2944, 16, 4096),  # gpt-oss-120b
    (6144, 3584, 112, 1170),  # (controls: Kimi's linears, which the table serves)
    (6144, 3584, 224, 1170),
]


@pytest.mark.parametrize("n_out, k_in, g, rows", OTHERS)
def test_other_shapes_keep_the_rule(n_out, k_in, g, rows):
    for mode, N, K, M in _calls(n_out, k_in, rows, g):
        tabled = (n_out, k_in) == FC1 and _served(G, mode, N, K, rows)
        for bf16, beta1 in ((True, False), (True, True), (False, True))[: 3 if mode == VARIABLE_K else 1]:
            cfg = pick_grouped_config(mode, N, K, bf16, M, G=g, beta1=beta1)
            assert (cfg != _rule(mode, N, K, bf16, M)) == (tabled and bf16 and not beta1)


# The tabled expert GEMMs -> (local experts, the rows per expert (variable-K: T // G) after which the next entry serves)
BOUNDS = {
    "kimi-fc1-fwd": ((GROUPED_M, *FC1), G, (384, 768, 1536)),
    "kimi-fc1-dgrad": ((GROUPED_M, FC1[1], FC1[0]), G, (384, 768, 1536)),
    "kimi-fc2-fwd": ((GROUPED_M, *FC2), G, (384, 768, 1536)),
    "kimi-fc2-dgrad": ((GROUPED_M, FC2[1], FC2[0]), G, (384, 768, 1536)),
    "kimi-fc1-wgrad": ((VARIABLE_K, *FC1), G, (512, 768)),  # out [G, 6144, 3584]
    "kimi-fc2-wgrad": ((VARIABLE_K, *FC2), G, (512, 1536)),  # out [G, 3584, 3072]
    "minimax-fc1-fwd-dgrad": ((GROUPED_M, *MM_FC1), MM_G, (768, 1536, MM_LAST)),
    "minimax-fc2-fwd": ((GROUPED_M, *MM_FC2), MM_G, (768, 1536, MM_LAST)),
    "minimax-fc2-dgrad": ((GROUPED_M, MM_FC2[1], MM_FC2[0]), MM_G, (768, 1536, MM_LAST)),
    "minimax-fc1-wgrad": ((VARIABLE_K, *MM_FC1), MM_G, (768, 1536, MM_LAST)),  # out [G, 6144, 6144]
    "minimax-fc2-wgrad": ((VARIABLE_K, *MM_FC2), MM_G, (768, 1536, MM_LAST)),  # out [G, 6144, 3072]
}


@pytest.mark.parametrize("gemm, g, bounds", BOUNDS.values(), ids=BOUNDS)
def test_row_bounds(gemm, g, bounds):
    """The entry changes at the row bounds and nowhere else. Kimi: one 192-row pair of tiles or one 320-row tile per
    expert up to 384 rows, two 320-row tiles up to 768, four in 4 x 4 clusters up to 1536; the wgrad's 3-K-step
    tiles up to 512 tokens per expert, then its peeled first revolution (fc1: up to 768, then 4 slots; fc2: up to
    1536). MiniMax: the 512-row entries up to 768 rows, the 1024-row entries up to 1536, the 2048-row entries up to
    3072, the rule's pick above."""

    def pick(rows):
        mode, a, b = gemm
        if mode == GROUPED_M:
            return pick_grouped_config(mode, a, b, True, g * rows, G=g)
        return pick_grouped_config(mode, b, g * rows, True, a, G=g)

    picks = [pick(r) for r in range(1, 2 * MM_LAST)]
    changes = [r + 1 for r in range(1, len(picks)) if picks[r] != picks[r - 1]]
    assert changes == [b + 1 for b in bounds]
