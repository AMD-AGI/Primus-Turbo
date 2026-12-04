###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Config selection of the gfx1250 MXFP8 routed-expert GEMMs (``pick_grouped_config``), host only: the measured
Kimi K3.1 Pro configs serve its six expert GEMMs by rows per expert at any expert count, and every other call keeps
the rule's pick."""

import pytest

from primus_turbo.flydsl.gemm.gfx1250.gemm_mxfp8_heuristic import (
    GROUPED_M,
    VARIABLE_K,
    pick_grouped_config,
)

G = 224  # Kimi K3.1 Pro's local experts: 896 at EP 4
FC1, FC2 = (6144, 3584), (3584, 3072)  # (N_out, K_in)
ROWS = (293, 585, 1170)  # rows per expert at micro-batch 1 / 2 / 4
RULE_ABOVE_768 = {(3584, 6144), (3584, 3072), (3072, 3584)}  # grouped-M fc1 dgrad, fc2 fwd and dgrad (N, K)


def _served(mode, N, K, rows):
    """Whether the table serves a Kimi expert GEMM call at ``rows`` routed rows per expert."""
    return not (mode == GROUPED_M and rows > 768 and (N, K) in RULE_ABOVE_768)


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


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("proj", [FC1, FC2], ids=["fc1", "fc2"])
def test_kimi_takes_the_table(proj, rows):
    """Each Kimi expert GEMM into bf16 without accumulation takes its measured config, the same one for the least
    and the most padding, and not the rule's (except the grouped-M calls the rule serves above 768 rows)."""
    calls = _calls(*proj, rows)
    for i, (mode, N, K, M) in enumerate(calls[:3]):
        cfg = pick_grouped_config(mode, N, K, True, M, G=G)
        assert (cfg != _rule(mode, N, K, True, M)) == _served(mode, N, K, rows)
        mode_p, N_p, K_p, M_p = calls[3 + i]
        assert pick_grouped_config(mode_p, N_p, K_p, True, M_p, G=G) == cfg


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("proj", [FC1, FC2], ids=["fc1", "fc2"])
def test_kimi_table_needs_its_conditions(proj, rows):
    """The table serves calls written to bf16 without accumulation: an fp32 out or beta = 1 (a wgrad into
    main_grad) takes the rule."""
    for mode, N, K, M in _calls(*proj, rows):
        assert pick_grouped_config(mode, N, K, False, M, G=G) == _rule(mode, N, K, False, M)
        for bf16 in (True, False):
            assert pick_grouped_config(mode, N, K, bf16, M, G=G, beta1=True) == _rule(mode, N, K, bf16, M)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("proj", [FC1, FC2], ids=["fc1", "fc2"])
def test_kimi_any_expert_count(proj, rows):
    """The entry follows the rows per expert: 112 experts (448 at EP 4, or one GPU) or 448 take the config of 224."""
    at_224 = [pick_grouped_config(mode, N, K, True, M, G=G) for mode, N, K, M in _calls(*proj, rows)]
    for g in (112, 223, 448):
        assert [
            pick_grouped_config(mode, N, K, True, M, G=g) for mode, N, K, M in _calls(*proj, rows, g)
        ] == at_224


# Other models' expert linears (N_out, K_in, local experts, rows per expert): the table must not serve them
OTHERS = [
    (4096, 7168, 32, 2048),  # DeepSeek-V3
    (7168, 2048, 32, 2048),
    (6144, 6144, 32, 1024),  # MiniMax-M3
    (6144, 3072, 32, 1024),
    (4096, 4096, 32, 1536),  # DeepSeek-V4-flash
    (6144, 7168, 48, 1024),  # DeepSeek-V4-pro
    (5760, 2944, 16, 4096),  # gpt-oss-120b
    (6144, 3584, 112, 1170),  # (controls: Kimi's linears, which the table serves)
    (6144, 3584, 224, 1170),
]


@pytest.mark.parametrize("n_out, k_in, g, rows", OTHERS)
def test_other_shapes_keep_the_rule(n_out, k_in, g, rows):
    for mode, N, K, M in _calls(n_out, k_in, rows, g):
        tabled = (n_out, k_in) == FC1 and _served(mode, N, K, rows)
        for bf16, beta1 in ((True, False), (True, True), (False, True)):
            cfg = pick_grouped_config(mode, N, K, bf16, M, G=g, beta1=beta1)
            assert (cfg != _rule(mode, N, K, bf16, M)) == (tabled and bf16 and not beta1)


# Kimi's six expert GEMMs -> the rows per expert (variable-K: T // G) after which the next entry serves
BOUNDS = {
    (GROUPED_M, *FC1): (384, 768),  # fc1 fwd
    (GROUPED_M, FC1[1], FC1[0]): (384, 768),  # fc1 dgrad
    (GROUPED_M, *FC2): (384, 768),  # fc2 fwd
    (GROUPED_M, FC2[1], FC2[0]): (384, 768),  # fc2 dgrad
    (VARIABLE_K, *FC1): (512, 768),  # fc1 wgrad, out [G, 6144, 3584]
    (VARIABLE_K, *FC2): (512,),  # fc2 wgrad, out [G, 3584, 3072]
}


@pytest.mark.parametrize(
    "gemm", BOUNDS, ids=["fc1-fwd", "fc1-dgrad", "fc2-fwd", "fc2-dgrad", "fc1-wgrad", "fc2-wgrad"]
)
def test_row_bounds(gemm):
    """The entry changes at the row bounds and nowhere else: one 192-row pair of tiles or one 320-row tile per expert
    up to 384 rows, two 320-row tiles up to 768; the wgrad's 3-K-step tiles up to 512 tokens per expert."""

    def pick(rows):
        mode, a, b = gemm
        if mode == GROUPED_M:
            return pick_grouped_config(mode, a, b, True, G * rows, G=G)
        return pick_grouped_config(mode, b, G * rows, True, a, G=G)

    picks = [pick(r) for r in range(1, 2048)]
    changes = [r + 1 for r in range(1, 2047) if picks[r] != picks[r - 1]]
    assert changes == [b + 1 for b in BOUNDS[gemm]]
