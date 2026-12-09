###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``PRIMUS_TURBO_FUSED_GEMM_CONFIG``: parsing, matching and precedence of the launch-knob rules of
the fused collective GEMMs (no GPU)."""

import json

import pytest

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.fused_collective_gemm import launch_config
from primus_turbo.flydsl.fused_collective_gemm.launch_config import launch_overrides

ENV = "PRIMUS_TURBO_FUSED_GEMM_CONFIG"
A2A = dict(num_ranks=8, M=4096, N=6144, K=4096, wgrad=False)


@pytest.fixture
def config(tmp_path):
    def write(rules):
        path = tmp_path / "fused.json"
        path.write_text(rules if isinstance(rules, str) else json.dumps({"rules": rules}))
        envs.set_env(ENV, str(path))
        launch_config.reload()

    yield write
    envs.set_env(ENV, None)
    launch_config.reload()


def test_unset_is_empty(config):
    envs.set_env(ENV, None)
    launch_config.reload()
    assert launch_overrides("gemm_a2a", **A2A) == {}


def test_match_forms_and_order(config):
    config(
        [
            {"kernel": "gemm_a2a", "set": {"num_pull_cu": 24, "BM": 128}},
            {"kernel": "gemm_a2a", "match": {"num_ranks": 8, "K": [4096, 8192]}, "set": {"BM": 256}},
            {"kernel": "gemm_a2a", "match": {"M": {"min": 8192}}, "set": {"num_tail_pull": 16}},
            {"kernel": "gemm_a2a", "match": {"wgrad": True}, "set": {"wgrad_at": 0}},
            {"kernel": "a2a_gemm", "set": {"num_push": 32}},
        ]
    )
    assert launch_overrides("gemm_a2a", **A2A) == {"num_pull_cu": 24, "BM": 256}
    assert launch_overrides("gemm_a2a", **{**A2A, "K": 3072}) == {"num_pull_cu": 24, "BM": 128}
    assert launch_overrides("gemm_a2a", **{**A2A, "M": 8192, "wgrad": True}) == {
        "num_pull_cu": 24,
        "BM": 256,
        "num_tail_pull": 16,
        "wgrad_at": 0,
    }
    assert launch_overrides("a2a_gemm", **A2A) == {"num_push": 32}
    assert launch_overrides("ag_gemm", num_ranks=8, T=4096, Cq=1536, Ckv=512, heads=16) == {}


def test_result_is_a_copy(config):
    config([{"kernel": "ag_gemm", "match": {"T": {"max": 4096}}, "set": {"BM": 128}}])
    shape = dict(num_ranks=4, T=4096, Cq=1536, Ckv=512, heads=32)
    launch_overrides("ag_gemm", **shape)["BM"] = 7
    assert launch_overrides("ag_gemm", **shape) == {"BM": 128}


@pytest.mark.parametrize(
    "rules",
    [
        "[]",
        [{"kernel": "gemm", "set": {"BM": 128}}],
        [{"kernel": "gemm_a2a", "set": {}}],
        [{"kernel": "gemm_a2a", "set": {"num_push": 8}}],
        [{"kernel": "gemm_a2a", "set": {"BM": "256"}}],
        [{"kernel": "gemm_a2a", "set": {"BM": -1}}],
        [{"kernel": "ag_gemm", "match": {"M": 4096}, "set": {"BM": 128}}],
        [{"kernel": "gemm_a2a", "match": {"M": {"lo": 1}}, "set": {"BM": 128}}],
        [{"kernel": "gemm_a2a", "match": {"wgrad": 1}, "set": {"BM": 128}}],
        [{"kernel": "gemm_a2a", "match": {"M": []}, "set": {"BM": 128}}],
        [{"kernel": "gemm_a2a", "set": {"BM": 128}, "note": "x"}],
    ],
)
def test_bad_file_raises(config, rules):
    config(rules)
    with pytest.raises(ValueError, match=ENV):
        launch_overrides("gemm_a2a", **A2A)


def test_tuning_argument_wins_over_file(config):
    pytest.importorskip("torch")
    from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import (
        GemmA2ATuning,
        _launch_kwargs,
    )

    config([{"kernel": "gemm_a2a", "set": {"BM": 256, "num_pull_cu": 32}}])
    kw = _launch_kwargs(
        GemmA2ATuning(num_pull_cu=8), "gemm_a2a", A2A, BM=128, num_pull_cu=24, num_tail_pull=8
    )
    assert kw == {"BM": 256, "num_pull_cu": 8, "num_tail_pull": 8}
    assert _launch_kwargs(None, "gemm_a2a", A2A, BM=128) == {"BM": 256, "num_pull_cu": 32}
