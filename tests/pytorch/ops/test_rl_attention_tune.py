###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import importlib
import json
import sys
from pathlib import Path

import pytest
import torch

from primus_turbo.pytorch.ops.attention.rl_attention import _resolve_options
from primus_turbo.pytorch.ops.attention.rl_attention_tune import (
    format_options,
    search_space,
    tune,
)

# Fake call: the time is a function of the options; BLOCK_M=32 changes the bits.
_COST = {("BLOCK_M", 16): 8.0, ("BLOCK_M", 32): 1.0, ("num_warps", 2): 6.0, ("num_warps", 4): 9.0}


def _fake():
    last = {}

    def run(options):
        last.clear()
        last.update(options)
        out = torch.zeros(4)
        if options.get("BLOCK_M") == 32:
            out[0] = 1.0
        return out

    def bench(fn):
        fn()
        return 10.0 - sum(10.0 - _COST.get(item, 10.0) for item in last.items())

    return run, bench


@pytest.mark.parametrize("exhaustive", [False, True])
def test_tune_picks_fastest_bit_identical(exhaustive):
    run, bench = _fake()
    space = {"BLOCK_M": [0, 16, 32], "num_warps": [0, 2, 4]}
    res = tune(run, space, bench=bench, exhaustive=exhaustive)
    assert res.options == {"BLOCK_M": 16, "num_warps": 2}
    assert res.default_us == 10.0 and res.best_us == 4.0
    assert any(opts.get("BLOCK_M") == 32 and why.startswith("bits") for opts, why in res.rejected)


def test_tune_keeps_default_below_min_gain():
    run, bench = _fake()
    res = tune(run, {"num_warps": [0, 2]}, bench=bench, min_gain=0.5)
    assert res.options == {} and res.speedup == 1.0


def test_tune_skips_failing_candidates():
    def run(options):
        if options.get("MODE") == "split":
            raise ValueError("unsupported")
        return torch.zeros(2)

    res = tune(run, {"MODE": ["auto", "split"]}, bench=lambda fn: 1.0)
    assert res.options == {} and res.rejected[0][1].startswith("ValueError")


def test_only_schedule_options():
    with pytest.raises(ValueError):
        tune(lambda o: torch.zeros(1), {"TILE_SIZE": [32, 64]}, bench=lambda fn: 1.0)
    for backend in ("TRITON", "FLYDSL"):
        for q in (1, 512):
            assert all(values[0] in (0, "auto") for values in search_space(backend, q).values())
    assert format_options({"MODE": "split", "BLOCK_M": 16}) == "MODE=split,BLOCK_M=16"


# ----------------------------------------------------------------------------- the scripts

_SCRIPTS = Path(__file__).resolve().parents[3] / "benchmark"


def _script(name):
    """Import benchmark/ops/training/<name>.py (or benchmark/<name>.py in a flattened copy)."""
    for folder in (_SCRIPTS / "ops" / "training", _SCRIPTS):
        if (folder / f"{name}.py").exists():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            return importlib.import_module(name)
    pytest.skip(f"{name}.py not found under {_SCRIPTS}")


def test_scripts_parse_model_names():
    bench = _script("bench_rl_attention")
    _script("tune_rl_attention")
    assert bench.heads("llama3-8b", 1) == (32, 8, 128, -1, False)
    assert bench.heads("llama3-8b-tp4", 1) == (8, 2, 128, -1, False)
    assert bench.heads("hq48-hkv8-d128", 1) == (48, 8, 128, -1, False)
    assert bench.heads("hq64-hkv4-d64-w128-sinks-tp2", 1) == (32, 2, 64, 128, True)
    assert bench.heads("hq12-hkv4-d64", 2) == (6, 2, 64, -1, False)
    for bad in ("llama3", "hq48-hkv8", "hq48-hkv7-d128", "hq48-hkv8-d128-tp5"):
        with pytest.raises(ValueError):
            bench.heads(bad, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_tune_script_end_to_end(tmp_path):
    """The tuner CLI on every phase, a model name and a custom shape, at tiny sizes: it writes one
    entry per setting whose kernel options the op accepts."""
    tuner = _script("tune_rl_attention")
    out = tmp_path / "tuned.json"
    models = ["llama3-8b-tp4", "hq8-hkv2-d64-w64-sinks"]
    tuner.main(["--phase", "decode", "prefill", "train", "--model", *models, "--backend", "TRITON",
                "--case", "2,256,32", "-o", str(out)])  # fmt: skip
    settings = json.loads(out.read_text())["settings"]
    assert sorted({(s["phase"], s["model"]) for s in settings}) == sorted(
        (p, m) for p in ("decode", "prefill", "train") for m in models
    )
    for entry in settings:
        assert entry["kernel_options"]["BACKEND"] == "TRITON"
        _resolve_options(entry["kernel_options"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bench_script_decode(tmp_path):
    bench = _script("bench_rl_attention")
    out = tmp_path / "bench.csv"
    bench.main(["--phase", "decode", "--model", "hq8-hkv2-d64", "--backend", "TRITON", "--decode-batch", "2",
                "--decode-ctx", "300", "--check", "-o", str(out)])  # fmt: skip
    assert "triton==train" in out.read_text()
