###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A Kernel Cell for one shape joins the dense GEMM by its directory alone, as ``kernels/README.md`` says.

Add a bf16 NT Cell for gfx1250 that takes only M = 128 to a copy of the package. A fresh process imports
the copy and calls the GEMM. We fake the architecture (``torch.cuda.get_device_properties``) and the timer
to control which kernel is fastest. On the host we check the choice; on a GPU the public GEMM also runs
the Cell's PyTorch entry.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import primus_turbo
from primus_turbo import kernels

_CHILD = r"""
import importlib, json, sys, types
import torch

NEW, ON_GPU = sys.argv[1], sys.argv[2] == "gpu"
GFX1250 = dict(gcnArchName="gfx1250", major=12, minor=5, name="a pretended gfx1250")
GFX1250.update(multi_processor_count=256, total_memory=1 << 38)
torch.cuda.get_device_properties = lambda device=None: types.SimpleNamespace(**GFX1250)
if not ON_GPU:
    torch.cuda.current_device, torch.cuda.device_count = lambda: 0, lambda: 1
    torch.cuda.synchronize = lambda device=None: None
else:
    import primus_turbo.pytorch as turbo

from primus_turbo import kernels
from primus_turbo.common.backend import BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.pytorch.core.dispatch._select import dispatch_report, reset_dispatch_report
from primus_turbo.pytorch.ops.gemm.contracts import gemm as harness
from primus_turbo.pytorch.ops.gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.gemm.dispatch._bf16 import GEMMKernelDispatcher as D

class OnGPU(torch.Tensor):
    # An operand in host memory that says it is on GPU 0.
    is_cuda, device = True, torch.device("cuda", 0)
    get_device = lambda self: 0

def gpu_like(t):
    # A copy at a multiple of 256 bytes, as a GPU allocation starts: the alignment of an operand is part of the
    # request metadata, and host memory gives less, which would make each call a kind of its own.
    size = t.numel() * t.element_size()
    raw = torch.empty(size + 256, dtype=torch.uint8)
    start = -raw.data_ptr() % 256
    copy = raw[start : start + size].view(t.dtype).view(t.shape)
    copy.copy_(t)
    return copy.as_subclass(OnGPU)

TIMES, timed = {}, []

def profile(cls, impl, **kwargs):
    timed.append(impl.kernel_id(**kwargs))
    return TIMES.get(timed[-1], 5.0)

D.profile = classmethod(profile)
if not ON_GPU:
    D.run = classmethod(lambda cls, choice, request: choice)
cell = kernels.by_id(NEW)
code = importlib.import_module(cell.module + ".src.entry")

def call(m, n=256):
    timed.clear()
    code.CALLS.clear()
    reset_dispatch_report()
    device = "cuda" if ON_GPU else "cpu"
    a, b = harness.inputs({"m": m, "n": n, "k": 512}, device=device)
    seen = {}
    if ON_GPU:
        out = turbo.ops.gemm(a, b, trans_b=True)
        seen["right"] = all(harness.compare(out, harness.reference(a, b))[0].values())
        seen["cell_ran"] = len(code.CALLS)
        (row,) = dispatch_report()
        seen.update({name: row.get(name) for name in ("kernel", "backend", "source")})
        seen["tune"] = next(iter(row.get("tune", {None: 1})))  # one call, so one way
    else:
        a, b = gpu_like(a), gpu_like(b)
        choice = dispatch.gemm(a, False, b, True, torch.bfloat16)
        seen.update(kernel=choice.kernel, backend=choice.backend, source=choice.source.value, tune=choice.tune)
    return {**seen, "timed": sorted(timed)}

def refused(m):
    try:
        call(m)
    except ValueError as e:
        return str(e)

seen = {"default": call(128)}
GlobalBackendManager.set_auto_tune(True)
TIMES.update({NEW: 1.0, "gemm/generic/bf16_hipblaslt": 2.0})
seen["first"], seen["again"], seen["other m"] = call(128), call(128), call(256)
D._cache.clear()  # as in the next process
seen["next process"] = call(128)
TIMES[NEW] = 9.0
seen["slower"] = call(128, n=384)
TIMES[NEW] = 1.0
technology = cell.backend.upper()
if technology in BackendType.__members__:
    GlobalBackendManager.set_gemm_backend(BackendType[technology], PrecisionType.BF16_FP16_FP32)
    seen["backend pinned"] = call(128, n=512)
    seen["backend pinned, other m"] = call(256, n=512)
GlobalBackendManager.reset()
GlobalBackendManager.set_gemm_backend(kernel=NEW, precision=PrecisionType.BF16_FP16_FP32)
seen["pinned"], seen["pinned, other m"] = call(128), refused(256)

verdicts = []
for dims in ((128, 256, 512), *harness.REQUIRED):  # its own check, as `bench --record` runs it
    shape = dict(zip(harness.FIELDS, dims))
    if kernels.accepts(cell, kernels.request(cell, shape)):
        verdicts.append(harness.check(kernels.entry(cell), shape, device=None if ON_GPU else "cpu")["status"])
seen["verdicts"] = verdicts
print(json.dumps(seen))
"""

_MANIFEST = """\
operator: gemm
arch: gfx1250
backend: {technology}
precision: bf16
frameworks: [pytorch]
abi: python
layout: NT
shapes:
  - m: 128
    n: [1, 16384]
    k: [1, 16384]
contract: run(a, b, out) overwrites out with a @ b.T for m = 128
entry: src/entry.py:run
owner: llm-team
tests: [tests/test_correctness.py]
benchmarks: [benchmark/bench.py]
"""

_ENTRY = '''"""A stand-in for a kernel tuned for M = 128: the product by PyTorch, and a list of the calls it got."""

import torch

CALLS = []


def run(a, b, out):
    if a.shape[0] != 128:
        raise ValueError(f"m is 128, not {a.shape[0]}")
    CALLS.append(tuple(out.shape))
    out.copy_(torch.matmul(a.float(), b.float().t()))
'''


def _python(root, *args):
    env = dict(os.environ, PYTHONPATH=f"{root}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    env["PRIMUS_TURBO_AUTOTUNE_CACHE"] = str(root / "tuned")
    for name in ("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE"):
        env.pop(name, None)
    run = subprocess.run([sys.executable, *args], cwd=root, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-4000:]
    return run.stdout


def _files(root):
    return {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


@pytest.mark.parametrize(
    "where, technology",
    [
        ("host", "triton"),
        ("host", "hip"),  # no backend of the bf16 GEMM is registered for it: the Cell needs none
        ("host", "hipblaslt"),  # a backend with a kernel of its own, which serves what the Cell does not take
        pytest.param(
            "gpu", "triton", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
        ),
    ],
)
def test_a_cell_for_one_shape_joins_by_its_directory_alone(tmp_path, where, technology):
    package, copy = Path(primus_turbo.__file__).resolve().parent, tmp_path / "primus_turbo"
    shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    for library in package.rglob("*.so"):
        target = copy / library.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(library)
    before = _files(copy)

    new = f"gemm/gfx1250/bf16_nt_m128_{technology}"
    cell = copy / "kernels" / new
    for directory in ("src", "tests", "benchmark"):
        (cell / directory).mkdir(parents=True)
    (cell / "manifest.yaml").write_text(_MANIFEST.format(technology=technology))
    (cell / "src/entry.py").write_text(_ENTRY)
    (cell / "tests/test_correctness.py").touch()
    (cell / "benchmark/bench.py").touch()
    assert kernels.check(copy) == []

    seen = json.loads(_python(tmp_path, "-c", _CHILD, new, where).strip().splitlines()[-1])
    chosen = {name: (s["kernel"], s["source"], s["tune"]) for name, s in seen.items() if isinstance(s, dict)}

    # nobody asked for anything: the default, and nothing is timed
    assert (
        chosen["default"][:2] == ("gemm/generic/bf16_hipblaslt", "default") and seen["default"]["timed"] == []
    )
    # auto-tune: without a record it is timed for M = 128, wins there, and is remembered in this process and for the next
    assert {new, "gemm/generic/bf16_hipblaslt"} <= set(seen["first"]["timed"])
    assert chosen["first"][:2] == chosen["again"][:2] == chosen["next process"][:2] == (new, "autotune")
    assert seen["first"]["backend"] == technology.upper()
    assert seen["again"]["timed"] == seen["next process"]["timed"] == []
    # M = 256 is outside its shapes, and being a candidate is not winning
    assert new not in seen["other m"]["timed"] and chosen["other m"][0] == "gemm/generic/bf16_hipblaslt"
    assert new in seen["slower"]["timed"] and chosen["slower"][0] == "gemm/generic/bf16_hipblaslt"
    if "backend pinned" in seen:  # its backend pinned: against that backend's other kernels alone
        others = set(seen["backend pinned"]["timed"]) - {new}
        assert others and all(
            name.endswith(f"_{technology}") or name == f"legacy/{technology}" for name in others
        )
        assert chosen["backend pinned"][:2] == (new, "user")
        # a shape the Cell does not take: another kernel of that backend
        other_m = seen["backend pinned, other m"]
        assert (other_m["backend"], other_m["source"]) == (technology.upper(), "user")
        assert new not in other_m["timed"] and other_m["kernel"] in others
    # pinned: it, or an error that says why not
    assert chosen["pinned"][:2] == (new, "user") and seen["pinned"]["timed"] == []
    assert f"The pinned Kernel Cell {new} cannot handle this call: m=256" in seen["pinned, other m"]

    assert [chosen[c][2] for c in ("first", "again", "next process")] == ["fresh", "memory", "disk"]
    assert len(seen["verdicts"]) >= 2 and set(seen["verdicts"]) == {"pass"}

    if where == "gpu":  # what was reported is what ran
        assert all(s["right"] for s in seen.values() if isinstance(s, dict))
        ran = {name: s["cell_ran"] for name, s in seen.items() if isinstance(s, dict)}
        assert ran == {name: int(kernel == new) for name, (kernel, *_) in chosen.items()}

    after = _files(copy)
    assert all(after[p] == t for p, t in before.items())
    assert {p for p in after if not p.is_relative_to(cell)} == set(before)
