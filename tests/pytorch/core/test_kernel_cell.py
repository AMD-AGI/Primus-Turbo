###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.kernels``: the Kernel Cell contract (manifest, identity, discovery, dependency
boundaries). Host-only: no GPU, the same on every architecture. The Cells are fixtures written to a
temporary directory; none of them is a kernel."""

import json
import os
import select
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import primus_turbo
from primus_turbo import kernels
from primus_turbo.kernels import CellError, _bench, _cell, _records
from primus_turbo.kernels.__main__ import main

pytestmark = pytest.mark.gfx1250

_PKG_DIR = Path(primus_turbo.__file__).resolve().parent

MANIFEST = {
    "operator": "gemm",
    "arch": "gfx950",
    "backend": "hip",
    "precision": "bf16",
    "frameworks": ["pytorch"],
    "abi": "python",
    "layout": "NT",
    "shapes": [{"m": 4096, "n": 4096, "k": 4096}],
    "contract": "fn(a, b, out): a [m, k], b [n, k], out [m, n] preallocated, all bf16; out = a @ b.T",
    "entry": "src/entry.py:gemm_nt",
    "owner": "llm-team",
    "tests": ["tests/test_correctness.py"],
    "benchmarks": ["benchmark/bench.py"],
}


def make_cell(root, kernel_id="gemm/gfx950/exact_4096", files=None, **changes):
    """Write a fixture Cell under ``root`` and return its directory. ``changes`` replace manifest
    keys (``None`` removes one); ``files`` adds or replaces files of the Cell."""
    operator, arch, _ = kernel_id.split("/")
    path = root / "kernels" / kernel_id
    manifest = {**MANIFEST, "operator": operator, "arch": arch, **changes}
    manifest = {k: v for k, v in manifest.items() if v is not None}
    function = "def gemm_nt(a, b, out):\n    raise NotImplementedError\n"
    content = {"tests/test_correctness.py": "", "benchmark/bench.py": "", **(files or {})}
    # what a test puts in src/entry.py is its subject: the function that the manifest names goes with it
    text = content.get("src/entry.py", "")
    content["src/entry.py"] = text if "def gemm_nt" in text else text + function
    for name, text in content.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    (path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    return path


def make_component(root, path="flydsl/buffer_ops", files=None, **changes):
    manifest = {"owner": "turbo-core", "description": "buffer loads and stores", **changes}
    manifest = {k: v for k, v in manifest.items() if v is not None}
    base = root / "common" / path
    for name, text in {"buffer_ops.py": "", **(files or {})}.items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_text(text)
    (base / "component.yaml").write_text(yaml.safe_dump(manifest))
    return base


# ---- a valid Cell ----


def test_a_valid_cell_loads_from_its_manifest(tmp_path):
    cell = kernels.load(make_cell(tmp_path), tmp_path)
    assert cell.kernel_id == "gemm/gfx950/exact_4096"
    assert cell.module == "primus_turbo.kernels.gemm.gfx950.exact_4096"
    assert (cell.operator, cell.arch, cell.backend, cell.precision, cell.layout) == (
        "gemm",
        "gfx950",
        "hip",
        "bf16",
        "NT",
    )
    assert cell.owner == "llm-team" and cell.status == "active" and cell.common_deps == []
    assert kernels.check(tmp_path) == []


def test_optional_keys(tmp_path):
    make_component(tmp_path)
    path = make_cell(
        tmp_path,
        entry="libcell.so:gemm_nt_bf16",
        frameworks=["independent"],
        abi="c",
        build=["hipcc -shared -fPIC --offload-arch=gfx950 src/k.cu -o $OUT/libcell.so"],
        common_deps=["flydsl/buffer_ops"],
        description="what it is",
        status="archived",
        parent="gemm/gfx950/other_cell",
        provenance={"kind": "migrated", "upstream_paths": ["primus_turbo/flydsl/gemm/gemm_bf16_kernel.py"]},
        layout=None,
    )
    cell = kernels.load(path, tmp_path)
    assert cell.status == "archived" and cell.layout is None and cell.common_deps == ["flydsl/buffer_ops"]
    assert kernels.check(tmp_path) == []


@pytest.mark.parametrize(
    "shapes, covered, not_covered",
    [
        # an exact shape
        ([{"m": 4096, "n": 4096, "k": 4096}], [(4096, 4096, 4096)], [(4096, 4096, 4095), (1, 1, 1)]),
        # a small set of shapes
        (
            [{"m": 4096, "n": 4096, "k": 4096}, {"m": 8192, "n": 4096, "k": 4096}],
            [(4096, 4096, 4096), (8192, 4096, 4096)],
            [(6000, 4096, 4096)],
        ),
        # a shape range
        (
            [{"m": [1, 16384], "n": 4096, "k": 4096}],
            [(1, 4096, 4096), (777, 4096, 4096), (16384, 4096, 4096)],
            [(16385, 4096, 4096), (777, 4096, 2048)],
        ),
        # a general fallback
        (
            [{"m": [1, 1048576], "n": [1, 1048576], "k": [1, 1048576]}],
            [(1, 1, 1), (4096, 28672, 4096)],
            [(4096, 4096, 2097152)],
        ),
    ],
)
def test_shapes_exact_set_range_and_fallback(tmp_path, shapes, covered, not_covered):
    cell = kernels.load(make_cell(tmp_path, shapes=shapes), tmp_path)
    for m, n, k in covered:
        assert cell.covers({"m": m, "n": n, "k": k})
    for m, n, k in not_covered:
        assert not cell.covers({"m": m, "n": n, "k": k})
    # a shape of another operator's fields, or a non-integer, is never covered
    assert not cell.covers({"m": 4096, "n": 4096})
    assert not cell.covers({"m": 4096.0, "n": 4096, "k": 4096})


# ---- invalid metadata ----


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"owner": None}, "missing owner"),
        ({"contract": None}, "missing contract"),
        ({"tests": None}, "missing tests"),
        ({"benchmarks": None}, "missing benchmarks"),
        ({"shapes": None}, "missing shapes"),
        ({"team": "llm"}, "unknown key 'team'"),
        ({"arch": "mi355x"}, "arch must be a gfx ID"),
        ({"backend": "HIP"}, "backend must be a lowercase name"),
        ({"precision": ["bf16", "bf16"]}, "precision must be a lowercase name, or a nonempty list"),
        ({"precision": []}, "precision must be a lowercase name, or a nonempty list"),
        ({"precision": ["BF16"]}, "precision must be a lowercase name, or a nonempty list"),
        ({"arch": "generic"}, "a generic Cell lists the gfx IDs it was validated on"),
        ({"archs": ["gfx942", "gfx950"]}, "archs belongs to a generic Cell; this one is for gfx950"),
        ({"abi": {"entry": "python"}}, "abi is one name, or gives one for each named entry"),
        (
            {"entry": {"create": "src/entry.py:f", "run": "src/entry.py:g"}, "abi": {"create": "python"}},
            "abi is one name, or gives one for each named entry",
        ),
        (
            {"entry": {"create": "src/entry.py:f"}, "abi": {"create": "cuda"}},
            "abi must be one of",
        ),
        (
            {
                "entry": {"create": "src/entry.py:f", "run": "src/entry.py:g"},
                "abi": {"create": "python", "run": "c"},
            },
            "entry.run: abi c needs a native entry",
        ),
        ({"layout": "N T"}, "layout must be a short name"),
        ({"shapes": []}, "shapes must be a nonempty list"),
        ({"shapes": [{"m": 0, "n": 1, "k": 1}]}, "shapes[0].m: a positive integer or [min, max]"),
        ({"shapes": [{"m": [8, 4], "n": 1, "k": 1}]}, "shapes[0].m"),
        ({"shapes": [{"m": "any", "n": 1, "k": 1}]}, "shapes[0].m"),
        ({"shapes": [{"m": 1, "n": 1, "k": 1}, {"m": 1, "n": 1}]}, "shapes[1] must give the same fields"),
        ({"contract": "  "}, "contract must state"),
        ({"entry": "src/entry.py"}, "entry must be"),
        ({"entry": "src/missing.py:fn"}, "entry file src/missing.py not found"),
        ({"entry": "tests/test_correctness.py:fn"}, "entry must be a Python file under src/"),
        ({"entry": "../other/src/entry.py:fn"}, "entry must be a relative path inside the Cell"),
        ({"entry": "libcell.so:fn", "abi": "c"}, "entry: a native entry needs a build step"),
        ({"entry": "libcell.so:fn"}, "entry: abi python needs an entry 'src/<file>.py:<function>'"),
        ({"abi": "c"}, "entry: abi c needs a native entry"),
        ({"abi": "torch"}, "abi must be one of"),
        ({"abi": None}, "missing abi"),
        ({"frameworks": None}, "missing frameworks"),
        ({"frameworks": []}, "frameworks must be a nonempty list"),
        ({"frameworks": "pytorch"}, "frameworks must be a nonempty list"),
        ({"frameworks": ["tensorflow"]}, "frameworks must be a nonempty list"),
        ({"frameworks": ["jax", "jax"]}, "frameworks must be a nonempty list"),
        ({"frameworks": [["jax"]]}, "frameworks must be a nonempty list"),
        ({"frameworks": ["independent", "jax"]}, "'independent' stands alone"),
        (
            {"frameworks": ["pytorch"], "abi": "xla_ffi", "entry": "libcell.so:fn", "build": "make"},
            "abi xla_ffi is JAX's",
        ),
        ({"entry": {}}, "entry must be one reference, or a nonempty mapping"),
        ({"entry": {"Dispatch": "src/entry.py:f"}}, "entry must be one reference, or a nonempty mapping"),
        ({"entry": {"dispatch": "src/entry.py:f", "combine": "src/missing.py:g"}}, "entry.combine file"),
        ({"supports": "src/missing.py:supports"}, "supports file src/missing.py not found"),
        ({"supports": "supports"}, "supports must be 'src/<file>.py:<function>'"),
        ({"supports": "tests/test_correctness.py:supports"}, "supports must be a Python file under src/"),
        (
            {"build": "hipcc -I$COMMON/hip/mfma src/k.cu -o $OUT/libcell.so"},
            "build uses $COMMON/hip/mfma without declaring the component",
        ),
        ({"build": "hipcc ../other/k.cu -o $OUT/libcell.so"}, "build commands use files of the Cell"),
        ({"tests": []}, "tests must be a nonempty list"),
        ({"tests": ["tests/missing.py"]}, "tests: tests/missing.py not found"),
        ({"tests": ["/tmp/test.py"]}, "tests: /tmp/test.py must be a relative path"),
        ({"benchmarks": "benchmark/bench.py"}, "benchmarks must be a nonempty list"),
        ({"owner": "unconfirmed"}, "owner must be"),
        ({"owner": "Some Person"}, "owner must be"),
        ({"common_deps": ["../kernels/gemm"]}, "common_deps must be"),
        ({"status": "deprecated"}, "status must be one of"),
        ({"parent": "exact_4096"}, "parent must be a kernel ID"),
        ({"provenance": {"kind": "copied"}}, "provenance must be"),
        ({"takes": ["add"]}, "takes must map fields of the harness's TAKES"),
        ({"takes": {"write": []}}, "takes.write: a nonempty list of distinct values, or true for a flag"),
        ({"takes": {"write": ["add", "add"]}}, "takes.write: a nonempty list of distinct values"),
        ({"takes": {"trans_c": False}}, "takes.trans_c: a nonempty list of distinct values"),
    ],
)
def test_invalid_metadata_is_rejected(tmp_path, changes, message):
    path = make_cell(tmp_path, **changes)
    with pytest.raises(CellError) as error:
        kernels.load(path, tmp_path)
    assert message in str(error.value)
    assert str(error.value).startswith("kernels/gemm/gfx950/exact_4096: ")
    cells, errors = kernels.discover(tmp_path)
    assert cells == [] and len(errors) == 1
    assert kernels.check(tmp_path) != []


def test_unreadable_manifests_are_rejected(tmp_path):
    path = make_cell(tmp_path)
    (path / "manifest.yaml").write_text("operator: [gemm\n")
    with pytest.raises(CellError, match="cannot read manifest.yaml"):
        kernels.load(path, tmp_path)
    (path / "manifest.yaml").write_text("- gemm\n")
    with pytest.raises(CellError, match="manifest must be a mapping"):
        kernels.load(path, tmp_path)
    (path / "manifest.yaml").unlink()
    with pytest.raises(CellError, match="cannot read manifest.yaml"):
        kernels.load(path, tmp_path)


def test_a_cell_holds_real_files_only(tmp_path):
    path = make_cell(tmp_path)
    other = make_cell(tmp_path, "gemm/gfx950/other")
    (path / "src" / "shared.py").symlink_to(other / "src" / "entry.py")
    with pytest.raises(CellError, match="symlink src/shared.py"):
        kernels.load(path, tmp_path)
    link = tmp_path / "kernels" / "gemm" / "gfx950" / "alias"
    link.symlink_to(other, target_is_directory=True)
    with pytest.raises(CellError, match="must not be a symlink"):
        kernels.load(link, tmp_path)


# ---- identity and discovery ----


def test_the_kernel_id_is_the_path_and_unique(tmp_path):
    ids = [
        "gemm/gfx942/exact_4096",
        "gemm/gfx950/exact_4096",
        "gemm/gfx950/splitk",
        "attention/gfx950/exact_4096",
    ]
    for kernel_id in ids:
        make_cell(tmp_path, kernel_id)
    cells, errors = kernels.discover(tmp_path)
    assert errors == []
    assert sorted(c.kernel_id for c in cells) == sorted(ids)
    assert len({c.kernel_id for c in cells}) == len(cells) == len({c.path for c in cells})
    assert all(c.path == tmp_path / "kernels" / c.kernel_id for c in cells)
    assert [c.kernel_id for c in kernels.discover(tmp_path, operator="gemm", arch="gfx950")[0]] == ids[1:3]
    assert kernels.by_id("gemm/gfx950/splitk", tmp_path).name == "splitk"
    with pytest.raises(CellError, match="no kernel gemm/gfx950/missing"):
        kernels.by_id("gemm/gfx950/missing", tmp_path)
    with pytest.raises(CellError, match="invalid kernel ID"):
        kernels.by_id("gemm/../gfx950/splitk", tmp_path)


@pytest.mark.parametrize(
    "kernel_id, changes, message",
    [
        # a manifest cannot claim the identity of another directory
        ("gemm/gfx950/exact_4096", {"operator": "attention"}, "path must be kernels/attention/gfx950/<cell>"),
        ("gemm/gfx950/exact_4096", {"arch": "gfx942"}, "path must be kernels/gemm/gfx942/<cell>"),
        # names are importable, so two spellings of one name cannot coexist
        ("gemm/gfx950/Exact_4096", {}, "cell name must be a lowercase identifier"),
        ("gemm/gfx950/exact-4096", {}, "cell name must be a lowercase identifier"),
        ("gemm/gfx950/_cell", {}, "cell name must be a lowercase identifier"),
        ("GEMM/gfx950/exact_4096", {}, "operator must be a lowercase identifier"),
    ],
)
def test_an_identity_that_is_not_the_path_is_rejected(tmp_path, kernel_id, changes, message):
    path = make_cell(tmp_path, kernel_id, **changes)
    with pytest.raises(CellError) as error:
        kernels.load(path, tmp_path)
    assert message in str(error.value)


def test_a_manifest_above_or_inside_a_cell_is_reported(tmp_path):
    path = make_cell(tmp_path)
    assert kernels.check(tmp_path) == []
    (path / "src" / "manifest.yaml").write_text("{}")
    (path.parent / "manifest.yaml").write_text("{}")
    assert kernels.check(tmp_path) == [
        "kernels/gemm/gfx950/manifest.yaml: not inside a Cell (a Cell is kernels/<operator>/<arch>/<cell>/)",
        "kernels/gemm/gfx950/exact_4096/src/manifest.yaml: a manifest inside a Cell "
        "(a Cell is kernels/<operator>/<arch>/<cell>/)",
    ]
    assert [c.kernel_id for c in kernels.discover(tmp_path)[0]] == ["gemm/gfx950/exact_4096"]


def test_an_invalid_cell_does_not_hide_the_others(tmp_path):
    make_cell(tmp_path, "gemm/gfx950/good")
    make_cell(tmp_path, "gemm/gfx950/bad", owner=None)
    cells, errors = kernels.discover(tmp_path)
    assert [c.kernel_id for c in cells] == ["gemm/gfx950/good"]
    assert errors == ["kernels/gemm/gfx950/bad: missing owner"]


def test_discovery_reads_metadata_and_never_imports_a_cell(tmp_path):
    boom = "raise RuntimeError('a Cell was imported')\n"
    make_cell(
        tmp_path, files={"src/entry.py": boom, "src/__init__.py": boom, "tests/test_correctness.py": boom}
    )
    before = set(sys.modules)
    assert kernels.check(tmp_path) == []
    assert kernels.discover(tmp_path)[1] == []
    assert not [m for m in set(sys.modules) - before if m.startswith("primus_turbo.kernels.gemm")]


# ---- dependency boundaries ----

_OWN = "primus_turbo.kernels.gemm.gfx950.exact_4096"


@pytest.mark.parametrize(
    "source",
    [
        "from primus_turbo.kernels.gemm.gfx950.other.src import entry\n",
        "import primus_turbo.kernels.gemm.gfx950.other.src.entry as other\n",
        "from primus_turbo.kernels.gemm.gfx950 import other\n",
        "def gemm_nt(a, b, out):\n    from primus_turbo.kernels.gemm.gfx950.other.src.entry import gemm_nt as f\n",
        "import importlib\nother = importlib.import_module('primus_turbo.kernels.gemm.gfx950.other.src.entry')\n",
        "from primus_turbo import kernels\n",
    ],
)
def test_a_cell_never_imports_another_cell_or_the_tools(tmp_path, source):
    make_cell(tmp_path, "gemm/gfx950/other")
    make_cell(tmp_path, files={"src/entry.py": source})
    errors = kernels.check(tmp_path)
    assert errors and all(
        e.startswith("kernels/gemm/gfx950/exact_4096/src/entry.py: imports ") for e in errors
    )


def test_relative_imports_stay_inside_the_cell(tmp_path):
    ok = "from . import helper\nfrom .helper import f\nfrom .. import src\n"
    make_cell(tmp_path, files={"src/entry.py": ok, "src/helper.py": "f = 1\n"})
    assert kernels.check(tmp_path) == []
    make_cell(tmp_path, files={"src/entry.py": "from ...other.src import entry\n"})
    assert kernels.check(tmp_path) == [
        "kernels/gemm/gfx950/exact_4096/src/entry.py: a relative import that leaves the Cell"
    ]


def _package_code(root):
    for name in ("common/logger.py", "pytorch/ops/gemm/__init__.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")


def test_a_cell_imports_itself_and_external_libraries(tmp_path):
    _package_code(tmp_path)
    use = f"import torch\nimport triton.language as tl\nimport primus_turbo\nfrom {_OWN}.src import helper\n"
    make_cell(tmp_path, files={"src/entry.py": use, "src/helper.py": ""})
    assert kernels.check(tmp_path) == []


def test_a_cell_does_not_import_other_code_of_the_package(tmp_path):
    _package_code(tmp_path)
    source = "import primus_turbo.common.logger\nimport primus_turbo.pytorch.ops.gemm\n"
    make_cell(tmp_path, files={"src/entry.py": source})
    where = "kernels/gemm/gfx950/exact_4096/src/entry.py: imports "
    tail = " (a Cell's src/ uses its own files, the components in common_deps and external libraries)"
    assert kernels.check(tmp_path) == [
        where + "primus_turbo.common.logger" + tail,
        where + "primus_turbo.pytorch.ops.gemm" + tail,
    ]


def test_tests_and_benchmarks_use_the_production_code(tmp_path):
    _package_code(tmp_path)
    use = "from primus_turbo.common import logger\nfrom primus_turbo.pytorch.ops import gemm\n"
    make_cell(tmp_path, files={"tests/test_correctness.py": use, "benchmark/bench.py": use})
    assert kernels.check(tmp_path) == []


def test_common_components_are_declared(tmp_path):
    make_component(tmp_path)
    source = "from primus_turbo.common.flydsl.buffer_ops import buffer_ops\n"
    make_cell(tmp_path, files={"src/entry.py": source})
    assert kernels.check(tmp_path) == [
        "kernels/gemm/gfx950/exact_4096/src/entry.py: uses common/flydsl/buffer_ops without declaring it "
        "in common_deps"
    ]
    make_cell(tmp_path, files={"src/entry.py": source}, common_deps=["flydsl/buffer_ops"])
    assert kernels.check(tmp_path) == []
    make_cell(tmp_path, common_deps=["flydsl/missing"])
    assert kernels.check(tmp_path) == [
        "gemm/gfx950/exact_4096: common_deps: common/flydsl/missing is not a component "
        "(no common/flydsl/missing/component.yaml)"
    ]


def test_common_never_depends_on_a_cell(tmp_path):
    make_cell(tmp_path)
    make_component(tmp_path, files={"buffer_ops.py": f"from {_OWN}.src import entry\n"})
    assert kernels.check(tmp_path) == [
        f"common/flydsl/buffer_ops/buffer_ops.py: imports {_OWN}.src (component implementation code never imports a "
        "Kernel Cell other than its own, nor the Cell tools)",
        f"common/flydsl/buffer_ops/buffer_ops.py: imports {_OWN}.src.entry (component implementation code never imports a "
        "Kernel Cell other than its own, nor the Cell tools)",
    ]
    make_component(tmp_path)
    (tmp_path / "common" / "envs.py").write_text("import primus_turbo.kernels\n")
    assert kernels.check(tmp_path) == ["common/envs.py: common/ never imports kernels/"]


def test_component_metadata_and_dependencies(tmp_path):
    make_component(tmp_path, "flydsl/layout")
    make_component(
        tmp_path,
        files={"buffer_ops.py": "from primus_turbo.common.flydsl.layout import layout\nfrom . import x\n"},
    )
    assert kernels.check(tmp_path) == [
        "common/flydsl/buffer_ops/buffer_ops.py: uses common/flydsl/layout without declaring it in common_deps"
    ]
    make_component(tmp_path, common_deps=["flydsl/layout"])
    assert kernels.check(tmp_path) == []
    make_component(tmp_path, "flydsl/layout", owner=None)
    assert "common/flydsl/layout: missing owner" in kernels.check(tmp_path)
    make_component(tmp_path, "flydsl/layout")
    make_component(tmp_path, "flydsl/layout/inner")
    assert kernels.check(tmp_path) == [
        "common/flydsl/layout/inner is inside the component common/flydsl/layout; components do not nest"
    ]


def test_recorded_results_are_json_lines(tmp_path):
    path = make_cell(tmp_path)
    record = {
        "kind": "bench",
        "time": "2026-12-22T00:00:00Z",
        "kernel": "gemm/gfx950/exact_4096",
        "source": "0" * 64,
        "commit": "unknown",
        "command": "bench.py --record",
        "shape": {"m": 4096, "n": 4096, "k": 4096},
        "environment": {"gpu": "a GPU", "arch": "gfx950"},
        "result": {"cell": {"median_ns": 1}},
        "protocol": "gemm-latency-v1",  # more keys are fine
    }

    def lines(*records):
        (path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        return kernels.check(tmp_path)

    assert lines(record, {**record, "kind": "validate"}) == []
    (path / "results.jsonl").write_text(json.dumps(record) + "\n3.5 ms\n")
    assert kernels.check(tmp_path) == ["gemm/gfx950/exact_4096: results.jsonl line 2 is not a JSON object"]
    incomplete = {k: v for k, v in record.items() if k not in ("source", "environment")}
    assert lines(record, incomplete) == [
        "gemm/gfx950/exact_4096: results.jsonl line 2 lacks source, environment"
    ]
    assert lines({**record, "kind": "guess"}) == [
        "gemm/gfx950/exact_4096: results.jsonl line 1: kind must be one of ['validate', 'bench']"
    ]
    assert lines({**record, "kernel": "gemm/gfx950/another"}) == [
        "gemm/gfx950/exact_4096: results.jsonl line 1 is a record of 'gemm/gfx950/another'"
    ]


HARNESS = '''
"""A harness."""
import math

FIELDS = ("m", "n", "k")
LAYOUTS = {"NT": {"a": ("m", "k"), "b": ("n", "k")}, "NN": {"a": ("m", "k"), "b": ("k", "n")}}
PRECISIONS = ("bf16", "fp16")
TOLERANCE = {"bf16": {"rtol": 1 / 128}}
'''


def test_cells_follow_the_harness_of_their_operator(tmp_path):
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", HARNESS)
    make_cell(tmp_path, "gemm/gfx950/a", precision=["bf16", "fp16"])
    make_cell(tmp_path, "gemm/gfx950/b", layout="NN")
    assert kernels.check(tmp_path) == []
    assert _cell.harness_constants(tmp_path, "gemm", "gemm") == (
        {"FIELDS": ["m", "n", "k"], "LAYOUTS": ["NT", "NN"], "PRECISIONS": ["bf16", "fp16"]},
        None,
    )
    make_cell(tmp_path, "gemm/gfx950/c", shapes=[{"rows": 1, "cols": 1, "inner": 1}])
    make_cell(tmp_path, "gemm/gfx950/d", layout="TT")
    make_cell(tmp_path, "gemm/gfx950/e", layout=None)
    make_cell(tmp_path, "gemm/gfx950/f", precision=["bf16", "fp8"])
    assert kernels.check(tmp_path) == [
        "gemm/gfx950/c: shapes use the fields ['cols', 'inner', 'rows'], but kernels/gemm/_harness/gemm.py defines ['k', 'm', 'n']",
        "gemm/gfx950/d: layout must be one of ['NT', 'NN'] (kernels/gemm/_harness/gemm.py), not 'TT'",
        "gemm/gfx950/e: layout must be one of ['NT', 'NN'] (kernels/gemm/_harness/gemm.py), not None",
        "gemm/gfx950/f: precision fp8 is not one kernels/gemm/_harness/gemm.py defines (['bf16', 'fp16']); extend the harness first",
    ]


def test_the_harness_replaces_the_majority_rule_and_only_for_its_operator(tmp_path):
    _write(
        tmp_path, "kernels/gemm/_harness/gemm.py", 'FIELDS = ("m", "n", "k")\n'
    )  # no LAYOUTS, no PRECISIONS: not held to any
    make_cell(tmp_path, "gemm/gfx950/a", shapes=[{"rows": 1, "cols": 1}], layout=None, precision="fp8")
    make_cell(tmp_path, "gemm/gfx950/b", shapes=[{"rows": 1, "cols": 1}], layout=None)
    make_cell(tmp_path, "gemm/gfx950/c", layout="whatever")
    make_cell(tmp_path, "moe/gfx950/x", shapes=[{"tokens": 1, "experts": 8}])
    make_cell(tmp_path, "moe/gfx950/y", shapes=[{"tokens": 1, "groups": 8}])
    assert kernels.check(tmp_path) == [
        "gemm/gfx950/a: shapes use the fields ['cols', 'rows'], but kernels/gemm/_harness/gemm.py defines ['k', 'm', 'n']",
        "gemm/gfx950/b: shapes use the fields ['cols', 'rows'], but kernels/gemm/_harness/gemm.py defines ['k', 'm', 'n']",
        "moe/gfx950/y: shapes use the fields ['groups', 'tokens'], but the Cells of operator moe use "
        "['experts', 'tokens'] (as moe/gfx950/x)",
    ]


@pytest.mark.parametrize(
    "source, error",
    [
        ("def f(:\n", "kernels/gemm/_harness/gemm.py: cannot be parsed (SyntaxError)"),
        (
            "LAYOUTS = {'NT': 1}\n",
            "kernels/gemm/_harness/gemm.py: a harness states the operator's shape fields as a literal FIELDS",
        ),
        ("FIELDS = tuple('mnk')\n", "kernels/gemm/_harness/gemm.py: FIELDS must be a literal"),
        ("FIELDS = ()\n", "kernels/gemm/_harness/gemm.py: FIELDS must be a nonempty literal of names"),
        ("FIELDS = ('m', 2)\n", "kernels/gemm/_harness/gemm.py: FIELDS must be a nonempty literal of names"),
        (
            "FIELDS = ('m', 'n', 'k')\nPRECISIONS = 'bf16'\n",
            "kernels/gemm/_harness/gemm.py: PRECISIONS must be a nonempty literal",
        ),
    ],
)
def test_a_damaged_harness_is_an_error_not_an_exception(tmp_path, source, error):
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", source)
    make_cell(tmp_path)
    errors = kernels.check(tmp_path)
    assert len(errors) == 1 and errors[0].startswith(error)


def test_a_harness_belongs_to_its_operator(tmp_path):
    """Two operators may use one harness name; each Cell is held to the file of its own operator."""
    _write(tmp_path, "kernels/gemm/_harness/fp8.py", 'FIELDS = ("m", "n", "k")\n')
    _write(tmp_path, "kernels/moe/_harness/fp8.py", 'FIELDS = ("tokens", "experts")\n')
    make_cell(tmp_path, "gemm/gfx950/a", harness="fp8")
    make_cell(tmp_path, "moe/gfx950/b", harness="fp8", shapes=[{"tokens": 1, "experts": 8}])
    assert kernels.check(tmp_path) == []
    make_cell(tmp_path, "moe/gfx950/c", harness="fp8")
    assert kernels.check(tmp_path) == [
        "moe/gfx950/c: shapes use the fields ['k', 'm', 'n'], but kernels/moe/_harness/fp8.py defines "
        "['experts', 'tokens']"
    ]


def test_a_harness_directory_holds_python_modules_only(tmp_path):
    make_cell(tmp_path)
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", 'FIELDS = ("m", "n", "k")\n')
    _write(tmp_path, "kernels/gemm/_harness/__init__.py")
    _write(tmp_path, "kernels/gemm/_harness/__pycache__/gemm.pyc")
    assert kernels.check(tmp_path) == []
    _write(tmp_path, "kernels/gemm/_harness/cell/entry.py")
    _write(tmp_path, "kernels/gemm/_harness/data.json")
    _write(tmp_path, "kernels/gemm/gfx950/_harness/gemm.py")  # an operator's, never an architecture's
    assert kernels.check(tmp_path) == [
        "kernels/gemm/_harness/cell: _harness/ holds Python modules only",
        "kernels/gemm/_harness/data.json: _harness/ holds Python modules only",
        "kernels/gemm/gfx950/_harness: has no manifest.yaml (every directory at this level is a Cell)",
    ]


_H = "primus_turbo.kernels.gemm._harness"


@pytest.mark.parametrize(
    "text",
    [
        f"from {_H} import _s",
        f"from {_H} import _s as s",
        f"from {_H} import _extra, _s",
        f"from {_H} import (\n    _extra,\n    _s,\n)",
        f"from {_H}._s import A",
        f"import {_H}._s",
        f"import math, {_H}._s as s",
        "from . import _s",
        "from . import _extra, _s as s",
        "from ._s import A as B",
        "from .._harness import _s",
        "from .._harness._s import A",
        f"def f():\n    from {_H} import _s",
        "if True:\n    from . import _s",
        "from . import _via",  # which imports _s, and this module again
    ],
)
def test_the_harness_hash_follows_every_spelling_of_an_import(tmp_path, text):
    from primus_turbo.kernels import _records as records

    make_cell(tmp_path)
    files = {
        "gemm": 'FIELDS = ("m", "n", "k")\n' + text + "\n",
        "_via": "from . import _s, gemm\n",
        "_s": "from . import _deep\nA = 1\n",
        "_deep": "B = 1\n",
        "_extra": "",
        "other": 'FIELDS = ("m", "n", "k")\nfrom . import _own\n',
        "_own": "",
    }
    for name, content in files.items():
        _write(tmp_path, f"kernels/gemm/_harness/{name}.py", content)
    assert kernels.check(tmp_path) == []
    cell = kernels.by_id("gemm/gfx950/exact_4096", tmp_path)

    def changes(name):
        path = f"kernels/gemm/_harness/{name}.py"
        before = records.harness_hash(cell)
        _write(tmp_path, path, "# A remark.\n" + files[name] + "# edited\n")
        assert records.harness_hash(cell) == before  # text is not what the harness does
        _write(tmp_path, path, files[name] + "EDITED = 1\n")
        return records.harness_hash(cell) != before

    assert all(changes(name) for name in ("gemm", "_s", "_deep"))
    assert not changes("other") and not changes("_own")
    assert changes("_extra") == ("_extra" in text) and changes("_via") == ("_via" in text)


@pytest.mark.parametrize(
    "text, error",
    [
        (
            "from primus_turbo.kernels.gemm.gfx950.exact_4096.src.entry import gemm_nt",
            "imports primus_turbo.k",
        ),
        ("from ..gfx950.exact_4096.src import entry", "imports primus_turbo.kernels.gemm.gfx950"),
        ("from .. import gfx950", "imports primus_turbo.kernels.gemm.gfx950"),
        ("from primus_turbo.kernels import gemm", "imports primus_turbo.kernels.gemm"),
        ("from primus_turbo.kernels import _build", "imports primus_turbo.kernels._build"),
        ("import primus_turbo.pytorch as turbo", "imports primus_turbo.pytorch"),
        ("from primus_turbo.common import envs", "imports primus_turbo.common"),
        ("import numpy as np", "imports numpy"),
        ("from . import missing", "imports primus_turbo.kernels.gemm._harness.missing, which is no module"),
        ("from . import *", "imports * from"),
        ("import primus_turbo.kernels.gemm._harness as h", "imports the package"),
        ("import importlib", "imports importlib"),
        ("from importlib import import_module as load", "imports importlib"),
        ("m = __import__('x')", "uses __import__"),
        ("exec('import x')", "uses exec"),
        ("import sys\nm = sys.modules['x']", "uses modules"),
    ],
)
def test_an_import_a_harness_must_not_have_is_reported(tmp_path, text, error):
    make_cell(tmp_path)
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", 'FIELDS = ("m", "n", "k")\n' + text + "\n")
    errors = kernels.check(tmp_path)
    assert len(errors) == 1 and errors[0].startswith(f"kernels/gemm/_harness/gemm.py: {error}"), errors


def test_what_a_harness_may_import(tmp_path):
    make_cell(tmp_path)
    text = """
import ctypes, math
import torch.nn.functional as F
import primus_turbo.kernels
from primus_turbo import kernels
from primus_turbo.kernels import supports
from os import path

def f(model):
    return model.eval()
"""
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", 'FIELDS = ("m", "n", "k")\n' + text)
    _write(tmp_path, "kernels/gemm/_harness/__init__.py", '"""Only a docstring."""\n')
    assert kernels.check(tmp_path) == []
    _write(tmp_path, "kernels/gemm/_harness/__init__.py", '"""A docstring."""\nLIMIT = 1\n')
    assert kernels.check(tmp_path) == [
        "kernels/gemm/_harness/__init__.py: holds a docstring only; put code in a module"
    ]


# ---- frameworks, entry ABI and Cells of several kernels ----


@pytest.mark.parametrize(
    "changes",
    [
        {"frameworks": ["pytorch"], "abi": "python"},  # framework-specific: takes torch tensors
        {"frameworks": ["jax"], "abi": "python"},  # framework-specific: takes JAX arrays
        {"frameworks": ["pytorch", "jax"], "abi": "python"},  # one Python entry both can call
        {"frameworks": ["independent"], "abi": "python"},  # a launcher on raw pointers
        {"frameworks": ["independent"], "abi": "c", "entry": "libcell.so:gemm_nt", "build": "make -C src"},
        {"frameworks": ["jax"], "abi": "xla_ffi", "entry": "libcell.so:GemmNt", "build": "make -C src"},
        {"frameworks": ["pytorch"], "abi": "c", "entry": "libcell.so:gemm_nt", "build": ["make -C src"]},
    ],
)
def test_framework_compatibility_and_entry_abi(tmp_path, changes):
    cell = kernels.load(make_cell(tmp_path, **changes), tmp_path)
    assert cell.frameworks == changes["frameworks"] and cell.abi == changes["abi"]
    assert kernels.check(tmp_path) == []


def test_a_cell_can_hold_kernels_that_share_an_execution_protocol(tmp_path):
    """Not one kernel but an implementation unit: a context, the kernels that run in it, its release."""
    entry = {
        "create": "src/runtime.py:create",
        "dispatch": "src/dispatch.py:dispatch",
        "combine": "src/combine.py:combine",
        "destroy": "src/runtime.py:destroy",
    }
    path = make_cell(
        tmp_path,
        "deep_ep/gfx950/intranode_v2",
        files={
            "src/runtime.py": "def create():\n    pass\n\n\ndef destroy():\n    pass\n",
            "src/dispatch.py": "from . import runtime\n\n\ndef dispatch():\n    pass\n",
            "src/combine.py": "def combine():\n    pass\n",
        },
        entry=entry,
        backend="flydsl",
        layout=None,
        shapes=[{"ranks": [2, 8], "tokens": [1, 65536], "hidden": 7168, "experts": [8, 256]}],
        contract="ctx = create(ranks, ...); dispatch(ctx, x, topk_idx); combine(ctx, y); destroy(ctx)",
    )
    cell = kernels.load(path, tmp_path)
    assert cell.kernel_id == "deep_ep/gfx950/intranode_v2" and cell.entries == entry
    assert cell.covers({"ranks": 8, "tokens": 4096, "hidden": 7168, "experts": 256})
    assert kernels.check(tmp_path) == []
    # a Cell of one kernel has one entry
    assert kernels.load(make_cell(tmp_path), tmp_path).entries == {"entry": "src/entry.py:gemm_nt"}


def test_one_abi_for_each_entry(tmp_path):
    """A Python context with native kernels: the entries need not share a calling convention, and without a
    ``layout`` none is named after one."""
    entry = {
        "create": "src/runtime.py:create",
        "dispatch": "libcell.so:dispatch",
        "combine": "libcell.so:combine",
    }
    abi = {"create": "python", "dispatch": "c", "combine": "c"}
    path = make_cell(
        tmp_path, files={"src/runtime.py": ""}, entry=entry, abi=abi, build="make -C src", layout=None
    )
    cell = kernels.load(path, tmp_path)
    assert cell.abis == abi and cell.entries == entry
    assert kernels.load(make_cell(tmp_path, "gemm/gfx950/single"), tmp_path).abis == {"entry": "python"}
    # one name still covers every entry
    entry = {"create": "src/runtime.py:create", "run": "src/entry.py:gemm_nt"}
    path = make_cell(tmp_path, "gemm/gfx950/two", files={"src/runtime.py": ""}, entry=entry, layout=None)
    assert kernels.load(path, tmp_path).abis == {"create": "python", "run": "python"}
    # an XLA FFI entry makes the Cell JAX's
    abi = {"create": "python", "dispatch": "xla_ffi", "combine": "xla_ffi"}
    entry = {
        "create": "src/runtime.py:create",
        "dispatch": "libcell.so:Dispatch",
        "combine": "libcell.so:Combine",
    }
    path = make_cell(
        tmp_path,
        "gemm/gfx950/ffi",
        files={"src/runtime.py": ""},
        entry=entry,
        abi=abi,
        build="make",
        layout=None,
    )
    with pytest.raises(CellError, match="abi xla_ffi is JAX's"):
        kernels.load(path, tmp_path)
    path = make_cell(
        tmp_path,
        "gemm/gfx950/ffi",
        files={"src/runtime.py": ""},
        entry=entry,
        abi=abi,
        build="make",
        frameworks=["jax"],
        layout=None,
    )
    assert kernels.load(path, tmp_path).frameworks == ["jax"]


def test_several_precisions(tmp_path):
    cell = kernels.load(make_cell(tmp_path, precision=["bf16", "fp16"]), tmp_path)
    assert cell.precisions == ["bf16", "fp16"]
    assert kernels.load(make_cell(tmp_path, "gemm/gfx950/one"), tmp_path).precisions == ["bf16"]


def test_covers_is_a_shape_prefilter(tmp_path):
    cell = kernels.load(make_cell(tmp_path), tmp_path)
    assert cell.covers({"m": 4096, "n": 4096, "k": 4096})
    assert not cell.covers("4096x4096x4096") and not cell.covers(None)


# ---- Cells that do not depend on the architecture ----


def test_a_generic_cell_lists_the_architectures_it_was_validated_on(tmp_path):
    path = make_cell(tmp_path, "gemm/generic/triton_persistent", archs=["gfx942", "gfx950"], backend="triton")
    cell = kernels.load(path, tmp_path)
    assert cell.kernel_id == "gemm/generic/triton_persistent"
    assert cell.module == "primus_turbo.kernels.gemm.generic.triton_persistent"
    assert cell.arch == "generic" and cell.archs == ["gfx942", "gfx950"]
    make_cell(tmp_path, "gemm/gfx950/exact_4096")
    make_cell(tmp_path, "gemm/gfx1250/wmma")
    assert kernels.load(tmp_path / "kernels/gemm/gfx950/exact_4096", tmp_path).archs == ["gfx950"]
    assert kernels.check(tmp_path) == []
    # asking for an architecture finds its own Cells and the generic ones validated on it
    ids = lambda arch: [c.kernel_id for c in kernels.discover(tmp_path, arch=arch)[0]]  # noqa: E731
    assert ids("gfx950") == ["gemm/generic/triton_persistent", "gemm/gfx950/exact_4096"]
    assert ids("gfx942") == ["gemm/generic/triton_persistent"]
    assert ids("gfx1250") == ["gemm/gfx1250/wmma"]
    assert ids("generic") == ["gemm/generic/triton_persistent"]
    assert kernels.by_id("gemm/generic/triton_persistent", tmp_path).name == "triton_persistent"
    # an invalid Cell of another architecture is not this query's error
    make_cell(tmp_path, "gemm/gfx1250/wmma", owner=None)
    assert kernels.discover(tmp_path, arch="gfx950")[1] == []
    assert kernels.discover(tmp_path, arch="gfx1250")[1] == ["kernels/gemm/gfx1250/wmma: missing owner"]


@pytest.mark.parametrize(
    "archs, message",
    [
        (None, "a generic Cell lists the gfx IDs it was validated on"),
        ([], "a generic Cell lists the gfx IDs it was validated on"),
        ("gfx950", "a generic Cell lists the gfx IDs it was validated on"),
        (["gfx950", "gfx950"], "a generic Cell lists the gfx IDs it was validated on"),
        (["gfx950", "generic"], "a generic Cell lists the gfx IDs it was validated on"),
        (["mi355x"], "a generic Cell lists the gfx IDs it was validated on"),
    ],
)
def test_a_generic_cell_without_valid_archs_is_rejected(tmp_path, archs, message):
    path = make_cell(tmp_path, "gemm/generic/triton_persistent", archs=archs)
    with pytest.raises(CellError) as error:
        kernels.load(path, tmp_path)
    assert message in str(error.value)


def test_generic_cells_are_isolated_like_the_others(tmp_path):
    make_cell(tmp_path, "gemm/generic/shared", archs=["gfx950"], files={"src/tiles.h": ""})
    use = "from primus_turbo.kernels.gemm.generic.shared.src import entry\n"
    make_cell(
        tmp_path, files={"src/entry.py": use, "src/k.cu": '#include "../../../generic/shared/src/tiles.h"\n'}
    )
    errors = kernels.check(tmp_path)
    assert len(errors) == 3, errors
    assert errors[-1].endswith("reaches into the Cell gemm/generic/shared")


# ---- Cells of one operator are comparable ----


def test_cells_of_one_operator_use_the_same_shape_fields(tmp_path):
    make_cell(tmp_path, "gemm/gfx942/a")
    make_cell(tmp_path, "gemm/gfx950/b", shapes=[{"m": [1, 8192], "n": 4096, "k": 4096}])
    make_cell(tmp_path, "attention/gfx950/c", shapes=[{"batch": 1, "heads": 32, "seq": 4096, "dim": 128}])
    assert kernels.check(tmp_path) == []
    make_cell(tmp_path, "gemm/gfx950/d", shapes=[{"rows": 4096, "cols": 4096, "inner": 4096}])
    make_cell(tmp_path, "gemm/generic/e", archs=["gfx950"], shapes=[{"m": 1, "n": 1}])
    assert kernels.check(tmp_path) == [
        "gemm/generic/e: shapes use the fields ['m', 'n'], but the Cells of operator gemm use "
        "['k', 'm', 'n'] (as gemm/gfx942/a)",
        "gemm/gfx950/d: shapes use the fields ['cols', 'inner', 'rows'], but the Cells of operator gemm use "
        "['k', 'm', 'n'] (as gemm/gfx942/a)",
    ]
    # two Cells that disagree: the later one by kernel ID is the one reported
    make_cell(tmp_path, "moe/gfx950/x", shapes=[{"tokens": 1, "experts": 8}])
    make_cell(tmp_path, "moe/gfx950/y", shapes=[{"tokens": 1, "groups": 8}])
    assert kernels.check(tmp_path)[-1].startswith("moe/gfx950/y: shapes use the fields ['groups', 'tokens']")


# ---- nothing under kernels/ escapes the checks ----


def _write(root, name, text=""):
    file = root / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text)
    return file


def test_a_cell_without_a_manifest_is_reported(tmp_path):
    make_cell(tmp_path)
    _write(tmp_path, "kernels/gemm/gfx950/no_manifest/src/entry.py", "import torch\n")
    _write(tmp_path, "kernels/attention/gfx1250/mla/src/k.cu", "")
    assert kernels.check(tmp_path) == [
        "kernels/attention/gfx1250/mla: has no manifest.yaml (every directory at this level is a Cell)",
        "kernels/gemm/gfx950/no_manifest: has no manifest.yaml (every directory at this level is a Cell)",
    ]
    assert main(["--root", str(tmp_path), "check"]) == 1


@pytest.mark.parametrize(
    "name, message",
    [
        ("kernels/gemm/gemm_kernel.py", "kernels/gemm/gemm_kernel.py: not inside a Cell"),
        ("kernels/gemm/__init__.py", "kernels/gemm/__init__.py: not inside a Cell"),
        ("kernels/gemm/Dispatch.py", "kernels/gemm/Dispatch.py: not inside a Cell"),
        ("kernels/gemm/gfx950/dispatch.py", "kernels/gemm/gfx950/dispatch.py: not inside a Cell"),
        ("kernels/gemm/gfx950/shared.h", "kernels/gemm/gfx950/shared.h: not inside a Cell"),
        ("kernels/gemm/gfx950/__init__.py", "kernels/gemm/gfx950/__init__.py: not inside a Cell"),
        ("kernels/gemm/gfx950/README.md", "kernels/gemm/gfx950/README.md: not inside a Cell"),
        ("kernels/gemm/NOTES.md", "kernels/gemm/NOTES.md: not inside a Cell"),
        (
            "kernels/gemm/flydsl/x/src/k.py",
            "kernels/gemm/flydsl/: the level below an operator is a gfx ID or",
        ),
        ("kernels/gemm/jax/x/src/k.py", "kernels/gemm/jax/: the level below an operator is a gfx ID or"),
        (
            "kernels/gemm/mi355x/x/src/k.py",
            "kernels/gemm/mi355x/: the level below an operator is a gfx ID or",
        ),
        ("kernels/gemm/generic/x/src/k.py", "kernels/gemm/generic/x: has no manifest.yaml"),
        ("kernels/Gemm-fp8/gfx950/x/src/k.py", "kernels/Gemm-fp8/: an operator directory is a lowercase"),
    ],
)
def test_kernel_source_at_an_illegal_level_is_reported(tmp_path, name, message):
    make_cell(tmp_path)
    _write(tmp_path, name)
    errors = kernels.check(tmp_path)
    assert errors and errors[0].startswith(message), errors


@pytest.mark.parametrize(
    "line, imported",
    [
        ("from primus_turbo.pytorch.core.utils import is_gfx950", "primus_turbo.pytorch.core.utils"),
        ("    import primus_turbo.pytorch  # in a function too", "primus_turbo.pytorch"),
        ("from primus_turbo import jax", "primus_turbo.jax"),
        ("from ...pytorch.ops import gemm", "primus_turbo.pytorch.ops"),
    ],
)
def test_the_dispatch_of_an_operator_imports_no_front_end(tmp_path, line, imported):
    make_cell(tmp_path)
    source = "import torch\n\nfrom primus_turbo.common.backend import BackendType\n"
    for name in (
        "kernels/grouped_gemm/dispatch.py",
        "kernels/grouped_gemm/dispatch_fp8.py",
        "kernels/_dispatch_cells.py",
    ):
        _write(tmp_path, name, source)
    assert kernels.check(tmp_path) == []
    listed = _cell.package_files(tmp_path)
    assert {"kernels/grouped_gemm/dispatch.py", "kernels/grouped_gemm/dispatch_fp8.py"} <= set(listed)

    body = f"def f():\n{line}\n" if line.startswith(" ") else f"{line}\n"
    _write(tmp_path, "kernels/grouped_gemm/dispatch_fp8.py", body)
    assert kernels.check(tmp_path) == [
        f"kernels/grouped_gemm/dispatch_fp8.py: imports {imported}: an operator's dispatch imports no front end"
    ]


def test_a_function_the_manifest_names_must_be_in_its_file(tmp_path):
    source = "class K:\n    def run(self): pass\n\n\ndef supports(request): return True\n"
    make_cell(
        tmp_path,
        files={"src/entry.py": source},
        entry="src/entry.py:run",
        layout=["NT", "NN"],
        supports="src/entry.py:supports",
        explain="src/entry.py:explain",
    )
    label = "gemm/gfx950/exact_4096"
    assert kernels.check(tmp_path) == [
        f"{label}: entry entry: src/entry.py defines no function run",
        f"{label}: explain: src/entry.py defines no function explain",
    ]


def test_the_parameters_of_an_entry_are_read_from_its_source(tmp_path):
    source = "def gemm_nt(a, /, b, out, *rest, accumulate=False, **more): pass\n"
    cell = kernels.load(make_cell(tmp_path, files={"src/entry.py": source}), tmp_path)
    assert _cell.entry_signature(cell, "entry") == (["a", "b", "out", "*rest"], ["accumulate", "**more"])
    assert _cell.function_signature(cell.path / "src/entry.py", "gemm_nn") is None
    assert _cell.function_signature(cell.path / "src/none.py", "gemm_nt") is None


OPERANDS = 'OPERANDS = ("a", "b", "out")\nTAKES = {"write": ("overwrite", "add"), "out": ("same", "fp32")}\n'


def test_a_harness_that_states_its_operands_names_the_one_entry(tmp_path):
    """``run``: the operands by position, then by keyword the layout of a Cell of several and the fields it takes more
    than the default of; ``out`` is an operand, so not an argument."""
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", HARNESS + OPERANDS)

    def cell(name, source, **changes):
        changes = {"entry": "src/entry.py:run", **changes}
        return make_cell(tmp_path, f"gemm/gfx950/{name}", files={"src/entry.py": source}, **changes)

    adds = {"takes": {"write": ["overwrite", "add"], "out": ["same", "fp32"]}}
    cell("one", "def run(a, b, out): pass\n")
    cell("two", "def run(a, b, out, *, layout): pass\n", layout=["NT", "NN"])
    cell("adds", "def run(a, b, out, *, write='overwrite'): pass\n", **adds)
    assert kernels.check(tmp_path) == []
    cell("renamed", "def run(x, y, out): pass\n")
    cell("no_layout", "def run(a, b, out): pass\n", layout=["NT", "NN"])
    cell("no_write", "def run(a, b, out): pass\n", **adds)
    cell(
        "more", "def run(a, b, out, *, write='overwrite'): pass\n"
    )  # an argument for a form it does not claim
    cell("other_name", "def gemm(a, b, out): pass\n", entry="src/entry.py:gemm")
    two = {"nt": "src/entry.py:run", "nn": "src/entry.py:run"}
    cell("per_layout", "def run(a, b, out): pass\n", layout=["NT", "NN"], entry=two)
    errors = {e.split(":")[0].split("/")[-1]: e for e in kernels.check(tmp_path)}
    where = "as kernels/gemm/_harness/gemm.py and the manifest say"
    assert errors.pop("renamed").endswith(f"the entry is run(a, b, out) {where}, not run(x, y, out)")
    assert errors.pop("no_layout").endswith(
        f"the entry is run(a, b, out, *, layout) {where}, not run(a, b, out)"
    )
    assert errors.pop("no_write").endswith(
        f"the entry is run(a, b, out, *, write) {where}, not run(a, b, out)"
    )
    assert errors.pop("more").endswith(f"the entry is run(a, b, out) {where}, not run(a, b, out, *, write)")
    assert errors.pop("other_name").endswith(f"the entry is run(a, b, out) {where}, not gemm(a, b, out)")
    assert "a Python Cell has one entry for all its layouts" in errors.pop("per_layout")
    assert errors == {}


@pytest.mark.parametrize(
    "name, message",
    [
        ("common/hip/x/x_kernelgfx950.cu", "a gfx ID is a whole part of a name"),
        ("common/hip/x/x-gfx950.cu", "a gfx ID is a whole part of a name"),
        ("common/hip/x/GFX950/x.cu", "a gfx ID is a whole part of a name"),
        ("common/hip/x/x_mi355x.cu", "name an architecture by its gfx ID"),
        ("common/hip/x/MI455/x.cu", "name an architecture by its gfx ID"),
        ("common/hip/x/gfx950_x/x.cu", "the code of one architecture goes in a directory"),
        ("common/flydsl/x/x_gfx1250.py", "the code of one architecture goes in a directory"),
        (
            "kernels/gemm/gfx950/exact_4096/src/x_gfx950.py",
            "the code of one architecture goes in a directory",
        ),
        ("kernels/gemm/gfx950/exact_4096/src/xgfx950.cuh", "a gfx ID is a whole part of a name"),
    ],
)
def test_a_name_that_misspells_an_architecture_is_reported(tmp_path, name, message):
    make_cell(tmp_path)
    _write(tmp_path, name)
    errors = kernels.check(tmp_path)
    assert len(errors) == 1 and message in errors[0], errors
    assert name.startswith(errors[0].split(":")[0]), errors


def test_the_names_the_build_reads_an_architecture_from_are_not_reported(tmp_path):
    make_cell(tmp_path)
    for name in ("hip/x/x_gfx950.cu", "hip/x/gfx950/x.cu", "flydsl/x/gfx1250/__init__.py", "flydsl/x/mix.py"):
        _write(tmp_path, f"common/{name}")
    _write(tmp_path, "kernels/gemm/gfx950/exact_4096/src/arch_gfx950.cuh")
    _write(tmp_path, "common/hip/x/__pycache__/x_gfx950.cpython-312.pyc")
    assert kernels.check(tmp_path) == []


def test_the_package_files_and_caches_are_not_kernels(tmp_path):
    make_cell(tmp_path)
    for name in ("__init__.py", "_cell.py", "__main__.py", "README.md"):
        _write(tmp_path, f"kernels/{name}")
    # what a removed Cell or a branch switch leaves behind
    _write(tmp_path, "kernels/gemm/gfx950/removed/src/__pycache__/entry.cpython-312.pyc")
    _write(tmp_path, "kernels/attention/__pycache__/x.pyc")
    _write(tmp_path, "kernels/gemm/gfx950/.pytest_cache/README.md")
    _write(tmp_path, "kernels/gemm/README.md")  # a family's README
    (tmp_path / "kernels" / "moe" / "gfx942" / "empty").mkdir(parents=True)
    assert kernels.check(tmp_path) == []


# ---- src, tests and benchmark ----

_OTHER = "primus_turbo.kernels.gemm.gfx950.other.src.entry"


def test_tests_and_benchmarks_may_use_other_cells_but_src_may_not(tmp_path):
    make_cell(tmp_path, "gemm/gfx950/other")
    use = f"from {_OTHER} import gemm_nt as baseline\nfrom primus_turbo import kernels\n"
    files = {
        "tests/test_correctness.py": use,
        "tests/helpers/reference.py": use,
        "benchmark/bench.py": use,
        "bench_multi_gpu.py": use,  # outside benchmark/, listed as a benchmark
    }
    make_cell(tmp_path, files=files, benchmarks=["benchmark/bench.py", "bench_multi_gpu.py"])
    assert kernels.check(tmp_path) == []
    # the same import in the implementation, or in a file that is neither a test nor a benchmark
    for name in ("src/entry.py", "src/sub/helper.py", "setup_runtime.py"):
        make_cell(tmp_path, "gemm/gfx950/third", files={name: f"import {_OTHER}\n"})
        errors = kernels.check(tmp_path)
        assert len(errors) == 1 and errors[0].startswith(f"kernels/gemm/gfx950/third/{name}: imports "), (
            errors
        )
        (tmp_path / "kernels/gemm/gfx950/third" / name).write_text("")
    # tests and benchmarks name other Cells by their package, not by a relative path out of the Cell
    make_cell(
        tmp_path, "gemm/gfx950/third", files={"tests/test_correctness.py": "from ...other.src import entry\n"}
    )
    assert kernels.check(tmp_path) == [
        "kernels/gemm/gfx950/third/tests/test_correctness.py: a relative import that leaves the Cell"
    ]


def test_role_of_a_file():
    manifest = {"tests": ["check_me.py"], "benchmarks": ["bench_multi_gpu.py"]}
    assert _cell.role_of("src/entry.py", manifest) == "src"
    assert _cell.role_of("build.py", manifest) == "src"
    assert _cell.role_of("tests/helpers/reference.py", manifest) == "tests"
    assert _cell.role_of("check_me.py", manifest) == "tests"
    assert _cell.role_of("benchmark/bench.py", manifest) == "benchmark"
    assert _cell.role_of("bench_multi_gpu.py", manifest) == "benchmark"


# ---- native sources ----


def _include_errors(tmp_path, source, name="src/k.cu", **changes):
    make_cell(tmp_path, "gemm/gfx950/other", files={"src/tiles.h": ""})
    make_cell(tmp_path, files={name: source, "src/local.h": "", "src/detail/inner.h": ""}, **changes)
    return kernels.check(tmp_path)


@pytest.mark.parametrize(
    "include",
    [
        '#include "../../other/src/tiles.h"',
        '  #  include "../../../gfx950/other/src/tiles.h"',
        '#include "primus_turbo/kernels/gemm/gfx950/other/src/tiles.h"',
        "#include <primus_turbo/kernels/gemm/gfx950/other/src/tiles.h>",
        '#include "kernels/gemm/gfx950/other/src/tiles.h"',
    ],
)
def test_a_native_source_never_includes_another_cell(tmp_path, include):
    errors = _include_errors(tmp_path, include + "\n")
    assert len(errors) == 1, errors
    assert errors[0].startswith("kernels/gemm/gfx950/exact_4096/src/k.cu: #include ")
    assert errors[0].endswith("reaches into the Cell gemm/gfx950/other")


def test_native_includes_that_are_allowed(tmp_path):
    source = (
        '#include "local.h"\n#include "detail/inner.h"\n#include "../src/local.h"\n'
        '#include "primus_turbo/kernels/gemm/gfx950/exact_4096/src/local.h"\n'
        "#include <hip/hip_runtime.h>\n#include <vector>\n"
        '#include "primus_turbo/common.h"\n#include "ck_tile/core.hpp"\n'
        '// #include "../../other/src/tiles.h" is only mentioned\n'
    )
    assert _include_errors(tmp_path, source) == []
    # a test or a benchmark may build against another Cell to compare with it
    assert _include_errors(tmp_path, '#include "../../other/src/tiles.h"\n', name="tests/compare.cpp") == []
    assert _include_errors(tmp_path, '#include "../../other/src/tiles.h"\n', name="benchmark/bench.cpp") == []


def test_a_relative_include_does_not_leave_the_cell(tmp_path):
    errors = _include_errors(tmp_path, '#include "../../../../../csrc/include/primus_turbo/common.h"\n')
    assert len(errors) == 1 and "leaves the Cell (reach external headers through an include path" in errors[0]


def test_native_use_of_common_components(tmp_path):
    make_component(tmp_path, "hip/mfma", files={"mfma.h": ""})
    by_path = '#include "primus_turbo/common/hip/mfma/mfma.h"\n'
    relative = '#include "../../../../common/hip/mfma/mfma.h"\n'
    undeclared = [
        "kernels/gemm/gfx950/exact_4096/src/k.cu: uses common/hip/mfma without declaring it in common_deps"
    ]
    assert _include_errors(tmp_path, by_path) == undeclared
    assert _include_errors(tmp_path, relative) == undeclared
    declared = {
        "common_deps": ["hip/mfma"],
        "frameworks": ["independent"],
        "abi": "c",
        "entry": "libcell.so:gemm_nt",
        "build": "hipcc -shared --offload-arch=gfx950 -I$COMMON/hip/mfma -I${COMMON}/hip/mfma/detail "
        "-I$ROCM_PATH/include src/k.cu -lhipblaslt -o $OUT/libcell.so",
    }
    assert _include_errors(tmp_path, by_path + relative, **declared) == []
    # a component's native code does not reach into a Cell either
    make_component(
        tmp_path, "hip/mfma", files={"mfma.h": '#include "../../../kernels/gemm/gfx950/other/src/tiles.h"\n'}
    )
    assert kernels.check(tmp_path) == [
        'common/hip/mfma/mfma.h: #include "../../../kernels/gemm/gfx950/other/src/tiles.h" reaches into the '
        "Cell gemm/gfx950/other"
    ]


# ---- component cycles ----


def test_component_dependency_cycles_are_reported(tmp_path):
    make_component(tmp_path, "flydsl/a", common_deps=["flydsl/b"])
    make_component(tmp_path, "flydsl/b", common_deps=["flydsl/c"])
    make_component(tmp_path, "flydsl/c", common_deps=["flydsl/a"])
    make_component(tmp_path, "hip/self", common_deps=["hip/self"])
    make_component(tmp_path, "hip/leaf")
    make_component(tmp_path, "hip/user", common_deps=["hip/leaf", "flydsl/a"])
    assert kernels.check(tmp_path) == [
        "common_deps cycle: flydsl/a -> flydsl/b -> flydsl/c -> flydsl/a",
        "common_deps cycle: hip/self -> hip/self",
    ]
    make_component(tmp_path, "flydsl/c")
    make_component(tmp_path, "hip/self", common_deps=["hip/gone"])
    assert kernels.check(tmp_path) == ["common/hip/self: common_deps: common/hip/gone is not a component"]


# ---- damaged files are errors, not exceptions ----

_GARBAGE = bytes(range(256)) * 4


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("manifest.yaml", _GARBAGE, "kernels/gemm/gfx950/exact_4096: cannot read manifest.yaml"),
        ("manifest.yaml", b"", "kernels/gemm/gfx950/exact_4096: manifest must be a mapping"),
        ("manifest.yaml", b"operator: gemm\n  arch: [\n", "cannot read manifest.yaml"),
        ("manifest.yaml", b"when: 2026-99-99\n", "kernels/gemm/gfx950/exact_4096: "),
        ("manifest.yaml", b"1: gemm\n[a, b]: c\n? {x: y}\n: z\n", "kernels/gemm/gfx950/exact_4096: "),
        ("manifest.yaml", b"&a [*a]\n", "kernels/gemm/gfx950/exact_4096: "),
        ("manifest.yaml", b"!!python/object/apply:os.system ['true']\n", "cannot read manifest.yaml"),
        ("results.jsonl", _GARBAGE, "gemm/gfx950/exact_4096: results.jsonl cannot be read"),
        (
            "results.jsonl",
            b'{"kind": "bench"\n',
            "gemm/gfx950/exact_4096: results.jsonl line 1 is not a JSON",
        ),
        ("results.jsonl", b"[" * 100000, "gemm/gfx950/exact_4096: results.jsonl line 1 is not a JSON"),
        ("src/entry.py", _GARBAGE, "kernels/gemm/gfx950/exact_4096/src/entry.py: cannot be parsed"),
        ("src/entry.py", b"def f(:\n", "kernels/gemm/gfx950/exact_4096/src/entry.py: cannot be parsed"),
        ("src/entry.py", b"x = 1\x00\n", "kernels/gemm/gfx950/exact_4096/src/entry.py: cannot be parsed"),
    ],
    ids=lambda v: None if isinstance(v, bytes) or " " in str(v) else v,
)
def test_damaged_files_are_reported_as_errors(tmp_path, capsys, name, content, message):
    path = make_cell(tmp_path)
    make_cell(tmp_path, "gemm/gfx950/intact")
    (path / name).write_bytes(content)
    errors = kernels.check(tmp_path)  # does not raise
    assert len(errors) == 1 and message in errors[0], errors
    assert "\n" not in errors[0]
    assert main(["--root", str(tmp_path), "check"]) == 1
    valid = 1 if name == "manifest.yaml" else 2  # a damaged source or record leaves the manifest valid
    assert f"{valid} valid Cell(s), 0 component(s), 1 error(s)" in capsys.readouterr().out
    assert main(["--root", str(tmp_path), "list", "--json"]) in (0, 1)


def test_damaged_component_metadata_is_reported(tmp_path):
    base = make_component(tmp_path)
    (base / "component.yaml").write_bytes(_GARBAGE)
    make_cell(tmp_path, common_deps=["flydsl/buffer_ops"])
    errors = kernels.check(tmp_path)
    assert len(errors) == 2 and all(
        "common/flydsl/buffer_ops: cannot read component.yaml" in e for e in errors
    )
    (base / "component.yaml").write_text("- owner\n")
    assert "common/flydsl/buffer_ops: component.yaml must be a mapping" in kernels.check(tmp_path)


def test_values_of_the_wrong_type_are_reported(tmp_path):
    """Every key given a value of every wrong kind: errors, never an exception."""
    wrong = [None, 0, 1.5, True, "", "x", [], [1], [[1]], [None], {}, {"a": 1}, {1: 2}, [{"a": [1, 2, 3]}]]
    for key in (*_cell.REQUIRED, *_cell.OPTIONAL):
        for value in wrong:
            path = tmp_path / "kernels" / "gemm" / "gfx950" / "exact_4096"
            make_cell(tmp_path)
            manifest = yaml.safe_load((path / "manifest.yaml").read_text())
            manifest[key] = value
            (path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
            for error in kernels.check(tmp_path):
                assert error.startswith(("kernels/gemm/gfx950/exact_4096", "gemm/gfx950/exact_4096")), error


# ---- the command line ----


def test_command_line(tmp_path, capsys):
    make_cell(tmp_path)
    make_cell(tmp_path, "gemm/gfx942/general", shapes=[{"m": [1, 65536], "n": [1, 65536], "k": [1, 65536]}])
    assert main(["--root", str(tmp_path), "check"]) == 0
    assert "2 valid Cell(s), 0 component(s), 0 error(s)" in capsys.readouterr().out
    assert main(["--root", str(tmp_path), "list", "--arch", "gfx942"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "gemm/gfx942/general  backend=hip precision=bf16 layout=NT frameworks=pytorch "
        "owner=llm-team status=active\n    shapes (prefilter): k=1..65536 m=1..65536 n=1..65536\n"
        "    entry: src/entry.py:gemm_nt (abi python)\n"
    )
    assert "m=1..65536" in out and "exact_4096" not in out
    make_cell(tmp_path, "gemm/generic/portable", archs=["gfx942", "gfx950"], precision=["bf16", "fp16"])
    assert main(["--root", str(tmp_path), "list", "--arch", "gfx942", "--operator", "gemm"]) == 0
    assert (
        "gemm/generic/portable archs=gfx942,gfx950  backend=hip precision=bf16,fp16 "
        in capsys.readouterr().out
    )
    assert main(["--root", str(tmp_path), "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [c["kernel_id"] for c in listed] == [
        "gemm/generic/portable",
        "gemm/gfx942/general",
        "gemm/gfx950/exact_4096",
    ]
    assert listed[0]["archs"] == ["gfx942", "gfx950"] and listed[0]["precision"] == ["bf16", "fp16"]
    make_cell(tmp_path, "gemm/gfx950/bad", owner=None)
    assert main(["--root", str(tmp_path), "check"]) == 1
    assert "kernels/gemm/gfx950/bad: missing owner" in capsys.readouterr().err
    assert main(["--root", str(tmp_path), "list"]) == 1


# ---- the repository itself ----


def test_the_repository_satisfies_the_contract():
    assert kernels.check() == []
    assert _cell.PACKAGE_ROOT == _PKG_DIR


_BLOCKED = ("torch", "triton", "flydsl", "jax", "numpy", "aiter")

_CHILD = """
import importlib.abc, sys

BLOCKED = {blocked!r}

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{{name}} is blocked in this test")

sys.meta_path.insert(0, Block())
import primus_turbo.kernels as kernels
{body}
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED or m.startswith("primus_turbo.pytorch"))
assert not loaded, loaded
print("ok")
"""


def _run_child(body, blocked=_BLOCKED):
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(_PKG_DIR.parent), os.environ.get("PYTHONPATH", "")])
    )
    env["HIP_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"] = ""  # no GPU for the child at all
    code = _CHILD.format(blocked=blocked, body=body)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_the_foundation_needs_no_gpu_and_no_kernel_backend(tmp_path):
    """In a process that sees no GPU and cannot import torch, Triton, FlyDSL, JAX or numpy: the
    package imports, and Cells are discovered and checked."""
    make_cell(tmp_path, files={"src/entry.py": "import torch\nimport triton\nimport flydsl\n"})
    body = (
        f"root = {str(tmp_path)!r}\n"
        "assert kernels.check() == [] and kernels.check(root) == []\n"
        "assert [c.kernel_id for c in kernels.discover(root)[0]] == ['gemm/gfx950/exact_4096']\n"
        "from primus_turbo.kernels.__main__ import main\n"
        "assert main(['--root', root, 'check']) == 0\n"
    )
    result = _run_child(body)
    assert result.returncode == 0 and result.stdout.endswith("ok\n"), result.stderr


def test_importing_the_foundation_needs_no_yaml(tmp_path):
    """PyYAML is needed to read a manifest, not to import the package; without it the error says so."""
    path = make_cell(tmp_path)
    body = (
        "try:\n"
        f"    kernels.load({str(path)!r}, {str(tmp_path)!r})\n"
        "except kernels.CellError as e:\n"
        "    assert 'needs PyYAML' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('loaded without yaml')\n"
        "assert 'yaml' not in sys.modules\n"
    )
    result = _run_child(body, blocked=(*_BLOCKED, "yaml"))
    assert result.returncode == 0 and result.stdout.endswith("ok\n"), result.stderr


# ---- the operator harnesses and the records ----


def test_importing_a_harness_needs_no_gpu_and_no_framework():
    """The harness modules import, and the checker reads the real one, where torch cannot be imported."""
    body = (
        "from primus_turbo.kernels import _records\n"
        "from primus_turbo.kernels.gemm._harness import gemm\n"
        "assert gemm.FIELDS == ('m', 'n', 'k') and gemm.flops({'m': 2, 'n': 3, 'k': 5}) == 60\n"
        "from primus_turbo.kernels import _cell\n"
        "constants, error = _cell.harness_constants(_cell.PACKAGE_ROOT, 'gemm', 'gemm')\n"
        "assert error is None, error\n"
        "assert constants['FIELDS'] == list(gemm.FIELDS) and constants['LAYOUTS'] == list(gemm.LAYOUTS)\n"
        "assert constants['PRECISIONS'] == list(gemm.PRECISIONS) and constants['OPERANDS'] == list(gemm.OPERANDS)\n"
        "assert constants['TAKES'] == {f: list(v) for f, v in gemm.TAKES.items()}\n"
        "assert constants['REQUIRED'] == [dict(zip(gemm.FIELDS, s)) for s in gemm.REQUIRED]\n"
        "assert set(gemm.TOLERANCE) == set(gemm.PRECISIONS)\n"
    )
    result = _run_child(body)
    assert result.returncode == 0 and result.stdout.endswith("ok\n"), result.stderr


def test_records_are_appended_with_the_hash_of_the_source_they_measured(tmp_path):
    from primus_turbo.kernels import _records as records

    path = make_cell(tmp_path)
    before = records.source_hash(path)
    assert before == records.source_hash(path) and len(before) == 64
    environment = {"gpu": "a GPU", "arch": "gfx950"}
    shape = {"m": 4096, "n": 4096, "k": 4096}
    first = records.append(path, "validate", "gemm/gfx950/exact_4096", shape, {"status": "pass"}, environment)
    assert set(records.REQUIRED) <= set(first) and first["source"] == before
    (path / "tests/test_correctness.py").write_text("# tests are not the implementation\n")
    (path / "results.jsonl").touch()
    assert records.source_hash(path) == before
    (path / "src/entry.py").write_text("def gemm_nt(a, b, out):\n    pass\n")
    second = records.append(
        path, "bench", "gemm/gfx950/exact_4096", shape, {"cell": {"median_ns": 5}}, environment, protocol="p"
    )
    assert second["source"] != before and second["protocol"] == "p"
    written = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
    assert written == [first, second]  # appended, the earlier record untouched
    assert kernels.check(tmp_path) == []
    with pytest.raises(ValueError, match="kind must be one of"):
        records.append(path, "guess", "gemm/gfx950/exact_4096", shape, {}, environment)


def test_the_source_hash_covers_the_components_a_cell_uses(tmp_path):
    from primus_turbo.kernels import _records as records

    plain = make_cell(tmp_path, "gemm/gfx950/plain")
    without = records.source_hash(plain)
    make_component(tmp_path, "flydsl/layout", files={"layout.py": "A = 1\n"})
    component = make_component(tmp_path, common_deps=["flydsl/layout"])
    make_component(tmp_path, "flydsl/unused")
    assert records.source_hash(plain) == without  # a Cell without components is unaffected by them
    path = make_cell(tmp_path, common_deps=["flydsl/buffer_ops"])
    before = records.source_hash(path)
    assert before == records.source_hash(path, tmp_path)
    (tmp_path / "common/flydsl/unused/buffer_ops.py").write_text("B = 2\n")
    assert records.source_hash(path) == before
    (component / "buffer_ops.py").write_text("def buffer_load():\n    pass\n")
    direct = records.source_hash(path)
    assert direct != before
    (tmp_path / "common/flydsl/layout/layout.py").write_text("A = 2\n")  # used through buffer_ops
    assert records.source_hash(path) not in (before, direct)
    assert records.source_hash(plain) == without
    assert kernels.check(tmp_path) == []


def test_the_source_hash_is_of_what_a_cell_runs_and_claims(tmp_path):
    """The parts of a manifest that describe a Cell are not in the hash, those that declare it are."""
    from primus_turbo.kernels import _records as records

    def of(**keys):
        return records.source_hash(make_cell(tmp_path, **{"description": "A Cell.", **keys}))

    before = of()
    assert of(description="Another text.") == before
    assert of(owner="another-team") == before
    assert of(shapes=[{"m": 4096, "n": 4096, "k": [1, 4096]}]) != before
    assert of(contract="gemm_nt(a, b, out) -> None, another contract") != before
    path = make_cell(tmp_path, description="A Cell.")
    (path / "src/LICENSE").write_text("a license\n")
    (path / "src/README.md").write_text("notes\n")
    assert records.source_hash(path) == before
    (path / "src/table.json").write_text("{}\n")
    assert records.source_hash(path) != before


def test_a_compile_unit_of_a_component_counts_for_the_cells_that_build_it(tmp_path):
    """``sources`` of a component are built into the package's library. A Cell that includes the headers beside
    them keeps its records when one changes; a Cell whose build names one, or a unit that names it, does not."""
    from primus_turbo.kernels import _records as records

    files = {
        "matmul.h": "int matmul();\n",
        "launch.cu": '#include "matmul.h"\n',
        "factory.cu": '#include "deep.cu"\n',
        "table.cu": "int t;\n",
        "deep.cu": "int d;\n",
        "all/a.cu": "int a;\n",
    }
    sources = ["launch.cu", "factory.cu", "table.cu", "deep.cu", "all/*.cu"]
    component = make_component(tmp_path, "hip/lib", files=files, sources=sources)

    def cell(name, script):
        code = {"src/gemm.cu": '#include "matmul.h"\n// not table.cu\n', "src/build.sh": script}
        return make_cell(tmp_path, f"gemm/gfx950/{name}", common_deps=["hip/lib"], files=code)

    cells = {
        "header": cell("header", "# launch.cu is not built here\nhipcc src/gemm.cu\n"),
        "named": cell("named", 'hipcc src/gemm.cu "$COMMON/hip/lib/factory.cu"\n'),
        "pattern": cell("pattern", 'hipcc src/gemm.cu "$COMMON"/hip/lib/all/*.cu\n'),
    }

    def stale_after(file):
        before = {name: records.source_hash(path) for name, path in cells.items()}
        (component / file).write_text((component / file).read_text() + "int more;\n")
        return {name for name, path in cells.items() if records.source_hash(path) != before[name]}

    assert stale_after("matmul.h") == {"header", "named", "pattern"}
    # a pattern may name any of them: the hash does not guess
    assert stale_after("factory.cu") == {"named", "pattern"} == stale_after("deep.cu")
    assert stale_after("all/a.cu") == {"pattern"} == stale_after("launch.cu")


SAME = {
    ".py": [
        ("x = 1  # one\n", "# a remark\n\nx = 1\n"),
        ('"""A module."""\nx = 1\n', "x = 1\n"),
        ("def f(a, b):\n    'Adds.'\n    return a + b\n", "def f(a, b):\n  return a + b\n"),
        ("x = [1,\n     2]\n", "x = [1, 2]\n"),
        ("x = 1 + \\\n    2\n", "x = 1 + 2\n"),
    ],
    ".cu": [
        ("int f(int a) { return a + 1; }  // one\n", "/* f */\nint f(int a)\n{\n    return a+1;\n}\n"),
        ("#define A  1 // one\nint a;\n", "#define A 1\n\n\nint a;\n"),
        ("#define F(x) \\\n    (x)\n", "#define F(x) (x)\n"),
        ("int a; // it's\nint b;\n", "int a;\nint b;\n"),
    ],
    ".sh": [("#!/bin/bash\n# it's a build\n\nhipcc a.cu\n", "hipcc a.cu\n")],
}
DIFFERENT = {
    ".py": [
        ("x = 1\n", "x = 2\n"),
        ("x = '# a'\n", "x = '# b'\n"),
        ("if a:\n    b()\nc()\n", "if a:\n    b()\n    c()\n"),
        ("import a\nimport b\n", "import b\nimport a\n"),
        ("f'{g()}'\n", "\n"),
        ("x = f'{a}  {b}'\n", "x = f'{a} {b}'\n"),
        ("x = f'{a}'\n", "x = f'{b}'\n"),
        ("x = f\"{a['# k']}\"\n", "x = f\"{a['# j']}\"\n"),
        ("x = 'a'\n'b'\n", "x = 'a' 'b'\n"),
        ("def f(:\n", "def f(:  # not Python\n"),
    ],
    ".cu": [
        ("int a = b + ++c;\n", "int a = b++ + c;\n"),
        ('auto s = "// a";\n', 'auto s = "// b";\n'),
        ('auto s = R"(\n// a\n)";\n', 'auto s = R"(\n// b\n)";\n'),
        ("#define F(x) x\n", "#define F (x) x\n"),
        ("#define A 1\nint a;\n", "#define A 1 int a;\n"),
        ('#include "a.h"\n#include "b.h"\n', '#include "b.h"\n#include "a.h"\n'),
        ("int a = 1'000; // x\nint b = 'c';\n", "int a = 1'000;\nint b = 'd';\n"),
    ],
    ".sh": [
        ("cat <<E\n# a\nE\n", "cat <<E\n# b\nE\n"),
        ("echo '\n# a\n'\n", "echo '\n# b\n'\n"),
        ("a \\\n# b\nc\n", "a \\\nc\n"),
    ],
    ".json": [("{}\n", "{ }\n")],
}


def _codes(tmp_path, suffix, texts):
    from primus_turbo.kernels import _code

    path, codes = tmp_path / f"file{suffix}", []
    for text in texts:
        path.write_text(text)
        codes.append(_code.code(path))
    return codes


@pytest.mark.parametrize("suffix, one, other", [(s, *pair) for s, pairs in SAME.items() for pair in pairs])
def test_text_for_a_reader_is_not_code(tmp_path, suffix, one, other):
    one, other = _codes(tmp_path, suffix, (one, other))
    assert one == other


@pytest.mark.parametrize(
    "suffix, one, other", [(s, *pair) for s, pairs in DIFFERENT.items() for pair in pairs]
)
def test_what_may_have_an_effect_is_code(tmp_path, suffix, one, other):
    one, other = _codes(tmp_path, suffix, (one, other))
    assert one != other


def test_the_cells_of_the_repository_are_valid():
    """Whatever Cells the repository holds pass the check; this is what the pre-commit hook runs."""
    assert kernels.check() == []


# ---- several layouts, the build tool -----------------------------------------------------------

import primus_turbo.common.envs as envs  # noqa: E402
from primus_turbo.kernels import BuildError, _build  # noqa: E402

LAYOUT_ENTRIES = {
    "nt": "src/entry.py:gemm_nt",
    "nn": "src/entry.py:gemm_nt",
    "tn": "src/entry.py:gemm_nt",
}
NATIVE = {"abi": "c", "frameworks": ["independent"], "build": ['touch "$OUT/libk.so"']}
NATIVE_ENTRIES = {"nt": "libk.so:gemm_nt", "nn": "libk.so:gemm_nn", "tn": "libk.so:gemm_tn"}


def test_a_cell_of_several_layouts_has_one_python_entry_or_a_symbol_for_each(tmp_path):
    cell = kernels.load(make_cell(tmp_path, layout=["NT", "NN", "TN"]), tmp_path)
    assert cell.layouts == ["NT", "NN", "TN"] and list(cell.entries) == ["entry"]
    native = make_cell(
        tmp_path, "gemm/gfx950/native", layout=["NT", "NN", "TN"], entry=NATIVE_ENTRIES, **NATIVE
    )
    assert sorted(kernels.load(native, tmp_path).entries) == ["nn", "nt", "tn"]
    assert kernels.load(make_cell(tmp_path, "gemm/gfx950/one"), tmp_path).layouts == ["NT"]
    assert kernels.load(make_cell(tmp_path, "gemm/gfx950/none", layout=None), tmp_path).layouts == []


@pytest.mark.parametrize(
    "changes",
    [
        {"layout": ["NT", "NN"], "entry": LAYOUT_ENTRIES},  # a Python entry per layout
        {"layout": ["NT", "NN"], "entry": "libk.so:gemm", **NATIVE},  # one native symbol for two layouts
        {"layout": ["NT", "NN"], "entry": {"nt": "libk.so:gemm_nt", "tn": "libk.so:gemm_tn"}, **NATIVE},
        {"layout": ["NT", "NT"]},
        {"layout": ["NT"]},  # one layout is a name, not a list
        {"layout": "NT", "entry": {"dense": "src/entry.py:gemm_nt", "dense_into": "src/entry.py:gemm_nt"}},
        {"layout": []},
        {"layout": ["N T", "NN"]},
    ],
)
def test_layouts_and_entries_that_do_not_match_are_rejected(tmp_path, changes):
    with pytest.raises(CellError, match="layout"):
        kernels.load(make_cell(tmp_path, **changes), tmp_path)


def _native_cell(root, build, name="built", **changes):
    files = {"src/k.c": "int answer(void) { return 42; }\n"}
    changes = {"abi": "c", "entry": "libk.so:answer", "build": build, **changes}
    return kernels.load(make_cell(root, f"gemm/gfx950/{name}", files=files, **changes), root)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(_build.CACHE_ENV, str(tmp_path / "cache"))
    envs.reset_cache(_build.CACHE_ENV)
    yield tmp_path / "cache"
    envs.reset_cache(_build.CACHE_ENV)


def test_build_runs_in_the_cell_and_is_cached_by_source(tmp_path, cache):
    counter = tmp_path / "runs"
    cell = _native_cell(
        tmp_path, [f"echo run >> {counter}", 'cp src/k.c "$OUT/copy.c"', 'echo "$ARCH_FLAGS" > "$OUT/arch"']
    )
    assert _build.built(cell) is None
    out = _build.build(cell)
    assert out.is_relative_to(cache / "gemm" / "gfx950" / "built") and _build.built(cell) == out
    assert (out / "copy.c").read_text() == "int answer(void) { return 42; }\n"
    assert (out / "arch").read_text().strip() == "--offload-arch=gfx950"
    info = json.loads((out / _build.INFO).read_text())
    assert info["kernel"] == "gemm/gfx950/built" and info["source"] == _build.source_hash(cell)
    assert _build.build(cell) == out and counter.read_text().count("run") == 1  # cached
    forced = _build.build(cell, force=True)  # another directory, and the current build from now on
    assert forced != out and forced.parent == out.parent and counter.read_text().count("run") == 2
    assert _build.build(cell) == forced == _build.built(cell) and counter.read_text().count("run") == 2
    (cell.path / "src" / "k.c").write_text("int answer(void) { return 43; }\n")
    again = _build.build(cell)  # the source changed: another build, the old one untouched
    assert again != out and (out / "copy.c").read_text() != (again / "copy.c").read_text()


def test_a_failed_build_reports_the_log_and_publishes_nothing(tmp_path, cache):
    cell = _native_cell(tmp_path, ["echo compiling", "echo the-error-text >&2; exit 3", "echo never"])
    with pytest.raises(BuildError, match="exit 3") as error:
        _build.build(cell)
    assert "the-error-text" in str(error.value) and "never" not in str(error.value).split("$ echo never")[-1]
    assert _build.built(cell) is None
    assert not any((cache / "gemm" / "gfx950" / "built").iterdir())  # no partial directory is left
    with pytest.raises(BuildError, match="no build step"):
        _build.build(kernels.load(make_cell(tmp_path, "gemm/gfx950/python_only"), tmp_path))


def test_a_build_shipped_in_the_package_is_used_before_the_cache(tmp_path, cache):
    cell = _native_cell(tmp_path, 'touch "$OUT/libk.so"')
    shipped = _build.build(cell, into=cell.path / _build.PREBUILT)
    assert shipped.parent == cell.path / _build.PREBUILT and _build.built(cell) == shipped
    assert not cache.exists()
    assert _cell.check(tmp_path) == []  # the shipped build is not a stray file of the Cell


def test_the_build_command_builds_cells_and_reports_failures(tmp_path, cache, capsys):
    _native_cell(tmp_path, 'touch "$OUT/libk.so"', name="good")
    _native_cell(tmp_path, "exit 1", name="bad")
    make_cell(tmp_path, "gemm/gfx950/python_only")
    assert main(["--root", str(tmp_path), "build", "gemm/gfx950/good"]) == 0
    assert "1 built, 0 failed" in capsys.readouterr().out
    assert main(["--root", str(tmp_path), "build"]) == 1  # every Cell with a build step
    assert "1 built, 1 failed" in capsys.readouterr().out


def test_a_native_entry_is_built_and_loaded(tmp_path, cache):
    cell = _native_cell(tmp_path, f'{_compiler()} -shared -fPIC src/k.c -o "$OUT/libk.so"')
    library = _build.library(cell, "libk.so")
    assert library.answer() == 42 and _build.library(cell, "libk.so") is library
    with pytest.raises(BuildError, match="not a file of its build output"):
        _build.library(cell, "missing.so")
    with pytest.raises(BuildError, match="no layout 'other'"):
        _build.entry(cell, "other")
    with pytest.raises(BuildError, match="src/bind.py"):  # the Cell binds its own C function
        _build.entry(cell)


def test_importing_the_tools_imports_no_framework():
    code = "import sys, primus_turbo.kernels, primus_turbo.kernels.gemm._harness.gemm; print('torch' in sys.modules, 'triton' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(primus_turbo.__file__).parents[1],
    )
    assert out.stdout.split() == ["False", "False"], out.stderr[-500:]


def test_a_shipped_build_is_found_whatever_the_compiler(tmp_path, cache, monkeypatch):
    cell = _native_cell(tmp_path, 'touch "$OUT/libk.so"')
    shipped = _build.build(cell, into=cell.path / _build.PREBUILT)
    monkeypatch.setattr(_build, "toolchain", lambda: "another compiler, or none")
    assert _build.built(cell) == shipped  # an installed package runs where it was not built
    (cell.path / "src" / "k.c").write_text("int answer(void) { return 43; }\n")
    assert _build.built(cell) is None  # but never for another source


def test_the_build_key_covers_what_comes_from_outside_the_cell(tmp_path, cache, monkeypatch):
    root = tmp_path / "primus_turbo"
    root.mkdir()
    headers = tmp_path / "3rdparty" / "lib" / "include"
    headers.mkdir(parents=True)
    (headers / "k.h").write_text("#define K 1\n")
    rocm = tmp_path / "rocm"
    (rocm / ".info").mkdir(parents=True)
    (rocm / ".info" / "version").write_text("10.1.0\n")
    monkeypatch.setenv("ROCM_HOME", str(rocm))
    monkeypatch.setattr(_build, "toolchain", lambda: "a compiler")
    script = 'INC="$THIRD_PARTY/lib/include"\ncat "$INC/k.h" > "$OUT/libk.so"\n'
    path = make_cell(
        root,
        "gemm/gfx950/outside",
        files={"src/build.sh": script},
        abi="c",
        entry="libk.so:answer",
        build="bash src/build.sh",
    )
    cell = kernels.load(path, root)
    first = _build.build(cell)
    outside = json.loads((first / _build.INFO).read_text())["external"]
    assert outside["rocm"] == "10.1.0" and set(outside["third_party"]) == {"lib/include"}
    keys = {_build.build_key(cell)}

    def changed():
        key = _build.build_key(cell)
        assert key not in keys
        keys.add(key)

    shipped = _build.build(cell, into=path / _build.PREBUILT)
    assert _build.built(cell) == shipped
    (headers / "k.h").write_text("#define K 2\n")
    changed()
    assert _build.built(cell) is None  # neither the shipped nor the cached build is of these headers
    (rocm / ".info" / "version").write_text("10.2.0\n")
    changed()
    monkeypatch.setenv("HIPCC_COMPILE_FLAGS_APPEND", "-O1")
    changed()
    # without the third-party sources (an installed package) the shipped build is the one there is
    (headers / "k.h").unlink()
    assert _build.third_party(cell) == {"lib/include": None}
    assert _build.built(cell) == shipped and kernels.available(cell)
    _build.shutil.rmtree(path / _build.PREBUILT)
    monkeypatch.setenv("HIPCC", sys.executable)  # some compiler, but nothing to compile
    assert not kernels.available(cell)
    assert kernels.available(kernels.load(make_cell(root, "gemm/gfx950/python_only"), root))


def _compiler():
    """A C compiler of the host: the libraries of these tests are no kernels."""
    compiler = next((c for c in ("cc", "gcc", "clang") if _build.shutil.which(c)), None)
    if compiler is None:
        pytest.skip("needs a C compiler")
    return compiler


def _cell_with_header(tmp_path, build, monkeypatch):
    """A Cell whose build uses 3rdparty/lib/include, and that directory's header."""
    monkeypatch.setattr(_build, "toolchain", lambda: "a compiler")
    header = tmp_path / "3rdparty" / "lib" / "include" / "k.h"
    header.parent.mkdir(parents=True)
    header.write_text("#define K 1\n")
    files = {"src/k.c": '#include "k.h"\nint answer(void) { return K; }\n'}
    changes = {"abi": "c", "entry": "libk.so:answer", "build": build}
    path = make_cell(tmp_path / "primus_turbo", "gemm/gfx950/outside", files=files, **changes)
    return kernels.load(path, tmp_path / "primus_turbo"), header


def test_an_edited_third_party_header_is_another_build_in_the_same_process(tmp_path, cache, monkeypatch):
    """What a long-lived process sees: no restart, no force and no cache cleared by hand."""
    runs = tmp_path / "runs"
    command = f'{_compiler()} -shared -fPIC -I"$THIRD_PARTY/lib/include" src/k.c -o "$OUT/libk.so"'
    cell, header = _cell_with_header(tmp_path, [command, f"echo run >> {runs}"], monkeypatch)
    first, key = _build.build(cell), _build.build_key(cell)
    assert _build.library(cell, "libk.so").answer() == 1
    assert _build.build_key(cell) == key and _build.build(cell) == first == _build.built(cell)
    assert runs.read_text().count("run") == 1  # nothing changed: the cached build

    stat = header.stat()
    header.write_text("#define K 2\n")
    os.utime(header, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # the content counts, not size or time
    assert _build.build_key(cell) != key and _build.built(cell) is None
    assert _build.library(cell, "libk.so").answer() == 2  # an ordinary build, on demand
    second = _build.build(cell)
    assert second != first and _build.built(cell) == second and runs.read_text().count("run") == 2

    header.write_text("#define K 1\n")  # the old content again is the old build
    assert _build.build_key(cell) == key and _build.build(cell) == first
    assert _build.library(cell, "libk.so").answer() == 1 and runs.read_text().count("run") == 2
    (header.parent / "more.h").write_text("")  # a file that appears, and one that goes
    more = _build.build_key(cell)
    (header.parent / "more.h").rename(header.parent / "other.h")
    assert len({key, more, _build.build_key(cell)}) == 3


def test_a_third_party_file_that_a_build_names_counts_like_a_directory(tmp_path, cache, monkeypatch):
    cell, header = _cell_with_header(
        tmp_path, 'cp "$THIRD_PARTY/lib/include/k.h" "$OUT/libk.so"', monkeypatch
    )
    first = _build.build(cell)
    assert set(_build.third_party(cell)) == {"lib/include/k.h"} and kernels.available(cell)
    header.write_text("#define K 2\n")
    assert (_build.build(cell) / "libk.so").read_text() == "#define K 2\n" != (first / "libk.so").read_text()
    header.unlink()
    assert _build.third_party(cell) == {"lib/include/k.h": None}


def test_a_build_reads_the_third_party_sources_once(tmp_path, cache, monkeypatch):
    """The key, the search and the metadata are of one reading, also when the sources change meanwhile."""
    edit = 'cd "$THIRD_PARTY/lib/include"; echo "#define K 2" > k.h; touch "$OUT/libk.so"'
    cell, header = _cell_with_header(tmp_path, edit, monkeypatch)
    before, key = _build.third_party(cell), _build.build_key(cell)
    read, tree_hash = [], _build._tree_hash
    monkeypatch.setattr(_build, "_tree_hash", lambda d: (read.append(d), tree_hash(d))[1])
    for force in (False, True):
        header.write_text("#define K 1\n")
        read.clear()
        out = _build.build(cell, force=force)
        assert read == [header.parent]
        info = json.loads((out / _build.INFO).read_text())
        assert info["key"] == key and info["external"]["third_party"] == before
        assert _build.built(cell) is None  # the header is another one by now
    for query in (_build.built, _build.available, _build.build_key):
        read.clear()
        query(cell)
        assert read == [header.parent], query


# ---- the build tool: what a reader of a build sees while another one is made ----


def _versioned_cell(tmp_path, name="built", before="true"):
    """A Cell whose library answers with the number in the file ``version``. The build key does not know
    that file, so builds of one key can be told apart. ``before`` is a command that runs first."""
    version, runs = tmp_path / f"{name}.version", tmp_path / f"{name}.runs"
    version.write_text("1")
    compiled = f'{_compiler()} -shared -fPIC -DVERSION="$(cat {version})" src/k.c -o "$OUT/libk.so"'
    cell = _native_cell(tmp_path, [f"echo run >> {runs}", before, compiled], name=name)
    (cell.path / "src" / "k.c").write_text("int answer(void) { return VERSION; }\n")
    return cell, version, lambda: runs.read_text().count("run")


class _Gate:
    """A point in a build command where the test decides what happens next, while the file ``slow``
    exists. The command says that it is there and waits; both ways are pipes, so nothing here depends
    on how long anything takes."""

    def __init__(self, directory):
        here, go, self.slow = (directory / name for name in ("gate.here", "gate.go", "slow"))
        self.fds = []
        for fifo in (here, go):
            os.mkfifo(fifo)
            self.fds.append(os.open(fifo, os.O_RDWR | os.O_NONBLOCK))  # both ends: opening never waits
        wait = f"echo here > {here}; read -r answer < {go}; test $answer = go"
        self.command = f"if [ -e {self.slow} ]; then {wait}; fi"

    def reached(self):
        assert select.select([self.fds[0]], [], [], 120)[0], "the build did not reach the gate"
        os.read(self.fds[0], 64)

    def answer(self, word="go"):
        os.write(self.fds[1], f"{word}\n".encode())


@pytest.fixture
def gate(tmp_path):
    gate = _Gate(tmp_path)
    yield gate
    for fd in gate.fds:
        os.close(fd)


class _Process:
    """Another Python process with the Cells of ``root``, which runs one line of code when it is told to
    and returns what that line prints."""

    PROGRAM = """
import ctypes, fcntl, json, sys
from pathlib import Path
from primus_turbo import kernels
from primus_turbo.kernels import _build

def cell(name):
    return kernels.load(Path(sys.argv[1]) / "kernels/gemm/gfx950" / name, Path(sys.argv[1]))

flock = fcntl.flock
def announced(fd, operation):  # says when it has to wait for the lock
    try:
        flock(fd, operation | fcntl.LOCK_NB)
    except BlockingIOError:
        print('"waiting"', flush=True)
        flock(fd, operation)
fcntl.flock = announced

for line in sys.stdin:
    try:
        exec("result = " + line)
    except Exception as e:
        result = f"{type(e).__name__}"
    print(json.dumps(result, default=str), flush=True)
"""

    def __init__(self, root):
        self.process = subprocess.Popen(
            [sys.executable, "-c", self.PROGRAM, str(root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=Path(primus_turbo.__file__).parents[1],
            start_new_session=True,  # to kill it with the commands it started
        )

    def tell(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def hear(self):
        assert select.select([self.process.stdout], [], [], 120)[0], "no answer from the process"
        return json.loads(self.process.stdout.readline())

    def ask(self, line):
        self.tell(line)
        return self.hear()

    def kill(self):
        os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait(timeout=120)


@pytest.fixture
def process(tmp_path, cache):
    """Start processes that share the Cells and the cache of the test."""
    started = []

    def start():
        started.append(_Process(tmp_path))
        return started[-1]

    yield start
    for one in started:
        if one.process.poll() is None:
            one.kill()
        one.process.stdin.close()
        one.process.stdout.close()


ANSWER = '_build.library(cell("built"), "libk.so").answer()'


def test_a_reader_keeps_its_build_and_a_new_query_gets_the_forced_one(tmp_path, cache, process):
    cell, version, runs = _versioned_cell(tmp_path)
    reader, user = process(), process()
    old = Path(reader.ask('_build.build(cell("built"))'))  # has the path, and has loaded nothing
    assert user.ask(ANSWER) == 1  # has loaded it
    version.write_text("2")
    new = _build.build(cell, force=True)
    assert new != old and _build.built(cell) == new and runs() == 2
    assert reader.ask(f'ctypes.CDLL("{old}/libk.so").answer()') == 1  # loaded only now
    assert reader.ask(ANSWER) == 2 and user.ask(ANSWER) == 2  # a query after the switch, in every process
    assert process().ask(ANSWER) == 2 and runs() == 2


def test_a_process_loads_each_forced_build_and_keeps_what_it_had(tmp_path, cache):
    cell, version, runs = _versioned_cell(tmp_path)
    libraries = [_build.library(cell, "libk.so")]
    for number in ("2", "3"):
        version.write_text(number)
        _build.build(cell, force=True)
        libraries.append(_build.library(cell, "libk.so"))
        assert _build.library(cell, "libk.so") is libraries[-1]  # loaded once
    assert [library.answer() for library in libraries] == [1, 2, 3] and runs() == 3


def test_during_a_forced_build_the_build_before_is_the_current_one(tmp_path, cache, process, gate):
    cell, version, runs = _versioned_cell(tmp_path, before=gate.command)
    first = _build.build(cell)
    gate.slow.touch()
    version.write_text("2")
    builder = process()
    builder.tell('_build.build(cell("built"), force=True)')
    gate.reached()
    assert _build.built(cell) == first == _build.build(cell)  # and an ordinary build does not wait for it
    assert _build.library(cell, "libk.so").answer() == 1
    gate.answer()
    forced = Path(builder.hear())
    assert _build.built(cell) == forced != first
    assert _build.library(cell, "libk.so").answer() == 2 and runs() == 2


@pytest.mark.parametrize("ends", ["fails", "is killed"])
@pytest.mark.parametrize("place", ["cache", "package"])
def test_a_forced_build_that_does_not_finish_changes_nothing(tmp_path, cache, process, gate, ends, place):
    cell, version, runs = _versioned_cell(tmp_path, before=gate.command)
    first = _build.build(cell, into=cell.path / _build.PREBUILT if place == "package" else None)
    assert _build.library(cell, "libk.so").answer() == 1
    gate.slow.touch()
    version.write_text("2")
    builder = process()
    builder.tell('_build.build(cell("built"), force=True)')
    gate.reached()
    if ends == "fails":
        gate.answer("stop")
        assert builder.hear() == "BuildError"
    else:
        builder.kill()  # no chance to clean up: what it wrote stays, and is nobody's build
    gate.slow.unlink()
    assert _build.build(cell) == _build.built(cell) == first and runs() == 2  # a cache hit
    assert _build.library(cell, "libk.so").answer() == 1 and process().ask(ANSWER) == 1
    after = _build.build(cell, force=True)  # and nothing is in the way of the next one
    assert _build.built(cell) == after != first and process().ask(ANSWER) == 2


def test_a_forced_build_is_the_current_one_where_the_package_ships_one(tmp_path, cache, process):
    cell, version, runs = _versioned_cell(tmp_path)
    shipped = _build.build(cell, into=cell.path / _build.PREBUILT)
    assert _build.library(cell, "libk.so").answer() == 1 and _build.build(cell) == shipped and runs() == 1
    version.write_text("2")
    forced = _build.build(cell, force=True)
    assert forced.is_relative_to(cache) and _build.built(cell) == forced == _build.build(cell) and runs() == 2
    assert _build.library(cell, "libk.so").answer() == 2 and process().ask(ANSWER) == 2 and runs() == 2
    # the last forced build counts, wherever it was put
    version.write_text("3")
    packaged = _build.build(cell, force=True, into=cell.path / _build.PREBUILT)
    assert packaged.parent == shipped.parent and _build.built(cell) == packaged and runs() == 3
    assert _build.build(cell, into=cell.path / _build.PREBUILT) == packaged  # what a package would ship
    assert _build.library(cell, "libk.so").answer() == 3 and process().ask(ANSWER) == 3
    # a forced build is of its source: after an edit there is no build again
    (cell.path / "src" / "k.c").write_text("int answer(void) { return 10 * VERSION; }\n")
    assert _build.built(cell) is None and _build.library(cell, "libk.so").answer() == 30


def test_two_processes_that_need_one_build_make_it_once(tmp_path, cache, process, gate):
    gate.slow.touch()
    cell, version, runs = _versioned_cell(tmp_path, before=gate.command)
    first, second = process(), process()
    first.tell('_build.build(cell("built"))')
    gate.reached()
    second.tell('_build.build(cell("built"))')
    assert second.hear() == "waiting"
    gate.answer()
    assert first.hear() == second.hear() == str(_build.built(cell)) and runs() == 1


def test_a_build_waits_for_no_other_cell_and_no_other_key(tmp_path, cache, process, gate):
    cell, _, _ = _versioned_cell(tmp_path, before=gate.command)
    _versioned_cell(tmp_path, name="other")
    gate.slow.touch()
    slow, quick = process(), process()
    slow.tell('_build.build(cell("built"))')
    gate.reached()
    gate.slow.unlink()
    assert quick.ask('_build.library(cell("other"), "libk.so").answer()') == 1
    (cell.path / "src" / "k.c").write_text("int answer(void) { return 10 * VERSION; }\n")
    assert quick.ask(ANSWER) == 10  # the same Cell, from another source
    gate.answer()
    assert Path(slow.hear()).is_dir()


def passing(cell, claim=None):
    """Whether a claim of a Cell, or without one every claim, has passing evidence on each of its architectures."""
    try:
        for arch in cell.archs:
            states = _records.evidence(cell, arch)
            if (states.get(claim) != "pass") if claim is not None else (set(states.values()) != {"pass"}):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def test_evidence_is_the_validation_of_the_current_source_and_harness(tmp_path, capsys):
    from primus_turbo.kernels import _records as records

    harness = tmp_path / "kernels/gemm/_harness/gemm.py"
    harness.parent.mkdir(parents=True)
    text = 'FIELDS = ("m", "n", "k")\nLAYOUTS = {"NT": 0}\nPRECISIONS = ("bf16", "fp16")\n'
    harness.write_text("from primus_turbo.kernels.gemm._harness import _shared\n" + text)
    (harness.parent / "_shared.py").write_text("A = 1\n")
    path = make_cell(tmp_path, precision=["bf16", "fp16"])
    cell, kernel_id = kernels.load(path, tmp_path), "gemm/gfx950/exact_4096"

    def record(precision, status="pass", m=4096, kind="validate"):
        shape = {"m": m, "n": 4096, "k": 4096}
        extra = {"layout": "NT", "precision": precision}
        records.append(path, kind, kernel_id, shape, {"status": status}, {"arch": "gfx950"}, **extra)

    def states():
        return [records.evidence(cell)["NT", p] for p in ("bf16", "fp16")]

    assert states() == ["missing", "missing"] and not passing(cell)
    record("bf16")
    record("fp16", kind="bench")  # a benchmark is no correctness evidence
    assert states() == ["pass", "missing"] and not passing(cell)
    record("fp16")
    assert states() == ["pass", "pass"] and passing(cell)
    assert main(["--root", str(tmp_path), "evidence"]) == 0
    record("bf16", "fail", m=1)
    assert states() == ["fail", "pass"] and not passing(cell)
    record("bf16", "pass", m=1)  # the latest record of a shape is the one that counts
    assert passing(cell)
    for file in (path / "src/entry.py", harness, harness.parent / "_shared.py"):
        file.write_text(file.read_text() + "# a remark\n")
        assert passing(cell), file
        file.write_text(file.read_text() + "CHANGED = 1\n")
        assert states() == ["stale", "stale"] and not passing(cell), file
        record("bf16"), record("fp16")
        assert passing(cell)
    (path / "tests/test_correctness.py").write_text("# not the implementation\n")
    assert passing(cell)
    record("bf16", m=2), record("fp16", m=2)
    records.append(path, "validate", kernel_id, {"m": 3}, {"status": "fail"}, {"arch": "gfx942"}, layout="NT")
    assert passing(cell)  # a record of another architecture says nothing about this one
    capsys.readouterr()
    (path / "results.jsonl").write_text("{not json\n")
    assert not passing(cell)
    assert main(["--root", str(tmp_path), "evidence", kernel_id]) == 1
    assert "LACKING" in capsys.readouterr().out


# ---- the forms of a call ----

FORMS = HARNESS + 'TAKES = {"write": ("overwrite", "add"), "trans_c": (False, True)}\n'


def test_a_cell_says_which_forms_of_its_harness_it_takes(tmp_path):
    """The harness defines the forms, the default first; a Cell lists what it runs beside the default, and a field
    that it leaves out is the default alone."""
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", FORMS)
    takes = {
        "plain": (None, [""]),
        "both": (
            {"write": ["overwrite", "add"], "trans_c": True},
            ["", "trans_c", "write=add", "write=add trans_c"],
        ),
        "adds": ({"write": ["add"]}, ["write=add"]),  # and does not overwrite
    }
    for name, (declared, want) in takes.items():
        cell = kernels.load(make_cell(tmp_path, f"gemm/gfx950/{name}", takes=declared), tmp_path)
        assert _records.form_names(cell) == want
        assert set(_records.evidence(cell)) == {
            ("NT", "bf16", form) if form else ("NT", "bf16") for form in want
        }
    assert kernels.check(tmp_path) == []
    two = {
        "nt": "src/entry.py:gemm_nt",
        "nt_add": "src/entry.py:gemm_nt",
    }  # a Python entry of a form of its own
    make_cell(tmp_path, "gemm/gfx950/v", takes={"alpha": True})
    make_cell(tmp_path, "gemm/gfx950/w", takes={"write": ["subtract"]})
    make_cell(tmp_path, "gemm/gfx950/x", takes={"trans_c": True}, entry=two)
    errors = kernels.check(tmp_path)
    assert [e.split(":")[0] for e in errors] == [f"gemm/gfx950/{name}" for name in "vwx"]
    assert "takes.alpha is not one of ['write', 'trans_c']" in errors[0]
    assert "takes.write must be from ['overwrite', 'add'], not ['subtract']" in errors[1]
    assert "one entry runs every form, not ['nt', 'nt_add']" in errors[2]


def test_a_harness_without_forms_has_none_to_take(tmp_path):
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", HARNESS)
    make_cell(tmp_path, takes={"trans_c": True})
    assert kernels.check(tmp_path) == [
        "gemm/gfx950/exact_4096: takes: the harness defines no TAKES (kernels/gemm/_harness/gemm.py)"
    ]


def test_the_evidence_of_one_form_says_nothing_about_another(tmp_path):
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", FORMS)
    path = make_cell(tmp_path, takes={"write": ["overwrite", "add"]})
    cell = kernels.load(path, tmp_path)
    plain, adding = ("NT", "bf16"), ("NT", "bf16", "write=add")

    def record(status, **form):
        shape, extra = {"m": 4096, "n": 4096, "k": 4096}, {"layout": "NT", "precision": "bf16", **form}
        _records.append(
            path, "validate", cell.kernel_id, shape, {"status": status}, {"arch": "gfx950"}, **extra
        )

    record("pass")
    assert _records.evidence(cell) == {plain: "pass", adding: "missing"}
    assert passing(cell, plain) and not passing(cell, adding)
    assert not passing(cell) and not passing(cell, ("NN", "bf16"))
    record("fail", form="write=add")
    assert _records.evidence(cell) == {plain: "pass", adding: "fail"} and passing(cell, plain)
    record("pass", form="write=add")
    assert passing(cell)
    assert kernels.check(tmp_path) == []


def test_evidence_includes_every_shape_the_harness_requires(tmp_path):
    """``partial`` until each required shape is on record, as passed or as one the Cell does not take."""
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", HARNESS + "REQUIRED = ((4, 4, 4), (8, 8, 8))\n")
    path = make_cell(tmp_path)
    cell = kernels.load(path, tmp_path)

    def record(m, status="pass"):
        shape, extra = {"m": m, "n": m, "k": m}, {"layout": "NT", "precision": "bf16"}
        _records.append(
            path, "validate", cell.kernel_id, shape, {"status": status}, {"arch": "gfx950"}, **extra
        )

    record(4)
    assert _records.evidence(cell) == {("NT", "bf16"): "partial"} and not passing(cell)
    record(8, _records.UNSUPPORTED)
    assert _records.evidence(cell) == {("NT", "bf16"): "pass"} and passing(cell)
    record(4, _records.UNSUPPORTED)  # a claim with no shape that ran is not evidence
    assert _records.evidence(cell) == {("NT", "bf16"): "partial"}


def test_the_benchmark_checks_and_records_every_form(tmp_path, capsys, monkeypatch):
    """On the shapes the harness requires: ``REQUIRED`` in the first form, ``REQUIRED_FORMS`` and the ``FORM_SHAPES`` of
    the Cell's bench.py in the others; a shape the Cell does not take is recorded as that."""
    required = "REQUIRED = ((4, 4, 4),)\nREQUIRED_FORMS = ((8, 8, 8),)\n"
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", FORMS + required)
    path = make_cell(tmp_path, takes={"write": ["overwrite", "add"], "trans_c": True})
    cell, asked = kernels.load(path, tmp_path), []
    monkeypatch.setattr(
        _build, "accepts", lambda cell, request: request["m"] > 1 or request["write"] != "add"
    )

    def check(entry, shape, layout, precision, form=None):
        asked.append((shape["m"], form or {}))
        return {"status": "fail" if bad is not None and form == bad else "pass"}

    harness = SimpleNamespace(
        TAKES={"write": ("overwrite", "add"), "trans_c": (False, True)},
        FIELDS=("m", "n", "k"),
        REQUIRED=((4, 4, 4),),
        REQUIRED_FORMS=((8, 8, 8),),
        check=check,
    )
    bench = SimpleNamespace(SHAPES=[(16, 16, 16)], FORM_SHAPES=[(1, 1, 1)])

    def validated(shape, verdict, **extra):
        _records.append(path, "validate", cell.kernel_id, shape, verdict, {"arch": "gfx950"}, **extra)

    def run():
        return _bench._check_required(cell, bench, harness, None, "NT", "bf16", validated)

    bad = None
    assert run() is False
    trans_c, add, both = {"trans_c": True}, {"write": "add"}, {"write": "add", "trans_c": True}
    assert asked == [(4, {}), (8, trans_c), (1, trans_c), (8, add), (8, both)]
    assert set(_records.evidence(cell).values()) == {"pass"} and passing(cell)
    bad = both
    assert run() is True and "write=add trans_c: FAILED" in capsys.readouterr().out
    assert not passing(cell, ("NT", "bf16", "write=add trans_c"))
    bad, harness.REQUIRED_FORMS = None, ()
    assert run() is True and "takes no required shape in this form" in capsys.readouterr().out


def test_a_cell_names_the_harness_of_its_variant(tmp_path):
    harnesses = tmp_path / "kernels/gemm/_harness"
    harnesses.mkdir(parents=True)
    (harnesses / "gemm.py").write_text('FIELDS = ("m", "n", "k")\nPRECISIONS = ("bf16",)\n')
    (harnesses / "gemm_fp8.py").write_text('FIELDS = ("m", "n", "k")\nPRECISIONS = ("fp8_e4m3",)\n')
    plain = make_cell(tmp_path, "gemm/gfx950/plain")
    fp8 = make_cell(tmp_path, "gemm/gfx950/fp8", precision="fp8_e4m3", harness="gemm_fp8")
    cells = [kernels.load(plain, tmp_path), kernels.load(fp8, tmp_path)]
    assert [c.harness for c in cells] == ["gemm", "gemm_fp8"]
    assert _cell.harness_errors(tmp_path, cells) == ([], {("gemm", "gemm"), ("gemm", "gemm_fp8")})
    # without the key the fp8 Cell is held to the operator's own harness, which has no fp8
    wrong = make_cell(tmp_path, "gemm/gfx950/wrong", precision="fp8_e4m3")
    errors, _ = _cell.harness_errors(tmp_path, [kernels.load(wrong, tmp_path)])
    assert len(errors) == 1 and "fp8_e4m3" in errors[0]
    missing = make_cell(tmp_path, "gemm/gfx950/missing", harness="gemm_none")
    errors, _ = _cell.harness_errors(tmp_path, [kernels.load(missing, tmp_path)])
    assert errors == ["gemm/gfx950/missing: harness 'gemm_none' names no kernels/gemm/_harness/gemm_none.py"]
    bad = make_cell(tmp_path, "gemm/gfx950/bad", harness="_harness/gemm")
    with pytest.raises(kernels.CellError, match="harness"):
        kernels.load(bad, tmp_path)


def test_packaging_covers_every_file_of_the_cells_and_components():
    """_cell.package_files, which setup.py installs as package data, against the files on disk: what
    find_packages does not install (a Cell's directories are not packages) must be listed, and what
    a build writes beside the sources must not."""
    root = Path(primus_turbo.__file__).parent
    setup_py = root.parent / "setup.py"
    if not setup_py.is_file():
        pytest.skip("not a source checkout")
    assert "CELL_METADATA.package_files(" in setup_py.read_text(encoding="utf-8")
    listed = _cell.package_files(root)
    assert not [f for f in listed if f.endswith((".hip", ".pyc", ".so")) or "_hip." in f or "/_built/" in f]
    covered = {root / f for f in listed}
    missing = []
    for cell in kernels.discover()[0]:
        for path in cell.path.rglob("*"):
            skip = "__pycache__" in path.parts or _build.PREBUILT in path.parts or not path.is_file()
            if not skip and not _cell._generated_by_hipify(path) and path not in covered:
                missing.append(path.relative_to(root).as_posix())
    harnesses = [p for p in root.glob("kernels/*/_harness/*") if p.name != "__pycache__"]
    dispatch = [*root.glob("kernels/gemm/*.py"), *root.glob("kernels/grouped_gemm/*.py")]
    assert harnesses and dispatch
    missing += [p.relative_to(root).as_posix() for p in [*harnesses, *dispatch] if p not in covered]
    for component in _cell.component_paths():
        for path in (root / "common" / component).rglob("*"):
            # a component is a package: find_packages installs its modules
            packaged = path.suffix == ".py" or _cell._generated_by_hipify(path)
            if path.is_file() and "__pycache__" not in path.parts and not packaged and path not in covered:
                missing.append(path.relative_to(root).as_posix())
    assert missing == [], missing


def test_supports_is_an_optional_reference_to_a_function_of_the_cell(tmp_path):
    path = make_cell(tmp_path, supports="src/entry.py:gemm_nt")
    assert kernels.load(path, tmp_path).manifest["supports"] == "src/entry.py:gemm_nt"  # load validates
    assert "supports" not in kernels.load(make_cell(tmp_path, "gemm/gfx950/other"), tmp_path).manifest


# ---- explain: which configuration a shape runs ----

TUNED_CELL = "grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl"


def test_explain_names_the_row_a_shape_runs_and_where_the_choice_changes(capsys):
    assert main(["explain", TUNED_CELL, "g=32", "n=6144", "k=6144", "m=16384"]) == 0
    out = capsys.readouterr().out
    assert "source: TUNED[(6144, 6144)][512]" in out and "mc_m=2" in out
    # the ends of the reach of the row of 512 rows per expert: 129 and 724
    assert main(["explain", TUNED_CELL, "g=32", "n=6144", "k=6144", "m=4096:23232"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("m=")]
    assert [line.split("  ")[0] for line in lines] == ["m=4096..4127", "m=4128..23199", "m=23200..23232"]
    assert "[512]" in lines[1] and "[1024]" in lines[2]
    # a row is for the experts it was measured at: 33 of them run the rule
    assert main(["explain", TUNED_CELL, "g=33", "n=6144", "k=6144", "m=16896"]) == 0
    assert "source: rule" in capsys.readouterr().out


def test_explain_refuses_what_it_cannot_answer(capsys):
    assert main(["explain", TUNED_CELL, "g=32", "n=6144"]) == 2  # fields missing
    assert "g=... k=... m=... n=..." in capsys.readouterr().err
    assert main(["explain", TUNED_CELL, "g=1:2", "n=6144", "k=6144", "m=1:2"]) == 2
    assert main(["explain", TUNED_CELL, "g=32", "n=6144", "k=6144", "m=x"]) == 2
    assert main(["explain", "gemm/gfx950/general_hipblaslt", "m=1", "n=1", "k=1"]) == 1
    assert "declares no explain" in capsys.readouterr().out


@pytest.mark.parametrize("cell", [c for c in kernels.discover()[0] if "explain" in c.manifest], ids=str)
def test_explain_reports_the_configuration_the_cell_picks(cell):
    explain = _build.explain(cell)
    fields = sorted({f for item in cell.shapes for f in item})
    for value in (1024, 4096, 6144):
        shape = {f: 8 if f == "g" else value for f in fields}
        said = explain(shape, cell.precisions[0])
        assert said["source"] and isinstance(said["config"], dict) and said["config"]


def test_what_hipify_writes_beside_a_source_is_not_part_of_the_cell(tmp_path):
    from primus_turbo.kernels import _records as records

    path = make_cell(tmp_path, files={"src/launch.h": "// h\n", "src/gemm.cu": "// cu\n"})
    before = records.source_hash(path)
    (path / "src/launch_hip.h").write_text("// generated\n")
    (path / "src/gemm.hip").write_text("// generated\n")
    assert records.source_hash(path) == before
    (path / "src/other_hip.h").write_text("// written by hand: there is no other.h\n")
    assert records.source_hash(path) != before


# ---------------------------------------------------------------------------
# new / test / bench: the commands of a Cell's life
# ---------------------------------------------------------------------------


def test_new_writes_a_cell_that_passes_the_check(tmp_path, capsys):
    _write(tmp_path, "kernels/gemm/_harness/gemm.py", HARNESS)
    args = ["--harness", "gemm", "--backend", "flydsl", "--owner", "llm-team"]
    assert main(["--root", str(tmp_path), "new", "gemm/gfx950/bf16_nt_demo_flydsl", *args]) == 0
    assert "fill in every TODO" in capsys.readouterr().out
    assert _cell.check(tmp_path) == []
    cell = _cell.by_id("gemm/gfx950/bf16_nt_demo_flydsl", tmp_path)
    assert (cell.layouts, cell.precisions, cell.owner) == (["NT"], ["bf16"], "llm-team")
    assert sorted(cell.shapes[0]) == ["k", "m", "n"]
    for name in ("src/entry.py", "src/supports.py", "tests/test_correctness.py", "benchmark/bench.py"):
        compile((cell.path / name).read_text(), name, "exec")
    # a second time, another harness, a layout the harness does not have: refused, nothing written
    assert main(["--root", str(tmp_path), "new", "gemm/gfx950/bf16_nt_demo_flydsl", *args]) == 2
    assert main(["--root", str(tmp_path), "new", "gemm/gfx950/other", "--harness", "nope", *args[2:]]) == 2
    assert main(["--root", str(tmp_path), "new", "gemm/gfx950/other", *args, "--layout", "TT"]) == 2
    assert not (tmp_path / "kernels/gemm/gfx950/other").exists()
    assert "it has ['gemm']" in capsys.readouterr().err


def test_the_test_command_runs_pytest_on_the_named_cells(tmp_path, monkeypatch):
    import subprocess

    make_cell(tmp_path)
    make_cell(tmp_path, "gemm/gfx950/other")
    calls = []
    monkeypatch.setattr(subprocess, "call", lambda command: calls.append(command) or 0)
    assert main(["--root", str(tmp_path), "test", "gemm/gfx950/other", "--", "-k", "fp16"]) == 0
    assert main(["--root", str(tmp_path), "test"]) == 0
    one, every = calls
    assert one[1:5] == ["-m", "pytest", "--import-mode=importlib", "-q"]
    assert one[5:] == [str(tmp_path / "kernels/gemm/gfx950/other"), "-k", "fp16"]
    assert len(every) == 7 and every[5].endswith("exact_4096")


def test_baselines_of_a_benchmark():
    from types import SimpleNamespace

    from primus_turbo.kernels import _bench

    shape = {"m": 1, "n": 2, "k": 64}
    assert _bench.baselines_of(SimpleNamespace(), "NT", shape) == {}
    fixed = SimpleNamespace(BASELINES={"a": 1})
    assert (
        _bench.baselines_of(fixed, "NT", shape) == {"a": 1}
        and _bench.baselines_of(fixed, "NT", shape) is not fixed.BASELINES
    )
    assert _bench.baselines_of(SimpleNamespace(baselines=lambda: {"b": 2}), "NT", shape) == {"b": 2}
    assert _bench.baselines_of(SimpleNamespace(baselines=lambda layout: {layout: 3}), "NN", shape) == {
        "NN": 3
    }
    by_shape = SimpleNamespace(baselines=lambda layout, shape: {} if shape["k"] % 32 else {"c": 4})
    assert _bench.baselines_of(by_shape, "NT", shape) == {"c": 4}
    assert _bench.baselines_of(by_shape, "NT", {**shape, "k": 500}) == {}


@pytest.mark.parametrize("cell", _cell.discover()[0], ids=lambda c: c.kernel_id)
def test_a_benchmark_is_data_for_the_one_driver(cell):
    """Shapes and baselines are the Cell's; the loop, the checks and the records are _bench.py's."""
    import ast

    path = cell.path / cell.manifest["benchmarks"][0]
    tree = ast.parse(path.read_text())
    names = {
        t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
    }
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "SHAPES" in names and "main" not in functions, path
    assert "BASELINES" in names or "baselines" in functions, path
    source = path.read_text()
    assert source.rstrip().endswith("_bench.main(__file__)") and "records.append" not in source, path
    harness = _cell.harness_constants(cell.root, cell.operator, cell.harness)[0]
    for name, known in (("LAYOUTS", cell.layouts), ("PRECISIONS", cell.precisions)):
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
                assert set(ast.literal_eval(node.value)) <= set(known), (path, name)
    assert harness["FIELDS"]


# ---- the one native build: compile units are named by the manifests ----


def test_the_build_compiles_what_the_manifests_name(tmp_path):
    """``sources`` of a component and of a Cell are the compile units of the package's kernels
    library; a header beside them is not, and nothing else lists them."""
    make_component(
        tmp_path,
        "hip/matmul",
        files={"matmul.cu": "", "matmul.h": "", "instances/a.cu": "", "instances/b.cu": ""},
        sources=["matmul.cu", "instances/*.cu"],
        option="ck",
    )
    cell = make_cell(tmp_path, files={"src/launch.cu": "", "src/launch.h": ""}, sources=["src/launch.cu"])
    units = [
        (f.relative_to(tmp_path).as_posix(), owner, option)
        for f, owner, option in _cell.native_units(tmp_path)
    ]
    assert units == [
        ("common/hip/matmul/matmul.cu", "common/hip/matmul", "ck"),
        ("common/hip/matmul/instances/a.cu", "common/hip/matmul", "ck"),
        ("common/hip/matmul/instances/b.cu", "common/hip/matmul", "ck"),
        ("kernels/gemm/gfx950/exact_4096/src/launch.cu", "gemm/gfx950/exact_4096", None),
    ]
    assert [d.relative_to(tmp_path).as_posix() for d in _cell.native_include_dirs(tmp_path)] == [
        "common/hip/matmul"
    ]
    assert kernels.check(tmp_path) == []
    listed = _cell.package_files(tmp_path)
    assert (
        "common/hip/matmul/matmul.cu" in listed and "kernels/gemm/gfx950/exact_4096/src/launch.cu" in listed
    )
    # what a build writes beside the sources is neither a header of the component nor packaged
    (tmp_path / "common/hip/matmul/matmul_hip.h").write_text("")
    (tmp_path / "common/hip/matmul/matmul.hip").write_text("")
    assert _cell.package_files(tmp_path) == listed and kernels.check(tmp_path) == []
    assert cell.is_dir()


@pytest.mark.parametrize(
    "sources, message",
    [
        (["src/launch.h"], "is not a compile unit"),
        (["src/missing.cu"], "not found"),
        (["launch.cu"], "must be under src/"),
        ("src/launch.cu", "must be a nonempty list"),
        ([], "must be a nonempty list"),
    ],
)
def test_sources_that_the_build_could_not_compile_are_errors(tmp_path, sources, message):
    make_cell(tmp_path, files={"src/launch.cu": "", "src/launch.h": ""}, sources=sources)
    errors = kernels.check(tmp_path)
    assert len(errors) == 1 and message in errors[0], errors


def test_two_components_cannot_hold_a_header_of_one_name(tmp_path):
    """Components' headers are included by file name, so a name belongs to one component."""
    make_component(tmp_path, "hip/a", files={"types.h": ""})
    make_component(tmp_path, "hip/b", files={"types.h": ""})
    errors = kernels.check(tmp_path)
    assert len(errors) == 1 and "header types.h is in common/hip/a and common/hip/b" in errors[0], errors
