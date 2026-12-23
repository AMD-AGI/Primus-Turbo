###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""tools/ci/select_tests.py, which picks the test files CI runs for a PR. Host-only."""

import ast
from pathlib import Path

import pytest

from tools.ci import select_tests
from tools.ci.select_tests import FULL, ImportGraph, select

ROOT = Path(__file__).resolve().parents[3]
OPS = "primus_turbo/pytorch/ops"
KERNELS = "primus_turbo/flydsl"

TREE = {
    "primus_turbo/__init__.py": "",
    "primus_turbo/pytorch/__init__.py": "import primus_turbo.pytorch.ops\nfloat8 = 1\n",
    f"{OPS}/__init__.py": "from .attention import *\nfrom .gemm import *\nfrom .rope import rope as rotary\n",
    f"{OPS}/attention/__init__.py": "from .interface import flash_attn\n",
    f"{OPS}/attention/interface.py": f"def flash_attn():\n    from {KERNELS.replace('/', '.')}.attn import run\n",
    f"{OPS}/gemm.py": "from primus_turbo.flydsl import gemm_kernel\ndef gemm(): pass\n",
    f"{OPS}/rope.py": "def rope(): pass\n",
    "primus_turbo/pytorch/kernels/quant.py": '@custom_op("primus_turbo::quantize")\ndef f(): pass\n',
    f"{KERNELS}/__init__.py": "",
    f"{KERNELS}/attn.py": "from . import tiles\n",
    f"{KERNELS}/gemm_kernel.py": "from .tiles import tile\n",
    f"{KERNELS}/tiles.py": "tile = 1\n",
    f"{KERNELS}/unused.py": "",
    f"{KERNELS}/plugins/__init__.py": "",
    f"{KERNELS}/plugins/a.py": "",
    f"{KERNELS}/utils/helper.py": "",
    "tests/pytorch/ref/gemm_ref.py": "",
    "tests/pytorch/test_attention.py": "import primus_turbo.pytorch as turbo\nturbo.ops.flash_attn()\n",
    "tests/pytorch/test_gemm.py": "from primus_turbo.pytorch.ops import gemm\nimport gemm_ref\n",
    "tests/pytorch/test_rope.py": 'CODE = """\n    from primus_turbo.pytorch import ops\n    ops.rotary()\n"""\n',
    "tests/pytorch/test_plugins.py": 'import_module(f"primus_turbo.flydsl.plugins.{name}")\n',
    "tests/pytorch/test_quant.py": "import primus_turbo.pytorch\ntorch.ops.primus_turbo.quantize(x)\n",
    "tests/pytorch/test_exports.py": "from primus_turbo.pytorch import ops\nassert hasattr(ops, name)\n",
    "tests/pytorch/test_layout.py": 'SOURCES = Path(__file__).parents[2] / "primus_turbo"\n',
}
ALWAYS = {"exports", "layout"}


@pytest.fixture
def tree(tmp_path):
    for name, text in TREE.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return tmp_path


@pytest.mark.parametrize(
    "changed, tests",
    [
        (f"{KERNELS}/attn.py", {"attention"}),
        (f"{KERNELS}/gemm_kernel.py", {"gemm"}),
        (f"{KERNELS}/tiles.py", {"attention", "gemm"}),
        (f"{OPS}/rope.py", {"rope"}),  # renamed by the package, used in child-process code
        (f"{KERNELS}/plugins/a.py", {"plugins"}),  # imported by a name completed at run time
        ("primus_turbo/pytorch/kernels/quant.py", {"quant"}),  # a custom op called by its name
        ("tests/pytorch/ref/gemm_ref.py", {"gemm"}),
        ("tests/pytorch/test_layout.py", set()),
    ],
)
def test_runs_the_tests_that_import_the_change(tree, changed, tests):
    assert select([changed], tree) == sorted(f"tests/pytorch/test_{t}.py" for t in tests | ALWAYS)


def test_changes_add_up(tree):
    selected = select([f"{KERNELS}/attn.py", f"{OPS}/rope.py"], tree)
    assert {Path(p).stem[len("test_") :] for p in selected} == {"attention", "rope"} | ALWAYS


@pytest.mark.parametrize(
    "changed",
    [
        "csrc/kernels/gemm/gemm.cu",
        "setup.py",
        ".github/workflows/ci.yaml",
        "primus_turbo/common/envs.py",
        "primus_turbo/new_area/x.py",
        "tests/conftest.py",
        "tests/pytorch/test_utils.py",
        f"{KERNELS}/utils/helper.py",
        f"{KERNELS}/removed.py",
        f"{KERNELS}/unused.py",  # no test imports it
        f"{OPS}/__init__.py",
    ],
)
def test_anything_else_runs_the_whole_suite(tree, changed):
    assert select([f"{KERNELS}/attn.py", changed], tree) == [FULL]


def test_no_changed_files_run_the_whole_suite(tree):
    assert select([], tree) == [FULL]


@pytest.fixture(scope="module")
def graph():
    return ImportGraph(ROOT)


def test_facades_only_reexport():
    """A package that defines something itself is not one whose import may be ignored."""
    for package in select_tests.FACADES:
        body = ast.parse((ROOT / package.replace(".", "/") / "__init__.py").read_bytes()).body
        assert not [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef))], package


@pytest.mark.parametrize(
    "changed, test",
    [
        ("ops/gemm_fp8.py", "ops/test_gemm_fp8.py"),
        ("ops/gemm_fp8.py", "modules/test_linear_fp8.py"),
        ("kernels/grouped_gemm/grouped_gemm_fp8_impl.py", "ops/test_grouped_gemm_fp8.py"),
        ("kernels/attention/attention_flydsl_impl.py", "ops/test_attention.py"),
        ("kernels/attention/attention_flydsl_impl.py", "modules/test_attention.py"),
    ],
)
def test_operators_of_this_repository(graph, changed, test):
    tests = graph.dependents(ROOT / "primus_turbo/pytorch" / changed)
    assert ROOT / FULL / test in tests
    assert len(tests) < len(graph.tests)
