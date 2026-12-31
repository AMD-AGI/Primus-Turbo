###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""tools/ci/select_tests.py, which picks the test files CI runs for a PR. Host-only."""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools.ci import select_tests
from tools.ci.select_tests import HK_MLA, JAX, PYTORCH, Graph, select

ROOT = Path(__file__).resolve().parents[3]
FULL, FULL_JAX = "tests/pytorch", "tests/jax"
OPS = "primus_turbo/pytorch/ops"
KERNELS = "primus_turbo/flydsl"
HELPER = f"{KERNELS}/utils/helper.py"
ENVS = "primus_turbo/common/envs.py"
CONFTEST = "tests/conftest.py"
INCLUDE = "csrc/include/primus_turbo"
BINDINGS = "csrc/pytorch/bindings_pytorch.cpp"
# An operator with two kernel cells, its default and another, and the code they share.
CONV = "primus_turbo/kernels/conv"
DEFAULT, OTHER = f"{CONV}/gfx950/persistent", f"{CONV}/gfx950/narrow"
GROUPED = "primus_turbo/kernels/group/gather_conv/gfx1250/sdma"
SHARED = "primus_turbo/common/device"

SETUP, WORKFLOW = "setup.py", ".github/workflows/ci.yaml"

TREE = {
    SETUP: """
def has_fp4():
    return bool(os.environ.get("FP4"))
def get_common_flags():
    flags = ["-O3"]
    if has_fp4():
        flags.append("-DWITH_FP4")
    return flags
def build_kernels_extension():
    return Extension("kernels", get_common_flags(), CELL_METADATA.units())
def build_torch_extension():
    return Extension("torch", get_common_flags())
def build_jax_extension():
    return Extension("jax", get_common_flags())
if __name__ == "__main__":
    print("building")
    install_requires = []
    install_requires.append("flydsl>=0.3")
    setup(install_requires)
""",
    WORKFLOW: """
env:
  VERSION: 1
jobs:
  code-lint:
    run: lint
  unittest-pytorch-gfx942:
    # The suite.
    run: pytest tests/pytorch
  unittest-jax-gfx942:
    run: pytest tests/jax
""",
    "primus_turbo/__init__.py": "",
    "primus_turbo/pytorch/__init__.py": "import primus_turbo.pytorch.ops\nfloat8 = 1\n",
    f"{OPS}/__init__.py": "from .attention import *\nfrom .gemm import *\nfrom .rope import rope\n",
    f"{OPS}/attention/__init__.py": "from .interface import flash_attn\n",
    f"{OPS}/attention/interface.py": "def flash_attn():\n    from primus_turbo.flydsl.attn import run\n    run()\n",
    f"{OPS}/gemm.py": "from primus_turbo.flydsl import gemm_kernel\ndef gemm():\n    gemm_kernel.launch()\n",
    f"{OPS}/rope.py": "def rope(): pass\n",
    f"{OPS}/fp4.py": "import torch\ndef fp4(x):\n    return torch.ops.primus_turbo_cpp_extension.quant_fp4(x)\n",
    f"{OPS}/fp8.py": "import torch\ndef fp8(x):\n    return torch.ops.primus_turbo_cpp_extension.quant_fp8(x)\n",
    "primus_turbo/pytorch/kernels/quant.py": """
@custom_op("primus_turbo::quantize")
def quantize_impl(): pass
@quantize_impl.register_fake
def _fake(): return 0
""",
    ENVS: """
def __getattr__(name):
    return environment_variables[name]()
def _flag(name):
    return lambda: name
environment_variables = {
    "TURBO_ATTN": lambda: 1,
    "TURBO_GEMM": _flag("TURBO_GEMM"),
}
def reset_cache(): pass
""",
    f"{KERNELS}/__init__.py": "",
    f"{KERNELS}/attn.py": """
import flydsl
import primus_turbo.common.envs as envs
from .utils.helper import TILE, swizzle
def run():
    return envs.TURBO_ATTN, swizzle(TILE)
""",
    f"{KERNELS}/gemm_kernel.py": """
import primus_turbo.common.envs as envs
from .utils import helper
TABLE = {}
def launch():
    return envs.TURBO_GEMM, helper.barrier(), TABLE
def _fill(table): pass
TABLE.update(a=1)
""",
    HELPER: """
import primus_turbo as t
def where(): return t.__file__
TILE = 64  # rows
def _shift(x):
    return x + 1
def swizzle(x):
    '''Moves x.'''
    return _shift(x)
def barrier(): pass
def layout_a(): pass
""",
    f"{KERNELS}/unused.py": "def f(): pass\n",
    f"{KERNELS}/from_fixture.py": "def fly(): pass\n",
    f"{KERNELS}/hooked.py": "def cached(): pass\n",
    f"{KERNELS}/plugins/__init__.py": "",
    f"{KERNELS}/plugins/a.py": "def load(): pass\n",
    CONFTEST: """
import pytest
import primus_turbo.common.envs as envs
@pytest.fixture(autouse=True)
def fresh_envs():
    envs.reset_cache()
@pytest.fixture
def ledger(): pass
@pytest.fixture
def kernel():
    from primus_turbo.flydsl import from_fixture
    return from_fixture
def pytest_configure(config): pass
def pytest_collection_finish(session):
    from primus_turbo.flydsl.hooked import cached
    cached.cache_results = True
""",
    "tests/pytorch/ref/gemm_ref.py": "def reference(): pass\n",
    "tests/pytorch/test_attention.py": "import primus_turbo.pytorch as turbo\ndef test(): turbo.ops.flash_attn()\n",
    "tests/pytorch/test_gemm.py": """
from gemm_ref import reference
from primus_turbo.pytorch.ops import gemm
def test(ledger): assert gemm() == reference()
""",
    "tests/pytorch/test_rope.py": 'CODE = """\n    from primus_turbo.pytorch import ops\n    ops.rope()\n"""\n',
    "tests/pytorch/test_plugins.py": 'import_module(f"primus_turbo.flydsl.plugins.{name}").load()\n',
    "tests/pytorch/test_layouts.py": """
from primus_turbo.flydsl.utils import helper
def test(kind): getattr(helper, f"layout_{kind}")()
""",
    "tests/pytorch/test_quant.py": "import primus_turbo.pytorch\ntorch.ops.primus_turbo.quantize(x)\n",
    "tests/pytorch/test_fp4.py": "from primus_turbo.pytorch.ops.fp4 import fp4\ndef test(): fp4(1)\n",
    "tests/pytorch/test_fp8.py": "from primus_turbo.pytorch.ops.fp8 import fp8\ndef test(): fp8(1)\n",
    "tests/pytorch/test_fixture.py": "def test(kernel): kernel.fly()\n",
    "tests/pytorch/test_exports.py": "from primus_turbo.pytorch import ops\nassert hasattr(ops, name)\n",
    "tests/pytorch/test_sources.py": 'SOURCES = Path(__file__).parents[2] / "primus_turbo"\n',
    "tests/pytorch/dist/test_never_collected.py": "",
    f"{INCLUDE}/fp4.h": "namespace turbo {\nvoid quant_fp4_impl(int *x);\n} // namespace turbo\n",
    f"{INCLUDE}/fp8.h": "namespace turbo {\nvoid quant_fp8_impl(int *x);\n} // namespace turbo\n",
    f"{INCLUDE}/pack.cuh": """
#define PACK_BITS 4
template <typename T>
inline T pack(T x) {
    return x;
}
inline int unused_pack() { return 0; }
""",
    "csrc/kernels/fp4.cu": """
#include "primus_turbo/fp4.h"
#include "primus_turbo/pack.cuh"
#ifdef WITH_FP4
#endif
namespace turbo {
__global__ void fp4_kernel(int *x) {
#if PACK_BITS == 4
    x[0] = pack<int>(x[0]);
#endif
}
void quant_fp4_impl(int *x) { fp4_kernel(x); }
} // namespace turbo
""",
    "csrc/kernels/fp8.cu": """
#include "primus_turbo/fp8.h"
#include "primus_turbo/pack.cuh"
namespace turbo {
void quant_fp8_impl(int *x) { x[0] = pack<int>(x[0]); }
} // namespace turbo
""",
    BINDINGS: """
#include "primus_turbo/fp4.h"
#include "primus_turbo/fp8.h"
TORCH_LIBRARY(primus_turbo_cpp_extension, m) {
    m.def("quant_fp4(Tensor x) -> Tensor");
    m.def("quant_fp8(Tensor x) -> Tensor");
    m.impl("quant_fp4", quant_fp4_impl);
    m.impl("quant_fp8", quant_fp8_impl);
}
""",
    "primus_turbo/kernels/_cell.py": """
def by_id(name): pass
def harness_constants(name): pass
def units(): pass
""",
    f"{CONV}/dispatch.py": """
from primus_turbo.kernels import _cell
from primus_turbo.kernels.conv import defaults
def conv(arch):
    return defaults.of(arch), _cell.harness_constants("conv")
""",
    f"{CONV}/defaults/__init__.py": """
import importlib
def of(arch):
    return importlib.import_module(f"{__name__}.{arch}").DEFAULTS
""",
    f"{CONV}/defaults/gfx950.py": 'DEFAULTS = {"triton": "persistent"}\n',
    f"{CONV}/_harness/conv.py": "TAKES = {}\ndef check(): pass\n",
    f"{DEFAULT}/manifest.yaml": "entry: src/entry.py:run\n",
    f"{DEFAULT}/src/entry.py": "from primus_turbo.common.device.prims import fence\ndef run(): fence()\n",
    f"{OTHER}/manifest.yaml": "entry: lib.so:run\nbuild: bash src/build.sh\n",
    f"{OTHER}/results.jsonl": "{}\n",
    f"{OTHER}/src/build.sh": "hipcc src/conv.cu\n",
    f"{OTHER}/src/conv.cu": '#include "memory.cuh"\nextern "C" int run(int *x) { return load(x); }\n',
    f"{OTHER}/src/tile.cuh": '#include "vendor/tile.cuh"\n',
    f"{OTHER}/tests/test_correctness.py": "def test(): pass\n",
    f"{GROUPED}/manifest.yaml": "entry: src/entry.py:run\n",
    f"{GROUPED}/src/entry.py": "def run(): pass\n",
    f"{SHARED}/component.yaml": "owner: core\n",
    f"{SHARED}/prims.py": "def fence(): pass\n",
    f"{SHARED}/memory.cuh": "inline int load(int *x) { return x[0]; }\n",
    "tests/pytorch/test_conv.py": "from primus_turbo.kernels.conv import dispatch\ndef test(): dispatch.conv('')\n",
    "tests/pytorch/test_pin.py": "from primus_turbo.kernels import _cell\n_cell.by_id('conv/gfx950/narrow')\n",
    "tests/pytorch/test_grouped.py": "from primus_turbo.kernels import _cell\n_cell.by_id('gather_conv/gfx1250/sdma')\n",
    "tests/pytorch/test_hk_mla.py": 'load(KERNEL_DIR / "hsaco.py")\n',
    "tests/pytorch/test_race.py": "def test(monkeypatch): monkeypatch.setenv('PRIMUS_TURBO_AUTO_TUNE', '1')\n",
}
ALWAYS = {"exports", "sources"}
LAX = "primus_turbo/jax/lax"
JAX_BINDINGS = "csrc/jax/bindings_jax.cpp"
# The code of the JAX package, next to that of the PyTorch one.
JAX_TREE = {
    **TREE,
    "primus_turbo/jax/__init__.py": "def initialize():\n    from primus_turbo.jax._C import registrations\n",
    f"{LAX}/__init__.py": "from .norm import *\nfrom .grouped import *\n",
    f"{LAX}/norm.py": "import jax\ndef norm(x): return jax.ffi.ffi_call('norm_fwd', x)\n",
    f"{LAX}/grouped.py": "from primus_turbo.jax import _C\ndef grouped(x): return _C.workspace_size(x)\n",
    f"{LAX}/attn.py": """
from primus_turbo.flydsl.attn import run
def attn():
    build("launch.cc")
    return run()
""",
    f"{LAX}/launch.cc": '#include <ffi.h>\nextern "C" int launch(int *x) { return x[0]; }\n',
    "tests/jax/test_utils.py": "def close(a, b): return a == b\ndef unused(): pass\n",
    "tests/jax/test_norm.py": """
from primus_turbo.jax.lax import norm
from tests.jax.test_utils import close
def test(): close(norm(1), 1)
""",
    "tests/jax/test_grouped.py": "from primus_turbo.jax.lax import grouped\ndef test(): grouped(1)\n",
    "tests/jax/test_attn.py": "from primus_turbo.jax.lax.attn import attn\ndef test(): attn()\n",
    f"{INCLUDE}/norm.h": "namespace turbo::norm {\nvoid start(int *x);\n} // namespace turbo::norm\n",
    f"{INCLUDE}/queue.h": "namespace turbo::queue {\nvoid start(int *x);\n} // namespace turbo::queue\n",
    # A header that the code of another "start" includes does not mean that one.
    f"{INCLUDE}/macros.h": "inline void check() { timer.start(); }\n",
    # Its own header, which it does not include, is the one with its namespaces.
    "csrc/kernels/norm.cu": "namespace turbo::norm {\nvoid start(int *x) { x[0] = 0; }\n} // namespace turbo::norm\n",
    "csrc/kernels/queue.cu": '#include "primus_turbo/macros.h"\n'
    "namespace turbo::queue {\nvoid start(int *x) { x[0] = 1; }\n} // namespace turbo::queue\n",
    "csrc/jax/extensions.h": """
XLA_FFI_DECLARE_HANDLER_SYMBOL(NormFwdHandler);
int WorkspaceSize(int x);
""",
    "csrc/jax/norm.cpp": """
#include "jax/extensions.h"
#include "primus_turbo/norm.h"
ffi::Error NormFwdFFI(int *x) { norm::start(x); }
XLA_FFI_DEFINE_HANDLER_SYMBOL(NormFwdHandler, NormFwdFFI, ffi::Ffi::Bind());
""",
    "csrc/jax/grouped.cpp": """
#include "jax/extensions.h"
#include "primus_turbo/macros.h"
int WorkspaceSize(int x) { check(); return x; }
""",
    JAX_BINDINGS: """
#include "jax/extensions.h"
pybind11::dict Registrations() {
    pybind11::dict dict;
    REGISTER_FFI_HANDLER(dict, norm_fwd, NormFwdHandler);
    return dict;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("registrations", &Registrations);
    m.def("workspace_size", &WorkspaceSize);
}
""",
}


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


@pytest.fixture
def change(tmp_path):
    """The tests selected, besides ALWAYS, when files of the tree become these texts; None removes one."""

    def run(files, tree=TREE, suite=FULL):
        write(tmp_path, {**tree, **{name: text for name, text in files.items() if text is not None}})
        for name in (name for name, text in files.items() if text is None):
            (tmp_path / name).unlink()
        selected = select(list(files), tmp_path, {name: tree.get(name) for name in files}, suite)
        return selected if selected == [suite] else {Path(p).stem[len("test_") :] for p in selected} - ALWAYS

    return run


def edit(name, old, new, tree=TREE):
    assert tree[name].count(old) == 1
    return {name: tree[name].replace(old, new)}


def edit_jax(name, old, new):
    return edit(name, old, new, JAX_TREE)


@pytest.mark.parametrize(
    "files, tests",
    [
        # Through imports, re-exporting packages, child-process code, and names completed at run time.
        (edit(f"{KERNELS}/attn.py", "swizzle(TILE)", "swizzle(1)"), {"attention"}),
        (edit(f"{OPS}/rope.py", "pass", "return 1"), {"rope"}),
        (edit(f"{KERNELS}/plugins/a.py", "pass", "return 1"), {"plugins"}),
        (edit("primus_turbo/pytorch/kernels/quant.py", "pass", "return 1"), {"quant"}),
        (edit("primus_turbo/pytorch/kernels/quant.py", "return 0", "return 1"), {"quant"}),
        (edit("tests/pytorch/ref/gemm_ref.py", "pass", "return 1"), {"gemm"}),
        (edit("tests/pytorch/test_fp4.py", "fp4(1)", "fp4(2)"), {"fp4"}),
        # A shared file: only what uses the function or constant that changed, through others too.
        (edit(HELPER, "x + 1", "x + 2"), {"attention"}),
        (edit(HELPER, "TILE = 64", "TILE = 32"), {"attention"}),
        (edit(HELPER, "def barrier(): pass", "def barrier(): return 1"), {"gemm"}),
        (edit(HELPER, "def layout_a(): pass", "def layout_a(): return 1"), {"layouts"}),
        (edit(HELPER, "def barrier(): pass\n", ""), {"gemm"}),
        (edit(HELPER, "def barrier(): pass", "def barrier(): pass\ndef fence(): pass"), set()),
        # Only comments, docstrings and layout.
        (edit(HELPER, "# rows", "# columns"), set()),
        (edit(HELPER, "'''Moves x.'''", "'''Moves x\n    around.'''"), set()),
        # A statement that changes a variable, and one that may do anything.
        (edit(f"{KERNELS}/gemm_kernel.py", "a=1", "a=2"), {"gemm"}),
        (
            {HELPER: TREE[HELPER] + "import sys\nsys.path.insert(0, __file__)\n"},
            {"attention", "gemm", "layouts"},
        ),
        # Environment variables: the readers of the one that changed.
        (edit(ENVS, "lambda: 1", "lambda: 2"), {"attention"}),
        (edit(ENVS, "lambda: name", "lambda: name * 2"), {"gemm"}),
        # An import is no change for others that use the imported name themselves.
        (edit(f"{KERNELS}/attn.py", "import primus_turbo.common.envs as envs\n", ""), {"attention"}),
        # Files no test uses, and files that are not code.
        (edit(f"{KERNELS}/unused.py", "pass", "return 1"), set()),
        ({f"{KERNELS}/new_kernel.py": "def f(): pass\n"}, set()),
        ({"LICENSE": "new\n"}, set()),
        ({"tools/check_license.py": "print()\n"}, set()),
        # Removed, and renamed with its user.
        ({f"{KERNELS}/plugins/a.py": None}, {"plugins"}),
        (
            {
                HELPER: None,
                f"{KERNELS}/utils/moved.py": TREE[HELPER],
                **edit(f"{KERNELS}/attn.py", ".utils.helper", ".utils.moved"),
            },
            {"attention", "gemm", "layouts"},
        ),
        # What the hook that sets up kernels uses is reached through the tests of the kernels.
        (edit(f"{KERNELS}/hooked.py", "pass", "return 1"), set()),
        # Fixtures by name, and names of the module one returns.
        (edit(f"{KERNELS}/from_fixture.py", "pass", "return 1"), {"fixture"}),
        (edit(CONFTEST, "def ledger(): pass", "def ledger(): return 1"), {"gemm"}),
        # C++: the operators of the function, of a header's function, of a macro, and a new registration.
        (edit("csrc/kernels/fp4.cu", "fp4_kernel(x); }", "fp4_kernel(x + 1); }"), {"fp4"}),
        (edit("csrc/kernels/fp4.cu", "pack<int>(x[0])", "pack<int>(x[1])"), {"fp4"}),
        (edit(f"{INCLUDE}/pack.cuh", "    return x;", "    return x + 1;"), {"fp4", "fp8"}),
        (edit(f"{INCLUDE}/pack.cuh", "PACK_BITS 4", "PACK_BITS 8"), {"fp4"}),
        (edit(BINDINGS, "quant_fp8(Tensor x)", "quant_fp8(Tensor x, int y)"), {"fp8"}),
        (edit("csrc/kernels/fp4.cu", "namespace turbo {\n", "namespace turbo { // fp4\n"), set()),
        # A kernel cell: the users of its operator where it is the default, what names it, and what lets all cells run.
        (edit(f"{DEFAULT}/manifest.yaml", "run", "launch"), {"conv", "race"}),
        (edit(f"{DEFAULT}/src/entry.py", "fence()", "return fence()"), {"conv", "race"}),
        (edit(f"{OTHER}/src/build.sh", "hipcc", "hipcc -O3"), {"pin", "race"}),
        (edit(f"{OTHER}/src/conv.cu", "load(x)", "load(x + 1)"), {"pin", "race"}),
        (edit(f"{OTHER}/src/tile.cuh", "vendor", "vendor/v2"), {"pin", "race"}),
        ({f"{CONV}/gfx950/new/{name}": "" for name in ("manifest.yaml", "src/entry.py")}, {"race"}),
        (
            {f"{OTHER}/{name}": "" for name in ("results.jsonl", "LICENSE", "tests/test_correctness.py")},
            set(),
        ),
        # A cell of an operator in a group.
        (edit(f"{GROUPED}/manifest.yaml", "run", "launch"), {"grouped", "race"}),
        (edit(f"{GROUPED}/src/entry.py", "pass", "return 1"), {"grouped", "race"}),
        ({f"{GROUPED}/results.jsonl": "", f"{GROUPED}/benchmark/bench.py": ""}, set()),
        # Kernels that are built for gfx1250 only.
        *(({f"{HK_MLA}{name}": ""}, {"hk_mla"}) for name in ("hsaco.py", "include/k.h")),
        # What the dispatch imports by a computed name, or reads as text.
        (edit(f"{CONV}/defaults/gfx950.py", "persistent", "narrow"), {"conv"}),
        (edit(f"{CONV}/_harness/conv.py", "{}", "{1: 2}"), {"conv"}),
        (edit(f"{CONV}/_harness/conv.py", "pass", "return 1"), set()),
        (
            edit("primus_turbo/kernels/_cell.py", "by_id(name): pass", "by_id(name): return 1"),
            {"grouped", "pin"},
        ),
        # Of the build, what a macro or a package concerns; of CI, the jobs of the suite.
        (edit(SETUP, "return bool", "return not"), {"fp4"}),
        (edit(SETUP, "-DWITH_FP4", "-DWITH_FP4=2"), {"fp4"}),
        (edit(SETUP, "flydsl>=0.3", "flydsl>=0.4"), {"attention"}),
        (edit(SETUP, '"jax", ', '"jax", 1, '), set()),
        (edit(SETUP, "building", "building it"), set()),
        (edit(WORKFLOW, "run: lint", "run: lint --all"), set()),
        (edit(WORKFLOW, "tests/jax", "tests/jax -v"), set()),
        (edit(WORKFLOW, "The suite.", "All of it."), set()),
        # Code that cells share.
        (edit(f"{SHARED}/prims.py", "pass", "return 1"), {"conv", "race"}),
        (edit(f"{SHARED}/prims.py", "def", "print()\ndef"), {"conv", "race"}),
        (edit(f"{SHARED}/memory.cuh", "x[0]", "x[1]"), {"pin", "race"}),
        (edit(f"{SHARED}/component.yaml", "core", "llm"), {"conv", "pin", "race"}),
        # A library file that uses the package as a value does not make its tests always run.
        (
            edit(HELPER, "import primus_turbo as t\ndef where(): return t.__file__\nTILE = 64", "TILE = 64"),
            set(),
        ),
    ],
)
def test_runs_the_tests_that_use_the_change(change, files, tests):
    assert change(files) == tests


@pytest.mark.parametrize(
    "files, tests",
    [
        # C++ through the registered handlers and the module's functions.
        (edit_jax("csrc/kernels/norm.cu", "= 0", "= 2"), {"norm"}),
        (edit_jax("csrc/jax/norm.cpp", "start(x)", "start(x + 1)"), {"norm"}),
        (edit_jax("csrc/jax/norm.cpp", "Bind()", "Bind().Arg()"), {"norm"}),
        (edit_jax("csrc/jax/grouped.cpp", "return x", "return x + 1"), {"grouped"}),
        (edit_jax(JAX_BINDINGS, "norm_fwd,", "norm_fwd, "), set()),
        (edit_jax(JAX_BINDINGS, "&WorkspaceSize", "&WorkspaceSize, 1"), {"grouped"}),
        (edit_jax("csrc/kernels/queue.cu", "= 1", "= 2"), [FULL_JAX]),  # used by nothing
        # C++ and Python that only the PyTorch package uses.
        (edit_jax("csrc/kernels/fp4.cu", "fp4_kernel(x); }", "fp4_kernel(x + 1); }"), set()),
        (edit_jax(f"{KERNELS}/gemm_kernel.py", "a=1", "a=2"), set()),
        (edit_jax(f"{OPS}/rope.py", "pass", "return 1"), set()),
        # Python, a source compiled when first used, and names passed on by "import *".
        (edit_jax(f"{LAX}/norm.py", "(x)", "(x, y)"), {"norm"}),
        (edit_jax(HELPER, "TILE = 64", "TILE = 32"), {"attn"}),
        (edit_jax(f"{LAX}/launch.cc", "x[0]", "x[1]"), {"attn"}),
        (edit_jax(f"{LAX}/__init__.py", "from .norm import *\n", ""), {"norm"}),
        (edit_jax("tests/jax/test_utils.py", "a == b", "a is b"), {"norm"}),
        (edit_jax("tests/jax/test_utils.py", "pass", "return 1"), set()),
        # What shared code imports may exist only where PyTorch is.
        ({HELPER: "import torch\n" + TREE[HELPER]}, {"attn"}),
        (edit_jax(HELPER, "def layout_a(): pass", "def layout_a(): import primus_turbo.pytorch"), {"attn"}),
        # JAX itself loads the package.
        (edit_jax("primus_turbo/jax/__init__.py", "registrations", "registrations as r"), [FULL_JAX]),
        # A fixture that imports the other framework is for that one's tests.
        (edit_jax(CONFTEST, "def ledger(): pass", "def ledger(): import primus_turbo.pytorch"), set()),
        ({f"{HK_MLA}hsaco.py": ""}, set()),
        # The build and CI.
        (edit_jax(SETUP, "-DWITH_FP4", "-DWITH_FP4=2"), set()),
        (edit_jax(SETUP, "flydsl>=0.3", "flydsl>=0.4"), {"attn"}),
        (edit_jax(SETUP, '"torch", ', '"torch", 1, '), set()),
        (edit_jax(SETUP, '"jax", ', '"jax", 1, '), [FULL_JAX]),
        (edit_jax(WORKFLOW, "tests/jax", "tests/jax -v"), [FULL_JAX]),
        (edit_jax(WORKFLOW, "tests/pytorch", "tests/pytorch -v"), set()),
    ],
)
def test_runs_the_jax_tests_that_use_the_change(change, files, tests):
    assert change(files, JAX_TREE, FULL_JAX) == tests


def test_changes_add_up(change):
    assert change(
        {**edit(HELPER, "TILE = 64", "TILE = 32"), **edit(f"{OPS}/rope.py", "pass", "return 1")}
    ) == {
        "attention",
        "rope",
    }


@pytest.mark.parametrize(
    "files",
    [
        {**edit(SETUP, "-O3", "-O2"), **edit(f"{OPS}/rope.py", "pass", "return 1")},
        edit(SETUP, '"torch", ', '"torch", 1, '),
        edit(SETUP, "setup(", "setup(1, "),
        edit(SETUP, "flydsl>=0.3", "unknown"),
        edit(
            SETUP,
            '    print("building")\n    install_requires = []\n',
            '    install_requires = []\n    print("building")\n',
        ),
        {"3rdparty/hipkittens": ""},
        edit(WORKFLOW, "tests/pytorch", "tests/pytorch -v"),
        edit(WORKFLOW, "VERSION: 1", "VERSION: 2"),
        {"tools/ci/run_pytest.py": ""},
        {"primus_turbo/kernels/gemm/manifest.yaml": ""},
        edit("primus_turbo/kernels/_cell.py", "units(): pass", "units(): return 1"),  # setup.py uses it
        {"csrc/kernels/mla/k_delta.hip": ""},
        edit("csrc/kernels/fp4.cu", "namespace turbo {\n", "#include <hip.h>\nnamespace turbo {\n"),
        edit(CONFTEST, "(config): pass", "(config): return 1"),  # a hook
        edit(CONFTEST, "cache_results = True", "cache_results = 1"),
        edit(CONFTEST, "envs.reset_cache()", "envs.reset_cache(1)"),  # an autouse fixture
        edit(ENVS, "def reset_cache(): pass", "def reset_cache(): return 1"),  # which uses this
        edit(ENVS, "variables[name]()", "variables[name]"),  # what the conftest imports, in any way
        edit(f"{INCLUDE}/pack.cuh", "return 0", "return 1"),  # no operator depends on it
        {},
    ],
)
def test_runs_the_whole_suite(change, files):
    assert change(files) == [FULL]


def test_a_file_in_neither_version_runs_the_whole_suite(tmp_path):
    write(tmp_path, TREE)
    assert select(["primus_turbo/gone.py"], tmp_path, {"primus_turbo/gone.py": None}, FULL) == [FULL]


def test_command_line(tmp_path):
    """The old versions come from the commit given; without it there is no selection, which CI runs as all."""
    script = "tools/ci/select_tests.py"
    write(tmp_path, {**TREE, script: (ROOT / script).read_text()})

    def git(*args):
        identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    def run(base):
        command = [sys.executable, script, base, FULL]
        return subprocess.run(command, cwd=tmp_path, input=f"{HELPER}\n", capture_output=True, text=True)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "base")
    write(tmp_path, edit(HELPER, "x + 1", "x + 2"))
    git("commit", "-qam", "change")
    done = run("HEAD^1")
    assert done.stdout.split() == [f"tests/pytorch/test_{t}.py" for t in ("attention", "exports", "sources")]
    assert f"{HELPER}:_shift" in done.stderr  # why
    failed = run("HEAD^2")
    assert failed.returncode and not failed.stdout


@pytest.fixture(scope="module")
def graph():
    return Graph(ROOT, {}, FULL)


def test_few_tests_always_run(graph):
    causes = graph.importers[select_tests.EVERYTHING] - {CONFTEST}
    causes = sorted(causes, key=lambda file: len(graph.dependents(file)), reverse=True)
    assert len(graph.always) <= len(graph.tests) / 4, (
        f"{len(graph.always)} of {len(graph.tests)} test files would run for every PR, because of the files that read "
        f"source files or use a re-exporting package as a value: {', '.join(causes)}"
    )


def test_facades_only_reexport():
    """A package that defines something itself is not one whose import may be ignored."""
    for package in select_tests.FACADES:
        body = ast.parse((ROOT / package.replace(".", "/") / "__init__.py").read_bytes()).body
        assert not [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef))], package


@pytest.mark.parametrize(
    "file, name, test",
    [
        ("primus_turbo/pytorch/ops/gemm_fp8.py", "gemm_fp8", "ops/test_gemm_fp8.py"),
        ("primus_turbo/pytorch/ops/gemm_fp8.py", "gemm_fp8", "modules/test_linear_fp8.py"),
        ("primus_turbo/common/envs.py", "PRIMUS_TURBO_ATTN_BACKEND", "ops/test_attention.py"),
        ("tests/pytorch/test_utils.py", "compute_snr", "ops/test_grouped_gemm_fp8.py"),
    ],
)
def test_names_of_this_repository(graph, file, name, test):
    tests = graph.tests & set(graph.reach({(file, name)}))
    assert f"{FULL}/{test}" in tests
    assert len(tests) < len(graph.tests)


def test_operators_of_this_repository():
    bindings = "csrc/pytorch/bindings_pytorch.cpp"
    graph = Graph(ROOT, {bindings: (ROOT / bindings).read_text()}, FULL)
    reached = graph.reach({("csrc/kernels/shuffle/shuffle.cu", "shuffle_weight")})
    assert (PYTORCH, "shuffle_weight") in reached
    assert f"{FULL}/ops/test_quantization.py" in reached
    assert (PYTORCH, "hipblaslt_gemm") not in reached


def test_jax_operators_of_this_repository():
    bindings = "csrc/jax/bindings_jax.cpp"
    graph = Graph(ROOT, {bindings: (ROOT / bindings).read_text()}, FULL_JAX)
    registered = {op for units in graph.units(bindings) for u in units for op in u.sets if op[0] == JAX}
    assert {(JAX, op) for op in ("rmsnorm_fwd", "deep_ep", "registrations")} <= registered
    reached = graph.reach({("csrc/kernels/normalization/normalization_fwd.cu", "rmsnorm_fwd_impl")})
    assert graph.tests & set(reached) == {f"{FULL_JAX}/lax/test_normalization.py"}


def test_jax_files_ci_leaves_to_gfx950():
    """unittest-scope of ci.yaml takes these names for files that skip all their tests on gfx942."""
    for file in (*(ROOT / FULL_JAX).rglob("test_*_gfx950.py"), *(ROOT / FULL_JAX).rglob("test_*_flydsl.py")):
        assert re.search(r"^pytestmark = pytest\.mark\.skipif\(", file.read_text(), re.M), file
