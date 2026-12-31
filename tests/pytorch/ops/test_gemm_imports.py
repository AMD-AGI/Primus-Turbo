###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.pytorch.ops.gemm`` is a package and, as an attribute, the public function: both hold whichever module
of it is imported first, its dispatch and its contracts included, and those of the other operators, which are modules of
their packages too. Every case is a new process, and none needs a GPU: the one question the package asks one while it
is imported (which FP8 formats it has) is answered as a gfx950 would."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import primus_turbo

_ROOT = Path(primus_turbo.__file__).resolve().parents[1]
_GEMM = "primus_turbo.pytorch.ops.gemm"

_GFX950 = """
import sys, types
import torch
GFX950 = types.SimpleNamespace(gcnArchName="gfx950", major=9, minor=5, name="", total_memory=1 << 38)
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_properties = lambda device=None: GFX950
"""

_CHECKS = """
import importlib, pickle
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.ops import gemm as from_ops
from primus_turbo.pytorch.ops.gemm import GemmFunction, gemm, gemm_accum_impl, gemm_impl, gemm_impl_meta
from primus_turbo.pytorch.ops.gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.gemm.dispatch._bf16 import GEMMKernelDispatcher
import primus_turbo.pytorch.ops.gemm as by_attribute

assert isinstance(gemm, types.FunctionType) and gemm.__name__ == "gemm"
assert gemm is from_ops is turbo.ops.gemm is by_attribute
assert pickle.loads(pickle.dumps(gemm)) is gemm
package = sys.modules["primus_turbo.pytorch.ops.gemm"]
assert importlib.import_module("primus_turbo.pytorch.ops.gemm") is package
assert package.gemm is gemm and package.bf16.dispatch is dispatch and isinstance(dispatch, types.ModuleType)
assert all(isinstance(getattr(turbo.ops, name), types.FunctionType) for name in ("gemm_fp8",))
assert package.gemm_fp8 is turbo.ops.gemm_fp8 is package.fp8.gemm_fp8 and package.fp8.dispatch is dispatch
schema = torch.ops.primus_turbo.gemm_impl.default._schema
assert str(schema) == (
    "primus_turbo::gemm_impl(Tensor a, bool trans_a, Tensor b, bool trans_b, ScalarType out_dtype, "
    "bool trans_c) -> Tensor"
)
a, b = torch.empty(4, 8, dtype=torch.bfloat16, device="meta"), torch.empty(6, 8, dtype=torch.bfloat16, device="meta")
assert torch.ops.primus_turbo.gemm_impl(a, False, b, True, torch.float32, False).shape == (4, 6)
"""


def _run(code):
    env = dict(os.environ, PYTHONPATH=f"{_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    run = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-4000:]
    return run.stdout


@pytest.mark.parametrize(
    "first",
    [
        "import primus_turbo.pytorch",
        "from primus_turbo.pytorch.ops import *",
        "from primus_turbo.pytorch.ops import gemm",
        f"import {_GEMM}",
        f"from {_GEMM} import gemm",
        f"from {_GEMM} import *",
        f"from {_GEMM} import bf16",
        f"import {_GEMM}.bf16",
        f"from {_GEMM} import fp8",
        *(
            f"import primus_turbo.pytorch.ops.gemm.dispatch.{name}"
            for name in ("api", "_cells", "_bf16", "_fp8", "policies")
        ),
        "import primus_turbo.pytorch.ops.utils",
        f"from {_GEMM}.fp8 import gemm_fp8",
        "from primus_turbo.pytorch.ops.grouped_gemm import grouped_gemm",
        "from primus_turbo.pytorch.ops.grouped_gemm.dispatch._fp8 import *",
        # what the operators share of the dispatch, the contracts, and the other operators' packages
        *(
            f"import primus_turbo.pytorch.core.dispatch.{name}"
            for name in ("_select", "_cells", "_request", "_backend", "_tune_store")
        ),
        "import primus_turbo.pytorch.core.backend",
        "import primus_turbo.pytorch.core.quantized_tensor",
        f"import {_GEMM}.contracts.gemm",
        f"from {_GEMM}.contracts import gemm_mxfp8",
        "import primus_turbo.pytorch.ops.grouped_gemm.contracts",
        "import primus_turbo.pytorch.ops.grouped_gemm.contracts.grouped_gemm_fp8_rowwise_variable_k",
        "import primus_turbo.pytorch.ops.grouped_gemm.dispatch.api",
        "from primus_turbo.pytorch.ops.grouped_gemm import fp8",
        "from primus_turbo.pytorch.ops.grouped_gemm import wgrad_merge",
        "import primus_turbo.pytorch.ops.quantization",
        "import primus_turbo.pytorch.ops.quantization.dispatch.api",
        "from primus_turbo.pytorch.ops.quantization import fp6",
        "import primus_turbo.pytorch.modules",
    ],
)
def test_the_function_and_the_package_whatever_is_imported_first(first):
    _run(f"{_GFX950}\n{first}\n{_CHECKS}")


def test_an_operator_package_holds_its_front_end_its_contracts_and_its_dispatch():
    """One folder per operator: the front-end files, ``contracts/`` and ``dispatch/``; what the operators share of the
    choice of a kernel is ``core/dispatch``, and there is no dispatch package beside the front end."""
    pytorch = _ROOT / "primus_turbo" / "pytorch"
    files = {
        "gemm": ["__init__.py", "bf16.py", "fp8.py"],
        "grouped_gemm": ["__init__.py", "bf16.py", "fp8.py", "wgrad_merge.py"],
        "quantization": ["__init__.py", "fp6.py", "fp8_fp4.py"],
    }
    for operator, names in files.items():
        assert sorted(p.name for p in (pytorch / "ops" / operator).glob("*.py")) == names, operator
        assert (pytorch / "ops" / operator / "dispatch" / "api.py").is_file(), operator
    assert sorted(p.name for p in (pytorch / "ops").glob("*.py")) == ["__init__.py", "utils.py"]
    assert all((pytorch / "ops" / operator / "contracts").is_dir() for operator in ("gemm", "grouped_gemm"))
    assert (pytorch / "core" / "dispatch" / "_select.py").is_file()
    assert not (_ROOT / "primus_turbo" / "dispatch").exists()


_GROUPED = """
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.ops import grouped_gemm, grouped_gemm_fp8, quantization
from primus_turbo.pytorch.ops.grouped_gemm import fp8, grouped_gemm_variable_k_accum_impl, wgrad_merge
from primus_turbo.pytorch.ops.quantization import fp6

package = sys.modules["primus_turbo.pytorch.ops.grouped_gemm"]
assert isinstance(grouped_gemm, types.FunctionType) and grouped_gemm is turbo.ops.grouped_gemm is package.grouped_gemm
assert grouped_gemm_fp8 is turbo.ops.grouped_gemm_fp8 is package.grouped_gemm_fp8 is fp8.grouped_gemm_fp8
assert grouped_gemm_variable_k_accum_impl is package.bf16.grouped_gemm_variable_k_accum_impl
assert package.bf16.merge_grouped_rows is wgrad_merge.merge_grouped_rows
assert isinstance(quantization, types.ModuleType) and quantization.__all__ == quantization.fp8_fp4.__all__
assert all(getattr(turbo.ops, name) is getattr(quantization.fp8_fp4, name) for name in quantization.__all__)
assert not hasattr(turbo.ops, "quantize_mxfp6_row") and quantization.fp6 is fp6 and fp6.quantize_mxfp6_row
"""


@pytest.mark.parametrize(
    "first",
    [
        "import primus_turbo.pytorch",
        "import primus_turbo.pytorch.ops.grouped_gemm.dispatch.api",
        "from primus_turbo.pytorch.ops.quantization.fp8_fp4 import quantize_fp8",
    ],
)
def test_the_grouped_gemm_and_the_quantization_are_packages_with_the_names_they_had(first):
    """``ops.grouped_gemm`` is a package and the function, like ``ops.gemm``; ``ops.quantization`` is a package with
    the public functions its module had, the MXFP6 packers staying in their module."""
    _run(f"{_GFX950}\n{first}\n{_GROUPED}")


def test_no_import_reads_a_module_through_a_package_that_is_also_a_function():
    """``ops.gemm`` and ``ops.grouped_gemm`` are the public functions as attributes of ``ops``, and an operator's
    dispatch and contracts are modules of those packages. ``import ...ops.grouped_gemm.dispatch.api as x`` reads
    ``dispatch`` from the function and fails, on the first import of the file; ``from ...ops.grouped_gemm.dispatch
    import api as x`` reads it by its name. No file of the package, the tests or the benchmarks has the first form.
    A package that ``ops`` does not import (an operator that has contracts only, like attention) is no attribute of
    it, so no function hides its modules."""
    out = _run(
        f"{_GFX950}\nimport pkgutil\nimport primus_turbo.pytorch.ops as ops\n"
        "print(*(m.name for m in pkgutil.iter_modules(ops.__path__)"
        " if m.ispkg and callable(getattr(ops, m.name, None))))"
    )
    functions = tuple(f"primus_turbo.pytorch.ops.{name}." for name in out.split())
    assert sorted(functions) == [f"primus_turbo.pytorch.ops.{name}." for name in ("gemm", "grouped_gemm")]
    found = []
    for top in ("primus_turbo", "tests", "benchmark"):
        for path in sorted((_ROOT / top).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.Import):
                    found += [
                        f"{path.relative_to(_ROOT)}:{node.lineno}: import {alias.name}"
                        for alias in node.names
                        if alias.name.startswith(functions)
                    ]
    assert not found, "write these as `from <package> import <module>`:\n" + "\n".join(found)
