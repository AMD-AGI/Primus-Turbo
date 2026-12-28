###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.pytorch.ops.gemm`` is a package and, as an attribute, the public function: both hold whichever module
of it is imported first. Every case is a new process, and none needs a GPU: the one question the package asks one while
it is imported (which FP8 formats it has) is answered as a gfx950 would."""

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
from primus_turbo.kernels.gemm import dispatch
from primus_turbo.kernels.gemm.dispatch_bf16 import GEMMKernelDispatcher
import primus_turbo.pytorch.ops.gemm as by_attribute

assert isinstance(gemm, types.FunctionType) and gemm.__name__ == "gemm"
assert gemm is from_ops is turbo.ops.gemm is by_attribute
assert pickle.loads(pickle.dumps(gemm)) is gemm
package = sys.modules["primus_turbo.pytorch.ops.gemm"]
assert importlib.import_module("primus_turbo.pytorch.ops.gemm") is package
assert package.gemm is gemm and package.autograd.dispatch is dispatch and isinstance(dispatch, types.ModuleType)
assert all(isinstance(getattr(turbo.ops, name), types.FunctionType) for name in ("gemm_fp8", "gemm_fp6", "gemm_fp4"))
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
        f"from {_GEMM} import autograd",
        f"import {_GEMM}.autograd",
        *(
            f"import primus_turbo.kernels.gemm.{name}"
            for name in (
                "dispatch",
                "dispatch_request",
                "dispatch_bf16",
                "dispatch_fp8",
                "dispatch_fp6",
                "dispatch_fp4",
            )
        ),
        "import primus_turbo.pytorch.ops.utils",
        "from primus_turbo.pytorch.ops.gemm_fp8 import gemm_fp8",
        "from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6",
        "from primus_turbo.pytorch.ops.gemm_fp4 import gemm_fp4",
        "from primus_turbo.pytorch.ops.grouped_gemm import grouped_gemm",
        "from primus_turbo.kernels.grouped_gemm.dispatch_fp8 import *",
    ],
)
def test_the_function_and_the_package_whatever_is_imported_first(first):
    _run(f"{_GFX950}\n{first}\n{_CHECKS}")


def test_the_kernels_side_does_not_load_the_pytorch_front_end():
    """The operators' dispatch, and what JAX and the harnesses share with them, are below ``primus_turbo.pytorch``."""
    modules = [
        "kernels._dispatch",
        "kernels._dispatch_cells",
        "kernels.gemm._harness.gemm",
        "kernels.gemm.dispatch",
        "kernels.gemm.libraries.aiter",
        "kernels.gemm.libraries.ck",
        "kernels.gemm.libraries.hipblaslt",
        "kernels.grouped_gemm._harness",
        "kernels.grouped_gemm.dispatch",
        "kernels.grouped_gemm.dispatch_fp8",
    ]
    imports = "\n".join(f"import primus_turbo.{name}" for name in modules)
    loaded = 'print([name for name in sys.modules if name.startswith("primus_turbo.pytorch")])'
    assert _run(f"{_GFX950}\n{imports}\n{loaded}").strip() == "[]"


def test_the_front_end_package_holds_the_operator_only():
    left = sorted(p.name for p in (_ROOT / "primus_turbo" / "pytorch" / "ops" / "gemm").glob("*.py"))
    assert left == ["__init__.py", "autograd.py"]
