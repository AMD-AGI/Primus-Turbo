###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which architecture-specific features this Primus-Turbo has.

The public way for a caller outside Primus-Turbo (Primus, a launch script) to ask "does
this Primus-Turbo have feature X for architecture Y", instead of looking for a directory
or importing an internal module::

    from primus_turbo import capabilities
    capabilities.has("gemm.flydsl.bf16", arch="gfx1250")
    capabilities.features("gfx1250")          # {feature: bool}

    python -m primus_turbo.capabilities --arch gfx1250 gemm.flydsl.bf16   # prints True / False

A feature is what the public operators can do, stated below as the contracts it needs. The answer
comes from the Kernel Cells of the installed package (``primus_turbo.kernels.discover``): the feature is
available when every contract has an active Cell whose entries and components are there. Which Cell
that is, and where, is only in the Cell's own ``manifest.yaml``, so adding or replacing a Cell of the
same contract changes nothing here.

With ``arch`` given, manifests and source are read as text and no kernel or framework is imported,
so the query needs no GPU and cannot fail on a kernel module's own import; a launch script passes
``arch``. With ``arch`` left out the current device is asked, which imports torch and initializes its
device runtime. An architecture or a feature this version does not know answers False.
"""

import argparse
import sys
from typing import Dict, NamedTuple, Optional, Tuple

import yaml  # noqa: F401  (the registry reads manifests with it: fail here, not with a wrong False)

from primus_turbo.common import device
from primus_turbo.kernels import CellError, _cell, discover

__all__ = ["features", "has"]


class _Kernel(NamedTuple):
    """An active Cell for PyTorch that implements a harness of an operator."""

    operator: str
    harness: str
    backend: str
    precision: str
    layout: str
    form: Tuple[
        Tuple[str, str], ...
    ] = ()  # of a call, beside the default one (``takes``, ``operand_format``)


class _Functions(NamedTuple):
    """Functions of a component, in the module it has for the architecture."""

    component: str
    module: str  # below <component>/<arch>/
    names: Tuple[str, ...]


class _Feature(NamedTuple):
    archs: Tuple[str, ...]  # where the public operators offer it; elsewhere the answer is False
    needs: tuple


# the order in which gfx1250's MXFP8 GEMM reads its operands (common/operand_format/mx.py)
_BLOCK16 = (("operand_format", "block16"),)

_FEATURES = {
    # turbo.ops.gemm, backend FLYDSL
    "gemm.flydsl.bf16": _Feature(("gfx1250",), (_Kernel("gemm", "gemm", "flydsl", "bf16", "NT"),)),
    # turbo.ops.gemm_fp8 and grouped_gemm_fp8 in MXFP8: the GEMMs of the forward and of both gradients, on
    # operands in 16x16 blocks, and the quantizers that write that order
    "gemm.flydsl.mxfp8": _Feature(
        ("gfx1250",),
        (
            _Kernel("gemm", "gemm_mxfp8", "flydsl", "mxfp8_e4m3", "NT", _BLOCK16),
            _Kernel("grouped_gemm", "grouped_gemm_mxfp8", "flydsl", "mxfp8_e4m3", "NT", _BLOCK16),
            _Kernel("grouped_gemm", "grouped_gemm_mxfp8_variable_k", "flydsl", "mxfp8_e4m3", "NT", _BLOCK16),
            _Functions(
                "flydsl/quantization", "mxfp8_quant_kernel.py", ("quant_mxfp8", "grouped_quant_mxfp8")
            ),
        ),
    ),
    # the weight gradient of turbo.ops.grouped_gemm added to main_grad by the kernel itself
    "grouped_gemm.flydsl.bf16.wgrad_accum": _Feature(
        ("gfx1250",),
        (
            _Kernel(
                "grouped_gemm",
                "grouped_gemm_variable_k",
                "flydsl",
                "bf16",
                "TN",
                form=(("write", "add"), ("out", "fp32")),
            ),
        ),
    ),
}


def _components_present(paths, root) -> bool:
    """Whether these components, and the ones they are built from, are there."""
    todo, seen = list(paths), set()
    try:
        while todo:
            path = todo.pop()
            if path not in seen:
                seen.add(path)
                todo += _cell.load_component(path, root).get("common_deps") or []
    except CellError:
        return False
    return True


def _implements(cell, need: _Kernel) -> bool:
    """Whether a Cell is of the contract and complete: every entry is a function of its source."""
    if (cell.operator, cell.harness, cell.backend) != (need.operator, need.harness, need.backend):
        return False
    if need.precision not in cell.precisions or need.layout not in cell.layouts:
        return False
    if cell.status != "active" or "pytorch" not in cell.frameworks:
        return False
    if not all(value in cell.takes.get(field, ()) for field, value in need.form):
        return False
    if any(_cell.entry_signature(cell, name) is None for name in cell.entries):
        return False
    return _components_present(cell.common_deps, cell.root)


def _available(feature: str, arch: str) -> Dict[str, bool]:
    """``{feature: whether the package has all it needs}`` for the features offered on ``arch``, or for
    the one named if it is. Reads files; imports none of them."""
    asked = [feature] if feature else sorted(_FEATURES)
    offered = [name for name in asked if name in _FEATURES and arch in _FEATURES[name].archs]
    if not offered:
        return {}
    root = _cell.PACKAGE_ROOT
    cells, _ = discover(root, arch=arch)

    def present(need) -> bool:
        if isinstance(need, _Kernel):
            return any(_implements(cell, need) for cell in cells)
        file = root / _cell.COMMON / need.component / arch / need.module
        return _components_present([need.component], root) and all(
            _cell.function_signature(file, name) is not None for name in need.names
        )

    return {name: all(present(need) for need in _FEATURES[name].needs) for name in offered}


def has(feature: str, arch: Optional[str] = None) -> bool:
    """Whether ``feature`` is available for ``arch`` (default: the current device's architecture).

    False for a feature this version does not know (to a caller written for a newer Primus-Turbo,
    that is a feature it does not have; ``features`` gives the names it knows), for an architecture
    the feature is not offered on, and, with ``arch`` left out, when there is no ROCm device to ask.
    """
    arch = device.normalize_arch(arch) if arch else device.device_arch()
    return bool(feature) and _available(feature, arch).get(feature, False)


def features(arch: Optional[str] = None) -> Dict[str, bool]:
    """``{feature: has(feature, arch)}`` for every feature offered on the architecture, ``{}`` for one
    without any."""
    return _available("", device.normalize_arch(arch) if arch else device.device_arch())


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m primus_turbo.capabilities",
        description="Print whether this Primus-Turbo has each feature (True / False), one per line. "
        "With no feature, every feature offered on the architecture as '<feature> True|False'. "
        "Exit code 0 when every feature asked for is available, 1 otherwise.",
    )
    parser.add_argument("--arch", default=None, help="gfx ID, e.g. gfx1250 (default: the current device)")
    parser.add_argument("feature", nargs="*")
    args = parser.parse_args(argv)
    if args.feature:
        answers = [has(f, args.arch) for f in args.feature]
        for answer in answers:
            print(answer)
        return 0 if all(answers) else 1
    for feature, answer in features(args.arch).items():
        print(f"{feature} {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
