###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.capabilities`` and ``primus_turbo.common.device``. Host-only: the same on every GPU."""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import primus_turbo
from primus_turbo import capabilities, kernels
from primus_turbo.common import device
from primus_turbo.kernels import _cell

pytestmark = pytest.mark.gfx1250

_PKG_DIR = Path(primus_turbo.__file__).resolve().parent

BF16 = "gemm.flydsl.bf16"
MXFP8 = "gemm.flydsl.mxfp8"
WGRAD = "grouped_gemm.flydsl.bf16.wgrad_accum"

# ---- the device ----


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gfx1250", "gfx1250"),
        ("gfx1250:sramecc+:xnack-", "gfx1250"),
        ("GFX950:sramecc+", "gfx950"),
        (" gfx942 ", "gfx942"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_arch(name, expected):
    assert device.normalize_arch(name) == expected


def test_device_arch_is_a_bare_gfx_id():
    # "" where this process has no ROCm device; on a device, an ID without target features.
    name = device.device_arch()
    assert name == device.normalize_arch(name)
    assert name == "" or name.startswith("gfx")


def _torch(properties, current=0):
    """What ``device_arch`` uses of torch, over a list of device properties."""

    def get(index):
        if not properties:
            raise RuntimeError("No HIP GPUs are available")
        return SimpleNamespace(**properties[index])

    return SimpleNamespace(
        cuda=SimpleNamespace(
            get_device_properties=get, current_device=lambda: current if properties else get(0)
        )
    )


@pytest.mark.parametrize(
    "properties, argument, expected",
    [
        ([{"gcnArchName": "gfx1250:sramecc+:xnack-"}], None, "gfx1250"),
        ([{"gcnArchName": "gfx1250"}, {"gcnArchName": "gfx950"}], 1, "gfx950"),  # the device asked for
        ([{"major": 9, "minor": 5}], None, "gfx950"),  # a PyTorch that does not report the name
        ([{"gcnArchName": "", "major": 12, "minor": 5}], None, "gfx1250"),
        ([{"major": 8, "minor": 0}], None, ""),
        ([], None, ""),  # no ROCm device
        ([], 0, ""),
    ],
)
def test_device_arch(monkeypatch, properties, argument, expected):
    monkeypatch.setitem(sys.modules, "torch", _torch(properties))
    assert device.device_arch(argument) == expected


def test_device_arch_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch raises ImportError
    assert device.device_arch() == ""


# ---- the installed package ----


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1250:sramecc+:xnack-", "GFX1250"])
def test_the_features_of_gfx1250(arch):
    assert capabilities.features(arch) == {BF16: True, MXFP8: True, WGRAD: True}
    assert list(capabilities.features(arch)) == sorted(capabilities.features(arch))
    assert all(capabilities.has(feature, arch=arch) for feature in (BF16, MXFP8, WGRAD))


@pytest.mark.parametrize("arch", ["gfx000", "gfx942", "gfx950:sramecc+", "generic", "../gfx1250", "a b"])
def test_an_architecture_without_features(arch):
    assert capabilities.features(arch) == {}
    assert not any(capabilities.has(feature, arch=arch) for feature in (BF16, MXFP8, WGRAD))


def test_an_unknown_feature():
    assert not capabilities.has("no.such.feature", arch="gfx1250")
    assert not capabilities.has("", arch="gfx1250")


def test_default_arch_is_the_current_device(monkeypatch):
    monkeypatch.setattr(device, "device_arch", lambda device=None: "gfx1250")
    assert capabilities.has(BF16)
    assert capabilities.features()[BF16]
    monkeypatch.setattr(device, "device_arch", lambda device=None: "")
    assert not capabilities.has(BF16)
    assert capabilities.features() == {}


def test_cli(capsys):
    assert capabilities._main(["--arch", "gfx1250", BF16, MXFP8]) == 0
    assert capsys.readouterr().out.split() == ["True", "True"]
    assert capabilities._main(["--arch", "gfx1250", BF16, "no.such.feature"]) == 1
    assert capsys.readouterr().out.split() == ["True", "False"]
    assert capabilities._main(["--arch", "gfx1250"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{feature} {answer}" for feature, answer in capabilities.features("gfx1250").items()]


def test_the_query_imports_neither_a_framework_nor_a_kernel():
    # A launch script asks before anything else is set up; it must stay cheap and unable to fail
    # on a kernel module's import.
    code = (
        "import sys\n"
        "for name in ('torch', 'jax', 'flydsl', 'triton'): sys.modules[name] = None\n"
        "from primus_turbo import capabilities\n"
        "assert capabilities.features('gfx1250') and all(capabilities.features('gfx1250').values())\n"
        "bad = [m for m in sys.modules if m.startswith(('primus_turbo.common.flydsl', 'primus_turbo.pytorch',\n"
        "       'primus_turbo.kernels.gemm', 'primus_turbo.kernels.grouped_gemm'))]\n"
        "assert not bad, bad\n"
    )
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=_PKG_DIR.parent, env=env
    )
    assert run.returncode == 0, run.stderr


# ---- a package that lacks something ----


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A copy of the FlyDSL Cells of gfx1250 and their components, which the queries read instead of
    the package."""
    cells = [cell.path for cell in kernels.discover(arch="gfx1250")[0] if cell.backend == "flydsl"]
    for path in (*cells, _PKG_DIR / "common/flydsl", _PKG_DIR / "common/operand_format"):
        ignore = shutil.ignore_patterns("__pycache__", "results.jsonl")
        shutil.copytree(path, tmp_path / path.relative_to(_PKG_DIR), ignore=ignore)
    monkeypatch.setattr(_cell, "PACKAGE_ROOT", tmp_path)
    assert capabilities.features("gfx1250") == {BF16: True, MXFP8: True, WGRAD: True}
    return tmp_path


def _the_cell(root, operator, harness, precision):
    """The one FlyDSL Cell of a contract in the copy."""
    (found,) = [
        cell
        for cell in kernels.discover(root, operator=operator, arch="gfx1250")[0]
        if (cell.harness, cell.backend) == (harness, "flydsl") and precision in cell.precisions
    ]
    return found


def _edit(cell, **changes):
    manifest = {**cell.manifest, **changes}
    (cell.path / "manifest.yaml").write_text(yaml.safe_dump(manifest))


CONTRACTS = {
    BF16: [("gemm", "gemm", "bf16")],
    MXFP8: [
        ("gemm", "gemm_mxfp8", "mxfp8_e4m3"),
        ("grouped_gemm", "grouped_gemm_mxfp8", "mxfp8_e4m3"),
        ("grouped_gemm", "grouped_gemm_mxfp8_variable_k", "mxfp8_e4m3"),
    ],
    WGRAD: [("grouped_gemm", "grouped_gemm_variable_k", "bf16")],
}
_EACH = [(feature, contract) for feature, contracts in CONTRACTS.items() for contract in contracts]


def _only_missing(feature):
    """The other features are not affected."""
    return {name: name != feature for name in (BF16, MXFP8, WGRAD)}


@pytest.mark.parametrize("feature, contract", _EACH)
def test_a_missing_kernel_reads_false(package, feature, contract):
    shutil.rmtree(_the_cell(package, *contract).path)
    assert capabilities.features("gfx1250") == _only_missing(feature)


@pytest.mark.parametrize("feature, contract", _EACH)
def test_a_missing_entry_function_reads_false(package, feature, contract):
    cell = _the_cell(package, *contract)
    file, symbol = list(cell.entries.values())[-1].split(":")
    source = (cell.path / file).read_text()
    assert f"def {symbol}(" in source
    (cell.path / file).write_text(source.replace(f"def {symbol}(", f"def _{symbol}("))
    assert capabilities.features("gfx1250") == _only_missing(feature)


@pytest.mark.parametrize("feature, contract", _EACH)
@pytest.mark.parametrize("changes", [{"status": "archived"}, {"frameworks": ["jax"]}, {"arch": 5}])
def test_an_archived_a_foreign_or_an_invalid_cell_reads_false(package, feature, contract, changes):
    _edit(_the_cell(package, *contract), **changes)
    assert capabilities.features("gfx1250") == _only_missing(feature)


@pytest.mark.parametrize("contract", CONTRACTS[MXFP8])
def test_the_mxfp8_gemms_need_cells_that_read_block16(package, contract):
    """A Cell of an MXFP8 GEMM that reads row-major operands is not the one the gfx1250 front end calls."""
    cell = _the_cell(package, *contract)
    manifest = {key: value for key, value in cell.manifest.items() if key != "operand_format"}
    (cell.path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    assert capabilities.features("gfx1250") == _only_missing(MXFP8)


@pytest.mark.parametrize("takes", [{"out": ["same", "fp32"]}, {"write": ["overwrite", "add"]}])
def test_accumulation_needs_a_cell_that_takes_it(package, takes):
    """Still a valid Cell of the contract: one that only overwrites, and one that adds to a bf16 ``out`` alone."""
    _edit(_the_cell(package, *CONTRACTS[WGRAD][0]), takes=takes)
    assert _the_cell(package, *CONTRACTS[WGRAD][0]).manifest["takes"] == takes
    assert capabilities.features("gfx1250") == _only_missing(WGRAD)


def test_mxfp8_needs_the_quantizers(package):
    quantizers = package / "common/flydsl/quantization/gfx1250/mxfp8_quant_kernel.py"
    source = quantizers.read_text()
    for name in ("quant_mxfp8", "grouped_quant_mxfp8"):
        quantizers.write_text(source.replace(f"def {name}(", f"def _{name}("))
        assert capabilities.features("gfx1250") == _only_missing(MXFP8), name
    quantizers.unlink()
    assert capabilities.features("gfx1250") == _only_missing(MXFP8)


def test_a_missing_component_reads_false(package):
    (package / "common/flydsl/prims/component.yaml").unlink()  # what the quantizers are built from
    assert capabilities.features("gfx1250") == _only_missing(MXFP8)
    shutil.rmtree(package / "common/flydsl/buffer_ops")  # what every one of these kernels is built from
    assert not any(capabilities.features("gfx1250").values())


def test_a_missing_component_of_the_operator_reads_false(package):
    """A Cell names a component of its operator by its path under kernels/: ``<operator>/_common/<path>``."""
    cell = _the_cell(package, "gemm", "gemm", "bf16")
    _edit(cell, common_deps=[*cell.common_deps, "gemm/_common/blocks"])
    assert capabilities.features("gfx1250") == _only_missing(BF16)
    component = package / "kernels/gemm/_common/blocks/component.yaml"
    component.parent.mkdir(parents=True)
    component.write_text(yaml.safe_dump({"owner": "turbo-core", "description": "blocks"}))
    assert all(capabilities.features("gfx1250").values())


@pytest.mark.parametrize("feature, contract", _EACH)
def test_another_cell_of_the_contract_needs_no_registration(package, feature, contract):
    """A Cell is found by its own manifest: one with another name, in the place of today's or beside
    it, is all that a change of kernel takes."""
    old = _the_cell(package, *contract).path
    new = old.with_name("the_next_flydsl")
    shutil.copytree(old, new)
    assert capabilities.features("gfx1250")[feature]
    shutil.rmtree(old)
    assert capabilities.features("gfx1250") == {BF16: True, MXFP8: True, WGRAD: True}
    shutil.rmtree(new)
    assert capabilities.features("gfx1250") == _only_missing(feature)


# ---- the architecture directories of the components ----


def _arch_packages():
    found = [p.parent.relative_to(_PKG_DIR) for p in (_PKG_DIR / "common").rglob("gfx*/__init__.py")]
    return sorted(d.as_posix() for d in found)


def test_the_arch_packages_are_found():
    # the list of the next test is read from the tree: an empty one would run no test
    assert "common/flydsl/quantization/gfx1250" in _arch_packages()


@pytest.mark.parametrize("package_dir", _arch_packages())
def test_an_arch_package_module_imports_nothing(package_dir):
    """The kernel modules below it are imported one by one, on first use. An import here would load
    them whenever one of them is asked for, and one that cannot import would take the others with it."""
    source = (_PKG_DIR / package_dir / "__init__.py").read_text()
    assert not [n for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Import, ast.ImportFrom))]
