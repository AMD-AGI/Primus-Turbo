###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.arch`` (architecture names and manifests) and ``primus_turbo.capabilities``.
Host-only: the same on every GPU."""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import primus_turbo
from primus_turbo import arch, capabilities
from primus_turbo.arch import gfx950, gfx1250

pytestmark = pytest.mark.gfx1250

_PKG_DIR = Path(primus_turbo.__file__).resolve().parent


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gfx1250", "gfx1250"),
        ("gfx1250:sramecc+:xnack-", "gfx1250"),
        ("GFX950:sramecc+", "gfx950"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_arch(name, expected):
    assert arch.normalize_arch(name) == expected


def test_device_arch_is_a_bare_gfx_id():
    # "" where this process has no ROCm device; on a device, an ID without target features.
    name = arch.device_arch()
    assert name == arch.normalize_arch(name)
    assert name == "" or name.startswith("gfx")


def test_manifest_lookup():
    assert arch.manifest("gfx1250") is gfx1250
    assert arch.manifest("gfx1250:sramecc+:xnack-") is gfx1250
    assert gfx1250.ARCH == "gfx1250" and gfx1250.ARCH in arch.KNOWN_ARCHS
    assert (
        arch.manifest("gfx000") is None and arch.manifest("__init__") is None and arch.manifest(None) is None
    )


def test_every_listed_module_is_in_the_package():
    """Not imported (a kernel package may refuse to import off its architecture): the file is there.
    tools/check_arch_layout.py holds the whole tree to the manifest; this is the part of it that
    also holds for an installed package."""
    for table in (gfx1250.KERNELS, gfx1250.IMPLS):
        for name, module in table.items():
            assert arch.module_file(module) is not None, f"{name}: no module {module}"
    for feature, needs in gfx1250.FEATURES.items():
        assert needs, feature
        for need in needs:
            if not need.startswith("files:"):  # build products: there only in a build for that architecture
                assert need.partition(":")[0] in {**gfx1250.KERNELS, **gfx1250.IMPLS}, (feature, need)
        assert arch.needs_of(feature, "gfx1250"), feature


def test_the_tree_matches_the_manifests():
    checker = _PKG_DIR.parent / "tools" / "check_arch_layout.py"
    if not checker.is_file() or not (_PKG_DIR.parent / "csrc").is_dir():
        # an installed package: tools/ is installed next to it, the sources the manifests list are not
        pytest.skip("the package is not in a source tree")
    run = subprocess.run([sys.executable, str(checker)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_has():
    assert capabilities.has("mega_moe.bf16", arch="gfx1250")
    assert capabilities.has("mega_moe.bf16", arch="gfx1250:sramecc+:xnack-")
    assert not capabilities.has("mega_moe.bf16", arch="gfx000")
    assert not capabilities.has("no.such.feature", arch="gfx1250")
    table = capabilities.features("gfx1250")
    assert set(table) == set(gfx1250.FEATURES)
    # every feature whose modules are part of the source is there; one that also needs build products
    # (the HipKittens code objects) is there exactly when they were built
    for feature, answer in table.items():
        files = [n for n in gfx1250.FEATURES[feature] if n.startswith("files:")]
        assert answer == all(any(_PKG_DIR.glob(n[len("files:") :])) for n in files), feature
    assert capabilities.features("gfx000") == {}


def test_gfx950_has_its_features_only():
    assert arch.manifest("gfx950:sramecc+:xnack-") is gfx950 and gfx950.ARCH in arch.KNOWN_ARCHS
    table = capabilities.features("gfx950")
    assert set(table) == set(gfx950.FEATURES) and all(table.values())
    assert capabilities.has("grouped_gemm.flydsl.bf16.wgrad_accum", arch="gfx950")
    assert not capabilities.has("mega_moe.bf16", arch="gfx950")
    assert not capabilities.has("normalization.flydsl.muse_norm_bwd", arch="gfx1250")


def test_a_feature_naming_something_unlisted_reads_false(monkeypatch):
    monkeypatch.setitem(gfx1250.FEATURES, "attention.flydsl.mha", ("no.such.family",))
    assert not capabilities.has("attention.flydsl.mha", arch="gfx1250")


def test_what_older_primus_releases_probe_is_still_there():
    """Primus releases that predate primus_turbo.capabilities look for two directories and import one
    function from one module path. Whoever moves one of them switches a feature off there without an
    error (keep an alias or a stub for a release)."""
    flydsl = _PKG_DIR / "flydsl"
    assert (flydsl / "attention" / "gfx1250").is_dir()
    assert (flydsl / "mega" / "gfx1250").is_dir()
    old = flydsl / "grouped_gemm" / "grouped_gemm_bf16_kernel_gfx1250.py"
    assert old.is_file() and "grouped_gemm_bf16_variable_k_accum_supported" in old.read_text()


def test_the_legacy_list_only_gets_shorter():
    """New gfx1250 kernels go in <op>/gfx1250/ (CONTRIBUTING.md). The layout check reports an entry that
    exempts nothing; that nothing is added is held here."""
    assert set(getattr(gfx1250, "LEGACY_TAGGED", ())) <= {
        "primus_turbo/flydsl/attention/gfx1250_sparse_mla/",
        "primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel_gfx1250.py",
    }


def _arch_packages():
    """The directories named gfx1250 in the package that the manifest does not list as a kernel family
    themselves: their package files are the ones the layout check counts in with what is listed below."""
    listed = {*gfx1250.KERNELS.values(), *gfx1250.IMPLS.values()}
    found = [p.parent.relative_to(_PKG_DIR) for p in _PKG_DIR.rglob("gfx1250/__init__.py")]
    return sorted(d.as_posix() for d in found if ".".join((_PKG_DIR.name, *d.parts)) not in listed)


def test_the_arch_packages_are_found():
    # the list of the next test is read from the tree: an empty one would run no test
    today = {"flydsl/attention/gfx1250", "flydsl/gemm/gfx1250", "flydsl/quantization/gfx1250"}
    assert today <= set(_arch_packages())


@pytest.mark.parametrize("package", _arch_packages())
def test_an_arch_package_module_imports_nothing(package):
    """The kernel modules below it are imported one by one, on first use. An import here would load
    them whenever one of them is asked for, and one that cannot import would take the others with it."""
    source = (_PKG_DIR / package / "__init__.py").read_text()
    assert not [n for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Import, ast.ImportFrom))]


def test_a_missing_module_reads_false(monkeypatch):
    monkeypatch.setitem(gfx1250.KERNELS, "attention.mha", "primus_turbo.flydsl.attention.no_such_package")
    assert not capabilities.has("attention.flydsl.mha", arch="gfx1250")
    assert capabilities.has("mega_moe.bf16", arch="gfx1250")


def test_default_arch_is_the_current_device(monkeypatch):
    monkeypatch.setattr(arch, "device_arch", lambda device=None: "gfx1250")
    assert capabilities.has("mega_moe.bf16")
    assert capabilities.features()["mega_moe.bf16"]
    monkeypatch.setattr(arch, "device_arch", lambda device=None: "")
    assert not capabilities.has("mega_moe.bf16")
    assert capabilities.features() == {}


def test_cli(capsys):
    assert capabilities._main(["--arch", "gfx1250", "mega_moe.bf16", "attention.flydsl.mha"]) == 0
    assert capsys.readouterr().out.split() == ["True", "True"]
    assert capabilities._main(["--arch", "gfx1250", "mega_moe.bf16", "no.such.feature"]) == 1
    assert capsys.readouterr().out.split() == ["True", "False"]
    assert capabilities._main(["--arch", "gfx1250"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{feature} {answer}" for feature, answer in capabilities.features("gfx1250").items()]


def test_the_query_imports_neither_torch_nor_a_kernel():
    # A launch script asks before anything else is set up; it must stay cheap and unable to fail
    # on a kernel module's import.
    code = (
        "import sys; from primus_turbo import capabilities; "
        "assert capabilities.has('mega_moe.bf16', arch='gfx1250'); "
        "bad = [m for m in sys.modules if m == 'torch' or m.startswith(('flydsl', 'primus_turbo.flydsl'))]; "
        "assert not bad, bad"
    )
    root = os.path.dirname(_PKG_DIR)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root)
    assert run.returncode == 0, run.stderr


# ---- tools/check_arch_layout.py on small trees: what it reports, not only that the real tree passes ----

_MANIFEST = """ARCH = "gfx1250"
PRODUCTS = ("MI455X",)
KERNELS = {kernels!r}
IMPLS = {impls!r}
SOURCES = ()
FEATURES = {{}}
"""


def _layout_errors(tmp_path, monkeypatch, files, kernels=None, impls=None, extra=""):
    """The checker's report on a tree of empty ``files`` (paths from the repository root) with a gfx1250
    manifest that lists ``kernels`` and ``impls`` (``extra``: more manifest source)."""
    path = _PKG_DIR.parent / "tools" / "check_arch_layout.py"  # next to the package, installed or not
    if not path.is_file():
        pytest.skip("tools/check_arch_layout.py is not next to the package")
    # a test writes one manifest path more than once: no bytecode that a same-size rewrite within the
    # second would be read back from
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location("_check_arch_layout", path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for name in ("csrc/keep.txt", "primus_turbo/arch/__init__.py", *files):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("")
    (tmp_path / "primus_turbo/arch/__init__.py").write_text('KNOWN_ARCHS = ("gfx950", "gfx1250")\n')
    manifest = _MANIFEST.format(kernels=kernels or {}, impls=impls or {}) + extra
    (tmp_path / "primus_turbo/arch/gfx1250.py").write_text(manifest)
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    errors = checker.check()[0]
    assert checker.main([]) == (1 if errors else 0)  # the exit status pre-commit acts on
    return errors


_X = "primus_turbo/flydsl/x"


def test_layout_check_passes_a_registered_tree(tmp_path, monkeypatch):
    files = [f"{_X}/gfx1250/__init__.py", f"{_X}/gfx1250/x_kernel.py", f"{_X}/x_kernel.py"]
    kernels = {"x": "primus_turbo.flydsl.x.gfx1250.x_kernel"}
    assert _layout_errors(tmp_path, monkeypatch, files, kernels) == []


def test_layout_check_reports_an_unregistered_tagged_path(tmp_path, monkeypatch):
    files = [f"{_X}/gfx1250/__init__.py", f"{_X}/gfx1250/x_kernel.py", f"{_X}/gfx1250/y_kernel.py"]
    kernels = {"x": "primus_turbo.flydsl.x.gfx1250.x_kernel"}
    errors = _layout_errors(tmp_path, monkeypatch, files, kernels)
    assert len(errors) == 1 and errors[0].startswith(f"{_X}/gfx1250/y_kernel.py: carries the gfx1250 tag"), (
        errors
    )


def test_layout_check_claims_only_the_init_of_an_arch_directory_in_use(tmp_path, monkeypatch):
    # nothing listed under the directory: its __init__.py is reported like any other tagged path
    errors = _layout_errors(tmp_path, monkeypatch, [f"{_X}/gfx1250/__init__.py"])
    assert [e.split(":")[0] for e in errors] == [f"{_X}/gfx1250/__init__.py"]
    # one level only: a package below the architecture directory is listed by name
    files = [f"{_X}/gfx1250/__init__.py", f"{_X}/gfx1250/sub/__init__.py", f"{_X}/gfx1250/sub/y_kernel.py"]
    kernels = {"y": "primus_turbo.flydsl.x.gfx1250.sub.y_kernel"}
    errors = _layout_errors(tmp_path, monkeypatch, files, kernels)
    assert [e.split(":")[0] for e in errors] == [f"{_X}/gfx1250/sub/__init__.py"]


def test_layout_check_reports_what_the_manifest_lists_but_the_tree_lacks(tmp_path, monkeypatch):
    errors = _layout_errors(tmp_path, monkeypatch, [], {"x": "primus_turbo.flydsl.x.gfx1250.x_kernel"})
    assert errors == [
        "primus_turbo/arch/gfx1250.py: KERNELS['x']: no module primus_turbo.flydsl.x.gfx1250.x_kernel"
    ]


def test_layout_check_reports_a_glued_tag_and_a_product_name(tmp_path, monkeypatch):
    errors = _layout_errors(tmp_path, monkeypatch, [f"{_X}/x_kernelgfx1250.py", f"{_X}/x_kernel_mi455x.py"])
    by_path = {e.split(":")[0]: e for e in errors}
    assert len(errors) == 2 and len(by_path) == 2, errors
    assert "must be a whole name segment" in by_path[f"{_X}/x_kernelgfx1250.py"]
    assert "not the product name" in by_path[f"{_X}/x_kernel_mi455x.py"]
    # every name of a path is read, also one inside an architecture directory
    kernels = {"x": "primus_turbo.flydsl.x.gfx1250.x_kernelgfx1250"}
    errors = _layout_errors(tmp_path / "inside", monkeypatch, [f"{_X}/gfx1250/x_kernelgfx1250.py"], kernels)
    assert len(errors) == 1 and "must be a whole name segment" in errors[0], errors


@pytest.mark.parametrize(
    "name, entry",
    [
        ("x_kernel_gfx1250.py", "x_kernel_gfx1250.py"),  # the tag in a file name
        ("gfx1250_x/x_kernel.py", "gfx1250_x/"),  # in a longer directory name
        ("gfx1250/x_kernel_gfx1250.py", "gfx1250/x_kernel_gfx1250.py"),  # again inside the directory
    ],
)
def test_layout_check_wants_the_architecture_as_a_directory_under_flydsl(tmp_path, monkeypatch, name, entry):
    files = [f"{_X}/{name}"]
    kernels = {"x": "primus_turbo.flydsl.x." + name[: -len(".py")].replace("/", ".")}
    errors = _layout_errors(tmp_path, monkeypatch, files, kernels)
    assert len(errors) == 1 and errors[0].startswith(f"{_X}/{name}: under primus_turbo/flydsl/"), errors
    # the manifest's legacy list exempts the name: a file by its path, a directory by its path and a slash
    legacy = f"LEGACY_TAGGED = ({f'{_X}/{entry}'!r},)\n"
    assert _layout_errors(tmp_path, monkeypatch, files, kernels, extra=legacy) == []
    # an entry is the tagged name itself: a shortened one, or a directory above the name, exempts
    # nothing and is reported for that too
    for other in (f"{_X}/{entry}"[:-1], f"{_X}/", "primus_turbo/"):
        wrong = f"LEGACY_TAGGED = ({other!r},)\n"
        assert len(_layout_errors(tmp_path, monkeypatch, files, kernels, extra=wrong)) == 2, other


def test_layout_check_reads_the_names_below_a_legacy_directory(tmp_path, monkeypatch):
    files = [
        f"{_X}/gfx1250_x/x_kernel.py",
        f"{_X}/gfx1250_x/y_kernel_gfx1250.py",
        f"{_X}/gfx1250_x/gfx1250_z/z.py",
    ]
    listed = f"SOURCES = ({f'{_X}/gfx1250_x'!r},)\n"
    # the entry of the directory is for its name: a tagged name below it is reported
    errors = _layout_errors(
        tmp_path, monkeypatch, files, extra=listed + f"LEGACY_TAGGED = ({f'{_X}/gfx1250_x/'!r},)\n"
    )
    assert sorted(e.split(":")[0] for e in errors) == sorted(files[1:]), errors
    # until it has an entry of its own
    entries = (f"{_X}/gfx1250_x/", files[1], f"{_X}/gfx1250_x/gfx1250_z/")
    assert _layout_errors(tmp_path, monkeypatch, files, extra=listed + f"LEGACY_TAGGED = {entries!r}\n") == []


def test_layout_check_keeps_the_tag_in_the_name_of_an_impl(tmp_path, monkeypatch):
    impl = "primus_turbo/pytorch/kernels/x/x_flydsl_gfx1250_impl.py"
    impls = {"x": "primus_turbo.pytorch.kernels.x.x_flydsl_gfx1250_impl"}
    assert _layout_errors(tmp_path, monkeypatch, [impl], impls=impls) == []


def test_layout_check_wants_a_tagged_directory_to_be_the_architecture_itself(tmp_path, monkeypatch):
    # outside primus_turbo/flydsl/ a file name carries the tag, and so does a directory named gfx1250
    sources = "SOURCES = ('csrc/kernels/x',)\n"
    files = ["csrc/kernels/x/x_gfx1250.cu", "csrc/kernels/x/gfx1250/y/y.hip"]
    assert _layout_errors(tmp_path, monkeypatch, files, extra=sources) == []
    # a directory that glues the tag to other text is reported, listed or not, unless the legacy list has it
    files = ["csrc/kernels/x/gfx1250_y/y.hip"]
    errors = _layout_errors(tmp_path, monkeypatch, files, extra=sources)
    assert len(errors) == 1 and errors[0].startswith(f"{files[0]}: a directory for the gfx1250 code"), errors
    legacy = "LEGACY_TAGGED = ('csrc/kernels/x/gfx1250_y/',)\n"
    assert _layout_errors(tmp_path, monkeypatch, files, extra=sources + legacy) == []


def test_layout_check_takes_a_file_or_a_directory_as_a_source(tmp_path, monkeypatch):
    files = ["csrc/kernels/x/x_gfx1250.cu", "csrc/kernels/x/y_gfx1250.cu", "csrc/kernels/x/gfx1250/z/z.hip"]
    # a directory is listed with what is under it, a file alone
    sources = "SOURCES = ('csrc/kernels/x/x_gfx1250.cu', 'csrc/kernels/x/gfx1250')\n"
    errors = _layout_errors(tmp_path, monkeypatch, files, extra=sources)
    assert [e.split(":")[0] for e in errors] == ["csrc/kernels/x/y_gfx1250.cu"], errors
    assert "carries the gfx1250 tag" in errors[0]


def test_layout_check_counts_the_hipified_twin_of_a_listed_source(tmp_path, monkeypatch):
    # a build tree (walked, not read from git) holds the x.hip that hipify writes next to x.cu
    files = ["csrc/kernels/x/x_gfx1250.cu", "csrc/kernels/x/x_gfx1250.hip", "csrc/kernels/x/y_gfx1250.hip"]
    sources = "SOURCES = ('csrc/kernels/x/x_gfx1250.cu',)\n"
    errors = _layout_errors(tmp_path, monkeypatch, files, extra=sources)
    assert [e.split(":")[0] for e in errors] == ["csrc/kernels/x/y_gfx1250.hip"], errors


@pytest.mark.parametrize(
    "entry",
    [
        f"{_X}/x_kernel_gfx1250.py",  # the code moved into the directory
        f"{_X}/gfx1250/x_kernel.py",  # a name that follows the rule
        "primus_turbo/pytorch/kernels/x/x_flydsl_gfx1250_impl.py",  # an impl keeps the tag in its file name
    ],
)
def test_layout_check_reports_a_legacy_entry_that_exempts_nothing(tmp_path, monkeypatch, entry):
    files = [
        f"{_X}/gfx1250/__init__.py",
        f"{_X}/gfx1250/x_kernel.py",
        "primus_turbo/pytorch/kernels/x/x_flydsl_gfx1250_impl.py",
    ]
    kernels = {"x": "primus_turbo.flydsl.x.gfx1250.x_kernel"}
    impls = {"x": "primus_turbo.pytorch.kernels.x.x_flydsl_gfx1250_impl"}
    errors = _layout_errors(
        tmp_path, monkeypatch, files, kernels, impls, extra=f"LEGACY_TAGGED = ({entry!r},)\n"
    )
    assert len(errors) == 1 and errors[0].startswith("primus_turbo/arch/gfx1250.py: LEGACY_TAGGED: "), errors
    assert f"{entry} exempts nothing" in errors[0]


def test_layout_check_leaves_kernel_cells_to_their_own_manifests(tmp_path, monkeypatch):
    # a Cell names its architecture in its manifest.yaml (primus_turbo.kernels checks it against the
    # directory), so adding a gfx1250 Cell does not edit primus_turbo/arch/gfx1250.py
    cell = "primus_turbo/kernels/x/gfx1250/some_cell"
    files = [f"{cell}/manifest.yaml", f"{cell}/src/entry.py", f"{cell}/tests/test_x.py"]
    assert _layout_errors(tmp_path, monkeypatch, files) == []
    # the same files anywhere else are still held to the manifest
    errors = _layout_errors(tmp_path, monkeypatch, ["primus_turbo/pytorch/kernels/x/gfx1250/entry.py"])
    assert len(errors) == 1 and "carries the gfx1250 tag" in errors[0], errors
