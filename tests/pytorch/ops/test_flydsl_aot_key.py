###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The sources whose contents aiter's persistent FlyDSL cache hashes for a launcher module
(``launch_cache._sources_of``). Nothing here traces or launches, so it runs without a GPU."""

import hashlib
import os
import textwrap

import pytest

from primus_turbo.common.flydsl.launch_cache import launch_cache


def _tree(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))


def _digest(files):
    return hashlib.sha256(b"".join(open(f, "rb").read() for f in files)).hexdigest()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A primus_turbo with ``a`` importing ``b`` (relative) and ``c`` (absolute, in a
    function), ``e`` imports by a computed name, ``d`` is imported by nothing."""
    _tree(
        tmp_path,
        {
            "primus_turbo/__init__.py": "",
            "primus_turbo/common/__init__.py": "",
            "primus_turbo/common/flydsl/__init__.py": "",
            "primus_turbo/common/flydsl/a.py": "from . import b\nimport torch\n",
            "primus_turbo/common/flydsl/b.py": "def f():\n    from primus_turbo.common.flydsl.c import g\n",
            "primus_turbo/common/flydsl/c.py": "g = 1\n",
            "primus_turbo/common/flydsl/d.py": "x = 1\n",
            "primus_turbo/common/flydsl/dyn/__init__.py": "",
            "primus_turbo/common/flydsl/dyn/e.py": "import importlib\nm = importlib.import_module('primus_turbo.common.flydsl.dyn.' + 'f')\n",
            "primus_turbo/common/flydsl/dyn/f.py": "",
        },
    )
    monkeypatch.setattr(launch_cache, "_ROOT", str(tmp_path))
    launch_cache._imports.cache_clear()
    yield tmp_path / "primus_turbo" / "common" / "flydsl"
    launch_cache._imports.cache_clear()


def test_sources_are_the_module_and_what_it_imports(tree):
    names = {os.path.relpath(f, tree) for f in launch_cache._sources_of(str(tree / "a.py"))}
    assert names == {"__init__.py", "a.py", "b.py", "c.py"}  # "from . import b" reads the package too


def test_computed_import_stands_for_its_directory(tree):
    names = {os.path.relpath(f, tree) for f in launch_cache._sources_of(str(tree / "dyn" / "e.py"))}
    assert names == {"dyn/__init__.py", "dyn/e.py", "dyn/f.py"}


def test_edit_changes_the_key_only_of_modules_that_import_it(tree):
    sources = launch_cache._sources_of(str(tree / "a.py"))
    before = _digest(sources)
    (tree / "d.py").write_text("x = 2  # unrelated\n")
    assert launch_cache._sources_of(str(tree / "a.py")) == sources
    assert _digest(sources) == before
    (tree / "c.py").write_text("g = 2\n")
    assert _digest(sources) != before


def test_kernel_sources_leave_out_unrelated_kernels():
    cells = os.path.join(launch_cache._ROOT, "primus_turbo", "kernels", "grouped_gemm", "gfx950")
    # a Cell whose tuned launches go through the cache (common/flydsl/autotune)
    sources = launch_cache._sources_of(os.path.join(cells, "mxfp8_nt_grouped_m_flydsl", "src", "entry.py"))
    assert os.path.realpath(launch_cache.__file__) in sources
    assert os.path.join(cells, "mxfp8_nt_grouped_m_flydsl", "src", "config.py") in sources
    assert not [s for s in sources if s.startswith(os.path.join(cells, "mxfp8_nt_variable_k_flydsl"))]
