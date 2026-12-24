###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""tools/ci/coverage_subprocess.py, which measures the processes the tests launch. Host-only."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[3] / "tools" / "ci" / "coverage_subprocess.py"

# primus_turbo imports an installed package half way; every line of it is still measured.
PRIMUS_TURBO = """import sys
def branch(x):
    if x:
        return 1
    return 2
branch(0)
import installed
branch(1)
print(installed.TRACED, sys.gettrace() is not None)
"""


@pytest.mark.parametrize("measured", [True, False])
def test_installed_packages_are_imported_untraced(tmp_path, measured):
    site = tmp_path / "site-packages"
    site.mkdir()
    (site / "installed.py").write_text("import sys\nTRACED = sys.gettrace() is not None\n")
    (site / "coverage_subprocess.py").write_text(HELPER.read_text())
    (tmp_path / "primus_turbo.py").write_text(PRIMUS_TURBO)
    config = tmp_path / "coverage.ini"
    config.write_text(f"[run]\nbranch = true\nsource = {tmp_path}\nomit = {site}/*\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COV", "PYTEST"))}
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(site)))
    if measured:
        env["COVERAGE_PROCESS_START"] = str(config)

    def python(*args):
        command = [sys.executable, *args]
        return subprocess.run(
            command, cwd=tmp_path, env=env, check=True, capture_output=True, text=True
        ).stdout

    out = python("-c", "import coverage_subprocess, primus_turbo")
    assert out.split() == ["False", str(measured)]
    assert (tmp_path / ".coverage").exists() == measured
    if measured:
        del env["COVERAGE_PROCESS_START"]
        python("-m", "coverage", "json", f"--rcfile={config}", "-o", "report.json")
        (report,) = json.loads((tmp_path / "report.json").read_text())["files"].values()
        assert not report["missing_lines"] and not report["missing_branches"]
