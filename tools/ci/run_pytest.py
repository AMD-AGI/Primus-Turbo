###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""pytest for a CI step that is retried: the retry runs only the tests that failed, when that is enough.

    python3 tools/ci/run_pytest.py <pytest arguments>

Run again with the same arguments, it adds ``--last-failed`` if the run before finished every test it collected and
some failed; a test whose xdist worker died, as a per-test timeout ends it, counts as failed. After anything else (a
timeout of the step, no worker left, a collection or internal error) it runs them all.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest


class Progress:
    """The tests collected and finished, seen from the main process with or without xdist."""

    def __init__(self):
        self.collected, self.finished, self.broken = set(), set(), False

    def pytest_collection_finish(self, session):
        self.collected.update(item.nodeid for item in session.items)

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, ids):
        self.collected.update(ids)

    def pytest_collectreport(self, report):
        self.broken |= report.failed

    def pytest_runtest_logfinish(self, nodeid):  # not called for the test a worker crashed in
        self.finished.add(nodeid)

    @pytest.hookimpl(optionalhook=True)
    def pytest_handlecrashitem(self, crashitem):
        self.finished.add(crashitem)  # xdist reports it as failed and gives the rest to a new worker


def main(args):
    # A cache of its own for each command line, so that no step reads another's failures.
    cache = Path(".pytest_cache", f"ci-{hashlib.sha256(repr(args).encode()).hexdigest()[:12]}").resolve()
    lastfailed, complete = cache / "v/cache/lastfailed", cache / "complete"
    failed = set(json.loads(lastfailed.read_text())) if complete.exists() else set()
    if failed:
        complete.unlink()
        names = ", ".join(sorted(failed)[:20]) + (", ..." if len(failed) > 20 else "")
        print(f"::warning title=Retrying only the {len(failed)} failed tests::{names}", flush=True)
        args = [*args, "--last-failed"]
    else:
        shutil.rmtree(cache, ignore_errors=True)

    progress = Progress()
    code = pytest.main([*args, "-o", f"cache_dir={cache}"], plugins=[progress])
    if missing := failed - progress.finished:
        print(f"::error::The retry did not run {', '.join(sorted(missing))}", flush=True)
        return code or 1
    if (
        code == pytest.ExitCode.TESTS_FAILED
        and not progress.broken
        and progress.finished >= progress.collected
        and lastfailed.exists()
    ):
        complete.touch()
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
