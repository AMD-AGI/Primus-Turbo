###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Start coverage in the Python processes the tests launch, but not trace the imports of installed packages.

CI copies this file into site-packages with a ``.pth`` that imports it. Coverage sees every call of a process,
measured or not: importing aiter takes 5 s with it and 2 s without, in every rank of the distributed tests that
load FlyDSL kernels from the AOT cache. Installed packages do not import or call primus_turbo while they are
imported, so no measured line is lost.
"""

import sys
from importlib.machinery import SourceFileLoader

import coverage

_exec_module = SourceFileLoader.exec_module


def _exec_module_untraced(self, module):
    trace = sys.gettrace()
    if trace is None or "/site-packages/" not in self.path:
        return _exec_module(self, module)
    sys.settrace(None)
    try:
        return _exec_module(self, module)
    finally:
        sys.settrace(trace)


# None unless COVERAGE_PROCESS_START is set; coverage's own .pth may have started it already
if coverage.process_startup() or coverage.Coverage.current():
    SourceFileLoader.exec_module = _exec_module_untraced
