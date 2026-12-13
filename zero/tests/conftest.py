###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero tests, for MI455X (gfx1250) and MI355X (gfx950): each skips without primus_zero._C or on
a GPU it does not cover. A multi-GPU entry launches its file under torchrun itself.

    pytest zero/tests
"""


def pytest_configure(config):
    config.addinivalue_line("markers", "multigpu: mark test as requiring multiple GPUs")
