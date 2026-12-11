###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* tests, for MI455X (gfx1250) only: each skips on any other GPU or without
primus_turbo.zero._C. A multi-GPU entry launches its file under torchrun itself.

    pytest zero/tests
"""

import pytest

import primus_turbo.common.envs as envs


def pytest_configure(config):
    config.addinivalue_line("markers", "multigpu: mark test as requiring multiple GPUs")


@pytest.fixture(autouse=True)
def _fresh_envs_cache():
    """``primus_turbo.common.envs`` caches each variable at its first read, so a test that sets one
    would otherwise see the value an earlier test left in the cache."""
    envs.reset_cache()
    yield
    envs.reset_cache()
