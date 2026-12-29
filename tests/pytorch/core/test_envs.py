###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What ``envs`` offers code that changes its variables at run time (integrations such as Primus do)."""

import os

import primus_turbo.common.envs as envs

NAME = "PRIMUS_TURBO_STRICT_DISPATCH"


def test_set_env_is_read_back_though_the_value_was_cached(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    envs.reset_cache(NAME)
    assert envs.PRIMUS_TURBO_STRICT_DISPATCH is False
    try:
        envs.set_env(NAME, "1")
        assert os.environ[NAME] == "1" and envs.PRIMUS_TURBO_STRICT_DISPATCH is True
        envs.set_env(NAME, None)
        assert NAME not in os.environ and envs.PRIMUS_TURBO_STRICT_DISPATCH is False
    finally:
        envs.set_env(NAME, None)


def test_without_the_cache_every_read_sees_the_environment(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    envs.disable_envs_cache()
    try:
        assert envs.PRIMUS_TURBO_STRICT_DISPATCH is False
        monkeypatch.setenv(NAME, "1")
        assert envs.PRIMUS_TURBO_STRICT_DISPATCH is True
    finally:
        envs.enable_envs_cache()
        envs.reset_cache(NAME)


def test_set_env_refuses_a_variable_it_does_not_declare():
    try:
        envs.set_env("PRIMUS_TURBO_NO_SUCH_VARIABLE", "1")
    except AttributeError:
        return
    raise AssertionError("set_env wrote an undeclared variable")
