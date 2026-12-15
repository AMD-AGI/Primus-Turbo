###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``AttentionConfig`` (host only, no GPU kernel): defaults leave every opt-in path off, YAML-shaped mappings and CLI strings
are coerced, a typo is an error, and the module reads no environment variable."""

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

import primus_turbo.pytorch.core.attention_config as attention_config
from primus_turbo.pytorch.core.attention_config import (
    AttentionConfig,
    attention_config_override,
    get_attention_config,
    set_attention_config,
)


@pytest.fixture(autouse=True)
def _restore():
    with attention_config_override(AttentionConfig()):
        yield


def test_defaults_leave_every_path_off():
    c = AttentionConfig()
    assert (c.v4_bf16_fwd, c.v4_min_seq_kv) == (False, 1024)
    assert get_attention_config() == c


def test_yaml_mapping_round_trip():
    yaml_like = {"v4_bf16_fwd": True, "v4_min_seq_kv": 512}
    c = AttentionConfig.from_dict(yaml_like)
    assert c == AttentionConfig(v4_bf16_fwd=True, v4_min_seq_kv=512)
    assert set_attention_config(yaml_like) == c and get_attention_config() == c
    assert AttentionConfig.from_dict(None) == AttentionConfig()


def test_unknown_keys_and_bad_values_raise():
    with pytest.raises(ValueError, match="unknown attention option"):
        AttentionConfig.from_dict({"v4_bf16": True})
    with pytest.raises(ValueError, match="v4_min_seq_kv"):
        AttentionConfig(v4_min_seq_kv=-1)


def test_cli_override_strings_are_coerced():
    c = AttentionConfig.from_dict({"v4_bf16_fwd": "true", "v4_min_seq_kv": "0"})
    assert c.v4_bf16_fwd is True and c.v4_min_seq_kv == 0
    assert AttentionConfig.from_dict({"v4_bf16_fwd": "Off"}).v4_bf16_fwd is False
    with pytest.raises(ValueError, match="true or false"):
        AttentionConfig.from_dict({"v4_bf16_fwd": "maybe"})
    with pytest.raises(ValueError, match="integer"):
        AttentionConfig.from_dict({"v4_min_seq_kv": "many"})


def test_config_is_frozen_and_hashable():
    c = AttentionConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.v4_bf16_fwd = True
    assert hash(AttentionConfig(v4_bf16_fwd=True)) == hash(AttentionConfig.from_dict({"v4_bf16_fwd": True}))


def test_set_none_resets_to_defaults_and_override_restores():
    set_attention_config({"v4_bf16_fwd": True})
    assert get_attention_config().v4_bf16_fwd
    set_attention_config(None)
    assert get_attention_config() == AttentionConfig()
    with attention_config_override({"v4_bf16_fwd": True}):
        assert get_attention_config().v4_bf16_fwd
    assert not get_attention_config().v4_bf16_fwd


def test_override_restores_after_an_exception():
    with pytest.raises(RuntimeError):
        with attention_config_override({"v4_min_seq_kv": 7}):
            raise RuntimeError("boom")
    assert get_attention_config().v4_min_seq_kv == 1024


def test_nested_option_groups_are_built_from_mappings(monkeypatch):
    """The config stays extensible: a field whose type is a dataclass is built from a mapping, with the same
    unknown-key check, so later option groups need no new parsing code."""

    @dataclass(frozen=True)
    class Group:
        enabled: bool = False
        size: int = 4

    @dataclass(frozen=True)
    class Extended(AttentionConfig):
        group: Group = dataclasses.field(default_factory=Group)

    c = Extended.from_dict({"v4_bf16_fwd": True, "group": {"enabled": True, "size": 8}})
    assert c.group == Group(enabled=True, size=8) and c.v4_bf16_fwd
    with pytest.raises(ValueError, match="unknown group option"):
        Extended.from_dict({"group": {"enable": True}})


def test_coercion_survives_string_annotations():
    """Quoted 'true' / '40' coerce through the resolved type hints (not through the identity of ``f.type``)."""
    c = AttentionConfig.from_dict({"v4_bf16_fwd": "True", "v4_min_seq_kv": " 40 "})
    assert c.v4_bf16_fwd is True and c.v4_min_seq_kv == 40


def test_module_reads_no_environment_variable():
    src = Path(attention_config.__file__).read_text()
    assert not re.search(r"os\.environ|getenv|import envs|common\.envs|envs\.", src)
