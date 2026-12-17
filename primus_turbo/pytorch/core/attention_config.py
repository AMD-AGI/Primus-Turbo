###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Options of the attention ops that are not per-call arguments: one process-wide config object, set from Python
(for example from a YAML config), in the style of ``Float8QuantConfig`` (this module sits next to it).

    from primus_turbo.pytorch.core.attention_config import AttentionConfig, set_attention_config

    set_attention_config(AttentionConfig(v4_bf16_fwd=True))
    set_attention_config({"v4_bf16_fwd": True})  # same, from a mapping (YAML)

Every default leaves the opt-in paths off, so a process that never sets a config behaves as before. The config is a frozen
dataclass: a changed setting is a new object. Set it once at start-up, before the first attention call and before any
``torch.compile`` trace: a trace reads the config when it is traced, and changing it afterwards is not supported.

New options are added as fields of ``AttentionConfig``; a field whose type is itself a dataclass is built from a mapping
(``{"group": {"option": 1}}``) and unknown keys are rejected, so a typo cannot silently turn a feature off.
"""

import contextlib
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Iterator, Mapping, Optional, Union, get_type_hints

__all__ = [
    "AttentionConfig",
    "get_attention_config",
    "set_attention_config",
    "attention_config_override",
]

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def _coerce_scalars(obj) -> None:
    """bool / int fields accept the strings a CLI override delivers ("true", "40"); anything else malformed raises."""
    hints = get_type_hints(type(obj))  # robust against string annotations
    for f in fields(obj):
        v = getattr(obj, f.name)
        ftype = hints[f.name]
        if ftype is bool and not isinstance(v, bool):
            t = str(v).strip().lower()
            if t not in _TRUE | _FALSE:
                raise ValueError(f"{f.name} must be true or false, got {v!r}")
            object.__setattr__(obj, f.name, t in _TRUE)
        elif ftype is int and not isinstance(v, int):
            try:
                object.__setattr__(obj, f.name, int(str(v).strip()))
            except ValueError:
                raise ValueError(f"{f.name} must be an integer, got {v!r}") from None


def _from_mapping(cls, d: Mapping[str, Any], where: str):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"unknown {where} option(s) {unknown}; known: {sorted(known)}")
    return cls(**dict(d))


@dataclass(frozen=True)
class AttentionConfig:
    """Options of the opt-in attention paths; the defaults leave every path off.

    ``v4_bf16_fwd``: non-causal bf16 hd128 BSHD forward (with LSE, no dropout / bias / window) on AITER's MHA v4 kernel
    instead of v3 (gfx950; any other case falls back to v3). The path is taken only when aiter's ``fwd_hd128_bf16.co`` is on
    the allow-list of known-good objects (an object that is not on it, such as the racy one shipped by aiter v0.1.24.post1 to
    v0.1.27, is refused with one warning and v3 is used).
    ``v4_min_seq_kv``: smallest key / value length the v4 forward takes (shorter ones, e.g. cross-attention onto a short text
    context, stay on v3; 0 also takes cross-attention).

    Unlike ``Float8QuantConfig``, which is passed per call, this config is a process-wide setting (not thread-local): the
    flash-attention-compatible entry points are called deep inside model code, where a config argument cannot be threaded
    through.
    """

    v4_bf16_fwd: bool = False
    v4_min_seq_kv: int = 1024

    def __post_init__(self):
        _coerce_scalars(self)
        if self.v4_min_seq_kv < 0:
            raise ValueError(f"v4_min_seq_kv must be >= 0, got {self.v4_min_seq_kv}")
        hints = get_type_hints(type(self))
        for f in fields(self):  # nested option groups arrive as mappings from YAML
            v = getattr(self, f.name)
            if isinstance(v, Mapping) and is_dataclass(hints[f.name]):
                object.__setattr__(self, f.name, _from_mapping(hints[f.name], v, f.name))

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "AttentionConfig":
        """Build from a (YAML) mapping; unknown keys raise ValueError (a typo must not silently turn a feature off)."""
        return _from_mapping(cls, d or {}, "attention")


_CONFIG: Optional[AttentionConfig] = (
    None  # created on first use (building a config imports primus_turbo.pytorch)
)


def get_attention_config() -> AttentionConfig:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = AttentionConfig()
    return _CONFIG


def set_attention_config(config: Union[AttentionConfig, Mapping[str, Any], None]) -> AttentionConfig:
    """Install ``config`` (an ``AttentionConfig``, a mapping for ``AttentionConfig.from_dict``, or None: all defaults).
    Returns the installed config."""
    global _CONFIG
    if config is None:
        config = AttentionConfig()
    elif not isinstance(config, AttentionConfig):
        config = AttentionConfig.from_dict(config)
    _CONFIG = config
    return config


@contextlib.contextmanager
def attention_config_override(
    config: Union[AttentionConfig, Mapping[str, Any], None],
) -> Iterator[AttentionConfig]:
    """Install ``config`` for a ``with`` block (tests, comparisons) and restore the previous one."""
    prev = get_attention_config()
    try:
        yield set_attention_config(config)
    finally:
        set_attention_config(prev)
