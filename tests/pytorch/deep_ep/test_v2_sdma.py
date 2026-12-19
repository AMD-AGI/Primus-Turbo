###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host side of the DeepEP V2 SDMA path (``primus_turbo.pytorch.deep_ep.v2_sdma``): the config, a build
without the queues, the one-stream rule, and the packet encoding of each architecture. The queue pool is
replaced by a stand-in, so no GPU runs."""

from types import SimpleNamespace

import pytest

from primus_turbo.pytorch.deep_ep import v2_sdma

# Host-only: the same on every GPU, gfx1250 included.
pytestmark = pytest.mark.gfx1250


@pytest.mark.parametrize(
    "config, expected",
    [
        (None, (0, 0)),
        (v2_sdma.V2SdmaConfig(), (1024, 0)),
        (v2_sdma.V2SdmaConfig(dispatch_chunk_rows=512), (1024, 512)),
        (v2_sdma.V2SdmaConfig(256, 2048), (256, 2048)),
    ],
)
def test_config(config, expected):
    checked = v2_sdma.checked_v2_sdma_config(config)
    assert tuple(checked) == expected
    assert checked.enabled == (config is not None)


@pytest.mark.parametrize(
    "fields, name",
    [
        ({"combine_chunk_rows": 0}, "combine_chunk_rows"),
        ({"combine_chunk_rows": -4}, "combine_chunk_rows"),
        ({"combine_chunk_rows": 64.0}, "combine_chunk_rows"),
        ({"dispatch_chunk_rows": -1}, "dispatch_chunk_rows"),
        ({"dispatch_chunk_rows": True}, "dispatch_chunk_rows"),
    ],
)
def test_config_rejects_bad_chunk_rows(fields, name):
    with pytest.raises(ValueError, match=f"V2SdmaConfig.{name}"):
        v2_sdma.checked_v2_sdma_config(v2_sdma.V2SdmaConfig(**fields))


def test_config_rejects_other_types():
    with pytest.raises(TypeError, match="V2SdmaConfig"):
        v2_sdma.checked_v2_sdma_config((1024, 0))


class _Pools:
    """Stands in for ``_C.deep_ep_v2_sdma``: records the pools asked for."""

    def __init__(self):
        self.made = []

    def kfd_node(self, device):
        return 100 + device

    def queue_pool(self, device, peer_nodes):
        self.made.append((device, tuple(peer_nodes)))
        return SimpleNamespace(
            device_queues=0x1000,
            num_queues=len(peer_nodes),
            ring_bytes=1 << 18,
            engines=[2] * len(peer_nodes),
        )


@pytest.fixture
def pools(monkeypatch):
    stand_in = _Pools()
    monkeypatch.setattr(v2_sdma, "_module", lambda: stand_in)
    monkeypatch.setattr(v2_sdma, "_POOLS", {})
    return stand_in


def test_build_without_queues_raises(monkeypatch):
    monkeypatch.setattr(v2_sdma, "_module", lambda: None)
    monkeypatch.setattr(v2_sdma, "_POOLS", {})
    assert not v2_sdma.v2_sdma_available()
    with pytest.raises(RuntimeError, match="no DeepEP V2 SDMA queues"):
        v2_sdma.v2_sdma_queues(0, [101])
    with pytest.raises(RuntimeError, match="no DeepEP V2 SDMA queues"):
        v2_sdma.kfd_node(0)


def test_pool_per_device_and_peers(pools):
    first = v2_sdma.v2_sdma_queues(0, [101, 102, 103])
    assert v2_sdma.v2_sdma_queues(0, (101, 102, 103)) is first
    assert (first.num_queues, first.engines) == (3, [2, 2, 2])
    other = v2_sdma.v2_sdma_queues(0, [101])
    assert other is not first
    assert pools.made == [(0, (101, 102, 103)), (0, (101,))]
    assert v2_sdma.kfd_node(3) == 103


def test_one_stream(pools):
    queues = v2_sdma.v2_sdma_queues(0, [101])
    queues.check_stream(SimpleNamespace(cuda_stream=0x10))
    queues.check_stream(SimpleNamespace(cuda_stream=0x10))
    with pytest.raises(RuntimeError, match="one stream, first 0x10, now 0x20"):
        queues.check_stream(SimpleNamespace(cuda_stream=0x20))
    # the stream belongs to the pool: another pool takes its own
    v2_sdma.v2_sdma_queues(0, [102]).check_stream(SimpleNamespace(cuda_stream=0x20))


def test_architectures_name_a_known_packet_encoding():
    from primus_turbo.flydsl.deep_ep import arch, sdma

    named = {traits.sdma_packets for traits in arch._TRAITS.values() if traits.sdma_packets}
    assert {"sdma4", "sdma7"} <= named and named <= set(sdma.ENCODINGS)
