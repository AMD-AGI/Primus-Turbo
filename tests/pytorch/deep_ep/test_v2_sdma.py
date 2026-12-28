###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host side of the DeepEP V2 SDMA path (``primus_turbo.pytorch.deep_ep.v2_sdma``): the config and each
architecture's default, the ranks' agreement on using the queues, a build without the queues, the stream
order, and the packet encoding of each architecture. The queue pool is replaced by a stand-in, so no GPU
runs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from primus_turbo.pytorch.deep_ep import v2_sdma

# Host-only: the same on every GPU, gfx1250 included.
pytestmark = pytest.mark.gfx1250


@pytest.mark.parametrize(
    "config, expected, enabled",
    [
        (v2_sdma.V2SdmaConfig(), (1024, 0), True),
        (v2_sdma.V2SdmaConfig(dispatch_chunk_rows=512), (1024, 512), True),
        (v2_sdma.V2SdmaConfig(256, 2048), (256, 2048), True),
        (v2_sdma.V2SdmaConfig(0, 512), (0, 512), True),
        (v2_sdma.V2SdmaConfig(0, 0), (0, 0), False),
    ],
)
def test_config(config, expected, enabled):
    for arch in ("gfx950", "gfx1250"):
        checked = v2_sdma.checked_v2_sdma_config(config, arch)
        assert tuple(checked) == expected
        assert checked.enabled == enabled


@pytest.mark.parametrize(
    "arch, expected",
    [("gfx950", (1024, 512)), ("gfx1250", (0, 0)), ("gfx942", (0, 0))],
)
def test_default_config_of_each_architecture(arch, expected):
    """No config: both operations on SDMA on gfx950, both on the CUs elsewhere."""
    assert tuple(v2_sdma.default_v2_sdma_config(arch)) == expected
    assert tuple(v2_sdma.checked_v2_sdma_config(None, arch)) == expected


@pytest.mark.parametrize(
    "fields, name",
    [
        ({"combine_chunk_rows": -4}, "combine_chunk_rows"),
        ({"combine_chunk_rows": 64.0}, "combine_chunk_rows"),
        ({"dispatch_chunk_rows": -1}, "dispatch_chunk_rows"),
        ({"dispatch_chunk_rows": True}, "dispatch_chunk_rows"),
    ],
)
def test_config_rejects_bad_chunk_rows(fields, name):
    with pytest.raises(ValueError, match=f"V2SdmaConfig.{name}"):
        v2_sdma.checked_v2_sdma_config(v2_sdma.V2SdmaConfig(**fields), "gfx950")


def test_config_rejects_other_types():
    with pytest.raises(TypeError, match="V2SdmaConfig"):
        v2_sdma.checked_v2_sdma_config((1024, 0), "gfx950")


def test_pools_agreed():
    """Every rank decides from the same list: all use their queues, or none does."""
    assert v2_sdma.pools_agreed([None, None], explicit=True)
    assert v2_sdma.pools_agreed([None, None], explicit=False)
    with pytest.raises(RuntimeError, match="rank 1: no queue"):
        v2_sdma.pools_agreed([None, "no queue"], explicit=True)
    assert not v2_sdma.pools_agreed([None, "no queue"], explicit=False)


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


@pytest.mark.parametrize("peer", [(0, 0), (1024, 512)])
def test_cu_rank_checks_peer_switches(monkeypatch, peer):
    """The CU rank must not leave its peer waiting in the setup collective."""
    from primus_turbo.pytorch.deep_ep import flydsl_intranode as intra

    # Exercise the call site as well as the collective, with no device or KFD.
    rt = object.__new__(intra.FlyDSLIntranodeV2Runtime)
    rt.num_nvl_bytes = intra.DATA_OFFSET + 128
    rt.rank, rt.num_ranks, rt.group = 0, 2, object()
    rt.symm, rt.buffer_ptrs = Mock(), object()
    rt.sdma_config, rt.sdma_explicit = v2_sdma.V2SdmaConfig(0, 0), True
    monkeypatch.setattr(intra.torch, "zeros", Mock())
    monkeypatch.setattr(intra.torch.cuda, "current_device", lambda: 0)
    kfd = Mock(side_effect=AssertionError("CU rank must not probe KFD"))
    monkeypatch.setattr(intra, "kfd_node", kfd)

    def gather(ranks, mine, group):
        assert group is rt.group
        ranks[:] = [mine, (None, peer, True, None)]

    collective = Mock(side_effect=gather)
    monkeypatch.setattr(intra.dist, "all_gather_object", collective)
    if peer == (0, 0):
        rt._init_state()
        assert rt.sdma is None and rt.kernel_ptrs is rt.buffer_ptrs
    else:
        with pytest.raises(RuntimeError, match="differ between ranks"):
            rt._init_state()
    collective.assert_called_once()
    kfd.assert_not_called()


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


class _Stream:
    """Stands in for a ``torch.cuda.Stream``: records the events it waits for."""

    def __init__(self, handle):
        self.cuda_stream = handle
        self.waited = []

    def record_event(self):
        return ("event", self.cuda_stream)

    def wait_event(self, event):
        self.waited.append(event)


def test_order_waits_for_the_last_stream(pools):
    queues = v2_sdma.v2_sdma_queues(0, [101])
    first, second = _Stream(0x10), _Stream(0x20)
    queues.order(first)
    queues.order(first)
    assert first.waited == []
    queues.order(second)
    assert second.waited == [("event", 0x10)]
    queues.order(first)
    assert first.waited == [("event", 0x20)]
    # the stream belongs to the pool: another pool takes its own
    other = _Stream(0x30)
    v2_sdma.v2_sdma_queues(0, [102]).order(other)
    assert other.waited == []


def test_architectures_name_a_known_packet_encoding():
    from primus_turbo.flydsl.deep_ep import arch, sdma

    named = {traits.sdma_packets for traits in arch._TRAITS.values() if traits.sdma_packets}
    assert {"sdma4", "sdma7"} <= named and named <= set(sdma.ENCODINGS)
