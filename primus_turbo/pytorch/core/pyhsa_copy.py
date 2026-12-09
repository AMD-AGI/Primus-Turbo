###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Peer copies on chosen SDMA engines through ROCr (``hsa_amd_memory_async_copy_on_engine``).

HIP picks the engine of a peer copy itself and gives every peer of a rank the lowest preferred one, so a
rank's copies to several peers share engines. This calls ROCr directly, in the process HIP already
initialized, so that each peer gets an engine of its own; completion and ordering go through HSA signals.
"""

from __future__ import annotations

import ctypes

import torch

_HSA_STATUS_SUCCESS = 0
_HSA_AGENT_INFO_DEVICE = 17
_HSA_DEVICE_TYPE_GPU = 1
_HSA_AMD_AGENT_INFO_BDFID = 0xA006
_HSA_AMD_AGENT_INFO_DOMAIN = 0xA00F
_HSA_SIGNAL_CONDITION_LT = 2
_HSA_WAIT_STATE_BLOCKED = 0
# a busy-wait signal: the only kind whose value a stream can write or wait on (hsa_amd_signal_value_pointer)
_HSA_AMD_SIGNAL_AMD_GPU_ONLY = 1


class HsaHandle(ctypes.Structure):
    """``hsa_agent_t`` / ``hsa_signal_t``: one 64-bit handle."""

    _fields_ = [("handle", ctypes.c_uint64)]


def _check(status: int, what: str) -> None:
    if status != _HSA_STATUS_SUCCESS:
        raise RuntimeError(f"{what} failed with HSA status 0x{status:x}")


def _loaded_hsa() -> ctypes.CDLL:
    """The libhsa-runtime64 HIP loaded: agents, signals and IPC-mapped pointers are the ones it knows."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libhsa-runtime64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    raise RuntimeError("libhsa-runtime64 is not loaded in this process")


def device_pci_location(device: int) -> tuple[int, int]:
    """(PCI domain, bus:device.function) of a HIP device, the key HSA agents are looked up by."""
    props = torch.cuda.get_device_properties(device)
    return props.pci_domain_id, (props.pci_bus_id << 8) | (props.pci_device_id << 3)


class Signal:
    """An HSA signal and the address of its value, which streams write and wait on."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        self.handle = HsaHandle()
        _check(
            lib.hsa_amd_signal_create(0, 0, None, _HSA_AMD_SIGNAL_AMD_GPU_ONLY, ctypes.byref(self.handle)),
            "hsa_amd_signal_create",
        )
        value_ptr = ctypes.c_void_p()
        _check(
            lib.hsa_amd_signal_value_pointer(self.handle, ctypes.byref(value_ptr)),
            "hsa_amd_signal_value_pointer",
        )
        self.value_ptr = value_ptr.value

    def arm(self, value: int) -> None:
        self.lib.hsa_signal_store_relaxed(self.handle, value)

    def wait_zero(self) -> None:
        self.lib.hsa_signal_wait_scacquire(
            self.handle, _HSA_SIGNAL_CONDITION_LT, 1, 2**63 - 1, _HSA_WAIT_STATE_BLOCKED
        )


class PeerCopier:
    """A rank's peer copies, each peer on its own SDMA engine of this GPU."""

    def __init__(self, local: tuple[int, int], peers: dict[int, tuple[int, int]]) -> None:
        lib = self.lib = _loaded_hsa()
        _check(lib.hsa_init(), "hsa_init")
        lib.hsa_agent_get_info.argtypes = [HsaHandle, ctypes.c_int, ctypes.c_void_p]
        lib.hsa_amd_signal_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(HsaHandle),
        ]
        lib.hsa_amd_signal_value_pointer.argtypes = [HsaHandle, ctypes.POINTER(ctypes.c_void_p)]
        lib.hsa_signal_store_relaxed.argtypes = [HsaHandle, ctypes.c_int64]
        lib.hsa_signal_wait_scacquire.argtypes = [
            HsaHandle,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.hsa_signal_wait_scacquire.restype = ctypes.c_int64
        lib.hsa_amd_memory_copy_engine_status.argtypes = [
            HsaHandle,
            HsaHandle,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.hsa_amd_memory_get_preferred_copy_engine.argtypes = [
            HsaHandle,
            HsaHandle,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
            ctypes.c_void_p,
            HsaHandle,
            ctypes.c_void_p,
            HsaHandle,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
            HsaHandle,
            ctypes.c_uint32,
            ctypes.c_bool,
        ]
        agents = {}
        visit_type = ctypes.CFUNCTYPE(ctypes.c_int, HsaHandle, ctypes.c_void_p)

        def visit(agent, _):
            kind = ctypes.c_int()
            lib.hsa_agent_get_info(agent, _HSA_AGENT_INFO_DEVICE, ctypes.byref(kind))
            if kind.value == _HSA_DEVICE_TYPE_GPU:
                bdf, domain = ctypes.c_uint32(), ctypes.c_uint32()
                lib.hsa_agent_get_info(agent, _HSA_AMD_AGENT_INFO_BDFID, ctypes.byref(bdf))
                lib.hsa_agent_get_info(agent, _HSA_AMD_AGENT_INFO_DOMAIN, ctypes.byref(domain))
                agents[(domain.value, bdf.value)] = HsaHandle(agent.handle)
            return _HSA_STATUS_SUCCESS

        visit_cb = visit_type(visit)
        _check(lib.hsa_iterate_agents(visit_cb, None), "hsa_iterate_agents")
        self.agent = agents[local]
        self.peer_agents = {p: agents[loc] for p, loc in peers.items()}
        # peer k (in rank order) takes the k-th engine that ROCr lists as free and preferred for its link,
        # past the first two: ROCr maps engine bit b to its blit queue b + 1, and queues 1 and 2 are the
        # host-to-device and device-to-host ones HIP's own copies use
        self.engines = {}
        for k, peer in enumerate(sorted(peers)):
            free, preferred = ctypes.c_uint32(), ctypes.c_uint32()
            lib.hsa_amd_memory_copy_engine_status(self.peer_agents[peer], self.agent, ctypes.byref(free))
            lib.hsa_amd_memory_get_preferred_copy_engine(
                self.peer_agents[peer], self.agent, ctypes.byref(preferred)
            )
            mask = (free.value & preferred.value) or free.value
            usable = [1 << b for b in range(32) if mask & (1 << b)]
            if len(usable) > len(peers) + 2:
                usable = usable[2:]
            if not usable:
                raise RuntimeError(f"ROCr lists no free SDMA engine for the copy to peer {peer}")
            self.engines[peer] = usable[k % len(usable)]

    def signal(self) -> Signal:
        return Signal(self.lib)

    def copy(self, peer: int, dst: int, src: int, nbytes: int, deps: list[Signal], done: Signal) -> None:
        """Queue ``nbytes`` from this GPU's ``src`` to ``dst`` on ``peer`` once every ``deps`` reads 0, on
        ``peer``'s engine; ``done`` is decremented when the copy has landed."""
        dep_array = (HsaHandle * len(deps))(*[d.handle for d in deps]) if deps else None
        dep_ptr = ctypes.cast(dep_array, ctypes.c_void_p) if deps else None
        _check(
            self.lib.hsa_amd_memory_async_copy_on_engine(
                ctypes.c_void_p(dst),
                self.peer_agents[peer],
                ctypes.c_void_p(src),
                self.agent,
                nbytes,
                len(deps),
                dep_ptr,
                done.handle,
                self.engines[peer],
                True,
            ),
            f"hsa_amd_memory_async_copy_on_engine to peer {peer}",
        )
