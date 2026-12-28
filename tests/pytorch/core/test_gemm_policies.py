###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo/dispatch/gemm/policies``: what runs a dense GEMM on each architecture when nobody asks for anything
else. Every name in it is a Cell that is there, of its architecture (or generic and listing it), its technology and its
contract. Host-only."""

import pkgutil

import pytest

from primus_turbo import kernels
from primus_turbo.common.backend import BackendType
from primus_turbo.dispatch import _cells as dispatch_cells
from primus_turbo.dispatch.gemm import _fp4 as fp4
from primus_turbo.dispatch.gemm import _fp8 as fp8
from primus_turbo.dispatch.gemm import policies
from primus_turbo.kernels.gemm import libraries

ARCHS = sorted(m.name for m in pkgutil.iter_modules(policies.__path__))
CONTRACTS = {"gemm", *fp8.CONTRACT.values(), fp4.contract_of(False), fp4.contract_of(True), "gemm_mxfp6"}
# the backends of a technology: what a default Cell's technology must be for its backend to run it
TECHNOLOGY = {"triton": BackendType.TRITON, "flydsl": BackendType.FLYDSL, "hip": BackendType.TURBO}


def test_there_is_a_file_for_every_architecture_with_cells():
    archs = {arch for cell in kernels.discover(operator="gemm")[0] for arch in cell.archs}
    assert archs <= set(ARCHS) and ARCHS == ["gfx1250", "gfx942", "gfx950"]


@pytest.mark.parametrize("arch", ARCHS)
def test_every_name_is_a_cell_of_its_architecture_technology_and_contract(arch):
    here = policies.of(arch)
    assert set(here.backend) <= CONTRACTS and here.single <= set(here.backend)
    assert set(libraries.COMPUTES[arch]) <= CONTRACTS
    assert {"gemm", *fp8.CONTRACT.values()} <= set(here.backend)
    for (technology, contract), default in here.cells.items():
        kernel_id, any_shape = policies.cell(arch, technology, contract)
        cell = kernels.by_id(kernel_id)
        assert (cell.backend, cell.harness, cell.status) == (technology, contract, "active")
        assert arch in cell.archs
        assert any_shape == default.any_shape
    for contract, backend in here.backend.items():
        # a default backend of a Cell's technology has a default Cell to run, or the contract has none of its kernels
        technology = next((t for t, b in TECHNOLOGY.items() if b is backend), None)
        if technology is not None:
            assert (technology, contract) in here.cells, (arch, contract, backend)


def test_the_mxfp4_and_mxfp6_defaults_are_data_and_compute_their_contract_on_gfx950():
    """hipBLASLt for raw MXFP4 operands, AITER for those in its layout, AITER's MXFP6 GEMM: each listed as computing
    its contract on gfx950 (``kernels/gemm/libraries``), so that the default runs there and no fallback is needed."""
    here = policies.of("gfx950")
    for contract, backend in (
        (fp4.contract_of(False), BackendType.HIPBLASLT),
        (fp4.contract_of(True), BackendType.AITER),
        ("gemm_mxfp6", BackendType.AITER),
    ):
        assert here.backend[contract] is backend
        assert libraries.computes("gfx950", backend.name.lower(), contract)
    assert not libraries.computes("gfx950", "hipblaslt", fp4.contract_of(True))


def test_an_architecture_without_a_file_has_the_common_backends_and_no_cell():
    other = policies.of("gfx000")
    assert other.backend == policies.BACKEND and not other.cells and not other.single
    assert policies.cell("gfx000", "triton", "gemm") is None
    assert libraries.computes("gfx000", "hipblaslt", "gemm_fp8_tensorwise") and not libraries.computes(
        "gfx000", "ck", "gemm_mxfp8"
    )


def test_a_default_cell_for_any_shape_takes_those_above_its_ranges_that_it_supports():
    """TURBO's Cell on gfx950 runs above the shapes its manifest claims, not below them nor where its supports function
    refuses: past the 32-bit offsets of its kernel, or not in blocks of 16."""
    kernel_id, any_shape = policies.cell("gfx950", "hip", "gemm_mxfp8")
    assert any_shape

    def call(m, n, k):
        return dispatch_cells.Call("gfx950", "NT", "mxfp8_e4m3", (("m", m), ("n", n), ("k", k)))

    assert dispatch_cells._supported(kernel_id, call(4096, 4096, 4096))
    above = [call(32768, 256, 4096), call(256, 256, 32768), call(65536, 32768, 512), call(65520, 16, 65536)]
    assert not any(dispatch_cells._supported(kernel_id, c) for c in above)
    assert all(dispatch_cells._taken_above(kernel_id, c) for c in above)
    below_or_refused = [
        call(32768, 256, 256),
        call(8, 32768, 4096),
        call(32768, 200, 4096),
        call(65536, 16, 65536),
        call(16, 65536, 65536),
        call(16, 16, 1 << 23),
    ]
    assert not any(dispatch_cells._taken_above(kernel_id, c) for c in below_or_refused)
