###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Multi-GPU parallel testing support.

Usage:
    # Single-process mode (runs all tests)
    pytest tests/pytorch/

    # Multi-process mode (need both commands for full coverage)
    pytest tests/pytorch/ -n 8        # single-GPU tests in parallel
    pytest tests/pytorch/ --dist-only # distributed tests (skipped by -n)
"""

import os

import pytest

import primus_turbo.common.envs as envs

# Assign each xdist worker to a separate GPU
_worker_id = os.environ.get("PYTEST_XDIST_WORKER")
if _worker_id is not None:
    _num_gpus = 8  # TODO: hardcode.
    _gpu_id = int(_worker_id.replace("gw", "")) % _num_gpus
    os.environ["HIP_VISIBLE_DEVICES"] = str(_gpu_id)

# Flex attention's results do not depend on which tile configuration or execution path
# runs, so its tests skip the timing sweeps: one config per kernel and the static path
# choice. The flex kernels read this when imported, so it is set here, before any test
# module imports them; export it as 1 to run the suite with autotuning. The tests of
# path tuning itself switch it back on (see test_flex_attention.py).
os.environ.setdefault("PRIMUS_TURBO_FLEX_ATTENTION_AUTOTUNE", "0")


# Suites that run on gfx1250 (MI455X). Everything else is skipped there -- see
# pytest_collection_modifyitems. Paths are matched as suffixes of the test file path; an
# optional "::<prefix>" narrows an entry to the test ids starting with that prefix.
_GFX1250_ENABLED_TESTS = (
    # SymmetricMemory over IPC and fabric handles (UALink vpod).
    "tests/pytorch/core/test_symm_mem.py",
    # FlyDSL intranode DeepEP (primus_turbo/flydsl/deep_ep); the C++ DeepEP is not loaded here.
    "tests/pytorch/deep_ep/test_intranode.py",
    # Source-only: the imports between the FlyDSL DeepEP modules, the same on every GPU.
    "tests/pytorch/deep_ep/test_module_layering.py",
    # bf16 grouped GEMM through the backend registry: Triton, plus the FlyDSL
    # WMMA/TDM kernels in grouped_gemm_bf16_kernel_gfx1250.py.
    "tests/pytorch/ops/test_grouped_gemm.py",
    # Shape rules and ragged-K coverage for the same FlyDSL bf16 grouped GEMM. Separate
    # from the suite above because most of it is host-only: it checks that the published
    # shape gates and the entry points cannot disagree, which needs no GPU.
    "tests/pytorch/ops/test_grouped_gemm_flydsl_gfx1250_shapes.py",
    # The one-launch m-tile and expert tables of the same kernel, word for word against the PyTorch builders.
    "tests/pytorch/ops/test_grouped_gemm_flydsl_gfx1250_tile_tables.py",
    # The shape key table of the same kernel: which shapes get the tuned persistent-cluster
    # stack, what the cluster and head_pipe gates refuse, and what a caller who switches the
    # stack off is left with. Mostly host-only as well; its numeric cases are the DeepSeek-V3
    # delivery shapes, which are the only shapes in this suite that take the keyed path.
    "tests/pytorch/ops/test_grouped_gemm_flydsl_gfx1250_keys.py",
    # The kwargs-mode shape keys of the same kernel (the MiniMax-M3 shapes): which calls get a key's
    # whole argument set, and that the keyed result is bit-identical to the untuned one.
    "tests/pytorch/ops/test_grouped_gemm_flydsl_gfx1250_kwargs_keys.py",
    # The Kimi K3.1 kwargs keys: three row counts per shape, the nearest-key rule, 224 / 112 experts.
    "tests/pytorch/ops/test_grouped_gemm_flydsl_gfx1250_kimi_keys.py",
    # beta = 1 on the same kernel's variable-K wgrad, into an fp32 main_grad (Muse Spark expert shapes).
    "tests/pytorch/ops/test_grouped_gemm_flydsl_gfx1250_variable_k_accum.py",
    # FlyDSL attention at the DeepSeek-V3 MLA head dims (primus_turbo/flydsl/attention/gfx1250_mla).
    "tests/pytorch/ops/test_attention_flydsl_gfx1250_mla.py",
    # Its backward's launch plan: head chunks within the dS scratch budget, grids, bitwise equality across chunkings.
    "tests/pytorch/ops/test_attention_flydsl_gfx1250_mla_bwd.py",
    # The code its generators emit, pinned to what was validated on hardware (host-only: it runs on every GPU).
    "tests/pytorch/ops/test_attention_flydsl_gfx1250_mla_codegen.py",
    # HipKittens kernels of its backward (csrc/kernels/attention/hipkittens/gfx1250_mla).
    "tests/pytorch/ops/test_attention_hipkittens_gfx1250_mla.py",
    # Dense FlyDSL attention (primus_turbo/flydsl/attention/gfx1250), bf16 head_dim 64 / 128, with the
    # causal sliding window.
    "tests/pytorch/ops/test_attention_flydsl_gfx1250.py",
    # fused_qkv_rmsnorm_rope on its Triton backend (primus_turbo/triton/rope/qk_rmsnorm_rope_kernel.py).
    "tests/pytorch/ops/test_qk_rmsnorm_rope.py",
    # MXFP8 quantization (primus_turbo/flydsl/quantization/mxfp8_quant_gfx1250.py), bitwise vs the reference.
    "tests/pytorch/ops/test_quant_mxfp8_gfx1250.py",
    # The MXFP8 GEMM kernel (primus_turbo/flydsl/gemm/gemm_mxfp8_kernel_gfx1250.py).
    "tests/pytorch/ops/test_gemm_mxfp8_gfx1250.py",
    # MXFP8 through the op layer on those kernels: gemm_fp8, grouped_gemm_fp8, grouped_mlp_fp8.
    "tests/pytorch/ops/test_mxfp8_ops_gfx1250.py",
    # The MoE gather handoffs' host-side contract (primus_turbo/pytorch/ops/moe_gather.py).
    "tests/pytorch/ops/test_moe_gather_handoff.py",
    # The MXFP8 quantization ops with their raw recipes, which HIP's quantizer runs on gfx1250 as on main: a
    # regression guard for the edited quantize_mxfp8_impl / dequantize_mxfp8_impl. Not
    # test_quantize_mxfp8_shuffle: on gfx1250 the shuffle flags mean the gfx1250 GEMM layouts, not HIP's.
    "tests/pytorch/ops/test_quantization.py::test_quantize_mxfp8[",
    "tests/pytorch/ops/test_quantization.py::test_quantize_mxfp8_with_trans",
    # Sparse MLA (primus_turbo/flydsl/attention/gfx1250_sparse_mla); every backend it can pick
    # runs here.
    "tests/pytorch/ops/test_attention.py::test_sparse_mla_op",
    "tests/pytorch/ops/test_attention_flydsl_gfx1250_sparse_mla.py",
    # Buffer OOB, copy_warp and cross-XCD flag handoff of the BF16 Mega MoE EP path.
    "tests/pytorch/ops/test_mega_bf16_gfx1250_prims.py",
    # The BF16 Mega NT GEMM tile (gathered A, LDS-staged buffer-store epilogue).
    "tests/pytorch/ops/test_mega_bf16_gfx1250_gemm.py",
    # beta = 1 on the BF16 Mega variable-K wgrad (dW1 / dW2 straight into main_grad).
    "tests/pytorch/ops/test_mega_bf16_gfx1250_variable_k_accum.py",
    # The fused Mega dispatch + L1 GEMM, single GPU (EP1).
    "tests/pytorch/ops/test_mega_bf16_gfx1250_dispatch_gemm.py",
    # The fused Mega L2 GEMM + combine, single GPU (EP1).
    "tests/pytorch/ops/test_mega_bf16_gfx1250_gemm_combine.py",
    # The fused_mega_moe op (forward and backward) on the gfx1250 kernels, single GPU (EP1).
    "tests/pytorch/ops/test_mega_bf16_gfx1250_fused_moe.py",
    # The same op across every visible GPU (EP2+).
    "tests/pytorch/ops/test_mega_bf16_gfx1250_fused_moe_ep.py",
    # MegaMoE in MXFP8 (fused_mega_moe_gfx1250_fp8_impl), single GPU (EP1).
    "tests/pytorch/ops/test_mega_mxfp8_gfx1250.py",
    # The same across every visible GPU (EP2+).
    "tests/pytorch/ops/test_mega_mxfp8_gfx1250_ep.py",
    # ZeroEP: MoE dispatch over user-mode SDMA queues (csrc/kernels/moe/zero_ep), across every visible GPU.
    "tests/pytorch/ops/test_zero_ep_dispatch.py",
    # The token dispatcher module over the same dispatch, forward and backward through two layers.
    "tests/pytorch/modules/test_zero_ep_token_dispatcher.py",
    # The SDMA poster of the Zero* collective GEMMs (csrc/kernels/zero_collective), single GPU.
    "tests/pytorch/ops/test_zero_collective_poster.py",
    # The Zero* collective GEMMs on that poster: two ranks on one GPU, then across every visible GPU.
    "tests/pytorch/ops/test_zero_collective_gemm_gfx1250.py",
    # Host-only: a subprocess imports every primus_turbo.flydsl module and holds each launch
    # declared at module level to the no-mutable-global rule. The rest of that file stays skipped here.
    "tests/pytorch/ops/test_flydsl_autotune.py::test_no_module_level_launch_reads_a_mutable_global",
)


def _gfx1250_enabled(item) -> bool:
    path = str(getattr(item, "path", item.fspath)).replace(os.sep, "/")
    test_id = item.nodeid.split("::", 1)[-1]
    for enabled in _GFX1250_ENABLED_TESTS:
        suffix, _, prefix = enabled.partition("::")
        if path.endswith(suffix) and test_id.startswith(prefix):
            return True
    return False


@pytest.fixture(autouse=True)
def _fresh_envs_cache():
    """``primus_turbo.common.envs`` caches each variable at its first read, so a test that sets one
    would otherwise see the value an earlier test left in the cache."""
    envs.reset_cache()
    yield
    envs.reset_cache()


def pytest_addoption(parser):
    parser.addoption(
        "--dist-only",
        action="store_true",
        default=False,
        help="Only run multi-GPU distributed tests (MultiProcessTestCase)",
    )
    parser.addoption(
        "--deterministic-only",
        action="store_true",
        default=False,
        help="Only run deterministic tests (marked with @pytest.mark.deterministic)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "multigpu: mark test as requiring multiple GPUs")
    config.addinivalue_line("markers", "deterministic: mark test as deterministic-only suite")


def pytest_collection_modifyitems(config, items):
    """Skip distributed tests in parallel mode, skip single-GPU tests in --dist-only mode."""
    # TODO(ruibin): gfx1250 is not yet fully supported by the Primus-Turbo.
    is_gfx1250 = False
    try:
        from primus_turbo.pytorch.core.utils import is_gfx1250 as is_gfx1250_pytorch

        is_gfx1250 = is_gfx1250_pytorch()
    except ImportError:
        from primus_turbo.jax.core.utils import is_gfx1250 as is_gfx1250_jax

        is_gfx1250 = is_gfx1250_jax()

    if is_gfx1250:
        # The default on gfx1250 is still "skip": most ops have no port yet, and a
        # blanket skip is honest about that. _GFX1250_ENABLED_TESTS is the opt-in list
        # of suites that have been brought up and measured on the part, so a
        # regression in one of those shows up as a failure instead of disappearing
        # behind the skip. Match on a path suffix, not the bare file name -- there is
        # a second test_grouped_gemm.py under tests/jax/.
        skip_gfx1250 = pytest.mark.skip(reason="Not yet supported on gfx1250")
        for item in items:
            if not _gfx1250_enabled(item):
                item.add_marker(skip_gfx1250)
        # Fall through: the enabled items still need the --dist-only / --deterministic
        # filtering below.

    dist_only = config.getoption("--dist-only", False)
    deterministic_only = config.getoption("--deterministic-only", False)

    if dist_only and deterministic_only:
        raise pytest.UsageError("--dist-only and --deterministic-only cannot be enabled together")

    for item in items:
        is_dist = _is_distributed_test(item)
        is_deterministic = item.get_closest_marker("deterministic") is not None
        if _worker_id and is_dist:
            item.add_marker(pytest.mark.skip(reason="Distributed test, run with --dist-only"))
        elif dist_only and not is_dist:
            item.add_marker(pytest.mark.skip(reason="Single-GPU test, run with -n 8"))
        elif deterministic_only and not is_deterministic:
            item.add_marker(
                pytest.mark.skip(reason="Non-deterministic test, run without --deterministic-only")
            )
        elif is_deterministic and not deterministic_only:
            item.add_marker(pytest.mark.skip(reason="Deterministic test, run with --deterministic-only"))


def _is_distributed_test(item):
    """Check if test requires multiple GPUs."""
    if item.get_closest_marker("multigpu"):
        return True
    if hasattr(item, "cls") and item.cls is not None:
        return any(
            cls.__name__
            in [
                "MultiProcessTestCase",
                "MultiProcContinuousTest",
                "JaxMultiProcessTestCase",
            ]
            for cls in item.cls.__mro__
        )
    return False
