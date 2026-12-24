###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import importlib.util
import os
import platform
import re
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

from setuptools import find_packages, setup

PROJECT_ROOT = Path(os.path.dirname(__file__)).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.build_ext import TurboBuildExt, _join_rocm_home
from tools.build_utils import (
    HIPExtension,
    build_ck_backend,
    find_rocshmem_library,
    get_gpu_arch,
    is_package_installed,
    keep_timestamps_of_unchanged_hipify_outputs,
)

# -------- Framework Switches ---------
# PRIMUS_TURBO_FRAMEWORK="PYTORCH;JAX"
PRIMUS_TURBO_FRAMEWORK = [
    fw.strip().upper() for fw in os.environ.get("PRIMUS_TURBO_FRAMEWORK", "PYTORCH").split(";")
]
BUILD_TORCH = "PYTORCH" in PRIMUS_TURBO_FRAMEWORK
BUILD_JAX = "JAX" in PRIMUS_TURBO_FRAMEWORK

# -------- Supported GPU ARCHS --------
SUPPORTED_GPU_ARCHS = ["gfx942", "gfx950", "gfx1250"]
# The archs the Zero kernels (csrc/kernels/zero) support, in the order zero_arch() picks one.
ZERO_ARCHS = ("gfx1250", "gfx950")

# -------- Optional CK GEMM backend --------
# The CK (ck_tile) GEMM kernels are an optional backend controlled via the
# PRIMUS_TURBO_BUILD_CK env var (enabled by default). When enabled it defines the
# -DBUILD_CK_BACKEND guard macro for the host bindings and includes its kernel sources;
# when disabled the sources are excluded and the host bindings fall back to stubs.
# CK is additionally force-disabled on gfx1250 (unsupported), regardless of the env var.
#
# The turbo (MFMA) GEMM backend is always built. It is skipped at compile time only on
# gfx1250, via the PRIMUS_TURBO_GFX1250 guard macro inside csrc.

# csrc/kernels path fragments that depend on CK, skipped when the CK backend is disabled.
CK_DISABLED_SOURCE_MARKERS = (
    "/gemm/ck/",
    "/gemm/ck_gemm.cu",
    "/grouped_gemm/ck/",
    "/grouped_gemm/ck_grouped_gemm.cu",
)

# -------- ROCSHMEM LIB ---------------
# try to found rocshmem in default path or enviorment
ROCSHMEM_LIBRARY = find_rocshmem_library()


def get_submodule_folders():
    """Parse .gitmodules and return list of submodule paths."""
    gitmodules_path = os.path.join(PROJECT_ROOT, ".gitmodules")
    if not os.path.exists(gitmodules_path):
        return []
    with open(gitmodules_path) as f:
        return [
            os.path.join(PROJECT_ROOT, line.split("=")[1].strip())
            for line in f
            if line.strip().startswith("path")
        ]


def check_submodules():
    """Check and initialize git submodules if needed."""
    submodule_folders = get_submodule_folders()
    if not submodule_folders:
        return

    for folder in submodule_folders:
        if not os.path.isdir(folder) or not os.listdir(folder):
            try:
                print("[Primus-Turbo] Initializing git submodules...")
                subprocess.run(
                    ["git", "submodule", "sync", "--recursive"],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
                subprocess.run(
                    ["git", "submodule", "update", "--init", "--recursive"],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
            except Exception as e:
                print(f"[Primus-Turbo] Failed to initialize submodules: {e}")
                print(
                    "[Primus-Turbo] Please run: git submodule sync && git submodule update --init --recursive"
                )
                sys.exit(1)
            return
    print("[Primus-Turbo] Submodules already initialized.")


# -------- gfx1250 MLA attention backward HipKittens code objects --------
# csrc/kernels/attention/hipkittens/gfx1250/mla/hsaco.py builds them into primus_turbo/lib/hk_gfx1250_mla with
# the flags its manifest.json pins (not the extension's); output that is not the pinned bytes is dropped, and
# the backward stays on FlyDSL. PRIMUS_TURBO_BUILD_HK_MLA=0 (or false, off, empty) skips the step.
HK_MLA_HSACO = PROJECT_ROOT / "csrc" / "kernels" / "attention" / "hipkittens" / "gfx1250" / "mla" / "hsaco.py"


def build_hk_mla_hsaco(offload_arch_list):
    """Build the code objects for a gfx1250 build; the package_data patterns of what it built."""
    if "--offload-arch=gfx1250" not in offload_arch_list:
        return []
    if os.environ.get("PRIMUS_TURBO_BUILD_HK_MLA", "1").strip().lower() in ("0", "false", "off", ""):
        return []
    try:
        spec = importlib.util.spec_from_file_location("_hk_mla_hsaco", HK_MLA_HSACO)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.build(log=lambda msg: print(f"[Primus-Turbo Setup] {msg}"))
    except Exception as e:  # noqa: BLE001 -- optional kernels: never fail the install
        print(f"[Primus-Turbo Setup] WARNING: gfx1250 MLA HIP kernels not built: {type(e).__name__}: {e}")
        return []
    return ["lib/hk_gfx1250_mla/*.hsaco"]


# -------- Kernel Cells (primus_turbo/kernels) --------
# The files of the Cells, the components and the harnesses that are not Python modules of a package
# (a Cell's directories have no __init__.py, so find_packages does not see them). Relative to
# primus_turbo/. tests/pytorch/core/test_kernel_cell.py holds this list to the files on disk.
KERNEL_CELL_PACKAGE_DATA = [
    "kernels/README.md",
    "kernels/*/README.md",
    "kernels/*/_harness/*.py",
    "kernels/*/*/*/manifest.yaml",
    "kernels/*/*/*/LICENSE",
    "kernels/*/*/*/results.jsonl",
    "kernels/*/*/*/src/*",
    "kernels/*/*/*/src/*/*",
    "kernels/*/*/*/src/*/*/*",
    "kernels/*/*/*/tests/*.py",
    "kernels/*/*/*/benchmark/*.py",
    "common/README.md",
    "common/*/*/component.yaml",
    "common/*/*/LICENSE",
    "common/*/*/*.h",
    "common/*/*/*.cuh",
]


def build_kernel_cells(offload_arch_list):
    """With PRIMUS_TURBO_BUILD_KERNEL_CELLS=1, compile the native Kernel Cells of the build's
    architectures into <cell>/_built, to ship them; the package_data patterns of what was built.

    Off by default: a native Cell otherwise compiles on first use, into the user's cache. A Cell
    that does not build is reported and left out; it never fails the install.
    """
    if os.environ.get("PRIMUS_TURBO_BUILD_KERNEL_CELLS", "0").strip().lower() not in ("1", "true", "on"):
        return []
    try:
        from primus_turbo.kernels import _build, _cell

        archs = {flag.split("=", 1)[1] for flag in offload_arch_list if flag.startswith("--offload-arch=")}
        cells = [c for c in _cell.discover()[0] if _build.steps(c) and set(c.archs) <= archs]
    except Exception as e:  # noqa: BLE001 -- optional: never fail the install
        print(f"[Primus-Turbo Setup] WARNING: Kernel Cells not built: {type(e).__name__}: {e}")
        return []
    built = 0
    for cell in cells:
        try:
            out = _build.build(cell, into=cell.path / _build.PREBUILT)
            print(f"[Primus-Turbo Setup] Kernel Cell {cell.kernel_id}: {out}")
            built += 1
        except Exception as e:  # noqa: BLE001 -- optional: never fail the install
            print(
                f"[Primus-Turbo Setup] WARNING: Kernel Cell {cell.kernel_id} not built: {type(e).__name__}: {e}"
            )
    return ["kernels/*/*/*/_built/*/*"] if built else []


# The HIP components (primus_turbo/common/hip) include each other by file name. The headers of
# csrc/include/primus_turbo forward to them, and csrc/kernels compiles the sources of migrated Cells.
HIP_COMPONENT_INCLUDES = [
    PROJECT_ROOT / "primus_turbo" / "common" / "hip" / part for part in ("base", "dtype", "device")
]


def get_extras_require():
    extras = {
        "pytorch": [
            "torch",
        ],
        "jax": [
            "jax",
            "jaxlib",
            "pybind11>=3.0.1",
        ],
    }
    return extras


def all_files_in_dir(path, name_extensions=None):
    all_files = []
    for dirname, _, names in os.walk(path):
        for name in names:
            suffix = Path(name).suffix.lstrip(".")
            if name_extensions and suffix not in name_extensions:
                continue
            all_files.append(Path(dirname, name))
    return filter_files_by_arch(all_files)


def filter_files_by_arch(files):
    offload_arch_list, _ = get_offload_archs()
    enabled_gfx942 = "--offload-arch=gfx942" in offload_arch_list
    enabled_gfx950 = "--offload-arch=gfx950" in offload_arch_list
    enable_gfx1250 = "--offload-arch=gfx1250" in offload_arch_list
    ck_disabled = not ck_backend_enabled()

    filtered_files = []
    for file in files:
        # Normalize to forward slashes so markers match regardless of platform.
        file_str = str(file).replace(os.sep, "/")
        if ck_disabled and any(marker in file_str for marker in CK_DISABLED_SOURCE_MARKERS):
            continue
        # Zero builds for zero_arch() only, its <arch>/ directories for that arch; other sources
        # under an <arch>/ directory build when the arch is in the build.
        arch_dirs = [d for d in file_str.split("/")[:-1] if d in SUPPORTED_GPU_ARCHS]
        if "/csrc/kernels/zero/" in file_str:
            if zero_arch() is None or (arch_dirs and arch_dirs[-1] != zero_arch()):
                continue
        elif arch_dirs and f"--offload-arch={arch_dirs[-1]}" not in offload_arch_list:
            continue
        if file_str.endswith("_gfx942.cu") or file_str.endswith("_gfx942.hip"):
            if enabled_gfx942:
                filtered_files.append(file)
        elif file_str.endswith("_gfx950.cu") or file_str.endswith("_gfx950.hip"):
            if enabled_gfx950:
                filtered_files.append(file)
        elif file_str.endswith("_gfx1250.cu") or file_str.endswith("_gfx1250.hip"):
            if enable_gfx1250:
                filtered_files.append(file)
        else:
            filtered_files.append(file)
    return filtered_files


def setup_cxx_env():
    DEFAULT_HIPCC = _join_rocm_home("bin", "hipcc")
    user_cxx = os.environ.get("CXX")
    if user_cxx:
        print(f"[Primus-Turbo Setup] Using user-provided CXX: {user_cxx}")
    else:
        os.environ["CXX"] = DEFAULT_HIPCC
        print(f"[Primus-Turbo Setup] No CXX provided. Defaulting to: {DEFAULT_HIPCC}")

    os.environ.setdefault("CMAKE_CXX_COMPILER", os.environ["CXX"])
    os.environ.setdefault("CMAKE_HIP_COMPILER", os.environ["CXX"])
    print(f"[Primus-Turbo Setup] CMAKE_CXX_COMPILER set to: {os.environ['CMAKE_CXX_COMPILER']}")
    print(f"[Primus-Turbo Setup] CMAKE_HIP_COMPILER set to: {os.environ['CMAKE_HIP_COMPILER']}")


def get_commit():
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
            )
            .decode("ascii")
            .strip()
        )
    except Exception:
        return "unknown"


def write_build_info():
    """Codegen primus_turbo/_build_info.py: git/build metadata + enabled backends."""
    build_info_path = PROJECT_ROOT / "primus_turbo" / "_build_info.py"
    old_content = build_info_path.read_text(encoding="utf-8") if build_info_path.exists() else None

    commit = get_commit()
    # Preserve a previously recorded commit when git is unavailable this run.
    if commit == "unknown" and old_content is not None:
        match = re.search(r'__git_commit__ = "([^"]*)"', old_content)
        if match:
            commit = match.group(1)
    build_time = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    content = (
        "# Auto-generated by setup.py during build/install.\n"
        f'__git_commit__ = "{commit}"\n'
        f'__build_time__ = "{build_time}"\n'
        f"BUILD_CK_BACKEND = {ck_backend_enabled()}\n"
    )
    if old_content != content:
        build_info_path.write_text(content, encoding="utf-8")


def get_offload_archs():
    gpu_archs = os.environ.get("GPU_ARCHS", None)

    arch_list = []
    if gpu_archs is None or gpu_archs.strip() == "":
        arch_list = [get_gpu_arch()]
    else:
        for arch in gpu_archs.split(";"):
            arch = arch.strip().lower()
            if arch == "native":
                arch = get_gpu_arch()
            if arch not in arch_list:
                arch_list.append(arch)

    # TODO(ruibin): add JAX support for gfx1250
    if BUILD_JAX and "gfx1250" in arch_list:
        raise ValueError("The JAX backend is not supported on gfx1250.")

    # CK is unsupported on gfx1250, so a mixed build disables CK for every target.
    # Turbo remains enabled: its device kernels use per-device architecture guards.
    if "gfx1250" in arch_list and any(a in arch_list for a in ("gfx942", "gfx950")):
        warnings.warn(
            "Building for gfx1250 together with "
            f"{sorted(set(arch_list) & {'gfx942', 'gfx950'})} disables the CK backend "
            "for the whole build, including the non-gfx1250 archs. The Turbo backend "
            "remains enabled with per-device architecture guards."
        )

    macro_arch_list = []
    offload_arch_list = []
    for arch in arch_list:
        if arch in SUPPORTED_GPU_ARCHS:
            offload_arch_list.append(f"--offload-arch={arch.lower()}")
            macro_arch_list.append(f"-DPRIMUS_TURBO_{arch.upper()}")
        else:
            print(f"[WARNING] Ignoring unsupported GPU_ARCHS entry: {arch}")
    assert len(offload_arch_list) >= 1, "Primus Turbo: expected at least one --offload-arch."
    return offload_arch_list, macro_arch_list


def ck_backend_enabled():
    """Whether the CK (ck_tile) GEMM backend is compiled into this build.

    CK is requested via PRIMUS_TURBO_BUILD_CK (enabled by default), but is force-disabled
    on gfx1250 where the CK kernels are unsupported.
    """
    if not build_ck_backend():
        return False
    offload_arch_list, _ = get_offload_archs()
    return "--offload-arch=gfx1250" not in offload_arch_list


def check_hip_compiler_flag(flag):
    """Check if the HIP compiler supports a given flag."""
    import tempfile

    hipcc = _join_rocm_home("bin", "hipcc")
    with tempfile.NamedTemporaryFile(suffix=".cpp", delete=True) as f:
        f.write(b"int main() { return 0; }\n")
        f.flush()
        try:
            result = subprocess.run(
                [hipcc, flag, "-c", f.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception:
            return False


def get_common_flags():
    from tools.build_utils import HIP_LIBRARY_PATH

    arch = platform.machine().lower()
    extra_link_args = [
        f"-Wl,-rpath,{HIP_LIBRARY_PATH}",
        f"-L/usr/lib/{arch}-linux-gnu",
        "-fgpu-rdc",
        "--hip-link",
        "-Xoffload-linker",
        "--allow-multiple-definition",
    ]

    cxx_flags = [
        "-O3",
        "-fvisibility=hidden",
        "-std=c++20",
        "-fgpu-rdc",
        "-Wno-unknown-warning-option",
    ]

    nvcc_flags = [
        "-O3",
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
        "-U__HIP_NO_HALF_OPERATORS__",
        "-U__HIP_NO_HALF_CONVERSIONS__",
        "-U__HIP_NO_BFLOAT16_OPERATORS__",
        "-U__HIP_NO_BFLOAT16_CONVERSIONS__",
        "-U__HIP_NO_BFLOAT162_OPERATORS__",
        "-U__HIP_NO_BFLOAT162_CONVERSIONS__",
        "-fno-offload-uniform-block",
        "-mllvm",
        "--lsr-drop-solution=1",
        "-mllvm",
        "-enable-post-misched=0",
        "-mllvm",
        "-amdgpu-early-inline-all=true",
        # "-mllvm",
        # "-amdgpu-function-calls=false",
        "-std=c++20",
        "-fgpu-rdc",
        "-Wno-unknown-warning-option",
    ]

    # Check and add optional compiler flags (for ROCm version compatibility)
    if check_hip_compiler_flag("-mllvm -amdgpu-coerce-illegal-types=1"):
        nvcc_flags.extend(["-mllvm", "-amdgpu-coerce-illegal-types=1"])

    # Device Archs
    offload_arch_list, macro_arch_list = get_offload_archs()
    cxx_flags += macro_arch_list
    cxx_flags += offload_arch_list  # hipcc needs --offload-arch for CK headers in .cpp files
    nvcc_flags += macro_arch_list
    nvcc_flags += offload_arch_list
    # -fgpu-rdc defers device codegen to the link, so the link needs the archs too.
    extra_link_args += offload_arch_list

    # Composable-Kernel (ck_tile) GEMM backend: define the guard macro only when built.
    if ck_backend_enabled():
        cxx_flags.append("-DBUILD_CK_BACKEND")
        nvcc_flags.append("-DBUILD_CK_BACKEND")

    if v2_sdma_queues_enabled():
        cxx_flags.append("-DPRIMUS_TURBO_V2_SDMA_QUEUES")
        nvcc_flags.append("-DPRIMUS_TURBO_V2_SDMA_QUEUES")

    # HipKittens selects its architecture family from this define, and its attention kernels
    # are written against CDNA4.
    cxx_flags.append("-DKITTENS_CDNA4")
    nvcc_flags.append("-DKITTENS_CDNA4")

    # Those kernels are named *_gfx950.cu, so filter_files_by_arch drops them from a build whose
    # offload archs leave gfx950 out. Their torch entry points are ordinary .cpp and would still
    # compile, referencing symbols nothing defined, so this gates those on the same condition.
    #
    # Where the kernels ARE built, one object covers every arch in the list and each body sits
    # behind `#if !defined(__gfx950__)` -- a per-device-pass macro, so the gfx942 pass of a
    # gfx942+gfx950 build becomes an assert-and-return and emits none of the gfx950-only atoms.
    # Without that guard it fails on
    # '__builtin_amdgcn_mfma_f32_16x16x32_bf16 needs target feature gfx950-insts'.
    if "--offload-arch=gfx950" in offload_arch_list:
        cxx_flags.append("-DBUILD_HIPKITTENS_BACKEND")
        nvcc_flags.append("-DBUILD_HIPKITTENS_BACKEND")
        # Same for the MXFP6 packer (quantization_mxfp6_gfx950.cu): its body is guarded on
        # __gfx950__, and its torch entry points need this to exist at all.
        cxx_flags.append("-DBUILD_MXFP6_BACKEND")
        nvcc_flags.append("-DBUILD_MXFP6_BACKEND")

    # Zero (csrc/kernels/zero, csrc/pytorch/zero_*): its torch entry points exist only when its
    # kernels are built, for the one arch of zero_arch().
    if zero_arch() is not None:
        cxx_flags.append("-DBUILD_ZERO_BACKEND")
        nvcc_flags.append("-DBUILD_ZERO_BACKEND")

    # Max Jobs
    max_jobs = int(os.getenv("MAX_JOBS", "64"))
    nvcc_flags.append(f"-parallel-jobs={max_jobs}")

    if "--offload-arch=gfx950" in nvcc_flags:
        cxx_flags.append("-DCK_TILE_USE_OCP_FP8")
        nvcc_flags.append("-DCK_TILE_USE_OCP_FP8")

    return {
        "extra_link_args": extra_link_args,
        "extra_compile_args": {
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
    }


def zero_link_args():
    """The Zero kernels (csrc/kernels/zero) create their SDMA queues through the KFD thunk: the static
    libhsakmt, linked with its symbols hidden (ROCr carries its own copy, and an exported one here
    would interpose on it), and the libraries it needs. A str (what is missing) when they are not
    there.
    """
    from tools.build_utils import _default_library_search_dirs, rocm_sdk_devel_library_home

    candidates = [Path(_join_rocm_home("lib"))]
    sdk = rocm_sdk_devel_library_home()
    if sdk:
        candidates.insert(0, Path(sdk) / "lib")
    lib = next((c for c in candidates if (c / "libhsakmt.a").exists()), None)
    if lib is None:
        return f"no libhsakmt.a in {[str(c) for c in candidates]}"
    sysdeps = lib / "rocm_sysdeps" / "lib"
    search = [sysdeps, *map(Path, _default_library_search_dirs())]
    for name in ("drm", "drm_amdgpu", "numa"):
        if not any((d / f"lib{name}{ext}").exists() for d in search for ext in (".so", ".a")):
            return f"no lib{name}.so to link libhsakmt.a with (looked in {[str(d) for d in search]})"
    return [
        str(lib / "libhsakmt.a"),
        f"-L{sysdeps}",
        f"-Wl,-rpath,{sysdeps}",
        "-ldrm",
        "-ldrm_amdgpu",
        "-lnuma",
        "-Wl,--exclude-libs,libhsakmt.a",
    ]


@functools.lru_cache(maxsize=None)
def zero_arch():
    """The one arch the Zero kernels (csrc/kernels/zero) build for, or None when they are left out.

    gfx1250 when the build targets it, else gfx950 (csrc/kernels/zero/common/arch/target.h makes the
    same choice from the PRIMUS_TURBO_<ARCH> defines); not gfx942. Zero needs zero_link_args(): a
    gfx1250 build fails without them, a gfx950 build leaves Zero out.
    """
    offload_arch_list, _ = get_offload_archs()
    arch = next((a for a in ZERO_ARCHS if f"--offload-arch={a}" in offload_arch_list), None)
    if arch is None:
        return None
    link = zero_link_args()
    if isinstance(link, str):
        if arch == "gfx1250":
            raise RuntimeError(f"a gfx1250 build needs the KFD thunk for Zero: {link}")
        warnings.warn(f"Zero (csrc/kernels/zero) is left out of this gfx950 build: {link}")
        return None
    return arch


def v2_sdma_queues_enabled():
    """Whether the build carries the SDMA queue pool of the DeepEP V2 kernels
    (csrc/kernels/deep_ep/v2_sdma_queues.cu, guard macro PRIMUS_TURBO_V2_SDMA_QUEUES). It creates its
    queues through the KFD thunk, which gfx1250 builds link for Zero (zero_link_args)."""
    offload_arch_list, _ = get_offload_archs()
    return "--offload-arch=gfx1250" in offload_arch_list


def build_kernels_extension():
    extra_flags = get_common_flags()
    extra_flags["extra_link_args"] += [
        "-shared",
        "-Wl,-soname,libprimus_turbo_kernels.so",
        # [experiment A] Force a single device-LTO partition so the rocSHMEM
        # device runtime (default context) and the ODC GDA device kernels stay
        # in ONE device-LTO unit. The default multi-partition device link
        # (--lto-partitions=8 + -amdgpu-internalize-symbols) splits the rocSHMEM
        # device default context away from the ODC kernels -> device getmem reads
        # zero -> dual-node grad_norm=0. Keeping them in one partition mirrors the
        # single-TU pinfix .so that works.
        "-Xoffload-linker",
        "--lto-partitions=1",
    ]

    kernels_source_files = Path(PROJECT_ROOT / "csrc" / "kernels")
    kernels_sources = all_files_in_dir(kernels_source_files, name_extensions=["cpp", "cc", "cu"])

    include_dirs = [
        Path(PROJECT_ROOT / "csrc"),
        Path(PROJECT_ROOT / "csrc" / "include"),
        *HIP_COMPONENT_INCLUDES,
        Path(PROJECT_ROOT / "3rdparty" / "composable_kernel" / "include"),
        Path(PROJECT_ROOT / "3rdparty" / "hipkittens" / "include"),
    ]
    library_dirs = []

    if zero_arch() is not None:
        extra_flags["extra_link_args"] += zero_link_args()

    if ROCSHMEM_LIBRARY is None:
        extra_flags["extra_compile_args"]["nvcc"].append("-DDISABLE_ROCSHMEM")
        extra_flags["extra_compile_args"]["cxx"].append("-DDISABLE_ROCSHMEM")
    else:
        include_dirs.extend(ROCSHMEM_LIBRARY.include_dirs)
        library_dirs.extend(ROCSHMEM_LIBRARY.library_dirs)
        extra_flags["extra_link_args"].extend(ROCSHMEM_LIBRARY.extra_link_args)

        if (
            "-fgpu-rdc" in ROCSHMEM_LIBRARY.extra_link_args
            or "--hip-link" in ROCSHMEM_LIBRARY.extra_link_args
        ):
            extra_flags["extra_compile_args"]["nvcc"] += ["-fgpu-rdc"]

    return HIPExtension(
        name="libprimus_turbo_kernels",
        include_dirs=include_dirs,
        sources=kernels_sources,
        library_dirs=library_dirs,
        libraries=["hipblaslt", "hipblas"],
        **extra_flags,
    )


def build_torch_extension():
    if not BUILD_TORCH:
        return None

    from torch.utils.cpp_extension import CUDAExtension

    # Link and Compile flags
    extra_flags = get_common_flags()
    extra_flags["extra_link_args"] = [
        "-Wl,-rpath,$ORIGIN/../lib",
        f"-L{PROJECT_ROOT / 'primus_turbo' / 'lib'}",
        "-lprimus_turbo_kernels",
        *extra_flags.get("extra_link_args", []),
    ]

    if ROCSHMEM_LIBRARY is None:
        extra_flags["extra_compile_args"]["nvcc"].append("-DDISABLE_ROCSHMEM")
        extra_flags["extra_compile_args"]["cxx"].append("-DDISABLE_ROCSHMEM")

    # CPP
    pytorch_csrc_source_files = Path(PROJECT_ROOT / "csrc" / "pytorch")
    sources = all_files_in_dir(pytorch_csrc_source_files, name_extensions=["cpp", "cc", "cu"])

    return CUDAExtension(
        name="primus_turbo.pytorch._C",
        sources=sources,
        include_dirs=[
            Path(PROJECT_ROOT / "csrc"),
            Path(PROJECT_ROOT / "csrc" / "include"),
            *HIP_COMPONENT_INCLUDES,
            Path(PROJECT_ROOT / "3rdparty" / "composable_kernel" / "include"),
            Path(PROJECT_ROOT / "3rdparty" / "hipkittens" / "include"),
        ],
        **extra_flags,
    )


def build_jax_extension():
    if not BUILD_JAX:
        return None

    import pybind11
    from jax import ffi

    # Link and Compile flags
    extra_flags = get_common_flags()
    extra_flags["extra_link_args"] = [
        "-Wl,-rpath,$ORIGIN/../lib",
        f"-L{PROJECT_ROOT / 'primus_turbo' / 'lib'}",
        "-lprimus_turbo_kernels",
        *extra_flags.get("extra_link_args", []),
    ]

    if ROCSHMEM_LIBRARY is None:
        extra_flags["extra_compile_args"]["nvcc"].append("-DDISABLE_ROCSHMEM")
        extra_flags["extra_compile_args"]["cxx"].append("-DDISABLE_ROCSHMEM")

    # CPP
    jax_csrc_source_files = Path(PROJECT_ROOT / "csrc" / "jax")
    sources = all_files_in_dir(jax_csrc_source_files, name_extensions=["cpp", "cc", "cu"])

    return HIPExtension(
        name="primus_turbo.jax._C",
        sources=sources,
        include_dirs=[
            Path(PROJECT_ROOT / "csrc"),
            Path(PROJECT_ROOT / "csrc" / "include"),
            *HIP_COMPONENT_INCLUDES,
            Path(PROJECT_ROOT / "3rdparty" / "composable_kernel" / "include"),
            ffi.include_dir(),
            pybind11.get_include(),
        ],
        libraries=["hipblaslt"],
        **extra_flags,
    )


if __name__ == "__main__":
    # Initialize submodules
    check_submodules()

    # set cxx
    setup_cxx_env()

    # Build metadata
    write_build_info()

    # Extensions (hipified here; see keep_timestamps_of_unchanged_hipify_outputs)
    with keep_timestamps_of_unchanged_hipify_outputs(PROJECT_ROOT / "csrc", PROJECT_ROOT / "3rdparty"):
        kernels_ext = build_kernels_extension()
        torch_ext = build_torch_extension()
        jax_ext = build_jax_extension()
    ext_modules = [kernels_ext] + [e for e in (torch_ext, jax_ext) if e is not None]

    # Entry points and Install Requires
    entry_points = {}
    install_requires = [
        "scipy",
    ]

    offload_arch_list, _ = get_offload_archs()
    hk_mla_package_data = build_hk_mla_hsaco(offload_arch_list)
    kernel_cell_package_data = KERNEL_CELL_PACKAGE_DATA + build_kernel_cells(offload_arch_list)

    # flydsl 0.3.4.1 does support gfx1250: the four symbols the gfx1250 kernels need
    # (rocdl.WMMA, rocdl.make_tdm_atom, rocdl.tdm_ops, rocdl.ds_load_tr16_b128) are all
    # present in it, and the gfx1250 bf16 grouped-GEMM entry points compile under it
    # (0.2.4 was also checked for correct results on gfx1250). Installed on every arch.
    #
    # A RANGE, not a pin, because an exact pin silently downgrades a co-installed
    # consumer's flydsl: aiter >= v0.1.29.post1 requires flydsl >= 0.5.0, and when
    # Primus-Turbo is installed after it, `flydsl==0.3.4.1` drags flydsl back down and
    # leaves that already-built aiter unimportable ("Unsupported `flydsl` version:
    # expected >=`0.5.0`, got `0.3.4.1`") -- a runtime failure far from its cause.
    # 0.4.* is excluded because the kernels here were never ported to or validated on
    # that line (0.2.4 -> 0.3.4.1 was #544; aiter itself skipped 0.4.2 -> 0.5.0).
    # NOTE: the gfx1250 attention kernels carry their own requirement in
    # primus_turbo/flydsl/attention/gfx1250/mha/flydsl_version.py and decline (letting the
    # dispatcher fall back) on a flydsl outside it. It is this range today, validated on
    # MI455X; widen either one only after re-validating those kernels on gfx1250 hardware.
    install_requires.append("flydsl>=0.3.4.1,!=0.4.*,<0.6")

    # TODO(ruibin): Triton 3.7.0 does not support gfx1250, so we skip its
    # installation when building for gfx1250.
    if "--offload-arch=gfx1250" not in offload_arch_list:
        install_requires.append("triton>=3.7.0")
    else:
        print("[Primus-Turbo Setup] Building for gfx1250; skipping triton dependency.")

    if torch_ext is not None:
        if is_package_installed("origami"):
            print("[Primus-Turbo Setup] Found optional origami installation.")
        else:
            print("[Primus-Turbo Setup] origami not found; Triton selectors will use heuristic fallback.")

    if BUILD_JAX:
        entry_points["jax_plugins"] = ["primus_turbo = primus_turbo.jax"]

    setup(
        name="primus-turbo",
        use_scm_version=True,
        description="High-performance acceleration library for large-scale model training on AMD GPUs",
        long_description=(PROJECT_ROOT / "README.md").read_text(encoding="utf-8"),
        long_description_content_type="text/markdown",
        packages=find_packages(exclude=["tests", "tests.*"]),
        # jax/lax/*.cc: compiled with hipcc on first use from the installed package (grouped_gemm_flydsl.py).
        package_data={
            "primus_turbo": ["lib/*.so", "jax/lax/*.cc", *hk_mla_package_data, *kernel_cell_package_data]
        },
        ext_modules=ext_modules,
        cmdclass={"build_ext": TurboBuildExt.with_options(use_ninja=True)},
        entry_points=entry_points,
        install_requires=install_requires,
        extras_require=get_extras_require(),
    )
