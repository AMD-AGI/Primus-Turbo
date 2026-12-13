###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The build of ``primus_zero._C``, the one extension of Zero: its sources, flags and architecture.

zero/setup.py builds it with ``BuildExtension``; Primus-Turbo's setup.py loads this file and adds
``extension(arch)`` to its own build. The sources are HIP as written (no hipify) and build for one
architecture, gfx1250 or gfx950, without -fgpu-rdc: every object carries its finished device code, so
an edit recompiles that file only and the link generates no device code. Sources under a gfx1250/
directory build for gfx1250 only, under gfx950/ for gfx950 only.
"""

import os
import re
import subprocess
from pathlib import Path
from typing import Optional

ZERO_ROOT = Path(__file__).resolve().parent
CSRC = ZERO_ROOT / "csrc"
EXT_NAME = "primus_zero._C"
ARCHS = ("gfx1250", "gfx950")


def rocm_home() -> str:
    from torch.utils.cpp_extension import ROCM_HOME

    if ROCM_HOME is None:
        raise RuntimeError("primus_zero._C needs a ROCm build of PyTorch and ROCm (ROCM_HOME)")
    return ROCM_HOME


def hipcc() -> str:
    return os.path.join(rocm_home(), "bin", "hipcc")


def _gpu_arch() -> str:
    """The architecture of this machine's first GPU, from rocminfo."""
    out = subprocess.run(["rocminfo"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    archs = re.findall(r"Name:\s*(gfx\d+\w*)", out.stdout)
    if not archs:
        raise RuntimeError("no gfx architecture in the rocminfo output")
    return archs[0].lower()


def target_arch(gpu_archs: Optional[str]) -> Optional[str]:
    """The one architecture to build for from ``GPU_ARCHS`` (``;``-separated; unset, empty or
    ``native``: this machine's GPU): gfx1250 if it is listed, else gfx950, else None."""
    names = [a.strip().lower() for a in (gpu_archs or "").split(";") if a.strip()] or ["native"]
    names = [_gpu_arch() if a == "native" else a for a in names]
    archs = [a for a in ARCHS if a in names]
    if len(archs) > 1:
        print(f"[primus_zero] primus_zero._C builds for one architecture: {archs[0]}, not {archs[1:]}")
    return archs[0] if archs else None


def sources(arch: str) -> list[str]:
    other = {"gfx1250": "gfx950", "gfx950": "gfx1250"}[arch]
    return sorted(
        str(Path(dirname, name))
        for dirname, _, names in os.walk(CSRC)
        for name in names
        if Path(name).suffix in (".cpp", ".cu")
        # hipify outputs of builds before primus_zero
        and "_hip." not in name
        and other not in Path(dirname).relative_to(CSRC).parts
    )


def _hip_flag_supported(*flag: str) -> bool:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".cpp") as f:
        f.write(b"int main() { return 0; }\n")
        f.flush()
        command = [hipcc(), *flag, "-c", f.name, "-o", "/dev/null"]
        try:
            return subprocess.run(command, capture_output=True).returncode == 0
        except OSError:
            return False


def compile_args(arch: str) -> dict:
    archs = [f"-DPRIMUS_TURBO_{arch.upper()}", f"--offload-arch={arch}"]
    cxx = ["-O3", "-fvisibility=hidden", "-std=c++20", "-Wno-unknown-warning-option", *archs]
    nvcc = [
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
        "-std=c++20",
        "-Wno-unknown-warning-option",
    ]
    if _hip_flag_supported("-mllvm", "-amdgpu-coerce-illegal-types=1"):
        nvcc += ["-mllvm", "-amdgpu-coerce-illegal-types=1"]
    nvcc += [*archs, f"-parallel-jobs={int(os.getenv('MAX_JOBS', '64'))}"]
    return {"cxx": cxx, "nvcc": nvcc}


def link_args() -> Optional[list[str]]:
    """The SDMA queues are created through the KFD thunk: the static libhsakmt, linked with its
    symbols hidden (ROCr carries its own copy, and an exported one here would interpose on it). None
    if ROCm has no libhsakmt.a."""
    lib = Path(rocm_home()) / "lib"
    if not (lib / "libhsakmt.a").exists():
        return None
    sysdeps = lib / "rocm_sysdeps" / "lib"
    return [
        str(lib / "libhsakmt.a"),
        f"-L{sysdeps}",
        f"-Wl,-rpath,{sysdeps}",
        "-ldrm",
        "-ldrm_amdgpu",
        "-lnuma",
        "-Wl,--exclude-libs,libhsakmt.a",
    ]


def extension(arch: str):
    """The ``primus_zero._C`` extension for ``arch``; None (with a warning) without libhsakmt.a."""
    import setuptools
    from torch.utils.cpp_extension import include_paths, library_paths

    link = link_args()
    if link is None:
        print(
            f"[primus_zero] WARNING: primus_zero._C ({arch}) not built: no libhsakmt.a in {rocm_home()}/lib"
        )
        return None
    return setuptools.Extension(
        EXT_NAME,
        sources(arch),
        include_dirs=[str(CSRC), str(ZERO_ROOT / "third_party"), *include_paths(device_type="cuda")],
        library_dirs=library_paths(device_type="cuda"),
        libraries=["c10", "torch", "torch_cpu", "torch_python", "amdhip64", "c10_hip", "torch_hip"],
        language="c++",
        extra_compile_args=compile_args(arch),
        extra_link_args=link,
    )


def build_extension_class():
    """PyTorch's ``BuildExtension`` with header dependencies for the HIP sources.

    On ROCm, PyTorch's ninja rule for HIP sources has no depfile, so an edit to a header that only
    kernel sources include would leave their objects stale. The rule here writes the host
    compilation's dependencies (-MMD) and appends those of one device-only preprocess per offload
    architecture: hipcc writes the depfile from the host compilation only, missing headers reached
    only in device code (under __HIP_DEVICE_COMPILE__ or an architecture macro).
    """
    import torch.utils.cpp_extension as cpp_extension

    write_ninja_file = cpp_extension._write_ninja_file

    def _write_ninja_file(path, *args, **kwargs):
        write_ninja_file(path, *args, **kwargs)
        with open(path) as f:
            text = f.read()
        patched = _hip_depfiles(text)
        if patched != text:
            with open(path, "w") as f:
                f.write(patched)

    class BuildExtension(cpp_extension.BuildExtension):
        def build_extensions(self):
            cpp_extension._write_ninja_file = _write_ninja_file
            try:
                super().build_extensions()
            finally:
                cpp_extension._write_ninja_file = write_ninja_file

    return BuildExtension


def _hip_depfiles(ninja: str) -> str:
    rule = re.search(
        r"^rule cuda_compile\n  command = \$nvcc +\$cuda_cflags -c \$in -o \$out \$cuda_post_cflags\n",
        ninja,
        re.M,
    )
    post = re.search(r"^cuda_post_cflags = (.*)$", ninja, re.M)
    if rule is None or post is None:
        return ninja
    flags = post.group(1).split(" ")
    archs = [f.split("=", 1)[1] for f in flags if f.startswith("--offload-arch=")]
    noarch = " ".join(f for f in flags if not f.startswith("--offload-arch="))
    command = ["$nvcc -MMD -MF $out.d $cuda_cflags -c $in -o $out $cuda_post_cflags"]
    for arch in archs:
        command += [
            f"$nvcc -E --offload-device-only --offload-arch={arch} $cuda_cflags $in -o /dev/null "
            "$cuda_post_cflags_noarch -Wno-unused-command-line-argument "
            "-Xclang -dependency-file -Xclang $out.d.dev -Xclang -MT -Xclang $out",
            "cat $out.d.dev >> $out.d",
        ]
    if archs:
        command.append("rm -f $out.d.dev")
    new_rule = f"rule cuda_compile\n  command = {' && '.join(command)}\n  depfile = $out.d\n  deps = gcc\n"
    ninja = ninja[: rule.start()] + new_rule + ninja[rule.end() :]
    ninja = ninja[: post.end()] + f"\ncuda_post_cflags_noarch = {noarch}" + ninja[post.end() :]
    # a depfile that lists its output more than once (the device passes) needs ninja 1.10
    return re.sub(
        r"^ninja_required_version = .*$", "ninja_required_version = 1.10", ninja, count=1, flags=re.M
    )
