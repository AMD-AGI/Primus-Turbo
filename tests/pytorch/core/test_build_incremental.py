###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Incremental-build helpers in tools/: the link skip, the hipify timestamp restore and the
depfiles of the kernel compile rules. Host-only; the depfile test needs hipcc and ninja, but
no GPU."""

import os
import shutil
import subprocess
import types

import pytest

from tools import build_ext, build_utils


def _touch(path, mtime_ns=None, content=None):
    if content is not None:
        with open(path, "w") as f:
            f.write(content)
    elif not os.path.exists(path):
        open(path, "w").close()
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))


# ------------------------------------------------------------------------------------------
# _link_library_files
# ------------------------------------------------------------------------------------------
def test_link_library_files_resolves_link_arguments(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for path in (a / "libfoo.so", b / "libfoo.so", b / "libbar.a", b / "libbaz.so", tmp_path / "x.o"):
        _touch(path)

    files = build_ext._link_library_files(
        libraries=["baz", "missing"],
        library_dirs=[str(b)],
        extra_postargs=[f"-L{a}", "-lfoo", "-l:libbar.a", str(tmp_path / "x.o"), "-Wl,-rpath,/x"],
    )
    # library_dirs come before -L dirs, and the first match wins, as for the linker.
    assert sorted(files) == sorted(
        [str(tmp_path / "x.o"), str(b / "libbaz.so"), str(b / "libfoo.so"), str(b / "libbar.a")]
    )


# ------------------------------------------------------------------------------------------
# _skip_up_to_date_links
# ------------------------------------------------------------------------------------------
class _FakeCompiler:
    linker_so = ["hipcc", "-shared"]

    def __init__(self):
        self.links = 0
        self.mtime_ns = 2_000_000_000_000_000_000

    def link(self, target_desc, objects, output_filename, output_dir=None, **kwargs):
        self.links += 1
        out = output_filename if output_dir is None else os.path.join(output_dir, output_filename)
        _touch(out, self.mtime_ns, content=f"link {self.links}")


@pytest.fixture
def link_env(tmp_path):
    compiler = _FakeCompiler()
    build_ext._skip_up_to_date_links(compiler)
    objs = [str(tmp_path / "a.o"), str(tmp_path / "b.o")]
    libdir = tmp_path / "lib"
    libdir.mkdir()
    lib = libdir / "libdep.so"
    for path in objs + [str(lib)]:
        _touch(path, compiler.mtime_ns - 10)
    temp = tmp_path / "temp"
    temp.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    linker = tmp_path / "linker"
    _touch(linker, compiler.mtime_ns - 10)
    linker.chmod(0o755)
    compiler.linker_so = [str(linker), "-shared"]

    def link(**overrides):
        args = dict(
            libraries=["dep"],
            library_dirs=[str(libdir)],
            extra_postargs=["-fgpu-rdc"],
            build_temp=str(temp),
        )
        args.update(overrides)
        compiler.link("shared_object", objs, "ext.so", output_dir=str(out_dir), **args)

    return types.SimpleNamespace(
        compiler=compiler,
        link=link,
        objs=objs,
        lib=str(lib),
        linker=str(linker),
        out=str(out_dir / "ext.so"),
        temp=temp,
    )


def test_link_skipped_when_up_to_date(link_env):
    link_env.link()
    assert link_env.compiler.links == 1
    # The stamp is kept with the objects, not next to the installed output.
    assert len(list(link_env.temp.glob("ext.so.*.link-cmd"))) == 1
    link_env.link()
    assert link_env.compiler.links == 1


def test_link_redone_when_an_object_is_newer(link_env):
    link_env.link()
    _touch(link_env.objs[1], link_env.compiler.mtime_ns + 10)
    link_env.link()
    assert link_env.compiler.links == 2


def test_link_redone_when_a_library_is_newer(link_env):
    link_env.link()
    _touch(link_env.lib, link_env.compiler.mtime_ns + 10)
    link_env.link()
    assert link_env.compiler.links == 2


def test_link_redone_when_the_linker_executable_is_newer(link_env):
    link_env.link()
    _touch(link_env.linker, link_env.compiler.mtime_ns + 10)
    link_env.link()
    assert link_env.compiler.links == 2


@pytest.mark.parametrize(
    "override",
    [
        {"extra_postargs": ["-fgpu-rdc", "-O0"]},
        {"libraries": ["dep", "m"]},
        {"library_dirs": []},
    ],
)
def test_link_redone_when_the_command_changes(link_env, override):
    link_env.link()
    link_env.link(**override)
    assert link_env.compiler.links == 2


def test_link_redone_when_the_linker_changes(link_env):
    link_env.link()
    link_env.compiler.linker_so = [link_env.linker, "-shared", "-O1"]
    link_env.link()
    assert link_env.compiler.links == 2


def test_link_redone_when_output_or_stamp_is_missing(link_env):
    link_env.link()
    os.remove(link_env.out)
    link_env.link()
    assert link_env.compiler.links == 2
    for stamp in link_env.temp.glob("*.link-cmd"):
        stamp.unlink()
    link_env.link()
    assert link_env.compiler.links == 3


def test_failed_link_is_not_recorded(link_env):
    link_env.link()

    def failing_link(*args, **kwargs):
        raise RuntimeError("link failed")

    # A new command whose link fails must not leave the old stamp behind.
    inner = build_ext._skip_up_to_date_links
    compiler = _FakeCompiler()
    compiler.link = failing_link
    inner(compiler)
    with pytest.raises(RuntimeError):
        compiler.link(
            "shared_object",
            link_env.objs,
            "ext.so",
            output_dir=os.path.dirname(link_env.out),
            libraries=["dep"],
            library_dirs=[os.path.dirname(link_env.lib)],
            extra_postargs=["-O0"],
            build_temp=str(link_env.temp),
        )
    assert not list(link_env.temp.glob("*.link-cmd"))
    link_env.link()
    assert link_env.compiler.links == 2


# ------------------------------------------------------------------------------------------
# keep_timestamps_of_unchanged_hipify_outputs
# ------------------------------------------------------------------------------------------
def test_hipify_timestamps_restored_only_for_unchanged_content(tmp_path):
    old = 1_000_000_000_000_000_000
    same, changed, plain = tmp_path / "same_hip.hpp", tmp_path / "changed.hip", tmp_path / "plain.cpp"
    for path in (same, changed, plain):
        _touch(path, old, content="v1")

    with build_utils.keep_timestamps_of_unchanged_hipify_outputs(tmp_path):
        # Two hipify passes: rewritten, then back to the old content.
        _touch(same, content="other")
        _touch(same, content="v1")
        _touch(changed, content="v2")
        _touch(plain, content="v1")
        created = tmp_path / "new_hip.cpp"
        _touch(created, content="v1")

    assert same.stat().st_mtime_ns == old
    assert changed.stat().st_mtime_ns != old
    # Not a hipify output: left alone even though its content is unchanged.
    assert plain.stat().st_mtime_ns != old
    assert created.exists()


# ------------------------------------------------------------------------------------------
# depfiles of the kernel compile rules
# ------------------------------------------------------------------------------------------
_KERNEL = """\
#include <hip/hip_runtime.h>
#include "host_and_device.h"
#if defined(__HIP_DEVICE_COMPILE__)
#include "device_only.h"
#endif
#if defined(__gfx950__)
#include "gfx950_only.h"
#endif
__global__ void k(float* x) { x[threadIdx.x] = VALUE; }
"""


@pytest.mark.skipif(
    shutil.which("ninja") is None or not os.path.isfile(build_ext._join_rocm_home("bin", "hipcc")),
    reason="needs ninja and hipcc",
)
@pytest.mark.parametrize("header", ["host_and_device.h", "device_only.h", "gfx950_only.h"])
def test_kernel_object_rebuilt_when_a_header_changes(tmp_path, monkeypatch, header):
    # The launcher's own depfile handling is not what is tested here.
    monkeypatch.setattr(build_ext, "_get_compiler_launcher", lambda: None)
    src = tmp_path / "k.hip"
    src.write_text(_KERNEL)
    (tmp_path / "host_and_device.h").write_text("#define VALUE 1.0f\n")
    (tmp_path / "device_only.h").write_text("\n")
    (tmp_path / "gfx950_only.h").write_text("\n")
    obj = tmp_path / "k.o"
    build_ext._write_ninja_file(
        path=str(tmp_path / "build.ninja"),
        cflags=[],
        post_cflags=[],
        cuda_cflags=[f"-I{tmp_path}"],
        cuda_post_cflags=["-O1", "-fgpu-rdc", "--offload-arch=gfx942", "--offload-arch=gfx950"],
        cuda_dlink_post_cflags=None,
        sources=[str(src)],
        objects=[str(obj)],
        ldflags=None,
        library_target=None,
        with_cuda=True,
    )

    def ninja_plan():
        return subprocess.run(
            ["ninja", "-C", str(tmp_path), "-n"], check=True, capture_output=True, text=True
        ).stdout

    subprocess.run(["ninja", "-C", str(tmp_path)], check=True, capture_output=True)
    assert "no work to do" in ninja_plan()
    os.utime(tmp_path / header, ns=(obj.stat().st_mtime_ns + 10**9,) * 2)
    assert "k.o" in ninja_plan()


# ------------------------------------------------------------------------------------------
# sources compiled without -fgpu-rdc
# ------------------------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.isfile(build_ext._join_rocm_home("bin", "hipcc")), reason="needs hipcc")
def test_no_gpu_rdc_dirs_compile_without_gpu_rdc(tmp_path, monkeypatch):
    monkeypatch.setattr(build_ext, "_get_compiler_launcher", lambda: None)
    no_rdc = tmp_path / "zero"
    monkeypatch.setattr(build_ext, "_no_gpu_rdc_dirs", (str(no_rdc),))
    sources = {
        tmp_path / "a.hip": "cuda_compile",
        # A directory whose name only starts with the no-rdc one is not in it.
        tmp_path / "zero2" / "b.hip": "cuda_compile",
        no_rdc / "c.hip": "cuda_compile_no_rdc",
        no_rdc / "sub" / "d_gfx950.hip": "cuda_compile_gfx950_no_rdc",
    }
    build_ext._write_ninja_file(
        path=str(tmp_path / "build.ninja"),
        cflags=[],
        post_cflags=[],
        cuda_cflags=[],
        cuda_post_cflags=["-O1", "-fgpu-rdc", "--offload-arch=gfx950"],
        cuda_dlink_post_cflags=None,
        sources=[str(s) for s in sources],
        objects=[f"{s}.o" for s in sources],
        ldflags=None,
        library_target=None,
        with_cuda=True,
    )
    lines = (tmp_path / "build.ninja").read_text().splitlines()

    rules = {l.split()[3]: l.split()[2] for l in lines if l.startswith("build ")}
    assert rules == {str(s): rule for s, rule in sources.items()}
    flags = dict(l.split(" = ", 1) for l in lines if l.startswith("cuda_post_cflags"))
    assert "-fgpu-rdc" in flags["cuda_post_cflags"].split()
    for var in ("cuda_post_cflags_no_rdc", "cuda_post_cflags_gfx950_no_rdc"):
        assert "-fgpu-rdc" not in flags[var].split()
        assert "-fno-gpu-rdc" in flags[var].split()
        rule = lines.index(f"rule {var.replace('cuda_post_cflags', 'cuda_compile')}")
        assert f"${var}" in lines[rule + 1]
