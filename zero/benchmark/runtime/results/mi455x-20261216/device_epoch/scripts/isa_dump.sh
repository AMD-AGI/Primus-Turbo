#!/bin/bash
# isa_dump.sh <object file> <out.s> [arch]: disassembly of the object's code object for arch
# (default gfx1250), addresses stripped so two builds diff by instruction (run in the container).
set -eu
L=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin
ARCH=${3:-gfx1250}
T=$(mktemp -d)
"$L/llvm-objcopy" -O binary --only-section=.hip_fatbin "$1" "$T/fb.bin"
TGT=$("$L/clang-offload-bundler" --list --type=o --input="$T/fb.bin" | grep "$ARCH" | head -1)
"$L/clang-offload-bundler" --unbundle --type=o --input="$T/fb.bin" --targets="$TGT" \
    --output="$T/co.elf"
"$L/llvm-objdump" -d --no-show-raw-insn --no-leading-addr "$T/co.elf" |
    sed -E 's@ *// [0-9A-F]+:.*$@@; s@<[^>]*\+0x[0-9a-f]+>@<L>@g; s@0x[0-9a-f]+@X@g' >"$2"
rm -rf "$T"
