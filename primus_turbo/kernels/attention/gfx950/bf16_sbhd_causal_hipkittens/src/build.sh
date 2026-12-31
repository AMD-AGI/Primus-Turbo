#!/bin/bash
# Build of attention/gfx950/bf16_sbhd_causal_hipkittens, run by `python -m primus_turbo.kernels build` in the Cell
# directory: the four kernel sources and the C entry, each compiled on its own (in parallel), linked into one library.
# The flags are those setup.py gives the device sources of the package, for one arch, with its relocatable device code
# and one-partition device LTO at the link: built without them the backward kernels came out 1-6% slower on gfx950
# than the package's build of the same sources.
set -euo pipefail

HK="$THIRD_PARTY/hipkittens/include"
if [ ! -f "$HK/kittens.cuh" ]; then
    echo "needs the HipKittens headers: the 3rdparty/hipkittens submodule of a source checkout ($HK)" >&2
    exit 1
fi

OPTIONAL=()
probe="$OUT/probe.cpp"
echo 'int main() { return 0; }' > "$probe"
if "$HIPCC" -mllvm -amdgpu-coerce-illegal-types=1 -c "$probe" -o /dev/null 2> /dev/null; then
    OPTIONAL+=(-mllvm -amdgpu-coerce-illegal-types=1)
fi
rm -f "$probe"

FLAGS=(-O3 -std=c++20 -fPIC -fvisibility=hidden -fgpu-rdc
    -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1
    -U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__
    -U__HIP_NO_BFLOAT16_OPERATORS__ -U__HIP_NO_BFLOAT16_CONVERSIONS__
    -U__HIP_NO_BFLOAT162_OPERATORS__ -U__HIP_NO_BFLOAT162_CONVERSIONS__
    -fno-offload-uniform-block -mllvm --lsr-drop-solution=1 -mllvm -enable-post-misched=0
    -mllvm -amdgpu-early-inline-all=true "${OPTIONAL[@]}" -Wno-unknown-warning-option
    -DKITTENS_CDNA4 -DPRIMUS_TURBO_GFX950 -I"$HK" -Isrc)

UNITS=(hk_attn_fwd_d64_gfx950 hk_attn_fwd_d128_gfx950 hk_attn_bwd_d64_gfx950 hk_attn_bwd_d128_gfx950 hk_attn)
pids=()
for unit in "${UNITS[@]}"; do
    # shellcheck disable=SC2086  # ARCH_FLAGS is a list of flags
    "$HIPCC" $ARCH_FLAGS "${FLAGS[@]}" -c "src/$unit.cu" -o "$OUT/$unit.o" > "$OUT/$unit.log" 2>&1 &
    pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        echo "compiling src/${UNITS[$i]}.cu failed:" >&2
        cat "$OUT/${UNITS[$i]}.log" >&2
        failed=1
    fi
done
[ "$failed" = 0 ] || exit 1

# -Bsymbolic: the kernels are exported weak symbols with the names the package's library also exports (same
# templates, same namespace). Without it this library's own launches could bind to whichever copy the process
# loaded first.
objects=()
for unit in "${UNITS[@]}"; do objects+=("$OUT/$unit.o"); done
# shellcheck disable=SC2086
"$HIPCC" $ARCH_FLAGS -shared -fvisibility=hidden -Wl,-Bsymbolic -fgpu-rdc --hip-link -Xoffload-linker --lto-partitions=1 \
    "${objects[@]}" -o "$OUT/libattn_hipkittens.so"
rm -f "${objects[@]}"
