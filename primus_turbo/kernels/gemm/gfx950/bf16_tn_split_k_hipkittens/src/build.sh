#!/bin/bash
# Build of gemm/gfx950/bf16_tn_split_k_hipkittens, run by `python -m primus_turbo.kernels build` in the
# Cell directory. The flags are those setup.py gives the device sources of the package, for one arch.
set -euo pipefail

HK="$THIRD_PARTY/hipkittens/include"
if [ ! -f "$HK/cdna4/includes.cuh" ]; then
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

# -Bsymbolic: the kernels are exported weak symbols with the names production's library also
# exports (same templates, same namespace). Without it this library's own launches would bind to
# whichever copy the process loaded first.
# shellcheck disable=SC2086  # ARCH_FLAGS is a list of flags
"$HIPCC" $ARCH_FLAGS -O3 -std=c++20 -fPIC -shared -fvisibility=hidden \
    -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 \
    -U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT16_OPERATORS__ -U__HIP_NO_BFLOAT16_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT162_OPERATORS__ -U__HIP_NO_BFLOAT162_CONVERSIONS__ \
    -fno-offload-uniform-block -mllvm --lsr-drop-solution=1 -mllvm -enable-post-misched=0 \
    -mllvm -amdgpu-early-inline-all=true "${OPTIONAL[@]}" -Wno-unknown-warning-option \
    -DKITTENS_CDNA4 -DPRIMUS_TURBO_GFX950 -I"$HK" -Isrc \
    -Wl,-Bsymbolic \
    src/wgrad.cu -o "$OUT/libgemm_wgrad_hipkittens.so"
