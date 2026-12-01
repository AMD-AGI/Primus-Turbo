#!/bin/bash
# ovrun.sh TAG [TOTAL_TIMEOUT_S]: runs ~/ov_runs/TAG/steps.txt on GPUs 0-3 under one gpulock run.
set -eu
tag=$1
total=${2:-1500}
runs=$HOME/ov_runs
mkdir -p "$runs/$tag" "$runs/.triton"
# snapshot: later edits of the script must not reach a queued run
cp "$HOME/Turbo/benchmark/ops/training/bench_rccl_gemm_overlap.py" "$runs/$tag/bench.py"
rc=0
"$HOME/.local/bin/gpulock" run -g 0-3 -n "rccl+gemm overlap bench: $tag" -- \
    docker run --rm --name "xiaompen-ovbench-$tag" \
    --ipc host --network host --privileged --group-add video \
    --cap-add SYS_PTRACE --cap-add CAP_SYS_ADMIN --security-opt seccomp=unconfined \
    --ulimit nofile=1048576:1048576 --shm-size 64g \
    --device /dev/kfd --device /dev/dri \
    -e HIP_VISIBLE_DEVICES -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "$HOME/Turbo:/w" -v "$runs:/runs" \
    amdprimus/amdprimus:tas-20261201 \
    timeout -k 60 "$total" bash /runs/inner.sh "/runs/$tag/steps.txt" || rc=$?
"$runs/sync.sh" "bench(training): MI455X RCCL + GEMM overlap results: $tag" || echo "sync failed" >&2
exit $rc
