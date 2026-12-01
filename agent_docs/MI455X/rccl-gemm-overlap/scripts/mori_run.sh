#!/bin/bash
# mori_run.sh TAG [TOTAL_TIMEOUT_S]: runs ~/ov_runs/TAG/steps.txt through mori_inner.sh on GPUs 0-3 under
# one gpulock run.
set -eu
tag=$1
total=${2:-1800}
runs=$HOME/ov_runs
mkdir -p "$runs/$tag" "$runs/.mori_jit"
cp "$runs/mori_smoke.py" "$runs/$tag/mori_smoke.py"
rc=0
"$HOME/.local/bin/gpulock" run -g 0-3 -n "mori smoke test: $tag" -- \
    docker run --rm --name "xiaompen-mori-$tag" \
    --ipc host --network host --privileged --group-add video \
    --cap-add SYS_PTRACE --cap-add CAP_SYS_ADMIN --security-opt seccomp=unconfined \
    --ulimit nofile=1048576:1048576 --shm-size 64g \
    --device /dev/kfd --device /dev/dri \
    -e HIP_VISIBLE_DEVICES -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "$runs:/runs" \
    amdprimus/amdprimus:tas-20261201 \
    timeout -k 60 "$total" bash /runs/mori_inner.sh "/runs/$tag" || rc=$?
"$runs/sync.sh" "bench(training): MI455X mori smoke test: $tag" || echo "sync failed" >&2
exit $rc
