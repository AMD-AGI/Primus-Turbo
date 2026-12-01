#!/bin/bash
# Runs inside the container. inner.sh STEPS: one "name timeout_s env|- bench-args..." per line, where
# env is "-" or comma-separated VAR=value. Each step is logged to <dir of STEPS>/<name>.log and appends
# to ov.jsonl there; a failing step does not stop the next one. A step named prof_* runs under
# rocprofv3 (kernel, memory-copy and KFD queue traces) into <dir of STEPS>/<name>/.
set -u
cd /w
export PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/runs/.triton PYTHONPATH=/w/benchmark/ops/training
out=$(dirname "$1")
# the mori variant needs the amd_mori wheel, which the image lacks
if grep -v "^#" "$1" | grep -q mori; then
    pip install -q --no-deps /runs/mori_whl/amd_mori-*.whl > "$out/pip_mori.log" 2>&1 || echo "mori wheel install failed"
fi
while read -r name tmo envs args; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ "$envs" == "-" ]] && envs=""
    wrap=()
    if [[ "$name" == prof_* ]]; then
        wrap=(rocprofv3 -d "$out/$name" -o "%pid%" --kernel-trace --memory-copy-trace --kfd-queue-trace
              --output-format csv --)
    fi
    echo "=== $(date +%T) $name [${envs:--}] $args"
    timeout -k 30 "$tmo" env ${envs//,/ } "${wrap[@]}" torchrun --nproc_per_node 4 --master_port 29741 \
        "$out/bench.py" --jsonl "$out/ov.jsonl" $args \
        > "$out/$name.log" 2>&1 < /dev/null
    rc=$?
    echo "=== $(date +%T) $name exit $rc"
    [[ $rc -ne 0 ]] && grep -m 3 -E "Error|error:|Traceback" "$out/$name.log"
done < "$1"
chown -R "$HOST_UID:$HOST_GID" "$out" /runs/.triton 2>/dev/null
exit 0
