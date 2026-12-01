#!/bin/bash
# Runs inside the container. mori_inner.sh DIR: installs the mori wheel from /runs/mori_whl, then runs
# DIR/steps.txt, one "stage timeout_s env|- args..." per line (env is "-" or comma-separated VAR=value),
# as torchrun DIR/mori_smoke.py STAGE args. Each step logs to DIR/<stage>.log and appends to DIR/mori.jsonl;
# a failing step does not stop the next.
set -u
out=$1
# the image has no /opt/rocm: without librocm_smi64 mori's topology probe exits the process, so it is off; one
# node needs no RDMA
export PYTHONDONTWRITEBYTECODE=1 MORI_ENABLE_SDMA=1 MORI_JIT_CACHE_DIR=/runs/.mori_jit MORI_DISABLE_TOPO=1 MORI_RDMA_DEVICES=none
pip install -q --no-deps /runs/mori_whl/amd_mori-*.whl > "$out/pip.log" 2>&1 || echo "pip install failed"
while read -r stage tmo envs args; do
    [[ -z "$stage" || "$stage" == \#* ]] && continue
    [[ "$envs" == "-" ]] && envs=""
    echo "=== $(date +%T) $stage [${envs:--}] $args"
    timeout -k 30 "$tmo" env ${envs//,/ } torchrun --nproc_per_node 4 --master_port 29743 \
        "$out/mori_smoke.py" "$stage" --jsonl "$out/mori.jsonl" $args \
        > "$out/$stage.log" 2>&1 < /dev/null
    rc=$?
    echo "=== $(date +%T) $stage exit $rc"
    [[ $rc -ne 0 ]] && grep -m 3 -E "Error|error:|Traceback" "$out/$stage.log"
done < "$out/steps.txt"
chown -R "$HOST_UID:$HOST_GID" "$out" /runs/.mori_jit 2>/dev/null
exit 0
