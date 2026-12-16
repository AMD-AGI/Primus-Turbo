#!/bin/bash
# ep3c_ab.sh <out dir>: device epoch (NEW, default zep) against HEAD (BASE, default zrsg), rounds alternating:
# the standalone collectives on GPUs 3,2,1 and the collective GEMMs on GPUs 3,2 (GPU 0 is degraded).
# Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
OUT=$(realpath -m "${1:?out dir}")
ROUNDS=${ROUNDS:-3}
BASE=${BASE:-zrsg}
NEW=${NEW:-zep}
mkdir -p "$OUT"
export HSA_ENABLE_SDMA=0 GPU_STREAMOPS_CP_WAIT=0
step() { # log name, timeout s, build, gpus, command...
    local log=$1 to=$2 b=$R/$3 g=$4
    shift 4
    {
        echo "CMD [$b gpus=$g] $*"
        echo "START $(date -u +%T)"
        (cd "$b/zero" && HIP_VISIBLE_DEVICES=$g PYTHONPATH="$b/zero/python" timeout "$to" "$@") 2>&1
        echo "EXIT $? $(date -u +%T)"
    } >"$OUT/$log.log"
    printf '%-30s %s\n' "$log" "$(grep -h '^EXIT' "$OUT/$log.log")"
}
for round in $(seq 1 "$ROUNDS"); do
    for t in base new; do
        b=$BASE
        [ $t = new ] && b=$NEW
        # shellcheck disable=SC2086
        step "coll_${t}_$round" 1800 "$b" 3,2,1 torchrun --nproc_per_node 3 \
            benchmark/collective/bench_zero_collectives_gfx1250.py --suite sweep \
            --sizes-mib ${SIZES:-0.0625 0.25 1 4 16 64} --paths push pull sym --json "$OUT/coll_${t}_$round.json"
        [ -n "${COLL_ONLY:-}" ] && continue
        for op in a2a_gemm gemm_a2a; do
            step "${op}_${t}_$round" 1800 "$b" 3,2 torchrun --nproc_per_node 2 \
                benchmark/collective_gemm/bench_a2a_gemm_gfx1250.py --op "$op" --json
        done
        step "mla_${t}_$round" 1800 "$b" 3,2 torchrun --nproc_per_node 2 \
            benchmark/collective_gemm/bench_zero_mla_shapes.py
    done
done
chown -R 11768:11768 "$OUT"
