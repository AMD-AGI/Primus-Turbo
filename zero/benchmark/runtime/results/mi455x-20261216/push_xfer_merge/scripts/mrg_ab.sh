#!/bin/bash
# mrg_ab.sh <out dir>: the Push/Xfer merge (zmrg) against HEAD (zcpj), rounds alternating: the standalone
# collectives (Xfer posts) and the A2A collective GEMMs (Push posts). Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
OUT=$(realpath -m "${1:?out dir}")
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"
export HSA_ENABLE_SDMA=0 GPU_STREAMOPS_CP_WAIT=0
TR=(torchrun --nproc_per_node 4)
step() { # log name, timeout s, build, command...
    local log=$1 to=$2 b=$R/$3
    shift 3
    {
        echo "CMD [$b] $*"
        echo "START $(date -u +%T)"
        (cd "$b/zero" && PYTHONPATH="$b/zero/python" timeout "$to" "$@") 2>&1
        echo "EXIT $? $(date -u +%T)"
    } >"$OUT/$log.log"
    printf '%-30s %s\n' "$log" "$(grep -h '^EXIT' "$OUT/$log.log")"
}
for round in $(seq 1 "$ROUNDS"); do
    for b in zcpj zmrg; do
        # shellcheck disable=SC2086
        step "coll_${b}_$round" 1800 "$b" "${TR[@]}" benchmark/collective/bench_zero_collectives_gfx1250.py \
            --suite sweep --sizes-mib ${SIZES:-0.0625 0.25 1 4 16 64} --paths push pull sym --json "$OUT/coll_${b}_$round.json"
        [ -n "${COLL_ONLY:-}" ] && continue
        for op in a2a_gemm gemm_a2a; do
            step "${op}_${b}_$round" 1800 "$b" "${TR[@]}" benchmark/collective_gemm/bench_a2a_gemm_gfx1250.py \
                --op "$op" --json
        done
    done
done
chown -R 11768:11768 "$OUT"
