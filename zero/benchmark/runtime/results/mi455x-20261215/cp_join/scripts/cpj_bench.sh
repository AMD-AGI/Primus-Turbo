#!/bin/bash
# cpj_bench.sh <out dir> <coll|overlap|phases|train>: CP join (GPU_STREAMOPS_CP_WAIT=1) against the join
# kernel, on the zcpj build (the variable picks the path), rounds alternating. coll also runs HEAD (zp3a).
# Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
W=/home/xiaompen/zeroep_runs/wt_research
OUT=${1:?out dir}
WHAT=${2:?what}
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"
export HSA_ENABLE_SDMA=0
TR=(torchrun --nproc_per_node 4)
step() { # log name, timeout s, build, cp (0/1), command...
    local log=$1 to=$2 b=$R/$3 cp=$4
    shift 4
    {
        echo "CMD [$b GPU_STREAMOPS_CP_WAIT=$cp] $*"
        echo "START $(date -u +%T)"
        (cd "$b/zero" && GPU_STREAMOPS_CP_WAIT=$cp PYTHONPATH="$b/zero/python" timeout "$to" "$@") 2>&1
        echo "EXIT $? $(date -u +%T)"
    } >"$OUT/$log.log"
    printf '%-30s %s\n' "$log" "$(grep -h '^EXIT' "$OUT/$log.log")"
}
case "$WHAT" in
coll)
    # standalone collectives alone, 64 KiB - 64 MiB: the join's latency shows at small sizes
    for round in $(seq 1 "$ROUNDS"); do
        for cfg in zp3a:0 zcpj:0 zcpj:1; do
            b=${cfg%:*} cp=${cfg#*:}
            step "coll_${b}_cp${cp}_$round" 1800 "$b" "$cp" "${TR[@]}" benchmark/collective/bench_zero_collectives_gfx1250.py \
                --suite sweep --sizes-mib 0.0625 0.25 1 4 16 64 --paths push pull sym \
                --json "$OUT/coll_${b}_cp${cp}_$round.json"
        done
    done
    ;;
overlap)
    # the R7 matrix's Zero rows next to the GEMMs and the add, 64 MiB per rank
    for round in $(seq 1 "$ROUNDS"); do
        for cp in 0 1; do
            step "ov_cp${cp}_$round" 3600 zcpj "$cp" "${TR[@]}" "$W/zero/benchmark/runtime/collective_compute_overlap.py" \
                --comms zero_ag_push zero_ag_sym zero_rs zero_a2a_push zero_a2a_sym --json "$OUT/ov_cp${cp}_$round.json"
        done
    done
    ;;
phases)
    # a sustained GEMM 8192^3 next to Zero AG sym (R7 attribution), 1024 and 64 MiB per rank
    for round in $(seq 1 "$ROUNDS"); do
        for shard in 1024 64; do
            for cp in 0 1; do
                step "ph_s${shard}_cp${cp}_$round" 1800 zcpj "$cp" env COMM=zero SHARD="$shard" SECS=3 \
                    "${TR[@]}" "$W/zero/benchmark/runtime/overlap_phases.py"
            done
        done
    done
    ;;
esac
chown -R 11768:11768 "$OUT"
