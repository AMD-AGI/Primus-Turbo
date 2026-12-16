#!/bin/bash
# cpj_ab.sh <out dir>: overlap_phases (GEMM 8192^3 next to Zero AG sym) for v1 (zcpj1: a CP wait per queue),
# v2 (zcpj: one CP wait) and the join kernel, rounds alternating. Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
W=/home/xiaompen/zeroep_runs/wt_research
OUT=$(realpath -m "${1:?out dir}")
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"
export HSA_ENABLE_SDMA=0
for round in $(seq 1 "$ROUNDS"); do
    for shard in 1024 64; do
        for cfg in ${CFGS:-zcpj1:1 zcpj:1 zcpj:0}; do
            b=${cfg%:*} cp=${cfg#*:} log="$OUT/ph_s${shard}_${b}_cp${cp}_$round.log"
            (cd "$R/$b/zero" && GPU_STREAMOPS_CP_WAIT=$cp PYTHONPATH="$R/$b/zero/python" COMM=zero SHARD=$shard SECS=3 \
                timeout 600 torchrun --nproc_per_node 4 "$W/zero/benchmark/runtime/overlap_phases.py") >"$log" 2>&1
            echo "$(basename "$log" .log) EXIT $?"
        done
    done
done
