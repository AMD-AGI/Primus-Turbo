#!/bin/bash
# cpj_final.sh <out dir>: the evidence for docs/runtime/04 R8 on the zcpj build: the single-GPU probe,
# the collectives alone (HEAD zp3a, CP join off and on; 3 rounds alternating) and the EP training step
# with GPU_STREAMOPS_CP_WAIT off and on (2 rounds). Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
W=/home/xiaompen/zeroep_runs/wt_research
OUT=$(realpath -m "${1:?out dir}")
mkdir -p "$OUT/probe"
export HSA_ENABLE_SDMA=0
P="$W/zero/benchmark/runtime/cp_wait_probe.py"
cd "$R/zcpj/zero" || exit 1
for k in uncached device signal host; do
    GPU_STREAMOPS_CP_WAIT=1 KINDS=$k timeout 120 python3 "$P" check >"$OUT/probe/check_cp1_$k.log" 2>&1
done
GPU_STREAMOPS_CP_WAIT=1 MEM=signal SECS=3 ROUNDS=3 timeout 300 python3 "$P" gemm >"$OUT/probe/gemm_cp1_signal.log" 2>&1
GPU_STREAMOPS_CP_WAIT=1 MEM=signal timeout 300 python3 "$P" cost >"$OUT/probe/cost_cp1_signal.log" 2>&1
GPU_STREAMOPS_CP_WAIT=0 MEM=uncached timeout 300 python3 "$P" cost >"$OUT/probe/cost_cp0_uncached.log" 2>&1
grep -h -E '^(CHECK|GEMM|COST)' "$OUT"/probe/*.log
ROUNDS=3 bash "$R/cpj_bench.sh" "$OUT/coll" coll
bash "$R/train_step/train_run.sh" "$OUT/train" 2 zcpj@GPU_STREAMOPS_CP_WAIT=0 zcpj@GPU_STREAMOPS_CP_WAIT=1 -- \
    --iters 150 --warmup 5 --print-steps
