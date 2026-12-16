#!/bin/bash
# cpj_val.sh <out dir> <cp: 0|1> [restart]: the collective and collective GEMM tests on the zcpj build with
# GPU_STREAMOPS_CP_WAIT=<cp> (and PRIMUS_TURBO_ZERO_SEQ_RESTART=<restart>). Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
B=$R/${BUILD:-zcpj}
OUT=$(realpath -m "${1:?out dir}")
CP=${2:?cp}
RS=${3:-0}
mkdir -p "$OUT"
export HSA_ENABLE_SDMA=0 GPU_STREAMOPS_CP_WAIT=$CP
[ "$RS" != 0 ] && export PRIMUS_TURBO_ZERO_SEQ_RESTART=$RS
TR=(torchrun --nproc_per_node "${NPROC:-4}")
step() { # log name, timeout s, command...
    local log=$1 to=$2
    shift 2
    {
        echo "CMD [cp=$CP restart=$RS] $*"
        echo "START $(date -u +%T)"
        (cd "$B/zero" && PYTHONPATH="$B/zero/python" timeout "$to" "$@") 2>&1
        echo "EXIT $? $(date -u +%T)"
    } >"$OUT/$log.log"
    printf '%-34s %s %s\n' "$log" "$(grep -h -E 'passed|failed|error|out of tolerance' "$OUT/$log.log" | tail -1 | cut -c1-120)" \
        "$(grep -h '^EXIT' "$OUT/$log.log")"
}
step t_collective 1800 python3 -m pytest tests/collective -q -rs
step t_cgemm 1800 python3 -m pytest tests/collective_gemm -q -rs
for t in a2a_gemm_gfx1250 ag_group rs_group collective_gemm_gfx1250; do
    step "t4_$t" 900 "${TR[@]}" "tests/collective_gemm/test_zero_$t.py"
done
step t4_coll_bench 900 "${TR[@]}" benchmark/collective/bench_zero_collectives_gfx1250.py --suite sweep \
    --sizes-mib 0.0625 4 64 --paths push pull sym --json "$OUT/coll.json"
