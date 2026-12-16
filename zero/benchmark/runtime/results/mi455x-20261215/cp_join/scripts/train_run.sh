#!/bin/bash
# train_run.sh <out dir> <rounds> <builds...> -- [bench_moe_ep.py args]: the MoE training-step bench on
# ZeroEP for each build (rt_tmp/<build>), rounds alternating. A build may carry extra env as
# build@VAR=val,VAR=val and extra bench args as build+--queues=8. Run in the container.
set -u
R=/home/xiaompen/zeroep_runs/rt_tmp
W=/home/xiaompen/zeroep_runs/wt_research
# primus_turbo with a gfx1250 _C (read only; primus_turbo.zero is replaced by the worktree's, see run_moe.py)
TURBO=/home/xiaompen/Turbo-zeroep950
OUT=${1:?out dir}
ROUNDS=${2:?rounds}
shift 2
BUILDS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    BUILDS+=("$1")
    shift
done
[ $# -gt 0 ] && shift
mkdir -p "$OUT"
export HSA_ENABLE_SDMA=0
for round in $(seq 1 "$ROUNDS"); do
    for spec in "${BUILDS[@]}"; do
        b=${spec%%[@+]*}
        envs=()
        extra=()
        [[ $spec == *@* ]] && read -ra envs <<<"$(echo "${spec#*@}" | cut -d+ -f1 | tr , ' ')"
        [[ $spec == *+* ]] && read -ra extra <<<"$(echo "${spec#*+}" | tr '=' ' ')"
        name=$(echo "$spec" | tr -d '-' | tr '@+=,:' '_____' | tr -s _)
        log="$OUT/moe_${name}_$round.log"
        {
            echo "CMD [$b] env ${envs[*]} bench_moe_ep.py --dispatcher zeroep $* ${extra[*]}"
            echo "START $(date -u +%T)"
            (cd "$R/$b/zero" && env "${envs[@]}" ZERO_WT="$W" PYTHONPATH="$R/$b/zero/python:$TURBO" timeout 900 \
                torchrun --nproc_per_node 4 "$R/train_step/run_moe.py" "$W/zero/docs/ep-buffer/bench_moe_ep.py" \
                --dispatcher zeroep "$@" "${extra[@]}") 2>&1
            echo "EXIT $? $(date -u +%T)"
        } >"$log"
        printf '%-40s %s\n' "$name/$round" "$(grep -h '^RESULT' "$log" | cut -c1-200) $(grep -h '^EXIT' "$log")"
    done
done
chown -R 11768:11768 "$OUT"
