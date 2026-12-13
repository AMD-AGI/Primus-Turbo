#!/bin/bash
# The experiments of zero/docs/runtime/03-experiment-plan.md (E01-E07) on one 4-GPU MI455X node,
# in the container, from zero/. Usage: benchmark/runtime/run_first_batch.sh <out dir> [stage ...]
# Stages: env calib post rtt poll condexe qcost gran bw bwcheck mcastbw rate pingpong hol qcap
# coexist wrap gemm newpkt. Default: all but newpkt (unverified packets, run them on an idle node).
set -u
OUT=${1:?out dir}
shift
STAGES=${*:-env calib post rtt poll condexe qcost gran bw bwcheck mcastbw rate pingpong hol qcap coexist wrap gemm streamwait}
mkdir -p "$OUT"
H=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib
BIN=$OUT/sdma_probe
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$BIN" ]; then
    hipcc -O2 -std=c++20 --offload-arch=gfx1250 -DPRIMUS_TURBO_GFX1250 -Icsrc \
        benchmark/runtime/sdma_probe.cu -L$H -l:libhsakmt.a -L$H/rocm_sysdeps/lib \
        -Wl,-rpath,$H/rocm_sysdeps/lib -ldrm -ldrm_amdgpu -lnuma -o "$BIN" || exit 1
fi
export HSA_ENABLE_SDMA=${HSA_ENABLE_SDMA:-0}
run() { # stage, command...
    local stage=$1
    shift
    {
        echo "CMD $*"
        timeout 300 "$@" 2>&1
        echo "EXIT $?"
    } >>"$OUT/$stage.log"
}
together() { # stage, then commands separated by ';;' run concurrently
    local stage=$1
    shift
    echo "CMD together: $*" >>"$OUT/$stage.log"
    local cmd=() pids=()
    for a in "$@" ';;'; do
        if [ "$a" = ';;' ]; then
            timeout 100 "${cmd[@]}" >>"$OUT/$stage.log" 2>&1 &
            pids+=($!)
            cmd=()
        else
            cmd+=("$a")
        fi
    done
    wait "${pids[@]}"
}
cd / || exit 1
for s in $STAGES; do
    case $s in
    env)
        {
            date -u
            uname -r
            hipcc --version | head -3
            cat /sys/module/amdgpu/version 2>/dev/null
            echo "HSA_ENABLE_SDMA=$HSA_ENABLE_SDMA"
            for n in /sys/class/kfd/kfd/topology/nodes/*/properties; do
                grep -E "gfx_target_version|num_sdma|sdma_fw|num_xcc" "$n" | tr '\n' ' '
                echo
            done
            rocm-smi --showpids 2>/dev/null | grep -A3 "KFD Processes"
        } >"$OUT/env.log" 2>&1
        ;;
    calib) run calib "$BIN" calib 0 ;;
    post) run post "$BIN" post 0 0 ;;
    rtt) run rtt "$BIN" rtt 0 0 ;;
    poll) run poll "$BIN" poll 0 0 ;;
    condexe) run condexe "$BIN" condexe 0 0 ;;
    qcost) run qcost "$BIN" qcost 0 16 ;;
    gran)
        run gran "$BIN" gran 0 -1 0
        run gran "$BIN" gran 0 1 0
        ;;
    bw)
        # Every engine alone (local), then N queues on N engines, then N queues on one engine.
        for e in $(seq 0 15); do run bw "$BIN" bw 0 -1 256 "$e"; done
        for e in 0 1 2 3 8 15; do run bw "$BIN" bw 0 1 256 "$e"; done
        for l in 0,1 0,2 0,8 0,1,2,3 0,2,4,6,8,10,12,14 $(seq -s, 0 15); do
            run bw "$BIN" bw 0 -1 128 "$l"
            run bw "$BIN" bw 0 1 128 "$l"
            run bw "$BIN" bw 0 1,2,3 128 "$l"
        done
        for l in 0,0 0,0,0 0,0,0,0 0,0,0,0,0,0; do
            run bw "$BIN" bw 0 -1 128 "$l"
            run bw "$BIN" bw 0 1 128 "$l"
        done
        run bw "$BIN" bw 0 -1 256 0 host
        run bw "$BIN" bw 0 1 256 0 host
        ;;
    bwcheck)
        for a in "-1 1024 1" "1 1024 1" "-1 512 4" "1 512 4" "1 256 8"; do
            read -r -a args <<<"$a"
            run bwcheck "$BIN" bwcheck 0 "${args[@]}"
        done
        ;;
    mcastbw) for p in 1 1,2 1,2,3; do run mcastbw "$BIN" mcastbw 0 "$p" 256; done ;;
    rate)
        for sz in 1024 4096 16384 65536; do
            for q in 1 4 16; do
                for p in linear ws; do run rate "$BIN" rate 0 1 "$sz" "$q" 4096 "$p"; done
            done
        done
        for p in linear ws w s s_dev w_dev fence fence_remote poll; do run rate "$BIN" rate 0 1 4096 1 1024 "$p"; done
        for p in linear s fence poll; do run rate "$BIN" rate 0 -1 4096 1 1024 "$p"; done
        run rate "$BIN" rate 0 1 4096 16 1024 s
        run rate "$BIN" rate 0 1 4096 16 1024 fence
        ;;
    pingpong)
        for m in fence ws; do
            for f in local remote; do
                for sz in 64 4096 65536; do run pingpong "$BIN" pingpong 0 1 "$sz" 200 "$m" "$f"; done
            done
        done
        ;;
    streamwait)
        for e in 0 8 15; do run streamwait "$BIN" streamwait 0 "$e"; done
        run streamwait "$BIN" streamwait 2 0
        ;;
    hol)
        # Pollers on engine A (flag local or on GPU 1); B on A's engine / a sibling / another XCC.
        for iv in 16 4096; do
            run hol "$BIN" hol 0 0 0 1 "$iv"
            run hol "$BIN" hol 0 0 1 2 "$iv"
            run hol "$BIN" hol 0 0 2 8 "$iv"
        done
        run hol "$BIN" hol 0 0 0 1 16 1 1
        run hol "$BIN" hol 0 0 0 1 16 -1 4
        run hol "$BIN" hol 0 0 0 1 16 1 4
        run hol "$BIN" hol 0 0 0 1 1 1 4
        run hol "$BIN" hol 0 0 1 2 16 1 4
        # Global cost of blocked queues: pollers on engine 0, copies on engines 4 and 8.
        for iv in 16 256 4096 65535; do
            for n in 1 2 4 6; do run hol_pollcost "$BIN" hol 0 0 4 8 "$iv" -1 "$n"; done
        done
        for n in 1 4 6; do run hol_pollcost "$BIN" hol 0 0 4 8 16 1 "$n"; done
        ;;
    qcap)
        HSA_ENABLE_SDMA=0 run qcap "$BIN" qcap 0 0 0
        HSA_ENABLE_SDMA=1 run qcap "$BIN" qcap 0 0 0
        HSA_ENABLE_SDMA=1 run qcap "$BIN" qcap 0 0 1
        HSA_ENABLE_SDMA=1 run qcap "$BIN" qcap 0 0 2
        ;;
    coexist)
        together coexist "$BIN" load 0 -1 0 256 3 ';;' "$BIN" load 0 -1 1 256 3
        together coexist "$BIN" load 0 -1 0 256 3 ';;' "$BIN" load 0 -1 0 256 3
        run coexist "$BIN" load 0 -1 0 256 3
        together coexist "$BIN" load 0 1 0 256 3 ';;' "$BIN" load 1 0 0 256 3
        together coexist "$BIN" load 0 1 0 256 3 ';;' "$BIN" load 2 1 0 256 3
        together coexist "$BIN" load 0 1,2,3 0,2,4 256 3 ';;' "$BIN" load 1 0,2,3 0,2,4 256 3 ';;' \
            "$BIN" load 2 0,1,3 0,2,4 256 3 ';;' "$BIN" load 3 0,1,2 0,2,4 256 3
        together coexist "$BIN" load 0 -1 0 256 3 ';;' "$BIN" load 0 1 8 256 3
        ;;
    wrap) run wrap "$BIN" wrap 0 400 ;;
    gemm) run gemm python3 "$HERE/gemm_interference.py" --probe "$BIN" ;;
    newpkt)
        for t in ts64 mcast ib ws wsind; do run newpkt "$BIN" newpkt 0 0 "$t"; done
        ;;
    esac
done
grep -h RESULT "$OUT"/*.log >"$OUT/results.jsonl"
