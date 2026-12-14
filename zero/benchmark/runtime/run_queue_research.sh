#!/bin/bash
# The queue-scheduling follow-ups of E09 / E12 (zero/docs/runtime/04) on one 4-GPU MI455X node, in
# the container, from zero/. Usage: benchmark/runtime/run_queue_research.sh <out dir> [stage ...]
# Stages:
#   r1count   copy-start delays against the number of active queues in one process (16..32), with
#             blocked (polling) queues and with copying queues only
#   r1proc    two processes on one GPU, at most 16 active queues each, more than 16 together
#   r1mix     the same against the number of active queues in each process
#   r4idle    the start delay of the first copies after the engines sat idle (0.1 to 200 ms)
#   r4tail    the 4 / 8 queue tails of real all-gather / all-to-all with per-rank times (P1-era
#             primus_zero on PYTHONPATH)
#   r2probe   the 4 / 8 queue tails without torch: thousands of posts with 8 and 16 active queues,
#             and the two-GPU send / receive pair
#   r3engines real all-gather / all-to-all (P1-era primus_zero on PYTHONPATH): receive queues on the
#             send queues' engines vs on their own, at 8 and 4 queues, and 9 queues
# Default: all.
set -u
OUT=${1:?out dir}
shift
STAGES=${*:-r1count r1proc r2probe r3engines}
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
engines() { # first count: "first,first+1,..." modulo 16
    local s="" i
    for ((i = 0; i < $2; i++)); do s+="${s:+,}$((($1 + i) % 16))"; done
    echo "$s"
}
cd / || exit 1
for s in $STAGES; do
    case $s in
    r1count)
        for b in 14 15 16 17 19 23 31; do run r1count "$BIN" blockcost 0 -1 0 "$b" spread poll 64 50; done
        run r1count "$BIN" blockcost 0 -1 0 16 spread ws 64 50
        # copying queues only: 16, 17 and 32 of them
        for n in 16 17 32; do run r1count "$BIN" blockcost 0 -1 "$(engines 0 "$n")" 0 spread poll 64 50; done
        ;;
    r1proc)
        # process A holds blocked queues on GPU 0 for 8 s; 2 s in, process B measures a copy with
        # blockers of its own. Per config: A's engines, B's copy engine, B's blocker count. At most
        # 16 active queues in each process; 17 on the GPU in the first, second and fourth, with
        # B's copy engine shared with A in the first, third and fifth. Both print their windows.
        for cfg in "$(engines 0 16) 0 0" "$(engines 8 8) 0 8" "0 0 0" "$(engines 1 15),1 0 0" \
            "8 8 0" "0 1 0"; do
            read -r held copy own <<<"$cfg"
            {
                echo "CMD process A holds engines $held, process B copies on $copy with $own blockers"
                timeout 60 "$BIN" hold 0 "$held" 8 >"$OUT/r1proc_a.txt" 2>&1 &
                a=$!
                sleep 2
                echo "B from $(date +%s.%N)"
                timeout 60 "$BIN" blockcost 0 -1 "$copy" "$own" spread poll 64 50 2>&1
                echo "EXIT B $?"
                echo "B to $(date +%s.%N)"
                wait "$a"
                echo "EXIT A $?"
                cat "$OUT/r1proc_a.txt"
            } >>"$OUT/r1proc.log"
        done
        ;;
    r1mix)
        # the same with the copy on engine 0 and A's queues off it: A holds 12..16 against B's copy
        # alone, A holds 8 or 12 against B's copy and 4..15 blockers
        for cfg in "12 0" "14 0" "15 0" "16 0" "12 4" "12 5" "8 9" "8 12" "8 15"; do
            read -r held own <<<"$cfg"
            {
                echo "CMD process A holds $held queues, process B copies on 0 with $own blockers"
                timeout 60 "$BIN" hold 0 "$(engines 1 "$held" | sed 's/\b0\b/1/')" 8 \
                    >"$OUT/r1mix_a.txt" 2>&1 &
                a=$!
                sleep 2
                echo "B from $(date +%s.%N)"
                timeout 60 "$BIN" blockcost 0 -1 0 "$own" spread poll 64 50 2>&1
                echo "EXIT B $?"
                echo "B to $(date +%s.%N)"
                wait "$a"
                echo "EXIT A $?"
                cat "$OUT/r1mix_a.txt"
            } >>"$OUT/r1mix.log"
        done
        ;;
    r4idle)
        # copies after the engines sat idle for 0.1 / 2 / 20 / 200 ms, 8 queues (engines 0..7),
        # 64 KiB each to this GPU and to GPU 1, the gap spent on the host or spinning on the CUs
        for d in -1 1; do
            for w in host cu; do run r4idle "$BIN" idle 0 "$d" "$(engines 0 8)" 64 "$w"; done
        done
        ;;
    r2probe)
        run r2probe "$BIN" blockcost 0 1 "$(engines 0 8)" 8 spread poll 4 3000
        run r2probe "$BIN" blockcost 0 1 "$(engines 0 4)" 4 spread poll 4 3000
        for sh in 0 1; do run r2probe "$BIN" xpair 0 1 "$sh" 4 2000 16 0xfff; done
        ;;
    r3engines)
        for cfg in "8 0" "8 8" "4 0" "4 4" "9 9"; do
            read -r nq recv <<<"$cfg"
            {
                echo "CMD queue_limit nq=$nq recv_first=$recv"
                PYTHONOPTIMIZE=1 timeout 900 torchrun --nproc_per_node 4 "$HERE/queue_limit.py" \
                    --num-queues "$nq" --recv-first-engine "$recv" --sizes-mib 4 64 --iters 100 2>&1
                echo "EXIT $?"
            } >>"$OUT/r3engines.log"
        done
        ;;
    r4tail)
        # the tails with per-rank times: the sleep before each call (2M cycles = 20 ms, 200k =
        # 2 ms), an RCCL or a gloo barrier, and an untimed 4 KiB call right before the timed one
        for cfg in "8 rccl 2000000" "4 rccl 2000000" "8 rccl 200000" "8 gloo 2000000" \
            "8 gloo 200000" "8 rccl 2000000 --prewarm" "8 rccl 2000000"; do
            read -r nq bar sl pre <<<"$cfg"
            {
                echo "CMD queue_limit nq=$nq barrier=$bar sleep=$sl $pre"
                # shellcheck disable=SC2086 # $pre is an optional flag
                PYTHONOPTIMIZE=1 timeout 900 torchrun --nproc_per_node 4 "$HERE/queue_limit.py" \
                    --num-queues "$nq" --barrier "$bar" --sleep-cycles "$sl" $pre \
                    --sizes-mib 4 64 --iters 100 2>&1
                echo "EXIT $?"
            } >>"$OUT/r4tail.log"
        done
        ;;
    esac
done
grep -h RESULT "$OUT"/*.log >"$OUT/results.jsonl"
