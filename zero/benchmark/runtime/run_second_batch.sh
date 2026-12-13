#!/bin/bash
# The second batch of zero/docs/runtime/03-experiment-plan.md (E08-E18) on one 4-GPU MI455X node,
# in the container, from zero/. Usage: benchmark/runtime/run_second_batch.sh <out dir> [stage ...]
# Stages: e12 e12xpair e12tail e16 e09 e10 e11 e14 e08 e15 e17 e18 e13. Default: all. e17 and e18
# run unverified packet encodings (each in its own process); e12tail and e13 need torch and
# primus_zero, e13 also rocprofv3.
set -u
OUT=${1:?out dir}
shift
STAGES=${*:-e12 e12xpair e16 e09 e10 e11 e14 e08 e15 e17 e18 e12tail e13}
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
cd / || exit 1
for s in $STAGES; do
    case $s in
    e12)
        # A poller (engine 0, flag set 10 ms after the posts) and a 64 MiB copy on the same engine
        # or on engine 1, by doorbell order; then the poll's interval and retry on a shared engine.
        for ec in 0 1; do
            run e12 "$BIN" yield 0 0 "$ec" after 2000 16 0xfff 64 10 10000
            run e12 "$BIN" yield 0 0 "$ec" same 0 16 0xfff 64 10 10000
            run e12 "$BIN" yield 0 0 "$ec" same 5000 16 0xfff 64 10 10000
            run e12 "$BIN" yield 0 0 "$ec" before 5000 16 0xfff 64 10 10000
            run e12 "$BIN" yield 0 0 "$ec" same_rering 2000 16 0xfff 64 10 10000
        done
        for iv in 1 256 4096; do run e12 "$BIN" yield 0 0 0 same 0 "$iv" 0xfff 64 10 10000; done
        for rt in 0x100 0x10; do run e12 "$BIN" yield 0 0 0 same 0 16 "$rt" 64 10 10000; done
        ;;
    e12xpair)
        for sh in 1 0; do
            for mib in 4 64; do run e12xpair "$BIN" xpair 0 1 "$sh" "$mib" 30 16 0xfff; done
        done
        run e12xpair "$BIN" xpair 0 1 1 64 30 16 0x10
        ;;
    e12tail)
        # The 4 / 8 queue tails: the same runs with a 10x longer GPU sleep before each call.
        for nq in 4 8; do
            for sl in 2000000 20000000; do
                {
                    echo "CMD queue_limit nq=$nq sleep=$sl"
                    PYTHONOPTIMIZE=1 timeout 900 torchrun --nproc_per_node 4 \
                        "$HERE/queue_limit.py" --num-queues "$nq" --sizes-mib 4 64 \
                        --iters 50 --sleep-cycles "$sl" 2>&1
                    echo "EXIT $?"
                } >>"$OUT/e12tail.log"
            done
        done
        ;;
    e16)
        # Does a POLL end before its flag (timeout), after how long, and does the queue go on?
        for rt in 1 16 256 0xfff; do
            for iv in 16 0xffff; do run e16 "$BIN" yield 0 0 1 after 2000 "$iv" "$rt" 4 5 10000; done
        done
        ;;
    e09)
        # Blocked queues against 256 MiB local copies on engine 0, then 4 copy engines to a peer.
        for k in poll ws; do
            for pl in pack spread; do
                for b in 0 1 2 4 6 8 12 16; do run e09 "$BIN" blockcost 0 -1 0 "$b" "$pl" "$k" 256 6; done
            done
            for b in 1 2 5; do run e09 "$BIN" blockcost 0 -1 0 "$b" same "$k" 256 6; done
            for b in 0 6 12; do run e09 "$BIN" blockcost 0 1 0,1,2,3 "$b" pack "$k" 256 6; done
        done
        for b in 0 4 6; do run e09 "$BIN" blockcost 0 -1 4,8 "$b" pack poll 4 12; done
        ;;
    e10)
        for q in 1 2 4 8 16; do
            for c in 64 256 1024 4096 16384; do run e10 "$BIN" chunkpipe 0 1 256 "$c" "$q" fence 5; done
            for c in 64 1024; do run e10 "$BIN" chunkpipe 0 1 256 "$c" "$q" none 5; done
        done
        ;;
    e11)
        for n in 16 64 256 1024 4096; do run e11 "$BIN" ibpost 0 0 "$n" 100; done
        ;;
    e14)
        for q in 4 16; do
            for p in s s_line fence fence_line fence_remote fence_remote_line; do
                run e14 "$BIN" rate 0 1 4096 "$q" 1024 "$p"
            done
        done
        ;;
    e08)
        # Remote FENCEs of queues sharing one engine vs one engine each (and data-only controls).
        run e08 "$BIN" rate 0 1 4096 1 1024 fence_remote 0
        for l in 0,0 0,1 0,0,0,0 0,1,2,3; do
            q=$(($(tr -cd , <<<"$l" | wc -c) + 1))
            run e08 "$BIN" rate 0 1 4096 "$q" 1024 fence_remote_line "$l"
            run e08 "$BIN" rate 0 1 4096 "$q" 1024 linear "$l"
        done
        ;;
    e15)
        for m in fence ws; do
            run e15 "$BIN" chain 0 1 1048576 200 "$m"
            run e15 "$BIN" chain 0 1 4096 500 "$m"
        done
        for a in none agent system; do
            run e15 "$BIN" acqtest 1 0 1048576 2000 "$a" 256
            run e15 "$BIN" acqtest 0 0 1048576 2000 "$a" 256
            run e15 "$BIN" acqtest 1 0 65536 5000 "$a" 64
        done
        ;;
    e17)
        for t in ws_ge ws_gt ws_ge_pre ws_ge64 ws_eq_over; do run e17 "$BIN" newpkt 0 0 "$t"; done
        ;;
    e18)
        # ATOMIC / FENCE / POLL memory fields: Zero's, ROCr's, the "CPV fix", none; local (S and W
        # engines) and to a peer.
        run e18 "$BIN" enc 0 -1 0,1,2,3,4,5,6,7 100 64
        run e18 "$BIN" enc 0 -1 8,9,10,11,12,13,14,15 100 64
        run e18 "$BIN" enc 0 1 0,1,2,3,4,5,6,7 100 64
        ;;
    e13)
        # Every kernel of each Zero* collective GEMM under a kernel trace: the op, its GEMM alone,
        # hipBLASLt alone, and hipBLASLt with RCCL on a second stream.
        for op in ag_gemm gemm_rs a2a_gemm gemm_a2a; do
            for v in zero zgemm hgemm rccl; do
                d=$OUT/e13/$op.$v
                {
                    echo "CMD e13 $op $v"
                    PYTHONOPTIMIZE=1 timeout 600 torchrun --nproc_per_node 4 --no-python rocprofv3 \
                        --kernel-trace --output-format csv -d "$d" -- \
                        python3 "$HERE/op_cu_cost.py" run --op "$op" --variant "$v" --meta "$d" 2>&1
                    echo "EXIT $?"
                } >>"$OUT/e13.log"
            done
        done
        python3 "$HERE/op_cu_cost.py" summarize "$OUT/e13" >>"$OUT/e13.log" 2>&1
        ;;
    esac
done
grep -h RESULT "$OUT"/*.log >"$OUT/results.jsonl"
