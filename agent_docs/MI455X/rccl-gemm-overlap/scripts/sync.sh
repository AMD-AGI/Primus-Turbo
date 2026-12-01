#!/bin/bash
# sync.sh [MESSAGE]: copy the runs' data into the repo, commit and push the branch. Logs over 5 MB
# (NCCL_DEBUG=INFO) are reduced to the RCCL path decisions they contain, counted. Directories (rocprofv3
# traces) are not copied.
set -eu
repo=$HOME/Turbo
runs=$HOME/ov_runs
dst=agent_docs/MI455X/rccl-gemm-overlap
branch=bench/rccl-gemm-overlap
msg=${1:-"bench(training): sync RCCL + GEMM overlap results on MI455X"}
cd "$repo"
[[ $(git rev-parse --abbrev-ref HEAD) == "$branch" ]] || { echo "sync: not on $branch" >&2; exit 1; }
mkdir -p "$dst/data" "$dst/scripts"
cp "$runs/ovrun.sh" "$runs/inner.sh" "$runs/sync.sh" "$runs/prof_summary.py" "$runs/prof_gemm.py" "$runs/make_report.py" \
    "$runs/mori_run.sh" "$runs/mori_inner.sh" "$runs/mori_smoke.py" "$dst/scripts/"
for run in "$runs"/*/; do
    run=$(basename "$run")
    [[ -f "$runs/$run/steps.txt" ]] || continue
    mkdir -p "$dst/data/$run"
    for f in "$runs/$run"/*; do
        name=$(basename "$f")
        # rocprofv3 trace directories are synced as the summary and tarball next to them
        [[ -d "$f" ]] && continue
        if [[ $(stat -c %s "$f") -gt 5000000 ]]; then
            grep -aE "impl selected|Taking CE|taking DDA|disqualified|Bytes -> (Algo|Kernel|hipMemcpy)|\[Copy Engine\]|\[Symmetric\]|Skipping CE|HIP failure" "$f" \
                | sed -E 's/^.*NCCL (INFO|WARN) //; s/0x[0-9a-f]+/P/g; s/(count|sendcount|recvcount)=[0-9]+/\1=N/g' \
                | sort | uniq -c | sort -rn > "$dst/data/$run/${name%.log}.paths.txt"
        else
            cp "$f" "$dst/data/$run/"
        fi
    done
done
git add "$dst" benchmark/ops/training/bench_rccl_gemm_overlap.py
if git diff --cached --quiet; then
    echo "sync: nothing new"
    exit 0
fi
git -c user.name=xiaoming-amd -c user.email=xiaompen@amd.com commit -q -m "$msg"
git push -q -u origin "$branch"
git log --oneline -1
