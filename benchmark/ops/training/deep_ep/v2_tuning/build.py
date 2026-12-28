###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Build the standalone MI455X extension variants next to this file."""

import argparse
import concurrent.futures
import json
import subprocess
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = next(p / "csrc" for p in HERE.parents if (p / "csrc/kernels/zero/ep").is_dir())

# Dispatch TDM, return TDM, direct LDS, deferred signal, reserve LDS,
# reduction tile, routed ranks only, omit empty release.
CASES = {
    "ss": (0, 0, 0, 0, 0, 2, 0, 0),
    "ts": (1, 0, 0, 0, 0, 2, 0, 0),
    "sf": (0, 1, 1, 1, 0, 2, 0, 0),
    "tf": (1, 1, 1, 1, 0, 2, 0, 0),
    "s1": (0, 1, 1, 1, 0, 1, 0, 0),
    "s4": (0, 1, 1, 1, 0, 4, 0, 0),
    "se": (0, 1, 1, 1, 0, 2, 1, 0),
    "sa": (0, 0, 0, 0, 0, 1, 0, 0),
    "sb": (0, 0, 0, 0, 0, 4, 0, 0),
    "sc": (0, 0, 0, 0, 0, 2, 1, 0),
    "sr": (0, 1, 0, 0, 0, 2, 0, 0),
    "sh": (0, 1, 0, 0, 0, 2, 0, 1),
    "sd": (0, 1, 1, 0, 0, 2, 0, 0),
    "sy": (0, 1, 1, 0, 0, 2, 0, 1),
    "sg": (0, 1, 0, 1, 0, 2, 0, 0),
    "sp": (0, 0, 0, 0, 1, 2, 0, 0),
}
FLAGS = "PEER_TDM RETURN_TDM DIRECT_LDS SIGNAL_AFTER RESERVE_LDS REDUCE_TILE ROUTED_ONLY SKIP_EMPTY_RELEASE".split()
# Optional schedules for the fused four-token return.
# Dispatch controls, fixed top-k/row geometry and TDM payload parallelism.
EXPERIMENTS = {
    "p8": dict(PROGRESS=8),
    "p16": dict(PROGRESS=16),
    "p32": dict(PROGRESS=32),
    "x8": dict(EXPAND=8),
    "x3": dict(EXPAND=3),
    "c8": dict(UNROLL=8),
    "c4": dict(UNROLL=4),
    "merge": dict(MERGE=1),
    "vote": dict(V2_VOTE=1),
    "both": dict(V2_VOTE=1, PROGRESS=16, EXPAND=8),
    "top8": dict(V2_TOPK=8),
    "u14": dict(UNROLL=14),
    "u7": dict(UNROLL=7),
    "r7": dict(V2_CHUNKS=7),
    "r2": dict(V2_CHUNKS=2),
    "r1": dict(V2_ROWS=1),
    "fit": dict(UNROLL=14, V2_TOPK=8, V2_CHUNKS=7),
    "fit1": dict(UNROLL=14, V2_TOPK=8, V2_CHUNKS=7, V2_ROWS=1),
    "fit2": dict(UNROLL=14, V2_TOPK=8),
    "fit3": dict(UNROLL=14, V2_TOPK=8, V2_CHUNKS=7, V2_VOTE=1, PROGRESS=16, EXPAND=8),
    "fit4": dict(UNROLL=14, V2_TOPK=8, V2_VOTE=1, PROGRESS=16, EXPAND=8),
    "tbase": dict(PEER_TDM=1),
    "t4": dict(PEER_TDM=1, V2_WAVES=4),
    "tsolo": dict(PEER_TDM=1, V2_SPARSE=1),
}
for name, tile in [("t8", 32), ("t16", 16), ("t32", 8)]:
    base = dict(PEER_TDM=1, V2_TILE=tile, V2_WAVES=8)
    EXPERIMENTS[name] = base
    EXPERIMENTS[name + "s"] = dict(base, V2_SPARSE=1)
    EXPERIMENTS[name + "p"] = dict(base, PROGRESS=16)


# Derive related schedules without changing the baseline module.
for name, source in {
    "vtop": "top8",
    "vfit": "fit",
    "vfit1": "fit1",
    "vfit2": "fit2",
    "v14": "u14",
    "v7": "r7",
    "vrow": "r1",
}.items():
    EXPERIMENTS[name] = dict(EXPERIMENTS[source], V2_VOTE=1)
for fences in (1, 2, 3):
    EXPERIMENTS[f"v{fences}"] = dict(V2_VOTE=1, PROGRESS=fences)
EXPERIMENTS.update(
    vfit7=dict(V2_VOTE=1, V2_TOPK=8, V2_CHUNKS=7),
    vfit4=dict(V2_VOTE=1, V2_TOPK=8, V2_ROWS=1),
    vfit3=dict(V2_VOTE=1, V2_TOPK=8, V2_CHUNKS=7, V2_ROWS=1),
)
for blocks, waves in [
    (256, 4),
    (128, 2),
    (128, 4),
    (128, 8),
    (64, 2),
    (64, 4),
    (64, 8),
    (32, 4),
    (32, 8),
]:
    EXPERIMENTS[f"g{blocks}w{waves}"] = dict(PEER_TDM=1, V2_SPARSE=1, V2_TILE=8192 // blocks, V2_WAVES=waves)
for name, source, fences in [
    ("g64p2", "g64w8", 2),
    ("g128p2", "g128w4", 2),
    ("g64p1", "g64w8", 1),
]:
    EXPERIMENTS[name] = dict(EXPERIMENTS[source], PROGRESS=fences)


# Pair a less frequent progress update with the fixed top-8 return.
for base, progress in [("blend", 1), ("blend2", 2)]:
    EXPERIMENTS[base] = dict(EXPERIMENTS["vfit3"], PROGRESS=progress)
for interval in (2, 4, 8, 16, 32):
    EXPERIMENTS[f"b{interval}"] = dict(EXPERIMENTS["v1"], V2_BELL=interval)
    EXPERIMENTS[f"blend{interval}b"] = dict(EXPERIMENTS["blend"], V2_BELL=interval)


# For 8192 tokens, 64 or 128 payload blocks. Each wave has its own
# aligned LDS row. Control blocks publish only completed tiles.
for blocks in (64, 128):
    for fences in (1, 2, 4):
        for kind in ("v", "r", "f"):
            opts = dict(
                PEER_TDM=1,
                V2_SPARSE=1,
                V2_TILE=8192 // blocks,
                V2_WAVES=8,
                PROGRESS=fences,
                V2_VOTE=1,
            )
            if kind != "v":
                opts.update(V2_TOPK=8, V2_CHUNKS=7, V2_ROWS=1)
            EXPERIMENTS[f"w{blocks}p{fences}{kind}"] = dict(opts, V2_FANOUT=int(kind == "f"))


def build(key):
    module = "v2_" + key
    flags = dict(zip(FLAGS, CASES.get(key, CASES["s4"]), strict=True))
    flags.update(
        PROGRESS=4,
        EXPAND=5,
        UNROLL=16,
        MERGE=0,
        V2_VOTE=0,
        V2_TOPK=16,
        V2_CHUNKS=4,
        V2_ROWS=2,
        V2_TILE=32,
        V2_BELL=1,
        V2_FANOUT=0,
        V2_WAVES=2,
        V2_SPARSE=0,
    )
    flags.update(EXPERIMENTS.get(key, {}))
    inc = Path(sysconfig.get_path("purelib")) / "torch/include"
    subprocess.run(
        [
            "hipcc",
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            "--offload-arch=gfx1250",
            "-DPRIMUS_TURBO_GFX1250",
            "-D__HIP_PLATFORM_AMD__=1",
            "-DPRIMUS_TURBO_V2_TUNING",
            "-DMODULE_NAME=" + module,
            *[f"-D{name}={value}" for name, value in flags.items()],
            "-I" + str(SRC),
            "-I" + str(SRC / "include"),
            "-I" + str(inc),
            "-I" + sysconfig.get_path("include"),
            "transport.cu",
            "-o",
            module + ".so",
        ],
        check=True,
        cwd=HERE,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cases", nargs="+", choices=list(CASES) + list(EXPERIMENTS))
    group.add_argument("--all", action="store_true", help="Build every screening case")
    args = parser.parse_args()
    if args.all:
        args.cases = list(CASES) + list(EXPERIMENTS)
    elif not args.cases:
        profiles = json.loads((HERE / "profiles.json").read_text())["profiles"]
        args.cases = ["ss", "ts", "sf", "tf", "s4"]
        for entries in profiles.values():
            for cfg in entries.values():
                if cfg.get("schedule"):
                    args.cases.append(cfg["schedule"])
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(build, dict.fromkeys(args.cases)))
