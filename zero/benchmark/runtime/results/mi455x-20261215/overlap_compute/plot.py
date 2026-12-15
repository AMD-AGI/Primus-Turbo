###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Aggregates the collective_compute_overlap.py runs next to this file (median over rounds) into summary.txt and
draws overlap_compute.png. The labels are Chinese: FONT_DIR must hold NotoSansCJKsc-Regular.otf and -Bold.otf.

    FONT_DIR=<fonts> python3 plot.py
"""

import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(os.environ["FONT_DIR"], "NotoSansCJKsc-Regular.otf")
BOLD = os.path.join(os.environ["FONT_DIR"], "NotoSansCJKsc-Bold.otf")
for f in (FONT, BOLD):
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()

runs = ["full_1", "rccl_2", "rccl_3", "zero_2", "zero_3"]
pct = defaultdict(lambda: defaultdict(list))  # (comm, comp) -> side -> [pct]
solo = defaultdict(list)
for r in runs:
    j = json.load(open(f"{D}/{r}.json"))
    for row in j["rows"]:
        if row["kind"] == "solo":
            solo[row["name"]].append(row["rate"])
        else:
            k = (row["comm"], row["comp"])
            pct[k]["comm"].append(row["comm_at_once"]["pct"])
            pct[k]["comp"].append(row["comp_at_once"]["pct"])
med = {k: {s: statistics.median(v) for s, v in d.items()} for k, d in pct.items()}

COMMS = [
    ("rccl_ag", "RCCL all-gather"),
    ("zero_ag_push", "Zero all-gather push（两跳）"),
    ("zero_ag_sym", "Zero all-gather sym（一跳）"),
    ("rccl_rs", "RCCL reduce-scatter"),
    ("zero_rs", "Zero reduce-scatter（reduce 在 CU）"),
    ("rccl_a2a", "RCCL all-to-all"),
    ("zero_a2a_push", "Zero all-to-all push（两跳）"),
    ("zero_a2a_sym", "Zero all-to-all sym（一跳）"),
]
COMPS = [
    ("gemm_8192x8192x8192", "GEMM 8192×8192×8192"),
    ("gemm_16384x7168x2048", "GEMM 16384×7168×2048"),
    ("add", "逐元素 add（HBM 带宽型）"),
]

with open(f"{D}/summary.txt", "w") as out:
    print(
        "solo (median of rounds): " + ", ".join(f"{k} {statistics.median(v):.1f}" for k, v in solo.items()),
        file=out,
    )
    print(f"{'collective':<14} {'compute':<22} {'coll %':>7} {'comp %':>7}  rounds coll / comp", file=out)
    for c, _ in COMMS:
        for p, _ in COMPS:
            m, v = med[(c, p)], pct[(c, p)]
            print(
                f"{c:<14} {p:<22} {m['comm']:7.1f} {m['comp']:7.1f}  "
                f"{' '.join(f'{x:.1f}' for x in v['comm'])} / {' '.join(f'{x:.1f}' for x in v['comp'])}",
                file=out,
            )
print(open(f"{D}/summary.txt").read())

fig, axes = plt.subplots(1, 3, figsize=(19, 11), sharey=True)
H = 0.36
for ax, (p, ptitle) in zip(axes, COMPS):
    ys, labels = [], []
    for i, (c, cname) in enumerate(COMMS):
        y = -i * 1.15
        m = med[(c, p)]
        zero = c.startswith("zero")
        bars = [
            (y + H / 2, m["comm"], "#e8893a" if zero else "#9e9e9e"),
            (y - H / 2, m["comp"], "#3a9a5b" if zero else "#cfcfcf"),
        ]
        for yy, v, col in bars:
            ax.barh(yy, v, height=H, color=col)
            ax.text(v + 1, yy, f"{v:.0f}%", va="center", fontsize=9, fontweight="bold")
        ys.append(y)
        labels.append(cname)
    ax.axvline(100, color="k", ls="--", lw=1)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(ptitle, fontsize=13, fontproperties=font_manager.FontProperties(fname=BOLD))
    ax.grid(axis="x", color="#dddddd", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("同时跑时的速度（各自单独跑 = 100%）")
axes[0].set_yticks(ys)
axes[0].set_yticklabels(labels, fontsize=11)
from matplotlib.patches import Patch

fig.legend(
    handles=[
        Patch(color="#9e9e9e", label="RCCL：通信"),
        Patch(color="#cfcfcf", label="RCCL 同时跑时的计算"),
        Patch(color="#e8893a", label="Zero（SDMA）：通信"),
        Patch(color="#3a9a5b", label="Zero 同时跑时的计算"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.01, 0.935),
    ncol=4,
    frameon=False,
    fontsize=11,
)
fig.suptitle(
    "Zero SDMA collective / RCCL 与计算 kernel 同时跑",
    x=0.01,
    ha="left",
    fontsize=17,
    fontproperties=font_manager.FontProperties(fname=BOLD),
)
fig.text(
    0.01,
    0.95,
    "每对上面一条是通信、下面一条是计算，各自和自己单独跑比；4×MI455X，bf16，all-gather 每 rank 输入 64 MiB"
    "（reduce-scatter / all-to-all 256 MiB）；每个循环单独约 60 ms，测一方时另一方循环长 1.5 倍；3 轮，每轮 10 次取中位数",
    fontsize=10.5,
    color="#444444",
)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{D}/overlap_compute.png", dpi=110)
print("WROTE", f"{D}/overlap_compute.png")
