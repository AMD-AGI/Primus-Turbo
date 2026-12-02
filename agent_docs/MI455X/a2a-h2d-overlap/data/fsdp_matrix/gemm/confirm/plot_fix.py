###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""fix_vs_default.png: default vs improved (variant both), from the runs next to this file."""

import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))


def load(v):
    out = {}
    for i in (1, 2, 3):
        for res in json.load(open(os.path.join(HERE, f"{v}_{i}.json")))["results"]:
            for c, x in res["components"].items():
                out.setdefault(res["combo"], {}).setdefault(c, []).append(x["ms"])
    return {k: {c: statistics.median(v) for c, v in d.items()} for k, d in out.items()}


D, B = load("def"), load("both")
solo = {c: D[c][c] for c in ("AG", "RS", "H2D", "D2H", "GEMM")}
NAMES = {"AG": "all-gather", "RS": "reduce-scatter", "H2D": "H2D", "D2H": "D2H", "GEMM": "GEMM"}
COLOR = {"AG": "#e8833a", "RS": "#e8833a", "H2D": "#3b82c4", "D2H": "#3b82c4", "GEMM": "#3a9a5b"}
SCEN = [
    "AG+H2D",
    "AG+D2H",
    "RS+H2D",
    "RS+D2H",
    "AG+GEMM",
    "RS+GEMM",
    "AG+GEMM+D2H",
    "RS+GEMM+D2H",
    "RS+GEMM+H2D",
]
GEMM_HEAVY = {"AG+GEMM", "RS+GEMM", "AG+GEMM+D2H", "RS+GEMM+D2H", "RS+GEMM+H2D"}

BAR, GAP, ROW, HEAD = 0.36, 0.06, 1.0, 0.75
fig, ax = plt.subplots(figsize=(10, 12.5), dpi=130)
y = 0.0
ticks, tick_labels = [], []
for s in SCEN:
    comps = s.split("+")
    name = " + ".join(NAMES[c] for c in comps)
    ax.text(
        -0.15,
        y + 0.25,
        name + ("   (GEMM-heavy)" if s in GEMM_HEAVY else ""),
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    y += HEAD
    for c in comps:
        dp = 100 * solo[c] / D[s][c]
        np_ = 100 * solo[c] / B[s][c]
        for off, v, a in ((-(BAR + GAP) / 2, dp, 0.35), ((BAR + GAP) / 2, np_, 1.0)):
            ax.barh(y + off, v, height=BAR, color=COLOR[c], alpha=a, edgecolor="none")
            ax.text(
                v + 1.2,
                y + off,
                f"{v:.0f}%",
                va="center",
                fontsize=8.5,
                fontweight="bold" if a == 1.0 else "normal",
            )
        ticks.append(y)
        tick_labels.append(NAMES[c])
        y += ROW
    y += 0.2

ax.set_yticks(ticks, tick_labels, fontsize=9.5)
ax.set_ylim(y, -0.3)
ax.set_xlim(0, 165)
ax.set_xticks([0, 25, 50, 75, 100, 125, 150], [f"{t}%" for t in (0, 25, 50, 75, 100, 125, 150)])
ax.axvline(100, color="#666", ls="--", lw=1)
ax.grid(axis="x", color="#ddd", lw=0.6)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("speed while overlapped  (default config, running alone = 100%)")
fig.subplots_adjust(left=0.17, right=0.97, top=0.91, bottom=0.05)
fig.text(0.02, 0.985, "MI455X, 4 GPUs: default vs improved", fontsize=13, fontweight="bold", va="top")
fig.text(
    0.02,
    0.962,
    "improved = ce in-place all-gather + reduce-scatter as CE all-to-all + local sum;  "
    "median of 3 runs, image tas-20261126",
    fontsize=9.5,
    va="top",
    color="#444",
)
fig.legend(
    handles=[
        Patch(color="#e8833a", label="communication"),
        Patch(color="#3b82c4", label="H2D / D2H copy"),
        Patch(color="#3a9a5b", label="GEMM"),
        Patch(color="#888", alpha=0.35, label="light = default"),
        Patch(color="#888", label="solid = improved"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.015, 0.945),
    ncol=5,
    fontsize=9.5,
    frameon=False,
)
fig.savefig(os.path.join(HERE, "fix_vs_default.png"))
print("WROTE")
