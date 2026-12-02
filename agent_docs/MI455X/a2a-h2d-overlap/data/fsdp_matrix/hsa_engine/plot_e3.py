###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""engine3.png: default vs improved vs improved with H2D/D2H on SDMA engine 3, from the runs next to this file."""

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


VARIANTS = [
    ("def", 0.22, "default"),
    ("both", 0.5, "improved, copies via HIP (engine 0)"),
    ("both_e3", 1.0, "improved + copies on SDMA engine 3"),
]
R = {v: load(v) for v, _, _ in VARIANTS}
solo = {c: R["def"][c][c] for c in ("AG", "RS", "H2D", "D2H", "GEMM")}
NAMES = {"AG": "all-gather", "RS": "reduce-scatter", "H2D": "H2D", "D2H": "D2H", "GEMM": "GEMM"}
COLOR = {"AG": "#e8833a", "RS": "#e8833a", "H2D": "#3b82c4", "D2H": "#3b82c4", "GEMM": "#3a9a5b"}
SCEN = [
    ("AG+H2D", ""),
    ("AG+D2H", ""),
    ("RS+H2D", ""),
    ("RS+D2H", ""),
    ("H2D+AG", "copy issued first"),
    ("D2H+AG", "copy issued first"),
    ("H2D+RS", "copy issued first"),
    ("D2H+RS", "copy issued first"),
    ("AG+GEMM", "GEMM-heavy"),
    ("RS+GEMM", "GEMM-heavy"),
    ("AG+GEMM+D2H", "GEMM-heavy"),
    ("RS+GEMM+D2H", "GEMM-heavy"),
    ("RS+GEMM+H2D", "GEMM-heavy"),
]

BAR, GAP, HEAD = 0.27, 0.03, 0.8
fig, ax = plt.subplots(figsize=(10.5, 17), dpi=110)
y = 0.0
ticks, tick_labels = [], []
for s, note in SCEN:
    comps = s.split("+")
    ax.text(
        -0.15,
        y + 0.3,
        " + ".join(NAMES[c] for c in comps) + (f"   ({note})" if note else ""),
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    y += HEAD
    for c in comps:
        for j, (v, a, _) in enumerate(VARIANTS):
            off = (j - 1) * (BAR + GAP)
            val = 100 * solo[c] / R[v][s][c]
            ax.barh(y + off, val, height=BAR, color=COLOR[c], alpha=a, edgecolor="none")
            ax.text(
                val + 1.2,
                y + off,
                f"{val:.0f}%",
                va="center",
                fontsize=8,
                fontweight="bold" if a == 1.0 else "normal",
            )
        ticks.append(y)
        tick_labels.append(NAMES[c])
        y += 1.0
    y += 0.15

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
fig.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.035)
fig.text(
    0.02,
    0.99,
    "MI455X, 4 GPUs: H2D/D2H moved to their own SDMA engine",
    fontsize=13,
    fontweight="bold",
    va="top",
)
fig.text(
    0.02,
    0.975,
    "improved = ce in-place all-gather + reduce-scatter as CE all-to-all + local sum;  "
    "median of 3 runs, image tas-20261126",
    fontsize=9.5,
    va="top",
    color="#444",
)
fig.legend(
    handles=[
        Patch(color="#e8833a", label="communication"),
        Patch(color="#3b82c4", label="H2D / D2H"),
        Patch(color="#3a9a5b", label="GEMM"),
    ]
    + [Patch(color="#777", alpha=a, label=lbl) for _, a, lbl in VARIANTS],
    loc="upper left",
    bbox_to_anchor=(0.015, 0.963),
    ncol=3,
    fontsize=9.5,
    frameon=False,
)
fig.savefig(os.path.join(HERE, "engine3.png"))
print("WROTE")
