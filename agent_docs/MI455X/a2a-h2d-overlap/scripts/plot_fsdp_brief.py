###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""plot_fsdp_brief.py [DOC_DIR]: the before / after chart of fsdp-overlap-MI455X-brief.html, from
DOC_DIR/data/fsdp_matrix/hsa_engine (def = before, both_e3 = after, 3 runs each, alternating), into
DOC_DIR/data/fsdp_matrix/figures/before_after.png. Labels are Chinese: CJK_FONT_DIR must hold
NotoSansCJKsc-Regular.otf and NotoSansCJKsc-Bold.otf (github.com/notofonts/noto-cjk)."""

import json
import os
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
DATA = DOC / "data" / "fsdp_matrix" / "hsa_engine"
OUT = DOC / "data" / "fsdp_matrix" / "figures" / "before_after.png"

for w in ("Regular", "Bold"):
    font_manager.fontManager.addfont(str(Path(os.environ["CJK_FONT_DIR"]) / f"NotoSansCJKsc-{w}.otf"))
plt.rcParams["font.family"] = "Noto Sans CJK SC"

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


def load(v):
    out = {}
    for p in sorted(DATA.glob(f"{v}_[0-9].json")):
        for res in json.loads(p.read_text())["results"]:
            for c, x in res["components"].items():
                out.setdefault(res["combo"], {}).setdefault(c, []).append(x["ms"])
    assert out, v
    return {k: {c: statistics.median(v) for c, v in d.items()} for k, d in out.items()}


BEFORE, AFTER = load("def"), load("both_e3")
SOLO = {c: BEFORE[c][c] for c in NAMES}

BAR, GAP, ROW, HEAD = 0.36, 0.06, 1.0, 0.75
fig, ax = plt.subplots(figsize=(10, 12.5), dpi=130)
y, ticks, labels = 0.0, [], []
for s in SCEN:
    comps = s.split("+")
    ax.text(
        -0.15,
        y + 0.25,
        " + ".join(NAMES[c] for c in comps),
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    y += HEAD
    for c in comps:
        for off, data, a in ((-(BAR + GAP) / 2, BEFORE, 0.35), ((BAR + GAP) / 2, AFTER, 1.0)):
            v = 100 * SOLO[c] / data[s][c]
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
        labels.append(NAMES[c])
        y += ROW
    y += 0.2

ax.set_yticks(ticks, labels, fontsize=9.5)
ax.set_ylim(y, -0.3)
ax.set_xlim(0, 165)
ax.set_xticks([0, 25, 50, 75, 100, 125, 150], [f"{t}%" for t in (0, 25, 50, 75, 100, 125, 150)])
ax.axvline(100, color="#666", ls="--", lw=1)
ax.grid(axis="x", color="#ddd", lw=0.6)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("同时跑时的速度（修复前单独跑 = 100%）")
fig.subplots_adjust(left=0.17, right=0.97, top=0.91, bottom=0.05)
fig.text(0.02, 0.985, "MI455X 4 卡：修复前后对比", fontsize=14, fontweight="bold", va="top")
fig.text(
    0.02,
    0.962,
    "修复后 = all-gather 原地 + CE 通信器，reduce-scatter 改为 CE all-to-all + 本地求和，"
    "H2D/D2H 放到单独的 SDMA 引擎；3 次运行取中位数",
    fontsize=9.5,
    va="top",
    color="#444",
)
fig.legend(
    handles=[
        Patch(color=COLOR["AG"], label="通信"),
        Patch(color=COLOR["H2D"], label="H2D / D2H 拷贝"),
        Patch(color=COLOR["GEMM"], label="GEMM"),
        Patch(color="#888", alpha=0.35, label="浅色 = 修复前"),
        Patch(color="#888", label="深色 = 修复后"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.015, 0.945),
    ncol=5,
    fontsize=9.5,
    frameon=False,
)
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT)
print("WROTE", OUT)
