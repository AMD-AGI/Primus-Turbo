###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""plot_fsdp_brief.py [DOC_DIR]: the charts of fsdp-overlap-fix-MI455X.html, from DOC_DIR/data/fsdp_matrix/noinplace
(def = before, fix = after, both_e3 = after with the in-place all-gather, 3 runs each, alternating), into
DOC_DIR/data/fsdp_matrix/figures/:
  default.png       every overlapped scenario of the customer bench, default configuration only
  before_after.png  the nine scenarios that involve communication, before vs after the fixes, plus the in-place
                    all-gather (hatched) where there is an all-gather: it only drops the all-gather's local copy
  free_cus.png      AG+GEMM / RS+GEMM with a Triton persistent GEMM on 256 / 224 / 192 CUs (data/fsdp_matrix/light_gemm)
Labels are Chinese: CJK_FONT_DIR must hold NotoSansCJKsc-Regular.otf and NotoSansCJKsc-Bold.otf
(github.com/notofonts/noto-cjk)."""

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
DATA = DOC / "data" / "fsdp_matrix" / "noinplace"
FIG = DOC / "data" / "fsdp_matrix" / "figures"

for w in ("Regular", "Bold"):
    font_manager.fontManager.addfont(str(Path(os.environ["CJK_FONT_DIR"]) / f"NotoSansCJKsc-{w}.otf"))
plt.rcParams["font.family"] = "Noto Sans CJK SC"

NAMES = {"AG": "all-gather", "RS": "reduce-scatter", "H2D": "H2D", "D2H": "D2H", "GEMM": "GEMM"}
COLOR = {"AG": "#e8833a", "RS": "#e8833a", "H2D": "#3b82c4", "D2H": "#3b82c4", "GEMM": "#3a9a5b"}
KINDS = [
    Patch(color=COLOR["AG"], label="通信"),
    Patch(color=COLOR["H2D"], label="H2D / D2H 拷贝"),
    Patch(color=COLOR["GEMM"], label="GEMM"),
]
BENCH = [
    "AG+H2D",
    "AG+D2H",
    "RS+H2D",
    "RS+D2H",
    "AG+GEMM",
    "RS+GEMM",
    "GEMM+H2D",
    "GEMM+D2H",
    "AG+GEMM+D2H",
    "RS+GEMM+D2H",
    "RS+GEMM+H2D",
]
WITH_COMM = [s for s in BENCH if "AG" in s or "RS" in s]


def load(v, d=DATA):
    out = {}
    for p in sorted(d.glob(f"{v}_[0-9].json")):
        for res in json.loads(p.read_text())["results"]:
            for c, x in res["components"].items():
                out.setdefault(res["combo"], {}).setdefault(c, []).append(x["ms"])
    assert out, v
    return {k: {c: statistics.median(v) for c, v in d.items()} for k, d in out.items()}


BEFORE, AFTER, INPLACE = load("def"), load("fix"), load("both_e3")
SOLO = {c: BEFORE[c][c] for c in NAMES}
LIGHT = {
    v: load(v, DATA.parent / "light_gemm")
    for v in ("d_p256", "d_p224", "d_p192", "n_p256", "n_p224", "n_p192")
}

HEAD, SEP, IN_PER_UNIT, TOP_IN, BOTTOM_IN = 0.75, 0.2, 0.364, 1.1, 0.65
WIDTH_GAP = {1: (0.5, 0.0), 2: (0.36, 0.06), 3: (0.27, 0.04)}


def chart(path, title, note, groups, xmax, xlabel, legend, own_solo=False):
    """``groups`` = [(heading, combo, [(data, alpha[, hatch])])]: one row per component of the combo, the bars drawn
    top to bottom in each row; a bar is % of the component alone in the def runs, or with ``own_solo`` in its own data.
    Groups may have fewer bars than the fullest one; every bar keeps the fullest group's width."""
    width, gap = WIDTH_GAP[max(len(bars) for _, _, bars in groups)]

    def row(bars):
        return (width + gap) * len(bars) + 0.16

    units = sum(HEAD + SEP + row(bars) * len(s.split("+")) for _, s, bars in groups)
    h = units * IN_PER_UNIT + TOP_IN + BOTTOM_IN
    fig, ax = plt.subplots(figsize=(10, h), dpi=130)
    y, ticks, labels = 0.0, [], []
    for heading, s, bars in groups:
        comps = s.split("+")
        ax.text(
            -0.15,
            y + 0.25,
            heading,
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        )
        y += HEAD
        for c in comps:
            for i, (data, a, *hatch) in enumerate(bars):
                off = (i - (len(bars) - 1) / 2) * (width + gap)
                v = 100 * (data[c][c] if own_solo else SOLO[c]) / data[s][c]
                ax.barh(
                    y + off,
                    v,
                    height=width,
                    color=COLOR[c],
                    alpha=a,
                    hatch=hatch[0] if hatch else None,
                    edgecolor="white" if hatch else "none",
                    linewidth=0,
                )
                ax.text(
                    v + 1.2 * xmax / 165,
                    y + off,
                    f"{v:.0f}%",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if a == 1.0 else "normal",
                )
            ticks.append(y)
            labels.append(NAMES[c])
            y += row(bars)
        y += SEP

    ax.set_yticks(ticks, labels, fontsize=9.5)
    ax.set_ylim(y, -0.3)
    ax.set_xlim(0, xmax)
    xt = list(range(0, xmax, 25))
    ax.set_xticks(xt, [f"{t}%" for t in xt])
    ax.axvline(100, color="#666", ls="--", lw=1)
    ax.grid(axis="x", color="#ddd", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    fig.subplots_adjust(left=0.17, right=0.97, top=1 - TOP_IN / h, bottom=BOTTOM_IN / h)
    fig.text(0.02, 1 - 0.19 / h, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.475 / h, note, fontsize=9.5, va="top", color="#444")
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.015, 1 - 0.69 / h),
        ncol=len(legend),
        fontsize=9.5,
        frameon=False,
    )
    FIG.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("WROTE", path)


def title(s):
    return " + ".join(NAMES[c] for c in s.split("+"))


chart(
    FIG / "default.png",
    "MI455X 4 卡：默认配置下同时跑的性能",
    "客户 bench 的全部重叠场景；每个组件同时跑时的速度，单独跑 = 100%；3 次运行取中位数",
    [(title(s), s, [(BEFORE, 1.0)]) for s in BENCH],
    115,
    "同时跑时的速度（单独跑 = 100%）",
    KINDS,
)
chart(
    FIG / "before_after.png",
    "MI455X 4 卡：修复前后对比",
    "修复后 = all-gather 放到 CE 通信器上（非原地），reduce-scatter 改为 CE all-to-all + 本地求和，"
    "H2D/D2H 放到单独的 SDMA 引擎；3 次运行取中位数",
    [
        (
            title(s),
            s,
            [(BEFORE, 0.35), (AFTER, 1.0)] + ([(INPLACE, 1.0, "///")] if "AG" in s.split("+") else []),
        )
        for s in WITH_COMM
    ],
    165,
    "同时跑时的速度（修复前单独跑 = 100%）",
    KINDS
    + [
        Patch(color="#888", alpha=0.35, label="浅色 = 修复前"),
        Patch(color="#888", label="深色 = 修复后"),
        Patch(
            facecolor="#888",
            edgecolor="white",
            hatch="///",
            linewidth=0,
            label="斜线 = 修复后 + all-gather 原地",
        ),
    ],
)
FREE = ((0.3, "p256"), (0.6, "p224"), (1.0, "p192"))
chart(
    FIG / "free_cus.png",
    "MI455X 4 卡：GEMM 给通信留出 CU 时",
    "GEMM 换成 Triton 常驻 GEMM，只改它用的 CU 数（6144³ 下三档速度相同，约为 hipBLASLt 的 55%）；"
    "同一配置单独跑 = 100%；3 次运行取中位数",
    [
        (f"{mode}：{title(s)}", s, [(LIGHT[f"{m}_{v}"], a) for a, v in FREE])
        for m, modes in (("d", ("默认通信",) * 2), ("n", ("修复后（非原地）", "修复后")))
        for s, mode in zip(("AG+GEMM", "RS+GEMM"), modes)
    ],
    115,
    "同时跑时的速度（同一配置单独跑 = 100%）",
    [
        KINDS[0],
        KINDS[2],
        Patch(color="#888", alpha=0.3, label="最浅 = GEMM 占满 256 个 CU"),
        Patch(color="#888", alpha=0.6, label="中 = 留 32 个"),
        Patch(color="#888", label="最深 = 留 64 个"),
    ],
    own_solo=True,
)
