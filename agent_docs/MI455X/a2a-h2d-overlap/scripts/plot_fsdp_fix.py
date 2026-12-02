###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""plot_fsdp_fix.py [DOC_DIR]: the fix charts of fsdp-overlap-MI455X.html, from DOC_DIR/data/fsdp_matrix/hsa_engine
(3 runs per variant, alternating), into DOC_DIR/data/fsdp_matrix/figures:
  fix_gemm.png  the five scenarios where the GEMM loses most, default vs all fixes
  fix_all.png   every overlapped scenario, default / communication fixed / plus copies on their own SDMA engine
Every bar is a component's speed while overlapped as a % of the same component alone in the default config."""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
DATA = DOC / "data" / "fsdp_matrix" / "hsa_engine"
OUT = DOC / "data" / "fsdp_matrix" / "figures"

NAMES = {"AG": "all-gather", "RS": "reduce-scatter", "H2D": "H2D", "D2H": "D2H", "GEMM": "GEMM"}
COLOR = {"AG": "#e8833a", "RS": "#e8833a", "H2D": "#3b82c4", "D2H": "#3b82c4", "GEMM": "#3a9a5b"}
FIXES = "fixed = in-place all-gather on a CE communicator + reduce-scatter as CE all-to-all + local sum"
GEMM_HEAVY = ["AG+GEMM", "RS+GEMM", "AG+GEMM+D2H", "RS+GEMM+D2H", "RS+GEMM+H2D"]
ALL = [
    [
        ("communication + copy", ["AG+H2D", "AG+D2H", "RS+H2D", "RS+D2H"]),
        ("copy issued first", ["H2D+AG", "D2H+AG", "H2D+RS", "D2H+RS"]),
    ],
    [
        ("communication + GEMM", ["AG+GEMM", "RS+GEMM"]),
        ("GEMM + copy", ["GEMM+H2D", "GEMM+D2H"]),
        ("all three", ["AG+GEMM+D2H", "RS+GEMM+D2H", "RS+GEMM+H2D"]),
    ],
]


def load(v):
    out = {}
    for p in sorted(DATA.glob(f"{v}_[0-9].json")):
        for res in json.loads(p.read_text())["results"]:
            for c, x in res["components"].items():
                out.setdefault(res["combo"], {}).setdefault(c, []).append(x["ms"])
    assert out, v
    return {k: {c: statistics.median(v) for c, v in d.items()} for k, d in out.items()}


R = {v: load(v) for v in ("def", "both", "both_e3")}
SOLO = {c: R["def"][c][c] for c in NAMES}


def panel(ax, groups, variants, hx):
    """Draw groups [(heading or None, [scenario])] on ax, headings at axes x = hx; return the y extent used."""
    n = len(variants)
    bar = 0.8 / n
    y, ticks, labels = 0.0, [], []
    for heading, scen in groups:
        if heading:
            ax.text(
                hx,
                y + 0.2,
                heading.upper(),
                ha="left",
                va="center",
                fontsize=9.5,
                color="#777",
                transform=ax.get_yaxis_transform(),
                clip_on=False,
            )
            y += 0.6
        for s in scen:
            comps = s.split("+")
            ax.text(
                hx,
                y + 0.25,
                " + ".join(NAMES[c] for c in comps),
                ha="left",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                transform=ax.get_yaxis_transform(),
                clip_on=False,
            )
            y += 0.75
            for c in comps:
                for j, (v, a, _) in enumerate(variants):
                    off = (j - (n - 1) / 2) * bar
                    val = 100 * SOLO[c] / R[v][s][c]
                    ax.barh(y + off, val, height=bar * 0.9, color=COLOR[c], alpha=a, edgecolor="none")
                    ax.text(
                        val + 1.2,
                        y + off,
                        f"{val:.0f}%",
                        va="center",
                        fontsize=8,
                        fontweight="bold" if a == 1.0 else "normal",
                    )
                ticks.append(y)
                labels.append(NAMES[c])
                y += 1.0
            y += 0.15
    ax.set_yticks(ticks, labels, fontsize=9.5)
    ax.set_xlim(0, 165)
    ax.set_xticks([0, 25, 50, 75, 100, 125, 150], [f"{t}%" for t in (0, 25, 50, 75, 100, 125, 150)])
    ax.axvline(100, color="#666", ls="--", lw=1)
    ax.grid(axis="x", color="#ddd", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return y


def chart(panels, variants, title, path, width):
    """panels: one list of groups per column; variants: [(variant, alpha, legend label)]."""
    n = len(variants)
    rows = max(sum(len(s.split("+")) for _, ss in g for s in ss) for g in panels)
    heads = max(sum(len(ss) for _, ss in g) + sum(1 for h, _ in g if h) for g in panels)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(width, 1.7 + 0.2 * n * rows + 0.3 * heads), dpi=120, squeeze=False
    )
    hx = -0.17 if len(panels) == 1 else -0.3
    ys = [panel(ax, g, variants, hx) for ax, g in zip(axes[0], panels)]
    for ax in axes[0]:
        ax.set_ylim(max(ys), -0.3)
    fig.supxlabel(
        "speed while overlapped  (the same component alone in the default config = 100%)", fontsize=10
    )
    H = fig.get_figheight()
    left = 0.19 if len(panels) == 1 else 0.11
    fig.subplots_adjust(left=left, right=0.98, top=1 - 1.15 / H, bottom=0.6 / H, wspace=0.42)
    fig.text(0.02, 1 - 0.12 / H, title, fontsize=13, fontweight="bold", va="top")
    fig.text(
        0.02,
        1 - 0.42 / H,
        FIXES + ";  median of 3 runs, 4 x MI455X, image tas-20261126",
        fontsize=9,
        va="top",
        color="#444",
    )
    fig.legend(
        handles=[
            Patch(color=COLOR["AG"], label="communication"),
            Patch(color=COLOR["H2D"], label="H2D / D2H"),
            Patch(color=COLOR["GEMM"], label="GEMM"),
        ]
        + [Patch(color="#777", alpha=a, label=lbl) for _, a, lbl in variants],
        loc="upper left",
        bbox_to_anchor=(0.015, 1 - 0.62 / H),
        ncol=3 + n,
        fontsize=9,
        frameon=False,
    )
    fig.savefig(path)


OUT.mkdir(exist_ok=True)
chart(
    [[(None, GEMM_HEAVY)]],
    [("def", 0.3, "default"), ("both_e3", 1.0, "fixed + copies on SDMA engine 3")],
    "MI455X: the GEMM next to FSDP communication, default vs fixed",
    OUT / "fix_gemm.png",
    10.5,
)
chart(
    ALL,
    [
        ("def", 0.22, "default"),
        ("both", 0.5, "fixed, copies via HIP"),
        ("both_e3", 1.0, "fixed + copies on SDMA engine 3"),
    ],
    "MI455X: every overlapped scenario, default vs fixed",
    OUT / "fix_all.png",
    16,
)
print("WROTE", OUT)
