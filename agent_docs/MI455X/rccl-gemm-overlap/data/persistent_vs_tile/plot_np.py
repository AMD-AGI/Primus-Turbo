import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REC = {(r["coll"], r["M"], r["kernel"]): r for r in json.load(open(f"{HERE}/main.json"))["records"]}

LINES = [
    ("hipblaslt", "hipBLASLt (persistent 256 WGs, 512 VGPRs)", "#555555", "--"),
    ("p256w4k128s2", "Triton persistent 256 WGs, 512 VGPRs", "#d62728", "-"),
    ("npw4k128s2", "Triton one WG per tile, 512 VGPRs", "#1f77b4", "-"),
    ("p256w4s3", "Triton persistent 256 WGs, 488 VGPRs", "#2ca02c", "-"),
    ("p256w8", "Triton persistent 256 WGs, 2 waves x 248 VGPRs (as launched today)", "#9acd32", ":"),
]
COLLS = [("ag", "ce all-gather 256 MB"), ("a2a", "ce all-to-all 256 MB")]
MS = [4096, 6144]

fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=110, sharey=True)
for i, (coll, cname) in enumerate(COLLS):
    for j, m in enumerate(MS):
        ax = axes[i][j]
        for k, _, color, ls in LINES:
            r = REC[(coll, m, k)]
            rat = sorted(v / s for s, vs in zip(r["gemm_solo_us"], r["gemm_overlap_us"]) for v in vs)
            x = [100 * (n + 0.5) / len(rat) for n in range(len(rat))]
            ax.plot(x, rat, color=color, ls=ls, lw=2)
        ax.set_title(
            f"{cname},  M={m}  ({m // 256 * 32} tiles, {m // 256 * 32 // 256} per CU)", fontsize=10.5
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(0.9, 2.0)
        ax.axhline(1.0, color="#999", lw=0.8)
        ax.grid(color="#e4e4e4", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 1:
            ax.set_xlabel("iterations, sorted (%)")
        if j == 0:
            ax.set_ylabel("GEMM time overlapped / alone")
fig.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.07, hspace=0.3, wspace=0.08)
fig.text(
    0.01,
    0.985,
    "MI455X, 4 GPUs: GEMM next to a ce collective, persistent vs one workgroup per tile",
    fontsize=13,
    fontweight="bold",
    va="top",
)
fig.text(
    0.01,
    0.95,
    "N=K=8192 bf16, 256x256 output tiles; Triton = Primus-Turbo _bf16_persistent_gemm_kernel; "
    "200 iterations x 4 ranks per line; image tas-20261201; y clipped at 2.0",
    fontsize=9.5,
    va="top",
    color="#444",
)
fig.legend(
    handles=[plt.Line2D([], [], color=c, ls=ls, lw=2, label=lbl) for _, lbl, c, ls in LINES],
    loc="upper left",
    bbox_to_anchor=(0.005, 0.93),
    ncol=2,
    fontsize=9.5,
    frameon=False,
)
fig.savefig(f"{HERE}/persistent_vs_tile.png")
print("WROTE")
