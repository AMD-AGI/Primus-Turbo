#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_fsdp_report.py [DOC_DIR]: write DOC_DIR/fsdp-overlap-MI455X.html, the report on the FSDP interference
matrix (all-gather / reduce-scatter vs H2D / D2H copies vs a bf16 GEMM) on MI455X: what each component keeps
when two or three run at once at the bench's default configuration, back-to-back vs overlapped time, why the
copies lose time next to the all-gather, why the communication slows the GEMM, and the fixes with their numbers.
Built from DOC_DIR/data/fsdp_matrix and ../rccl-gemm-overlap/data/persistent_vs_tile; the PNG charts
(scripts/plot_fsdp_fix.py, persistent_vs_tile/plot_np.py) are embedded, so the page loads nothing."""

import base64
import datetime
import html
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
DATA = DOC / "data" / "fsdp_matrix"
W = 760
esc = html.escape

NAMES = {"AG": "all-gather", "RS": "reduce-scatter", "H2D": "H2D", "D2H": "D2H", "GEMM": "GEMM"}
KIND = {"AG": "comm", "RS": "comm", "H2D": "copy", "D2H": "copy", "GEMM": "gemm"}
OVERLAP = (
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
)
GROUPS = (
    ("通信 + 拷贝", OVERLAP[0:4]),
    ("通信 + GEMM", OVERLAP[4:6]),
    ("GEMM + 拷贝", OVERLAP[6:8]),
    ("三者同时", OVERLAP[8:11]),
)


###############################################################################
# Data
###############################################################################


def load_runs(pattern):
    """combo -> component -> {ms, rate, pct: [per run]} over the JSON files matching ``pattern``."""
    runs = [json.loads(p.read_text()) for p in sorted(DATA.glob(pattern))]
    assert runs, pattern
    out = {}
    for run in runs:
        for res in run["results"]:
            for name, c in res["components"].items():
                d = out.setdefault(res["combo"], {}).setdefault(name, {"ms": [], "rate": [], "pct": []})
                d["ms"].append(c["ms"])
                d["rate"].append(c["rate"])
                d["pct"].append(c["pct_of_solo"])
    return out, runs[0]["meta"], len(runs)


BASE, META, N_RUNS = load_runs("default/base_*.json")
NODDA, _, _ = load_runs("default/nodda_*.json")
CF, _, _ = load_runs("default/cf_*.json")
SWEEP = {}
for p in sorted(DATA.glob("copy_sweep_c*.json")):
    m = re.match(r"copy_sweep_c(\d+)x(\d+)(_nodda)?\.json", p.name)
    SWEEP[int(m[1]), int(m[2]), bool(m[3])] = load_runs(p.name)[0]
# the fix runs: each directory is one job alternating its variants, 3 runs each (variants.txt there)
HSA = {v: load_runs(f"hsa_engine/{v}_[0-9].json")[0] for v in ("def", "both", "both_e3")}
CONF = {v: load_runs(f"gemm/confirm/{v}_[0-9].json")[0] for v in ("def", "ag", "rs", "both")}
SPLIT = {v: load_runs(f"rs_split/{v}_[0-9].json")[0] for v in ("def", "a2a", "nosum", "sum")}
SCREEN = {v: load_runs(f"gemm/screen/{v}.json")[0] for v in ("v02", "v03", "v11", "v12")}
PVT = DOC.parent / "rccl-gemm-overlap" / "data" / "persistent_vs_tile"
PVT_RECS = [r for f in ("main.json", "hbl.json") for r in json.loads((PVT / f).read_text())["records"]]
FIGS = DATA / "figures"
GEMM_HEAVY = ("AG+GEMM", "RS+GEMM", "AG+GEMM+D2H", "RS+GEMM+D2H", "RS+GEMM+H2D")
COPY_FIRST = ("H2D+AG", "D2H+AG", "H2D+RS", "D2H+RS")


def med(d, key):
    return statistics.median(d[key])


def solo_ms(data, name):
    return med(data[name][name], "ms")


def path_lines(name):
    return [line.strip() for line in (DATA / "default" / name).open() if line.strip()]


def keep(runs, v, combo, name):
    """Speed of ``name`` in ``combo`` under variant ``v``, % of ``name`` alone in the same job's default runs."""
    return 100 * solo_ms(runs["def"], name) / med(runs[v][combo][name], "ms")


def overlapped_ms(data, combo):
    return max(med(data[combo][n], "ms") for n in combo.split("+"))


###############################################################################
# Formatting
###############################################################################


def clamp(v, lo, hi):
    return min(max(v, lo), hi)


def tint(alpha):
    return f' style="background:rgba(224,49,49,{alpha:.2f})"' if alpha else ""


def pct_cell(d, show_range=True):
    """Median % of solo, red under 90%, with the min-max over runs when it spreads over 3 points."""
    p = statistics.median(d["pct"])
    a = 0.1 + 0.45 * clamp((90 - p) / 60, 0, 1) if p < 90 else 0
    lo, hi = min(d["pct"]), max(d["pct"])
    rng = f"<small>（{lo:.0f}–{hi:.0f}%）</small>" if show_range and hi - lo >= 3 else ""
    return f"<td{tint(a)}>{min(p, 100):.0f}%{rng}</td>"


def rate_txt(name, v):
    return f"{v:,.0f} TFLOP/s" if name == "GEMM" else f"{v:,.1f} GB/s"


def combo_name(combo):
    return " + ".join(NAMES[n] for n in combo.split("+"))


def legend(items):
    out = "".join(f'<span><i class="sw {cls}"></i>{esc(name)}</span>' for name, cls in items)
    return f'<div class="legend">{out}</div>'


###############################################################################
# Chart
###############################################################################


def pct_chart():
    """Per overlapped scenario, each component's median % of its solo rate."""
    bar, gap, pad = 10, 3, 14
    rows = []
    for combo in OVERLAP:
        names = combo.split("+")
        rows.append((combo, [(n, min(med(BASE[combo][n], "pct"), 100)) for n in names]))
    label_w, right = 210, 70
    top, bottom = 6, 44
    heights = [len(n) * bar + (len(n) - 1) * gap + pad for _, n in rows]
    H = top + sum(heights) + bottom
    x0, x1 = label_w, W - right
    sx = lambda v: x0 + v / 100 * (x1 - x0)
    out = [
        f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="同时跑时各组件保留的性能">'
    ]
    for t in (0, 25, 50, 75, 90, 100):
        X = sx(t)
        cls = "grid zero" if t == 0 else "grid ref" if t == 90 else "grid"
        out.append(f'<line class="{cls}" x1="{X:.1f}" x2="{X:.1f}" y1="{top}" y2="{H - bottom + 4}"/>')
        out.append(f'<text class="tick" x="{X:.1f}" y="{H - bottom + 18}" text-anchor="middle">{t}%</text>')
    out.append(
        f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 6}" text-anchor="middle">同时跑时的性能，占单独跑的比例（越大越好）</text>'
    )
    y = top
    for (combo, vals), h in zip(rows, heights):
        tip = "；".join(f"{NAMES[n]} {v:.0f}%" for n, v in vals)
        out.append(f"<g><title>{esc(combo_name(combo))}：{esc(tip)}</title>")
        out.append(f'<rect class="hit" x="0" y="{y:.1f}" width="{W}" height="{h}"/>')
        inner = len(vals) * bar + (len(vals) - 1) * gap
        out.append(
            f'<text x="{label_w - 10}" y="{y + pad / 2 + inner / 2:.1f}" dy="0.35em" text-anchor="end">{esc(combo_name(combo))}</text>'
        )
        for j, (n, v) in enumerate(vals):
            by = y + pad / 2 + j * (bar + gap)
            out.append(
                f'<rect class="bar {KIND[n]}" x="{x0}" y="{by:.1f}" width="{max(sx(v) - x0, 1.5):.1f}" height="{bar}"/>'
            )
            out.append(
                f'<text class="val" x="{sx(v) + 4:.1f}" y="{by + bar / 2:.1f}" dy="0.35em">{v:.0f}%</text>'
            )
        out.append("</g>")
        y += h
    out.append("</svg></div>")
    return "".join(out)


###############################################################################
# Tables
###############################################################################


def result_table():
    body = []
    for gname, combos in GROUPS:
        body.append(f'<tr class="gh"><td colspan="6">{esc(gname)}</td></tr>')
        for combo in combos:
            names = combo.split("+")
            for i, n in enumerate(names):
                d, s = BASE[combo][n], BASE[n][n]
                first = f'<td rowspan="{len(names)}">{esc(combo_name(combo))}</td>' if i == 0 else ""
                body.append(
                    f'<tr>{first}<td class="l">{esc(NAMES[n])}</td>'
                    f"<td>{med(s, 'ms'):.2f}<small>（{rate_txt(n, med(s, 'rate'))}）</small></td>"
                    f"<td>{med(d, 'ms'):.2f}<small>（{rate_txt(n, med(d, 'rate'))}）</small></td>"
                    f"{pct_cell(d)}</tr>"
                )
    head = "<tr><th>场景</th><th>组件</th><th>单独跑 ms</th><th>同时跑 ms</th><th>保留</th></tr>"
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def serial_table():
    body = []
    for combo in OVERLAP:
        names = combo.split("+")
        serial = sum(solo_ms(BASE, n) for n in names)
        ideal = max(solo_ms(BASE, n) for n in names)
        ov = max(med(BASE[combo][n], "ms") for n in names)
        best = 1 - ideal / serial
        save = clamp(1 - ov / serial, 0, best)
        got = save / best if best > 0 else 1
        a = 0.1 + 0.45 * clamp((0.8 - got) / 0.8, 0, 1) if got < 0.8 else 0
        body.append(
            f"<tr><td>{esc(combo_name(combo))}</td><td>{serial:.2f}</td><td>{ideal:.2f}</td><td>≥ {ov:.2f}</td>"
            f"<td{tint(a)}>{100 * save:.0f}%<small>（最多 {100 * best:.0f}%）</small></td></tr>"
        )
    head = "<tr><th>场景</th><th>串行 ms<br>（单独时间相加）</th><th>理想 ms<br>（最长的一个）</th><th>重叠后 ms</th><th>比串行省下</th></tr>"
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def cause_table():
    body = []
    for comm in ("AG", "RS"):
        for copy in ("H2D", "D2H"):
            combo, rev = f"{comm}+{copy}", f"{copy}+{comm}"
            cells = ""
            for data, key in ((BASE, combo), (NODDA, combo), (CF, rev)):
                cells += pct_cell(data[key][comm], False) + pct_cell(data[key][copy], False)
            body.append(f"<tr><td>{esc(combo_name(combo))}</td>{cells}</tr>")
    groups = (
        "默认（通信先下发，bench 原样）",
        "<code>RCCL_DDA_ENABLE=0</code>（通信先下发）",
        "拷贝先下发（默认 RCCL）",
    )
    head = (
        '<tr><th rowspan="2">组合</th>'
        + "".join(f'<th colspan="2" class="grp">{g}</th>' for g in groups)
        + "</tr><tr>"
        + "<th>通信</th><th>拷贝</th>" * 3
        + "</tr>"
    )
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def sweep_table():
    body = []
    for (mb, n, nodda), data in sorted(SWEEP.items(), key=lambda kv: (kv[0][2], -kv[0][0] * kv[0][1])):
        if nodda:
            continue
        t = solo_ms(data, "H2D")
        cells = "".join(pct_cell(data[f"AG+{c}"][c], False) for c in ("H2D", "D2H"))
        cells += "".join(pct_cell(data[f"RS+{c}"][c], False) for c in ("H2D", "D2H"))
        nd = SWEEP.get((mb, n, True))
        cells += (
            "".join(pct_cell(nd[f"AG+{c}"][c], False) for c in ("H2D", "D2H"))
            if nd
            else '<td class="na">—</td><td class="na">—</td>'
        )
        body.append(f"<tr><td>{mb} MiB × {n}</td><td>{t:.2f}</td>{cells}</tr>")
    default_t = solo_ms(BASE, "H2D")
    cells = "".join(pct_cell(BASE[f"AG+{c}"][c], False) for c in ("H2D", "D2H"))
    cells += "".join(pct_cell(BASE[f"RS+{c}"][c], False) for c in ("H2D", "D2H"))
    cells += "".join(pct_cell(NODDA[f"AG+{c}"][c], False) for c in ("H2D", "D2H"))
    body.insert(
        0,
        f"<tr><td>{META['copy_mb']} MiB × {META['inner'][1]}（默认）</td><td>{default_t:.2f}</td>{cells}</tr>",
    )
    head = (
        '<tr><th rowspan="2">拷贝</th><th rowspan="2">H2D 单独 ms</th>'
        '<th colspan="2" class="grp">all-gather 先下发</th><th colspan="2" class="grp">reduce-scatter 先下发</th>'
        '<th colspan="2" class="grp">all-gather 先下发，<code>RCCL_DDA_ENABLE=0</code></th></tr>'
        "<tr>" + "<th>H2D</th><th>D2H</th>" * 3 + "</tr>"
    )
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def table(head, body):
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def keep_cell(v):
    a = 0.1 + 0.45 * clamp((90 - v) / 60, 0, 1) if v < 90 else 0
    return f"<td{tint(a)}>{v:.0f}%</td>"


def figure(path, alt, caption):
    b64 = base64.b64encode(path.read_bytes()).decode()
    return (
        f'<figure><img src="data:image/png;base64,{b64}" alt="{esc(alt)}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def knob_table():
    """RCCL settings next to the GEMM: the communication alone and the GEMM kept while overlapped."""
    rows = [
        (
            "默认",
            "reduce-scatter",
            solo_ms(BASE, "RS"),
            med(BASE["RS+GEMM"]["GEMM"], "pct"),
            f"{N_RUNS} 次中位数",
        ),
        (
            "<code>NCCL_MAX_NCHANNELS=128</code>",
            "reduce-scatter",
            solo_ms(SCREEN["v11"], "RS"),
            med(SCREEN["v11"]["RS+GEMM"]["GEMM"], "pct"),
            "1 次",
        ),
        (
            "<code>NCCL_MAX_NCHANNELS=64</code>",
            "reduce-scatter",
            solo_ms(SCREEN["v12"], "RS"),
            med(SCREEN["v12"]["RS+GEMM"]["GEMM"], "pct"),
            "1 次",
        ),
        (
            "默认（CE-Scratch）",
            "all-gather",
            solo_ms(BASE, "AG"),
            med(BASE["AG+GEMM"]["GEMM"], "pct"),
            f"{N_RUNS} 次中位数",
        ),
        (
            "<code>RCCL_DDA_ENABLE=0</code>（RCCL kernel）",
            "all-gather",
            solo_ms(NODDA, "AG"),
            med(NODDA["AG+GEMM"]["GEMM"], "pct"),
            f"{N_RUNS} 次中位数",
        ),
    ]
    body = [
        f'<tr><td>{s}</td><td class="l">{c}</td><td>{t:.2f}</td>{keep_cell(g)}<td class="l"><small>{n}</small></td></tr>'
        for s, c, t, g, n in rows
    ]
    head = (
        "<tr><th>设置</th><th>通信</th><th>通信单独 ms</th><th>同时跑时 GEMM 保留</th><th>运行次数</th></tr>"
    )
    return table(head, body)


def split_table():
    """GEMM kept next to each piece of the CE reduce-scatter, and next to the CE all-gather in / out of place."""
    rows = [
        (
            "RCCL 默认 reduce-scatter（256 个 workgroup 的 RCCL kernel）",
            keep(SPLIT, "def", "RS+GEMM", "GEMM"),
            "3 次",
        ),
        (
            "CE all-to-all + 本地求和（修复后的 reduce-scatter）",
            keep(SPLIT, "a2a", "RS+GEMM", "GEMM"),
            "3 次",
        ),
        ("只做 CE all-to-all（握手 + 拷贝 kernel）", keep(SPLIT, "nosum", "RS+GEMM", "GEMM"), "3 次"),
        ("只做本地求和（65536 个 workgroup）", keep(SPLIT, "sum", "RS+GEMM", "GEMM"), "3 次"),
        ("CE all-gather，非原地（握手 + 拷贝 kernel）", med(SCREEN["v02"]["AG+GEMM"]["GEMM"], "pct"), "1 次"),
        (
            "CE all-gather，原地（通信 stream 上没有 CU kernel）",
            keep(SPLIT, "a2a", "AG+GEMM", "GEMM"),
            "3 次",
        ),
    ]
    body = [
        f'<tr><td>{esc(s)}</td>{keep_cell(g)}<td class="l"><small>{n}</small></td></tr>' for s, g, n in rows
    ]
    return table("<tr><th>GEMM 旁边跑的通信</th><th>GEMM 保留</th><th>运行次数</th></tr>", body)


PVT_ROWS = (
    ("hipblaslt", (4096, 6144), "hipBLASLt <code>MT256x256x128</code>", "常驻，256", "512"),
    ("p256w4k128s2", (4096, 6144), "Triton，BLOCK_K 128，2 stage（LDS 272 KB）", "常驻，256", "512"),
    ("p256w4k128s1", (4096, 6144), "Triton，BLOCK_K 128，1 stage（LDS 64 KB）", "常驻，256", "512"),
    ("p256w4s3", (4096, 6144), "Triton，BLOCK_K 64，3 stage", "常驻，256", "488"),
    ("p256w8", (4096, 6144), "Triton，现在的 launch 参数（8 个 wave）", "常驻，256", "248 × 2"),
    ("npw4k128s2", (4096, 6144), "Triton，BLOCK_K 128，2 stage（LDS 272 KB）", "一个 tile 一个", "512"),
    ("hipblaslt", (5888,), "hipBLASLt <code>MT256x256x128</code>", "一个 tile 一个（736）", "512"),
)


def pvt_stats(kernel, m):
    """Per collective (ag, a2a): GEMM solo us, and the overlapped / solo ratio's median, p90, share > 1.2x."""
    out = []
    for r in PVT_RECS:
        if r["kernel"] != kernel or r["M"] != m:
            continue
        rat = sorted(v / s for s, vs in zip(r["gemm_solo_us"], r["gemm_overlap_us"]) for v in vs)
        q = statistics.quantiles(rat, n=10)
        out.append(
            (
                statistics.median(r["gemm_solo_us"]),
                statistics.median(rat),
                q[8],
                100 * sum(x > 1.2 for x in rat) / len(rat),
            )
        )
    assert len(out) == 2, (kernel, m)
    return out


def span2(xs, fmt, unit=""):
    a, b = (format(min(xs), fmt), format(max(xs), fmt))
    return f"{a}{unit}" if a == b else f"{a}–{b}{unit}"


def pvt_table():
    body = []
    for kernel, ms, name, grid, vgpr in PVT_ROWS:
        for i, m in enumerate(ms):
            st = pvt_stats(kernel, m)
            first = (
                f'<td rowspan="{len(ms)}">{name}</td><td rowspan="{len(ms)}" class="l">{grid}</td>'
                f'<td rowspan="{len(ms)}">{vgpr}</td>'
                if i == 0
                else ""
            )
            slow = max(x[3] for x in st)
            p90 = max(x[2] for x in st)
            a = 0.1 + 0.45 * clamp((p90 - 1.1) / 0.7, 0, 1) if p90 > 1.15 else 0
            body.append(
                f"<tr>{first}<td>{m}</td><td>{statistics.median(x[0] for x in st):.0f}</td>"
                f"<td>{span2([x[1] for x in st], '.2f', '×')}</td><td{tint(a)}>{span2([x[2] for x in st], '.2f', '×')}</td>"
                f"<td{tint(a)}>{span2([x[3] for x in st], '.0f', '%') if slow > 0.5 else '0'}</td></tr>"
            )
    head = (
        '<tr><th rowspan="2">GEMM</th><th rowspan="2">workgroup</th><th rowspan="2">每个 wave<br>的 VGPR</th>'
        '<th rowspan="2">M</th><th rowspan="2">单独 µs</th>'
        '<th colspan="3" class="grp">同时跑时 ÷ 单独（all-gather 和 all-to-all 的范围）</th></tr>'
        "<tr><th>中位数</th><th>p90</th><th>超过 1.2× 的迭代</th></tr>"
    )
    return table(head, body)


def step_table():
    """Each fix alone (gemm/confirm): % of the default component alone."""
    vs = ("def", "ag", "rs", "both")
    body = []
    for combo in GEMM_HEAVY:
        names = combo.split("+")
        for i, n in enumerate(names):
            first = f'<td rowspan="{len(names)}">{esc(combo_name(combo))}</td>' if i == 0 else ""
            cells = "".join(keep_cell(keep(CONF, v, combo, n)) for v in vs)
            body.append(f'<tr>{first}<td class="l">{esc(NAMES[n])}</td>{cells}</tr>')
    head = (
        "<tr><th>场景</th><th>组件</th><th>默认</th><th>只改 all-gather<br>（原地 + CE）</th>"
        "<th>只改 reduce-scatter<br>（CE all-to-all + 求和）</th><th>两项都改</th></tr>"
    )
    return table(head, body)


def total_table():
    """Overlapped time, default vs all fixes (hsa_engine def / both_e3)."""
    d, f = HSA["def"], HSA["both_e3"]
    groups = (
        ("通信 + 拷贝", OVERLAP[0:4]),
        ("拷贝先下发", COPY_FIRST),
        ("通信 + GEMM", OVERLAP[4:6]),
        ("GEMM + 拷贝", OVERLAP[6:8]),
        ("三者同时", OVERLAP[8:11]),
    )
    body = []
    for gname, combos in groups:
        body.append(f'<tr class="gh"><td colspan="4">{esc(gname)}</td></tr>')
        for combo in combos:
            serial = sum(solo_ms(d, n) for n in combo.split("+"))
            od, of = overlapped_ms(d, combo), overlapped_ms(f, combo)
            sd, sf = 1 - od / serial, 1 - of / serial
            a = 0.1 + 0.45 * clamp(-sd / 0.3, 0, 1) if sd < 0.02 else 0
            body.append(
                f"<tr><td>{esc(combo_name(combo))}</td><td>{serial:.2f}</td>"
                f"<td{tint(a)}>≥ {od:.2f}<small>（{100 * sd:+.0f}%）</small></td>"
                f"<td>≥ {of:.2f}<small>（{100 * sf:+.0f}%）</small></td></tr>"
            )
    head = (
        "<tr><th>场景</th><th>串行 ms<br>（默认单独时间相加）</th><th>默认，重叠后 ms</th>"
        "<th>三项修改都用，重叠后 ms</th></tr>"
    )
    return table(head, body)


###############################################################################
# Page
###############################################################################


def page():
    p = lambda combo, n, data=BASE: min(med(data[combo][n], "pct"), 100)
    rng = lambda combo, n, data=BASE: (min(data[combo][n]["pct"]), max(data[combo][n]["pct"]))
    copy_ag = [p(f"AG+{c}", c) for c in ("H2D", "D2H")]
    gemm_copy = [p(f"GEMM+{c}", n) for c in ("H2D", "D2H") for n in ("GEMM", c)]
    cf_ag = [p(f"{c}+AG", "AG", CF) for c in ("H2D", "D2H")]
    rs_gemm_lo, rs_gemm_hi = rng("RS+GEMM", "GEMM")
    ag_solo, ag_solo_nodda = solo_ms(BASE, "AG"), solo_ms(NODDA, "AG")
    serial_rs_gemm = solo_ms(BASE, "RS") + solo_ms(BASE, "GEMM")
    ov_rs_gemm = max(med(BASE["RS+GEMM"][n], "ms") for n in ("RS", "GEMM"))
    sweep_min = min(
        min(d[f"AG+{c}"][c]["pct"]) for (mb, n, nd), d in SWEEP.items() if not nd for c in ("H2D", "D2H")
    )
    small = min((k for k in SWEEP if not k[2]), key=lambda k: k[0] * k[1])
    path = path_lines("path.txt")
    today = datetime.date.today().isoformat()
    span = lambda xs, f=".0f": (
        f"{min(xs):{f}}" if f"{min(xs):{f}}" == f"{max(xs):{f}}" else f"{min(xs):{f}}–{max(xs):{f}}"
    )
    m = META

    fix = lambda combo, n: keep(HSA, "both_e3", combo, n)
    dflt = lambda combo, n: keep(HSA, "def", combo, n)
    comps = lambda combos, names: [(c, n) for c in combos for n in c.split("+") if n in names]
    every = OVERLAP + COPY_FIRST
    gemm_fix = [fix(c, n) for c, n in comps(every, ("GEMM",))]
    copy_fix = [fix(c, n) for c, n in comps(every, ("H2D", "D2H"))]
    ag_fix = [fix(c, n) for c, n in comps(every, ("AG",))]
    rs_fix = [fix(c, n) for c, n in comps(every, ("RS",))]
    cf_ag_fix = [fix(c, "AG") for c in COPY_FIRST if "AG" in c]
    cf_rs_def = [dflt(c, "RS") for c in COPY_FIRST if "RS" in c]
    cf_rs_both = [keep(HSA, "both", c, "RS") for c in COPY_FIRST if "RS" in c]
    cf_rs_fix = [fix(c, "RS") for c in COPY_FIRST if "RS" in c]
    ag_solo_def, ag_solo_fix = solo_ms(HSA["def"], "AG"), solo_ms(HSA["both_e3"], "AG")
    rs_solo_def, rs_solo_fix = solo_ms(HSA["def"], "RS"), solo_ms(HSA["both_e3"], "RS")
    split = {v: keep(SPLIT, v, "RS+GEMM", "GEMM") for v in SPLIT}

    def pvt(kernel, mm):
        """Share of iterations over 1.2x solo, their median ratio, and the GEMM solo us, ag and a2a pooled."""
        rat, solo = [], []
        for r in PVT_RECS:
            if r["kernel"] == kernel and r["M"] == mm:
                rat += [v / s for s, vs in zip(r["gemm_solo_us"], r["gemm_overlap_us"]) for v in vs]
                solo.append(statistics.median(r["gemm_solo_us"]))
        slow = [x for x in rat if x > 1.2]
        return dict(
            share=100 * len(slow) / len(rat),
            level=statistics.median(slow) if slow else 1.0,
            med=statistics.median(rat),
            solo=statistics.median(solo),
        )

    MS2 = (4096, 6144)
    p512 = [pvt(k, mm) for k in ("p256w4k128s2", "p256w4k128s1") for mm in MS2]
    hip = [pvt("hipblaslt", mm) for mm in MS2]
    tile = {mm: pvt("npw4k128s2", mm) for mm in MS2}
    tile_extra = [(tile[mm]["level"] - 1) * tile[mm]["solo"] for mm in MS2]
    p512_extra = [100 * (x["level"] - 1) for x in p512]
    hip5888 = pvt("hipblaslt", 5888)
    w8 = [r for r in PVT_RECS if r["kernel"] == "p256w8" and r["M"] == 4096]
    w8_comm_solo = statistics.median(r["comm_solo_us"] for r in w8)
    w8_comm_ov = statistics.median(x for r in w8 for x in r["comm_overlap_med_us"])

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：FSDP 通信与 H2D/D2H、GEMM 重叠干扰：原因与修复</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>MI455X：FSDP 通信与 H2D/D2H、GEMM 重叠干扰：原因与修复</h1>
<p class="sub">4 × MI455X（gfx1250，单 tray）· CPU 内存 16/16 通道、2 TB · ROCm 10.2 运行时 · RCCL 2.32.3 · PyTorch 2.14 · <code>overlap_bench_v3_1.py</code> 默认配置 · 每组 {N_RUNS} 次运行取中位数 · {today}</p>
<nav><a href="#tldr">1 结论</a><a href="#setup">2 测试配置</a><a href="#result">3 默认配置的结果</a><a href="#cause">4 拷贝为什么受影响</a><a href="#gemm">5 通信为什么拖慢 GEMM</a><a href="#fix">6 修复方法和效果</a><a href="#check">7 需要确认的信息</a><a href="#sweep">附录 A 拷贝大小的影响</a><a href="#repro">附录 B 复现</a></nav>

<h2 id="tldr">1 结论</h2>
<p><b>默认配置</b>（bench 原样，第 3、4 节）：</p>
<ul>
<li><b>最大的干扰是通信和 GEMM 同时跑。</b>
<ul>
<li>reduce-scatter + GEMM：GEMM 只剩 {p("RS+GEMM", "GEMM"):.0f}%（{N_RUNS} 次在 {rs_gemm_lo:.0f}–{rs_gemm_hi:.0f}% 之间），reduce-scatter 剩 {p("RS+GEMM", "RS"):.0f}%。串行 {serial_rs_gemm:.2f} ms，重叠后 ≥ {ov_rs_gemm:.2f} ms，基本没有省下时间。</li>
<li>all-gather + GEMM：GEMM 剩 {p("AG+GEMM", "GEMM"):.0f}%，all-gather 剩 {p("AG+GEMM", "AG"):.0f}%。</li>
</ul></li>
<li><b>all-gather 和 H2D/D2H 在同一个 SDMA 引擎上排队。</b>
<ul>
<li>通信先发时，拷贝剩 {span(copy_ag)}%。拷贝越小损失越明显：{small[0]} MiB × {small[1]} 的拷贝只剩 {sweep_min:.0f}%（附录 A）。</li>
<li>拷贝先发时，all-gather 只剩 {span(cf_ag)}%。</li>
</ul></li>
<li>GEMM 和拷贝互不影响（≥ {math.floor(min(gemm_copy))}%）；reduce-scatter 和拷贝基本互不影响。</li>
</ul>
<p><b>通信拖慢 GEMM 的原因</b>（第 5 节）：通信也要在计算单元（CU）上跑 kernel，和 GEMM 抢 CU。</p>
<ul>
<li><b>默认的 reduce-scatter</b>：是 256 个 workgroup 的 RCCL kernel，每个用 84 KB LDS。GEMM 的每个 workgroup 用 266 KB，一个 CU 只有 320 KB LDS，两者放不进同一个 CU，只能轮流用。</li>
<li><b>默认的 all-gather（CE-Scratch）</b>：数据走 SDMA，但每次还要跑两个 256-workgroup 的 kernel，把数据搬进、搬出 RCCL 的暂存区。</li>
<li><b>换成 SDMA 直接搬数据的 CE 通信后，仍有少量 CU 工作</b>：
<ul>
<li>每次一个 1-workgroup 的握手 kernel；</li>
<li>源和目的不是同一块内存时，还有一个 256-workgroup 的拷贝 kernel；</li>
<li>reduce-scatter 还要在 CU 上求和。</li>
</ul></li>
<li><b>握手 kernel 碰上“常驻、占满寄存器”的 GEMM</b>（每个 CU 一个 workgroup，每个 wave 用满 512 个 VGPR）时，GEMM 在 {span([x["share"] for x in hip])}% 的迭代里慢到 {span([x["level"] for x in hip], ".2f")} 倍。我们用 Triton GEMM 验证过：寄存器不占满就没有这个现象。
<ul>
<li>本 bench 的 GEMM（{m["gemm_n"]}³，576 个 workgroup）不是这种 kernel，不受影响。</li>
<li>训练里 N=K=8192、M 在 1664–7680 的 hipBLASLt GEMM 是这种 kernel。</li>
</ul></li>
</ul>
<p><b>修复方法</b>（第 6 节，三项一起用）：</p>
<ol>
<li><b>all-gather 原地做（FSDP2 本来就是），并放到 CE 通信器上。</b>CE 通信器指 <code>cta_policy=ZERO</code>，缓冲区用 <code>ncclMemAlloc</code> 分配并注册为对称 window。效果：
<ul>
<li>通信 stream 上不再有 CU kernel；</li>
<li>all-gather 单独从 {ag_solo_def:.2f} ms 降到 {ag_solo_fix:.2f} ms；</li>
<li>旁边的 GEMM 从 {dflt("AG+GEMM", "GEMM"):.0f}% 升到 {fix("AG+GEMM", "GEMM"):.0f}%。</li>
</ul></li>
<li><b>reduce-scatter 改成 CE all-to-all 加本地求和。</b>效果：
<ul>
<li>GEMM 从 {dflt("RS+GEMM", "GEMM"):.0f}% 升到 {fix("RS+GEMM", "GEMM"):.0f}%；</li>
<li>reduce-scatter 同时跑时从 {dflt("RS+GEMM", "RS"):.0f}% 升到 {fix("RS+GEMM", "RS"):.0f}%，但单独跑慢了 {100 * (rs_solo_fix / rs_solo_def - 1):.0f}%（{rs_solo_def:.2f} → {rs_solo_fix:.2f} ms）。</li>
</ul></li>
<li><b>H2D/D2H 放到单独的 SDMA 引擎</b>（用 HSA 接口指定引擎 3）。效果：
<ul>
<li>拷贝在所有场景都是 {span(copy_fix)}%；</li>
<li>拷贝先发时 all-gather 不再被堵：从 {span(cf_ag)}% 变成默认单独速度的 {span(cf_ag_fix)}%。</li>
</ul></li>
</ol>
<p><b>三项都用后</b>（图 6.1、6.2）：</p>
<ul>
<li>所有场景里 GEMM ≥ {min(gemm_fix):.0f}%，拷贝 {span(copy_fix)}%；</li>
<li>all-gather 是默认单独速度的 {span(ag_fix)}%，reduce-scatter 是 {span(rs_fix)}%。</li>
</ul>
<p>还有两件事没解决：</p>
<ul>
<li>剩下的 GEMM 损失主要来自 reduce-scatter 的 all-to-all 和求和 kernel（5.2 节）；</li>
<li>拷贝换引擎目前绕开了 HIP stream，落地前要补上和 stream 之间的同步（6.5 节）。</li>
</ul>

<h2 id="setup">2 测试配置</h2>
<div class="tw"><table class="kv"><tbody>
<tr><td>机器</td><td>4 × MI455X（gfx1250），单 tray；CPU 内存 16/16 通道，2 TB，NPS2</td></tr>
<tr><td>软件</td><td>ROCm 运行时 10.2.0a20261011、RCCL 2.32.3、PyTorch 2.14（镜像 <code>amdprimus/amdprimus:tas-20261201</code>，PyTorch 按 ROCm 10.3 编译）；<code>NCCL_MAX_NCHANNELS</code> 未设置</td></tr>
<tr><td>bench</td><td><code>overlap_bench_v3_1.py</code>，全部用默认值；<code>init_process_group("nccl")</code>，没传 <code>device_id</code>，用默认进程组</td></tr>
<tr><td>通信</td><td><code>all_gather_into_tensor</code> / <code>reduce_scatter_tensor</code>，每卡 shard {m["shard_mb"]} MiB bf16（all-gather 的输出、reduce-scatter 的输入都是 {m["shard_mb"] * m["world"]} MiB），每次连续 {m["inner"][0]} 个，放在单独的 stream 上</td></tr>
<tr><td>拷贝</td><td>pinned 主机内存和显存之间，{m["copy_mb"]} MiB，每次连续 {m["inner"][1]} 个，放在拷贝 stream 上</td></tr>
<tr><td>GEMM</td><td>bf16 {m["gemm_n"]}³，每次连续 {m["inner"][2]} 个，放在计算 stream 上</td></tr>
<tr><td>测量方式</td><td>每个场景按列出的顺序依次下发各组件（如 AG + H2D 是先下发 all-gather），各自用 event 计时；每个组件的速率 = 数据量（all-gather / reduce-scatter 按 NCCL busbw）或 FLOPs ÷ 自己的耗时；{m["iters"]} 次取中位数，看 rank 0。本报告把整个 bench 跑了 {N_RUNS} 次，取中位数，括号里是 {N_RUNS} 次的范围（相差 3 个百分点以上时才标）</td></tr>
<tr><td>第 5、6 节的修复数据</td><td>同样的 bench 和默认参数，加上第 6 节的开关（附录 B）。镜像 <code>tas-20261126</code>：HIP / RCCL 运行时和上面相同，默认配置的结果也相同。每组对比在一个 job 里交替运行，每种配置 3 次取中位数；百分比都相对<b>同一个 job 里默认配置</b>下该组件单独跑的速度。少数筛选数据只跑了 1 次，表里单独标出</td></tr>
<tr><td>5.3 节的常驻 GEMM 验证</td><td>镜像 <code>tas-20261201</code>（当前版本带 RCCL 2.32.6）；GEMM 为 bf16，N=K=8192，和 CE all-gather / all-to-all 256 MB 同时启动（先下发 GEMM），每种配置 200 次迭代 × 4 个 rank</td></tr>
</tbody></table></div>

<h2 id="result">3 默认配置的结果</h2>
<h3>3.1 同时跑时各组件保留的性能</h3>
{legend((("通信", "comm"), ("拷贝", "copy"), ("GEMM", "gemm")))}
{pct_chart()}
<h3>3.2 详细数据</h3>
{result_table()}
<p class="note">同时跑时偶尔比单独跑快一两个百分点（测量波动），按 100% 计。</p>
<h3>3.3 串行和重叠后的总时间</h3>
{serial_table()}
<p class="note">串行 = 各组件单独跑的时间相加；理想 = 其中最长的一个，即完全重叠时的总时间。bench 没有测总时间，“重叠后”取同时跑时最长那个组件的耗时；各组件是依次下发的，实际总时间只会更长，所以写成 ≥。</p>

<h2 id="cause">4 拷贝为什么受影响</h2>
<p>RCCL 的日志（<code>NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL</code>）显示，all-gather 走的是 CE-Scratch 实现；reduce-scatter 没有这行日志，走的是普通 kernel：</p>
<pre><code>{esc(chr(10).join(path))}</code></pre>
<ol>
<li><b>CE-Scratch 的 all-gather 用 SDMA 引擎搬数据。</b>数据量在 RCCL DDA 的暂存区（默认 256 MiB）以内时，默认进程组的 all-gather 走这条实现，数据由 SDMA 引擎 0–2 搬运。</li>
<li><b>H2D/D2H 也被分到 SDMA 引擎 0。</b>HIP 给 <code>hipMemcpyAsync</code>（PyTorch 的 <code>copy_</code>）选引擎时不看 RCCL 是否正在用，拷贝和 all-gather 落在同一个引擎上。</li>
<li><b>同一个引擎按下发顺序执行。</b>前面的命令没做完，后面的不会开始。bench 先下发 all-gather，拷贝就要等已下发的 all-gather 做完，all-gather 本身不受影响；如果拷贝先下发，就反过来。</li>
</ol>
<p>同样的配置做三组对比：</p>
{cause_table()}
<ul>
<li><b>关掉 DDA 后，all-gather 走 kernel，拷贝回到 100%。</b>这说明拷贝的损失来自引擎上的排队，不是带宽不够。</li>
<li><b>拷贝先下发时，all-gather 只剩 {span(cf_ag)}%。</b>all-gather 要等 24–26 ms 的拷贝做完。reduce-scatter 不用 SDMA，两种顺序都不受影响。</li>
<li><b><code>RCCL_DDA_ENABLE=0</code> 不是没有代价的方案。</b>
<ul>
<li>这个尺寸下 all-gather 单独跑反而更快：{ag_solo_nodda:.2f} ms 对 {ag_solo:.2f} ms。</li>
<li>但它改走 kernel 后要和 GEMM 抢计算单元：all-gather + GEMM 时，GEMM 从 {p("AG+GEMM", "GEMM"):.0f}% 降到 {p("AG+GEMM", "GEMM", NODDA):.0f}%，all-gather 从 {p("AG+GEMM", "AG"):.0f}% 降到 {p("AG+GEMM", "AG", NODDA):.0f}%。</li>
</ul>
所以它更适合用来确认原因。</li>
</ul>

<h2 id="gemm">5 通信为什么拖慢 GEMM</h2>
<p>GEMM 要用满所有 CU，通信只要在 CU 上跑 kernel，就会和它抢。数据完全由 SDMA 引擎搬时，剩下的只是显存带宽的竞争。下面按通信的实现方式分三种情况。</p>

<h3>5.1 默认 RCCL：通信 kernel 和 GEMM 分时用 CU</h3>
<p>下表是 rocprofv3 trace 里的 kernel。</p>
<div class="tw"><table class="res"><thead><tr><th>kernel</th><th>属于</th><th>workgroup 数</th><th>每个 workgroup</th></tr></thead><tbody>
<tr><td>hipBLASLt GEMM（{m["gemm_n"]}³）</td><td class="l">GEMM</td><td>576</td><td class="l">128 线程，266 KB LDS，512 VGPR</td></tr>
<tr><td><code>ncclDevKernel_Generic</code></td><td class="l">reduce-scatter</td><td>256</td><td class="l">256 线程，84 KB LDS</td></tr>
<tr><td><code>__amd_rocclr_copyBuffer</code>、<code>__amd_rocclr_copyBufferBatch</code></td><td class="l">CE-Scratch all-gather，每次各一个</td><td>256</td><td class="l">512 线程，不用 LDS</td></tr>
</tbody></table></div>
<ul>
<li><b>reduce-scatter</b>：GEMM 的 266 KB 加上 RCCL kernel 的 84 KB，超过一个 CU 的 320 KB LDS，两者不能放在同一个 CU 上。RCCL kernel 占着 256 个 CU 时，GEMM 只能等这些 CU 空出来，反过来也一样，结果接近串行。</li>
<li><b>all-gather（CE-Scratch）</b>：数据由 SDMA 搬，但每次还要用两个 256-workgroup 的 kernel，在用户缓冲区和 RCCL 暂存区之间拷贝。这两个 kernel 不用 LDS，能和 GEMM 挤在同一个 CU 上，所以损失比 reduce-scatter 小。</li>
</ul>
<p>RCCL 现有的开关解决不了：</p>
<ul>
<li>减少 reduce-scatter 的 channel 数能给 GEMM 让出一些 CU，但 reduce-scatter 本身慢了 {solo_ms(SCREEN["v11"], "RS") / solo_ms(BASE, "RS"):.1f}–{solo_ms(SCREEN["v12"], "RS") / solo_ms(BASE, "RS"):.1f} 倍。</li>
<li>关掉 DDA 后，all-gather 改走 RCCL kernel，GEMM 的损失反而更大。</li>
</ul>
{knob_table()}

<h3>5.2 走 SDMA（CE）也还有少量 CU 工作</h3>
<p>RCCL 的 CE 路径（通信器设 <code>cta_policy=ZERO</code>，缓冲区注册为对称 window）由 SDMA 引擎直接在各卡之间搬数据。但每次调用仍会在通信 stream 上跑几个小 kernel。下面是修复后的 reduce-scatter 每次调用的 trace：</p>
<div class="tw"><table class="res"><thead><tr><th>kernel</th><th>作用</th><th>workgroup 数</th><th>单独 µs</th><th>GEMM 旁边 µs</th></tr></thead><tbody>
<tr><td><code>__amd_rocclr_batchMemOp</code></td><td class="l">握手：等其他卡就绪（每次 4 个）</td><td>1（1 个线程）</td><td>5.8</td><td>68.4</td></tr>
<tr><td><code>__amd_rocclr_copyBufferBatch</code></td><td class="l">搬本卡自己那一块（源和目的不是同一块内存）</td><td>256</td><td>21.9</td><td>68.3</td></tr>
<tr><td>torch.sum 的 <code>reduce_kernel</code></td><td class="l">reduce-scatter 的本地求和</td><td>65536</td><td>57.7</td><td>77.6</td></tr>
</tbody></table></div>
<p>逐项去掉后，GEMM 的保留如下：</p>
{split_table()}
<ul>
<li><b>all-gather 原地做时</b>，本卡那一块已经在输出里，不需要拷贝 kernel，通信 stream 上没有 CU kernel，GEMM 保留 {keep(SPLIT, "a2a", "AG+GEMM", "GEMM"):.0f}%。剩下的几个百分点应该是 SDMA 和 GEMM 共用显存带宽。非原地时多一个 256-workgroup 的拷贝 kernel。</li>
<li><b>CE all-to-all 加求和的 reduce-scatter</b>：GEMM 保留 {split["a2a"]:.0f}%。只做 all-to-all 是 {split["nosum"]:.0f}%，只做求和是 {split["sum"]:.0f}%，两部分的损失差不多各占一半。</li>
</ul>

<h3>5.3 常驻 GEMM 碰上握手 kernel：两档耗时</h3>
<p>N=K=8192、M 在 1664–7680 时，hipBLASLt 选的 GEMM 只发 256 个 workgroup：每个 CU 一个，循环做多个 tile，每个 wave 用满 512 个 VGPR。如果 CE all-gather / all-to-all 的握手 kernel 在 GEMM 还在下发 workgroup 时落地，它会占掉一个 CU，GEMM 的最后一个 workgroup 放不下，只能等。结果是一部分迭代的 GEMM 慢到 1.6 倍左右（2026-12-01 的 RCCL + GEMM 重叠分析报告第 6 节）。</p>
<p>我们用 Primus-Turbo 的 Triton GEMM 验证了这个解释：同一个 kernel，只改 grid、每个 workgroup 的 wave 数、BLOCK_K 和 stage 数。</p>
{figure(PVT / "persistent_vs_tile.png", "常驻 vs 一个 tile 一个 workgroup", "图 5.1 每次迭代的 GEMM 耗时 ÷ 单独耗时，从小到大排序。突然跳高的那段就是变慢的迭代。")}
{pvt_table()}
<ul>
<li><b>寄存器占满是触发条件。</b>
<ul>
<li>常驻 Triton GEMM 的 VGPR 到 512 时出现两档：{span([x["share"] for x in p512])}% 的迭代慢到 {span([x["level"] for x in p512], ".2f")} 倍。</li>
<li>降到 488 或 2 × 248 时完全没有两档。</li>
<li>LDS 用 64 KB 还是 272 KB 都不影响。</li>
</ul>
握手 kernel 只要 8 个 VGPR，GEMM 每个 SIMD 只要留出一点寄存器，它就能挤进去，不必占一个空 CU。</li>
<li><b>常驻把损失放大。</b>
<ul>
<li>同样 512 VGPR，改成一个 tile 一个 workgroup 后，慢的那一档只多出约 {statistics.mean(tile_extra):.0f} µs（M=4096 时 {tile[4096]["level"]:.2f} 倍，M=6144 时 {tile[6144]["level"]:.2f} 倍）。</li>
<li>常驻时多出的是 GEMM 时间的 {span(p512_extra)}%。</li>
<li>hipBLASLt 在 M=5888 时用同一个 kernel，但发 736 个 workgroup，也没有两档，只是整体慢 {100 * (hip5888["med"] - 1):.0f}%。</li>
</ul></li>
<li><b>适用范围。</b>本 bench 的 GEMM（{m["gemm_n"]}³，576 个 workgroup，多轮下发）不会碰上这个问题。训练里的 GEMM 会不会，取决于形状（第 7 节）。</li>
</ul>

<h2 id="fix">6 修复方法和效果</h2>
<h3>6.1 三项修改</h3>
<div class="tw"><table class="kv"><tbody>
<tr><td>all-gather 原地 + CE 通信器</td><td>
<ul>
<li><b>怎么做</b>：all-gather 的输入用输出里本卡那一块（FSDP2 本来就是这样）。单独建一个通信器：<code>ProcessGroupNCCL.Options().config.cta_policy = 2</code>（<code>NCCL_CTA_POLICY_ZERO</code>）；输出缓冲区用 <code>ncclMemAlloc</code> 分配，再用 <code>ncclCommWindowRegister(..., NCCL_WIN_COLL_SYMMETRIC)</code> 注册。</li>
<li><b>效果</b>：all-gather 不再经过暂存区，也不再占 CU（5.1、5.2 节）；单独跑从 {ag_solo_def:.2f} ms 降到 {ag_solo_fix:.2f} ms。</li>
</ul></td></tr>
<tr><td>reduce-scatter 改成 CE all-to-all + 本地求和</td><td>
<ul>
<li><b>怎么做</b>：在同一个 CE 通信器上调 <code>all_to_all_single</code>，每卡收齐 {m["world"]} 份 {m["shard_mb"]} MiB，再在通信 stream 上 <code>sum</code>。</li>
<li><b>效果</b>：去掉了占满 CU 的 RCCL kernel（5.1 节）。</li>
<li><b>为什么不直接用 CE reduce-scatter</b>：RCCL 的 reduce-scatter 没有 CE 实现，在 CE 通信器上会落到 SYM kernel，单独慢 2–3 倍。</li>
</ul></td></tr>
<tr><td>H2D/D2H 放到单独的 SDMA 引擎</td><td>
<ul>
<li><b>怎么做</b>：用 <code>hsa_amd_memory_async_copy_on_engine</code> 把拷贝指定到引擎 3（CE 通信用引擎 0–2）。HIP 没有选引擎的接口或环境变量。</li>
<li><b>效果</b>：拷贝不再和通信在同一个引擎上排队（第 4 节）。</li>
<li><b>为什么必须和前两项一起用</b>：reduce-scatter 改走 SDMA 后，拷贝先发时它也会被堵，从 {span(cf_rs_def)}% 掉到 {span(cf_rs_both)}%；拷贝换到引擎 3 后回到 {span(cf_rs_fix)}%。</li>
</ul></td></tr>
</tbody></table></div>

<h3>6.2 修复后的性能</h3>
{figure(FIGS / "fix_gemm.png", "GEMM 损失最大的 5 个场景：默认 vs 修复后", "图 6.1 GEMM 损失最大的 5 个场景：默认（浅色）对比三项修改都用（深色）。每根条是该组件同时跑时的速度，占默认配置下它单独跑的比例；all-gather 超过 100% 是因为 CE 原地 all-gather 本身更快。")}
{figure(FIGS / "fix_all.png", "全部重叠场景：默认、只改通信、再把拷贝放到引擎 3", "图 6.2 全部重叠场景：默认、只改通信（拷贝仍走 HIP，落在引擎 0）、再把拷贝放到引擎 3。")}
<ul>
<li><b>GEMM</b>：所有场景 ≥ {min(gemm_fix):.0f}%。reduce-scatter 场景从 {span([dflt(c, "GEMM") for c in GEMM_HEAVY if "RS" in c])}% 升到 {span([fix(c, "GEMM") for c in GEMM_HEAVY if "RS" in c])}%，all-gather 场景从 {span([dflt(c, "GEMM") for c in GEMM_HEAVY if "AG" in c])}% 升到 {span([fix(c, "GEMM") for c in GEMM_HEAVY if "AG" in c])}%。</li>
<li><b>拷贝</b>：所有场景 {span(copy_fix)}%。</li>
<li><b>all-gather</b>：是默认单独速度的 {span(ag_fix)}%。拷贝先发时，它从 {span(cf_ag)}% 变成 {span(cf_ag_fix)}%。</li>
<li><b>reduce-scatter</b>：是默认单独速度的 {span(rs_fix)}%。和 GEMM 同时跑时比默认好（{dflt("RS+GEMM", "RS"):.0f}% → {fix("RS+GEMM", "RS"):.0f}%）；和拷贝同时跑时比默认差（{span([dflt(f"RS+{c}", "RS") for c in ("H2D", "D2H")])}% → {span([fix(f"RS+{c}", "RS") for c in ("H2D", "D2H")])}%），见 6.5 节。</li>
</ul>

<h3>6.3 每项修改单独的效果</h3>
<p>两项通信修改互不干扰：只改 all-gather 时，只有 all-gather 场景变好；只改 reduce-scatter 时，只有 reduce-scatter 场景变好。</p>
{step_table()}
<p class="note">这组数据是另一个 job（<code>gemm/confirm</code>）。默认配置下 reduce-scatter + GEMM 的 GEMM 保留在不同 job 之间在 49–61% 波动，所以默认列和 6.2 节略有不同。</p>

<h3>6.4 重叠后的总时间</h3>
{total_table()}
<p class="note">括号里是比串行省下的比例，负数表示比串行还慢。重叠后的时间取同时跑时最长那个组件的耗时（和 3.3 节一样，实际只会更长）。拷贝场景的总时间由 24–26 ms 的拷贝决定，所以修复的效果主要体现在各组件的速度上（图 6.2）。</p>

<h3>6.5 代价和落地前要做的事</h3>
<ul>
<li><b>CE 通信器的缓冲区</b>：
<ul>
<li>要用 <code>ncclMemAlloc</code> 分配并注册为 window；注册是集合操作，各卡要按同样的顺序注册同样大小的缓冲区。</li>
<li>RCCL 2.32 上注销 window 后释放内存会出错，测试里 window 一直不释放，重复使用。</li>
<li>FSDP2 要接入，需要让 all-gather 的输出缓冲区来自这个分配器。</li>
</ul></li>
<li><b>all-to-all 版的 reduce-scatter</b>：每卡要多一块 world × shard 的接收缓冲区（这里是 {m["world"]} × {m["shard_mb"]} MiB）；单独跑比 RCCL 的 reduce-scatter 慢 {100 * (rs_solo_fix / rs_solo_def - 1):.0f}%。</li>
<li><b>拷贝走 HSA 接口</b>：
<ul>
<li>拷贝不在任何 HIP stream 上，和前后的计算之间要另外同步，例如让 stream 等 HSA signal。</li>
<li>目前只在 bench 里验证了性能和正确性，还没做成 FSDP2 能直接用的接口。</li>
<li>拷贝真正和通信并行后，通信会慢一些（相对默认单独速度）：
<ul>
<li>reduce-scatter + H2D 从 {dflt("RS+H2D", "RS"):.0f}% 降到 {fix("RS+H2D", "RS"):.0f}%；</li>
<li>all-gather + H2D 从只改通信时的 {keep(HSA, "both", "AG+H2D", "AG"):.0f}% 降到 {fix("AG+H2D", "AG"):.0f}%。</li>
</ul></li>
</ul></li>
<li><b>常驻 GEMM（5.3 节）</b>：这三项修改都解决不了握手 kernel 的问题。可行的办法：
<ul>
<li>让通信比 GEMM 早约 63 µs 下发，握手先做完，GEMM 保留 92–98%（2026-12-01 报告）。</li>
<li>用寄存器不占满的 GEMM。Primus-Turbo 的 Triton GEMM 现在的 launch 参数（2 × 248 VGPR）没有两档，但通信的拷贝 kernel 要等 GEMM 跑完才能开始：通信从单独的 {w8_comm_solo:.0f} µs 变成 {w8_comm_ov:.0f} µs（M=4096）。</li>
</ul>
不要用 CU 掩码给通信留 CU：MI455X 上 CU 掩码 stream 偶尔晚 0.9–2.7 ms 才开始跑。</li>
</ul>

<h2 id="check">7 需要确认的信息</h2>
<ol>
<li><b>实际用的 bench 参数和结果</b>（<code>SHARD_MB</code>、<code>COPY_MB</code>、<code>INNER_*</code>、<code>NCCL_MAX_NCHANNELS</code> 和输出的 JSON），对照第 3 节和附录 A。</li>
<li><b>all-gather 的实现</b>：加 <code>NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL</code>，看是否有 <code>AllGather impl selected: algo CE-Scratch</code>。</li>
<li><b>同样的参数加 <code>RCCL_DDA_ENABLE=0</code> 再跑一次</b>：拷贝如果回到 96% 以上，就是第 4 节的原因。</li>
<li><b>ROCm / RCCL 版本，以及 CPU 内存通道的配置</b>：本报告的机器是 16/16 通道。如果通道没插满，主机内存带宽更低，拷贝和 GPU 的主机访问之间还会有额外的争用。</li>
<li><b>训练里和通信重叠的 GEMM 形状</b>：用来判断会不会碰上 5.3 节的问题。可以用 <code>rocprofv3 --kernel-trace</code> 看 GEMM 的 workgroup 数是否正好是 CU 数（256），以及每个 wave 的 VGPR 是否是 512。</li>
<li><b>FSDP 的 all-gather 是否原地</b>（输入是不是输出里本卡那一块），以及 offload 的拷贝和 all-gather 的下发顺序：分别对应 6.1 节的第一项和第三项。</li>
</ol>

<h2 id="sweep">附录 A 拷贝大小的影响</h2>
<p>只改 <code>COPY_MB</code> 和 <code>INNER_COPY</code>，其余都用默认值；表里是同时跑时拷贝保留的性能（每种配置跑 1 次，默认配置是 {N_RUNS} 次的中位数）。每种配置下拷贝都多等了 1.5–1.6 ms，接近 8 个 all-gather 的总时间（{ag_solo:.2f} ms），所以拷贝越短，损失的比例越大。</p>
{sweep_table()}

<h2 id="repro">附录 B 复现</h2>
<pre><code># 默认配置（第 3 节）
torchrun --nproc_per_node 4 overlap_bench_v3_1.py
# all-gather 的实现
KINDS=solo NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL torchrun --nproc_per_node 4 overlap_bench_v3_1.py 2>&amp;1 | grep "impl selected"
# 关掉 CE-Scratch（第 4 节）
RCCL_DDA_ENABLE=0 torchrun --nproc_per_node 4 overlap_bench_v3_1.py
# 拷贝大小（附录 A），例如
KINDS=solo,comm+copy COPY_MB=16 INNER_COPY=1 torchrun --nproc_per_node 4 overlap_bench_v3_1.py</code></pre>
<p class="note">“拷贝先下发”在 bench 的 <code>SCENARIOS</code> 里加 <code>("copy+comm", ["H2D", "AG"])</code> 这类组合即可，测量方式不变。</p>
<p>第 5、6 节的数据来自在 bench 上加的几个开关。改过的 bench 没有随报告附带，下面说明每个开关做了什么：</p>
<div class="tw"><table class="kv"><tbody>
<tr><td><code>COMM_MODE=ce</code></td><td>all-gather 放到 <code>cta_policy=ZERO</code> 的通信器上，输出缓冲区是 <code>ncclMemAlloc</code> 分配、注册为对称 window 的内存（做法同 <code>benchmark/ops/training/bench_rccl_gemm_overlap.py</code> 的 <code>Window</code>）</td></tr>
<tr><td><code>AG_INPLACE=1</code></td><td>all-gather 的输入取输出里本卡那一块</td></tr>
<tr><td><code>RS_MODE=a2a</code></td><td>reduce-scatter = CE 通信器上的 <code>all_to_all_single</code> + 通信 stream 上对收到的 {m["world"]} 份求和；<code>a2a_nosum</code> / <code>sum_only</code> 只做其中一半（5.2 节，不是有效的 reduce-scatter）</td></tr>
<tr><td><code>COPY_PATH=hsa COPY_ENGINE=3</code></td><td>H2D/D2H 用 <code>hsa_amd_memory_async_copy_on_engine</code> 放到 SDMA 引擎 3，每个拷贝等上一个的 signal；计时从主机下发到最后一个拷贝的 DMA 结束，在引擎上排队的时间也算在内</td></tr>
</tbody></table></div>
<p class="note">每次运行在计时前用一行 CHECK 校验两个通信的结果，走 HSA 时也校验一次 H2D 和 D2H。5.3 节的脚本是 <code>agent_docs/MI455X/rccl-gemm-overlap/scripts/persistent_vs_tile.py</code>，数据在 <code>rccl-gemm-overlap/data/persistent_vs_tile/</code>。报告由 <code>agent_docs/MI455X/a2a-h2d-overlap/scripts/make_fsdp_report.py</code> 从 <code>data/fsdp_matrix/</code> 生成，图由 <code>scripts/plot_fsdp_fix.py</code> 生成。</p>
</main>
</body>
</html>
"""


CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--soft:rgba(127,127,127,.08);--sdma:#1971c2;--cu:#2f9e44;--base:#e8590c}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d;--sdma:#58a6ff;--cu:#56d364;--base:#ff8a3d}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:0 auto;padding:36px 22px 72px}
h1{font-size:26px;font-weight:600;margin:0 0 6px;line-height:1.3}
h2{font-size:20px;font-weight:600;margin:44px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;font-weight:600;margin:28px 0 6px}
p{margin:8px 0}
.sub,.note{color:var(--muted);font-size:13px}
ul,ol{padding-left:22px;margin:8px 0}
li{margin:5px 0}
nav{font-size:14px;margin:14px 0 0;display:flex;flex-wrap:wrap;gap:6px 16px}
nav a{text-decoration:none;color:var(--sdma)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:6px 0 4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.comm{background:var(--base)}.sw.copy{background:var(--sdma)}.sw.gemm{background:var(--cu)}
.cw{overflow-x:auto;margin:2px 0 6px}
svg.chart{width:100%;min-width:640px;height:auto;display:block}
svg text{fill:var(--fg);font-size:12px}
svg .tick,svg .val{fill:var(--muted);font-size:11px}
svg .grid{stroke:var(--line);stroke-width:1}
svg .grid.zero{stroke:var(--muted)}
svg .grid.ref{stroke:var(--muted);stroke-dasharray:3 3}
svg .hit{fill:transparent}
svg g:hover .hit{fill:var(--soft)}
svg .bar.comm{fill:var(--base)}svg .bar.copy{fill:var(--sdma)}svg .bar.gemm{fill:var(--cu)}
.tw{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:top}
th{font-weight:600;color:var(--muted);vertical-align:bottom;text-align:center}
td small{color:var(--muted);font-size:11.5px}
td.na{color:var(--muted);text-align:center}
td.l{text-align:left}
table.res td:first-child{text-align:left}
table.res td[rowspan]{vertical-align:middle}
table.res tr.gh td{font-weight:600;text-align:left;background:var(--soft)}
table.res th.grp{border-bottom:2px solid var(--line);color:var(--fg)}
table.kv td{white-space:normal;text-align:left}
table.kv td:first-child{white-space:nowrap;color:var(--muted);width:1%}
b{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
pre{background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:10px 12px;overflow-x:auto}
pre code{font-size:12px}
figure{margin:12px 0 6px}
figure img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{color:var(--muted);font-size:13px;margin-top:4px}
table.kv td ul{margin:0;padding-left:18px}
"""


def main():
    out = DOC / "fsdp-overlap-MI455X.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
