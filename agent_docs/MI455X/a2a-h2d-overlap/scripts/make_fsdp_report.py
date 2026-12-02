#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_fsdp_report.py [DOC_DIR]: write DOC_DIR/fsdp-overlap-MI455X.html, the report on the FSDP interference
matrix (all-gather / reduce-scatter vs H2D / D2H copies vs a bf16 GEMM) at the bench's default configuration on
MI455X: what each component keeps when two or three run at once, back-to-back vs overlapped time, and why the
copies lose time next to the all-gather. Built from DOC_DIR/data/fsdp_matrix; the charts are inline SVG and the
page loads nothing."""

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


def med(d, key):
    return statistics.median(d[key])


def solo_ms(data, name):
    return med(data[name][name], "ms")


def path_lines(name):
    return [line.strip() for line in (DATA / "default" / name).open() if line.strip()]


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


###############################################################################
# Page
###############################################################################


def page():
    p = lambda combo, n, data=BASE: min(med(data[combo][n], "pct"), 100)
    rng = lambda combo, n, data=BASE: (min(data[combo][n]["pct"]), max(data[combo][n]["pct"]))
    copy_ag = [p(f"AG+{c}", c) for c in ("H2D", "D2H")]
    copy_rs = [p(f"RS+{c}", c) for c in ("H2D", "D2H")]
    rs_copy = [p(f"RS+{c}", "RS") for c in ("H2D", "D2H")]
    gemm_copy = [p(f"GEMM+{c}", n) for c in ("H2D", "D2H") for n in ("GEMM", c)]
    nodda_copy = [p(f"AG+{c}", c, NODDA) for c in ("H2D", "D2H")]
    cf_ag = [p(f"{c}+AG", "AG", CF) for c in ("H2D", "D2H")]
    wait = [med(BASE[f"AG+{c}"][c], "ms") - solo_ms(BASE, c) for c in ("H2D", "D2H")]
    rs_gemm_lo, rs_gemm_hi = rng("RS+GEMM", "GEMM")
    ag_solo, ag_solo_nodda = solo_ms(BASE, "AG"), solo_ms(NODDA, "AG")
    serial_ag_h2d = solo_ms(BASE, "AG") + solo_ms(BASE, "H2D")
    ov_ag_h2d = max(med(BASE["AG+H2D"][n], "ms") for n in ("AG", "H2D"))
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
    loss = [100 - v for v in copy_ag]
    m = META

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：FSDP 通信与 H2D/D2H、GEMM 重叠干扰测试</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>MI455X：FSDP 通信与 H2D/D2H、GEMM 重叠干扰测试</h1>
<p class="sub">4 × MI455X（gfx1250，单 tray）· CPU 内存 16/16 通道、2 TB · ROCm 10.3 · RCCL 2.32.3 · PyTorch 2.14 · <code>overlap_bench_v3_1.py</code> 默认配置 · {N_RUNS} 次运行取中位数 · {today}</p>
<nav><a href="#tldr">1 结论</a><a href="#setup">2 测试配置</a><a href="#result">3 测试结果</a><a href="#cause">4 拷贝为什么受影响</a><a href="#check">5 需要确认的信息</a><a href="#sweep">附录 A 拷贝大小的影响</a><a href="#repro">附录 B 复现</a></nav>

<h2 id="tldr">1 结论</h2>
<ul>
<li><b>GEMM 和拷贝互不影响</b>：两边都保留 ≥ {math.floor(min(gemm_copy))}%。</li>
<li><b>reduce-scatter 和拷贝基本互不影响</b>：reduce-scatter 保留 {span(rs_copy)}%，拷贝保留 {span(copy_rs)}%。</li>
<li><b>all-gather 和拷贝同时跑时，all-gather 不受影响，拷贝降到 {span(copy_ag)}%。</b>原因是 all-gather 走 RCCL 的 CE-Scratch 实现，用 SDMA 引擎搬数据，而 H2D/D2H 被分到同一个 SDMA 引擎上。bench 先下发 8 个 all-gather，拷贝要在引擎上排在它们后面，多等了 {span(wait, ".1f")} ms。
<ul>
<li>这个配置下拷贝本身要 24–26 ms，所以损失只有 {span(loss)}%。拷贝越小，损失越明显：{small[0]} MiB × {small[1]} 的拷贝只剩 {sweep_min:.0f}%（附录 A）。</li>
<li>串行时间是 {serial_ag_h2d:.1f} ms，重叠后仍要 ≥ {ov_ag_h2d:.1f} ms，all-gather 的 {ag_solo:.2f} ms 只藏住了一小部分。</li>
<li>同样配置加 <code>RCCL_DDA_ENABLE=0</code>，all-gather 改走 kernel，拷贝回到 {span(nodda_copy)}%。</li>
</ul></li>
<li><b>如果拷贝先下发，all-gather 只剩 {span(cf_ag)}%</b>，因为它要等拷贝全部做完。bench 没有测这个顺序；训练里如果 offload 的拷贝先于 all-gather 下发，就是这种情况。</li>
<li><b>最大的干扰来自通信和 GEMM 同时跑</b>：
<ul>
<li>reduce-scatter + GEMM：reduce-scatter 保留 {p("RS+GEMM", "RS"):.0f}%，GEMM 保留 {p("RS+GEMM", "GEMM"):.0f}%（{N_RUNS} 次在 {rs_gemm_lo:.0f}–{rs_gemm_hi:.0f}% 之间）。串行 {serial_rs_gemm:.2f} ms，重叠后 ≥ {ov_rs_gemm:.2f} ms，基本没有省下时间。</li>
<li>all-gather + GEMM：all-gather 保留 {p("AG+GEMM", "AG"):.0f}%，GEMM 保留 {p("AG+GEMM", "GEMM"):.0f}%。</li>
</ul>
原因是两边抢计算单元，和拷贝无关。</li>
</ul>

<h2 id="setup">2 测试配置</h2>
<div class="tw"><table class="kv"><tbody>
<tr><td>机器</td><td>4 × MI455X（gfx1250），单 tray；CPU 内存 16/16 通道，2 TB，NPS2</td></tr>
<tr><td>软件</td><td>ROCm 10.3、RCCL 2.32.3、PyTorch 2.14（镜像 <code>amdprimus/amdprimus:tas-20261201</code>）；<code>NCCL_MAX_NCHANNELS</code> 未设置</td></tr>
<tr><td>bench</td><td><code>overlap_bench_v3_1.py</code>，全部用默认值；<code>init_process_group("nccl")</code>，没传 <code>device_id</code>，用默认进程组</td></tr>
<tr><td>通信</td><td><code>all_gather_into_tensor</code> / <code>reduce_scatter_tensor</code>，每卡 shard {m["shard_mb"]} MiB bf16（all-gather 的输出、reduce-scatter 的输入都是 {m["shard_mb"] * m["world"]} MiB），每次连续 {m["inner"][0]} 个，放在单独的 stream 上</td></tr>
<tr><td>拷贝</td><td>pinned 主机内存和显存之间，{m["copy_mb"]} MiB，每次连续 {m["inner"][1]} 个，放在拷贝 stream 上</td></tr>
<tr><td>GEMM</td><td>bf16 {m["gemm_n"]}³，每次连续 {m["inner"][2]} 个，放在计算 stream 上</td></tr>
<tr><td>测量方式</td><td>每个场景按列出的顺序依次下发各组件（如 AG + H2D 是先下发 all-gather），各自用 event 计时；每个组件的速率 = 数据量（all-gather / reduce-scatter 按 NCCL busbw）或 FLOPs ÷ 自己的耗时；{m["iters"]} 次取中位数，看 rank 0。本报告把整个 bench 跑了 {N_RUNS} 次，取中位数，括号里是 {N_RUNS} 次的范围（相差 3 个百分点以上时才标）</td></tr>
</tbody></table></div>

<h2 id="result">3 测试结果</h2>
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

<h2 id="check">5 需要确认的信息</h2>
<ol>
<li><b>实际用的 bench 参数和结果</b>（<code>SHARD_MB</code>、<code>COPY_MB</code>、<code>INNER_*</code>、<code>NCCL_MAX_NCHANNELS</code> 和输出的 JSON），对照第 3 节和附录 A。</li>
<li><b>all-gather 的实现</b>：加 <code>NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL</code>，看是否有 <code>AllGather impl selected: algo CE-Scratch</code>。</li>
<li><b>同样的参数加 <code>RCCL_DDA_ENABLE=0</code> 再跑一次</b>：拷贝如果回到 96% 以上，就是第 4 节的原因。</li>
<li><b>ROCm / RCCL 版本，以及 CPU 内存通道的配置</b>：本报告的机器是 16/16 通道。如果通道没插满，主机内存带宽更低，拷贝和 GPU 的主机访问之间还会有额外的争用。</li>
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
<p class="note">“拷贝先下发”在 bench 的 <code>SCENARIOS</code> 里加 <code>("copy+comm", ["H2D", "AG"])</code> 这类组合即可，测量方式不变。报告由 <code>agent_docs/MI455X/a2a-h2d-overlap/scripts/make_fsdp_report.py</code> 从 <code>data/fsdp_matrix/</code> 生成。</p>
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
"""


def main():
    out = DOC / "fsdp-overlap-MI455X.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
