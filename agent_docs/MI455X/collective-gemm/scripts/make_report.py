#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_report.py [DOC_DIR]: write DOC_DIR/collective-gemm-MI455X.html, the self-contained progress report of
the fused all-gather + GEMM and GEMM + reduce-scatter kernels on MI455X
(``primus_turbo/flydsl/fused_collective_gemm/gfx1250``), from the bench / probe logs and the campaigns'
performance_trend.md under DOC_DIR/data. The charts are inline SVG; the page loads nothing."""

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
DATA = DOC / "data"
W = 760
esc = html.escape


###############################################################################
# Data
###############################################################################


def bench_rows(path):
    rows = []
    for line in (DATA / path).open(errors="replace"):
        if "JSON {" in line:
            rows.append(json.loads(line.split("JSON ", 1)[1].replace("NaN", "null")))
    return rows


def mean_runs(*runs):
    """Per-shape mean of several runs of the same bench (same shape order)."""
    out = []
    for rs in zip(*runs):
        r = dict(rs[0])
        for k, v in r.items():
            if isinstance(v, float):
                vals = [x[k] for x in rs if x.get(k) is not None]
                r[k] = statistics.fmean(vals) if vals else None
        out.append(r)
    return out


def geomean(vals):
    vals = [v for v in vals if v]
    return math.exp(statistics.fmean(math.log(v) for v in vals))


AG_SDMA = mean_runs(bench_rows("ag_sdma/bench1.log"), bench_rows("ag_sdma/bench2.log"))
AG_CU = mean_runs(bench_rows("ag_cu/bench1.log"), bench_rows("ag_cu/bench2.log"))
RS_SDMA = bench_rows("rs_sdma/bench.log")
RS_CU = bench_rows("rs_cu/bench_cu.log")
CHUNKS = {c: bench_rows(f"ag_sdma/c{c}.log") for c in (1, 2, 4, 8)}
HYBRID = {t: bench_rows(f"hybrid/{t}.log") for t in ("h2c2", "h4c1", "h4c2", "h8c1", "h8c2")}

MODELS = {"llama3-70b": "Llama3-70B", "llama3-8b": "Llama3-8B", "qwen2.5-32b": "Qwen2.5-32B"}


def shape_name(r):
    model, layer = r["layer"].split(" ")
    return f"{MODELS[model]} {layer} {r['seq'] // 1024}k"


def sp(r):
    return r["sum"] / r["fused"]


def serial_sp(r):
    return r["serial"] / r["fused"]


def exposed(r):
    return r["fused"] / r["fgemm"] - 1


def parse_trend(name):
    """Rows of a campaign's performance_trend.md: (round, status, metric). Repeated rows are dropped."""
    out, seen = [], set()
    for line in (DATA / "trend" / f"{name}.md").open():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not re.fullmatch(r"\d+r?", cells[0]) or cells[0] in seen:
            continue
        seen.add(cells[0])
        vals = [float(x) for x in re.findall(r"\d+\.\d+", cells[3])]
        out.append((cells[0], cells[1], statistics.fmean(vals)))
    return out


def parse_probe(path):
    """probe_ag_ts.py output: runs [{seg, parts, chunks, M, N, K, call, last, copies, cls}] in order, and the
    comm-only copy timelines [(M, K, chunks, [(data_us, flag_us)])] of rank 0, paired with the header's
    configs."""
    runs, comm, cfgs, pending = [], [], [], None
    for line in (DATA / "probes" / path).open():
        if line.startswith("==="):
            cfgs += [tuple(int(x) for x in c.split()) for c in re.findall(r"'(\d+ \d+ \d+[\d ]*)'", line)]
            continue
        m = re.search(r"copies parts (\w+) rank 0: (.*)", line)
        if m:
            ev = re.findall(r"(data|flags)@(\d+)", m.group(2))
            pairs = [(int(ev[i][1]), int(ev[i + 1][1])) for i in range(0, len(ev) - 1, 2)]
            if m.group(1) == "comm":
                M, N, K, ch = cfgs[len(comm)][:4]
                comm.append((M, K, ch, pairs))
            else:
                pending = pairs
            continue
        m = re.search(
            r"seg (\d) .*parts (\w+) chunks (\d+) M (\d+) N (\d+) K (\d+): call (\d+) us, last tile end (\d+)",
            line,
        )
        if m:
            seg, parts, ch, M, N, K, call, last = m.groups()
            runs.append(
                dict(
                    seg=int(seg),
                    parts=parts,
                    chunks=int(ch),
                    M=int(M),
                    N=int(N),
                    K=int(K),
                    call=int(call),
                    last=int(last),
                    copies=pending if parts == "all" else None,
                    cls={},
                )
            )
            pending = None
            continue
        m = re.search(
            r"RESULT\s+(own|c\d)\s*: n\s+(\d+) start med\s+(\d+) max\s+(\d+) \| wait med\s+(\d+) max\s+(\d+) \| body med\s+(\d+) \| end max\s+(\d+)",
            line,
        )
        if m and runs:
            k = m.group(1)
            n, s_med, s_max, w_med, w_max, body, end = (int(x) for x in m.groups()[1:])
            runs[-1]["cls"][k] = dict(
                n=n, s_med=s_med, s_max=s_max, w_med=w_med, w_max=w_max, body=body, end=end
            )
    return runs, comm


def parse_egress():
    """probes/egress.log: {M: {(mode, num_push): [TB/s]}}."""
    out = {}
    for line in (DATA / "probes" / "egress.log").open():
        m = re.search(r"M (\d+) K \d+ mode (\w+)\s+num_push\s+(\d+):\s+([\d.]+) us, egress ([\d.]+)", line)
        if m:
            out.setdefault(int(m.group(1)), {}).setdefault((m.group(2), int(m.group(3))), []).append(
                float(m.group(5))
            )
    return out


###############################################################################
# Formatting
###############################################################################


def x2(v):
    return "—" if v is None else f"{v:.2f}×"


def us(v):
    return "—" if v is None else f"{v:,.0f}"


def signed(v):
    return "—" if v is None else f"{round(v * 100) + 0:+d}%"


def clamp(v, lo, hi):
    return min(max(v, lo), hi)


def heat(v, scale=1.0):
    """Cell background: green above zero, red below, full at |v| >= scale."""
    if v is None or v != v:
        return ""
    a = min(abs(v) / scale, 1) * 0.55
    rgb = "47,158,68" if v >= 0 else "224,49,49"
    return f' style="background:rgba({rgb},{a:.2f})"'


def table(head, body, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def legend(series):
    items = "".join(f'<span><i class="sw {cls}"></i>{esc(name)}</span>' for _, name, cls in series)
    return f'<div class="legend">{items}</div>'


###############################################################################
# Charts
###############################################################################


def hbars(
    rows, series, *, lo, hi, ticks, fmt, label, axis, base=0.0, ref=None, label_w=190, bar=11, gap=3, pad=14
):
    """Horizontal grouped bars drawn from `base`. rows: [(label, {key: value}, tooltip)]; values past [lo, hi]
    are cut at the edge and labelled with their value. `ref` draws a dashed reference line."""
    n = len(series)
    row_h = n * bar + (n - 1) * gap + pad
    top, bottom = 6, 44
    H = top + len(rows) * row_h + bottom
    x0, x1 = label_w, W - 64
    sx = lambda v: x0 + (clamp(v, lo, hi) - lo) / (hi - lo) * (x1 - x0)
    zero = sx(base)
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for t in ticks:
        X = sx(t)
        cls = "grid zero" if t == base else "grid"
        out.append(f'<line class="{cls}" x1="{X:.1f}" x2="{X:.1f}" y1="{top}" y2="{H - bottom + 4}"/>')
        out.append(
            f'<text class="tick" x="{X:.1f}" y="{H - bottom + 18}" text-anchor="middle">{esc(fmt(t))}</text>'
        )
    if ref is not None:
        X = sx(ref)
        out.append(f'<line class="refl" x1="{X:.1f}" x2="{X:.1f}" y1="{top}" y2="{H - bottom + 4}"/>')
    out.append(
        f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 6}" text-anchor="middle">{esc(axis)}</text>'
    )
    for i, (name, vals, tip) in enumerate(rows):
        y = top + i * row_h + pad / 2
        out.append(f"<g><title>{esc(tip)}</title>")
        out.append(f'<rect class="hit" x="0" y="{y - pad / 2:.1f}" width="{W}" height="{row_h}"/>')
        out.append(
            f'<text x="{label_w - 10}" y="{y + (row_h - pad) / 2:.1f}" dy="0.35em" text-anchor="end">{esc(name)}</text>'
        )
        for j, (key, _, cls) in enumerate(series):
            v = vals.get(key)
            if v is None:
                continue
            by = y + j * (bar + gap)
            a, b = sorted((zero, sx(v)))
            out.append(
                f'<rect class="bar {cls}" x="{a:.1f}" y="{by:.1f}" width="{max(b - a, 1.5):.1f}" height="{bar}"/>'
            )
            txt = fmt(v) + (" ‹" if v < lo else " ›" if v > hi else "")
            if v >= base or a - 6 - 6.5 * len(txt) < x0:
                tx, anchor = (b + 4 if v >= base else zero + 4), "start"
            else:
                tx, anchor = a - 4, "end"
            out.append(
                f'<text class="val" x="{tx:.1f}" y="{by + bar / 2:.1f}" dy="0.35em" text-anchor="{anchor}">{esc(txt)}</text>'
            )
        out.append("</g>")
    out.append("</svg></div>")
    return "".join(out)


STATUS = {
    "BASELINE": ("基线", "st-base"),
    "REBASELINE": ("重新基线", "st-base"),
    "ACCEPTED": ("接受", "st-acc"),
    "ROLLED BACK": ("回滚", "st-rb"),
}


def round_panels(campaigns, *, lo=0.9, hi=1.8, base=1.0, cols=2, ph=210):
    """Small multiples: one panel per campaign, a bar per round from `base`, colored by status."""
    pw = W / cols
    H = -(-len(campaigns) // cols) * ph
    ticks = [1.0, 1.2, 1.4, 1.6, 1.8]
    out = [
        f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="各轮几何平均加速比">'
    ]
    for i, (title, rows) in enumerate(campaigns):
        ox, oy = (i % cols) * pw, (i // cols) * ph
        left, right, top, bottom = ox + 44, ox + pw - 14, oy + 30, oy + ph - 34
        sy = lambda v, top=top, bottom=bottom: bottom - (clamp(v, lo, hi) - lo) / (hi - lo) * (bottom - top)
        out.append(f'<text class="ptitle" x="{left}" y="{oy + 16}">{esc(title)}</text>')
        for t in ticks:
            Y = sy(t)
            out.append(
                f'<line class="{"grid zero" if t == base else "grid"}" x1="{left}" x2="{right}" y1="{Y:.1f}" y2="{Y:.1f}"/>'
            )
            out.append(
                f'<text class="tick" x="{left - 6}" y="{Y:.1f}" dy="0.35em" text-anchor="end">{t:.1f}×</text>'
            )
        bw = (right - left) / len(rows)
        for k, (rnd, status, v) in enumerate(rows):
            cx = left + bw * (k + 0.5)
            w = min(bw * 0.62, 30)
            y1, y2 = sorted((sy(base), sy(v)))
            name, cls = STATUS.get(status, (status, "st-rb"))
            out.append(f"<g><title>{esc(f'第 {rnd} 轮（{name}）：{v:.3f}×')}</title>")
            out.append(
                f'<rect class="hit" x="{left + bw * k:.1f}" y="{top}" width="{bw:.1f}" height="{bottom - top}"/>'
            )
            out.append(
                f'<rect class="bar {cls}" x="{cx - w / 2:.1f}" y="{y1:.1f}" width="{w:.1f}" height="{max(y2 - y1, 1.5):.1f}"/>'
            )
            ty = (y1 - 4) if v >= base else (y2 + 11)
            out.append(f'<text class="val" x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle">{v:.2f}</text>')
            out.append("</g>")
            out.append(
                f'<text class="tick" x="{cx:.1f}" y="{bottom + 15}" text-anchor="middle">R{esc(rnd)}</text>'
            )
    out.append("</svg></div>")
    return "".join(out)


def timeline(panels, xmax, step, label):
    """panels: [(title, [(lane, [(t0, t1, cls, text)])], end_us)]; one shared time axis at the bottom."""
    lane_h, gap, title_h, pad = 16, 5, 24, 8
    label_w = 150
    x0, x1 = label_w, W - 20
    sx = lambda t: x0 + clamp(t, 0, xmax) / xmax * (x1 - x0)
    body_h = sum(title_h + len(lanes) * (lane_h + gap) + pad for _, lanes, _ in panels)
    H = body_h + 40
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for t in range(0, xmax + 1, step):
        X = sx(t)
        out.append(f'<line class="grid" x1="{X:.1f}" x2="{X:.1f}" y1="0" y2="{body_h}"/>')
        out.append(f'<text class="tick" x="{X:.1f}" y="{body_h + 16}" text-anchor="middle">{t}</text>')
    out.append(
        f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 4}" text-anchor="middle">时间（µs，从 kernel 开始算）</text>'
    )
    y = 0
    for title, lanes, end in panels:
        out.append(f'<text class="ptitle" x="0" y="{y + 16}">{esc(title)}</text>')
        y += title_h
        y_top = y
        for name, segs in lanes:
            out.append(f'<rect class="lane" x="{x0}" y="{y}" width="{x1 - x0}" height="{lane_h}"/>')
            out.append(
                f'<text x="{label_w - 8}" y="{y + lane_h / 2:.1f}" dy="0.35em" text-anchor="end">{esc(name)}</text>'
            )
            for t0, t1, cls, txt in segs:
                a, b = sx(t0), sx(t1)
                out.append(f"<g><title>{esc(f'{name}：{t0:.0f}–{t1:.0f} µs')}</title>")
                out.append(
                    f'<rect class="tl {cls}" x="{a:.1f}" y="{y}" width="{max(b - a, 1.5):.1f}" height="{lane_h}"/>'
                )
                if txt and b - a > 7 * len(txt) + 6:
                    out.append(
                        f'<text class="tl-txt" x="{(a + b) / 2:.1f}" y="{y + lane_h / 2:.1f}" dy="0.35em" text-anchor="middle">{esc(txt)}</text>'
                    )
                out.append("</g>")
            y += lane_h + gap
        if end is not None:
            X = sx(end)
            out.append(
                f'<line class="tl-mark" x1="{X:.1f}" x2="{X:.1f}" y1="{y_top - 4}" y2="{y - gap + 2}"/>'
            )
            out.append(f'<text class="val" x="{X + 4:.1f}" y="{y_top - 8}">{end} µs</text>')
        y += pad
    out.append("</svg></div>")
    return "".join(out)


def probe_lanes(run, copies=None):
    """Timeline lanes of one probe run: the SDMA copies, then per tile class a wait segment (median start to
    median start + median wait) and a compute segment (to the latest end)."""
    lanes = []
    copies = run["copies"] if copies is None else copies
    if copies:
        segs, prev = [], 0
        for i, (d, f) in enumerate(copies):
            segs += [(prev, d, "copy", f"块 {i}"), (d, f, "flag", "")]
            prev = f
        lanes.append(("SDMA 拷贝", segs))
    for k, c in run["cls"].items():
        name = f"本地行 tile（{c['n']}）" if k == "own" else f"块 {k[1:]} 的 tile（{c['n']}）"
        cls = "own" if k == "own" else "peer"
        s, w = c["s_med"], c["w_med"]
        segs = [(s, s + w, "wait", "等待")] if w > 2 else []
        segs.append((s + (w if w > 2 else 0), c["end"], cls, "计算"))
        lanes.append((name, segs))
    return lanes


###############################################################################
# Sections
###############################################################################

AG_SERIES = (("sdma", "融合 SDMA 版", "sdma"), ("cu", "融合 CU 版", "cu"))


def shape_charts(sdma_rows, cu_rows, coll, exp_ticks=(0, 0.2, 0.4, 0.6, 0.8)):
    rows_sp, rows_exp = [], []
    for s, c in zip(sdma_rows, cu_rows):
        name = shape_name(s)
        rows_sp.append(
            (
                name,
                {"sdma": sp(s), "cu": sp(c)},
                f"{name}：SDMA 版 {sp(s):.2f}×（{s['fused']:.0f} µs），CU 版 {sp(c):.2f}×（{c['fused']:.0f} µs）；"
                f"hipBLASLt + RCCL {coll} 求和 {s['sum']:.0f} µs",
            )
        )
        rows_exp.append(
            (
                name,
                {"sdma": exposed(s), "cu": exposed(c)},
                f"{name}：SDMA 版 融合 {s['fused']:.0f} / 纯 GEMM {s['fgemm']:.0f} µs，"
                f"CU 版 融合 {c['fused']:.0f} / 纯 GEMM {c['fgemm']:.0f} µs",
            )
        )
    a = hbars(
        rows_sp,
        AG_SERIES,
        lo=0,
        hi=2.8,
        ticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5],
        fmt=lambda v: f"{v:.2f}×",
        label=f"加速比：融合 vs hipBLASLt + RCCL {coll}",
        axis="加速比 = 求和 ÷ 融合（越大越好，1.00× = 和不重叠一样）",
        ref=1.0,
    )
    b = hbars(
        rows_exp,
        AG_SERIES,
        lo=-0.1,
        hi=exp_ticks[-1],
        ticks=list(exp_ticks),
        fmt=signed,
        label="融合比自身纯 GEMM 多出的时间",
        axis="融合 ÷ 纯 GEMM launch − 1（越小越好，0 = 通信完全藏住）",
    )
    return a, b


def shape_table(sdma_rows, cu_rows, coll):
    head = [
        "shape",
        "N×K",
        "hipBLASLt",
        f"RCCL {coll}",
        "求和",
        "串行",
        "融合 SDMA",
        "纯 GEMM（SDMA）",
        "融合 CU",
        "纯 GEMM（CU）",
        "加速比 SDMA",
        "加速比 CU",
    ]
    body = []
    for s, c in zip(sdma_rows, cu_rows):
        gemm = f"{s['N']}×{s['K']}"
        comm = s.get("ag", s.get("rs"))
        body.append(
            f"<tr><td>{esc(shape_name(s))}</td><td>{gemm}</td><td>{us(s['gemm'])}</td><td>{us(comm)}</td><td>{us(s['sum'])}</td>"
            f"<td>{us(s['serial'])}</td><td>{us(s['fused'])}</td><td>{us(s['fgemm'])}</td><td>{us(c['fused'])}</td>"
            f"<td>{us(c['fgemm'])}</td><td{heat(sp(s) - 1)}>{x2(sp(s))}</td><td{heat(sp(c) - 1)}>{x2(sp(c))}</td></tr>"
        )
    gs, gc = geomean(sp(r) for r in sdma_rows), geomean(sp(r) for r in cu_rows)
    body.append(
        f'<tr class="tot"><td>几何平均</td><td colspan="9"></td><td>{x2(gs)}</td><td>{x2(gc)}</td></tr>'
    )
    return table(head, body)


ROUNDS = {
    "ag_gemm_sdma": {
        "1": (
            "每个 peer 一条 HIP stream 用 hipMemcpyAsync 推送，分 4 块，每块后拷一个标志；GEMM tile 按到达顺序消费。",
            "多 stream 时 ROCclr 会把所有拷贝压到同一个 SDMA 引擎（32 MB × 3：152 → 210–280 µs）。",
        ),
        "2": (
            "一条 stream 上用 hipMemcpyBatchAsync：每块一条广播到 3 个 peer 的 SDMA 命令，再加一条标志广播。",
            "源只读一次，引擎不再塌缩。",
        ),
        "2r": (
            "修正 bench：hipBLASLt 在聚合后的真实数据上计时（之前用了未初始化/全零的数据）。",
            "MI455X 上 GEMM 的时间受功耗影响，全零数据比 N(0, 0.02) 快最多 25%。之后各轮以此为基线。",
        ),
        "3": ("默认 issue_first=1、lds_cosched=auto（只改配置）。", ""),
        "4": (
            "默认分块数 4 → 2。",
            "每条 SDMA 命令有固定开销，2 块比 4 块 fcomm 少 38 µs；1 块和 8 块都更差。",
        ),
        "5": (
            "GROUP_M 分组限制在每个到达段内（本地行、每一块）。",
            "全局分组把下一块的 tile 混进当前组，它们占着 CU 空等；Llama3-70B qkv 16k 360 → 313 µs，和纯 GEMM 一样。",
        ),
        "6": (
            "只在 N ≤ 8192 时按段分组（seg_swizzle=-1）。",
            "大 N 时每块远早于它的 tile 到达，全局分组的 L2 复用更好（N ≥ 13824 上 +1.4..1.8%）。",
        ),
    },
    "ag_gemm_cu": {
        "1": (
            "GEMM launch 里放 32 个推送 workgroup，经 VGPR 写到 peer，每 (源 rank, m-block) 一个标志。",
            "VGPR 推送每个 workgroup 只有 8–13 GB/s。",
        ),
        "2": (
            "TDM 推送：每个 wave 先 TDM load 约 34 KB 到 LDS，再用 system-scope 的 TDM store 写到 peer。",
            "每个 workgroup 30–38 GB/s，加速比 1.02 → 1.57。",
        ),
        "3": (
            "广播推送：一次 TDM load，向每个 peer 各 store 一次。",
            "单个 CU 的远端出口上限约 35 GB/s，广播不省 CU；16k 上只剩 16 个推送单元。",
        ),
        "4": (
            "推送配置 split=4、num_push=48（第 2 轮的 kernel）。",
            "推送单元摊到约 48 个 workgroup 上最好，比 split=1、num_push=32 快 6%。",
        ),
    },
    "gemm_rs_sdma": {
        "1": (
            "2 个分块 GEMM launch 写本地 staging，每块用 SDMA 批量拷给 peer；本地 launch 在 epilogue 里加上收到的 partial。",
            "最后一块的拷贝（约 100 µs）在本地 launch 之前暴露；分块 launch 有尾巴。",
        ),
        "2": ("分块数 1 / 2 / 4 / 8 扫描（不改代码，保留 2）。", "块越多，launch 尾巴和 SDMA 命令延迟越多。"),
        "3": (
            "本地 tile 在主循环之后再等标志（之前在 tile 开始时等）。",
            "主循环和最后一块的拷贝重叠，短 K 的 shape −5..−11%。",
        ),
        "4": (
            "单 launch：peer tile 递增每块的计数器，拷贝 stream 用 hipStreamWaitValue64 等计数器，kernel 运行中就开始拷贝。",
            "整体 +0.5%，但 Llama3-70B o_proj 16k +7.9%：GROUP_M 分组跨块，第 0 块晚一个 wave 才凑齐。",
        ),
        "5": ("第 4 轮 + 每块的 peer tile 内部按 GROUP_M 分组。", "长 K 的 down −5..−6%。"),
        "6": (
            "本地 tile 也按块顺序发射（每块内部 GROUP_M）。",
            "等最后一块的本地 tile 不再挡住第二个 wave；Llama3-70B o_proj 16k −10%。",
        ),
        "7": (
            "加法 epilogue 先发 8 个分片的读，再做加法和写回（c_add_batch=8）。",
            "epilogue 19 → 9 µs（原来是 32 个 load 延迟串起来）；每个 shape −1..−6%。",
        ),
        "8": (
            "分块数随 shape 定：K ≥ 2048 时 max(2, M // 2048)，否则 2。",
            "拷贝/GEMM 时间比 ≈ 1/K：短 K 受拷贝限制，多分块只多出命令时间。",
        ),
    },
    "gemm_rs_cu": {
        "1": (
            "单 launch：peer tile 用 system-scope buffer store 把 bf16 结果直接写进 peer 的 bank，每 tile 一个标志；本地 tile 加 partial。",
            "",
        ),
        "2": (
            "TDM store epilogue：wave 0 用一次 system-scope tensor store 写出 LDS 里的 tile。",
            "+0.5%，在噪声内：开销跟总出口时间走，不跟单 CU 写速率走。",
        ),
        "3": ("本地 tile 主循环后再等标志（同 RS SDMA 第 3 轮）。", "−0.5%：单 launch 的 CU 版里没有收益。"),
        "4": ("加法 epilogue 批量读（同 RS SDMA 第 7 轮）。", "+0.2%。"),
        "5": (
            "旁路 stream 上的常驻 TDM 推送 kernel（peer tile 写本地 + ready 标志，推送 workgroup 转发给 peer）。",
            "−23%：和 GEMM 共存的推送 kernel 受在途字节限制，每个 workgroup 只有 4–5 GB/s；每 CU 一个推送 workgroup 会卡死。",
        ),
    },
}

CAMPAIGNS = (
    ("ag_gemm_sdma", "AG + GEMM · SDMA 版"),
    ("ag_gemm_cu", "AG + GEMM · CU 版"),
    ("gemm_rs_sdma", "GEMM + RS · SDMA 版"),
    ("gemm_rs_cu", "GEMM + RS · CU 版"),
)


def rounds_table(name):
    rows = parse_trend(name)
    body, prev = [], None
    for rnd, status, v in rows:
        label, cls = STATUS.get(status, (status, "st-rb"))
        desc, finding = ROUNDS[name].get(rnd, ("", ""))
        delta = "" if prev is None or status == "REBASELINE" else signed(v / prev - 1)
        body.append(
            f'<tr><td>R{esc(rnd)}</td><td><span class="tag {cls}">{label}</span></td><td>{esc(desc)}</td>'
            f"<td>{v:.3f}×</td><td>{delta}</td><td>{esc(finding)}</td></tr>"
        )
        if status in ("ACCEPTED", "BASELINE", "REBASELINE"):
            prev = v
    return table(["轮", "结果", "改动", "几何平均", "比上一个接受版", "发现"], body, "path rounds")


def chunk_table():
    base = CHUNKS[2]
    head = ["shape"] + [f"{c} 块" for c in CHUNKS]
    body = []
    for i, r in enumerate(base):
        cells = []
        for c, rows in CHUNKS.items():
            v = rows[i]["fused"]
            d = v / r["fused"] - 1
            cells.append(
                f"<td{heat(-d, 0.3) if c != 2 else ''}>{us(v)}{'' if c == 2 else f' ({signed(d)})'}</td>"
            )
        body.append(f"<tr><td>{esc(shape_name(r))}</td>{''.join(cells)}</tr>")
    g = "".join(f"<td>{geomean(sp(r) for r in rows):.3f}×</td>" for rows in CHUNKS.values())
    body.append(f'<tr class="tot"><td>几何平均加速比</td>{g}</tr>')
    return table(head, body)


def egress_table():
    eg = parse_egress()
    nps = (16, 32, 48, 64)
    head = (
        ["每 rank 推送", "只用 SDMA"]
        + [f"只用 CU（{n} WG）" for n in nps]
        + [f"SDMA + CU（{n} WG）" for n in nps]
    )
    body = []
    for M, d in sorted(eg.items()):
        mb = M * 8192 * 2 * 3 / 2**20
        cells = (
            [statistics.fmean(d[("sdma", 0)])]
            + [statistics.fmean(d[("cu", n)]) for n in nps]
            + [statistics.fmean(d[("both", n)]) for n in nps]
        )
        body.append(
            f"<tr><td>{M}×8192 bf16（共 {mb:.0f} MB 出口）</td>"
            + "".join(f"<td>{v:.2f}</td>" for v in cells)
            + "</tr>"
        )
    return table(head, body), eg


def copy_cost():
    """Comm-only SDMA copy timelines of the timing probes: per data batch (MB of egress, µs) and per flag batch
    µs; fit µs = a + MB / bw."""
    pts, flags, rows = [], [], []
    for f in ("ag_ts_8b_qkv.log", "ag_ts_70b_qkv.log", "ag_ts_70b_qkv_32k_c4.log"):
        for M, K, ch, pairs in parse_probe(f)[1]:
            mb = M * K * 2 * 3 / ch / 2**20
            prev, durs = 0, []
            for d, fl in pairs:
                pts.append((mb, d - prev))
                flags.append(fl - d)
                durs.append(f"{d - prev}")
                prev = fl
            rows.append((M, K, ch, mb, pairs, durs))
    n = len(pts)
    mx, my = statistics.fmean(p[0] for p in pts), statistics.fmean(p[1] for p in pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    icpt = my - slope * mx
    bw = 1 / slope * 2**20 / 1e6  # TB/s (MB per µs -> bytes)
    body = []
    seen = set()
    for M, K, ch, mb, pairs, durs in rows:
        key = (M, K, ch)
        if key in seen:
            continue
        seen.add(key)
        tl = " → ".join(f"数据 {d} / 标志 {fl}" for d, fl in pairs)
        body.append(
            f"<tr><td>{M}×{K}</td><td>{ch}</td><td>{mb:.0f}</td><td>{esc(tl)}</td><td>{' / '.join(durs)}</td></tr>"
        )
    t = table(["每 rank 的 A", "块数", "每块出口 MB", "完成时刻（µs）", "每块数据耗时（µs）"], body, "path")
    return t, icpt, bw, statistics.median(flags), n


def hybrid_table():
    base = AG_SDMA
    cfgs = list(HYBRID)
    head = ["shape", "R6（µs）"] + [f"head {t[1]}，{t[3]} 块" for t in cfgs]
    body = []
    for i, r in enumerate(base):
        cells = []
        best = min(cfgs, key=lambda t: HYBRID[t][i]["fused"])
        for t in cfgs:
            v = HYBRID[t][i]["fused"]
            d = v / r["fused"] - 1
            mark = " ★" if t == best and d < -0.02 else ""
            cells.append(f"<td{heat(-d, 0.15)}>{us(v)} ({signed(d)}){mark}</td>")
        body.append(f"<tr><td>{esc(shape_name(r))}</td><td>{us(r['fused'])}</td>{''.join(cells)}</tr>")
    g = "".join(f"<td>{geomean(sp(x) for x in HYBRID[t]):.3f}×</td>" for t in cfgs)
    body.append(
        f'<tr class="tot"><td>几何平均加速比</td><td>{geomean(sp(x) for x in base):.3f}×</td>{g}</tr>'
    )
    return table(head, body)


###############################################################################
# Page
###############################################################################


def page():
    g = {
        k: geomean(sp(r) for r in v)
        for k, v in (("ags", AG_SDMA), ("agc", AG_CU), ("rss", RS_SDMA), ("rsc", RS_CU))
    }
    gs = {
        k: geomean(serial_sp(r) for r in v)
        for k, v in (("ags", AG_SDMA), ("agc", AG_CU), ("rss", RS_SDMA), ("rsc", RS_CU))
    }
    mn = {k: min(v, key=sp) for k, v in (("ags", AG_SDMA), ("agc", AG_CU), ("rss", RS_SDMA), ("rsc", RS_CU))}

    def card(k, title, sub):
        return (
            f'<div class="card"><b>{esc(title)}</b><span class="big">{g[k]:.2f}×</span>'
            f"<span>几何平均（求和 ÷ 融合）；对串行 {gs[k]:.2f}×<br>最低 {sp(mn[k]):.2f}×（{esc(shape_name(mn[k]))}）<br>{esc(sub)}</span></div>"
        )

    cards = (
        '<div class="cards">'
        + card("ags", "AG + GEMM · SDMA 版", "第 6 轮")
        + card("agc", "AG + GEMM · CU 版", "第 4 轮")
        + card("rss", "GEMM + RS · SDMA 版", "第 8 轮")
        + card("rsc", "GEMM + RS · CU 版", "第 4 轮")
        + "</div>"
    )

    # FlyDSL GEMM vs hipBLASLt (the "fgemm" launch, no communication).
    fg = [(shape_name(r), r["fgemm"] / r["gemm"] - 1) for r in AG_SDMA]
    fg_big = [d for n, d in fg if "gate_up" in n]
    fg_qkv = [d for n, d in fg if "qkv" in n]
    gate_exp = [exposed(r) for r in AG_SDMA if "gate_up" in r["layer"]]
    q8 = [r for r in AG_SDMA if r["layer"] == "llama3-8b qkv"]

    ag_sp, ag_exp = shape_charts(AG_SDMA, AG_CU, "AllGather")
    rs_sp, rs_exp = shape_charts(RS_SDMA, RS_CU, "ReduceScatter", (0, 0.3, 0.6, 0.9, 1.2))
    rs_cu_extra = {shape_name(r): r["fused"] - r["fgemm"] for r in RS_CU}
    eg_tab, eg = egress_table()
    cc_tab, icpt, bw, flag_us, _ = copy_cost()

    runs_8b, _ = parse_probe("ag_ts_8b_qkv.log")
    pick = lambda runs, **kw: next(r for r in runs if all(r[k] == v for k, v in kw.items()))
    r8_c1 = pick(runs_8b, M=4096, chunks=1, parts="all")
    r8_c2 = pick(runs_8b, M=4096, chunks=2, parts="all")
    r8_g = pick(runs_8b, M=4096, chunks=2, parts="gemm")
    tl_8b = timeline(
        [
            ("Llama3-8B qkv 16k，1 块", probe_lanes(r8_c1), r8_c1["last"]),
            ("Llama3-8B qkv 16k，2 块（当前默认）", probe_lanes(r8_c2), r8_c2["last"]),
            ("同一 launch 只算 GEMM（不等待、不拷贝）", probe_lanes(r8_g), r8_g["last"]),
        ],
        200,
        25,
        "Llama3-8B qkv 16k 的 tile 与拷贝时间线",
    )

    runs_seg, _ = parse_probe("ag_ts_seg_swizzle.log")
    runs_70, _ = parse_probe("ag_ts_70b_qkv.log")
    s0 = pick(runs_seg, M=4096, seg=0, parts="all")
    s1 = pick(runs_seg, M=4096, seg=1, parts="all")
    copies_70 = pick(runs_70, M=4096, parts="all")["copies"]
    tl_seg = timeline(
        [
            ("全局 GROUP_M（第 4 轮及之前）", probe_lanes(s0, copies_70), s0["last"]),
            ("每个到达段内 GROUP_M（第 5 轮起）", probe_lanes(s1, copies_70), s1["last"]),
        ],
        375,
        25,
        "Llama3-70B qkv 16k 两种 tile 顺序的时间线",
    )

    runs_32k, _ = parse_probe("ag_ts_70b_qkv_32k_c4.log")
    c4a, c4g = pick(runs_32k, chunks=4, parts="all"), pick(runs_32k, chunks=4, parts="gemm")
    c2a = pick(runs_32k, chunks=2, parts="all")
    body4 = [c4a["cls"][k]["body"] for k in ("c0", "c1", "c2")]
    body4g = [c4g["cls"][k]["body"] for k in ("c0", "c1", "c2")]

    best_h = max(HYBRID, key=lambda t: geomean(sp(x) for x in HYBRID[t]))
    ts = datetime.date.today().isoformat()

    css = CSS
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：融合 AllGather + GEMM / GEMM + ReduceScatter 进展</title>
<style>{css}</style>
</head>
<body>
<main>
<h1>MI455X：融合 AllGather + GEMM / GEMM + ReduceScatter 进展</h1>
<p class="sub">4 × MI455X（gfx1250，256 CU），TP = 4、sequence parallel，bf16。代码在 <code>primus_turbo/flydsl/fused_collective_gemm/gfx1250</code>（分支 <code>feat/fused-collective-gemm-gfx1250</code>），对照是 hipBLASLt GEMM + RCCL 默认算法。数据在 <code>agent_docs/MI455X/collective-gemm/data</code>，报告由 <code>scripts/make_report.py</code> 生成于 {
        ts
    }。</p>
<nav><a href="#tldr">结论</a><a href="#defs">指标与 shape</a><a href="#design">四个算子</a><a href="#ag">AG + GEMM 结果</a><a href="#rs">GEMM + RS 结果</a><a href="#rounds">优化历程</a><a href="#find">关键发现</a><a href="#hybrid">当前进展：混合推送</a><a href="#mori">mori</a><a href="#next">下一步</a><a href="#repro">复现</a></nav>

<h2 id="tldr">结论</h2>
{cards}
<ul>
<li><b>四个融合算子在全部 10 个 shape 上都比 hipBLASLt + RCCL 默认实现快。</b>AG + GEMM 几何平均 {
        g["ags"]:.2f}×（SDMA）/ {g["agc"]:.2f}×（CU），GEMM + RS {g["rss"]:.2f}×（SDMA）/ {
        g["rsc"]:.2f}×（CU）。和真正的串行执行（同一 stream 先通信后 GEMM）比也是 {gs["ags"]:.2f}× / {
        gs["agc"]:.2f}× / {gs["rss"]:.2f}× / {gs["rsc"]:.2f}×。</li>
<li><b>AG + GEMM 在 GEMM 长的 shape 上通信基本藏住了。</b>6 个 gate_up shape 上，融合只比同一个 kernel 的纯 GEMM 多 {
        min(gate_exp) * 100:.0f}–{
        max(gate_exp)
        * 100:.0f}%。有一部分收益来自 FlyDSL GEMM 本身：gate_up（N ≥ 7168）上纯 GEMM 比 hipBLASLt 快 {
        -max(fg_big) * 100:.0f}–{-min(fg_big) * 100:.0f}%；qkv（N ≤ 2560）上互有快慢（{
        signed(min(fg_qkv))
    } 到 {signed(max(fg_qkv))}）。</li>
<li><b>剩下的差距在拷贝受限的 shape 上。</b>Llama3-8B qkv 的 K 小、GEMM 短（16k 纯 GEMM {
        q8[0]["fgemm"]:.0f} µs），融合要 {
        q8[0][
            "fused"
        ]:.0f} µs：第一块数据 50–86 µs 后才到，最后一块到了还要再算一轮 tile。时间 ≈ 最后一块到达 + 一个 tile（K = 4096 时约 46–55 µs）。</li>
<li><b>出口带宽是硬上限。</b>每块 GPU 发往 3 个 peer 的总带宽约 1.45 TB/s，只用 SDMA、只用 CU、两者同时用都差不多，所以把推送拆给 SDMA 和 CU 不会更快。</li>
<li><b>SDMA 每条命令有固定开销，块不能分太细。</b>拟合下来每块数据 ≈ {icpt:.0f} µs + 字节 ÷ {
        bw:.2f} TB/s，每条标志命令还要约 {flag_us:.0f} µs。AG 分 2 块最好（1 块 {
        geomean(sp(r) for r in CHUNKS[1]):.3f}×、2 块 {geomean(sp(r) for r in CHUNKS[2]):.3f}×、4 块 {
        geomean(sp(r) for r in CHUNKS[4]):.3f}×、8 块 {geomean(sp(r) for r in CHUNKS[8]):.3f}×）。</li>
<li><b>tile 的发射顺序要和数据到达顺序对齐。</b>AG 把 GROUP_M 分组限制在每个到达段内（Llama3-70B qkv 16k 360 → 313 µs）；RS 让本地 tile 也按块顺序发射（Llama3-70B o_proj 16k −10%）。等数据的 tile 会占着 CU 空转，挡住已经能算的 tile。</li>
<li><b>RS 的 CU 版收益有限（{
        g[
            "rsc"
        ]:.2f}×）。</b>同一个 wave 的 tile 同时算完，同时把结果挤过共享的出口，每个 tile 写完才释放 CU。把推送拆到一个常驻 kernel 反而 −23%。</li>
<li><b>正在做：AG 的“CU 推头部 + SDMA 推其余”混合版。</b>正确性测试已过。它让 Llama3-8B qkv 快 8–10%、Llama3-70B gate_up 32k 快 3–4%，但 Llama3-70B qkv 慢 3–19%。还没有一个配置整体超过第 6 轮（最好 {
        geomean(sp(x) for x in HYBRID[best_h]):.3f}× vs {
        g["ags"]:.3f}×），所以没接受，见<a href="#hybrid">当前进展</a>。</li>
<li><b>mori 在 MI455X 上帮不上忙。</b>它的 GEMM 融合算子在 gfx1250 上编译不过；单独的 AllgatherSdma 能跑，但不比 RCCL 的 SDMA 模式快。它让 GPU 线程直接往 SDMA 队列写命令，能绕开 HIP 的每命令开销，这个思路值得借鉴。</li>
</ul>

<h2 id="defs">指标与 shape</h2>
<div class="cards">
<div class="card"><b>加速比（主指标）</b><code>求和 ÷ 融合</code><br><span>求和 = hipBLASLt GEMM 单独 + RCCL 默认通信单独，同一次运行里测。1.00× = 和不重叠一样。</span></div>
<div class="card"><b>串行</b><code>先 RCCL 再 GEMM（RS 反过来）</code><br><span>同一 stream 上真正串行执行，通常 ≈ 求和。</span></div>
<div class="card"><b>纯 GEMM（fgemm）</b><code>同一个融合 launch，不等待、不推送</code><br><span>融合 − 纯 GEMM = 暴露出来的通信和干扰。</span></div>
<div class="card"><b>纯通信（fcomm）</b><code>只做推送 / 拷贝</code><br><span>SDMA 版的拷贝耗时；CU 版是推送 workgroup 单独跑。</span></div>
</div>
<p class="note">每次测量：barrier 后先在 GPU 上 sleep，让 host 发射时间不计入；取多次迭代的中位数、4 个 rank 的最大值。输入用 N(0, 0.02) 随机数：MI455X 的 GEMM 时间受功耗影响，全零数据最多快 25%。每轮优化都和同一会话里的对照版本一起跑，下面的表来自各算子最新一轮（AG SDMA 取两次运行的平均），不同算子不是同一会话，求和列略有差异。</p>
<p>AG + GEMM：<code>out = all_gather(a) @ w.T</code>，每个 rank 的 <code>a</code> 是 [seq/4, K]，<code>w</code> 是本 rank 的 [N, K]（列并行的 qkv / gate_up）。GEMM 是 seq × N × K。GEMM + RS：<code>out = reduce_scatter(a @ w.T)</code>，<code>a</code> 是 [seq, K]（本 rank 的 K 切片），输出每个 rank seq/4 行（行并行的 o_proj / down）。shape 取 Llama3-70B、Llama3-8B、Qwen2.5-32B，seq 16k / 32k。</p>

<h2 id="design">四个算子</h2>
<p>四个算子都是一个 FlyDSL kernel launch：每个 workgroup 算一个 256 × 256 的 tile（272 KB LDS，每 CU 一个），通信和 GEMM 用 system-scope 的标志同步。</p>
{
        table(
            ["算子", "通信怎么走", "GEMM 怎么配合", "默认参数"],
            [
                "<tr><td><code>ag_gemm_sdma</code></td><td>拷贝 stream 上用 <code>hipMemcpyBatchAsync</code> 把本 rank 的 A 广播到 3 个 peer，每块一条数据命令 + 一条标志命令。</td><td>先算本地行的 tile（数据已在），再按块算 peer 行的 tile；每个 tile 自旋等它所在块的标志。GROUP_M 分组限制在每个到达段内（N ≤ 8192）。</td><td>chunks = 2，GROUP_M = 16</td></tr>",
                "<tr><td><code>ag_gemm_cu</code></td><td>同一个 launch 前面放 48 个推送 workgroup：每个 wave TDM load 一段到 LDS，再 system-scope TDM store 到 peer，每 (源, m-block, 段) 一个标志。</td><td>其余 workgroup 算 tile，先本地行，再按到达顺序；每个 tile 等它的 m-block 的标志。</td><td>num_push = 48，split = 4</td></tr>",
                "<tr><td><code>gemm_rs_sdma</code></td><td>peer tile 写本地 staging 并递增每块计数器；拷贝 stream 用 <code>hipStreamWaitValue64</code> 等计数器，kernel 还在跑就开始 SDMA 拷贝给 peer。</td><td>先按块算 peer tile，再按块算本地 tile；本地 tile 主循环后等标志，epilogue 一次读 8 个分片加上 3 个 partial。</td><td>chunks = max(2, M // 2048)（K ≥ 2048），否则 2</td></tr>",
                "<tr><td><code>gemm_rs_cu</code></td><td>peer tile 在 epilogue 里用 system-scope buffer store 直接写进 peer 的 bank，每 tile 一个标志。</td><td>本地 tile 等 3 个 peer 的标志后加上 partial。</td><td>—</td></tr>",
            ],
            "path",
        )
    }

<h2 id="ag">AG + GEMM 结果</h2>
<h3>加速比</h3>
{legend(AG_SERIES)}
{ag_sp}
<h3>融合比自身纯 GEMM 多出的时间</h3>
<p class="note">这是还没藏住的通信和互相干扰。gate_up 已经接近 0；qkv（N 小、GEMM 短）受拷贝限制。</p>
{legend(AG_SERIES)}
{ag_exp}
<h3>明细（µs）</h3>
{shape_table(AG_SDMA, AG_CU, "AllGather")}
<p class="note">SDMA 版：第 6 轮两次运行的平均；CU 版：第 4 轮两次运行的平均。前 6 列来自 SDMA 版的会话。</p>

<h2 id="rs">GEMM + RS 结果</h2>
<h3>加速比</h3>
{legend(AG_SERIES)}
{rs_sp}
<h3>融合比自身纯 GEMM 多出的时间</h3>
<p class="note">短 K 的 o_proj（Llama3-8B K = 1024）受拷贝限制。CU 版多出的时间跟要发出的字节数走：同一模型的 o_proj 和 down 输出一样大，多出的时间也几乎一样（Llama3-70B 16k：o_proj {
        rs_cu_extra["Llama3-70B o_proj 16k"]:.0f} µs，down {
        rs_cu_extra["Llama3-70B down 16k"]:.0f} µs），所以 K 小、GEMM 短的 o_proj 占比更高。</p>
{legend(AG_SERIES)}
{rs_exp}
<h3>明细（µs）</h3>
{shape_table(RS_SDMA, RS_CU, "ReduceScatter")}
<p class="note">SDMA 版：第 8 轮；CU 版：第 4 轮。</p>

<h2 id="rounds">优化历程</h2>
<p>四个算子各有一个优化 campaign，每轮只改一个变量，跑全部 10 个 shape，和同一会话里的对照比，任何 shape 退步 ≥ 5% 就回滚。</p>
<div class="legend"><span><i class="sw st-base"></i>基线</span><span><i class="sw st-acc"></i>接受</span><span><i class="sw st-rb"></i>回滚</span></div>
{round_panels([(title, parse_trend(name)) for name, title in CAMPAIGNS])}
{"".join(f"<h3>{esc(title)}</h3>{rounds_table(name)}" for name, title in CAMPAIGNS)}
<p class="note">“比上一个接受版”是相对上一个接受（或基线）轮的几何平均变化；跨会话的数字有 ±1% 左右的漂移，接受与否以同会话对照为准。</p>

<h2 id="find">关键发现</h2>

<h3>1. 每块 GPU 的出口约 1.45 TB/s，怎么推都一样</h3>
<p>每个 rank 把一块 [M, 8192] bf16 推给 3 个 peer，分别只用 SDMA 广播、只用 CU（TDM 推送）、两者同时推两份不同的数据。两者同时时的总出口并没有叠加：</p>
{eg_tab}
<p class="note">单位 TB/s（每 rank 向 3 个 peer 的总出口）。“SDMA + CU”推的是两倍的字节。单个 CU 推送 27–34 GB/s，所以 CU 版推送占用的 CU 时间由字节数决定，和用多少个推送 workgroup 无关。</p>

<h3>2. SDMA 每条命令的固定开销</h3>
<p>只跑拷贝时，在拷贝 stream 上每条命令后记一个 event。每块数据的耗时基本是“固定开销 + 字节 ÷ 带宽”，拟合出固定约 {
        icpt:.0f} µs、带宽约 {bw:.2f} TB/s；每条标志命令（8 字节广播）中位数约 {
        flag_us:.0f} µs。块分得越细，固定开销占比越大。</p>
{cc_tab}

<h3>3. 拷贝受限的 shape：等第一块，再追最后一块</h3>
<p>Llama3-8B qkv 16k：本地行只有 96 个 tile，剩下 288 个 tile 都等 peer 的数据。1 块时这些 tile 等待时间的中位数是 {
        r8_c1["cls"]["c0"]["w_med"]
    } µs；2 块时第一块 {r8_c2["copies"][0][1]} µs 到，第二块 {
        r8_c2["copies"][1][1]
    } µs 到。同一个 launch 只算 GEMM 只要 {r8_g["last"]} µs。</p>
<div class="legend"><span><i class="sw copy"></i>SDMA 数据</span><span><i class="sw flag"></i>SDMA 标志</span><span><i class="sw own"></i>本地行 tile 计算</span><span><i class="sw peer"></i>peer 行 tile 计算</span><span><i class="sw wait"></i>tile 等数据（中位数）</span><span><i class="dash"></i>最后一个 tile 结束</span></div>
{tl_8b}
<p class="note">每条 tile 色条：从开始时刻的中位数，到等待结束（中位数），再到这一类里最晚的结束。拷贝时刻来自拷贝 stream 上的 event，和 tile 时钟的起点相差几 µs。</p>

<h3>4. tile 发射顺序要跟着数据到达顺序</h3>
<p>GROUP_M = 16 的分组按全部 m-block 排时，16k shape 每块 24 个 m-block，不是 16 的倍数，下一块的 tile 会混进当前组。这些 tile 先拿到 CU 后自旋等数据，已经能算的 tile 只能排队。把分组限制在每个到达段内后，Llama3-70B qkv 16k 从 {
        s0["last"]
    } µs 降到 {s1["last"]} µs，和纯 GEMM 一样。</p>
{tl_seg}
<p class="note">SDMA 一栏取自同一个 shape 的另一次计时运行（两种顺序的拷贝时间相同）。N ≥ 13824 时每块远早于它的 tile 到达，全局分组的 L2 复用更好，所以只在 N ≤ 8192 时按段分组（第 6 轮）。判断标准是一段 GEMM 和一块拷贝的时间比，4 rank 时约 0.11 × N/256，小于约 3 时按段分组划算。</p>

<h3>5. 分块数：2 块最好</h3>
{chunk_table()}
<p>更多块能让第一块早到，但两个代价压过了收益：每块多 1 条数据命令和 1 条标志命令的固定开销；拷贝铺满整个 GEMM 期间，和 GEMM 抢内存带宽。Llama3-70B qkv 32k 用 4 块时没有 tile 在等数据，但 tile 的计算时间是 {
        min(body4)
    }–{max(body4)} µs，只算 GEMM 时是 {min(body4g)}–{max(body4g)} µs，总时间 {c4a["last"]} vs 2 块 {
        c2a["last"]
    } µs。自旋时 s_sleep 1 / 8 / 64 没有区别。</p>

<h3>6. GEMM + RS 的几个要点</h3>
<ul>
<li><b>运行中的 kernel 可以触发 SDMA 拷贝。</b>拷贝 stream 先排 <code>hipStreamWaitValue64</code>，kernel 写完一块后递增计数器，命令处理器约 1 µs 后放行拷贝，不需要空闲 CU。这样把分块 launch 合成一个，去掉了 launch 尾巴。</li>
<li><b>本地 tile 主循环后再等标志</b>（+4.4%）。主循环和最后一块的拷贝重叠。</li>
<li><b>加法 epilogue 批量发读</b>（+3.9%）。原来每 16 B 一次读-加-写，buffer store 挡住了下一次读的提前，32 次读延迟串在一起；先发 8 次读再加和写，epilogue 从 19 µs 降到 9 µs。</li>
<li><b>RS 的 SDMA 拷贝（每个 peer 不同的源）出口最多约 1.19 TB/s</b>，每批数据约 12 µs 固定开销、每批标志约 10 µs；用 hipStreamWriteValue64 写标志、把标志并进下一批、单独的标志 stream 都更慢。</li>
<li><b>和 GEMM 共存的 kernel</b>：在 GEMM 之后发射的第二个 stream 的 kernel，要等 GEMM 整个 grid 都派发完才能上 CU；先发射的小 workgroup（≤ 48 KB LDS）可以和 GEMM 共存，但推送速率受在途字节限制，每个 workgroup 只有 4–5 GB/s。</li>
</ul>

<h3>7. 测量上的坑</h3>
<ul>
<li>GEMM 时间受功耗影响，必须用真实分布的数据。全零数据下 Llama3-70B gate_up 32k 的 hipBLASLt 是 2617 µs，N(0, 0.02) 数据下是 3281 µs。检查办法：串行应 ≈ 求和。</li>
<li>每个 peer 一条 stream 发 SDMA，在不同步的连续调用后，ROCclr 会把所有 stream 压到同一个引擎上。只有每次调用都同步的 benchmark 看不到这个问题，训练里会碰到。改用一条 stream 的 <code>hipMemcpyBatchAsync</code> 广播后稳定。</li>
<li>FlyDSL 的磁盘缓存只按 launcher 自己的源码和同目录直接引用的全局变量做 key。改 kernel 里调用的 helper 或其他目录的文件不会让缓存失效，会悄悄跑旧的二进制。每次运行用按全部源码哈希的缓存目录。</li>
</ul>

<h2 id="hybrid">当前进展：AG 的混合推送（CU 推头部，SDMA 推其余）</h2>
<p>动机：SDMA 第一块要 50–86 µs 才到，这段时间里等数据的 tile 占着 CU 空转。混合版在 <code>ag_gemm_sdma</code> 的 launch 前面放 <code>num_push</code> = 48 个推送 workgroup，用 TDM 推每个 rank 的前 <code>head</code> 个 m-block（不用等 SDMA 命令的启动开销）；SDMA 推剩下的 m-block，分 <code>chunks</code> 块。tile 顺序：本地行 → 头部段（按 m-block，peer 交错）→ SDMA 各块。头部用单独的标志区，每 (源, m-block, 段) 一个标志。</p>
<p>状态：已实现，默认 <code>head = 0</code>（行为和第 6 轮一样）；正确性测试全部通过（含 head = 1/2/4、chunks = 1/2/3、split = 2/4/8、num_push = 5/7/48、毒化输出和背靠背调用）。下表是性能扫描，和第 6 轮的运行比（不是同一会话，±1% 以内看作噪声）：</p>
{hybrid_table()}
<p class="note">head = 每个 rank 由 CU 推的 m-block 数（每个 256 行）。★ = 该 shape 最快且比第 6 轮快 2% 以上。</p>
<ul>
<li><b>有收益的：</b>拷贝受限的 Llama3-8B qkv（16k −8..−10%，32k −9%），以及 Llama3-70B gate_up 32k（−3..−4%）。Llama3-70B gate_up 32k 混合版要 2964–2979 µs，比 CU 版（3031）还快，也比同会话的纯 GEMM launch（约 3005 µs）快，原因还没查清。</li>
<li><b>变慢的：</b>Llama3-70B qkv（+3..+19%）和 Llama3-8B gate_up（+2..+9%）。这些 shape 上 SDMA 本来就来得及，48 个推送 workgroup 只是从第一个 wave 里拿走了 CU；head 大时 SDMA 的块变小，命令开销占比也变大。</li>
<li><b>结论：</b>没有一个配置整体超过第 6 轮，所以不接受为默认。下一步按 shape 选 head / chunks（拷贝受限、K 小时开），再和第 6 轮做同会话对照，按迭代规则验证。</li>
</ul>

<h2 id="mori">mori</h2>
<ul>
<li><b>融合算子：</b>mori 的 GEMM + 通信融合算子由 GEMM kernel 按 tile 从设备端发 SDMA。它依赖的 FlyDSL bf16 GEMM 在 gfx1250 上编译不过，按约定没有为它做移植。</li>
<li><b>AllgatherSdma：</b>在 MI455X 上能跑，结果和 RCCL 逐位一致，但不更快：64 MB 冒烟测试 117 µs（含 host 同步），RCCL 的 SDMA 模式 83 µs；之前的重叠报告里 256 MB 为 183 µs，RCCL SDMA 模式 175 µs、默认 252 µs。它需要一个常驻 workgroup，碰到占满 CU 的 GEMM 一样排不上。</li>
<li><b>值得借鉴的：</b>GPU 线程直接往 SDMA 队列写命令，绕开 HIP 每条命令约 10–20 µs 的开销。我们的 SDMA 版现在主要卡在这里，这条路可以让块分得更细，但要么引入 mori 依赖，要么自己实现 SDMA 用户队列。</li>
</ul>

<h2 id="next">下一步</h2>
<ul>
<li>混合推送：按 shape 定 head / chunks 的规则，做同会话对照轮；有收益才接受。</li>
<li>AG SDMA 的拷贝受限 shape：减少每块的命令开销（标志并入数据命令、设备端发 SDMA），或者让等数据的 tile 不占 CU（先发射能算的 tile）。</li>
<li>RS CU 版：每个 wave 的 tile 同时写出口，考虑错开 tile 的结束时间，或者只让一部分 tile 写远端。</li>
<li>把融合算子接到真实训练 step（TP 前向链）里验证收益能转移。</li>
</ul>

<h2 id="repro">复现</h2>
<p class="note">所有 GPU 运行都通过 gpulock 排队；每次运行用按全部源码哈希的 FlyDSL 缓存目录。</p>
<pre><code>torchrun --nproc_per_node 4 tests/pytorch/ops/test_ag_gemm_gfx1250.py
torchrun --nproc_per_node 4 tests/pytorch/ops/test_gemm_rs_gfx1250.py
torchrun --nproc_per_node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py --json --breakdown --op sdma   # 或 --op cu；混合版加 --head 4 --chunks 2
torchrun --nproc_per_node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py --json --breakdown --op sdma   # 或 --op cu
python3 agent_docs/MI455X/collective-gemm/scripts/make_report.py</code></pre>
</main>
</body>
</html>
"""


CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--soft:rgba(127,127,127,.08);--sdma:#1971c2;--cu:#2f9e44;--base:#e8590c;--gray:#8c959f;--flag:#74c0fc;--wait:rgba(232,89,12,.45)}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d;--sdma:#58a6ff;--cu:#56d364;--base:#ff8a3d;--gray:#8b949e;--flag:#1f6feb;--wait:rgba(255,138,61,.45)}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:0 auto;padding:36px 22px 72px}
h1{font-size:26px;font-weight:600;margin:0 0 6px;line-height:1.3}
h2{font-size:20px;font-weight:600;margin:44px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;font-weight:600;margin:28px 0 4px}
p{margin:8px 0}
a{color:var(--sdma)}
.sub,.note{color:var(--muted);font-size:13px}
ul{padding-left:22px;margin:8px 0}
li{margin:4px 0}
nav{font-size:14px;margin:14px 0 0;display:flex;flex-wrap:wrap;gap:6px 16px}
nav a{text-decoration:none}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:12px 0}
.card{border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.card b{display:block;font-weight:600}
.card .big{display:block;font-size:26px;font-weight:600;color:var(--sdma);line-height:1.3}
.card code{font-family:inherit;font-size:13px}
.card span{color:var(--muted);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:6px 0 4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.sdma,.sw.copy{background:var(--sdma)}.sw.cu,.sw.peer{background:var(--cu)}.sw.own{background:var(--gray)}.sw.flag{background:var(--flag)}.sw.wait{background:var(--wait)}
.sw.st-base{background:var(--base)}.sw.st-acc{background:var(--sdma)}.sw.st-rb{background:var(--gray)}
.dash{display:inline-block;width:14px;border-top:2px dashed var(--fg);margin-right:6px;vertical-align:3px}
.cw{overflow-x:auto;margin:4px 0 6px}
svg.chart{width:100%;min-width:640px;height:auto;display:block}
svg text{fill:var(--fg);font-size:12px}
svg .tick{fill:var(--muted);font-size:11px}
svg .val{fill:var(--muted);font-size:10.5px}
svg .ptitle{font-size:13px;font-weight:600}
svg .grid{stroke:var(--line);stroke-width:1}
svg .grid.zero{stroke:var(--muted)}
svg .refl{stroke:var(--base);stroke-width:1.5;stroke-dasharray:4 3}
svg .hit{fill:transparent}
svg g:hover .hit{fill:var(--soft)}
svg .bar.sdma{fill:var(--sdma)}svg .bar.cu{fill:var(--cu)}
svg .bar.st-base{fill:var(--base)}svg .bar.st-acc{fill:var(--sdma)}svg .bar.st-rb{fill:var(--gray)}
svg .lane{fill:var(--soft)}
svg .tl.copy{fill:var(--sdma)}svg .tl.flag{fill:var(--flag)}svg .tl.own{fill:var(--gray)}svg .tl.peer{fill:var(--cu)}svg .tl.wait{fill:var(--wait)}
svg .tl-txt{fill:#fff;font-size:10.5px}
svg .tl-mark{stroke:var(--fg);stroke-width:1.5;stroke-dasharray:3 2}
.tw{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:top}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--muted);vertical-align:bottom}
tr.tot td{font-weight:600;border-top:1px solid var(--muted)}
table.path td,table.path th{white-space:normal;text-align:left}
table.rounds td:nth-child(-n+2),table.rounds td:nth-child(4),table.rounds td:nth-child(5){white-space:nowrap}

.tag{padding:1px 6px;border-radius:3px;font-size:12px;color:#fff;white-space:nowrap}
.tag.st-base{background:var(--base)}.tag.st-acc{background:var(--sdma)}.tag.st-rb{background:var(--gray)}
b{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
pre{background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:10px 12px;overflow-x:auto}
pre code{font-size:12.5px}
"""


def main():
    out = DOC / "collective-gemm-MI455X.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
