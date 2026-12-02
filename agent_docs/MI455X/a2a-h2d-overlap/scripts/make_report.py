#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_report.py [DOC_DIR]: write DOC_DIR/a2a-h2d-overlap-MI455X.html, the customer report on RCCL all2all
overlapped with H2D / D2H copies on MI455X: how long the two take back to back and overlapped, how much each
side slows under each all2all implementation, and the likely cause of the poor overlap seen in earlier tests.
Built from the logs and JSONL under DOC_DIR/data; the charts are inline SVG and the page loads nothing."""

import datetime
import html
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
DATA = DOC / "data"
W = 760
MiB = 1 << 20
esc = html.escape


###############################################################################
# Data
###############################################################################


def jsonl(path):
    return [json.loads(line) for line in (DATA / path).open() if line.strip()]


CUST = jsonl("customer/micro.jsonl")
TRAIN = jsonl("train/train.jsonl")
MICRO = jsonl("train/micro.jsonl")
DIRECT, SCRATCH = "group", "world"  # communicators of the customer sweep (init_process_group with device_id)
A2A_SIZES = sorted({r["a2a_bytes"] for r in CUST})
DIRS = ("h2d", "d2h", "both")
COPY_MB = sorted({r["copy_mb"] for r in CUST})
ORDERS = (("a2a", "all2all 先下发"), ("copy", "拷贝先下发"))
EXAMPLE_A2A = 256 * MiB
SCENARIOS = ("fwd dispatch", "fwd dispatch fp8", "fwd combine", "bwd combine", "bwd dispatch", "1f1b")
SCENARIO_NAMES = {
    "fwd dispatch": "前向 dispatch",
    "fwd dispatch fp8": "前向 dispatch（FP8）",
    "fwd combine": "前向 combine",
    "bwd combine": "反向 combine",
    "bwd dispatch": "反向 dispatch",
    "1f1b": "1F1B（D2H + H2D）",
}
TRAIN_CONFIGS = ((("unbound", "group"), "Megatron 默认建组"), (("bound", "group"), "传 device_id 建组"))


def parse_paths(files):
    """(comm, pg_init, MiB) -> the all-to-all algorithm RCCL took, from --path-check logs."""
    paths, key = {}, None
    for name in files:
        for line in (DATA / name).open(errors="replace"):
            m = re.search(r"== path: comm=(\w+) pg_init=(\w+) a2a=(\d+)MiB", line)
            if m:
                key = (m[1], m[2], int(m[3]))
                continue
            m = re.search(r"AlltoAll impl selected: algo (\S+)", line)
            if m and key:
                paths[key] = m[1]
                key = None
    return paths


PATHS = parse_paths(("customer/path.log", "train/path_bound.log", "train/path_unbound.log"))


def algo(r):
    return PATHS.get((r["comm"], r["pg_init"], round(r["a2a_bytes"] / MiB)), "?")


def parse_engines():
    rows, alone = [], None
    pat = re.compile(
        r"^(h2d|d2h) (\d+) MB on SDMA engine\s+(\d+): alone\s+(\d+) us .*?with all-to-all\s+(\d+) us "
        r"\(\s*(\d+)% rate, queued\s+(\d+) us\) \| all-to-all\s+(\d+) us \(([\d.]+)x\) \| free engines while it runs (0x[0-9a-f]+)"
    )
    for line in (DATA / "debug/7_hsa_engine.log").open(errors="replace"):
        m = re.search(r"^all-to-all (\d+) x (\d+) MB alone: (\d+) us", line)
        if m:
            alone = (int(m[1]), int(m[2]), int(m[3]))
        m = pat.search(line)
        if m:
            rows.append(
                dict(
                    dir=m[1],
                    mb=int(m[2]),
                    engine=int(m[3]),
                    alone=int(m[4]),
                    ov=int(m[5]),
                    rate=int(m[6]),
                    queued=int(m[7]),
                    a2a=int(m[8]),
                    a2a_x=float(m[9]),
                    free=m[10],
                )
            )
    return rows, alone


ENGINES, ENGINE_A2A = parse_engines()
BUSY = sorted({e for e in range(16) if not int(ENGINES[0]["free"], 16) >> e & 1})


def hip_log_lines():
    """The RCCL all-to-all's batch (one P2P copy per peer) and HIP's engine pick for a copy, prefixes cut."""
    batch, assigned = [], None
    for line in (DATA / "debug/5_hip_sdma_engines_rank0.log").open(errors="replace"):
        text = line.split("] ", 1)[-1].strip()
        if "HSA BatchCopy Multi" in line and len(batch) < 3:
            batch.append(re.sub(r", (wait_event|completion_signal)=0x[0-9a-f]+", "", text))
        if "Assigned SDMA engine" in line and assigned is None:
            assigned = text
    return batch, assigned


def pick(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def one(rows, **kw):
    out = pick(rows, **kw)
    assert len(out) == 1, (kw, len(out))
    return out[0]


def cust(comm, a2a, d, mb, order):
    return one(CUST, comm=comm, a2a_bytes=a2a, dir=d, copy_mb=mb, order=order)


def worst(rows):
    """One row with the worse value of each overlapped metric over ``rows`` (the two issue orders)."""
    out = dict(rows[0])
    out["span_us"] = max(r["span_us"] for r in rows)
    out["a2a_ov_us"] = max(r["a2a_ov_us"] for r in rows)
    out["copy_ov_us"] = max(r["copy_ov_us"] for r in rows)
    out["a2a_slow"] = out["a2a_ov_us"] / out["a2a_us"]
    out["a2a_delay_us"] = out["a2a_ov_us"] - out["a2a_us"]
    out["copy_rate"] = out["copy_us"] / out["copy_ov_us"]
    return out


def train_row(model, tokens, scenario, pg, comm, order="copy"):
    return one(TRAIN, model=model, tokens=tokens, scenario=scenario, pg_init=pg, comm=comm, order=order)


for _r in CUST:
    assert algo(_r) == ("Direct" if _r["comm"] == DIRECT else "CE-Scratch"), (
        _r["comm"],
        _r["a2a_bytes"],
        algo(_r),
    )


###############################################################################
# Formatting
###############################################################################


def clamp(v, lo, hi):
    return min(max(v, lo), hi)


def n_us(v):
    return f"{v:,.0f}"


def t_us(v):
    return f"{v / 1000:.1f} ms" if abs(v) >= 1000 else f"{v:.0f} µs"


def plus_us(v):
    return "+0 µs" if abs(v) < 0.5 else ("+" if v > 0 else "−") + t_us(abs(v))


def mib(v):
    return f"{v / MiB:.0f} MiB"


def times(x):
    x = max(x, 1.0)
    return f"{x:.0f}×" if x >= 10 else f"{x:.1f}×" if x >= 2 else f"{x:.2f}×"


def copy_name(r):
    parts = []
    if r["h2d_bytes"]:
        parts.append(f"H2D {mib(r['h2d_bytes'])}")
    if r["d2h_bytes"]:
        parts.append(f"D2H {mib(r['d2h_bytes'])}")
    return " + ".join(parts)


def gbps(r, us):
    return (r["h2d_bytes"] + r["d2h_bytes"]) / us / 1e3


def tint(alpha):
    return f' style="background:rgba(224,49,49,{alpha:.2f})"' if alpha else ""


def a2a_cell(r):
    """all2all overlapped vs alone: x and the extra time, red past 1.15x."""
    x = r["a2a_slow"]
    a = 0.1 + 0.45 * clamp((x - 1) / 4, 0, 1) if x > 1.15 else 0
    return f"<td{tint(a)}>{times(x)}<small>（{plus_us(r['a2a_delay_us'])}）</small></td>"


def copy_cell(r):
    """Copy bandwidth overlapped as a share of alone and the extra time, red under 90%."""
    rate = min(r["copy_rate"], 1.0)
    a = 0.1 + 0.45 * clamp((0.9 - rate) / 0.5, 0, 1) if rate < 0.9 else 0
    extra = max(r["copy_ov_us"] - r["copy_us"], 0)
    return f"<td{tint(a)}>{100 * rate:.0f}%<small>（{plus_us(extra)}）</small></td>"


def span_cells(r):
    serial, ideal = r["a2a_us"] + r["copy_us"], max(r["a2a_us"], r["copy_us"])
    save, best = 1 - r["span_us"] / serial, 1 - ideal / serial
    return (
        f"<td>{n_us(r['span_us'])}<small>（理想 {n_us(ideal)}）</small></td>"
        f"<td>{100 * max(save, 0):.0f}%<small>（最多 {100 * best:.0f}%）</small></td>"
    )


def legend(items):
    out = "".join(f'<span><i class="sw {cls}"></i>{esc(name)}</span>' for name, cls in items)
    return f'<div class="legend">{out}</div>'


###############################################################################
# Charts
###############################################################################


def gantt(lanes, *, label, width=820, label_w=250, right=185):
    """Timeline lanes from the release at 0. lanes: [(title, sub, [(row, start, end, cls, text)])], row 0 the
    all2all and row 1 the copy; ``text`` goes after the bar."""
    bar, gap, pad = 12, 4, 20
    lane_h = 2 * bar + gap + pad
    top, bottom = 8, 40
    H = top + len(lanes) * lane_h + bottom
    vmax = max(e for _, _, bars in lanes for _, _, e, _, _ in bars)
    step = next(s for s in (50, 100, 200, 250, 500, 1000, 2000, 2500, 5000) if vmax / s <= 6)
    hi = math.ceil(vmax / step) * step
    x0, x1 = label_w, width - right
    sx = lambda v: x0 + v / hi * (x1 - x0)
    out = [
        f'<div class="cw"><svg class="chart" viewBox="0 0 {width} {H}" role="img" aria-label="{esc(label)}">'
    ]
    for t in range(0, hi + 1, step):
        X = sx(t)
        out.append(
            f'<line class="{"grid zero" if t == 0 else "grid"}" x1="{X:.1f}" x2="{X:.1f}" y1="{top}" y2="{H - bottom + 4}"/>'
        )
        out.append(f'<text class="tick" x="{X:.1f}" y="{H - bottom + 18}" text-anchor="middle">{t:,}</text>')
    out.append(
        f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 6}" text-anchor="middle">从同时放行开始的时间（µs）</text>'
    )
    for i, (title, sub, bars) in enumerate(lanes):
        y = top + i * lane_h + pad / 2
        if i:
            out.append(
                f'<line class="sep" x1="0" x2="{width}" y1="{y - pad / 2:.1f}" y2="{y - pad / 2:.1f}"/>'
            )
        out.append(f'<text class="lt" x="{label_w - 12}" y="{y + 9}" text-anchor="end">{esc(title)}</text>')
        out.append(f'<text class="ls" x="{label_w - 12}" y="{y + 24}" text-anchor="end">{esc(sub)}</text>')
        ends = {}
        for row, s, e, cls, text in bars:
            by = y + row * (bar + gap)
            out.append(
                f'<rect class="bar {cls}" x="{sx(s):.1f}" y="{by:.1f}" width="{max(sx(e) - sx(s), 1.5):.1f}" height="{bar}"/>'
            )
            if text:
                ends[row] = (e, text)
        for row, (e, text) in ends.items():
            by = y + row * (bar + gap)
            out.append(
                f'<text class="val" x="{sx(e) + 5:.1f}" y="{by + bar / 2:.1f}" dy="0.35em">{esc(text)}</text>'
            )
    out.append("</svg></div>")
    return "".join(out)


def overlap_bars(r, cname):
    """all2all and copy bars of an overlapped run; the part past the time alone is drawn light first."""
    bars = []
    for row, cls, ov, alone, text in (
        (
            0,
            "a2a",
            r["a2a_ov_us"],
            r["a2a_us"],
            f"all2all {n_us(r['a2a_ov_us'])} µs（{times(r['a2a_slow'])}）",
        ),
        (
            1,
            "copy",
            r["copy_ov_us"],
            r["copy_us"],
            f"{cname} {n_us(r['copy_ov_us'])} µs（带宽 {100 * min(r['copy_rate'], 1):.0f}%）",
        ),
    ):
        extra = ov - alone
        if extra > max(20.0, 0.05 * alone):
            bars.append((row, 0, extra, f"{cls} wait", ""))
            bars.append((row, extra, ov, cls, text))
        else:
            bars.append((row, 0, ov, cls, text))
    return bars


def example_chart(d, mb):
    lanes = []
    for comm, path in ((DIRECT, "Direct"), (SCRATCH, "CE-Scratch")):
        rs = {o: cust(comm, EXAMPLE_A2A, d, mb, o) for o, _ in ORDERS}
        r0 = rs["a2a"]
        ta, tc = r0["a2a_us"], r0["copy_us"]
        cname = copy_name(r0)
        lanes.append(
            (
                f"{path} · 串行",
                f"共 {n_us(ta + tc)} µs",
                [
                    (0, 0, ta, "a2a", f"all2all {n_us(ta)} µs"),
                    (1, ta, ta + tc, "copy", f"{cname} {n_us(tc)} µs"),
                ],
            )
        )
        if comm == DIRECT:
            orders = [("两种顺序一样", max(rs.values(), key=lambda x: x["span_us"]))]
        else:
            orders = [(oname, rs[o]) for o, oname in ORDERS]
        for oname, r in orders:
            save = 1 - r["span_us"] / (ta + tc)
            sub = f"{oname} · 共 {n_us(r['span_us'])} µs，省 {100 * max(save, 0):.0f}%"
            lanes.append((f"{path} · 同时跑", sub, overlap_bars(r, cname)))
    return gantt(lanes, label=f"all2all {mib(EXAMPLE_A2A)} 与 {copy_name(r0)} 的时间轴")


###############################################################################
# Tables
###############################################################################


HEAD_BASE = (
    '<th rowspan="{rs}">all2all<br>每卡</th><th rowspan="{rs}">拷贝<br>每卡</th>'
    '<th rowspan="{rs}">all2all<br>单独 µs</th><th rowspan="{rs}">拷贝单独 µs<br>（带宽）</th>'
    '<th rowspan="{rs}">串行 µs<br>（相加）</th>'
)
HEAD_OV = "<th>重叠后 µs</th><th>比串行省下</th><th>all2all 受影响</th><th>拷贝受影响</th>"


def base_cells(r):
    return (
        f"<td>{mib(r['a2a_bytes'])}</td><td>{esc(copy_name(r))}</td><td>{n_us(r['a2a_us'])}</td>"
        f"<td>{n_us(r['copy_us'])}<small>（{gbps(r, r['copy_us']):.0f} GB/s）</small></td>"
        f"<td>{n_us(r['a2a_us'] + r['copy_us'])}</td>"
    )


def points():
    for a in A2A_SIZES:
        for d in DIRS:
            for mb in COPY_MB:
                yield a, d, mb


def direct_table():
    body = []
    for a, d, mb in points():
        r = worst([cust(DIRECT, a, d, mb, o) for o, _ in ORDERS])
        cls = ' class="gs"' if d == DIRS[0] and mb == COPY_MB[0] else ""
        body.append(f"<tr{cls}>{base_cells(r)}{span_cells(r)}{a2a_cell(r)}{copy_cell(r)}</tr>")
    head = f"<tr>{HEAD_BASE.format(rs=1)}{HEAD_OV}</tr>"
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def scratch_table():
    body = []
    for a, d, mb in points():
        cells = ""
        for o, _ in ORDERS:
            r = cust(SCRATCH, a, d, mb, o)
            cells += span_cells(r) + a2a_cell(r) + copy_cell(r)
        cls = ' class="gs"' if d == DIRS[0] and mb == COPY_MB[0] else ""
        body.append(f"<tr{cls}>{base_cells(r)}{cells}</tr>")
    groups = "".join(f'<th colspan="4" class="grp">{esc(name)}</th>' for _, name in ORDERS)
    head = f"<tr>{HEAD_BASE.format(rs=2)}{groups}</tr><tr>{HEAD_OV * len(ORDERS)}</tr>"
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def train_table():
    body = []
    for model in sorted({r["model"] for r in TRAIN}):
        for tokens in sorted({r["tokens"] for r in TRAIN}):
            for s in SCENARIOS:
                rs = [train_row(model, tokens, s, pg, comm) for (pg, comm), _ in TRAIN_CONFIGS]
                r0 = rs[0]
                cells = ""
                for r in rs:
                    a = algo(r)
                    t = f'<span class="tag {"sdma" if a in ("CE-Scratch", "CE") else "cu"}">{esc(a)}</span>'
                    cells += (
                        f"<td>{t}</td><td>{n_us(r['a2a_us'] + r['copy_us'])}</td><td>{n_us(r['span_us'])}</td>"
                        f"{a2a_cell(r)}{copy_cell(r)}"
                    )
                cls = ' class="gs"' if s == SCENARIOS[0] else ""
                body.append(
                    f"<tr{cls}><td>{esc(model)}<br><small>每卡 {tokens} token</small></td><td>{esc(SCENARIO_NAMES[s])}</td>"
                    f"<td>{mib(r0['a2a_bytes'])}</td><td>{esc(copy_name(r0))}</td>{cells}</tr>"
                )
    groups = "".join(f'<th colspan="5" class="grp">{esc(name)}</th>' for _, name in TRAIN_CONFIGS)
    sub = "<th>实现</th><th>串行 µs</th><th>重叠后 µs</th><th>all2all 受影响</th><th>拷贝受影响</th>"
    head = (
        '<tr><th rowspan="2">模型</th><th rowspan="2">场景</th><th rowspan="2">all2all<br>每卡</th>'
        f'<th rowspan="2">拷贝<br>每卡</th>{groups}</tr><tr>{sub * len(TRAIN_CONFIGS)}</tr>'
    )
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def engine_table():
    body = []
    for e in sorted({r["engine"] for r in ENGINES}):
        h, d = one(ENGINES, engine=e, dir="h2d"), one(ENGINES, engine=e, dir="d2h")
        busy = e in BUSY
        cells = ""
        for r in (h, d):
            a = 0.1 + 0.45 * clamp((0.9 - r["rate"] / 100) / 0.5, 0, 1) if r["rate"] < 90 else 0
            cells += f"<td{tint(a)}>{r['rate']}%<small>（排队 {t_us(r['queued'])}）</small></td>"
        body.append(
            f"<tr><td>引擎 {e}</td><td>{'是' if busy else '否（空闲）'}</td>{cells}"
            f"<td>{times(max(h['a2a_x'], d['a2a_x']))}</td></tr>"
        )
    head = "<tr><th>拷贝放在</th><th>RCCL all2all 在用</th><th>H2D 32 MB 带宽</th><th>D2H 32 MB 带宽</th><th>all2all</th></tr>"
    return f'<div class="tw"><table class="res"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


###############################################################################
# Page
###############################################################################


def rng(vals, fmt):
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo}–{hi}"


def page():
    direct = [r for r in CUST if r["comm"] == DIRECT]
    scr = {o: pick(CUST, comm=SCRATCH, order=o) for o, _ in ORDERS}
    d_x = max(r["a2a_slow"] for r in direct)
    d_us = max(r["a2a_delay_us"] for r in direct)
    d_copy = min(min(r["copy_rate"], 1) for r in direct)
    af, cf = scr["a2a"], scr["copy"]
    af_x = max(r["a2a_slow"] for r in af)
    af_copy = [min(r["copy_rate"], 1) for r in af]
    af_extra = [r["copy_ov_us"] - r["copy_us"] for r in af]
    cf_x = [r["a2a_slow"] for r in cf]
    cf_ratio = [r["a2a_delay_us"] / r["copy_us"] for r in cf]
    cf_copy = min(min(r["copy_rate"], 1) for r in cf)
    cf_range = f"{min(cf_x):.1f}–{max(cf_x):.0f}×"
    alone = {
        c: one(CUST, comm=c, a2a_bytes=EXAMPLE_A2A, dir="h2d", copy_mb=COPY_MB[0], order="a2a")["a2a_us"]
        for c in (DIRECT, SCRATCH)
    }
    alone_x = [
        one(CUST, comm=DIRECT, a2a_bytes=a, dir="h2d", copy_mb=COPY_MB[0], order="a2a")["a2a_us"]
        / one(CUST, comm=SCRATCH, a2a_bytes=a, dir="h2d", copy_mb=COPY_MB[0], order="a2a")["a2a_us"]
        for a in A2A_SIZES
    ]
    short = cust(SCRATCH, EXAMPLE_A2A, "h2d", COPY_MB[0], "a2a")
    ex = {
        (c, o): cust(c, EXAMPLE_A2A, "h2d", 64, o) for c in (DIRECT, SCRATCH) for o, _ in ORDERS
    }  # the summary example: all2all 256 MiB with H2D 64 MiB
    ex_d = worst([ex[DIRECT, o] for o, _ in ORDERS])
    busy_rates = [r["rate"] for r in ENGINES if r["engine"] in BUSY]
    free_rows = [r for r in ENGINES if r["engine"] not in BUSY]
    free_rate = min(r["rate"] for r in free_rows)
    free_x = max(r["a2a_x"] for r in free_rows)
    n_a2a, a2a_mb, a2a_alone_us = ENGINE_A2A
    free = [e for e in range(16) if int(ENGINES[0]["free"], 16) >> e & 1]
    free_engines = (
        f"{free[0]}–{free[-1]}" if free == list(range(free[0], free[-1] + 1)) else ", ".join(map(str, free))
    )
    batch, assigned = hip_log_lines()
    ctrl_us = max(r["a2a_delay_us"] for r in MICRO if r["comm"] in ("d2d", "gemm") and r["order"] == "copy")
    meg = [train_row("DeepSeek-V3", 2048, s, "unbound", "group")["a2a_delay_us"] for s in SCENARIOS]
    today = datetime.date.today().isoformat()
    pct = lambda v: f"{100 * v:.0f}"

    def ex_cell(r, serial):
        return f"{n_us(serial)} → {n_us(r['span_us'])} µs"

    summary = f"""<div class="tw"><table class="res sum"><thead><tr>
<th>all2all 实现与下发顺序</th><th>例：all2all {mib(EXAMPLE_A2A)} + H2D 64 MiB<br>串行 → 重叠后</th>
<th>all2all 受影响<br>（全部 {len(direct) // 2} 个点）</th><th>H2D/D2H 受影响<br>（全部 {len(direct) // 2} 个点）</th><th>结论</th></tr></thead><tbody>
<tr><td><span class="tag cu">Direct</span> 两种顺序</td><td>{ex_cell(ex_d, ex_d["a2a_us"] + ex_d["copy_us"])}</td>
<td>≤ {d_x:.2f}×（多 ≤ {d_us:.0f} µs）</td><td>带宽保留 ≥ {pct(d_copy)}%</td><td class="ok">正常重叠</td></tr>
<tr><td><span class="tag sdma">CE-Scratch</span> all2all 先下发</td>
<td>{ex_cell(ex[SCRATCH, "a2a"], ex[SCRATCH, "a2a"]["a2a_us"] + ex[SCRATCH, "a2a"]["copy_us"])}</td>
<td>≤ {af_x:.2f}×</td><td>带宽只剩 {rng(af_copy, pct)}%（多 {rng(af_extra, lambda v: f"{v:.0f}")} µs）</td><td class="bad">拷贝要等 all2all</td></tr>
<tr><td><span class="tag sdma">CE-Scratch</span> 拷贝先下发</td>
<td>{ex_cell(ex[SCRATCH, "copy"], ex[SCRATCH, "copy"]["a2a_us"] + ex[SCRATCH, "copy"]["copy_us"])}</td>
<td>{cf_range}（多出 ≈ 整个拷贝时间）</td><td>带宽保留 ≥ {pct(cf_copy)}%</td><td class="bad">all2all 要等拷贝做完</td></tr>
</tbody></table></div>"""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：RCCL all2all 与 H2D/D2H 重叠性能报告</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>MI455X：RCCL all2all 与 H2D/D2H 重叠性能报告</h1>
<p class="sub">4 × MI455X（gfx1250，单 tray）· ROCm 10.3 · RCCL 2.32.3 · PyTorch 2.14 · {today}</p>
<nav><a href="#tldr">1 结论</a><a href="#method">2 测试方法</a><a href="#result">3 测试结果</a><a href="#cause">4 此前性能差的可能原因</a><a href="#check">5 如何确认</a><a href="#train">附录 A 训练场景</a><a href="#repro">附录 B 复现</a></nav>

<h2 id="tldr">1 结论</h2>
<p>MI455X 上 RCCL all2all 能否和 H2D/D2H 重叠，取决于 all2all 用的是 RCCL 的哪种实现：</p>
{summary}
<ul>
<li><b>Direct 实现下重叠正常。</b>all2all 用 CU kernel 搬数据，和拷贝互不影响。重叠后的总时间约等于两者中较长的一个，all2all 最多慢 {d_x:.2f}×（多 {d_us:.0f} µs），H2D/D2H 带宽保留 ≥ {pct(d_copy)}%。</li>
<li><b>CE-Scratch 实现下两者实际在排队。</b>all2all 用 SDMA 拷贝引擎搬数据，H2D/D2H 被分到同一个 SDMA 引擎，而同一个引擎按主机下发顺序执行。all2all 先下发时，H2D/D2H 要等 all2all，带宽降到 {rng(af_copy, pct)}%，拷贝越短降得越多；拷贝先下发时，all2all 要等拷贝全部做完，多出的时间约等于拷贝时间（{cf_range}）。总时间基本等于串行。</li>
<li><b>什么时候会走 CE-Scratch：</b>每卡 all2all ≤ 256 MiB，且通信器是默认的 WORLD，或者是 <code>init_process_group</code> 没传 <code>device_id</code> 时用 <code>new_group</code> 建的组（Megatron 默认如此）。<code>init_process_group</code> 传了 <code>device_id</code> 后用 <code>new_group</code> 建的组，或者每卡 > 256 MiB，走 Direct。另外，单独跑 all2all 时 CE-Scratch 更快：Direct 要 {rng(alone_x, lambda v: f"{v:.2f}")} 倍时间（每卡 {mib(EXAMPLE_A2A)}：{alone[DIRECT]:.0f} µs 对 {alone[SCRATCH]:.0f} µs）。</li>
<li><b>此前测试中 H2D/D2H 和 all2all 重叠时性能差，可能原因是 all2all 走了 CE-Scratch</b>，和 H2D/D2H 在同一个 SDMA 引擎上排队，而不是 PCIe 或内存带宽不够：把拷贝放到空闲的 SDMA 引擎上，拷贝和 all2all 都满速（第 4 节）。可以用第 5 节的两个日志开关确认。</li>
</ul>

<h2 id="method">2 测试环境和方法</h2>
<div class="tw"><table class="kv"><tbody>
<tr><td>硬件</td><td>4 × MI455X（gfx1250），单 tray</td></tr>
<tr><td>软件</td><td>ROCm 10.3、RCCL 2.32.3、PyTorch 2.14（镜像 <code>amdprimus/amdprimus:tas-20261201</code>）</td></tr>
<tr><td>all2all</td><td><code>dist.all_to_all_single</code>，bf16，4 卡，每卡发送 {" / ".join(mib(a) for a in A2A_SIZES)}（DeepSeek-V3 每卡 2048 token 时，FP8 / bf16 dispatch 约 112 / 224 MiB）</td></tr>
<tr><td>H2D / D2H</td><td>pinned 主机内存（<code>pin_memory()</code>）和显存之间的 <code>copy_(non_blocking=True)</code>，每卡 {" / ".join(f"{m} MiB" for m in COPY_MB)}；“H2D + D2H”是同时一个 H2D 和一个 D2H，各在自己的 stream 上；4 张卡同时拷贝；进程绑定在 GPU 所在的 NUMA 节点</td></tr>
<tr><td>all2all 实现</td><td><code>init_process_group</code> 传 <code>device_id</code>；<span class="tag cu">Direct</span> 用 <code>new_group</code> 建的通信器，<span class="tag sdma">CE-Scratch</span> 用默认的 WORLD 通信器。RCCL 日志（<code>AlltoAll impl selected</code>）确认了每种情况走的实现</td></tr>
</tbody></table></div>
<p>每个点测三次：all2all 单独跑、拷贝单独跑、两者同时跑。同时跑时 all2all 和拷贝各在自己的 stream 上，由同一个 event 同时放行，所以两边在 GPU 上同时就绪；“下发顺序”指主机先调用哪一个。每个时间取 20 次的中位数，4 张卡取最大值。</p>
<ul>
<li><b>串行</b> = all2all 单独 + 拷贝单独，即不重叠时需要的时间。</li>
<li><b>重叠后</b> = 同时跑时从放行到两边都结束的时间；<b>理想</b> = 两者单独时间中较长的一个。</li>
<li><b>all2all 受影响</b> = 同时跑时 all2all 的耗时 ÷ 单独耗时（括号里是多出的时间）。训练中 all2all 通常在关键路径上，多出的时间会直接加到 step time。</li>
<li><b>拷贝受影响</b> = 同时跑时拷贝的带宽 ÷ 单独时的带宽（括号里是多出的时间）。</li>
</ul>

<h2 id="result">3 测试结果</h2>
<h3>3.1 时间轴：all2all {mib(EXAMPLE_A2A)} 与 H2D</h3>
<p>每条横线是一种情况，上面一条是 all2all，下面一条是拷贝。浅色部分是比单独跑多出来的时间，也就是在 SDMA 引擎上等对方的时间。</p>
{legend((("all2all", "a2a"), ("H2D / D2H", "copy"), ("比单独跑多出的时间", "wait")))}
<p class="cap">拷贝比 all2all 长：H2D 64 MiB</p>
{example_chart("h2d", 64)}
<p class="cap">拷贝比 all2all 短：H2D {COPY_MB[0]} MiB</p>
{example_chart("h2d", COPY_MB[0])}
<p class="note">CE-Scratch、all2all 先下发时，{COPY_MB[0]} MiB 的 H2D 从 {short["copy_us"]:.0f} µs 变成 {short["copy_ov_us"]:.0f} µs，带宽只剩 {pct(short["copy_rate"])}%，这就是“H2D/D2H 变慢”。前面排队的 all2all 越多，拷贝等得越久（第 4 节）。</p>

<h3>3.2 Direct：两种下发顺序都正常重叠</h3>
{direct_table()}
<p class="note">两种下发顺序的结果几乎一样，表中每项取两者中较差的值。同时跑时拷贝偶尔比单独跑快几个百分点（测量波动），按 100% 计。</p>

<h3>3.3 CE-Scratch：后下发的一方要等先下发的一方</h3>
{scratch_table()}
<p class="note">all2all 先下发时，all2all 本身不受影响，拷贝多等 {rng(af_extra, lambda v: f"{v:.0f}")} µs，不超过一次 all2all 的时间（前面只排了一次 all2all）。拷贝先下发时，all2all 要等拷贝做完，多出的时间是拷贝时间的 {rng(cf_ratio, lambda v: f"{v:.2f}")} 倍。</p>

<h2 id="cause">4 此前测试中性能差的可能原因</h2>
<p>此前的测试中，H2D/D2H 和 all2all 同时跑时 H2D/D2H 明显变慢。我们在 MI455X 上复现了这个现象，原因可以分三步说明：</p>
<ol>
<li><b>RCCL 的 all2all 用了 SDMA 引擎 {BUSY[0]}–{BUSY[-1]}。</b>每卡 ≤ 256 MiB 时（RCCL DDA fabric 暂存区默认 256 MiB），WORLD 通信器和单独初始化的子组走 CE-Scratch：每次 all2all 是一次 <code>hipMemcpyBatchAsync</code>，每个对端一路拷贝，分别放在 SDMA 引擎 {", ".join(map(str, BUSY))} 上。</li>
<li><b>HIP 把 H2D/D2H 也放在 SDMA 引擎 0。</b>HIP 给 <code>hipMemcpyAsync</code> 选引擎时，只避开自己已经用过的引擎，不看 RCCL 是否正在用。all2all 运行时，ROCr 报告的空闲引擎是 {free_engines}（掩码 <code>{ENGINES[0]["free"]}</code>），HIP 仍然选了引擎 0（<code>mask=0x1</code>）。下面是 <code>AMD_LOG_LEVEL=4</code> 的日志：前三行是一次 all2all 的 3 路拷贝，最后一行是之后 H2D 分到的引擎。
<pre><code>{esc(chr(10).join(batch))}
{esc(assigned or "")}</code></pre></li>
<li><b>同一个 SDMA 引擎按下发顺序执行。</b>一个引擎上的命令排成一个队列，前面的没做完，后面的不会开始。所以主机先下发的一方先做，后下发的一方要等它在引擎 0 上的部分做完：
<ul>
<li>all2all 先下发：H2D/D2H 等 all2all，拷贝变慢。前面排队的 all2all 越多、拷贝越短，变慢越明显：一次 {mib(EXAMPLE_A2A)} 的 all2all 让 {COPY_MB[0]} MiB 的 H2D 只剩 {pct(short["copy_rate"])}% 带宽；连续 {n_a2a} 次 {a2a_mb} MB 的 all2all 让 32 MB 的拷贝只剩 {min(busy_rates)}–{max(busy_rates)}%。<b>这和此前测试看到的现象一致。</b></li>
<li>拷贝先下发：all2all 等拷贝做完，all2all 变慢。训练中激活 offload 的拷贝通常先下发（Megatron 的细粒度激活 offload 就是这样），受影响的是关键路径上的 all2all（附录 A）。</li>
</ul></li>
</ol>
<h3>验证：把拷贝换到空闲的 SDMA 引擎</h3>
<p>先下发 {n_a2a} 次背靠背的 {a2a_mb} MB all2all（CE-Scratch，单独 {a2a_alone_us:,} µs），再用 HSA 接口 <code>hsa_amd_memory_async_copy_on_engine</code> 把 32 MB 的 H2D 或 D2H 放到指定的 SDMA 引擎上。</p>
{engine_table()}
<p>数据量和时间都一样，只换了引擎：在 RCCL 在用的引擎 {"/".join(map(str, BUSY))} 上，拷贝带宽只剩 {min(busy_rates)}–{max(busy_rates)}%；在空闲引擎上是 {free_rate}–100%，all2all 也不变慢（≤ {free_x:.2f}×）。<b>所以瓶颈不是带宽，而是同一个引擎上的排队。</b>另外，把 all2all 换成同样大小的卡内拷贝或 GEMM，拷贝先下发也不会让它变慢（多 ≤ {ctrl_us:.0f} µs）。</p>

<h2 id="check">5 如何确认是否是这个原因</h2>
<ol>
<li><b>看 all2all 走哪种实现：</b>设置 <code>NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL</code>。日志里出现 <code>AlltoAll impl selected: algo CE-Scratch</code>（或 <code>CE</code>），说明 all2all 用的是 SDMA 引擎，属于本报告的情况；如果是 <code>Direct</code>，就不是这个原因。</li>
<li><b>看拷贝分到哪个 SDMA 引擎：</b>设置 <code>AMD_LOG_LEVEL=3</code>。日志里 <code>Assigned SDMA engine ... mask=0x1</code> 表示拷贝在引擎 0，和 CE-Scratch 的 all2all 共用。</li>
<li><b>在自己的环境里跑同样的测试</b>（附录 B 的命令），和第 3 节的表对照：如果 all2all 先下发时拷贝变慢、拷贝先下发时 all2all 多出约一个拷贝的时间，就是这个原因。按训练场景的完整测试方案见 <a href="test-plan.md"><code>test-plan.md</code></a>。</li>
</ol>
<p class="note">本报告中 Direct 的数据，是在 <code>init_process_group</code> 传 <code>device_id</code>、用 <code>new_group</code> 建通信器的条件下测的，可以作为对照配置。</p>

<h2 id="train">附录 A 训练场景</h2>
<p>按一层 MoE 构造（DeepSeek-V3、Kimi-K2，EP = 4），拷贝按 Megatron 细粒度激活 offload 的时序安排：offload <code>core_attn</code>、<code>attn_proj</code>、<code>expert_fc1</code> 的 bf16 输入，前向 D2H，反向前 H2D 取回；拷贝先下发，all2all 在 GPU 上晚 20 µs 就绪。all2all 字节数 = token × topk × hidden × 2（均衡路由）。</p>
<div class="tw"><table class="kv"><thead><tr><th>场景</th><th>和 all2all 同时进行的拷贝</th></tr></thead><tbody>
<tr><td>前向 dispatch / 前向 dispatch（FP8，字节减半）</td><td>D2H：dispatch 之前的 attention 侧模块（core_attn、attn_proj）</td></tr>
<tr><td>前向 combine</td><td>D2H：expert_fc1</td></tr>
<tr><td>反向 combine</td><td>H2D：取回 expert_fc1</td></tr>
<tr><td>反向 dispatch</td><td>H2D：取回 attention 侧模块</td></tr>
<tr><td>1F1B（D2H + H2D）</td><td>一个 micro-batch 的 expert D2H，加另一个 micro-batch 的 expert H2D</td></tr>
</tbody></table></div>
{train_table()}
<p class="note">Megatron 默认建组时，每卡 ≤ 256 MiB 的 all2all 走 CE-Scratch，每次都要等先下发的拷贝做完：DeepSeek-V3 每卡 2048 token 时每次 all2all 多 {rng(meg, lambda v: f"{v / 1000:.1f}")} ms。每卡 4096 token 时 bf16 all2all 是 448 MiB，自动走 Direct，但 FP8 dispatch 又回到 224 MiB，走 CE-Scratch。传 <code>device_id</code> 建组后所有场景都走 Direct。</p>

<h2 id="repro">附录 B 复现</h2>
<p>测试脚本 <code>bench_a2a_h2d_overlap.py</code>（Primus-Turbo <code>benchmark/ops/training/</code>）。第 3 节的数据：</p>
<pre><code>B=benchmark/ops/training/bench_a2a_h2d_overlap.py
# 看 all2all 走哪种实现
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL torchrun --nproc_per_node 4 $B --cases micro --pg-init bound \\
  --comm world,group --a2a-mb 128,256 --path-check
# 第 3 节：world = CE-Scratch，group = Direct
torchrun --nproc_per_node 4 $B --cases micro --pg-init bound --comm world,group --a2a-mb 128,256 \\
  --copy-mb 16,64,256 --dirs h2d,d2h,both --orders copy,a2a --lead-us 0 --iters 20 --out micro.jsonl
# 附录 A：Megatron 默认建组（unbound）和传 device_id 建组（bound）
for pg in unbound bound; do
  torchrun --nproc_per_node 4 $B --cases train --pg-init $pg --out train.jsonl
done</code></pre>
<p class="note">报告由 <code>agent_docs/MI455X/a2a-h2d-overlap/scripts/make_report.py</code> 从 <code>data/</code> 下的原始数据生成，第 3 节的数据在 <code>data/customer/</code>。</p>
</main>
</body>
</html>
"""


CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--soft:rgba(127,127,127,.08);--sdma:#1971c2;--cu:#2f9e44;--base:#e8590c;--bad:#c92a2a}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d;--sdma:#58a6ff;--cu:#56d364;--base:#ff8a3d;--bad:#ff6b6b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:0 auto;padding:36px 22px 72px}
h1{font-size:26px;font-weight:600;margin:0 0 6px;line-height:1.3}
h2{font-size:20px;font-weight:600;margin:44px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;font-weight:600;margin:28px 0 6px}
p{margin:8px 0}
a{color:var(--sdma)}
.sub,.note{color:var(--muted);font-size:13px}
.cap{font-size:13px;font-weight:600;margin:14px 0 0}
ul,ol{padding-left:22px;margin:8px 0}
li{margin:5px 0}
nav{font-size:14px;margin:14px 0 0;display:flex;flex-wrap:wrap;gap:6px 16px}
nav a{text-decoration:none}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:6px 0 4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.a2a{background:var(--base)}.sw.copy{background:var(--sdma)}.sw.wait{background:var(--muted);opacity:.35}
.cw{overflow-x:auto;margin:2px 0 6px}
svg.chart{width:100%;min-width:640px;height:auto;display:block}
svg text{fill:var(--fg);font-size:12px}
svg .lt{font-weight:600}
svg .ls,svg .tick{fill:var(--muted);font-size:11px}
svg .val{fill:var(--muted);font-size:11px}
svg .grid{stroke:var(--line);stroke-width:1}
svg .grid.zero{stroke:var(--muted)}
svg .sep{stroke:var(--line);stroke-dasharray:2 3}
svg .bar.a2a{fill:var(--base)}svg .bar.copy{fill:var(--sdma)}svg .bar.wait{opacity:.3}
.tw{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:top}
th{font-weight:600;color:var(--muted);vertical-align:bottom;text-align:center}
td small{color:var(--muted);font-size:11.5px}
table.res td:nth-child(-n+2){text-align:left}
table.res th.grp{border-bottom:2px solid var(--line);color:var(--fg)}
table.res tr.gs td{border-top:2px solid var(--line)}
table.sum td{white-space:normal;text-align:left}
table.sum td.ok{color:var(--cu);font-weight:600}
table.sum td.bad{color:var(--bad);font-weight:600}
table.kv td{white-space:normal;text-align:left}
table.kv td:first-child{white-space:nowrap;color:var(--muted);width:1%}
table.kv th{text-align:left}
.tag{padding:1px 6px;border-radius:3px;font-size:12px;color:#fff;white-space:nowrap}
.tag.sdma{background:var(--base)}.tag.cu{background:var(--cu)}
b{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
pre{background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:10px 12px;overflow-x:auto}
pre code{font-size:12px}
"""


def main():
    out = DOC / "a2a-h2d-overlap-MI455X.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
