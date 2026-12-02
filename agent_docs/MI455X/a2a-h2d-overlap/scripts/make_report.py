#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_report.py [DOC_DIR]: write DOC_DIR/a2a-h2d-overlap-MI455X.html, the self-contained report on the MoE EP
all-to-all overlapped with H2D / D2H offload copies on MI455X (why the copies and the all-to-all hold each
other up, the training-scenario results, the test plan), from the logs and JSONL under DOC_DIR/data. The
charts are inline SVG; the page loads nothing."""

import datetime
import html
import json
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


TRAIN = jsonl("train/train.jsonl")
LEAD = jsonl("train/train_lead500.jsonl")
MICRO = jsonl("train/micro.jsonl")
MEGATRON = ("unbound", "group")
SCENARIOS = ("fwd dispatch", "fwd dispatch fp8", "fwd combine", "bwd combine", "bwd dispatch", "1f1b")
SCENARIO_NAMES = {
    "fwd dispatch": "前向 dispatch",
    "fwd dispatch fp8": "前向 dispatch（FP8）",
    "fwd combine": "前向 combine",
    "bwd combine": "反向 combine",
    "bwd dispatch": "反向 dispatch",
    "1f1b": "1F1B（D2H + H2D）",
}
LAYER_A2AS = ("fwd dispatch", "fwd combine", "bwd combine", "bwd dispatch")
CONFIGS = (
    (("unbound", "group"), "不绑定设备 + new_group（Megatron）"),
    (("unbound", "world"), "不绑定设备 + WORLD"),
    (("unbound", "ce"), "不绑定设备 + CE 注册窗口"),
    (("bound", "group"), "绑定设备 + new_group（split）"),
    (("bound", "world"), "绑定设备 + WORLD"),
    (("bound", "ce"), "绑定设备 + CE 注册窗口"),
)


def parse_paths():
    """(comm, pg_init, MiB) -> the all-to-all algorithm RCCL took, from the --path-check logs."""
    paths, key = {}, None
    for pg in ("bound", "unbound"):
        for line in (DATA / f"train/path_{pg}.log").open(errors="replace"):
            m = re.search(r"== path: comm=(\w+) pg_init=(\w+) a2a=(\d+)MiB", line)
            if m:
                key = (m[1], m[2], int(m[3]))
                continue
            m = re.search(r"AlltoAll impl selected: algo (\S+)", line)
            if m and key:
                paths[key] = m[1]
                key = None
    return paths


PATHS = parse_paths()


def algo(r):
    return PATHS.get((r["comm"], r["pg_init"], round(r["a2a_bytes"] / MiB)), "?")


def on_sdma(r):
    return algo(r) in ("CE-Scratch", "CE")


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
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return out


def one(rows, **kw):
    out = pick(rows, **kw)
    assert len(out) == 1, (kw, len(out))
    return out[0]


def train_row(model, tokens, scenario, pg, comm, order):
    return one(TRAIN, model=model, tokens=tokens, scenario=scenario, pg_init=pg, comm=comm, order=order)


###############################################################################
# Formatting
###############################################################################


def clamp(v, lo, hi):
    return min(max(v, lo), hi)


def t_us(v):
    return f"{v / 1000:.1f} ms" if abs(v) >= 1000 else f"{v:.0f} µs"


def plus_us(v):
    return ("+" if v >= 0 else "−") + t_us(abs(v))


def mib(v):
    return f"{v / MiB:.0f} MiB"


def copy_desc(r):
    parts = []
    if r["d2h_bytes"]:
        parts.append(f"D2H {mib(r['d2h_bytes'])}")
    if r["h2d_bytes"]:
        parts.append(f"H2D {mib(r['h2d_bytes'])}")
    return " + ".join(parts)


def stall_cell(v, full=2000.0):
    """A delay cell, red in proportion to the delay up to ``full`` us."""
    a = clamp(v / full, 0, 1) * 0.55 if v > 50 else 0
    style = f' style="background:rgba(224,49,49,{a:.2f})"' if a else ""
    return f"<td{style}>{plus_us(v)}</td>"


def tag(name):
    cls = "sdma" if name in ("CE-Scratch", "CE") else "cu"
    return f'<span class="tag {cls}">{esc(name)}</span>'


def table(head, body, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def legend(series):
    items = "".join(f'<span><i class="sw {cls}"></i>{esc(name)}</span>' for _, name, cls in series)
    return f'<div class="legend">{items}</div>'


###############################################################################
# Charts
###############################################################################


def hbars(rows, series, *, lo, hi, ticks, fmt, label, axis, label_w=200, right=90, bar=11, gap=3, pad=14):
    """Horizontal grouped bars from ``lo``. rows: [(label, {key: (value, text)}, tooltip)]; values past ``hi``
    are cut at the edge."""
    n = len(series)
    row_h = n * bar + (n - 1) * gap + pad
    top, bottom = 6, 44
    H = top + len(rows) * row_h + bottom
    x0, x1 = label_w, W - right
    sx = lambda v: x0 + (clamp(v, lo, hi) - lo) / (hi - lo) * (x1 - x0)
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for t in ticks:
        X = sx(t)
        out.append(
            f'<line class="{"grid zero" if t == lo else "grid"}" x1="{X:.1f}" x2="{X:.1f}" y1="{top}" y2="{H - bottom + 4}"/>'
        )
        out.append(
            f'<text class="tick" x="{X:.1f}" y="{H - bottom + 18}" text-anchor="middle">{esc(fmt(t))}</text>'
        )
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
            if key not in vals:
                continue
            v, txt = vals[key]
            by = y + j * (bar + gap)
            b = sx(v)
            out.append(
                f'<rect class="bar {cls}" x="{x0:.1f}" y="{by:.1f}" width="{max(b - x0, 1.5):.1f}" height="{bar}"/>'
            )
            out.append(
                f'<text class="val" x="{b + 4:.1f}" y="{by + bar / 2:.1f}" dy="0.35em" text-anchor="start">{esc(txt)}</text>'
            )
        out.append("</g>")
    out.append("</svg></div>")
    return "".join(out)


def ms_axis(vmax):
    hi = max(2000, -(-vmax // 2000) * 2000)
    return hi, list(range(0, int(hi) + 1, 2000))


def engine_chart():
    series = (("h2d", "H2D 32 MB", "h2d"), ("d2h", "D2H 32 MB", "d2h"))
    rows = []
    for e in sorted({r["engine"] for r in ENGINES}):
        vals, tips = {}, []
        for d, _, _ in series:
            r = one(ENGINES, engine=e, dir=d)
            vals[d] = (r["rate"], f"{r['rate']}%（排队 {t_us(r['queued'])}）")
            tips.append(
                f"{d.upper()}：单独 {r['alone']} µs，和 all2all 同时 {r['ov']} µs，排队 {r['queued']} µs；all2all {r['a2a_x']:.2f}×"
            )
        name = f"引擎 {e}" + ("（RCCL 在用）" if e in BUSY else "（空闲）")
        rows.append((name, vals, f"{name}：" + "；".join(tips)))
    return legend(series) + hbars(
        rows,
        series,
        lo=0,
        hi=100,
        ticks=[0, 25, 50, 75, 100],
        fmt=lambda v: f"{v:.0f}%",
        label="拷贝放在不同 SDMA 引擎上时的速率",
        axis="和 all2all 同时进行时的拷贝速率（占单独跑的比例，越大越好）",
        label_w=170,
        right=130,
    )


def scenario_chart(model):
    series = (("2048", "每卡 2048 token", "t2k"), ("4096", "每卡 4096 token", "t4k"))
    rows, vmax = [], 0
    for s in SCENARIOS:
        vals, tips = {}, []
        for t, _, _ in series:
            r = train_row(model, int(t), s, *MEGATRON, "copy")
            vmax = max(vmax, r["a2a_delay_us"])
            vals[t] = (r["a2a_delay_us"], f"{plus_us(r['a2a_delay_us'])} · {algo(r)}")
            tips.append(
                f"{t} token：all2all {mib(r['a2a_bytes'])}（{algo(r)}）单独 {r['a2a_us']:.0f} µs，"
                f"{copy_desc(r)} 单独 {r['copy_us']:.0f} µs；同时跑 all2all {r['a2a_ov_us']:.0f} µs（{r['a2a_slow']:.2f}×），"
                f"拷贝 {100 * r['copy_rate']:.0f}%"
            )
        rows.append((SCENARIO_NAMES[s], vals, f"{model} {SCENARIO_NAMES[s]}：" + "；".join(tips)))
    hi, ticks = ms_axis(vmax)
    return legend(series) + hbars(
        rows,
        series,
        lo=0,
        hi=hi,
        ticks=ticks,
        fmt=lambda v: "0" if v == 0 else f"{v / 1000:.0f} ms",
        label=f"{model} 各场景 all2all 多出的时间",
        axis="all2all 比单独跑多出的时间（越小越好）",
        label_w=170,
    )


def config_chart(model, tokens, scenario):
    series = (("copy", "拷贝先下发（Megatron 的顺序）", "copyfirst"), ("a2a", "all2all 先下发", "a2afirst"))
    rows, vmax = [], 0
    for (pg, comm), name in CONFIGS:
        vals, tips = {}, []
        for order, oname, _ in series:
            r = train_row(model, tokens, scenario, pg, comm, order)
            vmax = max(vmax, r["a2a_delay_us"])
            txt = plus_us(r["a2a_delay_us"]) + (f" · {algo(r)}" if order == "copy" else "")
            vals[order] = (r["a2a_delay_us"], txt)
            tips.append(f"{oname}：all2all {r['a2a_slow']:.2f}×，拷贝 {100 * r['copy_rate']:.0f}%")
        rows.append((name, vals, f"{name}（{algo(r)}）：" + "；".join(tips)))
    hi, ticks = ms_axis(vmax)
    return legend(series) + hbars(
        rows,
        series,
        lo=0,
        hi=hi,
        ticks=ticks,
        fmt=lambda v: "0" if v == 0 else f"{v / 1000:.0f} ms",
        label="不同建组方式和下发顺序下 all2all 多出的时间",
        axis="all2all 比单独跑多出的时间（越小越好）",
        label_w=250,
        right=120,
    )


###############################################################################
# Tables
###############################################################################


def path_table():
    sizes = sorted({k[2] for k in PATHS})
    body = []
    for (pg, comm), name in CONFIGS:
        cells = "".join(f"<td>{tag(PATHS.get((comm, pg, s), '?'))}</td>" for s in sizes)
        body.append(f"<tr><td>{esc(name)}</td>{cells}</tr>")
    return table(["通信器"] + [f"单卡 {s} MiB" for s in sizes], body, "path")


def sizes_table():
    body = []
    for model in sorted({r["model"] for r in TRAIN}):
        for tokens in sorted({r["tokens"] for r in TRAIN}):
            r = train_row(model, tokens, "fwd dispatch", *MEGATRON, "copy")
            e = train_row(model, tokens, "fwd combine", *MEGATRON, "copy")
            body.append(
                f"<tr><td>{esc(model)}</td><td>{tokens}</td><td>{mib(r['a2a_bytes'])}</td><td>{mib(r['a2a_bytes'] // 2)}</td>"
                f"<td>{mib(r['d2h_bytes'])}</td><td>{mib(e['d2h_bytes'])}</td></tr>"
            )
    return table(
        [
            "模型",
            "每卡 token",
            "all2all（bf16）",
            "all2all（FP8 dispatch）",
            "attention 侧 offload",
            "expert offload",
        ],
        body,
    )


def results_table():
    body = []
    for model in sorted({r["model"] for r in TRAIN}):
        for tokens in sorted({r["tokens"] for r in TRAIN}):
            for s in SCENARIOS:
                r0 = train_row(model, tokens, s, *MEGATRON, "copy")
                cells = "".join(
                    stall_cell(train_row(model, tokens, s, pg, comm, "copy")["a2a_delay_us"])
                    for (pg, comm), _ in CONFIGS
                )
                body.append(
                    f"<tr><td>{esc(model)} {tokens} · {esc(SCENARIO_NAMES[s])}</td><td>{mib(r0['a2a_bytes'])}</td>"
                    f"<td>{r0['a2a_us']:.0f}</td><td>{esc(copy_desc(r0))}</td><td>{r0['copy_us']:,.0f}</td>{cells}</tr>"
                )
    head = ["场景", "all2all", "单独 µs", "拷贝", "单独 µs"] + [esc(n) for _, n in CONFIGS]
    return table(head, body, "results")


def lead_table():
    body = []
    for r5 in LEAD:
        r0 = train_row(r5["model"], r5["tokens"], r5["scenario"], r5["pg_init"], r5["comm"], "copy")
        body.append(
            f"<tr><td>{esc(SCENARIO_NAMES[r5['scenario']])}</td><td>{esc(copy_desc(r5))}</td><td>{r5['copy_us']:,.0f}</td>"
            f"<td>{plus_us(r0['a2a_delay_us'])}</td><td>{plus_us(r5['a2a_delay_us'])}</td>"
            f"<td>{r5['copy_us'] - r5['a2a_delay_us']:,.0f}</td></tr>"
        )
    m = LEAD[0]
    return (
        table(
            [
                "场景",
                "拷贝",
                "拷贝单独 µs",
                "all2all 晚 20 µs 就绪",
                "all2all 晚 500 µs 就绪",
                "拷贝 − 多出的时间（µs）",
            ],
            body,
        ),
        m,
    )


def controls_table():
    partners = (("world", "WORLD"), ("group", "new_group"), ("d2d", "卡内拷贝"), ("gemm", "bf16 GEMM"))
    body = []
    for amb in sorted({r["a2a_bytes"] for r in MICRO}):
        for d in ("h2d", "both"):
            for cmb in sorted({r["copy_mb"] for r in MICRO}):
                rs = {
                    c: one(MICRO, a2a_bytes=amb, dir=d, copy_mb=cmb, comm=c, order="copy")
                    for c, _ in partners
                }
                r0 = rs["world"]
                cells = "".join(stall_cell(rs[c]["a2a_delay_us"]) for c, _ in partners)
                body.append(
                    f"<tr><td>{mib(amb)}</td><td>{esc(copy_desc(r0))}</td><td>{r0['copy_us']:,.0f}</td>{cells}</tr>"
                )
    head = ["all2all 位置的大小", "拷贝（先下发）", "拷贝单独 µs"] + [f"{n} 多出的时间" for _, n in partners]
    return table(head, body)


###############################################################################
# Page
###############################################################################


def page():
    meg = [r for r in pick(TRAIN, pg_init=MEGATRON[0], comm=MEGATRON[1], order="copy") if on_sdma(r)]
    meg_lo, meg_hi = min(r["a2a_delay_us"] for r in meg), max(r["a2a_delay_us"] for r in meg)
    dsv3 = [train_row("DeepSeek-V3", 2048, s, *MEGATRON, "copy")["a2a_delay_us"] for s in LAYER_A2AS]
    fp8 = train_row("DeepSeek-V3", 4096, "fwd dispatch fp8", *MEGATRON, "copy")
    direct = [r for r in TRAIN if algo(r) == "Direct"]
    direct_x = max(r["a2a_slow"] for r in direct)
    direct_copy = min(r["copy_rate"] for r in direct)
    a2a_first = pick(TRAIN, order="a2a")
    af_x, af_us = max(r["a2a_slow"] for r in a2a_first), max(r["a2a_delay_us"] for r in a2a_first)
    af_copy = min(r["copy_rate"] for r in a2a_first)
    sdma_first = [r for r in pick(TRAIN, order="copy") if on_sdma(r)]
    ratio = [r["a2a_delay_us"] / r["copy_us"] for r in sdma_first]
    busy_rates = [r["rate"] for r in ENGINES if r["engine"] in BUSY]
    free_rows = [r for r in ENGINES if r["engine"] not in BUSY]
    free_rate = min(r["rate"] for r in free_rows)
    free_x = max(r["a2a_x"] for r in free_rows)
    n_a2a, a2a_mb, a2a_us = ENGINE_A2A
    batch, assigned = hip_log_lines()
    lead_tab, lead_row = lead_table()
    ctrl = [r for r in MICRO if r["comm"] in ("d2d", "gemm") and r["order"] == "copy"]
    ctrl_us = max(r["a2a_delay_us"] for r in ctrl)
    today = datetime.date.today().isoformat()
    engines_free = ENGINES[0]["free"]

    cards = [
        (
            "Megatron 顺序下 all2all 被卡住",
            f"+{meg_lo / 1000:.1f}–{meg_hi / 1000:.1f} ms",
            f"每次 all2all；EP 组走 CE-Scratch（单卡 ≤ 256 MiB），offload 拷贝先下发<br>多出的时间是拷贝耗时的 {min(ratio):.2f}–{max(ratio):.2f} 倍",
        ),
        (
            "all2all 走 Direct（CU kernel）",
            f"≤ {direct_x:.2f}×",
            f"单卡 448 MiB，或从绑定设备的 WORLD split 出的组<br>拷贝保留 ≥ {100 * direct_copy:.0f}%",
        ),
        (
            "拷贝放到空闲 SDMA 引擎",
            f"{free_rate}–100%",
            f"引擎 {', '.join(str(r['engine']) for r in pick(free_rows, dir='h2d'))} 上拷贝满速，all2all ≤ {free_x:.2f}×<br>"
            f"引擎 {'/'.join(map(str, BUSY))} 上只剩 {min(busy_rates)}–{max(busy_rates)}%",
        ),
        (
            "DeepSeek-V3 每层上限",
            f"≈ {sum(dsv3) / 1000:.0f} ms",
            "每卡 2048 token，offload core_attn / attn_proj / expert_fc1<br>每层每个 micro-batch 4 次 all2all 合计",
        ),
    ]
    cards_html = "".join(
        f'<div class="card"><b>{esc(t)}</b><span class="big">{esc(big)}</span><span>{sub}</span></div>'
        for t, big, sub in cards
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：MoE EP all2all 与 H2D/D2H 重叠</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>MI455X：MoE EP all2all 与 H2D/D2H 重叠——根因与训练场景测试</h1>
<p class="sub">4 × MI455X（gfx1250），单 tray，ROCm 10.3、RCCL 2.32.3（镜像 <code>amdprimus/amdprimus:tas-20261201</code>）。bench 是 <code>benchmark/ops/training/bench_a2a_h2d_overlap.py</code>，数据在 <code>agent_docs/MI455X/a2a-h2d-overlap/data</code>，给客户的测试方案见 <a href="test-plan.md"><code>test-plan.md</code></a>。报告由 <code>scripts/make_report.py</code> 生成于 {today}。</p>
<nav><a href="#tldr">结论</a><a href="#cause">根因</a><a href="#evidence">验证</a><a href="#train">训练场景结果</a><a href="#plan">测试方案</a><a href="#repro">复现</a></nav>

<h2 id="tldr">结论</h2>
<div class="cards">{cards_html}</div>
<ul>
<li><b>拷贝和 all2all 用了同一个 SDMA 引擎。</b>在 gfx1250 上，通信器初始化了 DDA fabric 后，单卡 ≤ 256 MiB 的 all2all 走 CE-Scratch：一次 <code>hipMemcpyBatchAsync</code>，每个 peer 一路，落在 SDMA 引擎 {"–".join(map(str, (BUSY[0], BUSY[-1])))}。HIP 把 <code>hipMemcpyAsync</code> 的 H2D/D2H 一律分到引擎 0，即使 ROCr 报告这几个引擎正忙（空闲掩码 <code>{engines_free}</code>）。</li>
<li><b>同一个引擎按主机下发顺序执行。</b>ROCr 把拷贝对前序工作的等待写进引擎的命令环，先下发的命令即使还在等依赖，也会挡住后面的命令。所以谁先下发谁满速，另一个要等它做完。</li>
<li><b>Megatron 的顺序是拷贝先下发，被卡住的是关键路径上的 all2all。</b>细粒度激活 offload 在模块结束时提交 D2H，在 backward 前提前提交 H2D reload，都早于下一次 all2all。DeepSeek-V3 每卡 2048 token 时每次 all2all 多 {min(dsv3) / 1000:.1f}–{max(dsv3) / 1000:.1f} ms，每卡 4096 token 的 FP8 dispatch 多 {fp8["a2a_delay_us"] / 1000:.1f} ms。all2all 晚就绪多少，多出的时间就少多少：它等的是就绪那一刻拷贝还剩下的部分。</li>
<li><b>Megatron 的建组方式正好落在 CE-Scratch 上。</b><code>init_process_group</code> 不传 <code>device_id</code>，EP 组用 <code>new_group</code> 单独初始化通信器，同样会初始化 DDA fabric。传了 <code>device_id</code> 后 <code>new_group</code> 从 WORLD split，走 Direct，不受影响。单卡超过 256 MiB 时所有组都走 Direct。</li>
<li><b>不是硬件带宽争用。</b>用 HSA 接口把拷贝放到空闲引擎上，拷贝和 all2all 都满速；把 all2all 换成卡内拷贝或 GEMM，先下发的拷贝也不会卡住它（多出 ≤ {ctrl_us:.0f} µs）。</li>
<li><b>all2all 先下发时，影响上限是一次 all2all 的耗时。</b>训练场景里 all2all ≤ {af_x:.2f}×（多出 ≤ {af_us:.0f} µs），拷贝保留 {100 * af_copy:.0f}–100%。</li>
<li><b>更正之前的结论。</b>之前的 bench 总是先下发 all2all，所以看到的是拷贝变慢（拷贝越短越明显，最低 18%），当时归因于共享的 IO 通路，这个结论是错的。</li>
</ul>

<h2 id="cause">根因</h2>
<h3>1. all2all 走哪条实现</h3>
<p>用 bench 的 <code>--path-check</code> 加 <code>NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL</code>，看 RCCL 打印的 <code>AlltoAll impl selected</code>。<span class="tag sdma">CE-Scratch</span> / <span class="tag sdma">CE</span> 用 SDMA 引擎搬数据，<span class="tag cu">Direct</span> 用 CU kernel。</p>
{path_table()}
<p class="note">256 MiB 是 DDA fabric scratch 的默认大小（日志 <code>ncclDdaFabricCommInit: ... scratch 268435456 bytes</code>，可用 <code>RCCL_DDA_FABRIC_BUFFER_SIZE</code> 修改）。CE 注册窗口是 <code>NCCL_CTA_POLICY_ZERO</code> 的通信器加 <code>ncclCommWindowRegister</code> 注册的 buffer。</p>
<h3>2. HIP 给拷贝分配的引擎</h3>
<p>8 × 256 MB 的 all2all（WORLD，CE-Scratch）运行时，<code>AMD_LOG_LEVEL=4</code> 的日志：RCCL 每次 all2all 是一个 3 路 P2P 的 batch；之后的 H2D 被分到引擎 0（<code>mask=0x1</code>），HIP 只排除自己已分配的引擎（<code>allocated_mask=0x0</code>），不看 ROCr 报告的忙闲。</p>
<pre><code>{esc(chr(10).join(batch))}
{esc(assigned or "")}</code></pre>
<h3>3. 同一引擎按主机下发顺序执行</h3>
<p>ROCr 的 SDMA 拷贝命令前面是对依赖信号的等待包，和拷贝一起放进引擎的命令环。引擎按环里的顺序执行，排在前面的命令在等依赖或在拷贝时，后面的命令都不动。所以先后顺序由主机下发顺序决定，而不是由 GPU 上谁先就绪决定：同样的 GPU 时序，只改主机下发顺序，结果就反过来。bench 的 <code>--orders</code> 就是按主机下发顺序定义的。</p>

<h2 id="evidence">验证</h2>
<h3>显式指定拷贝的引擎</h3>
<p>先下发 {n_a2a} 次背靠背的 {a2a_mb} MB all2all（WORLD，CE-Scratch，单独 {a2a_us} µs），再用 <code>hsa_amd_memory_async_copy_on_engine</code> 把 32 MB 的 H2D 或 D2H 放到指定引擎。拷贝时间从下发算到 DMA 结束，排队是下发到 DMA 开始的时间。</p>
{engine_chart()}
<p class="note">引擎 {"/".join(map(str, BUSY))} 上拷贝要排在全部 all2all 的 batch 后面；空闲引擎上排队约 10 µs，all2all 也不变慢。拷贝运行时 ROCr 报告的空闲引擎掩码是 <code>{engines_free}</code>。</p>
<h3>对照：all2all 换成卡内拷贝或 GEMM</h3>
<p>拷贝先下发，all2all 的位置分别放 WORLD all2all、<code>new_group</code> all2all（都是 CE-Scratch）、同样大小的卡内拷贝、bf16 GEMM（不绑定设备）。只有 all2all 被卡住。</p>
{controls_table()}
<h3>all2all 晚就绪时</h3>
<p>{esc(lead_row["model"])} 每卡 {lead_row["tokens"]} token，Megatron 建组方式，拷贝先下发，all2all 在 GPU 上晚 500 µs 就绪（模拟拷贝下发后、all2all 之前的计算）。多出的时间正好少了约 500 µs。</p>
{lead_tab}

<h2 id="train">训练场景结果</h2>
<p>按一层 MoE 构造：每卡每个 micro-batch 有 N 个 token，EP = 4，按 Megatron 细粒度激活 offload 的时序安排拷贝（offload <code>core_attn</code>、<code>attn_proj</code>、<code>expert_fc1</code>，每个模块的 bf16 输入前向 D2H、反向前 H2D reload）。all2all 字节数 = token × topk × hidden × 2（均衡路由）。</p>
<div class="tw"><table class="path"><thead><tr><th>场景</th><th>all2all</th><th>同时进行的拷贝</th></tr></thead><tbody>
<tr><td>前向 dispatch</td><td>dispatch</td><td>D2H：dispatch 之前提交的 attention 侧模块（core_attn、attn_proj）</td></tr>
<tr><td>前向 dispatch（FP8）</td><td>FP8 dispatch（字节减半）</td><td>同上</td></tr>
<tr><td>前向 combine</td><td>combine</td><td>D2H：expert_fc1</td></tr>
<tr><td>反向 combine</td><td>combine 的反向</td><td>H2D：reload expert_fc1</td></tr>
<tr><td>反向 dispatch</td><td>dispatch 的反向</td><td>H2D：reload attention 侧模块</td></tr>
<tr><td>1F1B（D2H + H2D）</td><td>all2all</td><td>一个 micro-batch 的 expert D2H，加另一个 micro-batch 的 expert H2D（EP all2all overlap）</td></tr>
</tbody></table></div>
{sizes_table()}
<h3>Megatron 建组方式、拷贝先下发</h3>
<p>每卡 2048 token 时 all2all 是 224 MiB，走 CE-Scratch，每次都要等拷贝做完；4096 token 时 448 MiB，走 Direct，基本不受影响，但 FP8 dispatch 又回到 224 MiB，多出的时间最大。</p>
<h3>DeepSeek-V3</h3>
{scenario_chart("DeepSeek-V3")}
<h3>Kimi-K2</h3>
{scenario_chart("Kimi-K2")}
<h3>建组方式和下发顺序：DeepSeek-V3 每卡 2048 token 前向 dispatch</h3>
{config_chart("DeepSeek-V3", 2048, "fwd dispatch")}
<p class="note">CE 注册窗口在所有大小下都走 SDMA，拷贝先下发时同样被卡住；all2all 先下发时各配置都 ≤ {af_x:.2f}×。</p>
<h3>全部场景：拷贝先下发时 all2all 多出的时间</h3>
{results_table()}
<p class="note">all2all 和拷贝的单独耗时取自 Megatron 建组方式。all2all 先下发时：all2all ≤ {af_x:.2f}×（多出 ≤ {af_us:.0f} µs），拷贝保留 {100 * af_copy:.0f}–100%。原始数据在 <code>data/train/train.jsonl</code>。</p>
<p><b>折算到训练 step：</b>DeepSeek-V3 每卡 2048 token，每层每个 micro-batch 的 4 次 all2all（前向 dispatch / combine，反向 combine / dispatch）合计最多多出 {sum(dsv3) / 1000:.1f} ms。实际要减去拷贝下发后、all2all 就绪前的那段计算时间，再乘以层数和 micro-batch 数。</p>

<h2 id="plan">测试方案</h2>
<p>完整内容和命令见 <a href="test-plan.md"><code>test-plan.md</code></a>。结构沿用 RCCL + GEMM 重叠的训练场景方案：每个点测两边单独跑和同时跑，报告 all2all 多出的时间、拷贝保留的速率和被藏住的比例。</p>
<div class="tw"><table class="path"><thead><tr><th>阶段</th><th>内容</th><th>时长</th></tr></thead><tbody>
<tr><td>0 环境和路径确认（必做）</td><td>记录版本、<code>init_process_group</code> 是否传 <code>device_id</code>、EP 组怎么建；<code>--path-check</code> 查 all2all 的实现，<code>AMD_LOG_LEVEL=3</code> 查拷贝的引擎；在真实训练里确认 EP all2all 的 <code>impl selected</code></td><td>约 10 分钟</td></tr>
<tr><td>1 基线和合成矩阵</td><td>all2all 32–256 MiB × 拷贝 16–256 MiB × 方向 × 通信器 × 下发顺序；卡内拷贝和 GEMM 作对照</td><td>约 10 分钟</td></tr>
<tr><td>2 训练场景（核心）</td><td>上面 6 个场景，换成客户的模型、每卡 token 数、offload 模块和 EP 大小；扫建组方式、通信器、下发顺序和 all2all 就绪时间（<code>--lead-us</code>）</td><td>每种配置约 1 分钟</td></tr>
<tr><td>3 真实训练验证</td><td>关 offload / 开 offload / 开 offload 且 EP all2all 走 Direct 三组，比较 step time，抓 trace 看每层 all2all 的耗时</td><td>按训练规模</td></tr>
<tr><td>4 8 卡和跨 tray（可选）</td><td>EP = 8 重复阶段 2 的关键点和阶段 3</td><td>—</td></tr>
</tbody></table></div>
<p>判定：all2all 多出的时间小于单独耗时的 5%、拷贝保留 ≥ 90% 为重叠正常；拷贝先下发时多出的时间约等于拷贝剩余时间、且 <code>impl selected</code> 为 CE-Scratch 或 CE，就是本报告的情况。需要客户提供模型配置、每卡 token 数、并行方式、offload 模块、训练框架和建组方式、ROCm / RCCL / torch 版本和关闭 offload 时的 step time。</p>

<h2 id="repro">复现</h2>
<p class="note">所有 GPU 运行都通过 gpulock 排队。在仓库根目录执行。</p>
<pre><code>B=benchmark/ops/training/bench_a2a_h2d_overlap.py
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL torchrun --nproc_per_node 4 $B --cases train --path-check --pg-init unbound
for pg in unbound bound; do
  torchrun --nproc_per_node 4 $B --cases train --pg-init $pg --out train.jsonl
done
torchrun --nproc_per_node 4 $B --cases train --pg-init unbound --comm group --models DeepSeek-V3 \\
  --tokens 2048 --orders copy --lead-us 500 --out train_lead500.jsonl
torchrun --nproc_per_node 4 $B --cases micro --pg-init unbound --comm world,group,d2d,gemm \\
  --a2a-mb 64,256 --copy-mb 16,256 --dirs h2d,both --orders copy,a2a --out micro.jsonl
torchrun --nproc_per_node 4 agent_docs/MI455X/a2a-h2d-overlap/scripts/probe_hsa_engine.py --engines 0,1,2,3,8,15
python3 agent_docs/MI455X/a2a-h2d-overlap/scripts/make_report.py</code></pre>
</main>
</body>
</html>
"""


CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--soft:rgba(127,127,127,.08);--sdma:#1971c2;--cu:#2f9e44;--base:#e8590c;--gray:#8c959f;--flag:#74c0fc}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d;--sdma:#58a6ff;--cu:#56d364;--base:#ff8a3d;--gray:#8b949e;--flag:#1f6feb}}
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
.card span{color:var(--muted);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:6px 0 4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.h2d,.sw.t4k,.sw.a2afirst{background:var(--sdma)}.sw.d2h{background:var(--cu)}.sw.t2k,.sw.copyfirst{background:var(--base)}
.cw{overflow-x:auto;margin:4px 0 6px}
svg.chart{width:100%;min-width:640px;height:auto;display:block}
svg text{fill:var(--fg);font-size:12px}
svg .tick{fill:var(--muted);font-size:11px}
svg .val{fill:var(--muted);font-size:10.5px}
svg .grid{stroke:var(--line);stroke-width:1}
svg .grid.zero{stroke:var(--muted)}
svg .hit{fill:transparent}
svg g:hover .hit{fill:var(--soft)}
svg .bar.h2d,svg .bar.t4k,svg .bar.a2afirst{fill:var(--sdma)}svg .bar.d2h{fill:var(--cu)}svg .bar.t2k,svg .bar.copyfirst{fill:var(--base)}
.tw{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:top}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--muted);vertical-align:bottom}
table.path td,table.path th{white-space:normal;text-align:left}
table.results th{white-space:normal;min-width:72px}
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
