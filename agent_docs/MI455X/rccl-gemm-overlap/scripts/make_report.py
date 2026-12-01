#!/usr/bin/env python3
"""make_report.py [DOC_DIR]: write DOC_DIR/report.html, the self-contained report of the RCCL + GEMM
overlap runs (how much of the communication the overlap hides, and what it costs the GEMM), from the
runs' ov.jsonl under DOC_DIR/data. The charts are inline SVG; the page loads nothing."""

import collections
import datetime
import html
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if len(sys.argv) > 1:
    DOC = Path(sys.argv[1])
elif (HERE.parent / "data").is_dir():
    DOC = HERE.parent
else:
    DOC = Path.home() / "Turbo/agent_docs/MI455X/rccl-gemm-overlap"
RUNS = ("full_micro", "full_scen", "ce2", "ce3", "ce4", "knobs_rep")
SIZES = (4, 16, 64, 256, 1024)
COLLS = {"ag": "AllGather", "rs": "ReduceScatter", "ar": "AllReduce", "a2a": "AllToAll"}
W = 760
esc = html.escape


def load(run):
    p = DOC / "data" / run / "ov.jsonl"
    return [json.loads(line) for line in p.open()] if p.exists() else []


DATA = {run: load(run) for run in RUNS}
TRACE_RUNS = ("prof3", "prof2")


def load_trace(run):
    p = DOC / "data" / run / "trace_gemm.json"
    return [dict(b, run=run) for b in json.loads(p.read_text())] if p.exists() else []


TRACE = [b for run in TRACE_RUNS for b in load_trace(run)]
TRACE_ROWS = {run: load(run) for run in TRACE_RUNS}


def med(values):
    values = [v for v in values if v is not None and v == v]
    return statistics.median(values) if values else None


def pct(v):
    return "—" if v is None else f"{round(v * 100)}%"


def signed(v):
    return "—" if v is None else f"{round(v, 2) + 0.0:+.0%}"


def x2(v):
    return "—" if v is None else f"{v:.2f}"


def xf(v):
    return "—" if v is None else f"{v:.2f}×"


def us(v):
    return "—" if v is None else f"{v:,.0f}"


def size_name(mb):
    return f"{mb // 1024}GB" if mb >= 1024 else f"{mb}MB"


def nodda(r):
    return r["env"].get("RCCL_DDA_ENABLE") == "0"


def clamp(v, lo, hi):
    return min(max(v, lo), hi)


###############################################################################
# Data
###############################################################################

SCENARIOS = [
    ("TP 反向（Llama-2-70B，tp=4，seq 8192）", [
        ("TP qkv dgrad ‖ AG", "tp", "Llama-2-70B tp=4 seq=8192 bwd qkv AG(x) || dgrad", "ce4", "ce4"),
        ("TP qkv wgrad ‖ RS", "tp", "Llama-2-70B tp=4 seq=8192 bwd qkv RS(dx) || wgrad", "ce4", "ce4"),
        ("TP gate_up dgrad ‖ AG", "tp", "Llama-2-70B tp=4 seq=8192 bwd gate_up AG(x) || dgrad", "ce4", "ce4"),
        ("TP gate_up wgrad ‖ RS", "tp", "Llama-2-70B tp=4 seq=8192 bwd gate_up RS(dx) || wgrad", "ce4", "ce4"),
    ]),
    ("FSDP（Llama-2-70B，fsdp=4，8192 tokens）", [
        ("FSDP 前向 ‖ AG", "fsdp", "Llama-2-70B fsdp=4 tokens=8192 fwd: param AG || GEMMs", "full_scen", "ce2"),
        ("FSDP 反向 ‖ RS", "fsdp", "Llama-2-70B fsdp=4 tokens=8192 bwd: grad RS || GEMMs", "full_scen", "ce2"),
    ]),
    ("DDP（Llama-3.1-8B，ddp=4，8192 tokens）", [
        ("DDP ‖ AR 17×25MB", "ddp", "Llama-3.1-8B ddp=4 tokens=8192 bwd: 17x25MB AR || GEMMs", "full_scen", "ce2"),
        ("DDP ‖ AR 5×100MB", "ddp", "Llama-3.1-8B ddp=4 tokens=8192 bwd: 5x100MB AR || GEMMs", "full_scen", "ce2"),
    ]),
    ("MoE（ep=4，4096 tokens）", [
        ("MoE DSV3 前向 ‖ A2A", "moe", "DeepSeek-V3 ep=4 tokens=4096 fwd: dispatch A2A || experts", "full_scen", "ce2"),
        ("MoE DSV3 反向 ‖ A2A", "moe", "DeepSeek-V3 ep=4 tokens=4096 bwd: A2A || experts dgrad+wgrad", "full_scen", "ce2"),
        ("MoE Kimi 前向 ‖ A2A", "moe", "Kimi-K2 ep=4 tokens=4096 fwd: dispatch A2A || experts", "full_scen", "ce3"),
        ("MoE Kimi 反向 ‖ A2A", "moe", "Kimi-K2 ep=4 tokens=4096 bwd: A2A || experts dgrad+wgrad", "full_scen", "ce3"),
    ]),
    ("MLA（Ulysses=4，seq 32768）", [
        ("MLA DSV3 前向 ‖ AG", "mla", "deepseek-v3 ulysses=4 seq=32768 fwd AG-GEMM", "ce4", "ce4"),
        ("MLA DSV3 dgrad ‖ RS", "mla", "deepseek-v3 ulysses=4 seq=32768 bwd dgrad", "ce4", "ce4"),
        ("MLA DSV3 d+wgrad ‖ RS", "mla", "deepseek-v3 ulysses=4 seq=32768 bwd dgrad + wgrad", "ce4", "ce4"),
        ("MLA Kimi 前向 ‖ AG", "mla", "kimi-k2 ulysses=4 seq=32768 fwd AG-GEMM", "ce4", "ce4"),
        ("MLA Kimi dgrad ‖ RS", "mla", "kimi-k2 ulysses=4 seq=32768 bwd dgrad", "ce4", "ce4"),
        ("MLA Kimi d+wgrad ‖ RS", "mla", "kimi-k2 ulysses=4 seq=32768 bwd dgrad + wgrad", "ce4", "ce4"),
    ]),
]
DEEPEP = [
    f"{model} ep=4 tokens=4096 {op} {cus}CU || experts"
    for model in ("DeepSeek-V3", "Kimi-K2")
    for cus in (32, 64)
    for op in ("fwd: DeepEP dispatch", "bwd: DeepEP combine")
]


def pair(run, case, name, variant):
    for r in DATA[run]:
        if (
            r["case"] == case
            and r["name"] == name
            and r.get("variant") == variant
            and r.get("lead") == "none"
            and "ov" in r
            and not nodda(r)
        ):
            return r
    return None


def gemm_flops(r):
    if "TFLOPS@ov" in r:
        return r["TFLOPS@ov"] * r["gemm@ov"] * 1e6
    # MLA latent up-projection (bench_ag_gemm / bench_gemm_rs, mbs 1): forward and dgrad have the same
    # FLOPs, wgrad doubles them
    seq = int(re.search(r"seq=(\d+)", r["name"]).group(1))
    hl = (128 if r["name"].startswith("deepseek") else 64) // r["ranks"]
    f = 2 * seq * hl * (1536 * (128 + 64) + 512 * (128 + 128))
    return 2 * f if "wgrad" in r["name"] else f


def metrics(r):
    if r is None:
        return None
    serial = r["gemm"] + r["comm"]
    flops = gemm_flops(r)
    return dict(
        gemm=r["gemm"],
        comm=r["comm"],
        comm_v=r["comm_v"],
        ov=r["ov"],
        serial=serial,
        speedup=r["speedup"],
        ideal=serial / max(r["gemm"], r["comm"]),
        hidden=r["hidden"],
        keep=r["gemm_v"] / r["gemm@ov"],
        slow=r["comm@ov"] / r["comm_v"],
        tflops=flops / r["gemm@ov"] / 1e6,
        tflops_alone=flops / r["gemm_v"] / 1e6,
    )


SCEN = [
    (group, [(label, metrics(pair(rd, case, name, "default")), metrics(pair(rc, case, name, "ce"))) for label, case, name, rd, rc in items])
    for group, items in SCENARIOS
]
SCEN_FLAT = [row for _, rows in SCEN for row in rows]

SYN = {
    "default": [r for r in DATA["full_micro"] if r["case"] == "synthetic" and r["variant"] == "default"],
    "ce": [r for r in DATA["ce4"] if r["case"] == "synthetic" and r["variant"] == "ce" and not nodda(r)],
}
SYN_NODDA = [r for r in DATA["ce4"] if r["case"] == "synthetic" and nodda(r)]


def syn_value(r, key):
    return {
        "hidden": r["hidden"],
        "speedup": r["speedup"],
        "keep": r["gemm_v"] / r["gemm@ov"],
        "slow": r["comm@ov"] / r["comm_v"],
    }[key]


def syn_rows(variant, coll, size=None, lead="none", ratio=None):
    return [
        r
        for r in SYN[variant]
        if r["coll"] == coll
        and r["lead"] == lead
        and (size is None or r["size_mb"] == size)
        and (ratio is None or r["ratio_target"] == ratio)
    ]


def syn_med(variant, coll, key, **kw):
    return med([syn_value(r, key) for r in syn_rows(variant, coll, **kw)])


###############################################################################
# SVG charts
###############################################################################

SERIES3 = [("alone", "无通信", "alone"), ("default", "同时跑默认 RCCL", "default"), ("ce", "同时跑 ce（SDMA）", "ce")]
SERIES2 = SERIES3[1:]


def legend(series):
    items = "".join(f'<span><i class="sw {cls}"></i>{esc(name)}</span>' for _, name, cls in series)
    return f'<div class="legend">{items}</div>'


def hbars(rows, series, *, lo, hi, ticks, fmt, label, axis, label_w=190, bar=11, gap=3, pad=14):
    """Horizontal grouped bars. rows: [(label, {key: value}, tooltip)]; values past [lo, hi] are cut at
    the edge and labelled with their value."""
    n = len(series)
    row_h = n * bar + (n - 1) * gap + pad
    top, bottom = 6, 44
    H = top + len(rows) * row_h + bottom
    x0, x1 = label_w, W - 64
    sx = lambda v: x0 + (clamp(v, lo, hi) - lo) / (hi - lo) * (x1 - x0)
    zero = sx(0 if lo <= 0 <= hi else lo)
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for t in ticks:
        X = sx(t)
        cls = "grid zero" if t == 0 else "grid"
        out.append(f'<line class="{cls}" x1="{X:.1f}" x2="{X:.1f}" y1="{top}" y2="{H - bottom + 4}"/>')
        out.append(f'<text class="tick" x="{X:.1f}" y="{H - bottom + 18}" text-anchor="middle">{esc(fmt(t))}</text>')
    out.append(f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 6}" text-anchor="middle">{esc(axis)}</text>')
    for i, (name, vals, tip) in enumerate(rows):
        y = top + i * row_h + pad / 2
        out.append(f'<g><title>{esc(tip)}</title>')
        out.append(f'<rect class="hit" x="0" y="{y - pad / 2:.1f}" width="{W}" height="{row_h}"/>')
        out.append(
            f'<text class="rowlabel" x="{label_w - 10}" y="{y + (row_h - pad) / 2:.1f}" dy="0.35em" text-anchor="end">{esc(name)}</text>'
        )
        for j, (key, _, cls) in enumerate(series):
            v = vals.get(key)
            if v is None:
                continue
            by = y + j * (bar + gap)
            a, b = sorted((zero, sx(v)))
            out.append(f'<rect class="bar {cls}" x="{a:.1f}" y="{by:.1f}" width="{max(b - a, 1.5):.1f}" height="{bar}"/>')
            txt = fmt(v) + (" ‹" if v < lo else " ›" if v > hi else "")
            if v >= 0 or a - 6 - 6.5 * len(txt) < x0:
                tx, anchor = (b + 4 if v >= 0 else zero + 4), "start"
            else:
                tx, anchor = a - 4, "end"
            out.append(
                f'<text class="val" x="{tx:.1f}" y="{by + bar / 2:.1f}" dy="0.35em" text-anchor="{anchor}">{esc(txt)}</text>'
            )
        out.append("</g>")
    out.append("</svg></div>")
    return "".join(out)


def vpanels(panels, series, *, lo, hi, ticks, fmt, label, cols=2, ph=230):
    """Small multiples of vertical grouped bars. panels: [(title, cats, {cat: {key: v}}, {cat: tooltip})]."""
    pw = W / cols
    H = -(-len(panels) // cols) * ph
    n = len(series)
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for i, (title, cats, vals, tips) in enumerate(panels):
        ox, oy = (i % cols) * pw, (i // cols) * ph
        left, right, top, bottom = ox + 48, ox + pw - 14, oy + 30, oy + ph - 38
        sy = lambda v: bottom - (clamp(v, lo, hi) - lo) / (hi - lo) * (bottom - top)
        out.append(f'<text class="ptitle" x="{left}" y="{oy + 16}">{esc(title)}</text>')
        for t in ticks:
            Y = sy(t)
            cls = "grid zero" if t == 0 else "grid"
            out.append(f'<line class="{cls}" x1="{left}" x2="{right}" y1="{Y:.1f}" y2="{Y:.1f}"/>')
            out.append(f'<text class="tick" x="{left - 6}" y="{Y:.1f}" dy="0.35em" text-anchor="end">{esc(fmt(t))}</text>')
        bw = (right - left) / len(cats)
        cluster = min(bw * 0.7, n * 16 + (n - 1) * 2)
        bar = (cluster - (n - 1) * 2) / n
        base = sy(0 if lo <= 0 <= hi else lo)
        for k, cat in enumerate(cats):
            cx = left + bw * (k + 0.5)
            out.append(f'<g><title>{esc(tips.get(cat, ""))}</title>')
            out.append(f'<rect class="hit" x="{left + bw * k:.1f}" y="{top}" width="{bw:.1f}" height="{bottom - top}"/>')
            for j, (key, _, cls) in enumerate(series):
                v = vals.get(cat, {}).get(key)
                if v is None:
                    continue
                x = cx - cluster / 2 + j * (bar + 2)
                y1, y2 = sorted((base, sy(v)))
                out.append(f'<rect class="bar {cls}" x="{x:.1f}" y="{y1:.1f}" width="{bar:.1f}" height="{max(y2 - y1, 1.5):.1f}"/>')
            out.append("</g>")
            out.append(f'<text class="tick" x="{cx:.1f}" y="{bottom + 16}" text-anchor="middle">{esc(size_name(cat))}</text>')
    out.append("</svg></div>")
    return "".join(out)


###############################################################################
# Tables
###############################################################################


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


def scenario_table():
    head = [
        "场景",
        "GEMM 单独 µs",
        "通信单独 µs<br>默认 / ce",
        "串行 µs",
        "重叠 µs<br>默认 / ce",
        "加速比<br>默认 / ce",
        "理想",
        "重叠率<br>默认 / ce",
        "GEMM 保留<br>默认 / ce",
        "通信变慢<br>默认 / ce",
    ]
    body = []
    for group, rows in SCEN:
        body.append(f'<tr class="grp"><td colspan="{len(head)}">{esc(group)}</td></tr>')
        for label, d, c in rows:
            body.append(
                "<tr>"
                f"<td>{esc(label)}</td><td>{us(d['gemm'])}</td><td>{us(d['comm'])} / {us(c['comm_v'])}</td>"
                f"<td>{us(d['serial'])}</td><td>{us(d['ov'])} / {us(c['ov'])}</td>"
                f"<td>{x2(d['speedup'])} / {x2(c['speedup'])}</td><td>{x2(d['ideal'])}</td>"
                f"<td><span{heat(d['hidden'])}>{pct(d['hidden'])}</span> / <span{heat(c['hidden'])}>{pct(c['hidden'])}</span></td>"
                f"<td><span{heat(d['keep'] - 1, 0.4)}>{pct(d['keep'])}</span> / <span{heat(c['keep'] - 1, 0.4)}>{pct(c['keep'])}</span></td>"
                f"<td>{x2(d['slow'])}× / {x2(c['slow'])}×</td>"
                "</tr>"
            )
    return table(head, body, "scen")


def deepep_table():
    head = ["场景", "通信 CU 数", "GEMM 单独 µs", "通信单独 µs", "重叠 µs", "加速比", "理想", "重叠率", "GEMM 保留"]
    body = []
    for name in DEEPEP:
        m = metrics(pair("full_scen", "moe", name, "default"))
        if m is None:
            continue
        model, op = name.split(" ep=")[0], ("前向 dispatch" if "dispatch" in name else "反向 combine")
        cus = re.search(r"(\d+)CU", name).group(1)
        body.append(
            f"<tr><td>{esc(model)} {op}</td><td>{cus}</td><td>{us(m['gemm'])}</td><td>{us(m['comm'])}</td>"
            f"<td>{us(m['ov'])}</td><td>{x2(m['speedup'])}</td><td>{x2(m['ideal'])}</td>"
            f"<td><span{heat(m['hidden'])}>{pct(m['hidden'])}</span></td><td>{pct(m['keep'])}</td></tr>"
        )
    return table(head, body)


def synthetic_heat_table():
    head = ["集合通信", "通信方式", "GEMM / 通信"] + [size_name(s) for s in SIZES]
    body = []
    for coll, cname in COLLS.items():
        for variant, vname in (("default", "默认"), ("ce", "ce")):
            for ratio in (0.5, 1.0, 2.0):
                cells = []
                for size in SIZES:
                    rs = syn_rows(variant, coll, size=size, ratio=ratio)
                    if not rs:
                        cells.append("<td>—</td>")
                        continue
                    r = rs[0]
                    tip = (
                        f"加速比 {r['speedup']:.2f}，重叠 {r['ov']:,.0f} µs，串行 {r['gemm'] + r['comm']:,.0f} µs，"
                        f"GEMM 保留 {syn_value(r, 'keep') * 100:.0f}%，通信变慢 {syn_value(r, 'slow'):.2f}×，"
                        f"实际 GEMM/通信 {r['ratio']:.2f}"
                    )
                    cells.append(f'<td title="{esc(tip)}"{heat(r["hidden"])}>{pct(r["hidden"])}</td>')
                if all(c == "<td>—</td>" for c in cells):
                    continue
                body.append(f"<tr><td>{cname}</td><td>{vname}</td><td>{ratio:g}×</td>{''.join(cells)}</tr>")
    return table(head, body, "heat")


def lead_table():
    leads = (("none", "同时启动"), ("gemm", "GEMM 先发"), ("comm", "通信先发"))
    head = ["集合通信", "通信方式"] + [f"{n}<br>加速比 / 重叠率" for _, n in leads]
    body = []
    for coll, cname in COLLS.items():
        for variant, vname in (("default", "默认"), ("ce", "ce")):
            if not syn_rows(variant, coll):
                continue
            cells = "".join(
                f"<td>{x2(syn_med(variant, coll, 'speedup', lead=lead))} / "
                f"<span{heat(syn_med(variant, coll, 'hidden', lead=lead))}>{pct(syn_med(variant, coll, 'hidden', lead=lead))}</span></td>"
                for lead, _ in leads
            )
            body.append(f"<tr><td>{cname}</td><td>{vname}</td>{cells}</tr>")
    return table(head, body)


def nodda_table():
    head = [
        "集合通信",
        "大小",
        "通信单独 µs<br>DDA（CU）",
        "通信单独 µs<br>SDMA（DDA 关 + ce）",
        "重叠加速比<br>DDA 开，默认",
        "重叠加速比<br>DDA 关 + ce",
        "GEMM 保留<br>DDA 开 / DDA 关 + ce",
    ]
    body = []
    for coll in ("ag", "ar"):
        for size in (4, 16, 64):
            on = syn_rows("default", coll, size=size)
            off = [r for r in SYN_NODDA if r["variant"] == "ce" and r["coll"] == coll and r["size_mb"] == size and r["lead"] == "none"]
            if not on or not off:
                continue
            comm_on = med([r["comm"] for r in on])
            sp_off = med([(r["gemm"] + comm_on) / r["ov"] for r in off])
            body.append(
                f"<tr><td>{COLLS[coll]}</td><td>{size_name(size)}</td><td>{us(comm_on)}</td><td>{us(med([r['comm_v'] for r in off]))}</td>"
                f"<td>{x2(med([r['speedup'] for r in on]))}</td><td>{x2(sp_off)}</td>"
                f"<td>{pct(med([syn_value(r, 'keep') for r in on]))} / {pct(med([syn_value(r, 'keep') for r in off]))}</td></tr>"
            )
    return table(head, body)


def tp_chain(run, name, variant, dda_off=False):
    for r in DATA[run]:
        if r["case"] == "tp" and r["name"] == name and r.get("variant") == variant and "serial" in r and nodda(r) == dda_off:
            return r
    return None


def tp_table():
    ops = [
        ("qkv：AG → GEMM", "Llama-2-70B tp=4 seq=8192 fwd qkv AG->GEMM"),
        ("out：GEMM → RS", "Llama-2-70B tp=4 seq=8192 fwd out GEMM->RS"),
        ("gate_up：AG → GEMM", "Llama-2-70B tp=4 seq=8192 fwd gate_up AG->GEMM"),
        ("down：GEMM → RS", "Llama-2-70B tp=4 seq=8192 fwd down GEMM->RS"),
    ]
    head = [
        "算子",
        "GEMM",
        "通信",
        "下限<br>max",
        "默认<br>串行",
        "默认<br>流水 2",
        "默认<br>流水 4",
        "默认<br>fused 2",
        "默认<br>fused 4",
        "ce<br>串行",
        "ce<br>流水 2",
        "ce<br>流水 4",
        "ce + DDA 关<br>串行",
        "ce + DDA 关<br>流水 2",
    ]
    body = []
    for label, name in ops:
        d, c = tp_chain("ce4", name, "default"), tp_chain("ce4", name, "ce")
        f, n = tp_chain("full_scen", name, "default"), tp_chain("ce4", name, "ce", dda_off=True)
        if d is None:
            continue
        vals = [
            d.get("serial"),
            d.get("pipe2"),
            d.get("pipe4"),
            (f or {}).get("fused2"),
            (f or {}).get("fused4"),
            (c or {}).get("serial"),
            (c or {}).get("pipe2"),
            (c or {}).get("pipe4"),
            (n or {}).get("serial"),
            (n or {}).get("pipe2"),
        ]
        best = min(v for v in vals if v is not None)
        cells = "".join(f"<td>{'<b>' + us(v) + '</b>' if v == best else us(v)}</td>" for v in vals)
        body.append(f"<tr><td>{label}</td><td>{us(d['gemm'])}</td><td>{us(d['comm'])}</td><td>{us(d['floor'])}</td>{cells}</tr>")
    return table(head, body)


KNOBS = [
    ("default", "默认"),
    ("cta4", "RCCL 限 4 个 CTA"),
    ("cta8", "RCCL 限 8 个 CTA"),
    ("cta16", "RCCL 限 16 个 CTA"),
    ("cta32", "RCCL 限 32 个 CTA"),
    ("hiprio", "通信用高优先级 stream"),
    ("cu16", "GEMM 让出 16 个 CU"),
    ("cu32", "GEMM 让出 32 个 CU"),
    ("cu64", "GEMM 让出 64 个 CU"),
    ("cta16+cu32", "16 CTA + GEMM 让出 32 CU"),
]


def knob(run, q, coll, variant):
    for r in DATA[run]:
        if (
            r["case"] == "knobs"
            and r["env"].get("GPU_MAX_HW_QUEUES") == q
            and r["coll"] == coll
            and r["variant"] == variant
            and r["lead"] == "none"
        ):
            return r["speedup"]
    return None


def knobs_table():
    cols = [("full_micro", "2", "q2"), ("full_micro", "4", "q4"), ("full_micro", "8", "q8"), ("knobs_rep", "4", "q4 复测"), ("knobs_rep", "8", "q8 复测")]
    head = ["调参"] + [f"{COLLS[c]}<br>{n}" for c in ("ag", "rs") for _, _, n in cols]
    body = []
    for variant, vname in KNOBS:
        cells = []
        for coll in ("ag", "rs"):
            for run, q, _ in cols:
                v = knob(run, q, coll, variant)
                cells.append(f"<td{heat(None if v is None else (v - 1) / 0.5)}>{x2(v)}</td>")
        body.append(f"<tr><td>{vname}</td>{''.join(cells)}</tr>")
    return table(head, body, "heat")


PATHS = [
    ("AllGather", "4–64MB：DDA（CU kernel）<br>256MB：CE-Scratch（SDMA，经 scratch）<br>1GB：RING kernel", "≤64MB：仍是 DDA<br>256MB、1GB：CE（SDMA）"),
    ("AllReduce", "4MB：DDA one-shot<br>16MB：DDA two-shot<br>≥64MB：RING kernel", "需 RCCL_CE_ALLREDUCE=1：<br>4MB DDA；16–256MB CE；1GB RING"),
    ("AllToAll", "4–256MB：CE-Scratch（SDMA）<br>1GB：Direct（CU kernel）", "所有大小：CE（SDMA）"),
    ("ReduceScatter", "CU kernel", "没有 CE 路径，落到 SYM kernel，慢 2–3 倍"),
    ("RCCL_DDA_ENABLE=0", "AllGather / AllReduce：RING LL / LL128<br>AllToAll：Direct", "4–64MB 的 AllGather、AllReduce、AllToAll 都走 CE"),
]


def path_table():
    body = [f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in PATHS]
    return table(["集合通信", "默认 communicator", "ce communicator（注册 window）"], body, "path")


###############################################################################
# rocprofv3 traces of the ce pairs (prof_gemm.py)
###############################################################################

TL_LANES = (("GEMM kernel", "alone"), ("通信 CU kernel", "default"), ("SDMA 拷贝", "ce"))
TL_NAMES = {"batchMemOp": "握手", "copyBufferBatch": "blit", "copyBuffer": "blit"}


def trace_block(run, name):
    return next((b for b in TRACE if b["run"] == run and b["label"] == name), None)


def case_name(label):
    m = re.match(r"(\w+) (\d+MB) x[\d.]+ \(M=(\d+)\)", label)
    return f"{m.group(1)} {m.group(2)}，M={m.group(3)}" if m else label


def trace_op(b, prefix):
    return next((o for o in b["ops"] if o["name"].startswith(prefix)), None)


def timeline_svg(panels, xmax, label):
    """One iteration per panel, in us after the release: the GEMM kernel, the communication CU kernels and
    the SDMA copies on three lanes, and a dashed line where the GEMM kernel ends when it runs alone.
    panels: [(title, subtitle, timeline, gemm alone us)]."""
    label_w, lane, gap, top, axis = 118, 15, 5, 42, 26
    ph = top + 3 * lane + 2 * gap + axis
    H = len(panels) * ph
    x0, x1 = label_w, W - 18
    sx = lambda v: x0 + clamp(v, 0, xmax) / xmax * (x1 - x0)
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for i, (title, subtitle, t, alone) in enumerate(panels):
        oy = i * ph
        ly = lambda k: oy + top + k * (lane + gap)
        out.append(f'<text class="ptitle" x="{x0}" y="{oy + 15}">{esc(title)}</text>')
        out.append(f'<text class="tick" x="{x0}" y="{oy + 32}">{esc(subtitle)}</text>')
        for k, (name, _) in enumerate(TL_LANES):
            out.append(f'<rect class="lane" x="{x0}" y="{ly(k)}" width="{x1 - x0}" height="{lane}"/>')
            out.append(f'<text class="tick" x="{x0 - 8}" y="{ly(k) + lane / 2}" dy="0.35em" text-anchor="end">{esc(name)}</text>')
        for v in range(0, int(xmax) + 1, 100):
            out.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{ly(0) - 2}" y2="{ly(2) + lane + 3}"/>')
            out.append(f'<text class="tick" x="{sx(v):.1f}" y="{ly(2) + lane + 16}" text-anchor="middle">{v}</text>')
        ops = [o for o in t["ops"] if o["t0"] < xmax]
        copies = collections.Counter((o["t0"], o["t1"]) for o in ops if o["kind"] == "c")
        bars = [(0 if o["name"] == "gemm" else 1, o["t0"], o["t1"], o["name"], o["wg"]) for o in ops if o["kind"] == "k"]
        bars += [(2, a, b, f"SDMA ×{n}" if n > 1 else "SDMA", 0) for (a, b), n in copies.items()]
        for k, a, b, name, wg in bars:
            cls = TL_LANES[k][1]
            xa, xb = sx(a), max(sx(b), sx(a) + 1.5)
            text = "GEMM" if name == "gemm" else TL_NAMES.get(name, name if k == 2 else name[:12])
            tip = f"{name}{f'（{wg} 个 workgroup）' if wg else ''}：{a:.0f}–{b:.0f} µs"
            out.append(f'<g><title>{esc(tip)}</title><rect class="tl {cls}" x="{xa:.1f}" y="{ly(k)}" width="{xb - xa:.1f}" height="{lane}"/>')
            if xb - xa > 7 * len(text) + 8:
                out.append(f'<text class="tl-txt" x="{(xa + xb) / 2:.1f}" y="{ly(k) + lane / 2}" dy="0.35em" text-anchor="middle">{esc(text)}</text>')
            out.append("</g>")
        g0 = min(o["t0"] for o in ops if o["name"] == "gemm")
        xm = sx(g0 + alone)
        out.append(f'<line class="tl-mark" x1="{xm:.1f}" x2="{xm:.1f}" y1="{ly(0) - 4}" y2="{ly(0) + lane + 4}"/>')
    out.append(f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 2}" text-anchor="middle">event 放行后的时间（µs）</text>')
    out.append("</svg></div>")
    return "".join(out)


def trace_timelines():
    picks = [
        ("prof3", "AllToAll 256MB x0.76 (M=3840)", "normal", "握手很快完成，SDMA 和 GEMM 重叠：GEMM 多花 {d}"),
        ("prof2", "AllToAll 256MB x0.5 (M=2560)", "normal", "握手等到 GEMM 结束才完成，通信排在 GEMM 后面：GEMM 多花 {d}"),
        ("prof3", "AllToAll 256MB x0.76 (M=3840)", "slow", "握手 kernel 在 GEMM 下发 workgroup 时落地：GEMM 多花 {d}"),
        ("prof2", "AllGather 256MB x1 (M=5888)", "median", "多波 GEMM：握手在第一波结束时完成，blit 和 SDMA 在 GEMM 中间跑：GEMM 多花 {d}"),
    ]
    panels = []
    for run, name, mode, title in picks:
        b = trace_block(run, name)
        if b is None or mode not in b["timelines"]:
            continue
        t = b["timelines"][mode]
        d = f"{t['gemm_us'] / b['gemm_alone'] - 1:.0%}"
        wg = "/".join(map(str, b["gemm_wg"]))
        panels.append((f"{case_name(name)}，GEMM {wg} 个 workgroup，rank {t['rank']}", title.format(d=d), t, b["gemm_alone"]))
    if not panels:
        return ""
    xmax = -(-max(o["t1"] for _, _, t, _ in panels for o in t["ops"] if o["t0"] < 520) // 100) * 100
    return timeline_svg(panels, min(xmax, 600), "ce 通信与 GEMM 同时跑时一次迭代的时间线")


def single_wave_rows():
    rows = [b for b in TRACE if b["gemm_wg"] == [256] and "slow" in b["modes"]]
    return sorted(rows, key=lambda b: (b["label"].split()[0], b["gemm_alone"]))


def single_wave_table():
    body = []
    for b in single_wave_rows() + [b for b in TRACE if b["label"].startswith("AllReduce") and b["gemm_wg"] == [256]]:
        n, s = b["modes"].get("normal"), b["modes"].get("slow")
        total = (n["n"] if n else 0) + (s["n"] if s else 0)
        gap = lambda m: "—" if not m or m["gap_us"] is None else f"{m['gap_us']:+.1f}"
        body.append(
            f"<tr><td>{esc(case_name(b['label']))}</td><td>{us(b['gemm_alone'])}</td>"
            f"<td>{xf(n['gemm']) if n else '—'}</td><td>{gap(n)}</td>"
            f"<td{heat(-(s['n'] / total) if s else 0, 0.6)}>{pct(s['n'] / total) if s else '0%'}</td>"
            f"<td>{xf(s['gemm']) if s else '—'}</td><td>{gap(s)}</td>"
            f"<td>{xf(s['first_end']) if s else '—'}</td><td>{xf(s['tail']) if s else '—'}</td></tr>"
        )
    head = [
        "用例（ce）",
        "GEMM 单独<br>µs",
        "正常迭代<br>GEMM 耗时",
        "正常迭代<br>握手落地 µs",
        "变慢迭代<br>占比",
        "变慢迭代<br>GEMM 耗时",
        "变慢迭代<br>握手落地 µs",
        "握手结束",
        "握手结束后<br>GEMM 还要跑",
    ]
    return table(head, body)


def multi_wave_rows():
    return [b for b in TRACE if min(b["gemm_wg"]) > 256 and not b["label"].startswith("AllReduce")]


def multi_wave_table():
    body = []
    for b in sorted(multi_wave_rows(), key=lambda b: b["label"]):
        blit, sdma = trace_op(b, "copyBufferBatch"), trace_op(b, "sdma")
        n = b["modes"].get("normal") or {}
        d = b["gemm_ov"] / b["gemm_alone"] - 1
        body.append(
            f"<tr><td>{esc(case_name(b['label']))}</td><td>{'/'.join(map(str, b['gemm_wg']))}</td>"
            f"<td>{us(b['gemm_alone'])}</td><td>{us(b['gemm_ov'])}</td><td{heat(-d, 0.3)}>{d:+.0%}</td>"
            f"<td>{xf(n.get('first_end'))}</td>"
            f"<td>{us(blit and blit['alone'])} → {us(blit and blit['ov'])}</td>"
            f"<td>{us(sdma and sdma['alone'])} → {us(sdma and sdma['ov'])}</td><td>{pct(b['sdma_share'])}</td></tr>"
        )
    head = ["用例（ce）", "GEMM<br>workgroup", "GEMM 单独<br>µs", "重叠<br>µs", "变化", "握手结束", "blit µs<br>单独 → 重叠", "SDMA 拷贝 µs<br>单独 → 重叠", "GEMM 期间<br>有 SDMA 拷贝"]
    return table(head, body)


def ce_lead_rows():
    rows = [r for r in DATA["ce4"] if r["case"] == "synthetic" and r["variant"] == "ce" and not nodda(r) and r["size_mb"] == 256 and r["coll"] in ("ag", "a2a")]
    out = {}
    for r in rows:
        out.setdefault((r["coll"], r["ratio_target"], r["M"]), {})[r["lead"]] = r
    return out


def ce_lead_table():
    body = []
    for (coll, _, M), leads in sorted(ce_lead_rows().items(), key=lambda kv: (kv[0][0], kv[0][1])):
        keep = [leads[l]["gemm_v"] / leads[l]["gemm@ov"] if l in leads else None for l in ("none", "gemm", "comm")]
        sp = [leads[l]["speedup"] if l in leads else None for l in ("none", "gemm", "comm")]
        cells = "".join(f"<td{heat(None if v is None else (v - 1) / 0.4)}>{pct(v)}</td>" for v in keep)
        cells += "".join(f"<td{heat(None if v is None else (v - 1) / 0.5)}>{x2(v)}</td>" for v in sp)
        body.append(f"<tr><td>{COLLS[coll]} 256MB，M={M}</td>{cells}</tr>")
    head = ["用例（ce）", "GEMM 保留<br>同时", "GEMM 保留<br>GEMM 先发", "GEMM 保留<br>通信先发", "加速比<br>同时", "加速比<br>GEMM 先发", "加速比<br>通信先发"]
    return table(head, body, "heat")


def trace_facts():
    """Numbers the trace section's prose quotes."""
    sw = single_wave_rows()
    slow = [b["modes"]["slow"] for b in sw]
    total = lambda b: sum(m["n"] for m in b["modes"].values())
    ar = [b for b in TRACE if b["label"].startswith("AllReduce")]
    reduce_op = next((trace_op(b, "ncclCeLocalReduce") for b in ar if trace_op(b, "ncclCeLocalReduce")), None)
    ar_long = max(ar, key=lambda b: b["gemm_alone"]) if ar else None
    plain = [r for r in TRACE_ROWS.get("prof3", []) if r.get("variant") == "ce" and r.get("ratio_target") in (0.5, 1.0, 2.0)]
    traced = [r for r in TRACE_ROWS.get("prof2", []) if r.get("variant") == "ce" and r.get("coll") in ("ag", "a2a") and r.get("size_mb") == 256]
    ar_plain = [r for r in DATA["ce4"] if r["case"] == "synthetic" and r.get("variant") == "ce" and r["coll"] == "ar" and r["size_mb"] == 256 and r["lead"] == "none"]
    ar_traced = [r for r in TRACE_ROWS.get("prof2", []) if r.get("coll") == "ar"]
    leads = ce_lead_rows().values()
    keep = lambda l: [v[l]["gemm_v"] / v[l]["gemm@ov"] for v in leads if l in v]
    sp = lambda l: [v[l]["speedup"] for v in leads if l in v]
    mw = multi_wave_rows()
    low = [k for k in keep("none") if k < 0.8]
    mw_op = lambda prefix, key: [trace_op(b, prefix)[key] for b in mw if trace_op(b, prefix) and trace_op(b, prefix)[key]]
    alone_of = lambda name: [o["alone"] for b in TRACE for o in b["ops"] if o["name"] == name and o["alone"]]
    return dict(
        hs=(min(alone_of("batchMemOp")), max(alone_of("batchMemOp"))) if alone_of("batchMemOp") else (None, None),
        blit_alone=med([o["alone"] for b in TRACE if not b["label"].startswith("AllReduce") for o in b["ops"] if o["name"] == "copyBufferBatch" and o["alone"]]),
        mw_d=(min(b["gemm_ov"] / b["gemm_alone"] - 1 for b in mw), max(b["gemm_ov"] / b["gemm_alone"] - 1 for b in mw)) if mw else (None, None),
        mw_end=(min(b["modes"]["normal"]["first_end"] for b in mw), max(b["modes"]["normal"]["first_end"] for b in mw)) if mw else (None, None),
        mw_blit=(min(mw_op("copyBufferBatch", "ov")), max(mw_op("copyBufferBatch", "ov"))) if mw_op("copyBufferBatch", "ov") else (None, None),
        mw_sdma=(med(mw_op("sdma", "alone")), med(mw_op("sdma", "ov"))),
        plain_keep=[(r["coll"], r["M"], r["gemm_v"] / r["gemm@ov"]) for r in plain],
        slow_lo=min(m["gemm"] for m in slow) if slow else None,
        slow_hi=max(m["gemm"] for m in slow) if slow else None,
        share_lo=min(b["modes"]["slow"]["n"] / total(b) for b in sw) if sw else None,
        share_hi=max(b["modes"]["slow"]["n"] / total(b) for b in sw) if sw else None,
        gap_slow=med([m["gap_us"] for m in slow]),
        gap_normal=med([b["modes"]["normal"]["gap_us"] for b in sw if "normal" in b["modes"]]),
        tail_lo=min(m["tail"] for m in slow) if slow else None,
        tail_hi=max(m["tail"] for m in slow) if slow else None,
        m_lo=min(int(re.search(r"M=(\d+)", b["label"]).group(1)) for b in sw) if sw else None,
        m_hi=max(int(re.search(r"M=(\d+)", b["label"]).group(1)) for b in sw) if sw else None,
        ar_gap=med([b["modes"]["normal"]["gap_us"] for b in ar if "normal" in b["modes"]]),
        reduce=reduce_op,
        ar_long=ar_long,
        comm_plain=med([r["comm_v"] for r in plain]),
        comm_traced=med([r["comm_v"] for r in traced]),
        ar_plain=med([r["comm_v"] for r in ar_plain]),
        ar_traced=med([r["comm_v"] for r in ar_traced]),
        keep_low=(min(low), max(low)) if low else (None, None),
        n_low=len(low),
        n_pairs=len(keep("none")),
        keep_comm=(min(keep("comm")), max(keep("comm"))) if keep("comm") else (None, None),
        keep_gemm=(min(keep("gemm")), max(keep("gemm"))) if keep("gemm") else (None, None),
        sp_none=med(sp("none")),
        sp_comm=med(sp("comm")),
    )


###############################################################################
# Overlap shapes (geometry case) and the persistent GEMM's grid
###############################################################################

GEO_RUNS = ("geo1", "geo2", "geo3")
GEO_SHAPES = (
    ("together-x1", "同时启动<br>（1:1）"),
    ("comm-holds-gemm", "① 通信<br>包含 GEMM"),
    ("comm-then-gemm", "② 通信后半段<br>叠 GEMM 前半段"),
    ("gemm-holds-comm", "③ GEMM<br>包含通信"),
    ("gemm-then-comm", "④ GEMM 后半段<br>叠通信前半段"),
)
GRID_KERNELS = (
    ("hipblaslt", "hipBLASLt"),
    ("triton-256", "Triton 256"),
    ("triton-240", "Triton 240"),
    ("triton-224", "Triton 224"),
    ("triton-192", "Triton 192"),
)
VARIANT_NAMES = {"default": "默认", "ce": "ce"}


def geo_index(run):
    """The geometry rows of a run by (delay, coll, size, variant, kernel, shape); the first row wins, so
    the traced pass at the end of each run does not replace the plain one."""
    out = {}
    for r in load(run):
        if r["case"] == "geometry":
            key = (r["delay"], r["coll"], r["size_mb"], r["variant"], r.get("kernel", "hipblaslt"), r["geometry"])
            out.setdefault(key, r)
    return out


GEO = {run: geo_index(run) for run in GEO_RUNS}
GEO_TRACE = [b for run in GEO_RUNS for b in load_trace(run)]


def geo_row(run, coll, size, variant, shape, kernel="hipblaslt", delay="host"):
    return GEO[run].get((delay, coll, size, variant, kernel, shape))


def keep(r):
    return r["gemm"] / r["gemm@ov"]


def slow(r):
    return r["comm@ov"] / r["comm"]


def geo_trace(run, coll, variant, shape, kernel=None):
    for b in GEO_TRACE:
        words = b["label"].split()
        if b["run"] == run and words[0] == coll and words[-1] == shape and variant in words and (kernel is None or kernel in words):
            return b
    return None


def geo_tip(r):
    return (
        f"加速比 {r['speedup']:.2f}，重叠 {r['ov']:,.0f} µs，GEMM 单独 {r['gemm']:,.0f} µs（M={r['M']}），"
        f"通信单独 {r['comm']:,.0f} µs，后发一侧实际晚 {r['offset']:.0f} µs，"
        f"GEMM 保留 {keep(r) * 100:.0f}%，通信变慢 {slow(r):.2f}×"
    )


def geo_schematic():
    """The four shapes and the together reference, in units of the communication's own time."""
    shapes = [
        ("同时启动（1:1）", (0, 1), (0, 1)),
        ("① 通信包含 GEMM", (0.25, 0.75), (0, 1)),
        ("② 通信后半段叠 GEMM 前半段", (0.5, 1.5), (0, 1)),
        ("③ GEMM 包含通信", (0, 2), (0.5, 1.5)),
        ("④ GEMM 后半段叠通信前半段", (0, 1), (0.5, 1.5)),
    ]
    label_w, lane, gap, row, top = 200, 13, 3, 40, 6
    H = top + len(shapes) * row + 30
    x0, x1, xmax = label_w, W - 18, 2.0
    sx = lambda v: x0 + v / xmax * (x1 - x0)
    out = [f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="四种重叠形态示意">']
    for i, (name, g, c) in enumerate(shapes):
        y = top + i * row
        out.append(f'<text x="{x0 - 10}" y="{y + lane + 1}" dy="0.35em" text-anchor="end">{esc(name)}</text>')
        for k, ((a, b), cls, text) in enumerate(((g, "alone", "GEMM"), (c, "ce", "通信"))):
            yy = y + k * (lane + gap)
            out.append(f'<rect class="tl {cls}" x="{sx(a):.1f}" y="{yy}" width="{sx(b) - sx(a):.1f}" height="{lane}"/>')
            out.append(f'<text class="tl-txt" x="{(sx(a) + sx(b)) / 2:.1f}" y="{yy + lane / 2}" dy="0.35em" text-anchor="middle">{text}</text>')
    yb = top + len(shapes) * row
    for v in (0, 0.5, 1, 1.5, 2):
        out.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{top - 2}" y2="{yb - 6}"/>')
        out.append(f'<text class="tick" x="{sx(v):.1f}" y="{yb + 6}" text-anchor="middle">{v:g}</text>')
    out.append(f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{H - 4}" text-anchor="middle">以通信单独耗时为单位</text>')
    out.append("</svg></div>")
    return "".join(out)


def geo_table(sizes=(256, 64)):
    head = ["用例", "通信单独<br>µs"] + [name for _, name in GEO_SHAPES]
    body = []
    for size in sizes:
        body.append(f'<tr class="grp"><td colspan="{len(head)}">{size_name(size)}（hipBLASLt GEMM，N = K = 8192）</td></tr>')
        for coll, cname in COLLS.items():
            for variant, vname in VARIANT_NAMES.items():
                rs = [geo_row("geo1", coll, size, variant, shape) for shape, _ in GEO_SHAPES]
                if not all(rs):
                    continue
                cells = "".join(f'<td title="{esc(geo_tip(r))}"{heat(r["speedup"] - 1, 0.5)}>{x2(r["speedup"])}</td>' for r in rs)
                body.append(f"<tr><td>{cname} {vname}</td><td>{us(rs[0]['comm'])}</td>{cells}</tr>")
    return table(head, body, "heat")


def geo_keep_table(size=256):
    head = ["用例（256MB）"] + [name for _, name in GEO_SHAPES]
    body = []
    for coll, cname in COLLS.items():
        for variant, vname in VARIANT_NAMES.items():
            rs = [geo_row("geo1", coll, size, variant, shape) for shape, _ in GEO_SHAPES]
            if not all(rs):
                continue
            cells = "".join(
                f'<td><span{heat(keep(r) - 1, 0.4)}>{pct(keep(r))}</span> · <span{heat(1 - slow(r), 1.5)}>{xf(slow(r))}</span></td>' for r in rs
            )
            body.append(f"<tr><td>{cname} {vname}</td>{cells}</tr>")
    return table(head, body, "heat")


def geo_timelines():
    picks = [
        ("comm-holds-gemm", "① 通信包含 GEMM", "握手和 blit 在 GEMM 下发前就跑完，GEMM 只和 SDMA 拷贝重叠"),
        ("comm-then-gemm", "② 通信后半段叠 GEMM 前半段", "收尾握手落在 GEMM 运行期间，等 GEMM 结束才完成"),
        ("gemm-holds-comm", "③ GEMM 包含通信", "握手在 GEMM 中途下发，GEMM 结束才完成；blit 和 SDMA 全排在后面"),
        ("gemm-then-comm", "④ GEMM 后半段叠通信前半段", "同 ③：通信整段排在 GEMM 后面"),
    ]
    panels = []
    for shape, name, what in picks:
        b = geo_trace("geo1", "AllToAll", "ce", shape)
        if b is None:
            continue
        t = b["timelines"]["median"]
        m = re.search(r"M=(\d+)", b["label"]).group(1)
        sub = f"{what}；GEMM {signed(t['gemm_us'] / b['gemm_alone'] - 1)}，通信 {us(b['comm_alone'])} → {us(b['comm_ov'])} µs"
        panels.append((f"{name}：ce AllToAll 256MB，M={m}，rank {t['rank']}", sub, t, b["gemm_alone"]))
    return timeline_svg(panels, 800, "四种形态各一次迭代的时间线") if panels else ""


def grid_rows(coll, variant, shape):
    """The geo2 rows of one collective and shape per GEMM kernel, with the hipBLASLt rate that turns each
    GEMM's work into the time hipBLASLt would take for it."""
    rows = {k: geo_row("geo2", coll, 256, variant, shape, kernel=k) for k, _ in GRID_KERNELS}
    hip = rows.get("hipblaslt")
    rate = 2 * hip["M"] * hip["N"] * hip["K"] / hip["gemm"] if hip else None
    return rows, rate


def vs_hip(r, rate):
    """(hipBLASLt alone on the same GEMM work + the communication alone) / the overlapped span."""
    return (2 * r["M"] * r["N"] * r["K"] / rate + r["comm"]) / r["ov"]


def grid_table():
    head = [
        "用例（256MB）",
        "GEMM kernel",
        "GEMM 单独<br>TFLOPS",
        "③ 通信变慢",
        "③ 加速比<br>对本 kernel 串行",
        "③ 加速比<br>对 hipBLASLt 串行",
        "同时启动 1:1<br>对本 kernel 串行",
        "同时启动 1:1<br>对 hipBLASLt 串行",
    ]
    body = []
    for coll, variant in (("ag", "ce"), ("ag", "default"), ("rs", "default"), ("ar", "default")):
        g3, rate3 = grid_rows(coll, variant, "gemm-holds-comm")
        t1, rate1 = grid_rows(coll, variant, "together-x1")
        if not rate3 or not rate1:
            continue
        body.append(f'<tr class="grp"><td colspan="{len(head)}">{COLLS[coll]} {VARIANT_NAMES[variant]}（通信单独约 {us(g3["hipblaslt"]["comm"])} µs）</td></tr>')
        for k, kname in GRID_KERNELS:
            a, b = g3.get(k), t1.get(k)
            if not a or not b:
                continue
            tf = 2 * a["M"] * a["N"] * a["K"] / a["gemm"] / 1e6
            body.append(
                f"<tr><td></td><td>{kname}</td><td>{us(tf)}</td>"
                f'<td title="{esc(geo_tip(a))}"><span{heat(1 - slow(a), 1.5)}>{xf(slow(a))}</span></td>'
                f'<td{heat(a["speedup"] - 1, 0.5)}>{x2(a["speedup"])}</td><td{heat(vs_hip(a, rate3) - 1, 0.5)}>{x2(vs_hip(a, rate3))}</td>'
                f'<td title="{esc(geo_tip(b))}"{heat(b["speedup"] - 1, 0.5)}>{x2(b["speedup"])}</td><td{heat(vs_hip(b, rate1) - 1, 0.5)}>{x2(vs_hip(b, rate1))}</td></tr>'
            )
    return table(head, body, "heat")


def grid_timelines():
    picks = [("hipblaslt", "hipBLASLt"), ("triton-256", "Triton 常驻 GEMM，256 个 workgroup"), ("triton-224", "Triton 常驻 GEMM，224 个 workgroup")]
    panels = []
    for k, name in picks:
        b = geo_trace("geo2", "AllGather", "ce", "gemm-holds-comm", kernel=k)
        if b is None:
            continue
        t = b["timelines"]["median"]
        blit = trace_op(b, "copyBufferBatch")
        wg = "/".join(map(str, b["gemm_wg"]))
        sub = f"GEMM {wg} 个 workgroup，{signed(t['gemm_us'] / b['gemm_alone'] - 1)}；blit {us(blit['alone'])} → {us(blit['ov'])} µs；通信 {us(b['comm_alone'])} → {us(b['comm_ov'])} µs"
        panels.append((f"③ GEMM 包含通信：{name}，ce AllGather 256MB，rank {t['rank']}", sub, t, b["gemm_alone"]))
    return timeline_svg(panels, 600, "GEMM 包含通信时，不同 GEMM kernel 的一次迭代") if panels else ""


MORI_KERNELS = (
    ("hipblaslt", "hipBLASLt，N = K = 8192"),
    ("triton-256", "Triton 常驻 GEMM 256 个 workgroup，N = K = 4096"),
    ("triton-224", "Triton 常驻 GEMM 224 个 workgroup，N = K = 4096"),
)
MORI_VARIANTS = (("default", "RCCL 默认"), ("ce", "RCCL ce"), ("mori", "mori AllgatherSdma"))


def mori_rows(variant, kernel):
    rs = [geo_row("geo3", "ag", 256, variant, shape, kernel=kernel) for shape, _ in GEO_SHAPES]
    return rs if all(rs) else None


def mori_table():
    head = ["GEMM kernel", "通信", "通信单独<br>µs", "① GEMM<br>保留"] + [name for _, name in GEO_SHAPES]
    body = []
    for k, kname in MORI_KERNELS:
        body.append(f'<tr class="grp"><td colspan="{len(head)}">AllGather 256MB，{kname}</td></tr>')
        for variant, vname in MORI_VARIANTS:
            rs = mori_rows(variant, k)
            if rs is None:
                continue
            c1 = rs[1]
            cells = "".join(f'<td title="{esc(geo_tip(r))}"{heat(r["speedup"] - 1, 0.5)}>{x2(r["speedup"])}</td>' for r in rs)
            body.append(
                f'<tr><td></td><td>{vname}</td><td>{us(rs[0]["comm"])}</td>'
                f'<td><span{heat(keep(c1) - 1, 0.4)}>{pct(keep(c1))}</span></td>{cells}</tr>'
            )
    return table(head, body, "heat")


def mori_timelines():
    picks = [("comm-holds-gemm", "① 通信包含 GEMM"), ("gemm-holds-comm", "③ GEMM 包含通信")]
    panels = []
    for shape, name in picks:
        b = geo_trace("geo3", "AllGather", "mori", shape)
        if b is None:
            continue
        t = b["timelines"]["median"]
        op = trace_op(b, "OneShotAllGatherSdma")
        m = re.search(r"M=(\d+)", b["label"]).group(1)
        sub = f"GEMM {signed(t['gemm_us'] / b['gemm_alone'] - 1)}；mori kernel {us(op['alone'])} → {us(op['ov'])} µs"
        panels.append((f"{name}：mori AllGather 256MB，hipBLASLt，M={m}，rank {t['rank']}", sub, t, b["gemm_alone"]))
    return timeline_svg(panels, 600, "mori AllgatherSdma 的一次迭代") if panels else ""


def mori_facts():
    rows = {(v, k): mori_rows(v, k) for v, _ in MORI_VARIANTS for k, _ in MORI_KERNELS}
    sp = lambda v, k, i: rows[(v, k)] and rows[(v, k)][i]["speedup"]
    b1 = geo_trace("geo3", "AllGather", "mori", "comm-holds-gemm")
    b3 = geo_trace("geo3", "AllGather", "mori", "gemm-holds-comm")
    slow1 = b1 and b1["modes"].get("slow")
    norm3 = b3 and b3["modes"].get("normal")
    hip = lambda v: rows[(v, "hipblaslt")]
    return dict(
        alone={v: hip(v) and hip(v)[0]["comm"] for v, _ in MORI_VARIANTS},
        keep1={v: hip(v) and keep(hip(v)[1]) for v, _ in MORI_VARIANTS},
        sp={(v, k): [sp(v, k, i) for i in range(len(GEO_SHAPES))] for v, _ in MORI_VARIANTS for k, _ in MORI_KERNELS},
        slow1_n=slow1 and slow1["n"],
        slow1_all=b1 and sum(m["n"] for m in b1["modes"].values()),
        slow1_gemm=slow1 and slow1["gemm"],
        gap3=norm3 and norm3["gap_us"],
        end3=norm3 and norm3["first_end"],
    )


def geo_facts():
    """Numbers the geometry section's prose quotes."""
    host = [r for (d, *_), r in GEO["geo1"].items() if d == "host" and r["lead"] != "none"]
    target = lambda r: r["lead_frac"] * (r["gemm"] if r["lead"] == "gemm" else r["comm"])
    pairs = [(c, v) for c in COLLS for v in VARIANT_NAMES if geo_row("geo1", c, 256, v, "gemm-holds-comm")]
    sdma = [(c, v) for c, v in pairs if c in ("ag", "a2a")]
    sp = lambda shape, ps: [geo_row("geo1", c, 256, v, shape)["speedup"] for c, v in ps]
    lead_keep = lambda delay: [
        keep(geo_row("geo1", c, 256, v, s, delay=delay)) for c, v in sdma for s in ("gemm-holds-comm", "gemm-then-comm") if geo_row("geo1", c, 256, v, s, delay=delay)
    ]
    first = [geo_trace("geo1", "AllToAll", "ce", s) for s in ("gemm-holds-comm", "gemm-then-comm")] + [geo_trace("geo1", "AllGather", "ce", s) for s in ("gemm-holds-comm", "gemm-then-comm")]
    first = [b for b in first if b]
    c1 = [geo_trace("geo1", c, "ce", "comm-holds-gemm") for c in ("AllGather", "AllToAll")]
    g = {k: geo_trace("geo2", "AllGather", "ce", "gemm-holds-comm", kernel=k) for k, _ in GRID_KERNELS}
    s3 = lambda k, v="ce", c="ag": geo_row("geo2", c, 256, v, "gemm-holds-comm", kernel=k)
    tf3 = lambda kernels: [
        2 * r["M"] * r["N"] * r["K"] / r["gemm"] / 1e6 for (_, _, _, _, k, s), r in GEO["geo2"].items() if k in kernels and s == "gemm-holds-comm"
    ]
    hip_tf, tri_tf = tf3(("hipblaslt",)), tf3(("triton-256", "triton-240", "triton-224"))
    rsar = [slow(s3(k, "default", c)) for c in ("rs", "ar") for k in ("triton-224", "triton-192") if s3(k, "default", c)]
    span = lambda vals: (min(vals), max(vals)) if vals else (None, None)
    t1_tri, t1_hip, g3_hip, g3_tri = [], [], [], []
    for c in ("ag", "a2a"):
        t1, r1 = grid_rows(c, "ce", "together-x1")
        if r1:
            t1_tri += [vs_hip(t1[k], r1) for k in ("triton-240", "triton-224") if t1.get(k)]
            t1_hip.append(t1["hipblaslt"]["speedup"])
        for v in VARIANT_NAMES:
            g3, r3 = grid_rows(c, v, "gemm-holds-comm")
            if r3:
                g3_hip.append(g3["hipblaslt"]["speedup"])
                if v == "ce" and g3.get("triton-224"):
                    g3_tri.append(vs_hip(g3["triton-224"], r3))
    ar_ce = {s: geo_row("geo1", "ar", 256, "ce", s) for s, _ in GEO_SHAPES}
    ar_def = geo_row("geo1", "ar", 256, "default", "together-x1")
    exposed = {s: (r["ov"] - r["gemm"]) / ar_def["comm"] for s, r in ar_ce.items() if r} if ar_def else {}
    tog = lambda colls, variants: [geo_row("geo1", c, 256, v, "together-x1")["speedup"] for c in colls for v in variants if geo_row("geo1", c, 256, v, "together-x1")]
    return dict(
        t1_tri=span(t1_tri),
        t1_hip=span(t1_hip),
        g3_hip=span(g3_hip),
        g3_tri=span(g3_tri),
        g3_8192=span([geo_row("geo1", c, 256, "ce", "gemm-holds-comm")["speedup"] for c in ("ag", "a2a")]),
        ar_exposed=exposed.get("gemm-holds-comm"),
        ar_exposed_other=span([v for s, v in exposed.items() if s != "gemm-holds-comm"]),
        ar_ce_gemm=ar_ce["gemm-holds-comm"]["gemm"] if ar_ce.get("gemm-holds-comm") else None,
        tog_sdma=span(tog(("ag", "a2a"), VARIANT_NAMES)),
        tog_cu=span(tog(("rs", "ar"), ("default",))),
        off_err=max(abs(r["offset"] - target(r)) for r in host) if host else None,
        c1=(min(sp("comm-holds-gemm", [p for p in sdma if p[1] == "ce"])), max(sp("comm-holds-gemm", [p for p in sdma if p[1] == "ce"]))),
        c1_default=(min(sp("comm-holds-gemm", [p for p in sdma if p[1] == "default"])), max(sp("comm-holds-gemm", [p for p in sdma if p[1] == "default"]))),
        c2=(min(sp("comm-then-gemm", [p for p in sdma if p[1] == "ce"])), max(sp("comm-then-gemm", [p for p in sdma if p[1] == "ce"]))),
        lead=[
            (f"{COLLS[c]} {VARIANT_NAMES[v]} {'③' if s == 'gemm-holds-comm' else '④'}", geo_row("geo1", c, 256, v, s)["speedup"])
            for c, v in pairs
            if not (v == "ce" and c in ("rs", "ar"))
            for s in ("gemm-holds-comm", "gemm-then-comm")
        ],
        keep_gpu=(min(lead_keep("gpu")), max(lead_keep("gpu"))) if lead_keep("gpu") else (None, None),
        keep_host=(min(lead_keep("host")), max(lead_keep("host"))) if lead_keep("host") else (None, None),
        hs_gap=(min(b["modes"]["normal"]["gap_us"] for b in first), max(b["modes"]["normal"]["gap_us"] for b in first)) if first else (None, None),
        hs_end=(min(b["modes"]["normal"]["first_end"] for b in first), max(b["modes"]["normal"]["first_end"] for b in first)) if first else (None, None),
        c1_comm=[(b["comm_alone"], b["comm_ov"]) for b in c1 if b],
        blit=(trace_op(g["triton-256"], "copyBufferBatch"), trace_op(g["triton-224"], "copyBufferBatch")) if g["triton-256"] and g["triton-224"] else (None, None),
        hip_mw=g["hipblaslt"],
        slow3={k: slow(s3(k)) for k, _ in GRID_KERNELS if s3(k)},
        sp3={k: s3(k)["speedup"] for k, _ in GRID_KERNELS if s3(k)},
        slow3_default={k: slow(s3(k, "default")) for k, _ in GRID_KERNELS if s3(k, "default")},
        hip_tf=med(hip_tf),
        tri_tf=(min(tri_tf), max(tri_tf)) if tri_tf else (None, None),
        rsar=(min(rsar), max(rsar)) if rsar else (None, None),
    )


###############################################################################
# Page
###############################################################################


def scenario_charts():
    hid_rows, tf_rows = [], []
    for label, d, c in SCEN_FLAT:
        hid_rows.append(
            (
                label,
                {"default": d["hidden"], "ce": c["hidden"]},
                f"{label}：重叠率 默认 {pct(d['hidden'])}，ce {pct(c['hidden'])}；加速比 默认 {x2(d['speedup'])}，ce {x2(c['speedup'])}，理想 {x2(d['ideal'])}",
            )
        )
        tf_rows.append(
            (
                label,
                {"alone": d["tflops_alone"], "default": d["tflops"], "ce": c["tflops"]},
                f"{label}：无通信 {d['tflops_alone']:,.0f} TFLOPS；默认 RCCL {d['tflops']:,.0f}（保留 {pct(d['keep'])}）；"
                f"ce {c['tflops']:,.0f}（保留 {pct(c['keep'])}）",
            )
        )
    hid = hbars(
        hid_rows,
        SERIES2,
        lo=-1.0,
        hi=1.1,
        ticks=[-1, -0.5, 0, 0.5, 1],
        fmt=pct,
        label="真实模型场景的重叠率，默认 RCCL 与 ce",
        axis="重叠率（100% = 短的一侧完全藏住，0 = 和串行一样，负数 = 比串行慢）",
    )
    top = max(max(v for v in vals.values()) for _, vals, _ in tf_rows)
    step = 500
    tf = hbars(
        tf_rows,
        SERIES3,
        lo=0,
        hi=-(-top // step) * step,
        ticks=list(range(0, int(-(-top // step) * step) + 1, step)),
        fmt=lambda v: f"{v:,.0f}",
        label="真实模型场景的 GEMM 吞吐：无通信、同时跑默认 RCCL、同时跑 ce",
        axis="GEMM 吞吐（bf16 TFLOPS）",
        bar=10,
    )
    return hid, tf


def synthetic_charts():
    def panels(key):
        out = []
        for coll, cname in COLLS.items():
            vals, tips = {}, {}
            for size in SIZES:
                d, c = syn_med("default", coll, key, size=size), syn_med("ce", coll, key, size=size)
                vals[size] = {"default": d, "ce": c}
                fmt = pct if key in ("hidden", "keep") else (lambda v: "—" if v is None else f"{v:.2f}×")
                tips[size] = f"{cname} {size_name(size)}：默认 {fmt(d)}，ce {fmt(c)}"
            out.append((cname, SIZES, vals, tips))
        return out

    hidden = vpanels(
        panels("hidden"),
        SERIES2,
        lo=-1.0,
        hi=1.0,
        ticks=[-1, -0.5, 0, 0.5, 1],
        fmt=pct,
        label="合成测试的重叠率中位数，按集合通信与大小",
    )
    keep = vpanels(
        panels("keep"),
        SERIES2,
        lo=0,
        hi=1.1,
        ticks=[0, 0.25, 0.5, 0.75, 1],
        fmt=pct,
        label="合成测试中 GEMM 保留的吞吐中位数",
    )
    slow = vpanels(
        panels("slow"),
        SERIES2,
        lo=0,
        hi=4,
        ticks=[0, 1, 2, 3, 4],
        fmt=lambda v: f"{v:g}×",
        label="合成测试中通信变慢倍数的中位数",
    )
    return hidden, keep, slow


def page():
    hid_chart, tf_chart = scenario_charts()
    syn_hidden, syn_keep, syn_slow = synthetic_charts()
    keep_default = med([d["keep"] for _, d, _ in SCEN_FLAT])
    keep_worst = min(SCEN_FLAT, key=lambda row: row[1]["keep"])
    a2a_ce = [c["keep"] for label, _, c in SCEN_FLAT if "A2A" in label]
    hid_default = med([d["hidden"] for _, d, _ in SCEN_FLAT])
    syn_hid = {coll: syn_med("default", coll, "hidden") for coll in COLLS}
    syn_slow_med = med([syn_value(r, "slow") for r in SYN["default"] if r["lead"] == "none"])
    syn_keep_med = med([syn_value(r, "keep") for r in SYN["default"] if r["lead"] == "none"])
    fsdp_fwd = SCEN_FLAT[4]
    moe_fwd = SCEN_FLAT[8]
    today = datetime.date.today().isoformat()
    f = trace_facts()
    rng = lambda pair, fmt: "—" if pair[0] is None else fmt(pair[0]) if fmt(pair[0]) == fmt(pair[1]) else f"{fmt(pair[0])}–{fmt(pair[1])}"
    one = lambda v: f"{v:.1f}"
    reduce_op, ar_long = f["reduce"], f["ar_long"]
    ar_text = ""
    if reduce_op and ar_long:
        ar_text = (
            f"<p>握手晚 {one(f['ar_gap'])} µs 才落地，GEMM 的 workgroup 早已放好，单波 GEMM 不受影响；但归约 kernel"
            f"（{'/'.join(map(str, reduce_op['wg']))} 个 workgroup，单独约 {us(reduce_op['alone'])} µs）要等 GEMM 让出 CU 才开始，"
            f"整个通信排在 GEMM 后面。GEMM 很长时（{esc(case_name(ar_long['label']))}，{'/'.join(map(str, ar_long['gemm_wg']))} 个 workgroup）"
            f"归约 kernel 和 GEMM 同时跑，GEMM 多花 {pct(ar_long['gemm_ov'] / ar_long['gemm_alone'] - 1)}。</p>"
        )
    plain_text = "、".join(f"{COLLS[c]} M={M} 保留 {pct(k)}" for c, M, k in f["plain_keep"])
    gf = geo_facts()
    near = [v for _, v in gf["lead"] if 0.95 <= v <= 1.06]
    odd = "、".join(f"{n} {x2(v)}" for n, v in gf["lead"] if not 0.95 <= v <= 1.06)
    b256, b224 = gf["blit"]
    mw = gf["hip_mw"]
    tf_share = (gf["tri_tf"][0] / gf["hip_tf"], gf["tri_tf"][1] / gf["hip_tf"]) if gf["hip_tf"] else (None, None)
    c1_comm = "、".join(f"{us(a)} → {us(b)} µs" for a, b in gf["c1_comm"])
    slow_default = " / ".join(xf(gf["slow3_default"].get(k)) for k, _ in GRID_KERNELS[1:])
    mf = mori_facts()
    m224 = lambda v: " / ".join(x2(mf["sp"][(v, "triton-224")][i]) for i in (1, 3, 0))
    sp34 = rng([mf["sp"][("mori", k)][i] for k in ("hipblaslt", "triton-256") for i in (3, 4)], x2)

    css = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--soft:rgba(127,127,127,.08);--alone:#8c959f;--default:#e8590c;--ce:#1971c2}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d;--alone:#8b949e;--default:#ff8a3d;--ce:#58a6ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1040px;margin:0 auto;padding:36px 22px 72px}
h1{font-size:26px;font-weight:600;margin:0 0 6px;line-height:1.3}
h2{font-size:20px;font-weight:600;margin:44px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;font-weight:600;margin:28px 0 4px}
p{margin:8px 0}
.sub,.note{color:var(--muted);font-size:13px}
ul{padding-left:22px;margin:8px 0}
li{margin:4px 0}
nav{font-size:14px;margin:14px 0 0;display:flex;flex-wrap:wrap;gap:6px 16px}
nav a{color:var(--ce);text-decoration:none}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:12px 0}
.card{border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.card b{display:block;font-weight:600}
.card code{font-family:inherit;font-size:13px}
.card span{color:var(--muted);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:6px 0 4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.alone{background:var(--alone)}.sw.default{background:var(--default)}.sw.ce{background:var(--ce)}
.cw{overflow-x:auto;margin:4px 0 6px}
svg.chart{width:100%;min-width:640px;height:auto;display:block}
svg text{fill:var(--fg);font-size:12px}
svg .tick{fill:var(--muted);font-size:11px}
svg .val{fill:var(--muted);font-size:10.5px}
svg .ptitle{font-size:13px;font-weight:600}
svg .grid{stroke:var(--line);stroke-width:1}
svg .grid.zero{stroke:var(--muted)}
svg .hit{fill:transparent}
svg g:hover .hit{fill:var(--soft)}
svg .bar.alone{fill:var(--alone)}svg .bar.default{fill:var(--default)}svg .bar.ce{fill:var(--ce)}
svg .lane{fill:var(--soft)}
svg .tl.alone{fill:var(--alone)}svg .tl.default{fill:var(--default)}svg .tl.ce{fill:var(--ce)}
svg .tl-txt{fill:#fff;font-size:10.5px}
svg .tl-mark{stroke:var(--fg);stroke-width:1.5;stroke-dasharray:3 2}
.dash{display:inline-block;width:14px;border-top:2px dashed var(--fg);margin-right:6px;vertical-align:3px}
.tw{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:top}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--muted);vertical-align:bottom}
tr.grp td{font-weight:600;padding-top:12px;text-align:left;border-bottom:none}
td span{padding:1px 4px;border-radius:3px}
table.heat td{text-align:center}table.heat td:first-child,table.heat td:nth-child(2){text-align:left}
table.path td,table.path th{white-space:normal;text-align:left}
b{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
"""

    defs = [
        ("加速比", "(GEMM 单独 + 通信单独) ÷ 重叠后总时间", "1.00 = 和串行一样；越大越好"),
        ("理想", "(GEMM 单独 + 通信单独) ÷ max(GEMM, 通信)", "短的一侧被完全藏住时的加速比"),
        ("重叠率", "(串行 − 重叠) ÷ (串行 − 理想时间)", "短的一侧被藏住的比例：100% = 全藏住，0 = 没收益，负数 = 比串行慢"),
        ("GEMM 保留", "GEMM 单独耗时 ÷ 重叠时 GEMM 自己的耗时", "即重叠时 GEMM 还剩多少吞吐"),
        ("通信变慢", "重叠时通信耗时 ÷ 通信单独耗时", "通信被 GEMM 拖慢的倍数"),
    ]
    cards = "".join(f'<div class="card"><b>{n}</b><code>{esc(f)}</code><br><span>{esc(m)}</span></div>' for n, f, m in defs)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：RCCL 通信与 GEMM 重叠分析</title>
<style>{css}</style>
</head>
<body>
<main>
<h1>MI455X：RCCL 通信与 GEMM 重叠分析</h1>
<p class="sub">4 × MI455X（gfx1250，256 CU），RCCL 2.32.6，PyTorch 2.14 + ROCm，bf16。数据来自 <code>agent_docs/MI455X/rccl-gemm-overlap/data</code>，脚本 <code>benchmark/ops/training/bench_rccl_gemm_overlap.py</code>，报告生成于 {today}。</p>
<nav><a href="#tldr">结论</a><a href="#defs">指标</a><a href="#scen">真实模型场景</a><a href="#syn">合成测试</a><a href="#tp">TP 前向链</a><a href="#knobs">调参</a><a href="#path">RCCL 路径</a><a href="#sdma">SDMA 为什么还拖慢 GEMM</a><a href="#geo">四种重叠形态与留 CU</a><a href="#notes">机制与注意事项</a></nav>

<h2 id="tldr">结论</h2>
<ul>
<li><b>默认 RCCL 下重叠基本没有收益，常常比串行还慢。</b>真实模型场景的重叠率中位数是 {pct(hid_default)}（负数 = 比串行慢）；合成测试里 AllGather {pct(syn_hid['ag'])}、ReduceScatter {pct(syn_hid['rs'])}、AllReduce {pct(syn_hid['ar'])}、AllToAll {pct(syn_hid['a2a'])}。</li>
<li><b>原因是 GEMM 和通信抢 CU。</b>同时跑时通信中位数变慢 {x2(syn_slow_med)} 倍，GEMM 只剩 {pct(syn_keep_med)} 的吞吐（合成测试）；真实场景里 GEMM 保留中位数 {pct(keep_default)}，最差是 {esc(keep_worst[0])}，只剩 {pct(keep_worst[1]['keep'])}。</li>
<li><b>AllGather 和 AllToAll 用 ce（SDMA 注册 window）后接近理想。</b>FSDP 前向加速比 {x2(fsdp_fwd[1]['speedup'])} → {x2(fsdp_fwd[2]['speedup'])}（理想 {x2(fsdp_fwd[1]['ideal'])}），MoE DeepSeek-V3 前向 {x2(moe_fwd[1]['speedup'])} → {x2(moe_fwd[2]['speedup'])}（理想 {x2(moe_fwd[1]['ideal'])}）；MoE 场景里 GEMM 保留 {pct(min(a2a_ce))}–{pct(max(a2a_ce))}。</li>
<li><b>ce 也会拖慢 GEMM，主要原因不是 SDMA 带宽。</b>ce 路径每次通信先在 CU 上跑一个 1-workgroup 的握手 kernel。M 在 {f['m_lo']}–{f['m_hi']} 的 GEMM 固定用 256 个 workgroup（每 CU 一个），握手 kernel 如果恰好在 GEMM 下发 workgroup 的时候落地，GEMM 就慢到 {rng((f['slow_lo'], f['slow_hi']), x2)} 倍（每个 rank {rng((f['share_lo'], f['share_hi']), pct)} 的迭代）。AllGather / AllToAll 256MB 同时启动时 {f['n_pairs']} 组里有 {f['n_low']} 组 GEMM 只保留 {rng(f['keep_low'], pct)}，让通信先发 63 µs 后是 {rng(f['keep_comm'], pct)}。见<a href="#sdma">第 6 节</a>。</li>
<li><b>谁先发比用哪种通信更关键。</b>只有通信先发、GEMM 落在通信的 SDMA 段里才有真重叠（ce AllGather / AllToAll 256MB 加速比 {rng(gf['c1'], x2)}）。GEMM 先发时，256-workgroup 的常驻 GEMM 不结束，通信连 1 个 workgroup 的握手都排不上，等于串行。见<a href="#geo">第 7 节</a>。</li>
<li><b>常驻 GEMM 要给通信留 CU。</b>Triton 常驻 GEMM 留出 32 个 CU 后，GEMM 先发也能藏住 ce 通信（通信变慢 {xf(gf['slow3'].get('triton-256'))} → {xf(gf['slow3'].get('triton-224'))}）。但这个 Triton kernel 在 gfx1250 上只有 hipBLASLt {rng(tf_share, pct)} 的吞吐，扣掉后多数情况不划算，需要一个 grid 可控、和 hipBLASLt 一样快的 GEMM。</li>
<li><b>mori 的 SDMA AllGather 能在 MI455X 上跑，但不比 RCCL ce 好。</b>256MB 单独 {us(mf['alone']['mori'])} µs（ce {us(mf['alone']['ce'])}，默认 {us(mf['alone']['default'])}）；它是 1 个常驻 workgroup，碰到占满 CU 的 GEMM 一样排不上，通信先发时还占掉 GEMM 一个 CU。mori 的 GEMM 融合算子在 gfx1250 上编译不过。见<a href="#mori">第 7 节末</a>。</li>
<li><b>ReduceScatter 和 AllReduce 用 ce 更差，用默认怎么错开也基本是串行。</b>ReduceScatter 没有 CE 路径，落到 SYM kernel；CE AllReduce 单独跑就慢约 2 倍。默认的 RCCL kernel 和 GEMM 抢 CU，4 种形态都在 1.0 附近，留 64 个 CU 也不够。</li>
<li><b>TP 前向链串行最好。</b>分块流水线和 fused 都不比串行快；ce 只让 AllGather 本身变快（qkv、gate_up）。</li>
<li><b>CU 掩码和 GPU_MAX_HW_QUEUES=8 不稳定。</b>有的 stream 在 event 释放后要过 0.9–2.7 ms 才执行，加速比掉到 0.2–0.4。保持 GPU_MAX_HW_QUEUES=4，不要用 CU 掩码 stream。</li>
</ul>

<h2 id="defs">指标</h2>
<p>每次测量：barrier 之后在主 stream 上 sleep，GEMM 和通信两个 stream 等同一个 event，同时放行；取 30 次迭代的中位数、4 个 rank 的最大值。串行基线 = GEMM 单独 + <b>默认</b>通信单独，所以 ce 的单独通信更快时重叠率可以超过 100%。</p>
<div class="cards">{cards}</div>

<h2 id="scen">1. 真实模型场景</h2>
<p class="note">缩写：AG = AllGather，RS = ReduceScatter，AR = AllReduce，A2A = AllToAll；DSV3 = DeepSeek-V3，Kimi = Kimi-K2。GEMM 与通信同时启动。鼠标悬停看具体数值。</p>
<h3>重叠率</h3>
{legend(SERIES2)}
{hid_chart}
<p class="note">超出坐标范围的柱子在边缘截断（‹ / ›），数字是实际值。</p>
<h3>对 GEMM 的影响：吞吐</h3>
{legend(SERIES3)}
{tf_chart}
<p class="note">吞吐 = GEMM FLOPs ÷ GEMM 自己的起止时间。MLA 的 FLOPs 按 GEMM 形状算出。FSDP、DDP、MoE 的 ce 数据来自另一次运行；MoE Kimi 前向那次 GEMM 单独跑快了约 6%，所以 ce 柱略高于“无通信”，同次运行内保留 99%。</p>
<h3>明细</h3>
{scenario_table()}
<h3>DeepEP（不走 RCCL，通信 kernel 固定用 32 或 64 个 CU）</h3>
{deepep_table()}

<h2 id="syn">2. 合成测试</h2>
<p>每种集合通信 × 每卡数据量 4MB–1GB × GEMM/通信时间比 0.5、1、2；GEMM 是 M×8192×8192 bf16，M 按时间比选。下面的柱是三个时间比的中位数，同时启动。ReduceScatter 没有 ce 数据（没有 CE 路径）。</p>
<h3>重叠率</h3>
{legend(SERIES2)}
{syn_hidden}
<p class="note">低于 −100% 的柱子截断在 −100%，具体数值见下面的明细表。</p>
<h3>对 GEMM 的影响：保留的吞吐</h3>
{legend(SERIES2)}
{syn_keep}
<h3>通信被拖慢的倍数</h3>
{legend(SERIES2)}
{syn_slow}
<h3>重叠率明细（同时启动）</h3>
<p class="note">鼠标悬停看加速比、耗时、GEMM 保留和通信变慢倍数。小尺寸下 GEMM 的 M 有下限，实际时间比会偏离目标值。</p>
{synthetic_heat_table()}
<h3>谁先发</h3>
<p class="note">“GEMM 先发”：通信晚 25% 的 GEMM 时间放行；“通信先发”：GEMM 晚 25% 的通信时间放行。三个时间比、五个大小的中位数。推迟用的是 GPU sleep，GEMM 先发时会低估 GEMM 保留，见<a href="#geo">第 7 节</a>。</p>
{lead_table()}
<h3>小尺寸关掉 DDA 走 SDMA（RCCL_DDA_ENABLE=0 + ce）</h3>
<p class="note">ce 下 ≤64MB 的 AllGather 默认仍走 DDA（CU kernel）。关掉 DDA 后走 SDMA；加速比都以“GEMM + DDA 通信单独时间”为串行基线。</p>
{nodda_table()}

<h2 id="tp">3. TP 前向链（Llama-2-70B，tp=4，seq 8192，单位 µs）</h2>
<p class="note">串行 = 通信完再 GEMM（或反过来）；流水 N = 切 N 块交错；fused = Primus-Turbo 的 async-TP 融合算子（<code>fused_all_gather_matmul</code> / <code>fused_matmul_reduce_scatter</code>），来自另一次运行。粗体是每行最快。</p>
{tp_table()}

<h2 id="knobs">4. 调参（AllGather / ReduceScatter 256MB，GEMM ≈ 通信时间，同时启动，数值是加速比）</h2>
<p class="note">q2 / q4 / q8 = GPU_MAX_HW_QUEUES。理想加速比约 1.9。同一配置复测差异很大的格子（例如 CU 掩码、q8）就是下面说的晚唤醒问题。</p>
{knobs_table()}

<h2 id="path">5. RCCL 实际走的路径（NCCL_DEBUG 日志）</h2>
{path_table()}

<h2 id="sdma">6. 为什么走 SDMA 还会拖慢 GEMM（rocprofv3 trace）</h2>
<p>ce 路径不只用 SDMA。trace 里每次 AllGather / AllToAll 都是：一个 1-workgroup 的握手 kernel（<code>__amd_rocclr_batchMemOp</code>，等其他 rank 就绪）→ 一个 256-workgroup 的 blit kernel（<code>__amd_rocclr_copyBufferBatch</code>）加每个对端一条 SDMA 拷贝 → 结束时再握手一次。AllToAll 4MB 根本没有 SDMA 拷贝，数据全由 blit kernel 搬。CE AllReduce 还多一个在 CU 上做加法的归约 kernel，并把握手 + blit + SDMA 重复 16 轮。单独跑时握手只要 {rng(f['hs'], us)} µs，blit 约 {us(f['blit_alone'])} µs；和 GEMM 同时跑时，GEMM 的损失主要取决于这几个小 kernel 和 GEMM 的 workgroup 怎么抢 CU。</p>
<h3>一次迭代的时间线</h3>
<div class="legend"><span><i class="sw alone"></i>GEMM kernel</span><span><i class="sw default"></i>通信的 CU kernel（握手、blit）</span><span><i class="sw ce"></i>SDMA 拷贝</span><span><i class="dash"></i>GEMM 单独跑时的结束位置</span></div>
{trace_timelines()}
<p class="note">每张图是 trace 里一次真实迭代（同一模式里耗时居中的那次）；鼠标悬停看 kernel 名和起止时间。</p>
<h3>单波 GEMM：握手 kernel 落地时机不巧，GEMM 慢到 1.6 倍</h3>
<p>M 在 {f['m_lo']}–{f['m_hi']} 时，hipBLASLt 选的 GEMM kernel 固定发 256 个 workgroup（每个 CU 一个，每个占 230–266 KB LDS，循环处理多个 tile）。每个 rank 上有 {rng((f['share_lo'], f['share_hi']), pct)} 的迭代，握手 kernel 在 GEMM 开始后约 {one(f['gap_slow'])} µs 落地，正好是 GEMM 还在往各个 CU 下发 workgroup 的时候。这些迭代的 GEMM 耗时是单独跑的 {rng((f['slow_lo'], f['slow_hi']), xf)}，而且总是在握手结束后再跑 {rng((f['tail_lo'], f['tail_hi']), xf)} 单独时间才结束。握手和 GEMM 几乎同时落地（约 {one(f['gap_normal'])} µs）时，GEMM 不受影响。最可能的解释是：握手的 workgroup 占住了某个 CU，GEMM 有一个 workgroup 放不下，只能等其他 workgroup 跑完、CU 空出来，再自己把那份 tile 跑一遍。</p>
{single_wave_table()}
<p class="note">“握手落地”：第一个通信 CU kernel 相对 GEMM kernel 开始的时间。“握手结束”和“握手结束后 GEMM 还要跑”以 GEMM 单独耗时为单位。bench 报的是每个 rank 的中位数再取 4 个 rank 的最大值，每个 rank 有三到五成迭代变慢，所以报出来的 GEMM 保留常常就是变慢那一档；训练里每一步也要等最慢的 rank。</p>
<h3>多波 GEMM：blit 和 SDMA 一起跑，损失 {rng(f['mw_d'], pct)}</h3>
<p>workgroup 多于 256 的 GEMM 没有这种两档现象。握手在 GEMM 第一波 workgroup 结束时完成（{rng(f['mw_end'], xf)} 单独时间），之后 blit 和 SDMA 拷贝在 GEMM 中间跑：blit 的 workgroup 夹在 GEMM 的 workgroup 之间，从单独 {us(f['blit_alone'])} µs 拖到 {rng(f['mw_blit'], us)} µs；SDMA 拷贝从 {us(f['mw_sdma'][0])} µs 慢到 {us(f['mw_sdma'][1])} µs，说明两边也在抢显存 / Infinity Fabric 带宽。trace 无法再把 blit 占 CU、带宽竞争和降频拆开。</p>
{multi_wave_table()}
<h3>错开启动就能避开</h3>
<p>不带 profiler 的 ce4 运行里，同一组 AllGather / AllToAll 256MB：同时启动时 {f['n_pairs']} 组里有 {f['n_low']} 组 GEMM 只保留 {rng(f['keep_low'], pct)}；通信先发 63 µs（握手先做完）时 {rng(f['keep_comm'], pct)}，加速比中位数 {x2(f['sp_none'])} → {x2(f['sp_comm'])}；GEMM 先发（workgroup 全部放好以后再放行通信）时 {rng(f['keep_gemm'], pct)}。</p>
{ce_lead_table()}
<h3>CE AllReduce</h3>
{ar_text}
<p class="note">rocprofv3 会让 ce 通信本身变慢（AllGather / AllToAll 256MB 单独 {us(f['comm_plain'])} → {us(f['comm_traced'])} µs，CE AllReduce 256MB {us(f['ar_plain'])} → {us(f['ar_traced'])} µs）。GEMM 的 M 按通信时间配，所以 trace 里的 M 和不带 profiler 的运行不同；data/prof3 里不带 profiler 的复测：{plain_text}。握手为什么要等到 GEMM 结束（或第一波结束）才完成，见<a href="#geo">第 7 节</a>：常驻 GEMM 占满 CU 时，握手 kernel 自己就排不上。数据在 <code>data/prof2</code>、<code>data/prof3</code> 的 trace_summary.txt 和 trace_gemm.json，脚本 <code>scripts/prof_gemm.py</code>。</p>

<h2 id="geo">7. 谁先发、错开多少：四种重叠形态，以及给通信留 CU</h2>
<p>第 2 节的“谁先发”只把一侧推迟 25%。这里固定下图 4 种形态，GEMM 的长度和推迟量都按该变体自己的通信时间配。每个点之前现量 GEMM 和通信各自单独的耗时，加速比 = 这两个时间之和 ÷ 重叠后总时间，所以每个变体只和自己的串行比（第 2 节以默认通信为基线）。后发的一侧由主机计时后再下发，GPU 上不跑空转 kernel；实测推迟量与目标最多差 {one(gf['off_err'])} µs。</p>
{geo_schematic()}
<h3>加速比</h3>
<p class="note">鼠标悬停看耗时、GEMM 保留、通信变慢和实测推迟量。64MB 的 AllGather 在默认和 ce 下都走 DDA（CU kernel）；ReduceScatter ce 落到 SYM kernel，单独就慢约 3 倍；CE AllReduce 单独慢约 2.3 倍。</p>
{geo_table()}
<ul>
<li><b>只有通信先发才有真重叠。</b>① 通信包含 GEMM：ce AllGather / AllToAll 256MB {rng(gf['c1'], x2)}，默认 {rng(gf['c1_default'], x2)}；② 降到 {rng(gf['c2'], x2)}（ce）。</li>
<li><b>GEMM 先发等于串行。</b>③ 和 ④ 的 {len(gf['lead'])} 个点里（不含 ReduceScatter / AllReduce 的 ce），{len(near)} 个在 {x2(min(near))}–{x2(max(near))}；例外是 {odd}。AllGather 默认 ③ 的 1.25 只出现在这一次，GPU sleep 方式和 trace 里都是 1.03。</li>
<li><b>同时启动也藏不住。</b>AllGather / AllToAll 256MB {rng(gf['tog_sdma'], x2)}，ReduceScatter / AllReduce 默认 {rng(gf['tog_cu'], x2)}，比串行还慢。</li>
<li><b>CE AllReduce 只在 ③ 划算。</b>GEMM 长到约 {us(gf['ar_ce_gemm'])} µs 时，它暴露出来的时间（重叠总时间 − GEMM 单独）只有默认 AllReduce 单独耗时的 {xf(gf['ar_exposed'])}；其他形态是 {rng(gf['ar_exposed_other'], xf)}，比默认串行还差。</li>
</ul>
<h3>GEMM 保留 · 通信变慢（256MB）</h3>
<p class="note">GEMM 先发时 GEMM 基本不受影响，通信要等 GEMM 结束才走，所以变慢很多；通信先发时反过来被拖慢的是 GEMM（这里的 GEMM 保留含主机下发延迟，偏低，见下文）。</p>
{geo_keep_table()}
<h3>trace：通信的 CU kernel 排不上</h3>
<div class="legend"><span><i class="sw alone"></i>GEMM kernel</span><span><i class="sw default"></i>通信的 CU kernel（握手、blit）</span><span><i class="sw ce"></i>SDMA 拷贝</span><span><i class="dash"></i>GEMM 单独跑时的结束位置</span></div>
{geo_timelines()}
<p>rocprofv3 trace 里（ce AllGather / AllToAll 256MB），GEMM 先发时，通信的第一个 kernel（1 个 workgroup 的握手）在 GEMM 开始后 {rng(gf['hs_gap'], us)} µs 下发，却到 {rng(gf['hs_end'], xf)} GEMM 单独时间、也就是 GEMM 结束时才完成；blit 和 SDMA 拷贝全排在 GEMM 之后，GEMM 自己没有一次迭代变慢。这些 GEMM 是 256 个 workgroup 的常驻 kernel，每个占满一个 CU（230–266 KB LDS、512 VGPR），GEMM 不结束就没有空 CU，最可能连一个 wave 都放不下；握手又要所有 rank 都到，只要一个 rank 的握手被挡住，大家都等。① 里握手和 blit 在 GEMM 下发前就跑完，通信几乎不受影响（{c1_comm}）；② 里收尾握手落在 GEMM 运行期间，也被卡到 GEMM 结束，所以只省下 SDMA 那一段。</p>
<h3>两种推迟方式</h3>
<p>第 2、6 节用的推迟方式是在后发一侧的 stream 上放一个 GPU sleep（1 个 workgroup 的空转 kernel）。GEMM 先发时这个 kernel 和 GEMM 同时起跑，像握手一样会挤掉 GEMM 的一个 workgroup：256MB 的 ③ ④ 里 GEMM 保留 {rng(gf['keep_gpu'], pct)}，主机方式下是 {rng(gf['keep_host'], pct)}。所以前面“GEMM 先发”的 GEMM 降速有一部分来自测量方式。主机方式也有偏差：后发一侧的计时包含主机下发延迟（trace 里约 20–30 µs，带 profiler），所以通信先发时 GEMM 保留偏低。两种方式的加速比结论一致，数据都在 <code>data/geo1</code>。</p>
<h3>给通信留 CU：固定常驻 GEMM 的 grid</h3>
<p>hipBLASLt 的 grid 无法从外部指定，这里改用 Primus-Turbo 的 Triton 常驻 GEMM（<code>primus_turbo/triton/gemm/gemm_kernel.py</code>，256×256×64 tile），把 grid 固定成 256、240、224、192 个 workgroup，其余 CU 留给通信，hipBLASLt 作对照（bench 的 <code>--gemm-grids</code>）。N = K = 4096，让最短形态的 M 也有多于 256 个 tile。所有点的正确性检查都通过。</p>
{grid_table()}
<p class="note">“对本 kernel 串行”= 同一个 GEMM 单独 + 通信单独；“对 hipBLASLt 串行”= hipBLASLt 做同样计算量的时间 + 通信单独，扣掉了 Triton kernel 本身比 hipBLASLt 慢的代价。AllToAll 和 AllGather 几乎相同，未列出。鼠标悬停看明细。</p>
{grid_timelines()}
<ul>
<li><b>留 CU 有效。</b>同一个 Triton kernel，grid 从 256 降到 224，ce AllGather 在 ③ 里的通信变慢 {xf(gf['slow3'].get('triton-256'))} → {xf(gf['slow3'].get('triton-224'))}，加速比 {x2(gf['sp3'].get('triton-256'))} → {x2(gf['sp3'].get('triton-224'))}。trace 里 256 个 workgroup 时握手已经能插进去（Triton kernel 每个 CU 占的资源比 hipBLASLt 少），但 256-workgroup 的 blit 从 {us(b256 and b256['alone'])} µs 拖到 {us(b256 and b256['ov'])} µs，一直等到 GEMM 结束；224 个时 blit 跑在空出来的 32 个 CU 上，只要 {us(b224 and b224['ov'])} µs，通信在 GEMM 里面就做完了。</li>
<li><b>默认 AllGather（CE-Scratch，多一次 256-workgroup 的拷出）要留得更多</b>：grid 256 / 240 / 224 / 192 时通信变慢依次是 {slow_default}。</li>
<li><b>ReduceScatter / AllReduce 的 RCCL kernel 留 64 个 CU 也不够</b>，③ 里通信仍慢 {rng(gf['rsar'], xf)}。它们要的 CU 比这多（第 4 节限制 RCCL 的 CTA 数时 ReduceScatter 带宽也会崩）。</li>
<li><b>但这个 Triton kernel 在 gfx1250 上只有 {rng(gf['tri_tf'], us)} TFLOPS，同样形状的 hipBLASLt 约 {us(gf['hip_tf'])}（③ 的 GEMM，grid 256–224）。</b>扣掉这部分后，只有 ce 同时启动 1:1 留出 16–32 个 CU 时（{rng(gf['t1_tri'], x2)}）比 hipBLASLt（{rng(gf['t1_hip'], x2)}）还快；③ 只有 {rng(gf['g3_tri'], x2)}，不如 hipBLASLt。要把留 CU 的思路用起来，需要一个和 hipBLASLt 一样快、grid 可控的常驻 GEMM，例如先在 gfx1250 上调好 Triton kernel 的配置。</li>
<li><b>hipBLASLt 自己会随形状换 kernel。</b>N = K = 4096、M 很大时它选 {'/'.join(map(str, mw['gemm_wg'])) if mw else '—'} 个 workgroup 的多波 kernel，握手在第一波结束时（{xf(mw and mw['modes']['normal']['first_end'])} GEMM 单独时间）就完成，GEMM 慢 {pct(mw and mw['gemm_ov'] / mw['gemm_alone'] - 1)}，③ 达到 {rng(gf['g3_hip'], x2)}；N = K = 8192 时 ③ 的 GEMM 是 256 个 workgroup 的常驻 kernel，只有 {rng(gf['g3_8192'], x2)}。</li>
</ul>
<p class="note">数据在 <code>data/geo1</code>（四种形态，hipBLASLt，主机和 GPU sleep 两种推迟）和 <code>data/geo2</code>（Triton grid），trace 的 trace_summary.txt / trace_gemm.json 在同一目录，脚本 <code>scripts/prof_gemm.py</code>。</p>
<h3 id="mori">mori 的 SDMA AllGather</h3>
<p><a href="https://github.com/ROCm/mori">mori</a> 有一套 SDMA 集合通信（<code>mori.ccl</code>）和把通信融进 GEMM 的算子（MORI-FUSED）。这里用 PyPI 上的 amd_mori 1.2.5 wheel，不改代码，在 MI455X 上试：</p>
<ul>
<li><b>AllgatherSdma 能用</b>，结果和 RCCL 逐位一致。容器里要三处环境处理：镜像没有 /opt/rocm，mori 找不到 librocm_smi64，拓扑探测里直接 exit，要设 MORI_DISABLE_TOPO=1；单机不需要 RDMA，设 MORI_RDMA_DEVICES=none；wheel 的 <code>mori.ccl</code> 初始化引用了缺失的 AllGatherIntoTensor，于是所有集合通信都被隐藏，要从 <code>mori.ccl.collective</code> 直接导入。bench 里的 mori 变体用它的单 kernel 接口（不做主机同步），结果留在 mori 的对称缓冲区里，不拷出。</li>
<li><b>融合 GEMM 算子不支持 gfx1250。</b>GemmAgOp 的 SDMA 传输自检通过（每个 peer 4 个 SDMA 队列），但它的 FlyDSL bf16 GEMM 在 gfx1250 上编译失败（LLVM ERROR: Do not know how to expand this operator's operand!），这些 GEMM 是按 MI355X 写的。没有为它做移植。</li>
</ul>
{mori_table()}
<p class="note">同一次运行里测的 RCCL 默认、ce 和 mori，鼠标悬停看明细。hipBLASLt 一组的 N = K = 8192，Triton 两组和第 7 节留 CU 的实验一样是 N = K = 4096。</p>
<div class="legend"><span><i class="sw alone"></i>GEMM kernel</span><span><i class="sw default"></i>mori 的 kernel（SDMA 拷贝由它在设备端直接提交，trace 里看不到）</span><span><i class="dash"></i>GEMM 单独跑时的结束位置</span></div>
{mori_timelines()}
<ul>
<li><b>和 RCCL ce 是同一个问题。</b>AllgatherSdma 是 1 个 workgroup 的 kernel，从开始到所有 peer 的数据到齐，一直驻留在一个 CU 上。GEMM 先发时，它在 GEMM 开始后 {us(mf['gap3'])} µs 下发，到 {xf(mf['end3'])} GEMM 单独时间才结束，也就是 GEMM 跑完后才开始传。hipBLASLt 和 Triton 256 下 ③ ④ 都等于串行（{sp34}）。</li>
<li><b>通信先发时比 ce 差。</b>它驻留的那个 CU 上，GEMM 的 workgroup 只能等：trace 里 ① 的 {mf['slow1_n']}/{mf['slow1_all']} 次迭代 GEMM 都慢到 {xf(mf['slow1_gemm'])}，GEMM 只保留 {pct(mf['keep1']['mori'])}（ce {pct(mf['keep1']['ce'])}），① 加速比 {x2(mf['sp'][('mori', 'hipblaslt')][1])}，ce 是 {x2(mf['sp'][('ce', 'hipblaslt')][1])}。ce 的握手和 blit 在 GEMM 下发前就结束了，不和 GEMM 抢 CU。</li>
<li><b>给通信留 CU 后两者持平。</b>Triton GEMM 固定 224 个 workgroup 时，① / ③ / 同时启动 1:1 的加速比 mori 是 {m224('mori')}，ce 是 {m224('ce')}。</li>
</ul>
<p class="note">数据在 <code>data/geo3</code>（bench 的 mori 变体，trace 在 trace_summary.txt / trace_gemm.json）和 <code>data/mori4</code>（mori 冒烟测试：版本、AllgatherSdma 对 RCCL、GemmAgOp 自检和编译失败的日志），脚本 <code>scripts/mori_smoke.py</code>。</p>

<h2 id="notes">8. 机制与注意事项</h2>
<ul>
<li><b>抢 CU。</b>trace 里的 GEMM（256MB 调参用例，M=4480）每个 CU 放一个 workgroup（260 KB LDS、512 VGPR），256 个 CU 从头占到尾。RCCL 的 CU kernel 挤进来后两边都变慢。</li>
<li><b>默认 AllGather 256MB 虽然走 SDMA，实际仍是串行。</b>rocprofv3 trace 显示，CE-Scratch 路径的 SDMA 拷贝要等 GEMM 结束（约 338 µs）才开始，因为它前面的 rocclr blit / 同步 kernel 需要 CU。GEMM 让出 32 个 CU 后，拷贝在 42 µs 就开始。</li>
<li><b>晚唤醒。</b>GEMM 落在 CU 掩码队列（GPU_MAX_HW_QUEUES=4）或第 8 个 HIP 队列（GPU_MAX_HW_QUEUES=8）时，两个 stream 在 event 释放后 0.9–2.7 ms 才开始执行，延迟是约 450 µs 的整数倍；落在前几个队列时 12–30 µs。比较可能是被唤醒的队列和阻塞中的队列共用硬件 pipe、要等时间片切换，尚未坐实。数据见 <code>data/prof1/trace_summary.txt</code>。</li>
<li><b>MLA 的 FlyDSL fused kernel</b> 基于 MFMA（gfx942 / gfx950），gfx1250 需要 WMMA 移植，所以 MLA 没有 fused 数据。</li>
<li>部分运行在退出时 RCCL 段错误（数据已经写完，不影响结果）。</li>
</ul>
</main>
</body>
</html>
"""


if __name__ == "__main__":
    out = DOC / "report.html"
    out.write_text(page(), encoding="utf-8")
    print(out)
