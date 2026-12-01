#!/usr/bin/env python3
"""make_report.py [DOC_DIR]: write DOC_DIR/report.html, the self-contained report of the RCCL + GEMM
overlap runs (how much of the communication the overlap hides, and what it costs the GEMM), from the
runs' ov.jsonl under DOC_DIR/data. The charts are inline SVG; the page loads nothing."""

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


def med(values):
    values = [v for v in values if v is not None and v == v]
    return statistics.median(values) if values else None


def pct(v):
    return "—" if v is None else f"{round(v * 100)}%"


def x2(v):
    return "—" if v is None else f"{v:.2f}"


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
<nav><a href="#tldr">结论</a><a href="#defs">指标</a><a href="#scen">真实模型场景</a><a href="#syn">合成测试</a><a href="#tp">TP 前向链</a><a href="#knobs">调参</a><a href="#path">RCCL 路径</a><a href="#notes">机制与注意事项</a></nav>

<h2 id="tldr">结论</h2>
<ul>
<li><b>默认 RCCL 下重叠基本没有收益，常常比串行还慢。</b>真实模型场景的重叠率中位数是 {pct(hid_default)}（负数 = 比串行慢）；合成测试里 AllGather {pct(syn_hid['ag'])}、ReduceScatter {pct(syn_hid['rs'])}、AllReduce {pct(syn_hid['ar'])}、AllToAll {pct(syn_hid['a2a'])}。</li>
<li><b>原因是 GEMM 和通信抢 CU。</b>同时跑时通信中位数变慢 {x2(syn_slow_med)} 倍，GEMM 只剩 {pct(syn_keep_med)} 的吞吐（合成测试）；真实场景里 GEMM 保留中位数 {pct(keep_default)}，最差是 {esc(keep_worst[0])}，只剩 {pct(keep_worst[1]['keep'])}。</li>
<li><b>AllGather 和 AllToAll 用 ce（SDMA 注册 window）后接近理想。</b>FSDP 前向加速比 {x2(fsdp_fwd[1]['speedup'])} → {x2(fsdp_fwd[2]['speedup'])}（理想 {x2(fsdp_fwd[1]['ideal'])}），MoE DeepSeek-V3 前向 {x2(moe_fwd[1]['speedup'])} → {x2(moe_fwd[2]['speedup'])}（理想 {x2(moe_fwd[1]['ideal'])}）；MoE 场景里 GEMM 保留 {pct(min(a2a_ce))}–{pct(max(a2a_ce))}。</li>
<li><b>ReduceScatter 和 AllReduce 用 ce 更差。</b>ReduceScatter 没有 CE 路径，落到 SYM kernel；CE AllReduce 单独跑就慢约 2 倍。这两类保持默认 communicator，并尽量让通信比 GEMM 先发。</li>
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
<p class="note">“GEMM 先发”：通信晚 25% 的 GEMM 时间放行；“通信先发”：GEMM 晚 25% 的通信时间放行。三个时间比、五个大小的中位数。</p>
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

<h2 id="notes">6. 机制与注意事项</h2>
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
