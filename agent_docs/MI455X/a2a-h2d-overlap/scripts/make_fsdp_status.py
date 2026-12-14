###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_fsdp_status.py [DOC_DIR]: write DOC_DIR/fsdp-overlap-status-MI455X.html, the latest performance of the
customer bench (overlap_bench_v3_1.py) in the customer image. Every number comes from DOC_DIR/data/fsdp_status_e15-02:
status/ (cust = the customer script untouched, def = the bench defaults plus the four copy-first scenarios, fix = the
fixes of fsdp-overlap-fix-MI455X.html), probes/, h2d_d2h/gpus.txt (the customer's examples/05-h2d-d2h), env.json.
The chart is drawn into data/fsdp_status_e15-02/figures/status.png (matplotlib; CJK_FONT_DIR must hold
NotoSansCJKsc-Regular.otf and NotoSansCJKsc-Bold.otf) and embedded, so the page loads nothing."""

import base64
import datetime
import json
import os
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
DATA = DOC / "data" / "fsdp_status_e15-02"
FIG = DATA / "figures"
ENV = json.loads((DATA / "env.json").read_text())

NAMES = {"AG": "all-gather", "RS": "reduce-scatter", "H2D": "H2D", "D2H": "D2H", "GEMM": "GEMM"}
COLOR = {"AG": "#e8833a", "RS": "#e8833a", "H2D": "#3b82c4", "D2H": "#3b82c4", "GEMM": "#3a9a5b"}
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
COPY_FIRST = ["H2D+AG", "D2H+AG", "H2D+RS", "D2H+RS"]


def runs_of(v, d):
    """Rates of variant ``v`` in ``d``: {combo: {component: [rate per run]}}, the number of runs, the bench meta."""
    paths = sorted(d.glob(f"{v}_[0-9].json"))
    assert paths, (d, v)
    rates = {}
    for p in paths:
        for res in json.loads(p.read_text())["results"]:
            for c, x in res["components"].items():
                rates.setdefault(res["combo"], {}).setdefault(c, []).append(x["rate"])
    return rates, len(paths), json.loads(paths[0].read_text())["meta"]


def load(v, d):
    """Median rate per combo / component of variant ``v`` in ``d``, the number of runs, the bench meta."""
    rates, n, meta = runs_of(v, d)
    return {k: {c: statistics.median(x) for c, x in comps.items()} for k, comps in rates.items()}, n, meta


NOW, N_NOW, META = load("def", DATA / "status")
CUST, N_CUST, _ = load("cust", DATA / "status")
FIX, N_FIX, _ = load("fix", DATA / "status")


def probe(sub, v):
    return load(v, DATA / "probes" / sub)[0]


def pct(d, s, c, base=None):
    """Rate of component ``c`` in combo ``s`` of ``d``, % of ``c`` alone in ``base`` (default: ``d`` itself)."""
    return 100 * d[s][c] / (base or d)[c][c]


def span(xs, fmt=".0f"):
    a, b = f"{min(xs):{fmt}}", f"{max(xs):{fmt}}"
    return a if a == b else f"{a}–{b}"


def pcts(d, combos, comps, base=None):
    return [pct(d, s, c, base) for s in combos for c in s.split("+") if c in comps]


def title(s):
    return " + ".join(NAMES[c] for c in s.split("+"))


def heading(s):
    return f"{title(s)}（{NAMES[s.split('+')[0]]} 先下发）" if s in COPY_FIRST else title(s)


# --- chart -----------------------------------------------------------------------------------------------------
HEAD, SEP, IN_PER_UNIT, TOP_IN, BOTTOM_IN = 0.75, 0.2, 0.364, 1.1, 0.65
WIDTH, ROW = 0.5, 0.66


def chart(path, title_, note, groups, data, xmax, legend):
    """One bar per component of each combo in ``groups``: its rate in ``data``, % of the component alone."""
    units = sum(HEAD + SEP + ROW * len(s.split("+")) for s in groups)
    h = units * IN_PER_UNIT + TOP_IN + BOTTOM_IN
    fig, ax = plt.subplots(figsize=(10, h), dpi=130)
    y, ticks, labels = 0.0, [], []
    for s in groups:
        ax.text(-0.15, y + 0.25, heading(s), ha="left", va="center", fontsize=10.5, fontweight="bold",
                transform=ax.get_yaxis_transform(), clip_on=False)
        y += HEAD
        for c in s.split("+"):
            v = pct(data, s, c)
            ax.barh(y, v, height=WIDTH, color=COLOR[c], linewidth=0)
            ax.text(v + 1.2 * xmax / 165, y, f"{v:.0f}%", va="center", fontsize=8.5, fontweight="bold")
            ticks.append(y)
            labels.append(NAMES[c])
            y += ROW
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
    ax.set_xlabel("同时跑时的速度（单独跑 = 100%）")
    fig.subplots_adjust(left=0.17, right=0.97, top=1 - TOP_IN / h, bottom=BOTTOM_IN / h)
    fig.text(0.02, 1 - 0.19 / h, title_, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.475 / h, note, fontsize=9.5, va="top", color="#444")
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.015, 1 - 0.69 / h), ncol=len(legend),
               fontsize=9.5, frameon=False)
    FIG.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("WROTE", path)


def draw():
    for w in ("Regular", "Bold"):
        font_manager.fontManager.addfont(str(Path(os.environ["CJK_FONT_DIR"]) / f"NotoSansCJKsc-{w}.otf"))
    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    chart(
        FIG / "status.png",
        "MI455X 4 卡：客户镜像、默认配置下同时跑的性能",
        f"客户 bench 的全部重叠场景，外加 4 个拷贝先下发的场景；每个组件同时跑时的速度，单独跑 = 100%；"
        f"{N_NOW} 次运行取中位数",
        BENCH + COPY_FIRST,
        NOW,
        115,
        [
            Patch(color=COLOR["AG"], label="通信"),
            Patch(color=COLOR["H2D"], label="H2D / D2H 拷贝"),
            Patch(color=COLOR["GEMM"], label="GEMM"),
        ],
    )


# --- page ------------------------------------------------------------------------------------------------------
def customer_copy():
    """The customer's examples/05-h2d-d2h: ({'H2D': [per GPU alone], 'D2H': [...]}, {'H2D': per-GPU mean with all 4
    copying at once, 'D2H': ...})."""
    text = (DATA / "h2d_d2h" / "gpus.txt").read_text()
    alone = {"H2D": [], "D2H": []}
    for m in re.finditer(r"^\d+\s+\S+\s+(\S+)\s+(\S+)", text, re.M):
        alone["H2D"].append(float(m[1]))
        alone["D2H"].append(float(m[2]))
    m = re.search(r"^all (\d+)\s+\(sum\)\s+(\S+)\s+(\S+)", text, re.M)
    n = int(m[1])
    return alone, {"H2D": float(m[2]) / n, "D2H": float(m[3]) / n}


def solo_table():
    alone, together = customer_copy()
    rows = [("AG", "GB/s"), ("RS", "GB/s"), ("H2D", "GB/s"), ("D2H", "GB/s"), ("GEMM", "TFLOPS")]
    body = []
    for c, unit in rows:
        one, four = (span(alone[c], ".1f"), f"{together[c]:.1f}") if c in alone else ("—", "—")
        body.append(
            f"<tr><td>{NAMES[c]}（{unit}）</td><td>{NOW[c][c]:.0f}</td><td>{one}</td><td>{four}</td></tr>"
        )
    return (
        "<table><thead><tr><th>单独跑</th><th>bench（4 卡同时，每卡）</th>"
        "<th>客户 05-h2d-d2h 单卡</th><th>客户 05-h2d-d2h 4 卡同时（每卡）</th></tr></thead><tbody>\n"
        + "\n".join(body)
        + "\n</tbody></table>"
    )


def fix_table():
    rows = [
        ("all-gather 单独跑", "AG", "AG"),
        ("all-gather + GEMM：all-gather", "AG+GEMM", "AG"),
        ("all-gather + GEMM：GEMM", "AG+GEMM", "GEMM"),
        ("reduce-scatter 单独跑", "RS", "RS"),
        ("reduce-scatter + GEMM：reduce-scatter", "RS+GEMM", "RS"),
        ("reduce-scatter + GEMM：GEMM", "RS+GEMM", "GEMM"),
    ]
    body = "\n".join(
        f"<tr><td>{label}</td><td>{pct(NOW, s, c):.0f}%</td><td>{pct(FIX, s, c, NOW):.0f}%</td></tr>"
        for label, s, c in rows
    )
    copies = span(pcts(FIX, BENCH + COPY_FIRST, ("H2D", "D2H"), NOW))
    return (
        "<table><thead><tr><th>占默认配置单独跑的速度</th><th>默认配置</th><th>原修复方案</th></tr></thead>"
        f"<tbody>\n{body}\n<tr><td>H2D/D2H，所有场景</td><td>{span(pcts(NOW, BENCH + COPY_FIRST, ('H2D', 'D2H')))}%</td>"
        f"<td>{copies}%</td></tr>\n</tbody></table>"
    )


def env_text():
    fw = "，".join(f"{k} {ENV[k]}" for k in ("BIOS", "IFWI", "PMFW", "amdgpu-dkms"))
    return (
        f"4 × MI455X（节点 {ENV['host']}，{fw}），客户镜像 <code>{ENV['image']}</code>（ROCm {ENV['rocm']}，"
        f"PyTorch {ENV['torch']}，RCCL {ENV['rccl']}），{ENV['date']} 测试"
    )


def page():
    n, m = NOW, META
    ag_first = ["H2D+AG", "D2H+AG"]
    rs_first = ["H2D+RS", "D2H+RS"]
    triples = [s for s in BENCH if s.count("+") == 2]
    common = [(s, c) for s in BENCH for c in s.split("+")]
    cust_diff = max(abs(pct(CUST, s, c) - pct(n, s, c)) for s, c in common)
    per_run = runs_of("def", DATA / "status")[0]
    gemm_spread = {s: span([100 * x / n["GEMM"]["GEMM"] for x in per_run[s]["GEMM"]]) for s in ("AG+GEMM", "RS+GEMM")}
    knobs = [probe("probe", v) for v in ("fce", "ms")] + [
        probe("probe2", v) for v in ("ag_chunk", "ag_coop", "ag_async0", "ag_async1", "ag_icp")
    ]
    ch16 = probe("ch", "ch16")
    n_ch = load("ch16", DATA / "probes" / "ch")[1]
    ce_rs = probe("probe2", "rsce_on")["RS"]["RS"]
    img = base64.b64encode((FIG / "status.png").read_bytes()).decode()
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：客户镜像下 FSDP 通信与 H2D/D2H、GEMM 重叠的最新性能</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>MI455X：客户镜像下 FSDP 通信与 H2D/D2H、GEMM 重叠的最新性能</h1>
<p class="sub">4 × MI455X（gfx1250）· <code>overlap_bench_v3_1.py</code> 默认配置 · 客户镜像 ROCm {ENV['rocm']} · {datetime.date.today().isoformat()}</p>

<h2>结论</h2>
<ul>
<li><b>H2D/D2H 不受通信影响。</b>所有重叠场景里拷贝都是 {span(pcts(n, BENCH + COPY_FIRST, ("H2D", "D2H")))}%；先下发拷贝时，all-gather 也有 {span(pcts(n, ag_first, ("AG",)))}%，reduce-scatter {span(pcts(n, rs_first, ("RS",)))}%。</li>
<li><b>主要的损失在通信和 GEMM 同时跑。</b>all-gather + GEMM 时 GEMM 剩 {pct(n, "AG+GEMM", "GEMM"):.0f}%、all-gather 剩 {pct(n, "AG+GEMM", "AG"):.0f}%；reduce-scatter + GEMM 时 GEMM 剩 {pct(n, "RS+GEMM", "GEMM"):.0f}%、reduce-scatter 剩 {pct(n, "RS+GEMM", "RS"):.0f}%。再加上 H2D/D2H 也一样（三者同时跑时 GEMM {span(pcts(n, triples, ("GEMM",)))}%）。</li>
<li><b>单独跑</b>：all-gather {n["AG"]["AG"]:.0f} GB/s，reduce-scatter {n["RS"]["RS"]:.0f} GB/s，H2D {n["H2D"]["H2D"]:.0f} GB/s，D2H {n["D2H"]["D2H"]:.0f} GB/s，GEMM {n["GEMM"]["GEMM"]:.0f} TFLOPS。</li>
<li><b>原修复方案不建议整体使用。</b>其中的 CE all-gather 在客户镜像里只有默认的 {pct(FIX, "AG", "AG", n):.0f}%。只有 reduce-scatter 改成 all-to-all 有收益：旁边的 GEMM 从 {pct(n, "RS+GEMM", "GEMM"):.0f}% 升到 {pct(FIX, "RS+GEMM", "GEMM", n):.0f}%，代价是 reduce-scatter 单独跑慢 {100 - pct(FIX, "RS", "RS", n):.0f}%，值不值要看训练里哪边更关键（第 3 节）。</li>
</ul>

<h2>1 单独跑的速度</h2>
{solo_table()}
<ul>
<li>all-gather、reduce-scatter 是 NCCL 的 busbw；bench 里 4 张卡同时跑。每卡 shard {m["shard_mb"]} MiB，拷贝每次 {m["copy_mb"]} MiB，GEMM bf16 {m["gemm_n"]}³。</li>
<li>D2H {n["D2H"]["D2H"]:.0f} GB/s，和客户的 <code>examples/05-h2d-d2h</code> 一致。bench 的 H2D 介于 05-h2d-d2h 单卡和 4 卡同时之间：4 张卡同时从主机拷贝时，每卡的 H2D 会降下来。</li>
</ul>

<h2>2 同时跑的性能</h2>
<figure><img src="data:image/png;base64,{img}" alt="客户镜像、默认配置下同时跑的性能"></figure>
<ul>
<li><b>拷贝不受影响的原因</b>：客户镜像里的 RCCL 对这个大小的 all-gather、reduce-scatter 都用 RING kernel（256 个 workgroup），不用 SDMA 引擎搬数据，所以不和 H2D/D2H 抢引擎。</li>
<li><b>通信和 GEMM 互相拖慢</b>：通信 kernel 在 CU 上跑，和 GEMM 同时跑时两边都慢；all-gather 和 reduce-scatter 两组表现基本一样。</li>
<li><b>不只是 CU 不够</b>：把 RCCL 的 channel 数限到 16（<code>NCCL_MAX_NCHANNELS=16</code>，只用 16 个 workgroup，{n_ch} 次运行），all-gather 只剩单独跑的 {pct(ch16, "AG", "AG", n):.0f}%，旁边的 GEMM 也只回到 {pct(ch16, "AG+GEMM", "GEMM"):.0f}%（reduce-scatter 旁边 {pct(ch16, "RS+GEMM", "GEMM"):.0f}%）。具体原因这次没有查：客户镜像里的 rocprofv3 1.5.1 启动就报错，采不到 kernel trace。</li>
<li>GEMM 和拷贝同时跑时都在 {span(pcts(n, ["GEMM+H2D", "GEMM+D2H"], NAMES))}%，互不影响。</li>
<li>通信旁边的 GEMM 每次运行有波动：{N_NOW} 次里 all-gather 旁边 {gemm_spread["AG+GEMM"]}%，reduce-scatter 旁边 {gemm_spread["RS+GEMM"]}%；图和表用中位数。</li>
</ul>

<h2>3 原修复方案在客户镜像里</h2>
<p>原修复方案见 <code>fsdp-overlap-fix-MI455X.html</code>：all-gather 放到 CE 通信器上，reduce-scatter 改成 all-to-all 加本地求和，H2D/D2H 放到单独的 SDMA 引擎。下表是它在客户镜像里的效果，{N_FIX} 次运行取中位数，以默认配置单独跑为 100%：</p>
{fix_table()}
<ul>
<li><b>CE all-gather 慢</b>：单独跑只有 {FIX["AG"]["AG"]:.0f} GB/s，默认是 {n["AG"]["AG"]:.0f} GB/s。试过 <code>RCCL_FORCE_CE</code>、<code>RCCL_CE_MULTI_STREAMS</code>、<code>NCCL_CE_CHUNK_SIZE</code>、<code>RCCL_CE_COOP_LAUNCH</code>、<code>RCCL_CE_BATCH_ASYNC_ENABLE</code>、<code>NCCL_CE_INTRA_GPU_MEMCPY_ENABLE</code>，都在 {span([k["AG"]["AG"] for k in knobs])} GB/s。它和 GEMM 同时跑时 GEMM 也没有改善（{pct(FIX, "AG+GEMM", "GEMM", n):.0f}%）。</li>
<li><b>reduce-scatter 改 all-to-all</b>：旁边的 GEMM 从 {pct(n, "RS+GEMM", "GEMM"):.0f}% 升到 {pct(FIX, "RS+GEMM", "GEMM", n):.0f}%；reduce-scatter 单独跑慢 {100 - pct(FIX, "RS", "RS", n):.0f}%，和 GEMM 同时跑时从 {pct(n, "RS+GEMM", "RS"):.0f}% 变成 {pct(FIX, "RS+GEMM", "RS", n):.0f}%。客户镜像的 RCCL 里这个 all-to-all 选的是 DDA，不是 CE。</li>
<li><b>新 RCCL 自带的 copy-engine reduce-scatter</b>（<code>RCCL_CE_REDUCESCATTER=1</code>）只有 {ce_rs:.0f} GB/s，不能用。</li>
</ul>

<h2>说明</h2>
<ul>
<li><b>测试方式</b>：{env_text()}。<code>overlap_bench_v3_1.py</code> 用默认参数，{N_NOW} 次运行取中位数。百分比 = 同时跑时的速度 ÷ 该组件单独跑的速度；第 3 节以默认配置单独跑为 100%。</li>
<li><b>数据</b>：图和表用的是 bench 的默认配置，即客户脚本加 4 个拷贝先下发的场景。客户脚本原样跑了 {N_CUST} 次，和 bench 默认配置相差不超过 {cust_diff:.0f} 个点。bench 每次运行前逐位核对 all-gather、reduce-scatter（原修复方案还有 H2D/D2H）的结果，全部通过。</li>
<li><b>数据和脚本</b>：<code>data/fsdp_status_e15-02/</code>（含 RCCL 选路日志 <code>path.txt</code> 和本页用的 bench <code>overlap_bench_v3_1_fix.py</code>），本页由 <code>scripts/make_fsdp_status.py</code> 生成。</li>
</ul>
</main>
</body>
</html>
"""


CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#3d444d}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.7 -apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:920px;margin:0 auto;padding:36px 22px 72px}
h1{font-size:25px;font-weight:600;margin:0 0 6px;line-height:1.3}
h2{font-size:19px;font-weight:600;margin:36px 0 10px;padding-top:12px;border-top:1px solid var(--line)}
table{border-collapse:collapse;margin:10px 0;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:6px 14px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-weight:600}
.sub{color:var(--muted);font-size:13px}
ul,ol{padding-left:22px;margin:8px 0}
li{margin:6px 0}
b{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
figure{margin:12px 0}
figure img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}
"""


def main():
    draw()
    out = DOC / "fsdp-overlap-status-MI455X.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
