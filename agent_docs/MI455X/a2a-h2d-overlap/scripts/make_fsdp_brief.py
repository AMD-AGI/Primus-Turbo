#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""make_fsdp_brief.py [DOC_DIR]: write DOC_DIR/fsdp-overlap-fix-MI455X.html, the short version of
fsdp-overlap-MI455X.html: what the default configuration does (with its chart), why, the fixes, the before / after
chart, and how the overlap changes when the GEMM leaves CUs free. Sections 1-4 take every number from
DOC_DIR/data/fsdp_matrix/noinplace (def = before, fix = after, both_e3 = the in-place variant), except the
reduce-scatter-next-to-a-copy breakdown in section 4 (DOC_DIR/data/fsdp_matrix/rs_copy), the default all-gather's
copy kernels in section 2 (DOC_DIR/data/fsdp_matrix/gemm/trace_kernels.txt), section 5 and the GEMM-side evidence in
section 2 from DOC_DIR/data/fsdp_matrix/light_gemm (d_* default, n_* fix, f_* fix with the in-place all-gather):
the runs the charts (scripts/plot_fsdp_brief.py) are drawn from; the charts are embedded, so the page loads nothing."""

import base64
import datetime
import json
import statistics
import sys
from pathlib import Path

DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
DATA = DOC / "data" / "fsdp_matrix" / "noinplace"
FIG = DOC / "data" / "fsdp_matrix" / "figures"

SCEN = [
    "AG+H2D",
    "AG+D2H",
    "RS+H2D",
    "RS+D2H",
    "AG+GEMM",
    "RS+GEMM",
    "AG+GEMM+D2H",
    "RS+GEMM+D2H",
    "RS+GEMM+H2D",
]
COPY_FIRST = ["H2D+AG", "D2H+AG"]
NAMES = ("AG", "RS", "H2D", "D2H", "GEMM")


def load(v, d=DATA):
    runs = [json.loads(p.read_text()) for p in sorted(d.glob(f"{v}_[0-9].json"))]
    assert runs, v
    out = {}
    for run in runs:
        for res in run["results"]:
            for c, x in res["components"].items():
                out.setdefault(res["combo"], {}).setdefault(c, []).append(x["ms"])
    return (
        {k: {c: statistics.median(v) for c, v in d.items()} for k, d in out.items()},
        runs[0]["meta"],
        len(runs),
    )


BEFORE, META, N_RUNS = load("def")
AFTER, _, _ = load("fix")
INPLACE, _, _ = load("both_e3")
GEMMS = ("hbl", "p256", "p224", "p192")
LIGHT = {f"{v}_{g}": load(f"{v}_{g}", DATA.parent / "light_gemm")[0] for v in "dnf" for g in GEMMS}
RS_COPY = {v: load(v, DATA.parent / "rs_copy")[0] for v in ("def", "fix", "fix_hip", "nosum", "sum")}


def ag_copy_kernels():
    """Median µs of the default all-gather's two 256-workgroup copy kernels per call: (into the scratch buffer,
    scratch buffer -> output), from the kernel trace of the bench defaults."""
    us = {}
    for line in (DATA.parent / "gemm" / "trace_kernels.txt").read_text().splitlines()[2:]:
        f = line.split(None, 6)
        if (
            len(f) == 7
            and f[2] == "256"
            and f[6] in ("__amd_rocclr_copyBufferBatch", "__amd_rocclr_copyBuffer")
        ):
            us[f[6]] = float(f[1])
    return us["__amd_rocclr_copyBufferBatch"], us["__amd_rocclr_copyBuffer"]


def own(v, combo, name):
    """Speed of ``name`` in ``combo``, % of ``name`` alone in the same light_gemm variant."""
    return 100 * LIGHT[v][name][name] / LIGHT[v][combo][name]


def pct(data, combo, name):
    """Speed of ``name`` in ``combo``, % of ``name`` alone before the fix."""
    return 100 * BEFORE[name][name] / data[combo][name]


def vals(data, combos, names):
    return [pct(data, c, n) for c in combos for n in c.split("+") if n in names]


def span(xs):
    a, b = f"{min(xs):.0f}", f"{max(xs):.0f}"
    return a if a == b else f"{a}–{b}"


def rs_us(v, combo="RS"):
    """One reduce-scatter call of rs_copy variant ``v`` in ``combo``, µs."""
    return 1000 * RS_COPY[v][combo]["RS"] / META["inner"][0]


def rs_slower(v, combo):
    """How much longer one reduce-scatter call of ``v`` takes in ``combo`` than alone: (µs, %)."""
    return rs_us(v, combo) - rs_us(v), 100 * (rs_us(v, combo) / rs_us(v) - 1)


def rs_copy_table():
    rows = [
        ("修复前：RCCL reduce-scatter kernel", "def"),
        ("修复后：all-to-all + 本卡求和", "fix"),
        ("其中 all-to-all（SDMA 跨卡搬运）", "nosum"),
        ("其中本卡求和（CU）", "sum"),
    ]

    def cell(v, combo):
        d, p = rs_slower(v, combo)
        return "不变" if abs(d) < 0.5 else f"{d:+.0f} µs（{p:+.0f}%）"

    body = "\n".join(
        f"<tr><td{' class=sub-row' if label.startswith('其中') else ''}>{label}</td><td>{rs_us(v):.0f} µs</td>"
        f"<td>{cell(v, 'RS+H2D')}</td><td>{cell(v, 'RS+D2H')}</td></tr>"
        for label, v in rows
    )
    return (
        "<table><thead><tr><th>每次 reduce-scatter 调用</th><th>单独跑</th><th>和 H2D 同时跑</th>"
        f"<th>和 D2H 同时跑</th></tr></thead><tbody>\n{body}\n</tbody></table>"
    )


def gemm_side_table():
    """GEMM next to the all-gather, % of the same GEMM alone, per all-gather variant and GEMM kernel."""
    rows = [("默认 all-gather（经暂存区）", "d"), ("修复，非原地", "n"), ("修复，原地", "f")]
    head = (
        "hipBLASLt",
        "Triton 256 CU",
        "Triton 224 CU（空 32）",
        "Triton 192 CU（空 64）",
    )
    body = "\n".join(
        f"<tr><td>{label}</td>"
        + "".join(f"<td>{own(f'{v}_{g}', 'AG+GEMM', 'GEMM'):.0f}%</td>" for g in GEMMS)
        + "</tr>"
        for label, v in rows
    )
    return (
        "<table><thead><tr><th>all-gather 旁边的 GEMM</th>"
        + "".join(f"<th>{h}</th>" for h in head)
        + f"</tr></thead><tbody>\n{body}\n</tbody></table>"
    )


def page():
    b, a = BEFORE, AFTER
    rs_gemm = [c for c in SCEN if "RS" in c and "GEMM" in c]
    ag_gemm = [c for c in SCEN if "AG" in c and "GEMM" in c]
    ag_copy = [c for c in SCEN if "AG" in c]
    rs_copy = ["RS+H2D", "RS+D2H"]
    gemm_copy = ["GEMM+H2D", "GEMM+D2H"]
    m = META
    img = {
        k: base64.b64encode((FIG / f"{k}.png").read_bytes()).decode()
        for k in ("default", "before_after", "free_cus")
    }
    free = ("p256", "p224", "p192")

    def steps(v, combo, name):
        a, b, c = (own(f"{v}_{g}", combo, name) for g in free)
        return f"GEMM 占满 CU 时 {a:.0f}%，留 32 个 CU 时 {b:.0f}%，留 64 个时 {c:.0f}%"

    rs_def = span([own(f"d_{g}", "RS+GEMM", "RS") for g in free])
    inplace_gain = span(
        [x - y for x, y in zip(vals(INPLACE, ag_gemm, ("GEMM",)), vals(a, ag_gemm, ("GEMM",)))]
    )
    tri = span([100 * LIGHT["n_hbl"]["GEMM"]["GEMM"] / LIGHT[f"n_{g}"]["GEMM"]["GEMM"] for g in free])
    copy_in, copy_out = ag_copy_kernels()
    ag_steps = " → ".join(f"{own(f'd_{g}', 'AG+GEMM', 'AG'):.0f}%" for g in free)
    gemm_steps = " → ".join(f"{own(f'd_{g}', 'AG+GEMM', 'GEMM'):.0f}%" for g in free)
    gemm_fixed = span([own(f"{v}_{g}", "AG+GEMM", "GEMM") for v in "nf" for g in free])
    hbl_extra = span([own(f"{v}_p256", "AG+GEMM", "GEMM") - own(f"{v}_hbl", "AG+GEMM", "GEMM") for v in "nf"])
    peer_mb = m["shard_mb"] * (m["world"] - 1)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MI455X：FSDP 通信与 H2D/D2H、GEMM 重叠的问题与修复</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>MI455X：FSDP 通信与 H2D/D2H、GEMM 重叠的问题与修复</h1>
<p class="sub">4 × MI455X（gfx1250）· <code>overlap_bench_v3_1.py</code> 默认配置 · {datetime.date.today().isoformat()}</p>

<h2>1 默认配置的表现</h2>
<figure><img src="data:image/png;base64,{img["default"]}" alt="默认配置下同时跑的性能"></figure>
<ul>
<li><b>通信和 GEMM 同时跑时，GEMM 损失最大。</b>reduce-scatter 旁边的 GEMM 只剩 {span(vals(b, rs_gemm, ("GEMM",)))}%，all-gather 旁边的 GEMM 剩 {span(vals(b, ag_gemm, ("GEMM",)))}%；通信本身也慢了（reduce-scatter 剩 {span(vals(b, rs_gemm, ("RS",)))}%，all-gather 剩 {span(vals(b, ag_gemm, ("AG",)))}%）。</li>
<li><b>all-gather 和 H2D/D2H 同时跑时，拷贝变慢</b>，剩 {span(vals(b, ag_copy, ("H2D", "D2H")))}%。客户 bench 是先下发通信；如果反过来先下发拷贝，all-gather 只剩 {span(vals(b, COPY_FIRST, ("AG",)))}%（图中未列出）。</li>
<li>GEMM 和拷贝同时跑时都在 {span(vals(b, gemm_copy, NAMES))}%，reduce-scatter 和拷贝同时跑时在 {span(vals(b, rs_copy, NAMES))}%，基本互不影响。</li>
</ul>

<h2>2 原因</h2>
<ul>
<li><b>拷贝变慢：和 all-gather 抢同一个 SDMA 引擎。</b>默认的 all-gather（RCCL 的 CE-Scratch 实现）用 SDMA 引擎搬数据，H2D/D2H 也被分到同一个引擎上，只能按下发顺序排队。</li>
<li><b>reduce-scatter 旁边的 GEMM 变慢：两者抢计算单元（CU）。</b>reduce-scatter 用的是 RCCL kernel（256 个 workgroup，每个占 84 KB LDS）；hipBLASLt 的 GEMM 每个 workgroup 占 266 KB LDS，一个 CU 只有 320 KB，两者放不进同一个 CU，只能轮流用。</li>
<li><b>all-gather 旁边的 GEMM 变慢：主要是 all-gather 在本卡做的拷贝占了显存带宽，不是抢 CU。</b>
<ul>
<li><b>默认 all-gather 每次都在本卡多拷两遍数据。</b>跨卡的数据走 SDMA，但要经过 RCCL 的暂存区：每次调用还要在 CU 上跑两个拷贝 kernel，先把本卡输入拷进暂存区（约 {copy_in:.0f} µs），再把暂存区拷到输出（约 {copy_out:.0f} µs）。这些拷贝和 GEMM 读写同一块显存，共用显存带宽和缓存。</li>
<li><b>拷贝越少，GEMM 越快。</b>修复后不经过暂存区，只剩本卡那一块要从输入拷到输出，GEMM 从 {span(vals(b, ag_gemm, ("GEMM",)))}% 升到 {span(vals(a, ag_gemm, ("GEMM",)))}%；all-gather 原地做、这一块也不用拷，升到 {span(vals(INPLACE, ag_gemm, ("GEMM",)))}%。</li>
<li><b>给通信空出 CU，GEMM 也恢复不了。</b>第 5 节让 GEMM 让出 32、64 个 CU：拷贝 kernel 有了空闲 CU，all-gather 自己变快（{ag_steps}），GEMM 却没有恢复（{gemm_steps}）。所以 GEMM 的损失不是因为缺 CU，而是两者共用显存带宽和缓存。</li>
<li><b>原地修复后剩下的约 {100 - min(vals(INPLACE, ag_gemm, ("GEMM",))):.0f}%</b>：这时 all-gather 只剩 SDMA 把对端数据写进本卡显存（每次 {peer_mb} MiB）和两个单线程的握手 kernel。这部分没有拆开测，也没有采硬件计数器，推测同样是显存带宽。</li>
</ul></li>
</ul>

<h2>3 修复方式</h2>
<ol>
<li><b>all-gather 放到 CE 通信器上。</b>通信器设置 <code>cta_policy=ZERO</code>，输入、输出缓冲区用 <code>ncclMemAlloc</code> 分配并注册为对称 window。这样跨卡的数据由 SDMA 直接写到各卡的输出缓冲区，不经过暂存区。本卡那一块还要从输入拷到输出，这一步仍在 CU 上跑；all-gather 原地做（输入就是输出里本卡那一块，FSDP2 本来就是这样）可以省掉这一步，GEMM 再快约 {inplace_gain} 个点，但不是必须的。</li>
<li><b>reduce-scatter 改成 CE 通信器上的 all-to-all，再在本卡求和。</b>跨卡搬运交给 SDMA，不再用占 CU 的 RCCL kernel。</li>
<li><b>H2D/D2H 放到单独的 SDMA 引擎。</b>通信用引擎 0–2，拷贝放到引擎 3，不再和通信排队。HIP 没有选择引擎的接口，目前通过 HSA 的 <code>hsa_amd_memory_async_copy_on_engine</code> 实现。</li>
</ol>

<h2>4 修复前后对比</h2>
<figure><img src="data:image/png;base64,{img["before_after"]}" alt="修复前后对比"></figure>
<ul>
<li><b>GEMM</b>：所有场景 ≥ {min(vals(a, SCEN, ("GEMM",))):.0f}%，修复前最低 {min(vals(b, SCEN, ("GEMM",))):.0f}%。</li>
<li><b>H2D/D2H</b>：所有场景 {span(vals(a, SCEN, ("H2D", "D2H")))}%。</li>
<li><b>all-gather</b>：比修复前单独跑还快（{span(vals(a, SCEN, ("AG",)))}%）。拷贝先下发时也不再被堵，从 {span(vals(b, COPY_FIRST, ("AG",)))}% 变成 {span(vals(a, COPY_FIRST, ("AG",)))}%。</li>
<li><b>斜线柱 = all-gather 再改成原地</b>：和深色柱只差一个 kernel，即 all-gather 每次在本卡 CU 上把 {m["shard_mb"]} MiB 从输入拷到输出（原地时输入就是输出里本卡那一块，不用拷）。省掉它，旁边的 GEMM 从 {span(vals(a, ag_gemm, ("GEMM",)))}% 升到 {span(vals(INPLACE, ag_gemm, ("GEMM",)))}%，all-gather 自己也再快一点（{span(vals(a, SCEN, ("AG",)))}% → {span(vals(INPLACE, SCEN, ("AG",)))}%），H2D/D2H 不变。reduce-scatter 不受影响，那几组没画。</li>
<li><b>reduce-scatter</b>：和 GEMM 同时跑时从 {span(vals(b, rs_gemm, ("RS",)))}% 变成 {span(vals(a, rs_gemm, ("RS",)))}%；和拷贝同时跑时反而从 {span(vals(b, rs_copy, ("RS",)))}% 降到 {span(vals(a, rs_copy, ("RS",)))}%，原因见下。</li>
</ul>

<h3>为什么 reduce-scatter 和 H2D/D2H 同时跑时反而变慢</h3>
<p>我们把修复后的 reduce-scatter 拆成两半（只做 all-to-all、只做求和），分别和拷贝同时跑。下表是单独一组测试，各 {N_RUNS} 次取中位数：</p>
{rs_copy_table()}
<ol>
<li><b>修复后的 reduce-scatter 单独跑就比修复前慢一点</b>（{rs_us("fix"):.0f} µs 对 {rs_us("def"):.0f} µs）。RCCL 的 kernel 一边搬一边加；all-to-all 版要先把 {m["world"]} 块数据都收到本卡，再读一遍做求和，求和每次约 {rs_us("sum"):.0f} µs。</li>
<li><b>拷贝和 all-to-all 同时用 SDMA 搬数据，跨卡搬运被分走一部分带宽。</b>拷贝放到引擎 3 以后，两者是真正同时进行的。H2D 的影响大：all-to-all 每次多花约 {rs_slower("nosum", "RS+H2D")[0]:.0f} µs（+{rs_slower("nosum", "RS+H2D")[1]:.0f}%），基本就是整个 reduce-scatter 多出来的时间。D2H 的影响小（约 {rs_slower("nosum", "RS+D2H")[0]:.0f} µs，+{rs_slower("nosum", "RS+D2H")[1]:.0f}%）。求和不受拷贝影响。修复前的 RCCL kernel 旁边有 H2D 时也慢 {rs_slower("def", "RS+H2D")[1]:.0f}%，说明 H2D 本来就会拖慢跨卡搬运，只是 SDMA 搬运受的影响更大。</li>
</ol>
<p>所以 D2H 场景只降几个点，两项各占一部分；H2D 场景降得多，主要是第 2 项。</p>
<p><b>这是把拷贝放到单独引擎的代价，但比不放划算。</b>如果拷贝和通信仍用同一个引擎（HIP 默认），reduce-scatter 几乎不变（+{span([rs_slower("fix_hip", f"RS+{c}")[1] for c in ("H2D", "D2H")])}%），代价转到拷贝上：拷贝只剩 {span([100 * RS_COPY["def"][c][c] / RS_COPY["fix_hip"][f"RS+{c}"][c] for c in ("H2D", "D2H")])}%；拷贝先下发时，reduce-scatter 还要等整批拷贝做完，{m["inner"][0]} 次调用从约 {RS_COPY["fix_hip"]["RS"]["RS"]:.1f} ms 变成 {span([RS_COPY["fix_hip"][f"{c}+RS"]["RS"] for c in ("H2D", "D2H")])} ms。</p>

<h2>5 补充：GEMM 占满 CU 资源的影响</h2>
<p>为了区分“抢 CU”和“抢显存带宽”，我们把 bench 里的 GEMM 换成 Primus-Turbo 的 Triton 常驻 GEMM，只改它用多少个 CU，空出来的 CU 留给通信的 kernel。这个 GEMM 只有 hipBLASLt 约 {tri}% 的速度，只用来验证原因，不建议替换。在 6144³ 下它用 256、224、192 个 CU 速度相同（576 个 tile 都要分 3 轮跑完），所以三档之间只有空闲 CU 数不同。</p>
<figure><img src="data:image/png;base64,{img["free_cus"]}" alt="GEMM 给通信留出 CU 时"></figure>
<p><b>通信这边</b>（图中，通信速度 ÷ 同一组单独跑的速度）：</p>
<ul>
<li><b>默认 all-gather</b> 每次要用 CU 把数据拷进、拷出暂存区：{steps("d", "AG+GEMM", "AG")}。</li>
<li><b>修复后的 all-gather</b> 每次要用 CU 把本卡那一块从输入拷到输出：{steps("n", "AG+GEMM", "AG")}。</li>
<li><b>修复后的 reduce-scatter</b> 每次要在 CU 上求和：{steps("n", "RS+GEMM", "RS")}。</li>
<li><b>默认 reduce-scatter</b> 的 RCCL kernel 本身要 256 个 workgroup、每个占 84 KB LDS，留 64 个 CU 也不够它用，变化不明显（{rs_def}%）。</li>
</ul>
<p><b>GEMM 这边</b>（GEMM 速度 ÷ 同一个 GEMM 单独跑的速度；这是单独一组测试，hipBLASLt 一列和第 4 节的数字略有出入）：</p>
{gemm_side_table()}
<ul>
<li>空出 CU 对 GEMM 没有帮助：默认 all-gather 旁边的 Triton GEMM 一直在 {span([own(f"d_{g}", "AG+GEMM", "GEMM") for g in free])}%。</li>
<li>GEMM 保留多少，看 all-gather 在本卡拷了多少数据：去掉暂存区后 Triton GEMM 回到 {gemm_fixed}%。</li>
<li>hipBLASLt 比 Triton 多掉 {hbl_extra} 个点：它的速度接近 Triton 的两倍，对显存带宽更敏感；它还把每个 CU 的寄存器占满，通信 kernel 只能插在它的 workgroup 之间。这两点没有拆开。</li>
</ul>
<p><b>结论</b>：通信不只用 SDMA，也要在 CU 上跑 kernel。GEMM 把 CU 的寄存器、LDS 占满时，这些 kernel 只能等 GEMM 的 workgroup 结束才能开始，通信就会变慢；GEMM 给通信留出 CU，通信就能恢复。GEMM 自己的损失则主要看通信在本卡做了多少拷贝，留出 CU 帮不了它，要靠减少拷贝（第 3 节的修复）。这一节的数据用 tas-20261201 镜像（跑 Triton 需要），它加载的 RCCL 和前面几节是同一个库（2.32.3）。</p>

<h2>说明</h2>
<ul>
<li><b>测试方式</b>：4 × MI455X，RCCL 2.32.3。<code>overlap_bench_v3_1.py</code> 用默认参数：每卡 shard {m["shard_mb"]} MiB，拷贝 {m["copy_mb"]} MiB，GEMM bf16 {m["gemm_n"]}³。修复前后在同一个 job 里交替运行，各 {N_RUNS} 次取中位数。百分比 = 同时跑时的速度 ÷ 修复前该组件单独跑的速度。</li>
<li><b>验证状态</b>：修复已在 bench 里验证了正确性和性能。接入训练还需要三件事：
<ul>
<li>all-gather 的输入、输出缓冲区改用上面的分配器并注册为 window；</li>
<li>走 HSA 接口的拷贝要和 HIP stream 做同步；</li>
<li>all-to-all 版 reduce-scatter 每卡要多一块 {m["world"]} × shard 的接收缓冲区。</li>
</ul></li>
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
h3{font-size:16px;font-weight:600;margin:24px 0 8px}
table{border-collapse:collapse;margin:10px 0;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:6px 14px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-weight:600}
td.sub-row{padding-left:30px;color:var(--muted)}
.sub{color:var(--muted);font-size:13px}
ul,ol{padding-left:22px;margin:8px 0}
li{margin:6px 0}
b{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
figure{margin:12px 0}
figure img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}
"""


def main():
    out = DOC / "fsdp-overlap-fix-MI455X.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
