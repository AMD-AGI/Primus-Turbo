# Prompt：在 4 卡 MI455X 上继续 Zero* collective + GEMM（3 kernel）

把下面整段发给在 **有 4 张可用 MI455X（gfx1250）的机器**上的 agent。
开发机（ctheliosr-rck-g02-e15-01）的 GPU 2→3 P2P 是坏的，跨卡测试和 3 kernel 性能测试必须换机器。

---

你在一台 **有 4 张可用 MI455X（gfx1250）** 的机器上，继续 Primus-Turbo 的 Zero* collective + GEMM（3 kernel：post → GEMM → join）工作。

**顺序硬性要求：先正确性，再 3 kernel 性能基线，再按 iteration rules 做单变量优化。不要跳步，不要同时改多处。**

## 0. 当前状态（只读）

### 已经完成（开发机，单卡 / 共卡）

- 分支：`optimize/zero_gemm_hip_gfx1250_20261212`，HEAD 约 `480b6213`（若远程已更新，以 `git log` 为准）。
- GEMM：旧实现已删，从 HipKittens `aa66af16` 的 `12_gemm_two_waves` **整档移植**（去掉 4×4 cluster）。CDNA5 头文件原样拷贝在 `zero/csrc/hipkittens/`，**不再 include `3rdparty/hipkittens`**。
- 单卡：`test_zero_gemm_gfx1250.py` + `test_zero_collective_poster.py` **53 passed**。
- 两 rank 共一张卡：`hip` / `flydsl` / `mixed` **全部通过**（完整 3 kernel 协议在卡内拷贝路径上是对的）。
- 单卡 TP4 tile bench（20 shapes，TFLOPS geomean）：HIP op **2441.9**，HIP tile 2498.8，FlyDSL Zero* op 2474.4，hipBLASLt 1973.7。与上游 rung 12（带 cluster）在可比形状上持平。
- 优化 campaign：`agent/workspace/zero_gemm_hip_gfx1250_20261212/`，working code = **round 4**。
- 设计说明：`zero/docs/collective-hip/DESIGN.md`。

### 本机必须补上的（跨卡从未在健康链路上验证过 round-4 GEMM）

1. 真正的 4 卡正确性（含完整套件，不要只跑 `--quick`）。
2. 3 kernel 完整算子（`zero_hip`）的 4 卡性能基线，并与 `zero`（FlyDSL）/`sdma` 对照。
3. Review 里标出的正确性风险（见 §4）先修或先用测试证伪，再开性能轮。

### 架构一句话

每次 `zero_ag_gemm` / `zero_gemm_rs` 在当前 stream 上排队三个 kernel：

1. **post**：GPU 往用户态 SDMA 队列写 COPY / FENCE（RS 还有 POLL_REGMEM），敲 doorbell。
2. **GEMM**：HK rung 12 tile；AG peer 等 flag；RS peer 写 staging 并 bump counter，own 等 partial 再加。
3. **join**：等本 rank 发出的拷贝全部完成。

Python：`primus_turbo/zero/collective_gemm.py`。C++：`zero/csrc/{collective,gemm,sdma}/`。

## 1. 环境硬性要求

1. 镜像优先：`amdprimus/amdprimus:gfx1250-minimax-poc-rocm10.3.0a20261117-bkc.20261130`（与开发机一致）。其他 gfx1250 容器需确认 HIP/clang 能编过 `zero/build.sh`。
2. **所有 Zero* 进程必须 `HSA_ENABLE_SDMA=0`**（ROCr 自带的 SDMA 会和用户态队列抢引擎）。
3. 有 `gpulock` 就所有 GPU 作业走它；`timeout` 放在 `docker exec` 里面。不要动别人的进程。
4. 拉代码前先确认分支已 push；若没有，向提交人要分支 tip 或 patch。

```bash
cd Turbo-Zero   # 或仓库实际路径
git fetch origin
git checkout optimize/zero_gemm_hip_gfx1250_20261212
git submodule update --init --recursive   # 主库其它部分可能仍需要；zero 扩展本身不依赖 3rdparty/hipkittens
git log --oneline -5
```

### 构建

```bash
# 第一次：全量 gfx1250（也会编 primus_turbo.zero._C）
MAX_JOBS=64 GPU_ARCHS=gfx1250 python3 setup.py build_ext --inplace
python3 -c "import primus_turbo.zero._C.collective as z; print(z.gemm_tiles())"
# 期望：[[256, 256, 128, 2, 4]]   # 只有这一个 tile；不是旧的 256x256x32 / 64x64
```

之后只改 `zero/csrc`：用 `zero/build.sh`（`PRIMUS_TURBO_ZERO_ONLY=1`），通常几秒到十几秒。

### 开工前冒烟（确认 4 卡 P2P / RCCL 健康）

```bash
# 单进程：双向拷贝应对且数据正确
python3 - <<'PY'
import os, time, torch
os.environ.setdefault("HSA_ENABLE_SDMA","0")
n=torch.cuda.device_count(); assert n>=4, n
for i,j in [(0,1),(1,0),(0,2),(2,3),(3,2)]:
    a=torch.arange(1<<20, device=f"cuda:{i}", dtype=torch.float32)
    b=a.to(f"cuda:{j}"); torch.cuda.synchronize(i); torch.cuda.synchronize(j)
    assert torch.equal(b.cpu(), a.cpu()), (i,j)
    print(f"ok {i}->{j}")
print("p2p ok")
PY

# 4 rank：RCCL 小 all_reduce 应立刻返回（开发机 GPU2/3 会挂在这一步）
torchrun --nproc_per_node 4 -c '
import os,torch,torch.distributed as dist
r=int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(r)
dist.init_process_group("nccl")
x=torch.ones(1024,device="cuda"); dist.all_reduce(x); torch.cuda.synchronize()
print("rank",r,"ok",x[0].item()); dist.barrier(); import os; os._exit(0)
' 2>/dev/null || true
# 若上面 -c 不可用，写一个 10 行脚本做同样的事
```

P2P 或 RCCL 不通就**停**，先换卡 / 换机，不要查 Zero 代码。

## 2. 正确性（必须先全部通过）

```bash
export HSA_ENABLE_SDMA=0

# 单卡回归（应 53 passed）
pytest -x -q zero/tests/test_zero_gemm_gfx1250.py zero/tests/test_zero_collective_poster.py

# 共卡（协议在卡内路径）
for be in hip flydsl mixed; do
  torchrun --nproc_per_node 2 zero/tests/test_zero_collective_gemm_gfx1250.py --share-gpu --backend $be
done

# 4 卡：先 quick，再完整套件（完整套件含 poison bank、大 shape、chunks 切换；能抓 AG 读到 L2 旧数据）
for be in hip flydsl mixed; do
  torchrun --nproc_per_node 4 zero/tests/test_zero_collective_gemm_gfx1250.py --quick --backend $be
  torchrun --nproc_per_node 4 zero/tests/test_zero_collective_gemm_gfx1250.py --backend $be
done
```

**失败排查顺序**见 `DESIGN.md` 与旧 prompt 习惯：

- 全错 → `tdm_load` / 转置坐标 / `for_each_chunk` 行列。
- 只 N/K tail 错 → TDM bounds / epilogue 遮罩。
- 挂住 → `spin_until_ge` 约每 10s 打 `flag wait timeout`；也可用 `Poster.queue_state()` 看 ring 的 rptr/wptr/done。
- AG/RS 错但 plain GEMM 对 → `schedule.cuh` 行地址 / `AddPartialsEpilogue`。
- 完整套件 poison 失败、quick 通过 → 高度怀疑 §4.2（AG 读 bank 无 acquire）。

`timeout` 杀掉 torchrun 后 rank 可能残留占卡；容器里 `pkill -9 -f test_zero_collective_gemm`（或对应脚本名）。

## 3. 3 kernel 性能基线（正确性通过后）

主指标是完整算子的 **`fused`（µs，越低越好）**；同时记 `fgemm` / `fcomm` / `speedup=serial/fused`。
重叠好时 `fused ≈ max(fgemm, fcomm)`。

```bash
export HSA_ENABLE_SDMA=0

# 单卡 tile（应接近开发机：hip_op ~2442）
python3 zero/benchmark/bench_zero_gemm_tile.py --tp 4 --json | tee zero_gemm_tile_tp4.txt

# 4 卡 3 kernel：同一容器、同一时段对比三个 op
for op in zero_hip zero sdma; do
  torchrun --nproc_per_node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py \
    --op $op --breakdown --json | tee ag_$op.txt
  torchrun --nproc_per_node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py \
    --op $op --breakdown --json | tee rs_$op.txt
done
```

| `--op` | 含义 |
|---|---|
| `zero_hip` | GPU 下发 SDMA + **HIP** GEMM（本工作目标） |
| `zero` | 同一套 SDMA 推送 + **FlyDSL** GEMM（对照） |
| `sdma` | host 下发 SDMA + 其 GEMM（对照） |

把每张表的 `fused` / `fgemm` / `fcomm` / `speedup` 和 geomean 记进 campaign 日志或本机笔记。若 `zero_hip` 的 `fused` 明显差于 `zero`，优先看 RS/AG epilogue 与等待，而不是再动 mainloop。

## 4. Review 结论：正确性风险（基线前后处理）

来自开发机上的代码 review（尚未在 4 卡上证伪/修复）：

### 4.1 flag 下标依赖 `chunks`（R≥3 时潜在误触发）— **建议先修**

- 现状：flag 下标 = `src * chunks + c`。等待条件是 `flag >= epoch`。
- 风险：某 rank 领先一次调用，且相邻两次调用的 `chunks` 不同时，新调用写的 flag 可能落在慢 rank 正在等的另一个 `(src,c)` 上，导致提前放行、读到未到齐的 bank。
- 训练层顺序里两次 RS 中间常夹 AG，大概率碰不到，但是潜在 bug；现有测试覆盖不到。
- **修法**：下标改为与 chunks 无关的 `src * MAX_CHUNKS + c`（`MAX_CHUNKS=64`）。HIP 的 schedule/epilogue、Python `ZeroPusher.push`、以及 **FlyDSL** 共用同一 flag 区的 kernel **必须一起改**。补一个 R≥3、背靠背 `chunks` 不同、中间无 barrier 的用例。

### 4.2 AG peer 读 bank 无 system acquire — **用完整 4 卡 poison 用例验证**

- AG `wait` 后用普通 TDM 读 bank；对称堆是 cached `hipMalloc`。跨 XGMI 写入未必让本卡 L2 旧行失效。
- RS own 读 partial 用的是 `load_sys`，无此问题。FlyDSL AG 写法同类。
- 完整 `--backend hip` 套件若 poison 失败：在 flag 到达后加 system acquire / cache 失效，或评估 uncached bank（有本地读代价）。

### 性能候选（正确性稳定后再开 round；每轮只改一项）

按 `.cursor/rules/iteration_rules.mdc` + `.cursor/skills/kernel-optimize/SKILL.md`：

1. RS op 相对 plain tile 的 2–8%（epilogue / barrier / own 分支）；staging 的 system store 可试 128-bit。
2. AG peer 等 flag 前可先发无关的 B（权重）TDM。
3. RS 计数粒度：按「发往 peer j 的 chunk c」计数，而不是等整个 chunk 的所有 peer tile。
4. 4×4 cluster + TDM multicast（HK rung 09 ~+4%），N/256 或 M/256 非 4 倍数时要有 fallback；AG 的 cluster 成员须落在同一到达段。
5. 可选：RS own 用 fp32 LDS 暂存恢复少一次 bf16 取整（正确性/数值，不是吞吐优先）。

**主指标建议**：4 卡 TP4 训练形状上 `zero_hip` 的 `fused` 时间 geomean（或 TFLOPS）；接受条件必须在真实 AG/RS 训练 step 上成立，不能只看单卡 plain tile。

Campaign 目录可续用 `agent/workspace/zero_gemm_hip_gfx1250_20261212/`（从 round-5 起），或新建 `..._4gpu_<date>/` 并在 `optimize.md` 写明从 round-4 代码分叉。每轮：snapshot、`summary.md`、更新 `performance_trend.md` / `optimize.md`、读 `agent/historical_experience/gfx1250/zero_gemm/hip/tips.md`。

## 5. 交回

1. 冒烟（P2P / RCCL）结果。
2. 正确性：单卡 / 共卡 / 4 卡 quick / 4 卡完整，每个 backend 的通过与否；失败则完整日志 + 定位。
3. 若修了 §4.1 / §4.2：原因、diff、新增测试。
4. 3 kernel 基线表：`ag_*/rs_*` 的 `fused/fgemm/fcomm/speedup`，以及相对 `zero` / `sdma` 的对比结论。
5. 若开了优化轮：每轮 hypothesis、accept/rollback、trend 表、最终 tip。

## 不要做的事

- 不要在 P2P/RCCL 不通时深挖 Zero 代码。
- 不要跳过完整 4 卡套件只凭 `--quick` 宣称正确。
- 不要改 `zero/csrc/hipkittens/`（上游原样拷贝）；升级时整目录重拷。
- 不要一轮里同时改 mainloop + epilogue + cluster。
- 不要把「只改了单卡 plain tile」当成 3 kernel 训练 step 的收益。
