# Kernel Cell 架构设计（讨论稿）

| | |
|---|---|
| 状态 | 讨论稿。[第 17 节](#17-待决策)的决策都还没有定。 |
| 基线 | `refactor/kernel-cell` @ [`637e3075`][base]（#926）。代码与 `0e030716`（#922）相同，#926 只追加了六个 gfx950 Cell 的记录。 |
| 上次对照源码 | 2026-12-28 |

## 怎么读，怎么改

- 每一节先写**现状**，再写**提议**。
  - **现状**：代码里已经是这样。对照上面的基线核对过，关键处带固定 commit 的源码链接。
  - **提议**：还没有实现，等讨论。每条提议对应[第 17 节](#17-待决策)的一个决策编号（D1、D2……）。
- 一个决策定下来之后，做三件事：改第 17 节那一行的状态；把正文里对应的"提议"改成"已定"；在文末的[修订记录](#修订记录)里加一行。实现合入之后，再把它并进"现状"。
- 仓库里的正式文档是英文的 [`docs/architecture.md`](../architecture.md) 和 [`primus_turbo/kernels/README.md`](../../primus_turbo/kernels/README.md)，它们只描述已经实现的行为。本文是中文讨论稿，和代码一起放在 `refactor/kernel-cell` 分支上，直接在这个分支上改。定下来并实现的部分，再写回那两份英文文档。
- [第 16 节](#16-已核验的问题)是对照源码查出来的问题清单。每条都写明它是"源码确认"、"需要探针"还是"需要 GPU 数据"。

## 1. 目标

把 kernel 从"按技术和后端组织、堆在共享入口后面的代码"里拆出来，变成能独立开发、验证、替换的最小单元，叫 **Kernel Cell**。管理 Cell 靠机器能检查的契约和证据，不靠人记和口头约定。

具体要做到四件事：

1. **并行开发**。多个团队、多个 agent 同时开发和迁移 kernel，互不冲突，也不用先读懂别人的 kernel。
2. **生产正确**。同一个调用，不论缓存冷热、是否 pin、走默认还是 auto-tune，能不能由某个 Cell 来跑的结论都一致；每个调用只执行一次；不弄脏调用方的 buffer。
3. **证据可信**。"算得对"和"更快"的声明都能追溯到具体的代码版本。
4. **适应训练的动态负载**。不为了选 kernel 引入 GPU 到 CPU 的同步；token 数每步都变时，选择缓存不会大面积失效。

暂时不做的事见[第 19 节](#19-还没有覆盖的范围)。

## 2. 要解决的问题

Turbo 要服务的负载越来越多（LLM、MoE、attention、通信、diffusion），kernel 来自多个团队。按 shape 特化的策略和变体越堆越多，都挤在共享的 backend 入口后面，比如以前的 `gemm_impl.py`，以及 import 时按开关二选一的 `gemm_helper`。选择逻辑里散落着 `is_gfx950()` 这类架构判断。结果是：

- 改一个 kernel，得先读懂别人的；
- 加一个 kernel 要改好几个共享文件，并行的 PR 互相冲突；
- "更快"没有统一的度量方法，也没有记录。

## 3. 总览：七个角色

| 角色 | 回答的问题 | 位置 | 可以依赖 | 不可以 |
|---|---|---|---|---|
| **Cell** | 这个 kernel 怎么算，能接哪些调用 | `kernels/<op>/<arch>/<cell>/` | 自己的文件、声明过的组件、外部库 | 其他 Cell、dispatch、前端 |
| **算子契约** | 合法调用长什么样：签名、字段、布局、精度、形式，以及调用方给的数据是否合法 | 现状：分散在 harness 文件的常量和 `dispatch*.py` 里。提议（D4）：`kernels/<op>/contract.py` | `common/operand_format` | reference、容差、用例、计时、选 kernel |
| **Harness** | 怎么判断算得对，怎么计时 | `kernels/<op>/_harness/` | 算子契约 | 被生产代码依赖 |
| **库 backend** | 怎么调 hipBLASLt、CK、AITER，各自有什么限制 | C++ 在 `common/hip/`。Python 部分现状在 `dispatch*.py` 里，提议（D5）移到 `kernels/<op>/libraries/` | 组件 | 选择逻辑 |
| **Dispatch** | 这个调用跑哪个实现 | `kernels/_dispatch.py`、`kernels/_dispatch_cells.py`、`kernels/<op>/dispatch*.py`、`kernels/<op>/defaults/<arch>.py` | 算子契约、manifest、库 backend、defaults | harness 的验证部分、证据、前端 |
| **前端** | 训练语义：算哪些梯度、保存什么、`main_grad` 是累加还是覆盖 | `pytorch/ops`、`pytorch/modules`、`jax/lax` | operator 的入口和查询接口 | Cell ID、架构名 |
| **证据与资格** | 声明是否属实，能不能成为默认 | 各 Cell 的 `results.jsonl`，`evidence` 工具。提议（D1）：CI 门禁 | harness 的结果、源码 hash | 被生产运行时读取 |

依赖方向（箭头表示"调用或读取"）：

```text
前端 ──► operator 入口 ──► dispatch ──► Cell 的 entry / 库 backend
              │                │
              └──► 算子契约 ◄───┘
                     ▲
harness ─────────────┘        harness 只在测试和计时的时候调用 Cell 的 entry
证据与资格：读 harness 的结果和 Cell 的源码 hash，只在 CI 和默认晋升的 PR 里用
```

每个事实只写在一处：

| 事实 | 唯一出处 |
|---|---|
| 一个 kernel 是什么、声明接哪些调用 | Cell 的 `manifest.yaml` |
| 合法调用长什么样 | 算子契约 |
| 什么算对、怎么计时 | harness |
| 没人指定时跑什么 | `defaults/<arch>.py` |
| 某个版本的代码测过什么 | `results.jsonl` |

## 4. Cell

### 现状

- 一个目录就是一个 kernel，或者总是一起替换的几个。目录里有 `manifest.yaml`、`src/`、`tests/`、`benchmark/bench.py`、`results.jsonl`。
- 路径 `<operator>/<arch>/<cell>` 就是 **kernel ID**，永不改名，不复用。`<arch>` 是 gfx ID，或者是适用于多个架构的 `generic`（这时 manifest 的 `archs` 列出具体架构）。精度、布局、技术、团队都是 manifest 里的属性，不是目录。
- **manifest 是唯一的注册处**。新增 Cell 不改任何共享文件：没有列表，没有 `__init__.py`，不改 README，`setup.py` 里也没有源文件列表。构建、dispatch、能力查询（`capabilities.py`）和工具都从 manifest 找 Cell。
- **一个 entry**。Cell 可以按 ID 直接调用（`kernels.entry(id, layout)`），不经过 dispatch。生产路径调用的 entry，就是 Cell 自己的测试检查的、benchmark 计时的那一个，背后没有第二份实现。
- **声明**。`shapes` 只用来预筛；范围表达不了的条件由 `supports` 函数回答；其余调用一律拒绝。kernel 不算出错误结果，也不把接下的调用转给别的 kernel。
- **构建**。原生 Cell（现在有两个：`gemm/gfx950/bf16_nt_hipkittens` 和 `gemm/gfx950/mxfp8_nt_4wave_hip`）按自己 manifest 的 `build:` 在安装时编译。当前源码没有对应构建产物的 Cell 不会被加载。Python 写的 kernel（Triton、FlyDSL）在第一次调用时编译。
- **配置属于 Cell**。调参表和"一个 shape 对应哪一行"的规则放在 Cell 的 `src/config.py` 里；`explain` 不用 GPU 就能回答一个 shape 用哪一行。
- **共享原语和知识，不共享 kernel 实现**。tile、主循环、pipeline、调参表留在各自的 Cell 里；复制别人的代码时记录来源（`parent` 或 `provenance`），保留 license。`common/` 只放三类东西：稳定的底层原语；今天就有多个生产 kernel 原样编译自它的构件（比如量化器）；外部库的调用。
- **import 不做事**。import 时不编译、不分配、不初始化。工具发现 Cell 只读 manifest，不 import Cell。

现有 25 个 Cell 的清单在[附录 A](#附录-acell-清单)。

### 提议

- **什么时候开新 Cell**（D7）。契约、算法或技术不同才开新 Cell。新的模型 shape 优先在已有 Cell 里加一行调参配置，或者随测试放宽声明。只有需要独立比较、替换或维护的实现，才单独成 Cell。这和 `kernels/README.md` 第 4 条现在的写法一致，这里只是把它写明白。
- **声明可以收窄**（D7）。现在的规则说声明只能放宽、不能收窄。改为：一旦证明某个声明会算错，允许收窄，并在同一个 PR 里补回归用例、检查 defaults 的覆盖。理由：它和"只声明验证过的范围"冲突时，应该是后者赢。
- **声明范围是唯一的准入范围**（D3）。直接调用、pin、默认、auto-tune 四条路径，对同一个"Cell + 调用"给出同一个结论。现状不是这样，见 [8.2 节](#82-any_shape默认项在声明范围之外运行)。

## 5. 算子契约

"算子契约"指一个算子对调用方的承诺：哪些调用是合法的，每种调用叫什么。它由这些东西组成：

- **调用签名族**。同一个算子可以有几种签名。dense GEMM 有 bf16 类（只有 `a`、`b`）、FP8 类（多了两个 scale）、MXFP4（打包的码字）、MXFP6（不带形状的字节 buffer，外加显式的 M、N、K）。
- **词汇**。字段（`m`、`n`、`k`，grouped 还有 `g`）、布局（`NT`、`NN`、`TN`、`TT`）、精度（`bf16`、`mxfp8_e4m3`……）。
- **形式（form）**。同一个乘积可以用几种方式要：覆盖 `out` 还是累加进去，`out` 的 dtype，转置的 `out`，CU 上限，MXFP8 operand 的存储格式。每个签名列出它的形式，默认值排第一。Cell 在 manifest 的 `takes` 里写自己支持哪些。
- **调用合法性**。形状、设备、dtype、scale 的格式、打包 buffer 的大小是否对得上。

### 现状

- 词汇和形式写在 harness 文件里，是模块级的字面常量：`FIELDS`、`OPERANDS`、`LAYOUTS`、`PRECISIONS`、`TAKES`。同一个文件里还有验证用的 `REQUIRED`、`REQUIRED_FORMS`、`PROTOCOL` 和容差。各 harness 的常量见[附录 B](#附录-bharness-与契约词汇)。
- 生产 dispatch 不 import harness，但在运行时读这些常量：[`_build.request` 和 `_build.accepts`][build-accepts] 通过 `_words` 调 [`_cell.harness_constants`][harness-constants]，后者用 `ast` 解析 harness 的源文件。Cell 属于哪个契约，也是用 harness 的名字来标识的（manifest 的 `harness` 字段，`Call.harness`）。
- 调用合法性检查和"把调用翻译成契约词汇"写在各算子的 `dispatch*.py` 里：`Cells.calls()`（例如 [grouped MXFP8 variable-K 的 `calls` 和 `_unsaid`][gfp8-vk-calls]），以及 `dispatch_fp6.check`。
- 选择缓存的键由另一段独立的代码 `make_key` 算出（例如 [grouped MXFP8 的两个 `make_key`][gfp8-make-key]）。两段代码没有共同的来源，所以键里可能缺准入判断用到的条件，见 [16 节 P1](#16-已核验的问题)。

### 提议（D4）

每个算子一个 `contract.py`，内容是：

1. 每个签名族的词汇和形式，也就是现在 harness 里的 `FIELDS`、`OPERANDS`、`LAYOUTS`、`PRECISIONS`、`TAKES`。harness 和 dispatch 都 import 它。`REQUIRED`、`REQUIRED_FORMS`、`PROTOCOL`、容差、reference 留在 harness。
2. 调用合法性检查。
3. 把合法调用翻译成 `Call`。选择缓存的键和它用同一组输入（D2）。

检验这一层划得对不对，用一个简单标准：**改 FP8 的容差，或者加一个边界用例，生产文件一个都不用动。** 现状已经满足这一条。词汇移走之后，"改 harness 不影响生产"由结构保证，不再靠两边恰好没有交集。

按已定的规则，"harness 不承担 dispatch 能力"这条边界由 review 把关（kernel-review skill），不加代码守卫，也不加测试。D4 只是挪常量的位置，不引入新的检查。

**几个 harness 要不要合并？** 不需要。它们分开的原因都是调用方的承诺不同：

- dense 的 5 个按 scale 拆：scale 是调用方提供的数据，tensorwise、rowwise、blockwise、MX 的形状各不相同；
- grouped 的 grouped-M 和 variable-K 拆开：输出的形状和写入语义不同（variable-K 是梯度，可以累加进 `main_grad`）。

## 6. Harness

### 现状

- 每个调用签名对应一个 harness：dense GEMM 5 个，grouped GEMM 4 个。同一签名下所有团队的 Cell 都用它。
- harness 里有：独立的 fp64 参考实现；容差；输出前后的哨兵区；输入生成；每个 Cell 都必须测的 shape（`REQUIRED`，默认形式之外的形式用 `REQUIRED_FORMS`）；计时协议（`PROTOCOL`，带名字）。
- harness 不 import Cell，不含 kernel 算法，这两条由 `check` 检查。
- 改 harness 要单独开 PR，并重新记录它判定的所有 Cell。计时方式变了，就换一个协议名；不同协议的时间不互相比较。
- 在一个 Cell 里发现的 bug，变成 harness 的用例，同签名的所有 Cell 都跑到。共享的是用例，不是代码。

### 边界（已定，2026-12-26）

harness 只服务 Cell 自身的设计需求：契约、正确性、性能、声明是否属实。它不承担 dispatch 能力。这条由 review 把关。

现状与这条边界的差距只有一处：契约词汇写在 harness 文件里，被 dispatch 读取（第 5 节，D4）。

## 7. Dispatch

### 7.1 选择：三种方式，五条规则

选择逻辑只写一次，在 [`_dispatch.py`][choose] 和 [`_dispatch_cells.py`][dc-doc] 里，所有算子共用。

**现状。** 用户有三种选择方式，每种只有一条规则：

| 方式 | 怎么设 | 规则 |
|---|---|---|
| 自动 | 什么都不设 | 开 auto-tune：所有接得住这个调用的实现各自计时，最快的留下。不开：跑默认 backend；默认 backend 接不了，才换别的 backend |
| pin backend | `PRIMUS_TURBO_GEMM_BACKEND="BF16:TRITON"` | 只跑这个 backend 的实现。开 auto-tune 时只在它的实现里比。都接不了就报错 |
| pin kernel | `"BF16:<kernel id>"` 或 `set_gemm_backend(kernel=...)` | 只跑这个 Cell。它接不了就报错，并说明原因 |

`_choose` 按固定顺序走[五条规则][choose]：

1. 用户 pin 的 kernel；
2. 用户 pin 的 backend；
3. auto-tune；
4. 默认 backend；
5. 其他接得住这个调用的 backend，也就是 fallback：发一次警告；设了 `PRIMUS_TURBO_STRICT_DISPATCH` 就[报错][fallback]。

`PRIMUS_TURBO_KERNEL_CELLS` 这个开关决定前两种方式下哪些 Cell 是候选：

- 默认（不设）：一个 backend 只跑它的库 kernel，或者 `defaults/<arch>.py` 给它点名的那个 Cell。
- `1`：这个 backend 所有能加载的 Cell 都是候选，声明范围最窄的排最前，然后才是上面那个默认。
- 一串 kernel ID：只有点名的那些，按给的顺序。

auto-tune 和 pin kernel 不需要这个开关。所以一个新 Cell 合入之后，马上可以被直接调用、pin、auto-tune 用到；不开 auto-tune、不 pin 时，它不会自己跑起来。

其他规则：

- **pin 是严格的**。pin 的东西接不了就报错，不悄悄换成别的 kernel。
- **违约报错**。Cell 的 manifest 和 `supports` 都说能接，它的 entry 却拒绝了，这叫违约，抛 [`CellRefused`][cell-refused]。
- **报告写真实的 kernel**。`PRIMUS_TURBO_DISPATCH_REPORT` 写出每个调用真正跑的 kernel ID（库调用记作 `legacy/hipblaslt`、`legacy/ck`）和选中的原因：`user`、`autotune`、`default`、`fallback`。
- **每个算子只提供两样东西**：一个 `Cells`（怎么把调用翻译成契约词汇）和 `make_key`。选择、计时、pin、报告、缓存都由通用层负责。dispatch 代码里不出现架构名，也不出现 Cell 名。

### 7.2 一次调用的流程

现状（[`CellDispatcher.dispatch`][dc-dispatch]）：

```text
1 前端      训练语义 → 请求（operands、out、may_store）。要提前决定格式时，先问 operator 的查询接口
2 入口      operator 的 dispatch.py：取这个精度的默认 backend 和用户的 pin
3 缓存      不开 auto-tune 时，按 make_key 查这类调用上次选了谁
            命中 → 直接执行上次的选择；Cell 拒绝（CellRefused）→ 丢掉这条缓存，走第 4 步，再执行一次
4 选择      把调用翻译成契约词汇（Cells.calls），按五条规则选一个实现
5 执行      在 operands 所在的 GPU 上执行；把这次选择记进缓存
6 报告      kernel ID、来源、原因
```

提议（D10、D2）把第 3 步改成"先判断，再执行"，见 7.3 和 7.5。

### 7.3 选择缓存

**现状。**

- 不开 auto-tune 时，每类调用的选择结果记在 `_chosen` 里，每个 dispatcher 最多 4096 类，满了就清空。键是[默认 backend、pin、STRICT、Cell 开关，加上 `make_key`][dc-call-kind]。开着 auto-tune 或者正在编译 graph 时不用这个缓存。
- 命中时直接执行缓存的 Cell，不再跑 `calls()` 和 `supports`。唯一的保护是 Cell 的 entry 自己抛 `ValueError`，它被包成 `CellRefused`，触发重新选择。
- `make_key` 和准入判断是两段独立的代码。以 grouped MXFP8 variable-K 为例：

  | 准入判断看的条件 | 在不在键里 |
  |---|---|
  | `g`、`m`、`n`、`k`，operand 的 dtype，转置，scale 粒度 | 在 |
  | `out` 的 dtype、是否连续、是否 16 字节对齐，`may_store` | 在（`written_buffer_key`） |
  | scale 的维数（区分 row-major 和 block16） | 在 |
  | scale 的具体形状和 dtype | 不在 |
  | operands、scales、offsets 是否在同一个 GPU 上 | 不在 |
  | `out` 的形状是否是 `[g, m, n]` | 不在 |
  | 架构 | 不在 |

  所以两次键相同的调用，准入结论是可能不同的。会不会真的出错，取决于每个 Cell 的 entry 自己查得够不够，见 [16 节 P1](#16-已核验的问题)。

**提议（D2）。** 目标是"缓存命中的调用，和冷缓存时的准入结论一定相同"。两个方案：

- **方案 A：键和准入判断用同一组输入。** 契约层为每个签名写一个函数，从调用里取出一组"事实"：shape、dtype、转置标志、scale 的形状和 dtype、各 tensor 是否在同一个设备上、`out` 的形状、dtype、是否连续、是否对齐。这些都是主机端的读取，不需要同步。缓存的键就是这组事实，加上 dispatch 自己的条件（pin、开关、STRICT、默认 backend）。合法性检查和 `Call` 的生成只能读这组事实，不能再去读 tensor，并且只在缓存没命中时才跑。Cell 接不接一个调用只由 `Call` 决定（[`_supported`][dc-supported] 现在已经是 `Call` 的纯函数）。这样准入结论由键唯一确定，两边不会再各自演化。另外加一个调试模式：每次命中都重新走一遍冷路径并比较结论，CI 的测试里开着跑。
- **方案 B：命中后复核。** 命中后把当前调用重新翻译成 `Call`，再判断缓存的 Cell 接不接。这等于把 #922 省掉的开销加回来。#922 开发时在 gfx1250 上测过一次 grouped bf16：命中缓存时每次调用的 host 时间约 46 µs，每次都重新翻译时是 58 到 71 µs。

倾向方案 A。它在热路径上比现在的 `make_key` 多读几项（设备、scale 的形状、`out` 的形状），开销需要实测。

### 7.4 auto-tune

**现状。**

- 候选是所有接得住这个调用的实现：每个 backend 默认跑的那个，加上每个接得住的 Cell（[`tune_candidates`][dc-tune-candidates]）。库 backend 和 Cell 放在一起计时。
- 各候选[交错计时][race]：每一轮正着跑一遍、反着跑一遍，取中位数。
- 累加到 `out` 的调用在 scratch 上计时（[`zeros_like(out)`][tuning-inputs]），调用方的 `out` 只由 winner 写一次。
- 候选在计时中抛出任何异常，都被记成"不是候选"，只写进 tune 文件的 `failed` 字段（[`_race`][race]）。抛过一次就出局。
- winner 记在进程内的缓存里（`TuneCache`），有 `_store` 的 dispatcher 还写进磁盘上的 tune 文件。
- graph capture 期间不计时。capture 之前调优过的调用，用当时的结果；没调优过的，发一次警告，按不开 auto-tune 处理（[`_tuned`][capture]）。
- 计时前要拿 GPU 租约（`_gpu_lease.py`），多个进程互相等待，不会同时在一张卡上计时。
- dispatch 不读 `results.jsonl`。auto-tune 在实际运行的机器上计时。

**提议。**

- **调优时违约要报错**（D10）。候选抛出的 `CellRefused` 是契约违约，应该直接报错。只有加载失败、编译失败、内存不足这类才算"不是候选"，并发警告。
- **grouped GEMM 的动态维度**（D6）见 7.6。

### 7.5 失败的三种类别

**提议（D10）。** 失败分三类，各由一层负责：

| 类别 | 谁判定 | 结果 |
|---|---|---|
| 调用不合法 | 算子契约，在选择之前 | `ValueError`，不选任何实现 |
| 没有合格的候选 | dispatch | pin 了：报错并说明原因。走默认：fallback 到别的 backend 并警告；设了 STRICT 就报错 |
| 执行失败 | kernel | 原样抛出，不换实现，不重试 |

现状的差别在第三类。缓存命中后，Cell 抛 `ValueError` 会触发重新选择并再执行一次（[`dispatch`][dc-dispatch] 里的 `except CellRefused`）。"抛 `ValueError` 时什么都没写"只是 `CellRefused` 文档里的约定，没有地方强制。如果某个 entry 先写了 `out` 再抛 `ValueError`，累加调用就会加两次。

改法：方案 A（D2）落地之后，命中的调用准入结论一定成立，`CellRefused` 就只剩"违约"一种含义，一律报错，不再触发重选。同时把"entry 的 `ValueError` 只能在 launch 之前抛出"写成 review 规则。

### 7.6 grouped GEMM 的动态维度

grouped GEMM 的 `g`、`n`、`k` 由模型结构决定，训练中不变。每个专家各有多少 token，每一步都在变。总行数 `m` 是这个 rank 上所有专家的 token 数之和：所有专家都在本地时它是常数；用了 expert parallel，每个 rank 每步收到的 token 数不同，`m` 也跟着变。

**现状。**

- [`make_key`][g-make-key] 用精确的 `m`。`m` 每步都变时，不开 auto-tune 的选择缓存就不命中，每次调用都走完整的选择；开 auto-tune 时每遇到一个新的 `m` 就重新计时一轮，计时要同步。
- auto-tune 计时的时候把真实的 `group_lens` 换成[均匀分布][g-balanced]（`_balanced`）。

**提议（D6）。** 需要先拿 GPU 数据，再定细节。原则是：

- 准入只能依赖不需要同步就能拿到的量：shape、dtype、stride、对齐、`g`、总 `m`。不读 `group_lens` 的值。
- 缓存键对 `m` 分桶。要求 Cell 在 `m` 上的准入是区间形式，保证同一个桶里结论一致。
- token 分布对性能的影响在 bench 里用几种分布记录，不进入运行时的选择。

## 8. Defaults 与默认晋升

### 8.1 现状

每个算子在每个架构上有一个 `defaults/<arch>.py`，只有数据：

- `backend`：每个契约不指定时用哪个 backend；
- `cells`：某个技术的 backend 跑哪个 Cell；
- `libraries`：哪些库在这个架构上能正确计算哪个契约。

dense GEMM 的默认 backend（各架构相同，除非另写）：

| 契约 | 默认 backend |
|---|---|
| `gemm`（bf16、fp16、fp32） | hipBLASLt |
| `gemm_fp8_tensorwise` | hipBLASLt |
| `gemm_fp8_rowwise`、`gemm_fp8_blockwise` | Triton |
| `gemm_mxfp8` | hipBLASLt；gfx1250 上是 FlyDSL（hipBLASLt 在那里算不对） |
| `gemm_mxfp4` | hipBLASLt |
| `gemm_mxfp4_preshuffled`、`gemm_mxfp6` | AITER |

grouped GEMM 在 gfx950 和 gfx1250 上，四个契约（`grouped_gemm`、`grouped_gemm_variable_k`、`grouped_gemm_mxfp8`、`grouped_gemm_mxfp8_variable_k`）的默认 backend 都是 FlyDSL。其他架构用库：CK 能算就用 CK，否则 hipBLASLt。

一个新 Cell 要成为默认，就在 `defaults/<arch>.py` 里加一行，单独开 PR。

前端可以传一个 `preferred` backend（`Float8QuantConfig.default_backend`、`Float4QuantConfig` 的）。[`_default`][gemm-default] 用它替换契约的默认 backend，除非这个契约在 `single` 里。

### 8.2 `any_shape`：默认项在声明范围之外运行

`DefaultCell` 有一个 [`any_shape`][default-cell] 标志：这个 Cell 作为默认时，shape 超出 manifest 声明的范围也跑，只要没有哪个维度低于范围的下限，并且 `supports` 同意（[`_taken_above`][dc-taken-above]）。这时由 Cell 的 entry 自己拒绝它算不了的调用。

现在有 10 个默认项开着它，涉及 8 个 Cell：

| 架构 | 契约 | Cell | 不 pin 时就生效 | 声明的范围，和 defaults 里写的理由 |
|---|---|---|:-:|---|
| gfx942、gfx950、gfx1250 | `gemm_fp8_blockwise` | `gemm/generic/fp8_blockwise_autotune_triton` | 是 | m、n、k 声明到 16384。gfx942 和 gfx950 的 defaults 没写理由 |
| gfx950 | `gemm_mxfp8` | `gemm/gfx950/mxfp8_nt_4wave_hip` | 否：默认是 hipBLASLt，pin TURBO 或 auto-tune 时才轮到它 | 测试到 16384，更大的也跑，包括 4 GiB 以上的输出 |
| gfx1250 | `gemm_fp8_tensorwise` | `gemm/gfx1250/fp8_tensorwise_persistent_triton` | 否：默认是 hipBLASLt，pin TRITON 或 auto-tune 时才轮到它 | k 声明到 262144，harness 的误差界只到这里成立；更大的也跑 |
| gfx1250 | `gemm_fp8_rowwise` | `gemm/gfx1250/fp8_rowwise_persistent_triton` | 是 | 同上 |
| gfx950 | `grouped_gemm` NT、NN | `bf16_nt_grouped_m_flydsl`、`bf16_nn_grouped_m_flydsl` | 是 | 真正的上界只有 `supports` 里的 32 位 offset |
| gfx950 | `grouped_gemm_mxfp8` | `mxfp8_nt_grouped_m_flydsl` | 是 | 同上 |
| gfx950 | `grouped_gemm_mxfp8_variable_k` | `mxfp8_nt_variable_k_flydsl` | 是 | 同上 |

一共 10 项：`gemm_fp8_blockwise` 三个架构各一项，gfx1250 的 tensorwise 和 rowwise 两项，gfx950 的 `gemm_mxfp8` 一项，gfx950 grouped 的四项。blockwise 的三项是同一个 generic Cell，所以是 8 个 Cell。

后果是同一个 Cell、同一个超出声明范围的 shape，几条路径的结论不一致：

| 路径 | 结论 | 依据 |
|---|---|---|
| 直接调用 `kernels.entry` | 由 entry 判断 | 不经过 dispatch |
| pin 这个 kernel | 拒绝："outside its shapes" | [`_refusal`][dc-refusal] |
| 走默认 backend，或者 pin 这个 backend | 跑 | [`default_for`][dc-default-for] |
| auto-tune | 以"这个 backend 默认跑的实现"的身份参赛；如果它不是默认项，就不参赛 | [`tune_candidates`][dc-tune-candidates] |

这里有三个集合，应该分清：

1. **声明范围**：Cell 说自己能算对的范围，即 manifest 的 `shapes` 加 `supports`。
2. **测量点**：有记录的 shape，即 harness 的 `REQUIRED` 和 bench 里的 shape。
3. **默认覆盖**：defaults 把调用送给这个 Cell 的范围。

合理的关系是"默认覆盖 ⊆ 声明范围"。声明范围可以大于测量点：声明是区间，记录是点。开着 `any_shape` 时，默认覆盖超出了声明范围。

### 8.3 提议

- **把范围的放宽从 defaults 挪回 Cell**（D3）。两种做法：
  - **做法 a**：把 manifest 的 `shapes` 放宽到真实的上界，补上边界 shape 的测试和记录，然后删掉 `any_shape`。这是最干净的，但有的上界（4 GiB 以上的输出、32 位 offset 的极限）测试起来很贵。
  - **做法 b**：把"声明范围之上由 entry 判断"做成 manifest 里的一个属性。这样它是 Cell 的声明，四条路径读到的是同一个范围；证据仍然只覆盖测过的 shape，这一点在 manifest 里是明说的。

  倾向：边界 shape 能在 GPU 上跑的用做法 a，跑不了的用做法 b。一个 Cell 一个 PR。
- **默认晋升的 CI 门禁**（D1）。defaults 里点名的每个 Cell，在对应架构上必须有当前源码的 `evidence` 通过记录。这个检查只读 `results.jsonl` 和 hash，不需要 GPU，可以放进 `check`。生产运行时仍然不读证据：开发者照样可以直接调用和 pin，训练现场照样可以 auto-tune。这就是"发布资格与运行时分离"。
  - 代价：改了默认 Cell 里影响行为的代码，必须在同一个 PR 里上 GPU 重新记录。
  - 现在 25 个 Cell 都有当前证据（#926 之后），门禁可以直接打开。
  - 声明范围之内、但从没测过的 shape：正确性由声明负责，性能未知。默认照常跑它；想知道快不快，用 auto-tune 在现场测。
- **`preferred` 的语义**（D8）。前端传的 `preferred` 让前端参与了选择。要定它算"默认"还是"pin"：算默认，接不了就 fallback；算 pin，接不了就报错。

## 9. 库 backend

### 现状

- Primus-Turbo 自己的每个 kernel 都是 Cell。hipBLASLt 和 Composable Kernel 是库，它们的调用是组件（`common/hip/hipblaslt_matmul`、`common/hip/ck_gemm`、`common/hip/ck_grouped_gemm`），前端把它们绑定成 HIPBLASLT 和 CK 两个 backend。AITER 是 backend 直接 import 的 Python 包。
- 库调用不是 Cell。auto-tune 把它们和 Cell 放在一起计时，kernel ID 记作 `legacy/<backend>`。
- 有些契约只有库能算，没有 harness，所以也没有 Cell：dense 的 `gemm_mxfp4`、`gemm_mxfp4_preshuffled`、`gemm_mxfp6`；grouped 的 `grouped_gemm_fp8`、`grouped_gemm_fp8_variable_k`（FP8 按 tensor 或按行缩放），以及 CK 的 work-stealing（`grouped_gemm_work_steal`、`grouped_gemm_variable_k_work_steal`）。
- 哪个库在哪个架构上能算哪个契约，是 `defaults/<arch>.py` 里 `libraries` 的数据。
- 每个库 backend 的 Python 部分（`can_handle` 的限制、调用包装、变通处理）现在写在 `kernels/<op>/dispatch*.py` 里，和选择逻辑混在一起，见[第 12 节](#12-算子目录布局)。

### 提议（D5）

库 backend 的 Python 部分移到 `kernels/<op>/libraries/`。改一个库的限制，不碰选择逻辑。

## 10. 前端与 operator 的分工

### 现状

- **前端**知道训练步骤：算哪些梯度，各自要保存什么；`w` 的梯度是返回，还是累加进 `w.main_grad`；这次累加能不能直接覆盖（因为是这一步的第一次）。它传 operands、要写的 tensor 和 `may_store`。它不写架构名，也不写 Cell 名。
- **operator** 知道 kernel：这个设备上的默认、每个 kernel 接什么、用户的 pin、auto-tune、fallback，以及"只有一个 group 的 grouped GEMM 就是 dense GEMM"。它报告自己做了什么，比如结果是写进 `out` 的还是累加进去的，前端据此记账。它不 import 前端，由 `check` 检查。
- 前端在调用之前必须做的决定，去问 operator。MXFP8 的 operands 是调用前量化的，所以前端先问"这里的 Cell 读哪种 operand 格式"（`mxfp8_operand_format`）和"能不能直接累加进这个 `out`"（`adds_mx_into`）。operator 用 [`CellDispatcher.takes`][dc-takes] 从 Cell 的 manifest 回答。

还没有做到的地方：

- `mx_wgrad_accum_supported` 只在 gfx1250 上回答（`pytorch/ops/utils.py` 里的 `is_gfx1250()`）。
- `mx1250_recipes` 的检查和报错信息写的是 gfx1250。
- `QuantizedTensor` 的 view 和 reshape 检查里有 `is_gfx1250()`。
- 量化 kernel 的选择（`kernels/quantization/dispatch.py`）里有 9 处 `is_gfx1250()`。量化 kernel 是组件，不是 Cell。
- JAX 的 grouped GEMM（`jax/lax/grouped_gemm_flydsl.py`）绕过了 dispatch，直接通过 gfx950 Cell 的 `src/` 启动 kernel。

### 提议

这些是已知的迁移待办，设计上没有分歧，不单列决策。顺序建议放在 D1 到 D3 之后。

## 11. 证据

### 现状

- `results.jsonl` 只能由 `bench --record` 追加，不手写，不编辑。
- 每条记录带：
  - 源码 hash，覆盖 manifest 里影响行为的字段、`src/`、依赖的组件。注释、docstring、manifest 里的描述不计入，所以改文字不会让记录失效；
  - harness hash；
  - 原生 Cell 的构建标识；
  - commit、运行的命令、运行环境（架构、GPU 型号、可见的 GPU 数、GPU 负载、Python、torch、ROCm 和库的版本）；性能记录还带计时协议名。
- [`evidence`][evidence] 按"架构 × 布局 × 精度 × 形式"逐条判断：在当前源码和当前 harness 下，harness 要求的每个 shape 是否都有通过的正确性记录。状态有 `pass`、`fail`、`partial`（缺必测的 shape，或者一条通过的都没有）、`stale`（只有别的代码版本的记录）、`missing`。
- 组件或 harness 改了，依赖它的 Cell 的 hash 跟着变，`evidence` 把它们标成 `stale`。这就是"改了什么要重测"的清单。
- 证据给 review 和人看。dispatch 不读它。
- `bench.py` 只写 shape 和对比基线。循环、检查、计时、记录格式由唯一的驱动 `_bench.py` 负责。Cell 和基线在同一次运行里交错计时。
- 计时前拿 GPU 租约，并在开始时读一次 GPU 负载。GPU 被没有拿租约的东西占着就不计时，除非加 `--allow-busy`。读到的负载写进每条记录的 `gpu_busy_percent`。
- 纪律：不编造。CPU 检查不算 GPU 证据，单卡不算多卡证据，PyTorch 不算 JAX 证据，没跑就写没跑。

现在 25 个 Cell 在各自的架构上都有当前源码的通过记录。

一个声明在一条成功的检查都没有的情况下，能不能过关，两个入口分开看：

- `evidence`：不能。全部记录都是"不支持"时给 `partial`。
- `bench`：一个形式如果既不是默认形式，也不是 Cell 支持的第一个形式，那么一个必测的 shape 都没跑到时[判失败][bench-required]。默认形式和第一个形式没有这条检查，靠 `bench.py` 的 `SHAPES` 里至少有一个跑得到。

还没有做到的地方：

- 正确性每个形式都验证，性能[只计时 Cell 支持的第一个形式][bench-first-form]。例如 variable-K 的累加形式，只有正确性记录，没有性能记录。
- kernel-develop 要求"改已有 Cell 时新旧版本在同一次运行里比较"，但工具里没有这个入口。
- GPU 负载只在开始时读一次。[结束时发现 GPU 变忙][lease-measuring]，只在 stderr 上警告"Measure again"，已经写入的性能记录不撤回，也不加标记。读不到负载时照常计时，记录里的 `gpu_busy_percent` 是空的。

### 提议（D11）

- 每个形式都计时，或者至少在记录和报告里写明计时的是哪个形式。release 报告按形式分开写，不把覆盖形式的加速算到累加形式头上。
- 给 `bench` 加一个新旧比较的入口，例如 `bench --against <commit>`：在一个 worktree 里准备旧版本，当作一条基线参加同一次交错计时。
- 结束时发现 GPU 变忙，或者读不到负载时，这次运行的性能记录要带上标记，`evidence` 和报告不把它们当作性能证据。

## 12. 算子目录布局

### 12.1 现状：`kernels/gemm/` 为什么有 7 个 dispatch 文件

文件是按调用签名族拆的。这个拆法本身有道理：bf16 只有 `a`、`b`，FP8 多了 scale，FP4 是打包的码字，FP6 是不带形状的字节 buffer 加显式的 M、N、K。签名不同，backend 集合不同，缓存键也不同。

问题是每个文件里混着几种不同的职责，"dispatch"这个名字把它们都盖住了。

| 文件 | 行数 | 实际内容 |
|---|---:|---|
| `dispatch.py` | 322 | 全部 8 个公开入口（`gemm`、`gemm_add`、`gemm_fp8`、`gemm_fp8_add`、`gemm_fp4`、`gemm_fp4_add`、`gemm_fp6`、`gemm_fp6_into`）；前端的查询接口（`mxfp8_operand_format`、`adds_mx_into`）；[`_run` 和 `_default`][gemm-default] |
| `dispatch_request.py` | 73 | 各精度共用的布局名、`GEMMCells` 基类、`tune_key` |
| `dispatch_bf16.py` | 261 | 把 bf16 调用翻译成契约词汇；hipBLASLt backend；dispatcher |
| `dispatch_fp8.py` | 504 | 按 scale 粒度决定属于哪个契约；翻译成 4 个契约的词汇；hipBLASLt 和 CK 的 FP8 backend；dispatcher |
| `dispatch_fp4.py` | 317 | 没有 harness，所以没有 Cell。hipBLASLt 和 AITER 两个 backend；dispatcher 用的是另一个基类 `AutoKernelDispatcher` |
| `dispatch_fp6.py` | 332 | 打包 buffer 的合法性检查（约 230 行）；AITER backend；dispatcher |
| `dispatch_aiter.py` | 162 | AITER 的变通处理：给 N 补齐，2 GiB 以上的输出分块，bias 的尾处理 |

7 个文件共 1971 行。按类和函数的行范围粗略归类：

| 职责 | 大约行数 | 属于哪个角色 |
|---|---:|---|
| 库 backend：`can_handle` 的限制、调用包装、变通处理 | 650 | 库 backend |
| 调用合法性和契约归属：FP6 的 buffer 检查、FP8 按 scale 判断契约、FP4 区分 raw 和 preshuffled | 330 | 算子契约 |
| 把调用翻译成契约词汇（`Cells.calls`） | 340 | 算子契约 |
| 公开入口和前端查询接口 | 320 | operator 入口 |
| 真正的选择：dispatcher 类、`make_key`、tune 文件的签名、`_run`、`_default` | 160 | dispatch |

剩下的约 170 行是文件头、import 和模块说明。真正做"选哪个 kernel"的不到一成。通用的选择逻辑在 `kernels/_dispatch.py`（936 行）和 `kernels/_dispatch_cells.py`（895 行）里。

还有两点：

- 同一个算子里有两种 dispatcher 基类。bf16 和 FP8 用 `CellDispatcher`，FP4 和 FP6 用 `AutoKernelDispatcher`，因为后两者没有 harness，也就没有 Cell。
- `dispatch.py` 里的 [`_gemm_fp6_as_fp4`][gemm-fp6-as-fp4] 把 MXFP6 调用改写成 MXFP4 GEMM，再单独加 bias（舍入两次）。这是算子层面的组合，不是选择。

grouped GEMM 只有 3 个 dispatch 文件（`dispatch.py` 674 行、`dispatch_cells.py` 282 行、`dispatch_fp8.py` 949 行），因为它没有 FP4、FP6 和 AITER。文件少，但总行数差不多，里面是同样的混合。

### 12.2 提议（D5）

按职责重排，不按精度合并：

```text
kernels/<op>/
  README.md
  contract.py            算子契约：词汇、形式、合法性检查、Call
  api.py                 公开入口和前端查询接口，都走同一个 _run
  dispatch_<family>.py   每个签名族一个：dispatcher 和它的键，只做选择
  libraries/             hipBLASLt、CK、AITER 的 Python 部分
  defaults/<arch>.py     数据
  _harness/              只给 Cell 用：reference、容差、哨兵、用例、计时；import contract
  <arch>/<cell>/
```

落到 `kernels/gemm/` 上：

- FP6 的 buffer 检查、FP8 按 scale 判断契约、FP4 区分 raw 和 preshuffled、各 `Cells.calls`，移到 `contract.py`（行数多的话按签名族拆成 `contract_<family>.py`）；
- 6 个库 backend 类和 `dispatch_aiter.py` 移到 `libraries/`；
- `dispatch.py` 改名为 `api.py`；
- 剩下 `dispatch_bf16.py`、`dispatch_fp8.py`、`dispatch_fp4.py`、`dispatch_fp6.py`，每个只有 dispatcher。

总行数不会少多少。收益是职责清楚：改一个库的限制不碰选择逻辑，加一个 Cell 不碰任何文件，harness 和 dispatch 共用同一份契约。代价是一次大范围的机械搬移，会和进行中的 PR 冲突，所以要挑没有别的 PR 在改这些文件的时候做，而且搬移和行为改动不放在同一个 PR 里。

## 13. 改动类型、所有权、review

### 现状

| 类型 | 可改范围 | 做完的标准 |
|---|---|---|
| 新 Cell | 只有一个新目录 | 过 harness，和基线在同一次运行里计时，`evidence` 通过 |
| 改已有 Cell | 只动这个 Cell 的目录，契约不变 | 同上，外加新旧版本在同一次运行里比较，没有丢掉已声明的 shape；生产在用它时，还要过公开算子的测试 |
| 迁移旧 kernel | 旧文件、调用它的那几行、新 Cell | 结果一致，不比旧代码慢，然后删掉旧代码；一个 PR 只迁移一个 kernel |
| 改组件 | `common/<component>/` | 所有依赖它的 Cell 重新验证、重新记录 |
| 新算子 | 算子的 README 和 `_harness/`、`kernels/README.md` 里它的那一行、harness 的测试 | harness 接受正确的 kernel，拒绝每一类错误的 kernel；它的 Cell 随后一个 PR 一个 |
| 改 harness | `_harness/` 和它的测试 | 它判定的所有 Cell 重新记录 |

- 一个 PR 只做一种改动，一个 Cell 一个 PR。
- manifest 里的 `owner` 团队维护这个 Cell。别的团队想换策略，就另开一个 Cell。
- review 的发现分 Blocking、Major、Minor 三级。kernel-review skill 还列了"不算问题"的情况：重复的 tile、重复的主循环或 pipeline、不同团队维护的相似算法，任何级别都不报。

### 提议（D7）

现在的规则之间有三处矛盾，要改文字：

| 原规则 | 矛盾 | 改成 |
|---|---|---|
| 第 4 条：声明只能放宽，不能收窄 | 和第 5 条"只声明验证过的范围"冲突：发现声明会算错时没有合规的修法 | 证明会算错时可以收窄，同一个 PR 补回归用例、检查 defaults 的覆盖 |
| 第 10 条：一个 PR 只动一个 Cell | 改组件和改 harness 的完成标准是"所有依赖的 Cell 重新记录"，必然要动多个 Cell 的 `results.jsonl` | 组件 PR 和 harness PR 可以追加受影响 Cell 的记录；只追加记录，不改这些 Cell 的代码 |
| 第 9 条：跨调用的状态都是调用方显式创建和释放的 context | dispatch 有选择缓存、tune 缓存、磁盘上的 tune 文件、各种 `lru_cache` | 分两类。GPU 资源（workspace、通信 buffer）需要显式的生命周期，由调用方创建和释放。进程内的选择缓存可以存在，条件是有上限、按键失效、可以清空 |

另外两条：

- 加一种改动类型"默认晋升"：只改 `defaults/<arch>.py`，门禁见 8.3。
- 重复的代码本身不算问题。但复制来的代码里的同源正确性缺陷要报告，并列出所有副本。

## 14. 工具与 agent

`python -m primus_turbo.kernels` 是唯一的工具：

| 命令 | 作用 | 要 GPU 吗 |
|---|---|:-:|
| `new` | 生成一个新 Cell 的文件 | 否 |
| `check` | manifest、布局、依赖边界；也在 pre-commit 和 CI 里跑 | 否 |
| `list` | 按算子、架构列出 Cell | 否 |
| `explain` | 一个 shape 用哪一行配置 | 否 |
| `evidence` | 当前源码有哪些通过的记录 | 否 |
| `build` | 改了原生 Cell 之后重新编译 | 否 |
| `run` | 一个 shape：检查，可选计时 | 是 |
| `test` | Cell 自己的测试 | 是 |
| `bench` | Cell 的 benchmark，`--record` 追加记录 | 是，独占 |

给 coding agent 的 skill 在 `agent/skills/` 下：`kernel-develop`（每种改动的步骤和完成标准）、`kernel-review`（分级和"不算问题"清单）、`kernel-optimize`、`primus-turbo-develop`（算子层面的改动）。

## 15. 由机器保证的，和靠 review 的

| 由工具或运行时保证 | 靠 review 和 skill 把关 |
|---|---|
| manifest 的 schema | harness 不承担 dispatch 能力 |
| Cell 的 `src/` 只 import 自己的文件、声明过的组件、外部库 | 重复代码不算问题 |
| 工具发现 Cell 时不 import 它 | 一个 PR 只做一种改动；owner 负责维护 |
| harness 不 import Cell；dispatch 不 import 前端 | 不编造证据 |
| Cell 的 manifest 里不能写 `sources`；编译单元不能重复声明 | 前端不写架构名（现在没有工具检查） |
| 记录用 hash 绑定源码和 harness；`evidence` 逐条判断 | import 不做事（只有"发现 Cell 不 import 它"有测试） |
| pin 严格；违约报错；报告写出真实的 kernel ID | entry 的 `ValueError` 只在 launch 之前抛（现在只是约定） |
| 计时时的 GPU 租约 | |

## 16. 已核验的问题

对照基线源码查的。"源码确认"表示读代码就能确定；"需要探针"表示要写一个最小用例才能知道后果；"需要 GPU 数据"表示要实测。

| 编号 | 问题 | 状态 | 对应决策 |
|---|---|---|---|
| P1 | 选择缓存命中后不重新判断准入。`make_key` 和准入条件是两段独立的代码，键里缺一些准入条件（7.3 的表）。现有保护是 Cell 的 entry 自己拒绝 | 机制：源码确认。后果：需要探针，取决于各 entry 查得够不够 | D2 |
| P2 | `any_shape` 让默认项在声明范围之外运行；同一个 Cell 和 shape，几条路径结论不一致（8.2） | 源码确认 | D3 |
| P3 | 缓存命中后 Cell 抛 `ValueError` 会重选并再执行一次。entry 如果先写 `out` 再抛，累加会加两次 | 机制：源码确认。有没有这样的 entry：需要探针 | D10 |
| P4 | auto-tune 里候选抛的任何异常都记成"不是候选"，违约被当成普通的调优失败 | 源码确认 | D10 |
| P5 | 生产 dispatch 在运行时读 harness 文件里的契约词汇 | 源码确认 | D4 |
| P6 | 性能只计时第一个形式；其余形式只有正确性记录 | 源码确认 | D11 |
| P7 | "新旧版本同场比较"是 skill 的要求，工具里没有入口 | 源码确认 | D11 |
| P8 | grouped GEMM 的缓存键用精确的 `m`；auto-tune 用均匀的 token 分布计时 | 机制：源码确认。对训练的影响：需要 GPU 数据 | D6 |
| P9 | 规则第 4、9、10 条和其他规则、和实际设计矛盾（13 节的表） | 源码确认 | D7 |
| P10 | 库 backend 的 Python 部分、调用合法性检查都写在 `dispatch*.py` 里 | 源码确认 | D5 |
| P11 | 前端还有架构判断；量化的选择里有 9 处 `is_gfx1250()`；JAX grouped GEMM 绕过 dispatch（第 10 节） | 源码确认 | 已知待办 |
| P12 | bench 结束时发现 GPU 变忙只发警告，已写入的性能记录不撤回、不标记；读不到负载时照常计时（第 11 节） | 源码确认 | D11 |

已经有保护、不是问题的：

- 一个声明一条成功的记录都没有时，`evidence` 给 `partial`，不会给 `pass`。
- auto-tune 在 scratch 上计时，调用方的 `out` 只由 winner 写一次。
- graph capture 期间不计时。
- 改 FP8 的容差或者加一个边界用例，不需要动任何生产文件。
- 组件或 harness 改动之后，`evidence` 能准确列出受影响的 Cell。

## 17. 待决策

建议的讨论顺序：先 D10、D2、D3、D1（生产正确性和默认晋升），再 D7（只改文字，成本最低），然后 D4、D5（结构），最后 D6、D11（要 GPU 数据或新工具）。

| 编号 | 决策 | 倾向 | 状态 |
|---|---|---|---|
| D1 | 默认晋升的 CI 门禁：defaults 里点名的 Cell 必须有当前架构、当前源码的证据（8.3） | 要。现在证据齐全，可以直接打开 | 待定 |
| D2 | 缓存命中怎么保证合法：方案 A（键和准入判断用同一组输入，加调试模式校验）还是方案 B（命中后重新翻译并复核）（7.3） | 方案 A | 待定 |
| D3 | 把 `any_shape` 从 defaults 挪回 Cell：做法 a（放宽 `shapes` 并补边界测试）或做法 b（manifest 属性）（8.3） | 能测边界的用 a，否则用 b | 待定 |
| D4 | 设立算子契约层，把 harness 里的词汇常量移过去（第 5 节） | 要，排在正确性修复之后 | 待定 |
| D5 | 算子目录按职责重排：`api`、`contract`、`libraries`（12.2） | 和 D4 一起做 | 待定 |
| D6 | grouped GEMM 的 `m` 分桶，调优用的 token 分布（7.6） | 先拿 GPU 数据 | 待定 |
| D7 | 规则第 4、9、10 条和 review 规则的文字修订（13 节） | 要，先做 | 待定 |
| D8 | 前端传的 `preferred` 算默认还是算 pin（8.3） | 待讨论 | 待定 |
| D9 | FP4、FP6 建 harness 变成 Cell；给 Megatron 做宿主 adapter | 暂缓 | 待定 |
| D10 | 失败处理：命中后不再"执行、被拒、重选、再执行"；auto-tune 里违约报错（7.5、7.4） | 要，和 D2 一起做 | 待定 |
| D11 | bench 每个形式都计时；新旧版本同场比较的工具入口；受干扰的性能记录带标记（第 11 节） | 要 | 待定 |

## 18. 与 AKLR 的对照（初步）

[AMD-AGI/AKLR](https://github.com/AMD-AGI/AKLR)（Agentic Kernel Library for ROCm）从文档看是服务推理宿主的 kernel 库。这里只读了它的 `AGENTS.md`、`docs/crystal-qualification.md` 和目录结构（`main` @ `66d9c320`，2026-12-28），**没有追代码**。下面是方向性的判断，不是评审结论。

读到的事实：

- 它通过插件接入宿主（`aklr/plugins`，文档里有 SGLang 和 vLLM 的教程）。
- 发布资格和运行时是分开的：Crystal qualification 流程把一个固定的 commit 送去跑模型精度检查，前提是这个 commit 的原生 GPU CI 已经通过。
- `aklr/core/runtime/` 受 CODEOWNERS 保护，agent 不能自己改。

| 方面 | 取舍 | 理由 |
|---|---|---|
| 发布资格与运行时分离 | 借鉴 | 对应 D1：CI 核验证据，生产只读 defaults |
| 执行前拒绝、没有合格候选、执行失败分开 | 借鉴 | 对应 D10 的三类失败 |
| 一个目录一个 Cell，harness 共享用例 | 保留 Turbo 的做法 | 这是并行开发的基础 |
| 训练现场的 auto-tune | 保留 Turbo 的做法 | 推理部署的 shape 集比较固定，训练没有这个前提 |
| 宿主 adapter（Megatron） | 暂缓 | 排在正确性和证据门禁之后（D9） |

要做完整的对照，需要追一条真实的 workload（例如 SGLang 的 `mxfp8_bf16_linear`）从宿主到运行时选择的全过程。

## 19. 还没有覆盖的范围

- 只有 dense GEMM 和 grouped GEMM 建在 Cell 上：15 个 dense Cell，10 个 grouped Cell，9 个 harness，覆盖 gfx942、gfx950、gfx1250 和 `generic`。
- 量化 kernel 是组件，不是 Cell。
- MXFP4 和 MXFP6 没有 harness，所以没有 Cell：MXFP6 走 AITER，MXFP4 走 hipBLASLt 或 AITER。
- grouped GEMM 的 FP8（按 tensor、按行缩放）和 CK 的 work-stealing 只有库实现。
- attention、通信等负载不在这个分支上。
- JAX 的 grouped GEMM 没有迁到 dispatch 上。

## 附录 A：Cell 清单

`python -m primus_turbo.kernels list` 的结果，基线 `637e3075`。owner 都是 `turbo-core`，status 都是 `active`。表里的"四种组合"指两个 operand 各取 E4M3 或 E5M2：`e4m3`、`e5m2`、`e5m2xe4m3`、`e4m3xe5m2`。

| kernel ID | 技术 | 精度 | 布局 |
|---|---|---|---|
| `gemm/generic/fp8_blockwise_autotune_triton`（gfx942、gfx950、gfx1250） | triton | fp8 四种组合 | NT、NN、TN |
| `gemm/gfx942/bf16_persistent_triton` | triton | bf16、fp16 | NT、NN、TN、TT |
| `gemm/gfx942/fp8_rowwise_persistent_triton` | triton | fp8 四种组合 | NT、NN、TN、TT |
| `gemm/gfx942/fp8_tensorwise_persistent_triton` | triton | fp8 四种组合 | NT、NN、TN、TT |
| `gemm/gfx950/bf16_nt_hipkittens` | hipkittens（原生） | bf16 | NT |
| `gemm/gfx950/bf16_nt_one_group_flydsl` | flydsl | bf16、fp16 | NT |
| `gemm/gfx950/bf16_persistent_triton` | triton | bf16、fp16 | NT、NN、TN、TT |
| `gemm/gfx950/fp8_rowwise_persistent_triton` | triton | fp8 四种组合 | NT、NN、TN、TT |
| `gemm/gfx950/fp8_tensorwise_persistent_triton` | triton | fp8 四种组合 | NT、NN、TN、TT |
| `gemm/gfx950/mxfp8_nt_4wave_hip` | hip（原生） | mxfp8 四种组合 | NT |
| `gemm/gfx1250/bf16_nt_tdm_flydsl` | flydsl | bf16 | NT |
| `gemm/gfx1250/bf16_persistent_triton` | triton | bf16、fp16 | NT、NN、TN、TT |
| `gemm/gfx1250/fp8_rowwise_persistent_triton` | triton | fp8 四种组合 | NT、NN、TN、TT |
| `gemm/gfx1250/fp8_tensorwise_persistent_triton` | triton | fp8 四种组合 | NT、NN、TN、TT |
| `gemm/gfx1250/mxfp8_nt_tdm_flydsl` | flydsl | mxfp8_e4m3 | NT |
| `grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl` | flydsl | bf16、fp16 | NT |
| `grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl` | flydsl | bf16、fp16 | NN |
| `grouped_gemm/gfx950/bf16_tn_variable_k_flydsl` | flydsl | bf16、fp16 | TN |
| `grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl` | flydsl | mxfp8 四种组合 | NT |
| `grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl` | flydsl | mxfp8 四种组合 | NT |
| `grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl` | flydsl | bf16、fp16 | NT |
| `grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl` | flydsl | bf16、fp16 | NN |
| `grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl` | flydsl | bf16、fp16 | TN |
| `grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl` | flydsl | mxfp8_e4m3 | NT |
| `grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl` | flydsl | mxfp8_e4m3 | NT |

## 附录 B：harness 与契约词汇

每个 harness 文件里，现在既有契约词汇，也有验证用的常量。D4 要移走的是前一类。

| harness | 字段 | 布局 | 形式（`TAKES`，默认值在前） |
|---|---|---|---|
| `gemm` | m、n、k | NT、NN、TN、TT | `write`：overwrite、add；`out`：same、fp32、other16 |
| `gemm_fp8_tensorwise` | m、n、k | NT、NN、TN、TT | `write`：overwrite、add；`out`：bf16、fp16、fp32 |
| `gemm_fp8_rowwise` | m、n、k | NT、NN、TN、TT | `out`：bf16、fp16 |
| `gemm_fp8_blockwise` | m、n、k | NT、NN、TN | `out`：bf16、fp16；`trans_c`：False、True |
| `gemm_mxfp8` | m、n、k | NT | `operand_format`：row_major、block16；`write`：overwrite、add；`out`：bf16、fp16、fp32 |
| `grouped_gemm` | g、m、n、k | NT、NN | `cap_cu`：False、True |
| `grouped_gemm_variable_k` | g、m、n、k | TN | `write`：overwrite、add；`out`：same、fp32；`trans_c`：False、True；`cap_cu`：False、True |
| `grouped_gemm_mxfp8` | g、m、n、k | NT | `operand_format`：row_major、block16、b_k_blocked；`out`：bf16、fp16；`cap_cu`：False、True |
| `grouped_gemm_mxfp8_variable_k` | g、m、n、k | NT | `operand_format`：row_major、block16；`write`：overwrite、add；`out`：bf16、fp16、fp32 |

留在 harness 里的：`REQUIRED`、`REQUIRED_FORMS`（必测的 shape）、`PROTOCOL`（计时协议）、容差、reference、输入生成、哨兵。

## 修订记录

| 日期 | 改动 |
|---|---|
| 2026-12-28 | 初稿。基线 `637e3075`。列出 P1 到 P12 和 D1 到 D11，都待定。文档放在 `refactor/kernel-cell` 分支上。 |

[base]: https://github.com/AMD-AGI/Primus-Turbo/tree/637e30759643efc88c1d119e95e46ada71475d57
[dc-doc]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L7-L37
[cell-refused]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L171-L173
[dc-supported]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L263-L274
[dc-taken-above]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L277-L299
[dc-default-for]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L449-L471
[dc-tune-candidates]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L599-L625
[dc-refusal]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L647-L673
[dc-dispatch]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L778-L809
[dc-call-kind]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L811-L824
[dc-takes]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L826-L836
[fallback]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L172-L193
[tuning-inputs]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L445-L453
[race]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L683-L731
[choose]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L810-L863
[capture]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L876-L886
[build-accepts]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_build.py#L384-L435
[harness-constants]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_cell.py#L1279-L1301
[evidence]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_records.py#L178-L220
[bench-first-form]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_bench.py#L98
[bench-required]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_bench.py#L186-L218
[lease-measuring]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_gpu_lease.py#L189-L219
[g-balanced]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/grouped_gemm/dispatch.py#L418-L460
[g-make-key]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/grouped_gemm/dispatch.py#L480-L487
[gfp8-vk-calls]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/grouped_gemm/dispatch_fp8.py#L529-L620
[gfp8-make-key]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/grouped_gemm/dispatch_fp8.py#L718-L788
[gemm-default]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch.py#L73-L95
[gemm-fp6-as-fp4]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch.py#L263-L271
[default-cell]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/defaults/__init__.py#L25-L32
