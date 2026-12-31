# Kernel Cell 详细设计：目录、调用与发布（讨论稿）

> **更新：dispatch 归算子。** 第 1 节提议的顶层内部包 `primus_turbo/dispatch/` 后来取消了。各算子的 `dispatch/` 和
> `contracts/` 放进算子自己的文件夹 `primus_turbo/pytorch/ops/<operator>/`，算子之间共用的选择逻辑放在
> `primus_turbo/pytorch/core/dispatch/`。正文保留讨论时的写法：文中的 `dispatch/<operator>/contracts/` 对应
> `pytorch/ops/<operator>/contracts/`，`dispatch/<operator>/` 下的其它文件对应 `pytorch/ops/<operator>/dispatch/`，
> `dispatch/_*.py` 对应 `pytorch/core/dispatch/_*.py`；文末的链接已指向新位置。“Ops 的共享部分不依赖具体框架、
> JAX 不必导入 PyTorch”这一条随之不再成立，JAX 接入时要重新决定。现行布局见 [architecture.md](../architecture.md)。

[设计方针](kernel-cell.zh.md)的分界是：**Kernels 回答“我有什么、我能做什么、我做得怎么样”；Ops 回答“这次调用应该用谁”。**

**PyTorch 生产调用默认选 Torch Cell。** 例如普通的 `turbo.ops.gemm(a, b)`，Ops 默认指定 `gemm/generic/torch`，
Kernels 检查它能否承接本次请求，通过后由这个 Cell 调用 PyTorch 原生算子。前端不另写一条 `torch` 执行路径。

以下是目标设计，以 dense GEMM 和 grouped GEMM 为范围。标为“现状”的内容对照 [当前分支基线][base]；
目录树中的 `+` 表示提议新增，未标记的路径沿用现有布局。本文不改变现行接口或开发规则。

## 1. 目录按变更边界划分

Ops 包括框架入口和共享的算子逻辑。建议在 `primus_turbo/` 下新增内部包 `dispatch/` 放跨框架的请求和选择逻辑，
公开 API、自动微分和实参绑定留在各框架入口。包不叫 `ops/`，以免和公开的 `pytorch/ops`、测试和基准里的 `ops/` 目录混淆；
文中的 Ops 指职责，包括框架入口和这个包。这样不必把同一份发布策略分别写进 PyTorch 和 JAX，也不要求 JAX 导入 PyTorch。

```text
primus_turbo/
  pytorch/ops/                     公开算子、自动微分、梯度生命周期和实参绑定
  jax/lax/                         JAX 算子和框架绑定，不依赖 torch
  dispatch/                     +  Ops 的共享部分，不依赖具体框架
    _select.py                  +  统一选择：默认 ID、pin、优化策略、跨实现调优、回退、缓存和报告
    _tune_store.py              +  跨实现调优结果的保存与复用
    <operator>/                 +  例如 gemm/ 或 grouped_gemm/
      api.py                    +  组合算子、构造请求、提交选择、按选中表示组织参数
      contracts/<contract>.py   +  契约：调用词汇（字面量）、合法性及允许的等价表示，
                                   以及 bench 用的独立参考、容差、必测负载和计时协议（Harness）
      policies/__init__.py      +  按框架和契约指定默认 Cell ID
      policies/<arch>.py        +  显式启用后适用的首选、回退和调优范围
  capabilities.py                  安装包具备哪些能力，供外部框架查询
  common/
    operand_format/                跨算子的存储格式，如 MXFP8 的 block16
    <technology>/<component>/      已有多个使用者的原语、构件和原生库调用
  kernels/
    _cell.py    _build.py          发现、校验、构建、加载和直接入口；按名字读取契约
    _bench.py   _records.py        在指定设备上验证、计时和记录结果
    <operator>/                    例如 gemm/ 或 grouped_gemm/
      README.md                    算子范围和契约索引，不列举 Cell
      <arch>/<cell>/               一个可独立替换的实现；<arch> 也可以是 generic。三方库也是 Cell
tests/                             公开算子、框架集成和跨实现的行为验证
benchmark/ops/training/            通过公开算子回放真实模型的形状
```

**设备是调用方给定的输入。** Kernels 在指定 GPU 上测量 Cell，Ops 在训练调用所在的设备上选择并执行实现。
分配 GPU、协调任务、监控其他进程和确认独占性都属于外部执行环境，Turbo 的 `benchmark/` 也不承担这些职责。

### 同名算子目录，分别维护什么

以 grouped GEMM 为例，两个目录通过调用契约和稳定 ID 衔接：

- `kernels/grouped_gemm/` 放可直接调用的实现，即 Cell。
- `dispatch/grouped_gemm/` 定义这些实现的契约（`contracts/`）。`grouped_gemm` 计算 grouped-M，`grouped_gemm_variable_k`
  计算权重梯度。每种契约的分组维度、输出形状和写入语义只定义一次，所有架构的 Cell 和 Harness 共用。它还把训练需求翻译成上述请求。显式启用优化策略后，按设备和调用范围选择实现。即使使用同一个 `generic/` Cell，
  gfx950 和 gfx1250 也要分别验证、分别晋升。

保留 `kernels/` 下的相对路径 `<operator>/<arch>/<cell>` 作为稳定 ID，不在中间插入精度、框架、后端或团队目录。

**三方库和其他实现一视同仁。** CK、hipBLASLt、AITER 的每个契约各是一个 Cell，放在 `generic/` 下，
例如 `gemm/generic/bf16_hipblaslt`、`gemm/generic/fp8_tensorwise_ck`。各部分的写法如下：

- **manifest**：
  - `requires` 写明调用哪个库。这个安装没有该库时，Cell 不可用，dispatch 不考虑它，pin 它会说明原因。
  - `archs` 写明库在哪些架构上算得对，`takes` 写明调用形式。
- **`supports`**：写形状整除、输出大小上限这类条件。
- **`src/entry.py`**：检查实参，然后调用包在安装时编译好的 launcher。Cell 自己不编译任何东西。

库做成 Cell 后，报告和调优记录里都用 Cell ID，不再有 `legacy/<backend>`。FP4、FP6 的 GEMM 已连同 `libraries/`
一起删除，以后以 Cell 的形式重新加回。

**依赖只从 Ops 指向 Kernels。** 不加载 Ops 的选择逻辑或任何默认表，仍应能用 [Kernels 的直接接口][direct] 发现 Cell、
按 ID 查询、检查准入并执行；Kernels 只按名字读取 Ops 下的契约。反过来，Ops 可以引用 ID，但不导入 Cell 私有源码，不复制它的支持条件。

### 取消算子级 `dispatch*.py`：以 dense GEMM 为例

**现状。** `kernels/gemm/` 有 7 个 `dispatch*.py`，但 pin、调优、默认和回退的顺序已经由[公共调度器][dispatcher]决定。
以 [BF16 路径][bf16] 为例，同一个文件既推导布局、分配输出，又包装 hipBLASLt、组织候选和定义缓存键。
这些职责变化的原因不同，不需要按精度各维护一个 dispatcher。

**提议。** 各算子描述请求和参数如何绑定，默认与显式选择统一放在 `dispatch/_select.py`。
下表中 `api.py`、`policies/`、`contracts/` 和各签名族模块都属于 `dispatch/gemm/`。

| 现有代码 | 目标归属 |
|---|---|
| [dispatch.py][gemm-entry] 的 GEMM 入口、量化前查询和算子组合 | `api.py` |
| [dispatch_request.py][request] 的逻辑形状、布局和调优键 | 形状与布局由 `_cells.py` 统一推导；公共调度从同一份请求元数据生成缓存键，不再独立解析张量 |
| [dispatch_bf16.py][bf16]、[dispatch_fp8.py][fp8] 的 `calls` 与 `run` | `_bf16.py`、`_fp8.py` 按契约决定合法表示，`api.py` 给出参数顺序，框架侧绑定操作数、scale 和输出。库专有参数留在库的 Cell 里 |
| [dispatch_fp4.py][fp4]、[dispatch_fp6.py][fp6] 的打包格式与限制 | 已删除，以后以 Cell 的形式重新加回 |
| [dispatch_aiter.py][aiter] 及各精度文件中的库后端 | 每个库、每个契约一个 Cell，各自负责准入和调用，包括 AITER 的补齐、分块和版本差异 |
| 各精度的后端表、dispatcher 子类和 `_default` | `policies/` 声明默认 ID 和可选优化策略，公共调度执行选择。新增候选不改全局枚举、调度子类或共享注册表 |

`dispatch/<operator>/api.py` 是内部入口，不替代公开的 `turbo.ops`。它可以组合算子，例如[单专家 grouped GEMM][entry] 调用 dense GEMM，
但不能按架构、后端名或 Cell ID 再写一套选择分支。原生库调用仍在 `common/`，框架注册仍在各自的 `bindings/`。

现有的 [`_dispatch_cells.py`][selection] 也按同一标准拆分：发现、准入和入口解析复用 Kernels 的直接接口；
候选范围、排序、缓存和回退并入 Ops 的公共调度器。Kernels 不保留另一条选择路径。

### 一个 Cell 内部放什么

以下取自 [gfx1250 的 BF16 variable-K 实现][cell]。文件名是示例，入口和依赖以 manifest 为准。

```text
grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl/
  manifest.yaml       唯一注册点：契约引用、支持范围、入口、依赖、维护者
  src/
    entry.py          接收契约规定的参数，检查实参并启动
    supports.py       仅靠元数据判断的额外限制
    config.py         本实现如何按 shape 选择 tile、流水线和调参记录
    kernel.py  ...    算法、私有辅助代码；原生实现的构建与绑定也在 src/ 内
  tests/              Cell 自己的正确性测试，不必经 Harness 包装
  benchmark/bench.py  目标负载、补充对照项，复用公共计时流程
  results.jsonl       由测量产生的追加式记录
```

同一算法为一个新模型增加一行调参配置，改 `src/config.py`；如果两种算法要独立比较、晋升和回退，才分成两个 Cell。
`src/` 可以依赖声明过的 `common/` 组件和外部库，不能依赖兄弟 Cell、前端、Harness 或发布策略。
跨实现共享的是验收用例。只有多个生产实现已经在原样使用、需要共同维护的构件才进入 [common/][common]。

### Torch Cell：普通实现，默认由 Ops 指定

按契约划分 Torch Cell，而不是做一个能分派所有算子的 `torch` 后端。以下是建议的 Cell ID：

- `gemm/generic/torch`：普通 dense GEMM。例如在同精度、覆盖写入的 `NT` 调用中，入口可用 `torch.matmul(a, b.T, out=out)`。
- `grouped_gemm/generic/torch`：按专家分组的前向和输入梯度。
- `grouped_gemm/generic/torch_variable_k`：权重梯度，单独验证空专家、填充行和累加语义。

每个 Cell 都有自己的 manifest、`src/entry.py`、测试、基准和记录。声明 `frameworks: [pytorch]`、`abi: python`，
只列出已验证的架构和调用形式。`generic` 表示多架构共用源码，不保证所有 GPU 或 PyTorch 版本都支持。
入口只用原生 `torch` 算子或其等价组合，不回调 `turbo.ops`，也不依赖其他 Cell。底层使用哪种库由 PyTorch 决定。

默认身份只出现在 Ops 的策略里。Cell 的 manifest 不写 `default`，也不设置比其他实现更高的优先级。
与其他实现比较时直接按 ID 传入该 Cell 的入口，不在各个 benchmark 中另写一份 `torch` 基线。

## 2. 契约、准入和选择分别回答什么

**做法。** 一个契约一个模块（[例][harness]），调用字段是开头的字面量，验证方法（Harness）在同一模块里。
[生产入口][build] 和 `kernels check` 解析源码读取字段，不导入模块；[算子代码][calls] 按这些字段推导一次调用有哪些表示。
生产和验证从同一份契约取得这些信息。

| 问题 | 唯一负责方 | 以权重梯度为例 |
|---|---|---|
| 请求本身是否合法？ | `contracts/<contract>.py` | 输入共享收缩维，输出形状与分组数和转置要求一致；`add` 必须保留旧值 |
| 哪些表示与原请求等价？ | `contracts/<contract>.py` | 对允许交换操作数的乘积，可以用交换表达输出转置；不能为适配实现丢掉累加要求 |
| 实现能否接收这种表示？ | Cell 的声明与 `supports` | 支持 BF16 不代表支持 FP32 输出的累加；部分实现还要求整 tile |
| 这个环境能否运行它？ | 加载器 | 原生构建是否匹配、`requires` 的库是否安装；缺少构建不等于输入非法 |
| 多个实现都满足时用谁？ | `dispatch/_select.py` 按默认 ID 或显式配置选择 | PyTorch 默认选 Torch Cell，启用优化策略后 gfx950 和 gfx1250 可以选择不同实现 |
| 怎么证明实现满足承诺？ | Cell 自己的 `tests/`，由评审把关 | 用非零初值、空专家、带填充的输入和独立参考结果验证 |

Ops 定义调用方可观察的语义；其中实现必须遵守的部分写在 `dispatch/<operator>/contracts/<contract>.py`，Cell 按它实现，dispatch 按它翻译调用。
例如，何时需要累加由前端决定，`add` 对旧值的承诺只在契约中定义。契约只依赖主机可见的元数据和必要的公共格式定义。
`FIELDS`、`OPERANDS`、`LAYOUTS`、`PRECISIONS`、`TAKES` 是契约的词汇；参考实现、容差、`REQUIRED`、`REQUIRED_FORMS` 和计时协议是同一模块里的 Harness，供 Cell 的测试和 bench 使用。
沿用现有契约名，旧 manifest 的 `harness` 字段作为对应契约的引用，不要求每个 Cell 再填一份同义字段。

**测试归 Cell。** Cell 的 `tests/` 自己选参考和容差，不必调用 Harness 的 `check`。Turbo 信任 Cell 的测试，
评审时看参考是否独立、容差是否有依据、声明的范围是否都测到。契约模块里还没有 Harness 时也可以有 Cell，
这类 Cell 只靠自己的测试，没有 bench。

**准入只有一条路径。** 对同一个 Cell，生产和验证都从契约得到标准请求，再由 Kernels 检查框架、架构、布局、精度、调用形式、
`shapes` 和 `supports`。任何一项不通过都给出原因。直接按 ID 调用跳过的是候选排序，不是这道检查。
Ops 可以缩小候选范围，不能把 Kernels 拒绝的调用改判为可用。

**选择与执行的接口。** 框架入口提取实参元数据，`dispatch/<operator>/api.py` 用契约生成逻辑请求及允许的执行表示。
`dispatch/_select.py` 确定本次请求的候选范围，向 Kernels 查询准入和入口，返回选中的入口、采用的表示和选择原因。
没有显式配置时，候选只有默认 ID 对应的 Torch Cell。默认选择和显式 pin 这个 ID 的执行过程相同，报告中的选择原因不同。
`api.py` 按选中的表示安排参数顺序，具体的张量准备、流绑定和启动由框架侧完成。调优试跑复用相同的绑定逻辑，写入隔离的临时输出。
调度器不反向导入特定算子的 `api.py`，也不解释 GEMM 的转置或缩放规则。

**验证不经过选择。** 评测任务指定待测实现和对照基线，Harness 直接验证和计时，不导入 Ops、不查默认表。
要验证“生产实际选了谁”，则从公开算子发起调用，检查 Ops 的选择报告和实际执行入口是否一致。

## 3. 从调用到实现：两个容易混淆的例子

### Dense GEMM：谁决定能否交换操作数

同样是 `A[M,K] @ B[N,K]ᵀ`，调用方要求转置结果 `out[N,M]`。如果把“见到 `trans_c` 就交换 A、B”写进公共调度或 `api.py`，就会混淆两种契约：

- **BF16**：可以将结果写成 `B @ Aᵀ`。契约给出交换后的 `NT` 表示；若选中 [Triton Cell][bf16-cell]，框架侧按 `B、A、out` 绑定。
- **FP8 blockwise**：这个 `NT` 调用的 A 按行内的 K 块缩放，B 按 N、K 两维分块缩放，不能直接套用上述交换。
  [现有 Triton 入口][block-cell] 保留 A、B 及其各自的 scale，通过 `trans_c` 写出转置结果。

发布范围匹配的是调用方原来的 M、N 和输出要求；实现准入检查的是它实际收到的布局。两者都来自同一次契约解析。
新增一个能处理既有表示的 Cell，不需要给 `api.py` 增加分支。

### Grouped GEMM：谁决定能否覆盖输出

下面跟踪一次显式启用优化策略的 PyTorch MoE 权重梯度累加。取[已有基准中的形状][bench] `G=32, M=N=6144, K=16384`，
两个输入为 BF16，`out` 为有旧值的 FP32 `main_grad`，不转置输出，不限制 CU。这里的 `K` 是输入行数，每个专家参与计算的行数可以不同。
这是调用示例，不是这组形状已测得累加收益的声明。

1. **前端确定写入要求。** [梯度管理][ownership] 知道前一个 micro-batch 已经写过，所以本次只能 `add`。
   若某一步跳过了清零而旧内容无效，则必须完整覆盖或先可靠清零，不能把“允许覆盖”当成“旧值为零”。
2. **`api.py` 提交请求。** 由 `grouped_gemm_variable_k` 契约给出 `TN / bf16 / out=fp32 / write=add`。
   检查设备、形状、布局和缓冲区约束。只根据张量元数据做选择，不为选 kernel 从 GPU 读回每个专家的 token 数。
3. **Ops 选择实现。** 按第 4 节确定候选范围，向 Kernels 查询每项的准入结论和可加载性。
   即使上次同形状调用成功执行了 `overwrite`，只支持覆盖的实现也不能承接这次调用。
4. **框架侧绑定并执行。** 按 `api.py` 给出的参数顺序，将选中的实现和实际写入形式绑定到这次的张量、设备和流。调优如需试跑，使用隔离的临时输出。
   只有最终选择能操作真实 `main_grad`。空专家保留原值，填充行不参与乘积。
5. **反馈实际行为。** 向前端返回实际是覆盖还是累加，由前端记账。诊断报告记录实际实现 ID、调用形式、命中的策略及选择或回退原因。

**量化前就要知道格式怎么办？** 例如 [MXFP8 的分组算子][mx] 在量化前就需要确定操作数格式。
默认按对应 Torch Cell 声明支持的格式准备输入。若显式选择其他实现，`api.py` 应根据指定范围内的消费者共同支持的格式回答，
不能因为仓库里恰好有一个候选就改变答案。
一旦调用方已经按 `block16` 打包，正式调用只能选择能读该格式的实现，不能回退到把同一缓冲区当 `row_major` 读取的库。
（现状：库的 Cell 和其他 Cell 一样用 `takes` 声明自己读的格式，`block16` 的调用不会交给 `row_major` 的库。）
如果没有共同格式，就在准备输入时说明冲突。包级 [capabilities][capabilities] 只表示存在某项能力，不保证本次调用可用。

## 4. Ops 默认选择 Torch Cell，其他实现显式选择

**现状。** 目前普通 BF16 GEMM 的 [默认后端][dense] 是 hipBLASLt。[gfx950 的基准][torch-bench] 分别测量直调 hipBLASLt 和
`torch.matmul`，二者是不同的调用路径。下面是目标行为，不是对当前版本的描述。

### 默认只解析一个 ID

`dispatch/<operator>/policies/__init__.py` 按框架和契约给出默认 ID。例如 `(pytorch, gemm)` 对应 `gemm/generic/torch`。
Ops 直接按 ID 查找，不扫描 manifest、不读取调优结果、不启动跨实现计时。新增 Cell 或发布优化策略都不会改变这个映射。
JAX 不使用 PyTorch 的默认 ID，也不加载 Torch Cell。

只有调用方通过 API、环境变量或部署配置，为本次算子和精度指定了 Cell、后端，或主动启用了优化策略或调优，才改变候选范围。
例如，只为 FP8 指定后端，未配置的 BF16 前向和反向仍选 Torch Cell。

默认 ID 不豁免准入。例如，要求累加到已有的 FP32 `out` 时，不能用覆盖写入的 `torch.matmul` 代替。
若该契约还没有 Torch Cell，或它不支持这次调用，Ops 在执行前说明原因，提示显式指定兼容实现，不自行改用其他 Cell 或库。

### 现有 defaults 中，哪些信息属于 Ops

现有 [dense 默认表][dense] 按技术和契约指定 Cell，[grouped 默认表][grouped] 还区分布局。
以当前 MXFP8 GEMM 为例。[gfx950][dense950] 有 HIP Cell 和 hipBLASLt Cell，常规执行默认选 HIP Cell；
[gfx1250][dense1250] 的配置则注明 hipBLASLt 的结果不正确，默认选 FlyDSL。
前者是两个可用实现之间的取舍，后者还包含一条正确性限制。即使用户显式指定了库，也不能绕过这条限制。

- `backend`、`cells` 决定启用优化策略后优先使用谁，归 Ops。原默认表不能自动成为用户配置。
- `libraries` 描述库在哪些条件下能正确执行，写进库 Cell 的 `archs` 和 `supports`，归 Kernels。允许回退到哪些 Cell、顺序如何，仍由 Ops 决定。
- `any_shape` 不再作为策略开关。真实支持范围由 Cell 的 manifest 和 `supports` 声明，扩大范围时补边界验证。
- `gradients_as_nt` 是 Ops 在合法表示之间的偏好。`single` 涉及的候选限制归 Ops；若只有一个合法候选，可以简化选择，但不能跳过准入。

### 显式启用的优化策略

`dispatch/<operator>/policies/<arch>.py` 只描述可选的优化，不定义未配置时的行为。策略可以只覆盖少数调用；
未命中规则的 PyTorch 调用仍选 Torch Cell。同一契约可在基础规则上追加互不重叠的局部替换。每条规则只写三件事：

- **范围**：对用户请求匹配精度、逻辑布局、写入形式、输出类型、存储格式和资源约束。未限制的字段表示全部。
  静态维（专家数、权重形状）可取精确值或闭区间。动态维由每一步的数据决定，例如 grouped-M 的 `m`、variable-K 的 `k`，
  都是 token 数；契约标出哪些维是动态的，规则对它们只能写闭区间，否则规则几乎命中不了。
  先匹配原请求，再做等价变换，避免交换操作数改变策略。模型名、GPU 上的路由值、历史耗时不作匹配条件。
- **执行顺序**：首选实现和有序回退项，引用稳定 Cell ID 或库标识。局部替换优先于基础规则；
  同一契约下两条局部规则重叠时拒绝发布，不用文件顺序打破平局。
- **策略内调优集合**：显式列出允许比较的实现，受发布预算约束。未指定时只用该规则的执行列表。
  超出预算在评审时处理，不在运行时按发现顺序截断。

### 选择方式的边界

| 用户意图 | 搜索范围 | 没有可用实现时 |
|---|---|---|
| PyTorch 未显式指定 | 只检查该契约的 Torch Cell | 说明不支持的条件，不隐式切换后端 |
| Kernels 按 ID 直接调用 | 直接检查并运行指定实现，不经过 Ops | 给出拒绝原因，不换实现 |
| Ops 按 ID pin Cell | 走公开算子的请求与绑定流程，只看指定实现，可选尚未晋升的候选 | 给出拒绝原因，不换实现 |
| pin 后端 | 只在指定技术内按当前模式选择，不能跨后端 | 报错，不回到其他技术 |
| 显式启用优化策略 | 命中规则的首选，再按序回退；`preferred` 只在允许范围内调整顺序 | 严格模式在需要回退时即报错；普通模式记录回退，全部不可用时报错 |
| 显式启用策略内调优 | 只比较命中规则的调优集合，不能从全库补选 | 无有效计时则按策略顺序执行，仍遵守 pin |
| 显式探索 | 用户列出的 ID 或全量发现的活跃实现，仍做相同准入检查 | 报告排除原因；探索结果不写回发布策略 |

首选、回退和策略内调优集合去重后的总数受同一预算约束。按策略引用直接找实现，不扫描所有 manifest。
按 ID 指定优先于调优；指定后端时先限制技术，再在其中选择或计时。候选合入后可单独调用、验证和探索，
但不能自动进入策略内调优、回退列表或量化前的格式选择。现有显式调优开关的兼容方式见第 7 节。

### 局部晋升示例

假设训练任务显式启用 gfx1250 优化策略，原首选 A 是[当前默认表][gfx1250]中的 `bf16_variable_k_tdm_flydsl`，
新实现 B 也支持第 3 节的 grouped GEMM 累加请求。晋升和撤回只改 `dispatch/grouped_gemm/policies/gfx1250.py`。
下表只描述启用该策略的任务。未配置的任务仍选 `grouped_gemm/generic/torch_variable_k`，不受 A、B 排序影响。

| 阶段 | 目标调用 | 其他调用 |
|---|---|---|
| B 合入，尚未晋升 | 策略仍选 A；可 pin B 做比较 | 选择不变 |
| 只晋升第 3 节的形状（专家数和权重形状取精确值，token 数取区间）和累加形式 | 首选 B，执行前不可用时按策略回到 A；策略内调优限 B、A | `overwrite`、其他形状、gfx950 均沿用原策略 |
| 撤回晋升 | 删除该条局部替换，恢复原规则，旧策略的缓存不得继续选 B | 选择不变 |

这条规则无法区分同一形状下的均衡路由和热点路由。因此两种分布都属于晋升的验证范围。
如果只在均衡路由上验证过，不能把“均衡”写进规则来规避缺失的证据。

## 5. 缓存和失败不能改变调用语义

**先确定是否显式指定，再查缓存。** 取消配置后立即恢复默认 Torch Cell，不需要用户清空缓存。
在显式选择路径中，Ops 只缓存选择，不缓存上一次调用。[当前非调优缓存][selection] 会复用之前的 `Call`。目标设计中，命中只是得到一个优先复核的实现 ID，
当前请求仍要生成自己的合法表示、写入形式和实参绑定。区分两类缓存：

- **选择缓存**必须区分设备、契约、调用形式、策略版本、pin 和模式。影响准入的事实要么进入键，要么在命中后复核。
  例如 scale 的形状、输出对齐和写入权限。上次走了回退项时，还要确认更高优先级的实现本次仍不可用。
- **调优缓存**还要区分候选集合、实现版本、运行环境和计时条件。探索结果不能污染策略内调优。
  动态 token 数即使按区间复用性能结论，准入仍看本次准确形状。图捕获期间不启动计时。

**真实输出的执行边界是把它交给入口的那一刻。** 不能靠异常类型猜测 GPU 是否已写入。

| 阶段 | 允许的处理 |
|---|---|
| 请求非法 | 直接报错，不搜索候选 |
| 执行前不支持或无法加载 | 记录原因，按选择方式决定能否换候选 |
| 在临时输出上调优 | 可排除不可用项；已通过准入却拒绝合法请求属于契约错误，单独报告，不当作一次慢样本 |
| 已向入口传入真实输出 | 失败直接传播，不重选、不重试，不承诺失败后缓冲区仍可用 |

“最多一次”针对一次逻辑请求，不限制一个 Cell 内部需要几次 kernel launch。

## 6. 测量边界与发布证据

### 一次 benchmark 负责什么

调用方指定 GPU、Cell 和 workload。Kernels 检查设备与输入是否受支持，验证正确性，通过后按 Harness 的协议计时。
指定设备不适用时报告原因，不自行换卡。预热、同步和重复采样属于计时协议；遇到资源冲突时是否等待、换卡或重跑整次实验，
由运行者、CI 或外部调度系统决定。

每次输出包含 **Cell ID、workload、设备信息、计时协议和实测结果**。例如，测量一次 grouped GEMM 时，
应能看出路由分布、写入形式、GPU 型号和架构、正确性结论，以及按协议统计的耗时。未计时的项说明原因。
短时忙碌度采样不能证明整个测量期间设备独占。Turbo 不给结果标注“独占测量”；若发布评审要求独占，须由外部执行环境提供依据。

### 证据如何留存

1. **公共验收要求**由算子维护者在 `dispatch/<operator>/contracts/` 定义。Cell 的 `benchmark/bench.py` 可以补充负载和对照项，
   不能移除必测项或取代生产基线。变更容差、必测负载或协议要独立评审。
2. **单实现记录**追加到 Cell 的 `results.jsonl`。保留上述输出，注明精度、布局、形状和可复现的分布，
   记录当时的 commit，要核对被测代码就检出那个 commit。对照结果还要标明基线版本。
3. **生产替换证据**随策略变更提交评审。同场比较新旧实现和默认 Torch Cell。不支持的调用单独标注，不宣称相对 `torch` 的加速。
   按[公开算子基准][training]回放目标和相邻负载，再给出实际训练任务的步耗时或吞吐变化。模型形状回放不能替代训练步。
   发布对照报告作为版本产物留存，不进入生产包的选择路径。

**性能基线不能兼任正确性参考。** 例如验证 dense GEMM 时，Torch Cell 和优化候选都与 [Harness 的 FP64 参考][gemm-harness]比较。
比较耗时时才以 Torch Cell 为基线，记录实际 Cell ID 和 PyTorch 版本。

**发布门槛。** CI 对默认 Torch Cell，以及首选、回退和策略内调优集合中的 Cell 和库，逐架构、逐调用形式核对当前版本的正确性记录。
缺失、不完整或失败都不能通过。库是 Cell，记录和其他 Cell 一样由 bench 产生，并写明库的版本。门槛按架构逐个开启：一个架构的记录全部重录完，就打开它的门槛，不等其他架构。晋升还须评审替换范围内的性能和训练收益，不能仅凭正确性通过就自动晋升。
仅有 `overwrite` 的性能数据不能支持 `add` 的加速结论，`generic` 在一个架构的记录也不能替另一个架构背书。
改动已上线实现或共享组件后，要重新检查受影响的发布范围。若要求只回退策略就能恢复旧行为，必须保留可执行的旧版本；
在同一 ID 下原地替换源码不具备这个保证。

## 7. 迁移边界与验收

**兼容优先。** 保留公开算子签名、Cell ID、manifest 和已有记录的可读性。[目录检查器][layout]、打包和契约读取需要先认识新路径。
先让现有调用方使用 Kernels 的统一准入接口，再将选择逻辑和可选策略一起迁到 Ops，切换调用方后删除旧的 `dispatch*.py`。
不在 Kernels 中保留反向导入 Ops 的转发入口。目录调整、合入 Torch Cell 和将其设为默认分开评审。

**切换默认前先核对覆盖范围。** 逐项验证 Torch Cell 的前向、输入梯度和权重梯度，特别是 grouped GEMM、低精度输入和 FP32 梯度累加。
列出原先可用、切换后需要显式配置的调用及对应选择方式。使用相同输入依次验证无配置、显式指定、清除指定三种状态：
普通 BF16 GEMM 应依次执行 `gemm/generic/torch`、指定实现、`gemm/generic/torch`，即使已有调优缓存也一样。
核对默认、显式 pin 同一 ID 和直接调用都进入同一个 `src/entry.py`。不支持的调用应明确报错，真实输出未被修改。

**从 Turbo 移除 GPU 租约（已完成）。** `_gpu_lease.py` 已删除，没有迁入其他目录。改动覆盖三处：

- [公共基准入口][bench-driver]与[单次调用入口][cli]：移除 `_bench.py` 和 `run --bench` 对租约的依赖，取消等待设备空闲和检查忙碌度的逻辑，
  删除 `--wait`、`--allow-busy` 及 `PRIMUS_TURBO_GPU_LOCKS` 配置。
- [在线调优][dispatcher]：移除申请、等待租约和按租约状态决定是否持久化调优结果的逻辑。保留对缓存并发写入的保护。
- 测量记录：新记录不再采集 `gpu_busy_percent`。历史记录仍可读取，不能把字段为零或缺失解释为独占。

验收时只向进程暴露指定的 GPU，不提供共享租约目录或忙碌度读数。两个基准入口都应能完成验证和计时，在线调优也应能正常运行。

**先用 dense GEMM 核对职责是否拆干净。** 除了计算入口，还要覆盖[前端直接导入的辅助信息][frontend]：逻辑形状、
梯度布局偏好、低精度输出大小限制。前端通过 `api.py` 查询，不能改成直接依赖库的内部常量。
沿用[现有跟踪测试][trace]在入口处观察实际执行的方式，核对前向、输入梯度和权重梯度与报告一致。
保留报告中的 `GEMMKernelDispatcher` 作为兼容名称，不要求保留同名 Python 类。再覆盖转置输出和 FP32 累加。
显式选择库时也走公共选择流程，不要求额外的 dispatcher。

JAX 目前仍有[直接启动路径][jax]，不能用 PyTorch 的验证结果宣称 JAX 已覆盖。跨卡通信和持久上下文的生命周期另议。

再用 gfx950、gfx1250 的 grouped GEMM 验收候选合入与晋升，要求观察到以下结果：

- 不导入 Ops，仍能发现、直接运行、验证和测量指定的 Cell。单独改变 Ops 的首选顺序，同一 Cell 的准入结论和直接执行路径不变。
- 新增两个候选时，除各自 Cell 外不修改共享文件；默认 Torch Cell、已发布策略的候选集合和量化格式均不变。
- 同一边界输入走默认、直接调用、pin、显式策略、调优，对同一 Cell 的准入答案一致。交替改变 scale 形状、输出对齐或累加要求，冷热缓存结论一致。
- 用先写入再抛错的测试入口，真实输出只交付一次；用多次 micro-batch 和空专家检查旧梯度不会丢失。
- 回放第 4 节的晋升与撤回，只有显式启用策略且命中目标范围的调用发生预期变化；停用旧实现前查清首选、回退、调优和已知显式引用。

**待拍板的两项发布选择：** 策略内调优的候选预算取多少，需要用训练启动开销决定；现有 `PRIMUS_TURBO_AUTO_TUNE=1`
建议先保留全量探索语义，另行显式选择有界调优，避免升级时静默改变已有用户的搜索范围。

[base]: https://github.com/AMD-AGI/Primus-Turbo/tree/637e30759643efc88c1d119e95e46ada71475d57
[direct]: ../../primus_turbo/kernels/__init__.py
[dispatcher]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py
[gemm-entry]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch.py
[request]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_request.py
[bf16]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_bf16.py
[fp8]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_fp8.py
[fp4]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_fp4.py
[fp6]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_fp6.py
[aiter]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_aiter.py
[bf16-cell]: ../../primus_turbo/kernels/gemm/gfx950/bf16_persistent_triton/src/entry.py
[torch-bench]: ../../primus_turbo/kernels/gemm/gfx950/bf16_persistent_triton/benchmark/bench.py
[gemm-harness]: ../../primus_turbo/pytorch/ops/gemm/contracts/gemm.py
[block-cell]: ../../primus_turbo/kernels/gemm/generic/fp8_blockwise_autotune_triton/src/entry.py
[frontend]: ../../primus_turbo/pytorch/ops/gemm/fp8.py
[trace]: ../../tests/pytorch/ops/test_gemm_trace.py
[entry]: ../../primus_turbo/pytorch/ops/grouped_gemm/dispatch/api.py
[cell]: ../../primus_turbo/kernels/grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl/manifest.yaml
[common]: ../../primus_turbo/common/README.md
[harness]: ../../primus_turbo/pytorch/ops/grouped_gemm/contracts/grouped_gemm_variable_k.py
[build]: ../../primus_turbo/kernels/_build.py
[calls]: ../../primus_turbo/pytorch/ops/grouped_gemm/dispatch/_cells.py
[bench-driver]: ../../primus_turbo/kernels/_bench.py
[cli]: ../../primus_turbo/kernels/__main__.py
[bench]: ../../primus_turbo/kernels/grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl/benchmark/bench.py
[ownership]: ../../primus_turbo/pytorch/core/grad_ownership.py
[mx]: ../../primus_turbo/pytorch/ops/grouped_gemm/dispatch/_fp8.py
[capabilities]: ../../primus_turbo/capabilities.py
[dense]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/defaults/__init__.py
[dense950]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/defaults/gfx950.py
[dense1250]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/defaults/gfx1250.py
[grouped]: ../../primus_turbo/pytorch/ops/grouped_gemm/dispatch/policies/__init__.py
[selection]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py
[gfx1250]: ../../primus_turbo/pytorch/ops/grouped_gemm/dispatch/policies/gfx1250.py
[training]: ../../benchmark/README.md
[layout]: ../../primus_turbo/kernels/_cell.py
[jax]: ../../primus_turbo/jax/lax/grouped_gemm_flydsl.py
