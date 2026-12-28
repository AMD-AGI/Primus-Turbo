# Kernel Cell 落地设计：文件归属、接口与迁移代价（讨论稿）

[设计方针](kernel-cell.zh.md)和[详细设计](kernel-cell-details.zh.md)确定了分界：**Kernels 提供实现，Ops 决定使用谁。**
本文是它们的下一层：把这个分界对到当前分支的每个文件上，写出几个接口的具体形状，并列出工具和证据要付的代价。

本文不重复前两份的内容，也不改变它们的结论。对照源码后发现需要确认的地方，集中在[第 6 节](#6-需要确认的点)。
标为“现状”的内容都对照 [`637e3075`][base] 核对过；行数是 `wc -l` 的结果，文件数只统计 `.py`。

## 1. 现状的规模和名词

| 部分 | 现状 |
|---|---|
| 公共选择代码 | `kernels/_dispatch.py` 936 行，`kernels/_dispatch_cells.py` 895 行，`kernels/_tune_store.py` 336 行 |
| dense GEMM 的算子级选择代码 | `kernels/gemm/dispatch*.py` 7 个文件，1971 行 |
| grouped GEMM 的算子级选择代码 | `kernels/grouped_gemm/dispatch*.py` 3 个文件，1905 行 |
| 默认表 | `kernels/gemm/defaults/` 3 个架构，`kernels/grouped_gemm/defaults/` 2 个架构 |
| 库后端 | 14 个 `KernelBackend` 子类，分散在上面 10 个算子级文件里。[#927][pr927] 之后，跑有 Harness 的契约的 7 个声明了 `TAKES`；4 个 grouped FP8 库不跑有 Harness 的契约，`TAKES` 为空；FP4、FP6 的 3 个不经过 Cell 的包装 |
| 实现和验收 | 25 个 Cell，9 个 Harness，记录 25/25 为当前版本 |
| 不在本文范围内 | `kernels/quantization/dispatch.py` 1016 行，没有 Cell（见第 6 节 Q5） |

下文用到一个前两份文档里没有的词：**签名族**，指参数相同的一组公开入口。现在每个签名族有一个 dispatcher 子类。
一次调用先属于某个签名族，再按它的参数落到这个族的某一个契约上。`api.py` 要做的第一件事就是这一步。

| 算子 | 签名族 | 公开入口 | 契约 | 有 Harness | 现在的候选 |
|---|---|---|---|:-:|---|
| `gemm` | bf16 | `gemm`、`gemm_add` | `gemm` | 是 | Cell（Triton、FlyDSL、HipKittens），hipBLASLt |
| `gemm` | fp8 | `gemm_fp8`、`gemm_fp8_add` | 按 scale 粒度四选一：`gemm_fp8_tensorwise`、`gemm_fp8_rowwise`、`gemm_fp8_blockwise`、`gemm_mxfp8` | 是 | Cell（Triton、FlyDSL、HIP），hipBLASLt，CK |
| `gemm` | fp4 | `gemm_fp4`、`gemm_fp4_add` | `gemm_mxfp4`、`gemm_mxfp4_preshuffled` | 否 | hipBLASLt，AITER |
| `gemm` | fp6 | `gemm_fp6`、`gemm_fp6_into` | `gemm_mxfp6` | 否 | AITER |
| `grouped_gemm` | grouped-M | `grouped_gemm` | `grouped_gemm` | 是 | Cell（FlyDSL），CK，hipBLASLt |
| `grouped_gemm` | variable-K | `grouped_gemm_variable_k`、`grouped_gemm_variable_k_into` | `grouped_gemm_variable_k` | 是 | 同上 |
| `grouped_gemm` | FP8 grouped-M | `grouped_gemm_fp8` | `grouped_gemm_mxfp8`；`grouped_gemm_fp8`（按 tensor 或按行缩放） | 只有 MX | 同上；非 MX 的只有库 |
| `grouped_gemm` | FP8 variable-K | `grouped_gemm_fp8_variable_k`、`grouped_gemm_fp8_variable_k_into` | `grouped_gemm_mxfp8_variable_k`；`grouped_gemm_fp8_variable_k` | 只有 MX | 同上；非 MX 的只有库 |

`schedule="work_steal"` 的 grouped 调用是 CK 独有的两个契约（`grouped_gemm_work_steal`、`grouped_gemm_variable_k_work_steal`）。
契约名就是 manifest 的 `harness` 字段，不写时是算子名。bf16 的 dense Cell 都没写，所以属于 `gemm`。

## 2. 现有文件归到哪里

目标目录见详细设计第 1 节。下面只写每个现有文件里的每一块去哪。

### 2.1 公共选择层

| 现在 | 内容 | 归属 |
|---|---|---|
| `kernels/_dispatch.py` | `KernelBackend`、五条选择规则、跨实现调优和计时、回退、选择报告 | `dispatch/_select.py` |
| `kernels/_tune_store.py` | 磁盘上的调优记录 | `dispatch/_tune_store.py` |
| `kernels/_dispatch_cells.py` L74–L121 | Cell 开关（`set_kernel_cells`、`tune_selection`） | Ops：选择方式 |
| 同上 L124–L173 | `Call`（用契约词汇写出的一次调用）、`CellRefused` | Kernels 的直接接口。`Call` 和 `kernels.request` 现在是同一件事的两种写法，合成一个 |
| 同上 L177–L344 | 按后端和契约列出候选（`_of_backend`、`_of_contract`） | Ops：候选范围 |
| | 准入（[`_supported`][supported]）、加载和入口解析（`_load`、`_entry`） | Kernels 的直接接口，和 `kernels.accepts`、`kernels.entry` 合并 |
| | [`_taken_above`][taken-above] | 删除（`any_shape` 取消之后没有调用方） |
| 同上 L346–L375 | 读 tensor 属性的辅助函数（对齐、dtype 名、能否累加进 `out`） | 框架侧，见 3.1 |
| 同上 L379–L736 | [`Cells`][cells]：`calls`、`why_no_call` | 契约（3.2） |
| | `run` | 框架侧的实参绑定（3.4） |
| | `default_cell`、`default_backend`、`default_for` | Ops：发布策略 |
| | `candidates`、`backend`、`tune_candidates`、`refusal`、`kernel_backend` | Ops：公共调度 |
| 同上 L739–L895 | `CellDispatcher`：选择缓存、`takes` 查询、调优记录的指纹 | Ops：公共调度 |

### 2.2 `kernels/gemm/` 的 7 个文件

| 现在 | 行数 | 里面的每一块 | 归属 |
|---|---:|---|---|
| `dispatch.py` | 322 | 8 个公开入口、前端的查询接口、`_run`、`_default`、MXFP6 改写成 MXFP4 的组合 | `dispatch/gemm/api.py` |
| `dispatch_request.py` | 73 | 布局名、逻辑形状 | `kernels/gemm/contracts/` |
| | | `tune_key` | 删除：键由请求元数据生成（3.1） |
| `dispatch_bf16.py` | 261 | `calls`、`why_no_call`（L58–L104） | `contracts/` |
| | | `run`（L106–L129） | 框架侧 |
| | | `GEMMHipBLASLtBackend`（L139–L183） | `libraries/hipblaslt.py` |
| | | 后端表、`_signature`、dispatcher 子类（L186–L261） | 删除：候选来自 manifest 和库适配器，顺序来自策略 |
| `dispatch_fp8.py` | 504 | “按 scale 粒度属于哪个契约”、`calls`、`why_no_call` | `api.py` 决定契约，`contracts/` 判断合法性和表示 |
| | | `run`（L233–L269） | 框架侧 |
| | | hipBLASLt、CK 两个后端 | `libraries/hipblaslt.py`、`libraries/ck.py` |
| | | `prefers_nt` | `api.py` 的查询接口 |
| `dispatch_fp4.py` | 317 | raw 和 preshuffled 的区分 | `contracts/` |
| | | 输出不超过 2³² 字节（hipBLASLt 和 AITER 都有这个上限） | 两个库的适配器；前端要提前知道，由 `api.py` 转述 |
| | | hipBLASLt、AITER 两个后端 | `libraries/` |
| `dispatch_fp6.py` | 332 | 打包 buffer 和显式 M、N、K 的一致性检查 | `contracts/` |
| | | AITER 后端 | `libraries/aiter.py` |
| `dispatch_aiter.py` | 162 | 补齐、2 GiB 以上的输出分块、bias 的尾处理 | `libraries/aiter.py` |

### 2.3 `kernels/grouped_gemm/` 的 3 个文件

| 现在 | 行数 | 里面的每一块 | 归属 |
|---|---:|---|---|
| `dispatch.py` | 674 | 公开入口、默认值的读取、“单个 group 转给 dense GEMM” | `dispatch/grouped_gemm/api.py` |
| | | CK 和 hipBLASLt 的 4 个后端、work-steal 的计数器（L102–L408） | `libraries/ck.py`、`libraries/hipblaslt.py` |
| | | 调优时把 `group_lens` 换成均匀分布（`_balanced`） | Ops 的调优；和“按负载测量”的关系见第 6 节 Q6 |
| | | 两个 dispatcher 子类和 `make_key` | 删除 |
| `dispatch_cells.py` | 282 | 两个契约的 `calls`、`_unsaid` | `contracts/` |
| | | 两个 `run`（L91–L99、L207–L238） | 框架侧 |
| `dispatch_fp8.py` | 949 | 4 个库后端（L76–L392） | `libraries/` |
| | | 两个 MX 契约的 `calls`、`_unsaid`，两个 `run` | `contracts/`，框架侧 |
| | | 公开入口、量化前的查询（`mxfp8_operand_format`、`mxfp8_reads_k_blocked`、`adds_mx_into`） | `api.py` |

### 2.4 默认表的字段

字段的归属和详细设计第 4 节一致，这里补上现状的数字。

| 字段 | 现状 | 归属 |
|---|---|---|
| `backend`、`cells` | dense 的 `cells` 以（技术，契约）为键，grouped 以（技术，契约，布局）为键 | Ops 的发布策略 |
| `gradients_as_nt`、`single` | 只有 dense 有 | Ops |
| `libraries` | 哪个库在这个架构上能把哪个契约算对 | Kernels 的库适配器 |
| `any_shape` | 10 个默认项开着，涉及 8 个 Cell | 取消。这 8 个 Cell 各自放宽声明并补边界验证 |

`Defaults` 和 `DefaultCell` 现在在两个算子里各定义了一遍。搬到 Ops 时合成一个类型。

### 2.5 要改 import 的地方

| 被 import 的模块 | 前端 | 测试 | `kernels/` 内部 |
|---|---:|---:|---:|
| `kernels.<op>.dispatch*` | 8 | 24 | 7 |
| `kernels._dispatch` | 2 | 9 | 8 |
| `kernels._dispatch_cells` | 0 | 15 | 7 |
| `kernels._tune_store` | 0 | 5 | 4 |
| `kernels.<op>.defaults` | 0 | 8 | 13 |
| 合计（去重） | 10 | 31 | 16 |

两点现状对迁移有利：

- `kernels/` 下的工具（`_cell.py`、`_build.py`、`_records.py`、`_bench.py`、`__main__.py`）都不 import 选择代码。
  `capabilities.py` 只 import `kernels`。所以“不导入 Ops 也能发现、直接运行、验证和测量”现在就成立，迁移不需要先解开什么。
- Harness 的基线和各 Cell 的 `bench.py` 直接调库的绑定，不经过 `KernelBackend` 子类。库适配器怎么改，都不影响证据。

## 3. 接口

### 3.1 请求元数据

详细设计要求“公共调度从同一份请求元数据生成缓存键，不再独立解析张量”。这里把“请求元数据”定成一个具体的东西。

**内容。** 每个 tensor 读五项：形状、精度名、stride、起始地址的对齐、所在设备。对齐记成 `data_ptr` 能整除的最大 2 的幂，
封顶 256 字节：现有准入用到的要求不止一种（16 个元素、16 字节、scale 的 4 字节），一个布尔值不够。标量参数原样放进去：转置标志、
输出精度、缩放粒度、是否累加、`may_store`、CU 上限、`schedule`。它是一个可哈希的扁平元组，由框架侧构造，
不含 `torch.dtype` 这类框架对象。tensor 里的值（`group_lens`、scale 的内容）不在其中。
现有的选择代码没有读 tensor 值的地方，所以这条不改变行为。

**规则。** 契约的合法性检查、等价表示的生成、库适配器的准入，参数只有这份元数据，拿不到 tensor。
Cell 的准入只看契约给出的表示（[`_supported`][supported] 现在已经是这样）。
于是“准入结论是缓存键的函数”由函数签名保证，不靠评审去对照两段代码。

**开销。** 这个元组每次调用都要构造。dense GEMM 现在一次调用的主机耗时是 16–17 µs（#922 时的测量），
先在一个签名族上测清开销，再推广。动态维（token 数）的精确值进键，意味着每出现一个新的 token 数就做一次准入，这一项也要测。

**现状的差距。** 键由各 dispatcher 的 `make_key` 手写（[BF16 的][bf16-key]），和 `calls` 各写各的。
下面这些条件准入判断会看，但不在键里。这是读源码得到的，后果没有用探针验证：

| 签名族 | 准入判断看、键里没有的 |
|---|---|
| dense bf16 | `b` 所在的设备；累加时 `out` 的形状 |
| dense fp8 | `b` 和两个 scale 所在的设备；scale 的具体形状（键里只有维数）、dtype、是否连续；累加时 `out` 的形状 |
| grouped FP8 variable-K | scale 的具体形状和 dtype；各 tensor 是否在同一个设备上；`out` 的形状；架构 |

### 3.2 契约模块提供什么

详细设计把词汇、合法性和等价表示都放在 `contracts/<contract>.py`。这里建议在同一个目录下分成两类模块（第 6 节 Q2）：

```python
# contracts/gemm.py：一个契约一个文件，只有字面量（现在 Harness 文件开头的五个常量，原样搬来）
FIELDS = ("m", "n", "k")
OPERANDS = ("a", "b", "out")
LAYOUTS = {"NT": {"a": ("m", "k"), "b": ("n", "k")}, ...}
PRECISIONS = ("bf16", "fp16", "fp32")
TAKES = {"write": ("overwrite", "add"), "out": ("same", "fp32", "other16")}
```

```python
# contracts/_dense.py、_fp8.py ……：一个签名族一个文件，是代码（示意）
def illegal(meta) -> Optional[str]: ...           # None，或者这个请求为什么不合法
def representations(meta) -> Tuple[Call, ...]: ...  # 与原请求等价的表示，首选的在前；空表示只有库能接
def why_none(meta) -> str: ...                    # representations 为空的原因，用于 pin 的报错
```

分成两类文件有两个原因：

- **粒度不同。** 词汇是每个契约一份。合法性检查是每个签名族一份：FP8 的一次调用要先看 scale 粒度才知道属于四个契约里的哪一个，
  现在的 [`calls`][fp8-calls] 也是四个契约共用一段代码。
- **证据的失效范围不同。** 见 4.1：Harness 只 import 字面量文件，改合法性检查就不会让记录过期。

`illegal` 和 `representations` 要分开。现在两种情况都表现为 `calls()` 返回空：请求本身不合法（操作数不在同一个 GPU 上、形状对不上），
和请求合法但没有契约能描述它。前一种应该直接报错，后一种应该继续看库。现状里不合法的请求没有统一的出口：
有的在 `make_key` 的 assert 里失败，有的走完所有后端后报 “No compatible backend”，
有的会通过库的 `can_handle`（hipBLASLt 的 BF16 后端不看 `b` 在哪个设备上）。

### 3.3 库适配器

```python
# kernels/gemm/libraries/hipblaslt.py（示意）
ID = "library/hipblaslt"

def computes(arch: str, contract: str) -> bool: ...   # 现在 defaults 里的 libraries
def takes(contract: str, meta) -> bool: ...           # 现在的 can_handle
def why_not(contract: str, meta) -> Optional[str]: ...
```

- 现有 14 个后端的 `can_handle` 只读 tensor 的属性（维数、dtype、形状的整除条件、是否连续），可以直接改成读元数据。
- 限制旁边注明是在哪个架构上测出来的。CK FP8 后端现在已经是这样写的。
- 库调用在报告和调优记录里的 ID 现在是 `legacy/<backend>`。发布策略要引用库，需要一个稳定的库标识，见第 6 节 Q4。
- 形式部分已经有了：[#927][pr927] 的 `KernelBackend.TAKES` 按契约列出库执行的调用形式，词汇和 manifest 的 `takes` 相同
  （`write`、`out`、`operand_format` 等）。搬到适配器时原样带上，`takes(contract, meta)` 只管形式以外的条件：形状的整除、
  输出大小的上限、对齐。这些声明目前由 `can_handle` 推出，要补按契约的正确性记录（详细设计第 6 节的发布门槛）。

### 3.4 框架绑定

详细设计要求 `dispatch/` 不依赖具体框架。现状是公共选择层直接用 torch 做下面这些事，它们就是 Ops 需要框架侧提供的全部：

| Ops 需要的 | 现在怎么做 | 用在哪 |
|---|---|---|
| 从实参提取请求元数据 | 各 dispatcher 的 `make_key`、`calls` 直接读 `torch.Tensor` | 每次调用 |
| 按选中的表示绑定实参并启动 | 6 个 `Cells.run`，14 个后端的 `execute` | 每次调用 |
| 为调优试跑准备隔离的输出 | [`torch.zeros_like(out)`][tuning-inputs] | 调优 |
| 计时和同步 | [`torch.cuda.Event`、`torch.cuda.synchronize`][profile] | 调优 |
| 是否正在图捕获或编译 | `torch.cuda.is_current_stream_capturing`、`torch.compiler.is_compiling` | 决定是否计时 |
| 设备和运行环境 | `torch.cuda.current_device`、设备属性、torch 和 HIP 的版本 | 调优记录的键 |

现在 25 个 Cell 声明的框架都只有 `pytorch`，库的调用也都注册在 PyTorch 的扩展里。
所以这层绑定在 JAX 迁过来之前只有一个使用者。这是一个排期问题，见第 6 节 Q3。

### 3.5 发布策略的数据形状

详细设计第 4 节用文字定义了一条规则的三个部分。落成数据大致是这样（名字都是示意）：

```python
# dispatch/grouped_gemm/defaults/gfx1250.py（示意）
POLICY = {
    "grouped_gemm_variable_k": Policy(
        base=Rule(run=("grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl",)),
        local=(
            Rule(
                where={"precision": "bf16", "write": "add", "out": "fp32", "g": 32, "m": 6144, "n": 6144, "k": 16384},
                run=("grouped_gemm/gfx1250/<B>", "grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl"),
            ),
        ),
    ),
}
```

写成这样之后，有三件事不用 GPU 就能在 `check` 里做：

- `where` 的键只能是这个契约的 `FIELDS`、`LAYOUTS`、`PRECISIONS`、`TAKES` 里的名字，值只能是精确值或闭区间。拼错的字段当场报错。
- 每个范围都是一个“盒子”，所以两条局部规则是否重叠可以静态判定。
- `run` 和调优集合里点名的每个 Cell，在这个架构上是否有当前版本的记录，以及它声明的 `shapes` 是否覆盖 `where`。这就是发布门槛。

“策略版本”要进选择缓存的键。现在调优记录已经用[选择代码的文件指纹][fingerprint]做同样的事，可以照此对策略文件取指纹。

### 3.6 缓存和失败对应的代码

详细设计第 5 节的两条要求，对应到现在的两处代码：

- [`CellDispatcher.dispatch`][cache] 命中后直接执行缓存的 `Call`，捕获 `CellRefused` 后重选并再执行一次。
- [`_race`][race] 把候选抛出的任何异常都记成“不是候选”。已通过准入的 Cell 拒绝合法请求，在这里和加载失败没有区别。

命中后要不要复核，有两步走法。第一步按详细设计的建议：只缓存实现 ID，每次命中都重新生成表示并复核准入。
代价有一个参考值：#922 开发时在 gfx1250 上测过一次 grouped BF16，命中后直接执行时每次调用的主机耗时约 46 µs，
每次都重新翻译时是 58 到 71 µs。第二步用 3.1：键就是请求元数据，准入结论是键的函数，“冷热路径等价”不需要另外证明。
这时把复核降级成调试开关，在 CI 里开着跑，用来发现有人在契约代码里读了元数据以外的输入。

## 4. 证据和工具的代价

### 4.1 证据

**把词汇移出 Harness 文件，全部记录会过期一次。** 记录用 Harness 的 hash 绑定，[这个 hash][harness-hash]
覆盖 Harness 模块的代码。五个常量是代码，搬走之后 9 个 Harness 的 hash 都变，25 个 Cell 的现有记录全部变成 `stale`。
记录仍然可读，但不再是当前版本，过不了发布门槛。要在三种架构上重录 27 组：gfx942 上 4 个 Cell，gfx950 上 12 个，
gfx1250 上 11 个（`generic` 的那个 Cell 在三个架构上各算一次）。

**hash 的定义要跟着改。** 它现在覆盖 Harness 模块、它 import 的同目录模块和组件。契约文件要算进去，否则以后改 `TAKES` 不会让记录失效。
但如果契约文件里还有合法性检查的代码，每次改一行主机端的检查，这个契约的全部 Cell 就要上 GPU 重录。
3.2 把字面量和代码分成两类文件，Harness 只 import 前者，就是为了避开这一点。

**其他会让记录过期的改动**，建议和上面排在同一轮重录里：

- 取消 `any_shape`：8 个 Cell 放宽 manifest 的 `shapes`，它们的源码 hash 会变。
- 基准工具改成每种调用形式都计时：只改公共驱动 `_bench.py` 不影响 hash；如果要改 Harness 文件（计时协议写在那里），这个 Harness 的记录会过期。

发布门槛在这一轮之后打开，按架构逐个开：三个架构的 GPU 排期不同，一个架构重录完就打开它的门槛。否则中间的每个 PR 都过不了。

**库也要有记录。** 门槛覆盖库之后，每个库在每个架构上、它 `TAKES` 声明的每种调用形式，都要有一组由 Harness 产生的正确性记录。
这一组记录不依赖 Cell 的源码，库版本变了才过期。

**调优记录会作废一次。** 磁盘上的调优记录带着[选择代码的文件指纹][fingerprint]，文件一搬就全部失效，重新计时即可。它是缓存，不是证据。

### 4.2 工具

现在的工具按文件名认算子目录里的东西：

- [`layout_errors`][layout-errors]：算子目录下只允许 `README.md` 和 [`dispatch*.py`][dispatch-re]，非 Cell 目录只允许 `_harness` 和 `defaults`。
  要改成允许 `contracts`、`libraries`，不再允许 `dispatch*.py` 和 `defaults`。
- [`package_files`][package-files]：算子目录不是 Python 包，打包是按文件列的，新目录要列进去。
- [`dispatch_import_errors`][dispatch-imports]：现在检查“dispatch 不 import 前端”。改成两条：`kernels/` 不 import `dispatch/` 和前端；`dispatch/` 不 import 前端。
  “依赖只从 Ops 指向 Kernels”由此变成机器检查。
- [`harness_constants`][harness-constants]：五个词汇常量改从 `contracts/<contract>.py` 读。它的调用方有四处：生产入口、`check`、`evidence`、`new`。
- 文档和 skill 里写到这些文件名或“Harness 里的常量”的：`kernels/README.md`、两个算子的 README、`docs/architecture.md`、
  `docs/operators/gemm.md`、`pytorch/ops/gemm/README.md`，以及 `agent/skills/` 下的 `kernel-develop` 和 `primus-turbo-develop`。

## 5. 迁移顺序

在详细设计第 7 节的基础上，把失败边界和请求元数据提到最前，并把建 `dispatch/` 按算子拆开。这里补上每一步是不是纯搬移、会不会让记录过期。纯搬移和行为改动不放在同一个 PR 里。

| 步骤 | 内容 | 纯搬移 | 记录 |
|---|---|:-:|---|
| 1 | 失败边界（3.6）：命中后不重选；调优时契约错误单独报告 | 否 | 不变 |
| 2 | 请求元数据（3.1）：一个签名族一个 PR，带调试开关；先测开销 | 否 | 不变 |
| 3 | 建 `kernels/<op>/libraries/`：14 个后端类和 `dispatch_aiter.py` 搬出来，`libraries` 数据和 `TAKES` 跟过去 | 是 | 不变 |
| 4 | 准入统一：四条路径都走 Kernels 的准入接口；取消 `any_shape`，一个 Cell 一个 PR | 否 | 最多 8 个 Cell 重录 |
| 5 | 建 `contracts/`：先搬合法性和表示的代码（不动 Harness）；再搬五个词汇常量 | 是 | 搬代码不变；搬常量时全部重录 |
| 6a | 建 `dispatch/`，先迁 dense GEMM：公共调度、调优记录、`api.py`、默认表（改为 `policies/`）搬过去，切换调用方，删掉 `kernels/gemm/dispatch*.py` | 是 | 不变；调优记录作废一次 |
| 6b | grouped GEMM 同样迁到 `dispatch/`，删掉 `kernels/grouped_gemm/dispatch*.py` | 是 | 不变 |
| 7 | 发布策略的新格式（3.5）、发布门槛（含库的记录）、有界调优 | 否 | 库补记录 |
| 8 | 框架绑定（3.4），和 JAX 迁移一起 | 否 | 不变 |

先做第 1 步：它独立、改动小，又关乎正确性（重复累加），验收只要一个先写入再抛错的测试入口。第 2 步其次：它让缓存键和准入结论同源，
后面的步骤都依赖它。第 4 步和第 5 步后半是让记录过期的两步，排在同一轮里。第 3 步不依赖目录的大搬移，可以和第 2 步并行。
第 6 步按算子拆成两个 PR，先 dense 后 grouped，缩短和其他改 `dispatch*.py` 的 PR 冲突的窗口；每个 PR 都挑这些文件没有别的 PR 在改的时候。
Torch Cell 的合入和设为默认（详细设计第 7 节）各自单独成 PR，不混进上面的搬移。

## 6. 需要确认的点

对照源码之后，下面几处要么详细设计没有写到，要么有不止一种做法。2026-12-28 按“结论”一列定下。

| 编号 | 问题 | 选项 | 倾向 | 结论 |
|---|---|---|---|---|
| Q1 | 词汇常量什么时候移出 Harness 文件（4.1） | a：等到下一次本来就要全量重录时一起搬。b：现在单独搬，重录 27 组。c：不搬，规定生产代码只读 Harness 文件开头的这五个常量 | a | a。随取消 `any_shape` 的那一轮一起搬，三个架构的 27 组一起重录，门槛按架构打开 |
| Q2 | 契约的字面量和合法性代码，放在同一个文件里还是分开（3.2） | a：分开，Harness 的 hash 只覆盖字面量文件。b：放一起，改合法性检查就重录这个契约的全部 Cell | a | a |
| Q3 | `dispatch/` 是否从第一天起就不 import torch（3.4） | a：先整体搬到 `dispatch/`，保留对 torch 的依赖；框架绑定和 JAX 迁移一起做。b：搬的同时就把绑定抽出来 | a。现在只有一个使用者，抽象的形状等第二个使用者来定 | a |
| Q4 | 库在策略、报告和调优记录里叫什么 | a：`library/<name>`。b：沿用 `legacy/<backend>` | a。库是长期的候选，不是遗留物 | a |
| Q5 | `kernels/quantization/dispatch.py`（1016 行，没有 Cell，里面有按架构的分支）去哪 | a：同样搬到 `dispatch/quantization/`。b：这一轮不动 | 先定下来属于 Ops，搬动排在两个 GEMM 之后 | 归 Ops，排在两个 GEMM 之后。量化器按 `operand_format` 选，`QuantizedTensor` 显式带上格式，不再靠只在 gfx1250 上有意义的 shuffle 标志 |
| Q6 | 调优时把 `group_lens` 换成均匀分布，这和“均衡、热点、含空专家分别测量”是什么关系 | a：在线调优继续只用均匀分布，分布的影响只在发布证据里体现。b：调优也按几种分布计时 | a。b 要先有数据说明值得多花启动时间 | a |
| Q7 | 内部包叫 `primus_turbo/ops/`，公开算子在 `primus_turbo/pytorch/ops/`，测试和基准也各有一个 `ops/` 目录 | a：就叫 `ops`。b：换一个不重名的名字 | 无强烈倾向。提出来是因为文档里的 “Ops” 会同时指这两个包 | b：内部包叫 `primus_turbo/dispatch/`，统一选择在 `dispatch/_select.py` |

[base]: https://github.com/AMD-AGI/Primus-Turbo/tree/637e30759643efc88c1d119e95e46ada71475d57
[supported]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L264-L274
[taken-above]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L278-L300
[cells]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L379-L419
[cache]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L778-L809
[fingerprint]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch_cells.py#L850-L855
[bf16-key]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_bf16.py#L251-L256
[fp8-calls]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/gemm/dispatch_fp8.py#L114-L196
[tuning-inputs]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L445-L453
[profile]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L402-L420
[race]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_dispatch.py#L683-L731
[harness-hash]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_records.py#L161-L175
[layout-errors]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_cell.py#L828-L881
[dispatch-re]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_cell.py#L37-L40
[package-files]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_cell.py#L656-L680
[dispatch-imports]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_cell.py#L1258-L1276
[harness-constants]: https://github.com/AMD-AGI/Primus-Turbo/blob/637e30759643efc88c1d119e95e46ada71475d57/primus_turbo/kernels/_cell.py#L1279-L1327
[pr927]: https://github.com/AMD-AGI/Primus-Turbo/pull/927
