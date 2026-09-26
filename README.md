# 简易神经网络实现 —— 点云 → 复平面概率场 → 门控 · 梯度通路

把一套几何算法（点云 → 锥面展开 → 复平面格点概率场 → 焦点提取 → 方向闭环）
**改写成神经网络可以吸收的形式**：每个环节都对应一个明确的网络组件，
权重、门控、归一化、梯度通路都已落地并有实测断言。

当前状态：**能搭**。但它是一个**几何似然场 + 线性/非线性门控**，
还不是 attention —— 差距清单见下文「尚缺」一节（如实记录，不粉饰）。

---

## 一、神经元构成（三个自由度）

| 名字 | 角色 | 实现 | 实测 |
|---|---|---|---|
| `d2` | **规则权重**（逆温度 β） | 隐式规则 `d2 → θ2`：实数支 / 复数支 / 延拓 / 网格播种 四级级联 | 实数 `d2` 任意实数有解；锚点 `44.7135272767° → θ2 = 17.975500°`，`1/sin θ2 = 3.240333` |
| `a` | **线性 / 非线性开关**（gate） | `Regime()` + `ComputeProbabilitiesLocal(mode:2)`，按 `c/a` 判决走哪一支 | `a` 从 2.0 → 0.6：`c/a` 从 0.422 → 1.407，核从 L2 切到 L1；分界点 `a = c` |
| `c/a ≤ 1` → **椭球支（线性）** | 高斯核 | `exp(−Δ²/2σ²)` | 与 `prob1/prob2` 同族 |
| `c/a > 1` → **双曲支（非线性）** | 拉普拉斯核 | `exp(−\|Δ\|/2a)` | 与原 `probTotal` 同族 |

接口已留：以后把 `aWeight` 交给优化器，**让系统自己决定线性还是非线性**。

## 二、已具备的网络组件（全部有实测）

| 组件 | 对应网络结构 | 实测 |
|---|---|---|
| 焦点几何 `F± = C + h·v3 ± r·ê2` | 位置编码的参考轴 | `ê2·v3 = 0`（严格垂直）、`\|F1−C\| = rp`、`\|F1−F2\| = 2r` |
| `FitDispersionRobust` | 线性探针 + 归一化层（中心化=去均值，缩放=weight norm） | `Bvec = (−6.142, 0.111, 0.079)`，`condEst = 65~78` |
| `Xl1Local` 累积多方向 | batch 维（沿"方向"堆样本，≥4 才可解） | 记忆派生 8 个方向 → 残差向量成立 |
| 概率归一化 | softmax 配分函数（A 对点 / B 对格） | A 对点 `Σ = 1`；B 对格 `Σ = 1 ± 1.11e-16` |
| `KabschAlign(dirs[i], dirs[i+1])` | 逐位置变换（per-token） | **199/199 有限单位四元数** |
| `KabschToNewTau` 每位置一个 τ | 逐位置门控参数 | τ 有限且随位置变化 199/199 |
| `MemoryAxes` 自派生方向 | 自监督数据增强 | 无需外部标签即可凑够拟合所需方向数 |
| RoPE 式配对旋转 | 位置编码（旋转矩阵 ≡ 复乘） | 逐对 `max\|arg(after/before) − θ_j\| = 1.2e-13`；模长漂移 4.4e-16 |

## 三、尚缺（决定它是不是"神经网络"）

| # | 缺口 | 实测证据 | 后果 |
|---|---|---|---|
| G1 | **没有 query / 候选集** | `d1+d2−2a` 只依赖点自身 | 无法条件化，"竞争"没有对象 |
| G2 | **logit 几乎是平的** | `T=1` 时有效 N = **190.10 / 200**；扫 `(d2,a)` 20 组全落 **177.55 ~ 198.87** | 归一化拧不出结构 |
| G3 | **`argmin` 非光滑** | `FastLattice.NearestLatticePoint` 边界跳变 | 反向传播断 |
| G4 | **参数全是数据估** | `rp ← Welzl`、`d2 ← 点数公式`、`τ ← n 的公式` | 没有一个在损失函数控制下 |
| G5 | **`Xl1LocalStage2` 退化** | 阶段二 `Q` 只有 1 个方向 → "数据点不足" → 返回 0 | 残差修正那一步还没通 |

**达到"能学"的最短路径**：`argmin → softmin`（已有现成实现）→ logit 改成成对量 → 给一个目标函数。

## 四、测试

```
cd _tmp_verify
dotnet build
dotnet run -- ../Assets/Resources/pyjson.json            # main      64/64
dotnet run -- ../Assets/Resources/pyjson.json d2fix      # d2 fix     6/6
dotnet run -- ../Assets/Resources/pyjson.json d2any      # d2 全域    5/5
dotnet run -- ../Assets/Resources/pyjson.json d2complex  # 复数 d2    8/8
dotnet run -- ../Assets/Resources/pyjson.json axis       # 轴效应     5/5
dotnet run -- ../Assets/Resources/pyjson.json focus      # 焦点/梯度 21/21
合计 109 / 109
```

`_tmp_verify/` 在**工程根**（不在 `Assets/` 下），Unity 不编译它；
它**不入库**（见根 `.gitignore`），是本机校验用的临时 dotnet 工程，
需要 `Assets/Plugins/MathNet.Numerics.dll` 与 `Assets/Resources/pyjson.json` 才能跑。

---

## 仓库结构

仓库根 = **Unity 工程根**。入库范围只有 `Assets/Scripts/` 与根 `README.md`
（见 `.gitignore`）：

```
Assets/
  Scripts/                     ★ 入库：本目录下的手写内容（代码 / 文档 / 数据）
                                   （`*.meta` 副本元数据与 `*.txt` 运行记录除外）
    C#/                          Unity 主实现
      MemoryInput.cs               输入处理层：3D 直通 / ≥4D 拆解 / 记忆 JSON / 归一化概率 / RoPE 配对旋转
      legacy/sjyzc.cs              核心库：Carlson 椭圆积分、格点概率、ExactConvert、
                                   ComplexAngleSolver（d2 隐式规则）、xl1 三件套、焦点几何
      legacy/sjy112.cs             sjy122：输入流程骨架（Start 里接 MemoryInput）
      sjypw.cs                     抛物线弧五通道（ABCDE）
      组件/rpV3.cs                 最小宽度柱面求解器（rp / v3 / C）
      log/                         改进记录
        优化方向_printout.md          函数 ↔ 神经网络对应（§2.1~§2.5k，含缺漏清单）
        ai_call_log.md               AI 调用与提示词日志
      pwx.cs / v2sjy.cs / ...      其他算法模块
    python/                      研究与验证（可独立运行，无 Unity 依赖）
      nn_dn_sx.py                  把 dn / sx 改写为可学习模块（so_3 轴 + 软极大/软分位）
      nsjy_algorithms.py           核心算法库的 Python 移植
      experiments/                 当前有效的验证脚本 + `records/` 记录
      archive/                     历史一次性实验脚本（归档）
  Plugins/                     第三方程序集（本机保留，不入库）
    MathNet.Numerics.dll         数值线性代数（MIT）
    Newtonsoft.Json.dll          JSON 解析（MIT）
  Resources/
    points.json                  实验点云数据（本机保留，不入库）
    pyjson.json                  输入层校验用点云（200 点）
_tmp_verify/                   独立 dotnet 校验工程（109 项断言，不参与 Unity 编译，不入库）
Packages/manifest.json         Unity 包依赖清单（本机保留，不入库）
ProjectSettings/               Unity 工程设置（本机保留，不入库）
```

> **入库范围**（由根 `.gitignore` 决定）：`Assets/Scripts/**` 下的**手写内容** ——
> 代码 `.py`/`.cs`、文档 `.md`、数据 `records/*.json` / `*.npz`。
>
> 不入库：探针脚本的运行记录 `*.txt`（控制台输出，可由 `.py` 重跑得到）、
> Unity 为每个文件生成的同名**副本**元数据 `*.meta`、
> `Library/`（1.6 GB）、`Temp/`、`obj/`、`Logs/`、`.vs/`、
> `Assets/Plugins/`、`Assets/Resources/`、`ProjectSettings/`、`Packages/`、
> `_tmp_verify/`、`__pycache__/`、`*.pyc`。
> 因此 **clone 后需自备两个 DLL 与点云 JSON** 才能编译、复跑上面 109 项断言；
> `.meta` 缺失不影响，Unity 打开工程时会自行重建。

## 运行

- **C# 侧**：用 Unity 打开本工程（2022.3.62f3c1）。数值依赖来自 `Assets/Plugins/`，
  点云来自 `Assets/Resources/`（两者按 .gitignore 不入库，需本地具备）。
- **Python 侧**：`cd Assets/Scripts/python` 后直接运行 `experiments/` 下的脚本。
- **校验侧**：见上文「测试」，需要 `dotnet restore` 拉取 Newtonsoft。

## 核心结论（如实记录）

| 结论 | 说明 |
|---|---|
| `d2` 是自由权重，但有隐式规则 | `d2 → θ2` 由方程 `4·acot²θ + 4π²sin²α·cot²θ = cos²α` 定；实数 `d2` 全域有解（39002 点实测），`d2 ≡ 0 (mod 180°)` 除外 |
| `d2` 有结构性跳变 | 实数支在 `9.838°` 处终止（saddle-node），复数支从 `0.4548°` 起步 ⇒ 相邻 `0.02°` 采样跳 **87.27°**。老链取值区间 `(21.42°, 45°)` 不触发 |
| 复数 `d2` 可行域有界 | `\|Im d2\| = 0.5` 时任意 `Re d2` 都有解；截断在 `Im ≈ 1.1~1.2°`（`Re=20°` 时）；纯虚只有 `\|Im\| ≈ 0.5` 有解 |
| 两套概率机制不同 | `prob1/prob2` = 逐通道独立门控（不归一化、不竞争）；`probTotal` = 逐点 score（不是 softmax 分子） |
| 归一化漏洞已补 | 尺度从设计常数 `2a` 换成数据估 `σ_Δ = RMS(Δ)`；A 对点 Σ=1、B 对格 Σ=1 |
| 焦点几何曾错 | 旧版把两焦点放在**轴上**、`2c` 偏小 17%；修正为 `F± = C + h·v3 ± r·ê2` |
| `FitDispersion` 用正规方程会爆 | 近锥面点云上 `A=200`、`\|Bvec\|=2.8e9`；中心化+缩放后 `condEst = 65~78` |
| 色散 + 四元数梯度可算 | `Bvec` 非零且换轴会变（夹角 179.14°）；199/199 单位四元数 |
| 达不到 attention 那种"简单作用" | 缺的不是归一化（已验证 Σ=1），是**被归一化的那个"宾语"**（可学的 `QKᵀ`） |
| ABCD 不是四个独立物理量 | 是外部势梯度在复平面低阶展开的四个复系数通道 `∂U/∂z = Az + Bz̄ + Cz² + Dz̄² + …` |

## 记录索引

| 内容 | 位置 |
|---|---|
| 函数 ↔ 神经网络对应（10 节，§2.1 ~ §2.5k） | [`Assets/Scripts/C#/log/优化方向_printout.md`](Assets/Scripts/C%23/log/优化方向_printout.md) |
| 改进记录 + 提示词原文（38 条） | [`Assets/Scripts/C#/log/ai_call_log.md`](Assets/Scripts/C%23/log/ai_call_log.md) |
| 早期技术分析（阶段结论 / 改进清单 / §8 函数表） | [`Assets/Scripts/C#/log/nsjy_pipeline_analysis.md`](Assets/Scripts/C%23/log/nsjy_pipeline_analysis.md) |
| 可复跑证据（本地校验工程，不入库） | `_tmp_verify/`：109 项断言，见上文「测试」 |
