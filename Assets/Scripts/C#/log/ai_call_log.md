# AI 调用与提示词日志（DeepSeek）

> 项目：`C:\Users\23128\My project (2)\Assets\Scripts`
> 日期：2026-08-29 ~ 2026-09-01
> 记录方式：本项目所有 AI 辅助开发均通过与 **DeepSeek** 的对话式调用完成
> （DeepSeek Harness / DSH，模型 `deepseek-v4-flash`）。一次对话轮次 = 一次调用。
> 本文件记录每次调用的**提示词（精简）**、**输入/输出要点**与**落地改进**，
> 与 `nsjy_pipeline_analysis.md`（技术分析、改进清单）互为补充、可交叉索引。

---

## 0. 调用约定

| 术语 | 含义 |
|---|---|
| 提示词 | 用户在对话中提出的请求（原文精简，完整原文见会话记录） |
| 输入 | AI 读取的代码 / 日志 / 验证脚本（本轮上下文） |
| 输出 | AI 的结论与修改（**已精简**为要点，全部可由脚本复现） |
| 落地改进 | 该轮实际写入代码 / 仓库的变更，编号对应 `nsjy_pipeline_analysis.md` 第 3 节改进清单 |

---

## 1. 调用记录总表（精简对话）

| # | 日期 | 提示词（精简） | 输入要点 | 输出要点（精简） | 落地改进 |
|---|---|---|---|---|---|
| 1 | 08-29 | 分析 `FitFociByProbability` 收敛后每点概率偏差 0.1~0.2 | `nsjy.cs` 的 `BatchProbability` / `FitFociByProbability` | ① 运算符优先级 bug：`-abs(delta)/2*a` 应为 `-(abs(delta))/(2*a)`，指数被放大 a²；② 根本失配：`probTotal`（变换域格距离）与 `probFoci`（3D 焦点距离）系统性偏差 | 改进 1（括号修复） |
| 2 | 08-29 | 设计闭环：`(t1,t2) → 格概率 → 焦点 → 方向 ∥ PCA` | `n2sjy.cs` 闭环雏形 | LM + 数值雅可比在最近格点距离（分段常数）处梯度≈0 → 卡平台 | 建立闭环框架 |
| 3 | 08-29 | 收敛失败机理分析 | 各数据集收敛轨迹 | `NormalizeTau` 模跳变（τ→−1/τ 旋转格）造成假恶化；退化格逃逸（Im τ→0） | 改进 6（不调 NormalizeTau、重试起点、best-of-N） |
| 4 | 08-29 | 全流程 Python 移植以便快速实验 | `nsjy.cs` 全部算法 | 移植出 `nsjy_algorithms.py`（867 行），移植中发现 4 处 C# bug | 改进 2/3/4/5（LLL、angleDeg2、pca pc1、solve4） |
| 5 | 08-29 | 系列假设证伪（P2/P3/E1–E3/档2/两角相等/互监督） | `verify_*.py` / `test_*.py` 脚本 | 各假设均证伪：无普适 (t1,t2)、自洽≠方向对齐、偏差非正比、概率环无吸引子、互监督发散 | 方向收敛判据改为"方向稳定度"（改进 7） |
| 6 | 08-29 | 修正循环：起点与选择策略 | 34 集结果 | 重试起点 (0,1.2793)→(0,1)；best-of-N 事后选择；档1 14→20 集 | 改进 6 收尾 |
| 7 | 08-30 | 趋势机理：`|Δ| = |angle(d,v) − angle(d,d0)|` 为何总是下降 | 6 集轨迹数据 | 几何等价 `|2θ−θ0|`（V 形漏斗）；等角集=大圆；解析驻点 `d\* = normalize(v+d0)` 处 `|Δ|=0.00°`（6/6）；corr 0.94~0.99 | 理论突破，写入分析日志阶段 G |
| 8 | 08-30 | 无梯度快速达成两角条件 | `data_driven_axis.py` | Nelder-Mead / Powell 直接优化 `|Δ|`：117~330 次求值达 `|Δ|≤10`，多数 0.0°；PCA 仍在目标函数内（第二参考） | 改进 8（nsjy4 思路） |
| 9 | 08-30 | 探索→最佳点→微调（EBF） | `ebf_algorithm.py` | 探索用 `extract_foci` 替代重拟合（成本 −100×），6/6 达标 `|Δ|=0.00`，约 64~94s/集 | 改进 9（nsjy5 思路） |
| 10 | 08-30 | 神经网络整合构想 | 前述全部结论 | DEQ 合并漂移+优化为可微自迭代网络；四步路线（soft-min → 偏差教师训练 → 收敛门 → PCA 退化为标签） | 构想入日志阶段 J（未实现） |
| 11 | 08-30 | 完全脱离 PCA 的可行性验证 | `verify_pca_free.py`、`verify_angle_v_target.py` 等 | 初判 **`angle(d,v) ≤ 10°` 不可达**（min 31.7°，0/7）——**阶段 K 已修正此结论**：系 NM 单起点被困假象，网格穷举证明可达（3/4 集 ≤10°）；全旋转设计自指、无信息量（此点仍成立） | 结论修正见轮次 14 / 日志阶段 K |
| 12 | 08-31 | 已装 GitHub Desktop，把代码整洁简化后上传仓库 | 仓库现状（120+ 文件混杂） | 归档 36 个实验脚本→`python/experiments/`、旧 C#→`C#/legacy/`、补 README、清理 `__pycache__`/日志/PAT 助手；提交 `b33bef4`，121 文件上传 `qlbsr/Try-it-simply` | 仓库整理（改进 10） |
| 13 | 08-31 | 审查：AI 调用、提示词、输入输出是否明确写入 log | 审查 `log/` | 发现只有技术改进清单、无调用记录 → 创建本文件（`ai_call_log.md`），提示词/输入输出/改进三栏对齐 | **本文件** |
| 14 | 08-31 | 再分析：|Δ|→0 是优化器(LM/NM)的作用还是椭圆曲线结构的作用 | 新增 `experiments/analyze_optimizer_vs_structure.py`（Part A–D） | ①漏斗形态=纯几何（随机方向同样成立）；②\|Δ\|=0 解点**存在性**=结构可达域（网格穷举 min\|Δ\|=0.01~0.06°）；③找到解需全局搜索+NM 抛光（单起点 NM 困于 51~110°，随机+抛光 0.0°）；④**修正旧结论**：angle(d,v)≤10° 可达（网格 4.74~9.35°，3/4 集）；⑤LM 失败=离散目标函数（分段常数） | 日志阶段 K；README/结论表/剩余问题同步修正 |
| 15 | 08-31 | **用户改进 n2sjy2.cs**：真实数据 pyjson + `vj=v̂+d̂` + 注释掉内层 FitFoci 重拟合 + NM 直接压 \|Δ\|（stopF=10），称"20s 内达成" | 用户改后的 `C#/n2sjy2.cs` → 忠实移植 `experiments/test_n2sjy2_improved.py`（fast_probs 向量化等价） | **验证通过**：真实数据 200 点，4 次外环迭代达成 \|Δ\|/2=0.75≤5；NM 总求值仅 1140 次 → C# 估算 9~15s（Python 移植 184s 系解释执行，求值次数才是成本度量） | 用户改动 + 测试脚本 + 本记录（待提交） |
| 16 | 08-31 | 用户澄清：角平分线依旧是指示，但**得到的值已与角平分线无关**（判据仅 \|∠(d,v)−∠(d,F1−F2)\|≤10） | 新增 `experiments/test_no_bisector.py`：变体 B（去 vj 预精化）/ 变体 C（纯 NM 固定参考） | ①**判据与角平分线无关证实**：变体 B 无 vj 同样 4 迭代达成（\|Δ\|=1.50° vs 0.75°）；②**真正必要的是动态参考**：变体 C 固定参考单起点 NM 困（\|Δ\|=58.5°），每轮旋转更新 newv/newF 才让 NM 总能命中零点；③vj 只是引导链一环，非判据非必要条件 | 测试脚本 + 本记录（待提交） |
| 17 | 08-31 | 用户优化 `SoftMinDistance`：γ 自适应（与点云到格点距离尺度匹配，避免过大梯度消失/过小数值不稳定）；扩展测试 1000+ 点 | 扩展测试 `test_more_points.py`（中途终止：1000 点不收敛系旋转参考追踪问题，非点数）→ 软最小距离 `verify_softmin_gamma.py` | **γ 自适应实现**：γ=γfrac·scale，scale=最近格点间隙（≈格点间距，minDist≈0 时兜底），clamp 到 [1e-6·scale, scale]；单点偏差仅 3e-6，γ→∞ 退化、γ→0 收敛硬 min；软最小在 (t1,t2) 平面连续（硬 min 21 点 20 次跳变）；`ComputeProbabilitiesFromTaus` 加 `useSoftMin` 开关（默认 false 向后兼容） | `C#/n2sjy2.cs`、`C#/nsjy.cs` 两处同步；验证脚本（待提交） |
| 18 | 08-31 | 用户新终止条件 `\|(angleDeg2+angleDeg1)/2−min\|≤8`（两焦点方向等角，无 PCA），并发现**达成时 s0[0]≈s5[0]** | `verify_s0_s5_relation.py` 完整迭代（pyjson/ellip/ball）| ①**规律成立**：pyjson 达成 \|s0−s5\|=1.56、ball0 0.87、ellip0 6.60、ellip1 未达成（NM 停滞）；②**几何链**：∠(d,v1)≈∠(d,v3)（无PCA）⟹ s0[0]≈s5[0] ⟹ ∠(p0,v)≈∠(p0,d)（三角形反演：v 的 s0=68.8→∠(p0,v)=78.7°）；③**可操作形态**：从 s5[0] 概率值可直接读出"当前方向 p0 视角 = PCA p0 视角"，无需 PCA | 验证脚本 + 本记录（待提交） |
| 19 | 09-01 | 用户替换 `legacy/sjy.cs` 里的 `rbf`（球面 RBF 刚度场）并运行 | 替换后的 `legacy/sjy.cs`（叶透镜链）+ 编译运行 | ①新链 `ComputeLeafLens`→`th4`→`LocalQuadHessian`→`StiffnessProjectionFromH` 可编译可运行；②`rbf_RBF` τ=+0.406314+0.039100i、\|ratio\|=0.782180、j=8.511e7、8735ms；`rbf` τ=+0.433940+0.156416i、\|ratio\|=0.374265、j=−1.253e7、5059ms；③AB 由常 Hessian 线性投影给出，不需要 RBF 再算刚度矩阵 | `C#/legacy/sjy.cs`（改进 11） |
| 20 | 09-01 | 问：A,B,C,D 是不是四个独立物理实体？能否满足"势梯度低阶展开"的语义？ | `v2sjy.cs` 新 ABCD 块 | **不是独立实体**，是 `∂U/∂z = Az + Bz̄ + Cz² + Dz̄² + …` 的四个复系数通道；常 Hessian 只落进 A、B：`α=(H_uu+H_vv)/4`、`β=(H_uu−H_vv+2iH_uv)/4`、`\|α\|²−\|β\|²=det(H)/4` ⇒ `SelfTestChannels` 实测 \|C\|=8.96e-17、\|D\|=2.55e-17 | `C#/v2sjy.cs`（改进 12，见 §8.4） |
| 21 | 09-01 | 把 ABCD 通道语义表 + `Δ=(B²−4AC)/(D²−4BC)` 过程函数写入 `v2sjy` | `v2sjy.cs` | 新增 `Channels`/`FitChannels`/`Lstsq4`(MGS-QR)/`Delta`/`DeltaIsRational`(连分数精确终止)/`RatioFromDelta`/`TauFromDelta`/`Classify`/`LeaveOneOutSpread`/`SelfTestChannels`；留一法漂移全在 1e-16（尺度 8.958e-1）；`sqrt(2)`→False、`2/3`→True | `C#/v2sjy.cs`（改进 12 收尾） |
| 22 | 09-01 | 问："旧(抛物面) / 新(叶面两叶)"这个位置是什么？抛物线不用采集了吗？→ 是 `MapDoubleConeToLeaf` 得到 uvs 吗？然后两个叶？ | `sjysjy.cs MapDoubleConeToLeaf`、`legacy/sjy.cs` | ①`NappePair` 给出两叶 `A=qs·vs3`、`B=qs2·vs3`，`d=‖B−A‖=2r√(1−(x̂·n)²)`（验证 1.3e-15）；②抛物线内部**解析冗余**：100 点全满足 `u=zLength−(zLength/z2²)v²`（残差 1.8e-16），故不必再采样；③**旧 `d` 不是几何距离而是索引配对**（`e2_1·e2_2=−1.000000`，且随 numPoints 变：100/200/400→0.506242/0.503698/0.502436） | 验证脚本 `verify_parabola_vs_sheets.py`、`verify_leaf_two_sheets.py` |
| 23 | 09-01 | 数值库全部回退 `Numerics.NET` → `MathNet.Numerics` | 所有 `.cs` | `Numerics.NET` 的 `Matrix<T>`/`Vector<T>` 抛 `LicenseException: Invalid trial key`；回退 44+19+8+13+7+1 处 API（`Matrix.Zeros`→`Build.Dense`、`GetInverse`→`Inverse`、`GetSingularValueDecomposition`→`Svd`、`GetSlice`→`SubVector`、`Vector.Length`→`Count`）；`Complex<T>.I` 无 `ImaginaryOne` 须改回 `Complex.ImaginaryOne`；`sjysjy.cs` 新增自有 `Elliptic` 类替代 `Special.EllipticE` | 全部 `.cs`（改进 13） |
| 24 | 09-01 | 整理目录、清理 `.git`；把 `.git` 上移到工程根；代码收窄为纯 py/cs | 仓库现状 | ①删除嵌套仓库 `.git\.git`（2.52MB，含第三层）；②仓库根从 `Assets/Scripts` 上移到工程根 → `Assets/Plugins`、`Assets/Resources/points.json`、`ProjectSettings/` 首次可被跟踪（此前 clone 无法编译）；③新增工程根 `.gitignore`（挡住 `Library/` 1.62GB、`.vs/` 13.6MB 等）；④新增工程根 `README.md` | 仓库结构（改进 14） |
| 25 | 09-01 | 把 `dn`/`sx` 改成可学习/可微模块，让 `rp` 有效 | `legacy/sjy.cs` 的 `dn`/`sx`、`Resources/points.json` | 见 §8.2：`soft_max` 可微上界、`soft_quantile` 隐式微分、`SoftSectors` von Mises 软分配、`Axis` so(3) 参数化；实测 C# `sx` 给 `rp=51.154373` 而 PCA 轴硬 max 仅 1.463559 → **35 倍虚高** | `python/nn_dn_sx.py`（改进 15，见 §8.2） |
| 26 | 09-25 | 实现 `sjy122` 的**输入处理**：3D 直接当记忆（`nth4`→复数→`ComputeProbabilitiesFromTaus`→`ExtractExact` 角度→ABCDE/残差/李群），≥4D 拆成 3D 分量 + 复数对 + 多维度角度，并产出记忆 JSON | `sjy112.cs` 的 `sjy122` 骨架、`sjyzc.cs`(nth4/th4/MapDoubleConeToLeaf/ExtractExact/AVD/FastLattice/ModularMemory)、`rpV3.cs`、`sjypw.cs`(Fit5/BuildArc)、`sjy1.cs`(JsonVectorParser) | ①新增 `C#/MemoryInput.cs`（输入归一化 → 路由 → 3D 记忆 + 多维拆解 + 格坐标角度 + JSON）；②**修 3 处真 bug**：`sjyzc.ComputeProbabilities` 全仓无定义（Assembly-CSharp 一直编译不过）、`sjy112.cs:38` 全角逗号、`KabschAlign(points,points)` 自对齐产 NaN 四元数；③**修 τ 公式**：模参数应为 `1/n`（原写 `n`），且 `Carlsonfk.K` 对 |k|>1 给错值、AGM 在 |k′|=1 收敛到错分支 → 改用 `KReal`（实数 AGM）；④`dotnet` 独立校验工程 45/45 项通过 | `C#/MemoryInput.cs`（新）、`C#/legacy/sjy112.cs`、`C#/legacy/sjyzc.cs`、`C#/legacy/sjy1.cs`、`_tmp_verify/` |
| 27 | 09-26 | 把 RoPE 的圆环配对 ↔ 项目里的 `Pairwise` 对应记入优化表；**要求"算出来的角必须真的用上"**；随后逐项核对 `ComplexToAngle` 的 θ 权重、`d2` 逆规则、`mcc` 概率、`c/a` 开关、`onecomplex`、`xl1` 三件套 | `sjyzc.cs`(ComplexAngleSolver/ComplexToAngle/AVD/ModularMemory)、`MemoryInput.cs`、`verify_*.py` | ①**θ 权重正确**（与 mpmath 吻合 1e-41）：`θ2=2q^{1/4}Σq^{n(n+1)}`；②**RoPE 配对实现并证明角传下去了**（逐对 `max\|arg(after/before)−θ_j\|=1.2e-13`，θ∥ 4.652338071→5.102269360）；③**两套概率归一化**（A 对点 Σ=1、B 对格 Σ=1，尺度从设计常数 2a 换成数据估 σ_Δ）；④**d2 隐式规则实现**：`FindRealSolutions`（几何网格+二分+镜像支）/`FindAllSolutions`/`ConeAngleAny`/`FindSolutionsGrid`/`ProbeDomain`，删掉死代码 `jh/fjh/fsy` 的前提条件确认；⑤**修焦点几何** `F± = C + h·v3 ± r·ê2`；⑥**`a` 线性/非线性开关**（`c/a` 判决，接口 `Regime`/`mode:2`）；⑦**色散+四元数梯度可算**（`Xl1Local`/`FitDispersionRobust`，199/199 单位四元数） | `C#/legacy/sjyzc.cs`、`C#/MemoryInput.cs`、`C#/log/优化方向_printout.md`（§2.5b–§2.5j）、`_tmp_verify/`（7 个测试套件） |

---

## 2. 提示词原文（精简归档）

> 按调用约定，以下为各轮提示词的精简版；完整原文保留在会话记录中（不随仓库分发）。

1. "分析 `FitFociByProbability` 收敛后每点概率差 0.1~0.2 的原因。"
2. "设计一个 (t1,t2) 主参数的闭环，让焦点方向闭合到 PCA 轴。"
3. "分析为什么收敛失败 / 卡死。"
4. "把整套 C# 算法移植成 Python 以便快速实验验证。"
5. "用实验证伪/证实下列假设：……"（P2/P3/E1–E3/档2/两角相等/互监督）
6. "修正循环：换起点、best-of-N 事后选择，看 34 集分类效果。"
7. "`|Δ|` 为什么总是单调下降？机理是什么？"
8. "能不能不用梯度、快速达成两角条件？"
9. "探索→最佳点→微调（EBF）方案，成本优化。"
10. "能不能把漂移+优化合并成一个神经网络（DEQ）？"
11. "完全脱离 PCA 的可行性：`angle(d,v) ≤ 10°` 能否达到？"
12. "把代码整洁和简化，然后上传仓库。"
13. "审查 log：AI 调用、提示词、输入输出要明确写入；输出精简。"
14. "再分析：|Δ|→0 的结果究竟是 LM/NM（优化器）的作用，还是椭圆曲线结构的作用？"
15. "用户改进 `n2sjy2.cs`：真实数据 pyjson + `vj=v̂+d̂` + 注释掉内层 FitFoci 重拟合 + NM 直接压 |Δ|（stopF=10）。"
16. "角平分线依旧是指示，但得到的值已与角平分线无关（判据仅 |∠(d,v)−∠(d,F1−F2)|≤10）。"
17. "优化 `SoftMinDistance`：γ 自适应（与点云到格点距离尺度匹配）。"
18. "新终止条件 `|(angleDeg2+angleDeg1)/2−min|≤8`（两焦点方向等角，无 PCA），并发现达成时 s0[0]≈s5[0]。"
19. "把 `legacy/sjy.cs` 里的 `rbf` 替换掉，然后运行给我看结果。"
20. "在这套公式里，A,B,C,D 不是四个独立的物理实体或可单独调节的参数，而是外部势梯度在复平面上低阶展开后的四个复系数通道：`∂U/∂z = Az + Bz̄ + Cz² + Dz̄² + 高阶项` —— 确认其真的能满足，把那部分的数学公式列出给我看。"
21. "把这个过程函数写入 `v2sjy`。"（附 A/B/C/D 通道语义表 + `Δ=(B²−4AC)/(D²−4BC)`）
22. "旧(Vss1 抛物线) / 新(叶面两叶) 这个位置是啥，抛物线不用采集了吗？" → "是 `MapDoubleConeToLeaf` 得到 uvs 吗？然后两个叶？"
23. "数值库全部回退到 `MathNet.Numerics`。"
24. "整理目录结构；看 `.git` 这里也整理一下，不知道为什么感觉嵌套了导致上传有问题。"
25. "先整理目录和 py 文件；生成新的 py 文件，作用就是替换 sx dn 在神经网络的意义。"
26. "最后整理确认没有废物文件；更新 log 和 md，把 DeepSeek 改进以及函数对应的神经网络部分的信息补充干净；git 只上传代码结构（py 和 c# 逻辑），不要把 Unity 的那些元素算进去。"
27. "sjy122 里我写了这么一个流程：对于输入的向量，如果是三维的则直接用 `sjyzc.nth4` 转为复数，然后在 `ComputeProbabilitiesFromTaus` 中计算概率，`ExtractExact` 计算角度；如果是三维以上，那么需要把每个维度上的数分别转化为 `Complex`……四维变成八维复数之后，再得到角度为了后续提供数据。对于 point 记忆处理在 sjy112 中很明确，就是计算 ABCDE 以及残差向量等进行输出，以及李群函数在 sjyzc 中有一个提供四元数和 f1 f2 向量、记忆矩阵。先实现理解前边那个对于输入的处理：对于三维可以直接当记忆处理，对于多维则拆解为三维分量以及多维度角度等等进行处理。"（追问确认：①复数虚部"始终为 i"，角度才有意义；②角度用**格坐标角度**，环面角不是给 d2 用的；③"先拆复数再分别求三维对应"指 `th4` 是 `nth4` 的逆）
28. "RoPE 的做法是：把 d 维向量分成 d/2 个二维子空间；每一对 (x_{2j}, x_{2j+1}) 看成一个复数；用位置 m 对应的角度 θ_j = m·ω_j 去旋转……这和你文件里的 Pairwise 非常像。发现对应记录到优化表，虽然他说的很对，但是问题是我在计算角度那里，我必须要确保我计算的角度真的能用上。"
29. "把对应记录到优化表中。"
30. "现在确定一件事，ComplexToAngle 里的逆 d2 权重规则是否准确……这里怎么把复数解转成正常的角度，这很关键，如果没有 d2 结构规则约束，复数是没法转成合理角度的。"
31. "可以不用中文注释的，直接实现就行，只需代码部分并且测试，理解部分我可以问其他 ai，d2 ≲ 9° 有实数解的可以不取复数解。"
32. "d2 是权重，权重，d2 有严格的要求……大于 90 应该理论也有解，只是无意义而已。"
33. "包括 d2 是复数应该也可以算的，然后下结论确定 d2 权重完全没有限制，并且有隐式规则，且隐式规则成立，找神经网络对应，并且更新记录。"
34. "解决下一个问题，那就是 xl1 这里，`ComputeProbabilities((F1-F2), d2, C)`；除了 C 不变外，轴向就用从拟合里得到的数据唯一的 (F1-F2) 当主轴方向……得到残差……这个位置很关键提供了色散（残差向量梯度）和四元数梯度也就是这个位置 `KabschToNewTau` AVD，因为要计算 t，所以几乎每个数据对应一个四元数……（前一个向量对于下一个向量 = 四元数）所以需要 `List<Vector3> modelDirs, List<Vector3> targetDirs`。"
35. "修焦点几何（F± = C + h·v3 ± r·ê2）……这个有啥修的就变个 v3 而已，需要注意记忆填充位置，就是计算出来的当前三维记忆里没有 f1-f2 的信息，那么就先把 f1-f2 的轴向量独立出来，先不反复更改三维记忆，先算局部，看看四元数梯度和色散梯度（残差向量梯度）是否能算出来。"
36. "`vt` 是监督信号，就是原本 v3 对应的概率序列啊 `ComputeProbabilities`。"
37. "`FitDispersion` 找对于看看优化表中记录了没有，4 个方向你可以直接从三维记忆里任取嘛反正是求对应关系，既然理解，那么先找对应神经网络的组件：d2 不用说规则权重，然后是 a，a 这个是决定这一层网络是非线性还是线性的，就是究竟是椭球概率还是双曲概率，把这接口留着，以后让系统自己决定线性还是非线性。"
38. "不用最后整合一下，给结论确定可否实现一个简易的神经网络，整合一下，我接下来要上传 git，把改进记录，deepseek 提供的记录。"

---

## 3. 输入/输出示例（1 轮完整还原）

以 #7（趋势机理）为例：

- **输入**：`data_driven_axis.py` 生成的 6 数据集轨迹 `(angle(d,v), angle(d,d0))` 随时间步变化。
- **输出（精简）**：
  1. `|Δ| = |angle(d,v) − angle(d,d0)|` 恒等于 `|2θ − θ0|`（θ 为 d 与等分面的夹角）——**V 形漏斗**；
  2. 等角集是球面上垂直于 `(v−d0)` 的大圆；
  3. 解析驻点 `d* = normalize(v+d0)` 处 `|Δ| = 0.00°`（6/6 数据集精确）；
  4. 实测 `corr(|Δ|, |d·(v−d0)|) = 0.938 ~ 0.994`；
  5. 理想先决条件 `angle(d0,v)≈0`，现实 55~125°（模型偏差）。
- **落地**：写入 `nsjy_pipeline_analysis.md` 阶段 G；成为 nsjy4/nsjy5 的目标函数设计依据。

---

## 4. AI 调用 → 改进 映射

| 调用轮次 | 对应改进（`nsjy_pipeline_analysis.md` §3） | 验证脚本 |
|---|---|---|
| 1 | 1 | `verify_corrected.py` |
| 3 | 6 | `test_convergence.py`、`test_best_of_drift*.py` |
| 4 | 2, 3, 4, 5 | `nsjy_algorithms.py` 全量移植 |
| 5 | 7 | `verify_falsify.py`、`verify_fixedpoint.py`、`verify_tier2.py` |
| 7 | （理论） | `verify_data_bisector.py`、`verify_trend_cause.py` |
| 8 | 8 | `test_nelder_mead.py`、`verify_swing_center.py` |
| 9 | 9 | `verify_nsjy5.py` |
| 11 | （负面结论） | `verify_pca_free.py`、`verify_angle_v_target.py`、`measure_deviation_floor.py` |
| 12 | 10（仓库整理） | `README.md`、`git log` |
| 14 | —（结论修正） | `experiments/analyze_optimizer_vs_structure.py` |
| 15 | 用户改动（n2sjy2 加速） | `experiments/test_n2sjy2_improved.py` |
| 16 | 用户改动（脱离角平分线） | `experiments/test_no_bisector.py` |
| 17 | 用户改动（SoftMinDistance γ 自适应） | `experiments/verify_softmin_gamma.py` |
| 18 | 用户改动（无 PCA 终止条件） | `verify_s0_s5_relation.py` |
| 19 | 11（RBF → 叶透镜链） | `C#/legacy/sjy.cs` 的 `rbf_RBF` 对照运行 |
| 20–21 | 12（ABCD 四通道） | `C#/v2sjy.cs` 的 `SelfTestChannels` |
| 22 | —（几何澄清，负面结果） | `experiments/verify_parabola_vs_sheets.py`、`verify_leaf_two_sheets.py`、`verify_d_vs_vss.py`、`verify_vss1_is_rotation_only.py` |
| 23 | 13（数值库回退） | `mathnet_check` 编译（0 error / 3 warning）+ `mathnet_run` 端到端 |
| 24 | 14（仓库结构） | `git fsck`、`git check-ignore`、`git ls-files` |
| 25 | 15（dn/sx 网络化） | `python/nn_dn_sx.py` 三模式 `report` + `scan_axis_floor` |
| 26 | —（记录整理） | 本文件 §1–§5 自身的一致性核查 |
| 27 | 16（输入处理层 `MemoryInput`） | `_tmp_verify/`（dotnet 独立工程，45/45 项自检；真实数据 `Resources/pyjson.json` 200 点） |

---

## 5. 本轮（09-25）补充记录的定位说明

轮次 27 的技术内容分三处：

| 位置 | 内容 |
|---|---|
| `C#/MemoryInput.cs` 头部注释 | **约定 1/2/3**：虚部恒为 i；角度用格坐标角度（非环面角）；`th4` 是 `nth4` 的逆 |
| `MemoryInput.TauFromN` / `KReal` 注释 | τ 的两处错（模参数应为 `1/n`；`Carlsonfk.K` 对 \|k\|>1 错值、复 AGM 在 \|k′\|=1 走错分支）与自检值 |
| `_tmp_verify/VerifyRunner.cs` | 45 项自检：3D 记忆一致性、`th4∘nth4` 往返、4D/5D/7D 拆解、JSON 往返、τ 标准值 |

> 运行方式：`cd _tmp_verify && dotnet build && dotnet run -- ..\Assets\Resources\pyjson.json`
>
> （`_tmp_verify/` 在工程根、不在 `Assets/` 下，Unity 不会编译它；`sjy1.cs` 里的
> `#if DSH_VERIFY_HARNESS` 分支只在 `-define:DSH_VERIFY_HARNESS` 时生效，不影响 Unity 构建。）

---

## 6. 前序轮次（09-01）补充记录的定位说明

轮次 19–25 的详细技术内容不在本文件展开，而是分节写入
`nsjy_pipeline_analysis.md`：

| 轮次 | 对应日志分节 |
|---|---|
| 19 | 阶段 AF（数值库回退）、阶段 AG（RBF 被叶透镜链替换） |
| 20–21 | 阶段 AJ（ABCD 四通道）、§8.4 |
| 22 | 阶段 AI（两叶几何与 `vss` 的零信息量） |
| 23 | 阶段 AF |
| 24 | 阶段 AK（仓库结构迁移）、§10（废物核查） |
| 25 | 阶段 AL、**§8.2**（`dn`/`sx` 的完整替换） |

> **总入口**：函数 ↔ 神经网络对应表见 `nsjy_pipeline_analysis.md` 的 **§8**。

---

*本日志由 DeepSeek 在协作开发过程中生成，与 `nsjy_pipeline_analysis.md` 同步维护。*
