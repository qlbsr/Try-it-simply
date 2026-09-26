# sjypw 框架记录（关联索引）

> 用途：把本阶段定下的框架、与 `dn`/`sx` 的关联、以及 `vss` 与神经网络的对照关系**集中记在一处**，供后续改进时查。
> 状态：**只记录，不改代码**。所有条目都标了依据；标「待验证」的是尚未在 Unity 里跑过的。
> 更新方式：新结论直接追加到对应小节，并在最后一节登记。

---

## A. 代码位置与分工

| 文件 | 角色 | 状态 |
|---|---|---|
| `Assets/Scripts/C#/sjypw.cs` | 抛物线常量版**全流程函数集合**（7 节，零外部依赖） | 已生成，未在 Unity 编译 |
| `Assets/Scripts/C#/ParabolaField.cs` | 同内容的早期版本（保留作对照） | 保留，不删 |
| `Assets/Scripts/C#/legacy/sjy.cs` | 旧主链（`rbf` / `Vss1` / `BuildABCD` / `xl1` / `xl4`） | 多处悬空引用，见 G |
| `Assets/Scripts/C#/v2sjy.cs` | 透镜场 `LensVolumeSimple`、四通道 `FitChannels`、`NappePair` | 参考 |
| `Assets/Scripts/C#/nsjy.cs` | `pca` / `ComputeRp` / `ComputeTaus` / `InverseTh4` / `ExtractFoci` | 参考 |
| `Assets/Scripts/C#/AnchorLeastAction.cs` | 抛物线闭式量 + 自由锚点搜索 | 参考（核心） |

---

## B. 抛物线常量链（替代采样）

弧 = 七个常量，**不再采点**：

```
e1   = normalize(anchor)                  轴向
d    = q2 − q1                            弦
perp = d − (d·e1)e1                       弦的横向分量
e2   = normalize(perp)                    横向
L    = |anchor|                           拱高
Z    = |perp|/2                           半弦长
k    = 2L/Z² = 1/(2p)                     顶点曲率
vA   = q1·e2 ,  vB = q2·e2                两端点横向坐标（vB − vA = 2Z，顶点在 v=0）
```

闭式量：

```
κ(p)  = k/(1+k²p²)^{3/2}                                   曲率（随位置变）
e(p)  = k²/(1+k²p²)^{5/2}                                  能量密度（∫κ²ds 的被积函数）
E(v0,v1) = [k²v(3+2k²v²)/(3(1+k²v²)^{3/2})]_{v0}^{v1}      弯曲能量闭式原函数
p     = Z²/(4L)                                            焦参数
```

依据：`AnchorLeastAction.cs:68/71/74/80/92/97/106/129/142/167/191/204`、`legacy/sjy.cs:639-658`（Simpson 版等价）。

---

## C. 逐点场（O(N)，无采样、无最近邻）

抛物线常量是 3D 的，`Vn` 要挂在**叶面**点上，二者之间只差**一个角度** ψ：

```
ψ_j = e2_j 在叶面基 (ax1,ax2) 下的方位角        ax1/ax2 由 v3 造
p_i = u_i·cosψ + v_i·sinψ                      一次两分量点乘，O(1)
κ_i = Kappa(arc, p_i) ,  e_i = EnergyDensity(arc, p_i)
H   = κ₁n̂₁⊗n̂₁ + κ₂n̂₂⊗n̂₂   （n̂_j = (cosψ_j, sinψ_j)）    取代 K 近邻拟合
Vn  = LogNormalize(κ₁²κ₂²)                                  取代透镜体积
W_刚度 = Vn · ½·H·(u,v)                                     同 StiffnessProjectionFromH
```

两条弧 ⇒ 每点两次点乘，整体仍是 **O(N)**。旧的 O(N²log N) 来自 `NearestK`（`v2sjy.cs:310-330`）与 `NumericalGradient`（`sjy.cs:1377-1392`），换闭式后消失。

---

## D. 五通道 ABCDE

```
W = A z + B z̄ + C z² + D z̄² + E z·z̄        （E 列 = |z|²，实数列）
```

- A：全纯一阶；B：非全纯一阶（`|B|/‖·‖` = 一阶旋转破缺）；C：全纯二阶；D：非全纯二阶；**E：各向同性二次（唯一旋转不变的二次项）**。
- 依据：`v2sjy.cs:517/522-528/537/550/560-563`、`legacy/sjy.cs:1319/1325-1328/1338`；**全仓无 E 列**（这是本次新增项）。
- 旧式判别式只用了分子：`disc = B²−4AC`（`sjy.cs:1019`）；完整式在 `v2sjy.cs:648-653`：`Δ=(B²−4AC)/(D²−4BC)`。**加 E 后二次部分判别式为 `E²−4CD`**（待定稿）。
- 可辨识性（原文 `v2sjy.cs:510-512`）：点集不能落在同一圆上，半径必须有变化；`sjypw.Fit5` 输出 `CondEst`（最大/最小主元比）作自检，>1e8 视为不可辨识。

贡献到通道的关系：`H·x` 是线性的 ⇒ **刚度项单独只贡献 A、B**；C/D/E 必须来自"场随位置变化"（即 `κ(p)` 逐点变，不能用常数 `k` 顶着）。

---

## E. 与 `dn` / `sx` 的关联（旧链的现状）

```
jh(int a1)      sjy.cs:29    e = N^(1/a1) → d1 = asin(e/(1+e²)) → d2 = 45 − d1；分支 fjh / fsy
dn()            sjy.cs:71    jj = (int)(360/d2) = 8；s[i] = tan(i·d2°)（跳过 0°/90°，剩 7 个）
                             point1s[i] = 点云 × s[i]        ← 整片点云按 tan 缩放成 8 份
sxxx()          sjy.cs:108   v3 = nsjy.pca(点云)；vcsArray[i] = AngleAxis(i·d2, v3)·cs
                             prmax[i] = 每份的最大垂距；rp = max prmax
                             v1 = pro + dir·√(prmax²−perp²)，v2 = pro − dir·a
                             → point2[0] / point2[1]                    ← 双叶在这里产生
```

已确认的问题（保留在此，勿忘）：

1. **槽位错配**：`sjy.cs:99` 写 `vector3s1[i]`，而 `s[i]` 是**过滤后**列表的第 i 项；`sxxx` 的 `vcsArray[i]` 用**原始角** `i*d2`。7 个 tan 填 8 个槽 ⇒ **slot7 恒为全零**（200 个点完全重合，实测该槽夹角跨度 0.0000°）。
2. **`Ap = point − vcs`**（`sjy.cs:140/165`）：把单位方向当点来减，轴向整体偏 1。
3. `√(prmax²−perp²)` 是"球面补"，只在输入落于以 vcs 为心、半径 prmax 的球面上时才给出锥；而 `prmax` 取的是**垂距**最大值 ⇒ 前提不成立 ⇒ `point2[0]` 实测**不在**任何以 PCA 轴为轴的锥上（夹角跨度 169.84°）。
4. **`point2[1]` 全仓无读取点**（只有 `sjy.cs:128` 分配、`:174` 写入）⇒ 下叶是死数据。
5. **绕轴旋转不改变 (z, r)**（实测 max|Δ| ≤ 6.66e-16）⇒ "穷尽旋转"造不出锥；包络是旋转体，只有剖线 `r_max(z)/|z|` 恒定时才是锥（实测 0.6573→8.8663，比 13.49 倍）。

---

**已实现的相关工作（git 内，勿重复造）**

- `Assets/Scripts/python/nn_dn_sx.py`：`soft_max`(L110)、`soft_quantile`(L115)、`SoftSectors`(L137，`torch.softmax` L149)、`AxisFromTh2`(L152)、`scan_axis_floor`(L198，4000 轴扫描)；模式 2 用 `rp = soft_max(rho, BETA)`(L317) **由构造保证覆盖**。
- 文档：`log/nsjy_pipeline_analysis.md:301`（改进 15）、`:626-637`（§8.1 总览表）、`:667-678`（§8.2 函数表）、`:687`（`soft_max(ρ)` 最优轴 = **1.310911**）、`:697-698`（初版覆盖惩罚 `rp/ρ_max = 0.919 < 1` 的修正）；`log/ai_call_log.md:51`（第 25 轮提示词）；`python/README.md:50-85`。
- 实测对照：C# `sx` 给 `rp = 51.154373`，PCA 轴上的硬 max 只有 `1.463559` ⇒ **35 倍虚高**（与本次复刻一致：`prmax` 最大 157.37，来自 `tan(89.43°) ≈ 100` 的那一份）。
- **交叉验证**：本次独立的 `rp ↔ v3` 定点迭代得 **1.326751**，与文档里 `soft_max(ρ)` 最优轴 **1.310911** 相差 1.2% ⇒ 两条独立路线一致。

## F. `vss`（残差向量）与神经网络的对照

`vss` 由 `FitDispersion` 给出：方向 → 加权平均频段号 → 平面拟合 `f = A + B⃗·x̂`，`Bvec` 即 `vss`。

| 我们的结构 | NN 对应 | 可借的做法 |
|---|---|---|
| `FitDispersion` → `Bvec` | **单神经元线性层** `y = w·x + b`；`Bvec` = 权重 `w` | 权重归一化：方向 `w/\|w\|` 与强度分开 |
| `totalGrad = 刚度 + 外势 + 取向 (+能量)` | **残差块** `y = x + F(x)` | A/B 当 base，C/D/E 当残差修正（两段拟合）|
| `Vn = LogNormalize(V)` | **门控 / 注意力权重**（有界门） | 换成 `σ(αV+β)` 或真正的 `(x−μ)/std` 归一化 |
| `H`（曲率侧） | 层输出的 **Hessian / 局部曲率** | 与 `vss` 合成"局部喷流"（二阶探针）|
| `ABCDE` 五通道联合拟合 | 输出头的**多项式读出 / local linear probe** | 加 **L2（weight decay）**；`CondEst` 大时尤其需要 |

**仓库文档已有的对照（`log/nsjy_pipeline_analysis.md` §8，L617-712，共 26 条）**——与上表并排看：

| 文档行 | 代码侧 ↔ NN 侧 |
|---|---|
| L627 | `sx` 的硬 `max`（`prmax`/`rp`）↔ `soft_max(rho, beta)` 可微上界（硬 max 梯度只走单点、且断裂）|
| L628 / L673 | `rp` 硬赋值 ↔ `soft_quantile(x, q, τ, iters)`（分位数不可导）|
| L629 / L667-669 | `v3 = normalize(c1−c2)` ↔ `Axis(v3)`：so(3) 指数映射（`normalize` 在 0 处奇点）|
| L626 / L674 | `dn()` 等角扇区（`(int)` 截断）↔ `SoftSectors(K, κ)`：K 个可学习中心 + von Mises 软分配 |
| L630 / L675 | `th2`（y≡0，1 DOF）↔ `AxisFromTh2(d2_rad)`（对照臂，自由度不足）|
| L631 / L671 | `sx` 的 `perp(Ap,vcs)` ↔ `cylinder_radius(P, v3)`（几何输入变成一层观测量）|
| L632 / L676-677 | "`rp` 小 + 覆盖全部点" ↔ `loss_fn(...)` + `scan_axis_floor`（4000 轴扫描经验地板）|
| L633 | RBF 刚度场 ↔ `ComputeLeafLens → th4 → LocalQuadHessian → StiffnessProjectionFromH` |
| **L634 / L705-706** | **刚度矩阵 = 势能二阶导 ↔ `Hess`/`LocalQuadHessian` = loss landscape 曲率 ≈ Fisher / K-FAC / 二阶优化层** |
| L635 | ABCD **四通道** ↔ 势梯度的低阶多项式基 `[z, z̄, z², z̄²]` |
| L636 / L710-711 | `Δ → τ` 反解 ↔ **隐式层（DEQ implicit layer）**：无需迭代、闭式可微 |
| L637 | 有理判据 ↔ 连分数精确终止（代数数 vs 超越数）|

**文档里没有的（全文 756 行核实）**：`ABCDE` 0 处、`E 通道` 0 处、`|z|²` 0 处、`五通道` 0 处、**`残差向量` 0 处**、`residual` 0 处、`权重` 0 处；`z z̄` 仅作为基元素出现在 L558、L635；`vss` 只出现在 L465/538/542-548/726（§阶段AI/§9，**不在 §8**）。
⇒ **「`vss` ↔ 神经网络」这条对照在仓库文档里不存在**，F 节那张表是新增内容；§8 只提过两次"梯度"（L627 硬 max、L635 势梯度）。

**§10 废物核查（L731-751）**：已删嵌套 `.git`（2.52 MB）、空壳 `概率条件/`、3 个游离 `__pycache__`、冗余 `Assets/Scripts/.gitignore`；**`.meta` 明确未批量删除**（Unity GUID 不可再生）——与本项目约定一致。

三条最值得先试（**均未改动代码**）：两段拟合（base=AB，残差=C/D/E）、`XtX + λI`、`vss` 拆方向/强度。

---

## G. 待定与已知阻断

**待定（需拍板）**

1. `ψ` 的来源：默认取弧自己的 `e2` 在叶面基下的方位角；可选改成直接用残差 `vss`（`SetPsi(..., useResidual:true)`）。
2. 能量角色：`eDens` 作第四项进 `totalGrad`（`energyAsTerm:true`），还是乘进刚度权重。
3. 判别式定稿：加 E 后是用 `(B²−4AC)/(E²−4CD)` 还是保留旧式。
4. `ABCDE` 拟合点集：从 N 降到 12–16 的模板（半径分层 ≥2 层、方位 ≥3）还是继续用全量。
5. `vss` 与 `v3` 平行时（`perp ≈ 0`）的退化分支取常数权重 —— 需在代码里显式打印。

**已知阻断（静态确认，未修）**

- `DeviationCalculator` 全仓无定义，11 处调用（`nsjy.cs:51-52`、`n2sjy.cs:143`、`n2sjy2.cs:59/72/119/159/196/213/301/702`）；继任者是 `AVD.ComputeProbabilitiesFromTaus`，但返回 `double[][]`（调用方要 `float[][]`）。
- `sjy.cs:773/834` 以 1 个实参调 `th4(...)`，现有定义都是 3 参。
- `sjy11.cs:78` 调 `sjy11.MapDoubleConeToLeaf`，该类已无此成员（同名方法在 `sjygx`，`sjysjy.cs:307`）。
- `uvs`/`uvss` 在 `sjy.cs` 内只有声明，无赋值点。
- `SampleScene.unity:153` 引用的脚本 GUID 在 Assets 内找不到 ⇒ 三个 `Start()` 不会被触发。

---

## H. 本阶段已实测的数字（可复查）

| 量 | 值 | 出处脚本 |
|---|---|---|
| d2（`jh(1)`，N=200） | 44.713527°；`sin d2` = 0.703562500，`1/sin d2` = 1.421337835 | 多份 |
| θ2（复根相位） | 17.975500°；复根 `±π/2 ± 0.5096402i`；实轴 min F = +4.7476 | `verify_complex_root_angle.py` |
| 弧常量自洽 | 圆底 `L = 4.420613557` vs `2π sin d2 = 4.420613561`（rel 1.03e-9） | `verify_elliptic_cone_exponent.py` |
| 共形配对律 | `(s/rp)^{1/sin d2}` 配方位角 → 各向异性 1.000005；配 `θ·sin d2` → 1.421341 | `verify_cone_pairing.py` / `verify_boxed_z.py` |
| `rp ↔ v3` 定点 | 0.499020 → 1.326751，v3 = (0.160096, 0, 0.987101) | `verify_axis_and_rp_loop.py` / `verify_label_channel.py` |
| 相似变换不改方位角 | max\|Δaz\| = 8.882e-16 rad；`v3 == vss ⇒ R_total = I` | `verify_similarity_angle.py` |
| 概率↔焦点闭环 | σ ≥ max(d)/5.2565 时恢复误差 1e-16；σ=0.2（158/400 撞 Clamp）偏 24% 尺度 | `verify_foci_roundtrip.py` |
| 透镜（旧） | `V = I⁴Φ(g)`，`Φ = I_{1−g²/4}(5/2,1/2)`；`g` 为长度量纲与 `Φ` 无量纲假设冲突，`g≥2` 时 V≡0 | `v2sjy.cs:37-56` + 代理报告 |
| 四项来源 | 刚度←`H`(概率场二阶导，数据相关) / 外势←`vss`(逐点投影) / 取向←四元数字典+`R_total` / 能量 | `sjy.cs:777-823` |
| 明暗对照 | `point2[0]` 夹角跨度 169.84°（非锥）；`r_max/|z|` 跨 13.49 倍（非锥）| `verify_sx_cone.py` / `verify_envelope_is_revolution.py` |
