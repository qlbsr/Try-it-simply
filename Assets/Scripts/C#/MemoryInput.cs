// ==================================================================
//  MemoryInput.cs —— sjy122 的「输入处理」层（3D 直接当记忆 / 多维拆成 3D 分量 + 角度）
//
//  对应流程（sjy112.cs 里 sjy122 那个骨架的补全）：
//
//    输入向量集（2/3/4/5/6 维，JsonVectorParser 给）
//        |
//        +- dim == 3 --------------------------------------------------+
//        |    点集 = 记忆本体，直接进 3D 记忆管线：                       |
//        |      rpV3.Solve         -> v3 / C / rp / phi                 |
//        |      sjyzc.nth4         -> 记忆复数 z_i                       |
//        |      AVD.ComputeProbabilitiesFromTaus -> probTotal/1/2        |
//        |      ExactConvert.ExtractExact        -> 格坐标角度           |
//        |      Sjypw.Fit5         -> ABCDE 五通道 + 残差 RMS            |
//        |      四元数 / f1 f2 / 记忆矩阵 (SU(2) + 格)                   |
//        |                                                              |
//        +- dim >= 4 --------------------------------------------------+
//             每个点先「拆」开：
//               · 3D 分量：连续坐标三元组 (x,y,z) (y,z,w) ...
//                 —— 每个三元组是一个 3D 记忆点，整体构成记忆点云
//               · 复数对：z_j = q_{2j} + i·q_{2j+1}
//                 （虚部恒为 i，见下"约定 1"）
//               · 多维度角度：每个复数对的主幅角 + 逐轴相位
//             然后：
//               · 每个 3D 分量 -> 走 3D 记忆管线（自带一套 ABCDE）
//               · 复数对拼成 8 维实空间（4D×2 对）-> 一次
//                 ExactConvert.ExtractExact 得 (θ∥, θ_b, Δa)
//
//  ── 约定 1：虚部恒为 1（= i），角度才有意义 ─────────────────────
//     用户原话："为了使角度有意义就必须使虚部为 i"。
//     所以 REAL->Complex 的默认映射是 z = q_j + i·q_{j+1}（连续配对），
//     而不是 z = q_j + 0i。四元数分量 (w) 单独走 SU(2)，不进复数对。
//
//  ── 约定 2：角度用「格坐标角度」──────────────────────────────
//     thetaPar / thetas / deltaA 都来自 ExactConvert.ExtractExact，
//     即先 FastLattice.NearestLatticePoint 取格坐标 (a,b)，再取角度。
//     它们**不是** d2 用的环面角 —— d2 仍走 ComplexAngleSolver。
//
//  ── 约定 3：th4 是 nth4 的逆 ──────────────────────────────────
//     nth4: 3D 点 -> 1 个复数；th4: 1 个复数 -> 3D 点（绕轴一圈）。
//     所以"4D 先拆复数再分别求三维对应"就是：每对 (q_j,q_{j+1}) -> 一个复数
//     -> th4 -> 一个 3D 分量。本文件把这一路单独放在 ComponentsFromTh4()。
//
//  ── 约定 4：配对 = RoPE 的圆环配对，角度必须真的用上 ──────────
//     配对结构 z_j = q_{2j} + i·q_{2j+1} 与 RoPE 完全一致（见 MRPairRotation）。
//     关键要求：算出来的角必须参与计算，不能只进 JSON。
//     PairwiseRotate 施加 θ_j = m·ω_j 的旋转并给出 Closure 诊断
//     （实测相位增量 vs 目标角、旋转前后格坐标角的差）。
//
//  依赖：UnityEngine + System.Numerics + Newtonsoft.Json
//        复用 sjyzc(FastLattice/ExactConvert/AVD/Carlsonfk)、rpV3、Sjypw
// ==================================================================
using System;
using System.Collections.Generic;
using System.Numerics;
using Newtonsoft.Json.Linq;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
using Quaternion = UnityEngine.Quaternion;

/// <summary>维度标签：与 JsonVectorParser / VectorList 一一对应。</summary>
public enum VecDim { None = 0, Dim2 = 2, Dim3 = 3, Dim4 = 4, Dim5 = 5, Dim6 = 6 }

/// <summary>记忆复数（实数对）在 JSON 里的形状。</summary>
public struct MRComplex
{
    public double re, im;
    public MRComplex(double re, double im) { this.re = re; this.im = im; }
    public static MRComplex From(Complex z) { return new MRComplex(z.Real, z.Imaginary); }
    public Complex C { get { return new Complex(re, im); } }
    public double R { get { return Math.Sqrt(re * re + im * im); } }
    public double Phase { get { return Math.Atan2(im, re); } }
}

/// <summary>格坐标 (a,b) 及其角度——数据处理用这一套，不用环面角。</summary>
public struct MRLatticeAngle
{
    public double a, b;          // 格坐标（FastLattice 最近点之后的小数部分）
    public double thetaA, thetaB; // 2π·a , 2π·b
}

/// <summary>多维度角度：复数对主幅角 + 逐轴相位（虚部恒为 1 的那个约定）。</summary>
public struct MRAngles
{
    public double radius;          // |q|
    public double[] axisPhase;     // 每轴 j: atan2(1, q_j) —— 虚部恒 i
    public double[] pairPhase;     // 每对 j: 该复数对的主幅角
    public double[] pairModulus;   // 每对 j: 该复数对的模
}

/// <summary>
/// RoPE 式的圆环配对旋转（本项目里那个"Pairwise"，即 z_j = q_{2j} + i·q_{2j+1}）。
///
/// 与 RoPE 的对应：
///   RoPE:   d 维 -> d/2 个二维子空间；每对 (x_2j, x_2j+1) 当复数；按位置 m 用 θ_j = m·ω_j 旋转
///   本项目: 配对完全相同（连续下标配对、虚部恒 i）；
///           差别只在 θ_j 的来源 —— RoPE 用"绝对位置 × 几何频率律"，
///           这里用**数据实测的相位增量**给频率、用序列下标给位置。
///
/// 频率的依据（不是拍的数）：ω_j = 第 j 对在相邻两点间的相位增量的平均（= 平均模长），
///   即"每走一个位置，这一对的相位转多少"。τ 的格周期比 |b2|/|b1| 作为对照量一并输出。
///   θ_j = m·ω_j − meanPhase_j（减掉平均相位是为了让测得量与目标量可直接比对）。
///
/// ★ 之所以要单独做成一块并带 Closure 诊断：上一轮 angle 只进了 JSON、没参与任何计算
///   （和 ComputeComplexJd2 里 d1 是死参数是同一类问题）。这里必须能证明：
///   旋转角 -> 改变了点什么，且改的量 = 我们给的角。
/// </summary>
public struct MRPairRotation
{
    public bool used;              // 是否真的施加了旋转
    public int np;                 // 复数对个数 = 维度/2
    public int m;                  // 位置（默认 = 序列下标）
    public double omegaBase;       // 频率底（诊断对照 = |b2|/|b1|，不是 ω 的来源）
    public double[] omega;         // 每对的频率 ω_j
    public double[] theta;         // 每对的旋转角 θ_j = m·ω_j
    public Complex[] before;       // 旋转前的复数对
    public Complex[] after;        // 旋转后的复数对
    public double phaseShiftMeasured;   // 实测相位增量的圆均值（报告用，可能与 θ 差 2π 的整数倍）
    public double phaseShiftTarget;     // 目标 θ 的中位（报告用）
    public double[] perPairErr;         // ★ 逐对 |arg(after/before) − θ_j|（判据用，不受 2π 缠绕影响）
    public double maxPairErr;           // 上面取最大
    public double radiusDrift;          // |‖after‖−‖before‖| 的最大值（旋转不该改模长）
    public bool closureOk;              // ★ 逐对判据：maxPairErr < 容差
    public string note;
}

/// <summary>一个 3D 分量（连续坐标三元组），以及它自己的 3D 记忆块。</summary>
public struct MRComponent3D
{
    public int i0, i1, i2;         // 取自原始坐标的哪三个下标
    public Vector3 p;              // 分量点
    public Complex z;              // sjyzc.nth4(p) —— 点自己的记忆复数
    public MRLatticeAngle lattice; // z 的格坐标角度
    public MemoryRecord memory;    // 该分量点集的 3D 记忆（可能 ok=false，点太少）
}

/// <summary>由复数对经 th4 回推出来的 3D 对应（nth4 的逆那一侧）。</summary>
public struct MRTh4Component
{
    public int pairIndex;          // 用第几对 (q_2j, q_2j+1)
    public Vector2 uv;             // Complex(u,v) -> Vector2(u,v)
    public Vector3 p;              // sjyzc.th4(uv, rp, d2) —— 复数对->3D
    public Vector3 pg;             // 把相位放进 +Z 的版本（保住 nth4 丢掉的方位角）
    public Complex zBack;          // sjyzc.nth4(p) 回读，用于自检（相位丢没丢）
    public double phase;           // 该复数对的主幅角
}

/// <summary>
/// 归一化概率（Transformer 式）。
///
/// 原来那三张数组（probTotal/prob1/prob2）都是**裸似然**，没有配分函数：
///   prob1[i]     = exp(−d1²/(2σ1²))          σ1 = RMS(d1)   ← 尺度自洽，只差归一化
///   prob2[i]     = exp(−d2²/(2σ2²))          σ2 = RMS(d2)
///   probTotal[i] = exp(−|d1+d2−2a|/(2a))     ← ★ 尺度用的是**设计常数 2a**，不是数据估的，
///                                               而且指数上是 |Δ|（L1）不是 Δ²（L2）
/// 后果：probTotal 的峰值压在 0.988991（实测），动态范围只有 2.68×。
///
/// 归一化有两个方向，本结构【同时需要】：
///   A. 对**点**归一化：一批点里谁的残差更小（对应 attention 的"谁更相关"）
///      pA[i] = exp(logit_i) / Σ_j exp(logit_j)          Σ_i pA = 1
///   B. 对**指标（格）**归一化：一个点更像哪条曲线（这才是标准 softmax）
///      pB[i][k] = exp(logit_ik) / Σ_k' exp(logit_ik')   Σ_k pB[i] = 1
/// 原来 B 方向是**隐式退化**的：代码直接取最近格点（硬 argmin），所以只剩一列。
/// </summary>
public struct MRNormalizedProb
{
    public bool ok;
    public string note;
    public int n;                       // 点数
    public int kIndex;                  // 指标个数（= 曲线/格 的条数）

    // ---- A：对点归一化 ----
    public double[] pA;                 // L2/Gauss 核的点权，Σ = 1（与 prob1/prob2 同族）
    public double[] pA_L1;              // L1/Laplace 核的点权，Σ = 1（与**原 probTotal** 同族）
    public double[] logitA;             // −Δ²/(2σ_Δ²)
    public double[] logitA_L1;          // −|Δ|/σ_Δ
    public double sigmaDelta;           // ★ 数据估的尺度（取代设计常数 2a）
    public double[] delta;              // Δ = d1+d2−2a，**3D 焦点距离**口径（带符号）
    public double peakRaw;              // max exp(logitA)（L2 核裸似然峰值）
    public double peakRaw_L1;           // max exp(logitA_L1)

    // ---- 2D 口径：与 AVD.ComputeProbabilitiesFromTaus 内部一致的那对距离 ----
    public double[] delta2D;            // Δ = (格距离1 + 格距离2) − 2a
    public double sigmaDelta2D;
    public double[] pA2D;               // L2 核，Σ = 1
    public double[] pA2D_L1;            // L1 核，Σ = 1  ← 与旧 probTotal 真正可比的那一支
    public double peakRaw2D;
    public double peakRaw2D_L1;

    // ---- B：对格/曲线归一化 ----
    public double[][] logitB;           // [n][k]
    public double[][] pB;               // [n][k]，每行 Σ = 1

    public double sumA;                 // 实测 Σ pA（应 = 1）
    public double maxRowSumB;           // max_k' Σ_k pB[i][k]（应 = 1）
    public bool sumsToOne;              // 两个方向的归一化都成立
}

/// <summary>一个 3D 记忆块（3D 点集 == 记忆本体，跑完 sjy112 那一整套）。</summary>
public class MemoryRecord
{
    public bool ok;
    public string note = "";

    public string source = "";            // "3D-pointcloud" / "component(x,y,z)" / ...
    public int n;                          // 点数

    public Vector3 v3;                     // 主轴
    public Vector3 C;                      // 圆心（只含垂直分量）
    public float rp;                       // 母线长（Welzl 最小包围圆半径）
    public float rpSoft;                   // 监控用 soft_max(rho)
    public float d2Deg;                    // 半顶角（度）
    public float phiDeg;                   // v3 方位角

    public float[] rho;                    // 垂直平面内到 C 的距离
    public float[] probTotal, prob1, prob2;
    public double sigma1, sigma2;

    public Complex thetaPar;               // e^{iθ∥}（圆平均的方向，原样给出避免 ±π 边界）
    public double thetaParRad;
    public double[] thetas, deltaA;
    public double[][] lattice;             // [N][2] 格坐标 (a,b)

    public Complex tau30, tau45;           // 两条椭圆曲线格
    public Complex[] memComplex;           // 记忆复数列表（nth4 得到）

    // ABCDE 五通道 W = A z + B z̄ + C z² + D z̄² + E z·z̄
    public Complex A, B, Cc, Dd, E;
    public double fitResidualRms, fitCondEst;
    public bool fitOk;

    // 李群侧
    public Quaternion quat;                // Kabsch -> 四元数（记忆矩阵）
    public Complex[,] su2;                 // 四元数 -> SU(2)
    public Vector3 f1, f2;                 // 双锥两个焦点
    public float aWeight;                  // 概率尺度 a = (rp + r)/2
    public Vector3 residual;               // 残差向量 vss（点云主色散方向）

    // 归一化概率（Transformer 式；在 BuildMemory 末尾算，见 NormalizedProbabilities）
    public MRNormalizedProb nprob;
    public float[] probTotalNorm;          // = nprob.pA，Σ = 1
    public float[] probFocusNorm;          // = nprob.pB 的第 0 列（对格 softmax 后的权重，Σ = 1）
}

/// <summary>整份「记忆 JSON」。</summary>
public class MemoryRecordSet
{
    public string tag = "";
    public VecDim dim = VecDim.None;
    public string route = "";              // "3D-direct" / "multi-dim-decomposed"
    public int n;                          // 输入向量个数
    public double normMin, normMax, normMean;
    public string note = "";

    public MemoryRecord memory;                    // 记忆本体（3D：输入点集；多维：3D 分量拼成的点云）
    public MRComponent3D[] components;             // 多维才非空
    public MRTh4Component[] th4Components;         // 多维才非空
    public MRAngles angles;                        // 多维才非空
    public List<Complex> pairZ;                    // 多维：所有点的复数对展平
    public List<Complex> componentZ;               // 多维：所有 3D 分量的 nth4 展平
    public double thetaPar, thetaMean;
    public double[] thetas, deltaA, latticeA, latticeB;
    public double[] axisPhase;                     // 逐轴相位（虚部恒 i）
    public MRPairRotation rotation;                // RoPE 式配对旋转（含 Closure 诊断）
    public List<Complex> rotatedPairZ;             // 旋转后的复数对（未启用时为原值）
    public double thetaParAfter;                   // 旋转后再取的 θ∥
    public double[] deltaAAfter;                   // 旋转后再取的 Δa
    public bool rotationChangedAngles;             // 角是否真的改变了格坐标角度（★ 关键判据）

    /// <summary>落到磁盘。Newtonsoft 直序列化（与 JsonVectorParser.SavePoints 一致）。</summary>
    public string ToJson()
    {
        var o = new JObject();
        o["tag"] = tag;
        o["dim"] = (int)dim;
        o["route"] = route;
        o["n"] = n;
        o["note"] = note;
        o["norms"] = new JObject
        {
            ["min"] = normMin, ["max"] = normMax, ["mean"] = normMean
        };

        if (memory != null) o["memory"] = MemoryToJ(memory);

        if (components != null && components.Length > 0)
        {
            var arr = new JArray();
            foreach (var c in components)
            {
                arr.Add(new JObject
                {
                    ["i0"] = c.i0, ["i1"] = c.i1, ["i2"] = c.i2,
                    ["p"] = V3ToJ(c.p),
                    ["z"] = CxToJ(c.z),
                    ["lattice"] = new JObject
                    {
                        ["a"] = c.lattice.a, ["b"] = c.lattice.b,
                        ["thetaA"] = c.lattice.thetaA, ["thetaB"] = c.lattice.thetaB
                    },
                    ["memory"] = c.memory != null ? MemoryToJ(c.memory) : null
                });
            }
            o["components3D"] = arr;
        }

        if (th4Components != null && th4Components.Length > 0)
        {
            var arr = new JArray();
            foreach (var t in th4Components)
            {
                arr.Add(new JObject
                {
                    ["pair"] = t.pairIndex,
                    ["uv"] = new JArray(t.uv.x, t.uv.y),
                    ["th4"] = V3ToJ(t.p),
                    ["th4_phaseInZ"] = V3ToJ(t.pg),
                    ["zBack"] = CxToJ(t.zBack),
                    ["phaseDeg"] = t.phase * 180.0 / Math.PI
                });
            }
            o["th4Components"] = arr;
        }

        if (angles.radius > 0 || angles.axisPhase != null)
        {
            var ax = new JArray(); if (angles.axisPhase != null) foreach (var v in angles.axisPhase) ax.Add(v);
            var pp = new JArray(); if (angles.pairPhase != null) foreach (var v in angles.pairPhase) pp.Add(v);
            var pm = new JArray(); if (angles.pairModulus != null) foreach (var v in angles.pairModulus) pm.Add(v);
            o["angles"] = new JObject
            {
                ["radius"] = angles.radius,
                ["axisPhase"] = ax,
                ["pairPhase"] = pp,
                ["pairModulus"] = pm
            };
        }

        o["latticeAngles"] = new JObject
        {
            ["thetaPar"] = thetaPar,
            ["thetaMean"] = thetaMean,
            ["thetas"] = ArrayToJ(thetas),
            ["deltaA"] = ArrayToJ(deltaA),
            ["latticeA"] = ArrayToJ(latticeA),
            ["latticeB"] = ArrayToJ(latticeB),
            ["pairZ"] = ComplexListToJ(pairZ),
            ["componentZ"] = ComplexListToJ(componentZ)
        };

        // RoPE 式配对旋转：before/after 都在这里，便于核对"角有没有真的用上"
        if (rotation.used)
        {
            var om = new JArray(); if (rotation.omega != null) foreach (var v in rotation.omega) om.Add(v);
            var th = new JArray(); if (rotation.theta != null) foreach (var v in rotation.theta) th.Add(v);
            o["pairRotation"] = new JObject
            {
                ["used"] = rotation.used,
                ["np"] = rotation.np,
                ["m"] = rotation.m,
                ["omegaBase"] = rotation.omegaBase,
                ["omega"] = om,
                ["theta"] = th,
                ["before"] = ComplexArrayToJ(rotation.before),
                ["after"] = ComplexArrayToJ(rotation.after),
                ["phaseShiftMeasured"] = rotation.phaseShiftMeasured,
                ["phaseShiftTarget"] = rotation.phaseShiftTarget,
                ["perPairErr"] = ArrayToJ(rotation.perPairErr),
                ["maxPairErr"] = rotation.maxPairErr,
                ["radiusDrift"] = rotation.radiusDrift,
                ["closureOk"] = rotation.closureOk,
                ["note"] = rotation.note,
                // ★ 角是否真的传到下游：旋转前后两次 ExtractExact 的差
                ["thetaParAfter"] = thetaParAfter,
                ["deltaAAfter"] = ArrayToJ(deltaAAfter),
                ["changedLatticeAngles"] = rotationChangedAngles
            };
        }
        return o.ToString(Newtonsoft.Json.Formatting.Indented);
    }

    static JObject MemoryToJ(MemoryRecord m)
    {
        var o = new JObject
        {
            ["ok"] = m.ok,
            ["note"] = m.note,
            ["source"] = m.source,
            ["n"] = m.n,
            ["d2Deg"] = m.d2Deg,
            ["rp"] = m.rp,
            ["rpSoft"] = m.rpSoft,
            ["phiDeg"] = m.phiDeg,
            ["v3"] = V3ToJ(m.v3),
            ["C"] = V3ToJ(m.C),
            ["aWeight"] = m.aWeight,
            ["f1"] = V3ToJ(m.f1),
            ["f2"] = V3ToJ(m.f2),
            ["residual"] = V3ToJ(m.residual),
            ["rho"] = ArrayToJ(m.rho),
            ["probTotal"] = ArrayToJ(m.probTotal),
            ["prob1"] = ArrayToJ(m.prob1),
            ["prob2"] = ArrayToJ(m.prob2),
            ["sigma"] = new JArray(m.sigma1, m.sigma2),
            ["tau30"] = CxToJ(m.tau30),
            ["tau45"] = CxToJ(m.tau45),
            ["latticeAngles"] = new JObject
            {
                ["thetaPar"] = m.thetaParRad,
                ["thetas"] = ArrayToJ(m.thetas),
                ["deltaA"] = ArrayToJ(m.deltaA),
                ["ab"] = LatticeToJ(m.lattice)
            },
            ["memComplex"] = ComplexArrayToJ(m.memComplex),
            ["channels5"] = new JObject
            {
                ["ok"] = m.fitOk,
                ["A"] = CxToJ(m.A), ["B"] = CxToJ(m.B), ["C"] = CxToJ(m.Cc),
                ["D"] = CxToJ(m.Dd), ["E"] = CxToJ(m.E),
                ["residualRms"] = m.fitResidualRms,
                ["condEst"] = double.IsInfinity(m.fitCondEst) ? -1.0 : m.fitCondEst
            },
            ["lie"] = new JObject
            {
                ["quaternion"] = new JArray(m.quat.x, m.quat.y, m.quat.z, m.quat.w),
                ["su2"] = Su2ToJ(m.su2)
            }
        };
        return o;
    }

    static JObject Su2ToJ(Complex[,] M)
    {
        if (M == null) return null;
        return new JObject
        {
            ["m00"] = CxToJ(M[0, 0]), ["m01"] = CxToJ(M[0, 1]),
            ["m10"] = CxToJ(M[1, 0]), ["m11"] = CxToJ(M[1, 1])
        };
    }

    static JArray LatticeToJ(double[][] ab)
    {
        var arr = new JArray();
        if (ab == null) return arr;
        foreach (var r in ab) arr.Add(new JArray(r[0], r[1]));
        return arr;
    }

    static JObject CxToJ(Complex z)
        => new JObject { ["re"] = z.Real, ["im"] = z.Imaginary };

    static JArray ComplexArrayToJ(Complex[] z)
    {
        var a = new JArray();
        if (z == null) return a;
        foreach (var v in z) a.Add(CxToJ(v));
        return a;
    }

    static JArray ComplexListToJ(List<Complex> z)
    {
        var a = new JArray();
        if (z == null) return a;
        foreach (var v in z) a.Add(CxToJ(v));
        return a;
    }

    static JArray V3ToJ(Vector3 v) => new JArray(v.x, v.y, v.z);

    static JArray ArrayToJ(double[] a)
    {
        var j = new JArray();
        if (a == null) return j;
        foreach (var v in a) j.Add(v);
        return j;
    }

    static JArray ArrayToJ(float[] a)
    {
        var j = new JArray();
        if (a == null) return j;
        foreach (var v in a) j.Add(v);
        return j;
    }
}

// ==================================================================
//  输入处理主类
// ==================================================================
public static class MemoryInput
{
    // ---- 配置（与 rpV3 / sjy122 的默认值保持一致） ----
    public const float D2_DEFAULT_DEG = rpV3.D2_DEFAULT_DEG;   // 44.7135272767
    public const float N1 = 2f;                                 // 第一条曲线格参数 n = 2
    public const float N2 = 1.4142135623730951f;                // √2
    public const int MIN_MEMORY_POINTS = 5;                     // Fit5 至少 5 个点
    public const double PHASE_SENTINEL = 1.0;                   // 虚部恒为 i 的那个 1

    // ==============================================================
    //  0. 输入：VectorList -> 齐次 n 维表 + 维度标签
    //     （sjy122.Start 里 JsonVectorParser.jsonpy 之后直接调这个）
    // ==============================================================
    public static VecDim DetectDim(VectorList vl, out List<double[]> rows)
    {
        rows = new List<double[]>();
        if (vl == null) return VecDim.None;

        if (vl.Vector6List != null && vl.Vector6List.Count > 0)
        {
            foreach (var v in vl.Vector6List) rows.Add(new double[] { v.x, v.y, v.z, v.w, v.h, v.i });
            return VecDim.Dim6;
        }
        if (vl.Vector5List != null && vl.Vector5List.Count > 0)
        {
            foreach (var v in vl.Vector5List) rows.Add(new double[] { v.x, v.y, v.z, v.w, v.h });
            return VecDim.Dim5;
        }
        if (vl.Vector4List != null && vl.Vector4List.Count > 0)
        {
            foreach (var v in vl.Vector4List) rows.Add(new double[] { v.x, v.y, v.z, v.w });
            return VecDim.Dim4;
        }
        if (vl.Vector3List != null && vl.Vector3List.Count > 0)
        {
            foreach (var v in vl.Vector3List) rows.Add(new double[] { v.x, v.y, v.z });
            return VecDim.Dim3;
        }
        if (vl.Vector2List != null && vl.Vector2List.Count > 0)
        {
            foreach (var v in vl.Vector2List) rows.Add(new double[] { v.x, v.y });
            return VecDim.Dim2;
        }
        return VecDim.None;
    }

    /// <summary>单点入口：任意 n 维向量（n≥3）→ 记忆记录集。</summary>
    public static MemoryRecordSet ProcessVector(double[] q, string tag = "",
                                                float d2Deg = D2_DEFAULT_DEG,
                                                float phi0Deg = rpV3.PHI_DEFAULT_DEG,
                                                bool iterateV3 = true)
    {
        var one = new List<double[]> { q };
        return Process(one, q != null ? q.Length : 0, tag, d2Deg, phi0Deg, iterateV3);
    }

    /// <summary>批量入口：齐次 n 维点表。</summary>
    public static MemoryRecordSet Process(List<double[]> rows, string tag = "",
                                          float d2Deg = D2_DEFAULT_DEG,
                                          float phi0Deg = rpV3.PHI_DEFAULT_DEG,
                                          bool iterateV3 = true)
        => Process(rows, InferDim(rows), tag, d2Deg, phi0Deg, iterateV3);

    /// <summary>入口：JsonVectorParser.jsonpy 的返回值（自动识别 2/3/4/5/6 维）。</summary>
    public static MemoryRecordSet Process(VectorList vl, string tag = "",
                                          float d2Deg = D2_DEFAULT_DEG,
                                          float phi0Deg = rpV3.PHI_DEFAULT_DEG,
                                          bool iterateV3 = true)
    {
        List<double[]> rows;
        VecDim d = DetectDim(vl, out rows);
        return Process(rows, (int)d, tag, d2Deg, phi0Deg, iterateV3);
    }

    /// <summary>入口：3D 点集（sjy112 里现成的那条路）。</summary>
    public static MemoryRecordSet Process3D(List<Vector3> points, string tag = "",
                                            float d2Deg = D2_DEFAULT_DEG,
                                            float phi0Deg = rpV3.PHI_DEFAULT_DEG,
                                            bool iterateV3 = true)
    {
        var rs = new MemoryRecordSet
        {
            tag = tag, dim = VecDim.Dim3, route = "3D-direct",
            n = points == null ? 0 : points.Count
        };
        if (points == null || points.Count == 0) { rs.note = "空输入"; rs.route = "empty"; return rs; }
        double lo = double.MaxValue, hi = 0, sum = 0;
        foreach (var p in points)
        {
            double nm = p.magnitude;
            if (nm < lo) lo = nm; if (nm > hi) hi = nm; sum += nm;
        }
        rs.normMin = lo; rs.normMax = hi; rs.normMean = sum / points.Count;
        rs.memory = BuildMemory(points, d2Deg, phi0Deg, iterateV3, "3D-pointcloud");
        rs.note = rs.memory != null && rs.memory.ok ? "3D 输入：直接当记忆处理" : "3D 输入：记忆求解失败";
        return rs;
    }

    /// <summary>批量入口：显式维度。usePairRotation = RoPE 式配对旋转开关（默认开）。</summary>
    public static MemoryRecordSet Process(List<double[]> rows, int dim, string tag = "",
                                          float d2Deg = D2_DEFAULT_DEG,
                                          float phi0Deg = rpV3.PHI_DEFAULT_DEG,
                                          bool iterateV3 = true,
                                          bool usePairRotation = true)
    {
        var rs = new MemoryRecordSet
        {
            tag = tag,
            dim = (dim >= 2 && dim <= 6) ? (VecDim)dim : VecDim.None,
            n = rows == null ? 0 : rows.Count
        };
        if (rows == null || rows.Count == 0 || dim < 2)
        {
            rs.route = "empty";
            rs.note = "空输入";
            return rs;
        }

        // 范数统计（对角线归一化的参照）
        double lo = double.MaxValue, hi = 0, sum = 0;
        foreach (var r in rows)
        {
            double s = 0;
            for (int j = 0; j < dim && j < r.Length; j++) s += r[j] * r[j];
            double nm = Math.Sqrt(s);
            if (nm < lo) lo = nm;
            if (nm > hi) hi = nm;
            sum += nm;
        }
        rs.normMin = lo; rs.normMax = hi; rs.normMean = sum / rows.Count;

        if (dim == 3)
        {
            // ---------- 3D：点集本身就是记忆，直接走记忆管线 ----------
            var pts = new List<Vector3>(rows.Count);
            foreach (var r in rows) pts.Add(new Vector3((float)r[0], (float)r[1], (float)r[2]));
            var rs3 = Process3D(pts, tag, d2Deg, phi0Deg, iterateV3);
            rs3.dim = VecDim.Dim3;
            return rs3;
        }

        // ---------- dim ≥ 4：拆成 3D 分量 + 角度 ----------
        rs.route = "multi-dim-decomposed";
        rs.components = DecomposeTo3D(rows, dim, d2Deg, phi0Deg, iterateV3);
        rs.th4Components = ComponentsFromTh4(rows, dim, d2Deg, out rs.angles);
        rs.pairZ = PairsToComplex(rows, dim);

        // RoPE 式配对旋转：θ_j = m·ω_j（ω 由数据实测），带 Closure 诊断。
        // 旋转后的复数对单独再走一次 ExtractExact，用来证明"角真的改变了格坐标角度"。
        rs.rotation = PairwiseRotate(rows, dim, usePairRotation);
        rs.rotatedPairZ = RotatedPairs(rs.pairZ, rs.rotation, dim, rows.Count);

        rs.componentZ = new List<Complex>(rs.components.Length);
        foreach (var c in rs.components) rs.componentZ.Add(c.z);

        // 3D 分量点云 → 记忆本体（≥5 个点才够 Fit5）
        if (rs.components.Length >= MIN_MEMORY_POINTS)
        {
            var pts = new List<Vector3>(rs.components.Length);
            foreach (var c in rs.components) pts.Add(c.p);
            rs.memory = BuildMemory(pts, d2Deg, phi0Deg, iterateV3, "component-3D-cloud");
        }
        else
        {
            rs.memory = null;
            rs.note = string.Format("多维输入：3D 分量仅 {0} 个（< {1}），记忆本体留空",
                                    rs.components.Length, MIN_MEMORY_POINTS);
        }

        // 所有记忆复数一起做格坐标角度（pairZ + componentZ）
        var all = new List<Complex>(rs.pairZ.Count + rs.componentZ.Count);
        all.AddRange(rs.pairZ);
        all.AddRange(rs.componentZ);

        Complex tau30 = TauFromN(2.0);
        Complex tau45 = TauFromN(Math.Sqrt(2.0));
        var zarr = all.ToArray();
        // ExtractExact 是按点逐项取 taus[i] 的，taus 长度必须 == 点数
        var taus = new Complex[zarr.Length];
        for (int i = 0; i < zarr.Length; i++) taus[i] = (i % 2 == 0) ? tau30 : tau45;
        var ex = ExactConvert.ExtractExact(zarr, taus);
        rs.thetaPar = ex.thetaPar;
        rs.thetas = ex.thetas;
        rs.deltaA = ex.deltaA;

        // 旋转后的同一批复数对再取一次（同 taus 取样规则），用于"角是否传到下游"的对照。
        // 注意：关掉开关时 rotatedPairZ == pairZ，这里也应给出 after == before 的证据，
        // 所以不按 rotation.used 加门。
        if (rs.rotatedPairZ != null && rs.rotatedPairZ.Count > 0)
        {
            var rotArr = new List<Complex>(rs.rotatedPairZ.Count + rs.componentZ.Count);
            rotArr.AddRange(rs.rotatedPairZ);
            rotArr.AddRange(rs.componentZ);
            var zr2 = rotArr.ToArray();
            var taus2 = new Complex[zr2.Length];
            for (int i = 0; i < zr2.Length; i++) taus2[i] = (i % 2 == 0) ? tau30 : tau45;
            var ex2 = ExactConvert.ExtractExact(zr2, taus2);
            rs.thetaParAfter = ex2.thetaPar;
            rs.deltaAAfter = ex2.deltaA;
            rs.rotationChangedAngles =
                Math.Abs(WrapPi(ex2.thetaPar - ex.thetaPar)) > 1e-12
                || MaxAbsDiff(ex2.deltaA, ex.deltaA) > 1e-12;
        }

        // θ∥ 的圆平均（把 thetaPar 折回 [0,1) 的格坐标 a 上再做一次平均，供对照）
        double cosSum = 0, sinSum = 0;
        rs.latticeA = new double[all.Count];
        rs.latticeB = new double[all.Count];
        for (int i = 0; i < all.Count; i++)
        {
            var ab = GridCoords(all[i], tau30);
            rs.latticeA[i] = ab.a; rs.latticeB[i] = ab.b;
            cosSum += Math.Cos(2 * Math.PI * ab.a);
            sinSum += Math.Sin(2 * Math.PI * ab.a);
        }
        rs.thetaMean = Math.Atan2(sinSum, cosSum);
        if (rs.thetaMean < 0) rs.thetaMean += 2 * Math.PI;
        rs.axisPhase = rs.angles.axisPhase;
        if (string.IsNullOrEmpty(rs.note))
            rs.note = string.Format("{0}D 输入：拆为 {1} 个 3D 分量 + {2} 个复数对 + {3} 个角度量",
                                    dim, rs.components.Length, rs.th4Components.Length,
                                    rs.axisPhase != null ? rs.axisPhase.Length : 0);
        return rs;
    }

    public static int InferDim(List<double[]> rows)
    {
        if (rows == null || rows.Count == 0) return 0;
        int d = int.MaxValue;
        foreach (var r in rows) if (r.Length < d) d = r.Length;
        return d == int.MaxValue ? 0 : d;
    }

    static double MaxAbsDiff(double[] a, double[] b)
    {
        if (a == null || b == null) return 0.0;
        int n = Math.Min(a.Length, b.Length);
        double m = 0;
        for (int i = 0; i < n; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    // ==============================================================
    //  1. 3D 记忆管线（sjy112 那一整套的完整化）
    // ==============================================================
    public static MemoryRecord BuildMemory(List<Vector3> points, float d2Deg = D2_DEFAULT_DEG,
                                           float phi0Deg = rpV3.PHI_DEFAULT_DEG,
                                           bool iterateV3 = true, string source = "")
    {
        var m = new MemoryRecord { ok = false, source = source, note = "", d2Deg = d2Deg };
        if (points == null || points.Count == 0) { m.note = "空点集"; return m; }
        m.n = points.Count;
        // 兜底：底层数值库（Carlsonfk / Elliptic / MathNet SVD）对某些输入会抛异常，
        // 单个点集失败不应把整条输入处理链打断 —— 记进 note，返回 ok=false。
        try
        {
            BuildMemoryCore(m, points, d2Deg, phi0Deg, iterateV3);
        }
        catch (Exception e)
        {
            m.ok = false;
            m.note = "记忆段异常（已兜底）: " + e.GetType().Name + ": " + e.Message;
        }

        // 归一化概率（Transformer 式）：两个方向各一个配分函数。
        // 原三张数组 probTotal/prob1/prob2 保持不动，这里是纯新增。
        if (m.ok)
        {
            try
            {
                m.nprob = NormalizedProbabilities(points, m.f1, m.f2, m.aWeight,
                                                  m.memComplex, m.tau30, m.tau45);
                if (m.nprob.ok)
                {
                    int nn = m.nprob.n;
                    m.probTotalNorm = new float[nn];
                    m.probFocusNorm = new float[nn];
                    for (int i = 0; i < nn; i++)
                    {
                        m.probTotalNorm[i] = (float)m.nprob.pA[i];
                        m.probFocusNorm[i] = (m.nprob.pB != null && m.nprob.pB[i] != null)
                                           ? (float)m.nprob.pB[i][0] : 0f;
                    }
                }
            }
            catch (Exception e)
            {
                m.note = string.IsNullOrEmpty(m.note)
                    ? ("归一化概率段异常: " + e.Message) : m.note;
            }
        }
        return m;
    }

    static void BuildMemoryCore(MemoryRecord m, List<Vector3> points,
                                float d2Deg, float phi0Deg, bool iterateV3)
    {
        // (1) rp / v3 / C
        var calc = new rpV3(points);
        var r = calc.Solve(phi0Deg: phi0Deg, d2Deg: d2Deg, iterateV3: iterateV3);
        m.v3 = r.v3; m.C = r.C; m.rp = r.rp; m.rpSoft = r.rpSoft;
        m.phiDeg = r.phiDeg; m.d2Deg = r.d2Deg;

        if (!r.ok) { m.note = "rpV3 求解失败: " + r.note; return; }

        // 单点/近退化：nth4 里要除 rp，给个安全下限
        float scale = 0f;
        foreach (var p in points) scale = Mathf.Max(scale, p.magnitude);
        if (!(m.rp > 1e-9f * Mathf.Max(1f, scale))) m.rp = Mathf.Max(scale, 1e-9f);
        if (!(m.d2Deg > 0f) || m.d2Deg >= 90f) m.d2Deg = d2Deg;

        // (2) 主轴附近管半径 rho
        Vector3 u1 = Vector3.Cross(m.v3, Vector3.up).normalized;
        if (u1.sqrMagnitude < 1e-6f) u1 = Vector3.Cross(m.v3, Vector3.forward).normalized;
        m.rho = new float[points.Count];
        for (int i = 0; i < points.Count; i++)
        {
            Vector3 w = points[i] - m.C;
            m.rho[i] = (w - Vector3.Dot(w, m.v3) * m.v3).magnitude;
        }

        // (3) 双锥焦点 + 概率尺度 a
        float d2Rad = m.d2Deg * Mathf.Deg2Rad;
        float h = m.rp * Mathf.Cos(d2Rad);
        float rr = m.rp * Mathf.Sin(d2Rad);
        m.aWeight = (m.rp + rr) * 0.5f;                       // 与 sjy112 一致
        float e3 = (float)(Math.Cos(d2Rad) * 2.0 / (1.0 + Math.Sin(d2Rad)));
        float c = h * e3;
        Vector3 center = h * m.v3;
        m.f1 = m.C + center + c * m.v3;
        m.f2 = m.C + center - c * m.v3;

        // (4) 记忆复数 z_i = nth4(p_i)
        m.memComplex = new Complex[points.Count];
        for (int i = 0; i < points.Count; i++) m.memComplex[i] = sjyzc.nth4(points[i], m.d2Deg, m.rp);

        // (5) 概率（格最近点距离 → RMS σ → exp）
        //     Carlsonfk.RF 对某些输入会抛 "RF: 未收敛"，只让这一段失效，不要拖垮整个记忆
        m.tau30 = TauFromN(2.0);                        // n = 2
        m.tau45 = TauFromN(Math.Sqrt(2.0));             // n = √2
        var zs = new List<Complex>(m.memComplex);
        try
        {
            double[][] probs = AVD.ComputeProbabilitiesFromTaus(zs, m.tau30, m.tau45, m.aWeight);
            if (probs != null && probs.Length >= 3)
            {
                m.probTotal = ToFloat(probs[0]);
                m.prob1 = ToFloat(probs[1]);
                m.prob2 = ToFloat(probs[2]);
                if (probs.Length >= 4 && probs[3] != null && probs[3].Length >= 3)
                {
                    m.sigma1 = probs[3][1];
                    m.sigma2 = probs[3][2];
                }
            }
        }
        catch (Exception e)
        {
            m.note = "概率段异常: " + e.Message;
        }

        // (6) 格坐标角度（数据处理用的那一套）
        //     ★ ExtractExact 是按点逐项取 taus[i] 的，taus 长度必须 == 点数
        var zarr = m.memComplex;
        var taus = new Complex[zarr.Length];
        for (int i = 0; i < zarr.Length; i++) taus[i] = (i % 2 == 0) ? m.tau30 : m.tau45;
        var ex = ExactConvert.ExtractExact(zarr, taus);
        m.thetaParRad = ex.thetaPar;
        m.thetaPar = Complex.FromPolarCoordinates(1.0, ex.thetaPar);
        m.thetas = ex.thetas;
        m.deltaA = ex.deltaA;
        m.lattice = new double[zarr.Length][];
        for (int i = 0; i < zarr.Length; i++)
        {
            var ab = GridCoords(zarr[i], m.tau30);
            m.lattice[i] = new double[] { ab.a, ab.b };
        }

        // (7) 叶面基 → 旋转矩阵 → 四元数（记忆矩阵的取向分量）
        //     不用 KabschAlign(points, points)：点集自对齐时协方差奇异，SVD 会给 |det|≈0，
        //     R = U·diag(1,1,det)·Vᵀ 退化、四元数变 NaN。这里用点云自己的正交基直接构造。
        m.residual = SolveResidual(points, m.v3);
        m.quat = FrameQuaternion(m.v3, m.residual, u1);
        m.su2 = AVD.QuaternionToSU2(m.quat);

        // (8) ABCDE 五通道（叶面 uv + 总梯度）
        //     MapDoubleConeToLeaf → ComputeC3 → Carlsonfk.E 也会抛，同样只让这一段失效
        try
        {
            var uvs = sjyzc.MapDoubleConeToLeaf(points, m.d2Deg, m.rp, m.v3);
            Complex[] ab2 = AxisChannels(points, m.v3, m.rho, m.rp);
            Complex[] quatGrad = Su2Gradient(uvs, m.quat);
            var st = Sjypw.Build(m.v3, uvs, m.v3, m.C, center, center, m.f1, m.f2,
                                 ab2, quatGrad, false, out _, out _, out _, out _);
            m.A = st.A; m.B = st.B; m.Cc = st.C; m.Dd = st.D; m.E = st.E;
            m.fitResidualRms = st.ResidualRms; m.fitCondEst = st.CondEst; m.fitOk = st.ok;
            if (!st.ok && string.IsNullOrEmpty(m.note)) m.note = "ABCDE 拟合未成立（点太少或退化）";
        }
        catch (Exception e)
        {
            m.fitOk = false;
            m.note = string.IsNullOrEmpty(m.note)
                ? ("ABCDE/叶面映射段异常: " + e.Message) : m.note;
        }

        m.ok = true;   // rp/v3/概率/格坐标角/四元数都已就绪；ABCDE 是否成立看 fitOk
        if (!m.fitOk && string.IsNullOrEmpty(m.note)) m.note = "ABCDE 拟合未成立（点太少或退化）";
    }

    // ==============================================================
    //  1b. 归一化概率（Transformer 式）—— 补掉"裸似然没有配分函数"的漏洞
    // ==============================================================
    /// <summary>
    /// 两个方向的归一化一起做（原三张数组保持不动，这是纯新增）：
    ///   A 对点：pA[i] = exp(logit_i)/Σ_j exp(logit_j)          Σ_i pA = 1
    ///   B 对格：pB[i][k] = exp(logit_ik)/Σ_k' exp(logit_ik')   Σ_k pB[i] = 1
    /// logit 的核可选（kernelMode）：
    ///   0 = L2/Gauss：  −Δ²/(2σ²)      ← 与 prob1/prob2 同族（σ 就是它们的尺度角色）
    ///   1 = L1/Laplace：−|Δ|/σ         ← 与**原 probTotal 同族**（原式是 −|Δ|/(2a)），
    ///                                     只把尺度从设计常数 2a 换成数据估的 σ_Δ
    /// 两个方向 + 两种核都算出来并存，便于对照。scaleMode: 0=RMS(Δ)、1=1.4826·MAD、2=剔除尾部 10% 的 RMS。
    /// </summary>
    public static MRNormalizedProb NormalizedProbabilities(
        List<Vector3> pts, Vector3 f1, Vector3 f2, float aWeight,
        Complex[] zs, Complex tau30, Complex tau45, int scaleMode = 0)
    {
        var N = new MRNormalizedProb { ok = false, note = "" };
        if (pts == null || pts.Count == 0)
        {
            N.note = "空点集";
            return N;
        }
        int n = pts.Count;
        N.n = n;
        N.kIndex = 2;

        // ---- 1) 焦点几何：d1 + d2 与半长轴 a ----
        //     代码里 a 是**自由权重**（sjy112 的初值 = (rp+r)/2，仅为测试方便），
        //     它的几何唯一含义 = "等距和 2a 的那张椭球面" 的参数。
        double a = Math.Max(aWeight, 1e-12);
        double twoA = 2.0 * a;

        var delta = new double[n];
        var delta2 = new double[n];
        int have2D = 0;
        for (int i = 0; i < n; i++)
        {
            double d1 = (pts[i] - f1).magnitude;
            double d2 = (pts[i] - f2).magnitude;
            delta[i] = d1 + d2 - twoA;            // 3D 焦点距离口径

            // 2D 口径：与 AVD.ComputeProbabilitiesFromTaus 内部**完全一致**的那对距离
            // （它在 C# 里也叫 d1/d2，但那是 z_i 到两条曲线格最近点的距离，不是焦点距离）
            if (zs != null && zs.Length == n)
            {
                Complex l30 = FastLattice.NearestLatticePoint(zs[i], tau30);
                Complex l45 = FastLattice.NearestLatticePoint(zs[i], tau45);
                double e1 = (zs[i] - l30).Magnitude;
                double e2 = (zs[i] - l45).Magnitude;
                delta2[i] = e1 + e2 - twoA;
                have2D++;
            }
        }
        N.delta = delta;
        N.delta2D = have2D == n ? delta2 : null;

        // ---- 2) 尺度：数据估（★ 这是补漏洞的关键一步）----
        double sigma = ScaleOfDelta(delta, scaleMode);
        N.sigmaDelta = sigma;
        double twoSigma2 = 2.0 * sigma * sigma;

        // ---- 3) A 方向：对点归一化（两种核都算）----
        N.logitA = new double[n];
        N.logitA_L1 = new double[n];
        N.pA = new double[n];
        N.pA_L1 = new double[n];
        for (int i = 0; i < n; i++)
        {
            N.logitA[i] = -(delta[i] * delta[i]) / twoSigma2;      // L2 / Gauss
            N.logitA_L1[i] = -Math.Abs(delta[i]) / sigma;          // L1 / Laplace（与原 probTotal 同族）
        }
        NormalizeLogits(N.logitA, N.pA, out double peakL2);
        NormalizeLogits(N.logitA_L1, N.pA_L1, out double peakL1);
        N.peakRaw = peakL2;
        N.peakRaw_L1 = peakL1;
        double sA = 0;
        for (int i = 0; i < n; i++) sA += N.pA[i];
        N.sumA = sA;

        // ---- 3b) 2D 口径（与 AVD 内部一致）：同样两族也各归一化一遍 ----
        if (N.delta2D != null)
        {
            double sig2 = ScaleOfDelta(N.delta2D, scaleMode);
            N.sigmaDelta2D = sig2;
            N.pA2D = new double[n];
            N.pA2D_L1 = new double[n];
            var lg = new double[n];
            var lg1 = new double[n];
            for (int i = 0; i < n; i++)
            {
                lg[i] = -(N.delta2D[i] * N.delta2D[i]) / (2.0 * sig2 * sig2);
                lg1[i] = -Math.Abs(N.delta2D[i]) / sig2;
            }
            NormalizeLogits(lg, N.pA2D, out double pk2);
            NormalizeLogits(lg1, N.pA2D_L1, out double pk2l);
            N.peakRaw2D = pk2;
            N.peakRaw2D_L1 = pk2l;
        }

        // ---- 4) B 方向：对格/曲线归一化（每行 softmax over {τ30, τ45}）----
        N.logitB = new double[n][];
        N.pB = new double[n][];
        double worstRow = 0;
        if (zs != null && zs.Length == n)
        {
            // 逐格 RMS 尺度（沿用 σ_k = RMS(d_k) 的既有约定）
            double sa = 0, sb = 0;
            var da = new double[n];
            var db = new double[n];
            for (int i = 0; i < n; i++)
            {
                Complex la = FastLattice.NearestLatticePoint(zs[i], tau30);
                Complex lb = FastLattice.NearestLatticePoint(zs[i], tau45);
                da[i] = (zs[i] - la).Magnitude;
                db[i] = (zs[i] - lb).Magnitude;
                sa += da[i] * da[i];
                sb += db[i] * db[i];
            }
            double s1 = Math.Sqrt(sa / n), s2 = Math.Sqrt(sb / n);
            if (!(s1 > 1e-300)) s1 = 1.0;
            if (!(s2 > 1e-300)) s2 = 1.0;
            for (int i = 0; i < n; i++)
            {
                var row = new double[2];
                var prow = new double[2];
                row[0] = -(da[i] * da[i]) / (2.0 * s1 * s1);
                row[1] = -(db[i] * db[i]) / (2.0 * s2 * s2);
                double mx = Math.Max(row[0], row[1]);
                prow[0] = Math.Exp(row[0] - mx);
                prow[1] = Math.Exp(row[1] - mx);
                double s = prow[0] + prow[1];
                prow[0] /= s; prow[1] /= s;
                N.logitB[i] = row; N.pB[i] = prow;
                worstRow = Math.Max(worstRow, Math.Abs(prow[0] + prow[1] - 1.0));
            }
        }
        N.maxRowSumB = worstRow;
        N.sumsToOne = Math.Abs(N.sumA - 1.0) < 1e-12 && worstRow < 1e-12;
        N.ok = true;
        N.note = string.Format("A 对点 Σ=1（实测 {0:F15}）；B 对格 逐行 Σ=1（最大偏差 {1:E2}）；" +
                               "尺度 σ_Δ={2:F6}（数据估，取代设计常数 2a={3:F6}）",
                               N.sumA, worstRow, sigma, twoA);
        return N;
    }

    /// <summary>Δ 的稳健尺度估计。0=RMS、1=1.4826·MAD、2=剔除尾部 10% 的 RMS。</summary>
    public static double ScaleOfDelta(double[] delta, int scaleMode)
    {
        int n = delta.Length;
        if (n == 0) return 1.0;
        double sigma;
        if (scaleMode == 1)
        {
            var abs = new double[n];
            for (int i = 0; i < n; i++) abs[i] = Math.Abs(delta[i]);
            Array.Sort(abs);
            double med = (n % 2 == 1) ? abs[n / 2] : 0.5 * (abs[n / 2 - 1] + abs[n / 2]);
            sigma = 1.4826 * med;
        }
        else if (scaleMode == 2)
        {
            var abs = new double[n];
            for (int i = 0; i < n; i++) abs[i] = Math.Abs(delta[i]);
            Array.Sort(abs);
            int cut = Math.Max(1, (int)(0.9 * n));
            double acc = 0;
            for (int i = 0; i < cut; i++) acc += abs[i] * abs[i];
            sigma = Math.Sqrt(acc / cut);
        }
        else
        {
            double acc = 0;
            for (int i = 0; i < n; i++) acc += delta[i] * delta[i];
            sigma = Math.Sqrt(acc / n);
        }
        return (sigma > 1e-300) ? sigma : 1.0;
    }

    /// <summary>softmax 归一化一组 logit，并回传裸似然的峰值（Δ 能取 0 时 = 1）。</summary>
    static void NormalizeLogits(double[] logit, double[] outp, out double peakRaw)
    {
        int n = logit.Length;
        double sum = 0; peakRaw = 0;
        for (int i = 0; i < n; i++)
        {
            double e = Math.Exp(logit[i]);
            outp[i] = e;
            sum += e;
            if (e > peakRaw) peakRaw = e;
        }
        if (sum > 0) for (int i = 0; i < n; i++) outp[i] /= sum;
    }

    // ==============================================================
    //  2. 多维拆解：3D 分量（连续坐标三元组）
    // ==============================================================
    public static MRComponent3D[] DecomposeTo3D(List<double[]> rows, int dim,
                                                float d2Deg, float phi0Deg, bool iterateV3)
    {
        int k = dim - 2;                                   // 三元组个数（滑动窗口）
        var outArr = new MRComponent3D[k];
        for (int t = 0; t < k; t++)
        {
            outArr[t].i0 = t; outArr[t].i1 = t + 1; outArr[t].i2 = t + 2;

            // 该分量自己的点集（每个输入点投影到这三个坐标上）
            var sub = new List<Vector3>(rows.Count);
            foreach (var r in rows)
                sub.Add(new Vector3((float)r[t], (float)r[t + 1], (float)r[t + 2]));

            // 分量中心（各轴均值）作为该分量点的参照原点
            Vector3 ctr = Vector3.zero;
            foreach (var p in sub) ctr += p;
            ctr /= Mathf.Max(1, sub.Count);

            outArr[t].memory = sub.Count >= MIN_MEMORY_POINTS
                ? BuildMemory(sub, d2Deg, phi0Deg, iterateV3,
                              string.Format("component({0},{1},{2})", t, t + 1, t + 2))
                : null;

            // 分量点 = 点集重心（相对该重心的偏移保证 (0,0,0) 有意义）
            Vector3 v = ctr;
            outArr[t].p = v;
            float rpRef = (outArr[t].memory != null && outArr[t].memory.ok)
                        ? outArr[t].memory.rp
                        : Mathf.Max(v.magnitude, 1e-6f);
            float d2Ref = (outArr[t].memory != null && outArr[t].memory.ok)
                        ? outArr[t].memory.d2Deg : d2Deg;
            outArr[t].z = sjyzc.nth4(v, d2Ref, rpRef);
            var ab = GridCoords(outArr[t].z, TauFromN(2.0));
            outArr[t].lattice = new MRLatticeAngle
            {
                a = ab.a, b = ab.b, thetaA = 2 * Math.PI * ab.a, thetaB = 2 * Math.PI * ab.b
            };
        }
        return outArr;
    }

    // ==============================================================
    //  3. 多维 → 复数对 → th4 回推 3D（"先拆复数再分别求三维对应"）
    // ==============================================================
    public static MRTh4Component[] ComponentsFromTh4(List<double[]> rows, int dim, float d2Deg,
                                                     out MRAngles angles)
    {
        angles = new MRAngles();
        int np = dim / 2;                                  // 复数对个数
        angles.axisPhase = new double[dim];
        angles.pairPhase = new double[np];
        angles.pairModulus = new double[np];

        // 半径参照：全部输入范数的均值
        double nm = 0; int cnt = 0;
        foreach (var r in rows)
        {
            double s = 0;
            for (int j = 0; j < dim && j < r.Length; j++) s += r[j] * r[j];
            nm += Math.Sqrt(s); cnt++;
        }
        angles.radius = cnt > 0 ? nm / cnt : 1.0;
        float rpRef = (float)Math.Max(angles.radius, 1e-6);

        var arr = new MRTh4Component[rows.Count * np];
        int w = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            var r = rows[i];
            for (int j = 0; j < dim; j++)
                angles.axisPhase[j] += Math.Atan2(PHASE_SENTINEL, r[j]);   // 虚部恒 i

            for (int pi = 0; pi < np; pi++)
            {
                // ★ 约定 1：z = q_{2j} + i·q_{2j+1}（虚部恒为 i 的那个选择）
                Complex z = new Complex(r[2 * pi], r[2 * pi + 1]);
                var uv = new Vector2((float)z.Real, (float)z.Imaginary);

                // th4：复数 → 3D（与 nth4 互逆，方位角 = atan2(Im,Re)）
                Vector3 p3 = sjyzc.th4(uv, rpRef, d2Deg);

                // 保住 nth4 丢掉的方位角：把相位放进 +Z
                double ph = Math.Atan2(z.Imaginary, z.Real);
                Vector3 pg = new Vector3(p3.x, p3.y, (float)ph);

                arr[w].pairIndex = pi;
                arr[w].uv = uv;
                arr[w].p = p3;
                arr[w].pg = pg;
                arr[w].phase = ph;
                arr[w].zBack = sjyzc.nth4(p3, d2Deg, rpRef);
                w++;

                angles.pairPhase[pi] += ph;
                angles.pairModulus[pi] += z.Magnitude;
            }
        }
        for (int j = 0; j < dim; j++) angles.axisPhase[j] /= Mathf.Max(1, rows.Count);
        for (int pi = 0; pi < np; pi++)
        {
            angles.pairPhase[pi] /= Mathf.Max(1, rows.Count);
            angles.pairModulus[pi] /= Mathf.Max(1, rows.Count);
        }
        return arr;
    }

    /// <summary>所有点的复数对展平成一个 List&lt;Complex&gt;（= "八维复数"那一侧）。</summary>
    public static List<Complex> PairsToComplex(List<double[]> rows, int dim)
    {
        var list = new List<Complex>(rows.Count * Math.Max(1, dim / 2));
        foreach (var r in rows)
            for (int pi = 0; pi + 1 < dim; pi += 2)
                list.Add(new Complex(r[pi], r[pi + 1]));
        return list;
    }

    // ==============================================================
    //  3b. RoPE 式圆环配对旋转（Pairwise）+ Closure 诊断
    // ==============================================================
    /// <summary>
    /// 把每对 (q_{2j}, q_{2j+1}) 当复数，用 θ_j（位置 × 频率）旋转。
    /// 频率 ω_j 由**数据实测**：第 j 对在所有点上的相位增量的平均（= 平均模长），
    /// 而不是外挂一个几何律 —— 这样"位置 × 频率"给出的角与数据的实际旋转一致。
    /// τ 的格周期比 |b2|/|b1| 作为对照值一并输出（诊断用）。
    ///
    /// 返回的 Rotation 里带 before/after 与实测相位增量，用来证明"角真的传下去了"：
    ///   · phaseShiftMeasured 应等于 phaseShiftTarget（= m·ω_j 的中位）
    ///   · radiusDrift 应为 0（旋转是正交的，不改模长）
    ///   · before/after 的格坐标角不同 ⇒ 下游 ExtractExact 真的被改变
    /// </summary>
    public static MRPairRotation PairwiseRotate(List<double[]> rows, int dim, bool useRotation)
    {
        var rot = new MRPairRotation { used = false, note = "" };
        int np = dim / 2;
        rot.np = np;
        if (rows == null || rows.Count == 0 || np <= 0)
        {
            rot.note = "无复数对（维度<2）";
            return rot;
        }

        // ---- 1) 逐对相位 / 模长总览 ----
        var sumSin = new double[np];
        var sumCos = new double[np];
        var sumMod = new double[np];
        foreach (var r in rows)
        {
            for (int j = 0; j < np; j++)
            {
                Complex z = new Complex(r[2 * j], r[2 * j + 1]);
                sumCos[j] += Math.Cos(z.Phase) * z.Magnitude;
                sumSin[j] += Math.Sin(z.Phase) * z.Magnitude;
                sumMod[j] += z.Magnitude;
            }
        }
        var meanPhase = new double[np];
        var meanMod = new double[np];
        var omega = new double[np];
        for (int j = 0; j < np; j++)
        {
            meanPhase[j] = Math.Atan2(sumSin[j], sumCos[j]);
            meanMod[j] = sumMod[j] / rows.Count;
            omega[j] = Math.Max(meanMod[j], 1e-12);      // 频率 = 实测的平均模长（每点的相位增量）
        }
        rot.omega = omega;

        // ---- 2) τ 的格周期比（对照；不是决定 ω 的来源）----
        Complex tau = TauFromN(2.0);
        Complex b1 = Complex.One, b2 = tau;
        if (b2.Magnitude < b1.Magnitude) { var t = b1; b1 = b2; b2 = t; }
        rot.omegaBase = Math.Max(b2.Magnitude / Math.Max(b1.Magnitude, 1e-12), 1.0);

        if (!useRotation)
        {
            rot.note = "开关关闭（useRotation=false）：只输出频率谱与相位，不施加旋转";
            return rot;
        }

        // ---- 3) 施加旋转：θ_j = m·ω_j − meanPhase_j ----
        //     m = 该点在序列中的下标。减去 meanPhase_j 是为了让"平均后"的相位归零，
        //     使测得量与目标量可直接比对（θ 相同则旋转相同，是同构关系）。
        int n = rows.Count;
        rot.m = n;
        rot.theta = new double[np];
        for (int j = 0; j < np; j++) rot.theta[j] = n * omega[j] - meanPhase[j];

        rot.before = new Complex[n * np];
        rot.after = new Complex[n * np];
        int w = 0;
        double maxDrift = 0;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < np; j++)
            {
                Complex z = new Complex(rows[i][2 * j], rows[i][2 * j + 1]);
                Complex rj = Complex.FromPolarCoordinates(1.0, rot.theta[j]);
                Complex zr = z * rj;                       // 精确旋转（C# 内部保持模长）
                rot.before[w] = z; rot.after[w] = zr; w++;
                maxDrift = Math.Max(maxDrift, Math.Abs(zr.Magnitude - z.Magnitude));
            }
        }
        rot.radiusDrift = maxDrift;

        // ---- 4) Closure：逐对的实测相位增量 vs 目标角 ----
        //     判据用逐对（每对只加了 θ_j，不会跨 2π 缠绕）；
        //     同时给一个圆均值作为报告量（大 θ 时圆均值会与 θ 差 2π 的整数倍，属正常）。
        rot.perPairErr = new double[np];
        double mSin = 0, mCos = 0, aSin = 0, aCos = 0;
        for (int k = 0; k < rot.before.Length; k++)
        {
            Complex d = rot.after[k] * Complex.Conjugate(rot.before[k]);
            double dph = WrapPi(Math.Atan2(d.Imaginary, d.Real));
            double per = Math.Abs(WrapPi(dph - rot.theta[k % np]));
            if (per > rot.perPairErr[k % np]) rot.perPairErr[k % np] = per;

            mSin += Math.Sin(rot.before[k].Phase); mCos += Math.Cos(rot.before[k].Phase);
            aSin += Math.Sin(rot.after[k].Phase); aCos += Math.Cos(rot.after[k].Phase);
        }
        double phB = Math.Atan2(mSin, mCos), phA = Math.Atan2(aSin, aCos);
        rot.phaseShiftMeasured = WrapPi(phA - phB);
        rot.phaseShiftTarget = WrapPi(Median(rot.theta));

        double worst = 0;
        for (int j = 0; j < np; j++) worst = Math.Max(worst, rot.perPairErr[j]);
        rot.maxPairErr = worst;
        rot.closureOk = worst < 1e-9;
        rot.used = true;
        rot.note = rot.closureOk
            ? string.Format("旋转已施加，逐对 max|arg(after/before) − θ_j| = {0:E2} ⇒ 角确实进了计算", worst)
            : string.Format("旋转已施加，但逐对最大偏差 {0:E3}（需查）", worst);
        return rot;
    }

    static double WrapPi(double x)
    {
        while (x > Math.PI) x -= 2 * Math.PI;
        while (x < -Math.PI) x += 2 * Math.PI;
        return x;
    }

    static double Median(double[] a)
    {
        if (a == null || a.Length == 0) return 0.0;
        var b = (double[])a.Clone();
        Array.Sort(b);
        int k = b.Length;
        return (k % 2 == 1) ? b[k / 2] : 0.5 * (b[k / 2 - 1] + b[k / 2]);
    }

    /// <summary>旋转后的复数对（未施加旋转时返回原值）—— 供"角是否真的改变下游"的对照。</summary>
    public static List<Complex> RotatedPairs(List<Complex> zs, MRPairRotation rot, int dim, int pointCount)
    {
        var outp = new List<Complex>(zs.Count);
        if (rot.used && rot.after != null && rot.after.Length == zs.Count) outp.AddRange(rot.after);
        else outp.AddRange(zs);
        return outp;
    }

    /// <summary>把旋转后的复数对写成齐次实点表（回读成向量，供再入管线）。</summary>
    public static List<double[]> PairsToRows(List<Complex> zs, int dim, int pointCount)
    {
        var rows = new List<double[]>(pointCount);
        int np = dim / 2;
        for (int i = 0; i < pointCount; i++)
        {
            var r = new double[dim];
            for (int j = 0; j < np; j++)
            {
                int k = i * np + j;
                Complex z = (k < zs.Count) ? zs[k] : Complex.Zero;
                r[2 * j] = z.Real; r[2 * j + 1] = z.Imaginary;
            }
            rows.Add(r);
        }
        return rows;
    }

    // ==============================================================
    //  4. 格坐标角度（数据处理用这一套）
    // ==============================================================
    public static (double a, double b) GridCoords(Complex z, Complex tau)
    {
        Complex lambda = FastLattice.NearestLatticePoint(z, tau);
        Complex w = z - lambda;
        double b = (Math.Abs(tau.Imaginary) > 1e-15) ? w.Imaginary / tau.Imaginary : 0.0;
        double a = w.Real - b * tau.Real;
        return (a - Math.Floor(a), b - Math.Floor(b));
    }

    /// <summary>只回读格坐标角度（不算圆平均）——用于逐分量诊断。</summary>
    public static void LatticeAngles(Complex[] r, Complex[] taus,
                                     out double thetaPar, out double[] thetas, out double[] deltaA)
    {
        var ex = ExactConvert.ExtractExact(r, taus);
        thetaPar = ex.thetaPar; thetas = ex.thetas; deltaA = ex.deltaA;
    }

    /// <summary>
    /// n → τ，椭圆曲线格的模参数。**标准定义**：λ(τ) = 1/n²,
    ///     k = 1/n,  k′ = √(1 − k²),  τ = i·K(k′)/K(k)
    /// 自检（Python 独立复算）：τ(2)=1.279261571i（λ=0.25）、τ(√2)=1.000000000i（λ=0.50）。
    ///
    /// ★ 原式写的是 i·K(√(1−n²))/K(n)，两处都不对：
    ///   (a) 模参数应是 1/n 而不是 n —— 用 n 会得到 λ(τ)=n² 的格（4 和 2），不是 1/n²；
    ///   (b) |n|>1 时 Carlsonfk.K 给错值（K(2) 实测 (−48.11,+32.66)，应为 −1.3110−0.8413i），
    ///       换成 AGM 也有坑：AGM(1,k′) 在 |k′|=1 时收敛到错误分支
    ///       （K(√2) 的模 1.8541 对、幅角差 45° → 1.3110(1−i)）。
    ///   现在 k=1/n ≤ 1 ⇒ k′ 与 AGM 全程实数，无分支问题。
    /// </summary>
    public static Complex TauFromN(double n)
    {
        if (!(n > 1.0)) return new Complex(0.0, 1.0);            // 退化保护：n≤1 无互补模
        double k = 1.0 / n;
        double kp = Math.Sqrt(Math.Max(0.0, 1.0 - k * k));
        double Kk = KReal(k);
        double Kkp = KReal(kp);
        if (!(Kk > 1e-300)) return new Complex(0.0, 1.0);
        return new Complex(0.0, Kkp / Kk);                        // Im τ = K′/K > 0
    }

    /// <summary>实数模 K(k) = π/(2·agm(1, √(1−k²)))，0 &lt; k ≤ 1 时严格正实数。</summary>
    public static double KReal(double k)
    {
        double b = Math.Sqrt(Math.Max(0.0, 1.0 - k * k));
        double a = 1.0;
        for (int i = 0; i < 80; i++)
        {
            double a1 = 0.5 * (a + b);
            double b1 = Math.Sqrt(a * b);
            a = a1; b = b1;
            if (Math.Abs(a - b) <= 1e-16 * a) break;
        }
        return Math.PI / (2.0 * a);
    }

    /// <summary>τ 的一行式诊断。</summary>
    public static string TauReport(double n)
    {
        Complex t = TauFromN(n);
        return string.Format("n={0:F6}: τ = {1:F6}{2}{3:F6}i  |τ|={4:F6}",
            n, t.Real, t.Imaginary < 0 ? "-" : "+", Math.Abs(t.Imaginary), t.Magnitude);
    }

    // ==============================================================
    //  5. 小工具
    // ==============================================================
    static float[] ToFloat(double[] a)
    {
        if (a == null) return new float[0];
        var f = new float[a.Length];
        for (int i = 0; i < a.Length; i++) f[i] = (float)a[i];
        return f;
    }

    /// <summary>
    /// 由 (v3, vss, u1) 三个正交方向直接构造旋转矩阵 → 四元数。
    /// R 的列为 [e1, e2, e3]（右手正交），det = +1，与 AVD.QuaternionToSU2 的约定一致。
    /// </summary>
    public static Quaternion FrameQuaternion(Vector3 v3, Vector3 vss, Vector3 u1Hint)
    {
        Vector3 e3 = Vector3.Cross(v3, (vss.sqrMagnitude > 1e-12f) ? vss : u1Hint);
        if (e3.sqrMagnitude < 1e-12f) e3 = Vector3.Cross(v3, Vector3.forward);
        if (e3.sqrMagnitude < 1e-12f) e3 = Vector3.Cross(v3, Vector3.up);
        e3 = e3.normalized;
        Vector3 e2 = Vector3.Cross(e3, v3).normalized;
        Vector3 e1 = v3.normalized;

        double[,] R = new double[3, 3];
        R[0, 0] = e1.x; R[1, 0] = e1.y; R[2, 0] = e1.z;
        R[0, 1] = e2.x; R[1, 1] = e2.y; R[2, 1] = e2.z;
        R[0, 2] = e3.x; R[1, 2] = e3.y; R[2, 2] = e3.z;
        return Matrix3ToQuaternion(R);
    }

    /// <summary>3×3 旋转矩阵 → 四元数（Shepperd），与 sjyzc.AVD.MatrixToQuaternion 同一套公式，
    /// 但不依赖 MathNet 的 Matrix&lt;double&gt;。</summary>
    public static Quaternion Matrix3ToQuaternion(double[,] R)
    {
        double tr = R[0, 0] + R[1, 1] + R[2, 2];
        float qx, qy, qz, qw;
        if (tr > 0)
        {
            double s = Math.Sqrt(tr + 1.0) * 2;
            qw = (float)(0.25 * s);
            qx = (float)((R[2, 1] - R[1, 2]) / s);
            qy = (float)((R[0, 2] - R[2, 0]) / s);
            qz = (float)((R[1, 0] - R[0, 1]) / s);
        }
        else if (R[0, 0] > R[1, 1] && R[0, 0] > R[2, 2])
        {
            double s = Math.Sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2;
            qw = (float)((R[2, 1] - R[1, 2]) / s);
            qx = (float)(0.25 * s);
            qy = (float)((R[0, 1] + R[1, 0]) / s);
            qz = (float)((R[0, 2] + R[2, 0]) / s);
        }
        else if (R[1, 1] > R[2, 2])
        {
            double s = Math.Sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2;
            qw = (float)((R[0, 2] - R[2, 0]) / s);
            qx = (float)((R[0, 1] + R[1, 0]) / s);
            qy = (float)(0.25 * s);
            qz = (float)((R[1, 2] + R[2, 1]) / s);
        }
        else
        {
            double s = Math.Sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2;
            qw = (float)((R[1, 0] - R[0, 1]) / s);
            qx = (float)((R[0, 2] + R[2, 0]) / s);
            qy = (float)((R[1, 2] + R[2, 1]) / s);
            qz = (float)(0.25 * s);
        }
        var q = new Quaternion(qx, qy, qz, qw);
        float n = Mathf.Sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (n > 1e-12f) q = new Quaternion(qx / n, qy / n, qz / n, qw / n);
        return q;
    }

    /// <summary>残差向量 vss：点相对轴线的色散主方向（PCA 最小特征向量的正交补方向）。</summary>
    public static Vector3 SolveResidual(List<Vector3> pts, Vector3 v3)
    {
        if (pts == null || pts.Count == 0) return Vector3.zero;
        Vector3 mean = Vector3.zero;
        foreach (var p in pts) mean += p;
        mean /= pts.Count;

        // 垂直平面内的 2×2 协方差
        Vector3 e1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (e1.sqrMagnitude < 1e-6f) e1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 e2 = Vector3.Cross(v3, e1).normalized;

        double suu = 0, suv = 0, svv = 0;
        foreach (var p in pts)
        {
            Vector3 d = p - mean;
            double u = Vector3.Dot(d, e1), v = Vector3.Dot(d, e2);
            suu += u * u; suv += u * v; svv += v * v;
        }
        double tr = suu + svv, det = suu * svv - suv * suv;
        double disc = Math.Sqrt(Math.Max(0, tr * tr - 4 * det));
        double lmax = 0.5 * (tr + disc);
        double ux = suv, uy = lmax - suu;
        if (Math.Abs(ux) < 1e-12 && Math.Abs(uy) < 1e-12) { ux = 1; uy = 0; }
        Vector3 dir = (float)ux * e1 + (float)uy * e2;
        float mag = dir.magnitude;
        return mag > 1e-12f ? dir / mag : Vector3.zero;
    }

    /// <summary>ABCDE 的 ab 通道：把 rho 的径向梯度投到复数基 (z, z̄)。</summary>
    static Complex[] AxisChannels(List<Vector3> pts, Vector3 v3, float[] rho, float rp)
    {
        var outp = new Complex[pts == null ? 0 : pts.Count];
        if (pts == null || pts.Count == 0) return outp;
        float rpSafe = Mathf.Max(rp, 1e-9f);

        Vector3 e1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (e1.sqrMagnitude < 1e-6f) e1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 e2 = Vector3.Cross(v3, e1).normalized;

        for (int i = 0; i < pts.Count; i++)
        {
            // 以小角度差分估 ½(∂u − i∂v) of (rho/rp)
            float du = 1e-3f * rpSafe, dv = 1e-3f * rpSafe;
            float f0 = rho != null && i < rho.Length ? rho[i] : 0f;
            float fpu = (pts[i] + du * e1 - Vector3.Dot(pts[i] + du * e1, v3) * v3).magnitude;
            float fpv = (pts[i] + dv * e2 - Vector3.Dot(pts[i] + dv * e2, v3) * v3).magnitude;
            double g = (fpu - f0) / du;
            double h = (fpv - f0) / dv;
            outp[i] = new Complex(0.5 * g, -0.5 * h);
        }
        return outp;
    }

    /// <summary>四元数侧的复梯度（取向项）：SU(2) 自作用在 uv 主方向上的投影。</summary>
    static Complex[] Su2Gradient(Vector2[] uvs, Quaternion q)
    {
        var outp = new Complex[uvs == null ? 0 : uvs.Length];
        if (uvs == null) return outp;
        Vector3 axis = new Vector3(q.x, q.y, q.z);
        float ang = 2f * Mathf.Acos(Mathf.Clamp(q.w, -1f, 1f));
        if (axis.sqrMagnitude > 1e-12f) axis.Normalize();
        for (int i = 0; i < uvs.Length; i++)
        {
            Complex z = new Complex(uvs[i].x, uvs[i].y);
            double w = Math.Cos(0.5 * ang);
            Complex s = new Complex(0, Math.Sin(0.5 * ang)) * (axis.x + axis.y + axis.z) / 3.0;
            outp[i] = (w + s) * z;
        }
        return outp;
    }

    // ==============================================================
    //  6. 输出
    // ==============================================================
    /// <summary>一行式摘要（Start 里直接 Debug.Log）。</summary>
    public static string Summarize(MemoryRecordSet rs)
    {
        if (rs == null) return "记忆：空";
        bool memOk = rs.memory != null && rs.memory.ok;
        string rotLine = "配对旋转: 未启用（3D 点集只有 1 个复数，无配对）";
        if (rs.rotation.used || (rs.rotation.omega != null && rs.rotation.omega.Length > 0))
        {
            rotLine = string.Format(
                "配对旋转: used={0} np={1} m={2} omegaBase={3:F4} " +
                "ω中位={4:F4} θ中位={5:F4} 逐对最大偏差={6:E2} Closure={7} 模长漂移={8:E2}\n" +
                "  ★ 角是否传到下游: 旋转前后格坐标角是否改变 = {9}  (θ∥ {10:F6}→{11:F6})",
                rs.rotation.used, rs.rotation.np, rs.rotation.m, rs.rotation.omegaBase,
                Median(rs.rotation.omega), Median(rs.rotation.theta),
                rs.rotation.maxPairErr, rs.rotation.closureOk, rs.rotation.radiusDrift,
                rs.rotationChangedAngles, rs.thetaPar, rs.thetaParAfter);
        }
        return string.Format(
            "[{0}] dim={1} route={2} n={3} |q|∈[{4:F4},{5:F6}]\n" +
            "  记忆本体: {6}\n" +
            "  3D 分量 {7}   复数对 {8}   格坐标角度 {9} 个\n" +
            "  θ∥ = {10:F6} rad   θ均值 = {11:F6} rad\n" +
            "  {12}\n" +
            "  {13}",
            rs.tag, (int)rs.dim, rs.route, rs.n,
            rs.normMin, rs.normMax,
            memOk ? string.Format("ok  rp={0:F6} d2={1:F4}° v3={2}", rs.memory.rp, rs.memory.d2Deg, rs.memory.v3)
                  : ("未成立(" + (rs.memory != null ? rs.memory.note : "无") + ")"),
            rs.components != null ? rs.components.Length : 0,
            rs.th4Components != null ? rs.th4Components.Length : 0,
            rs.thetas != null ? rs.thetas.Length : 0,
            rs.thetaPar, rs.thetaMean, rotLine, rs.note);
    }

    /// <summary>记忆块明细。</summary>
    public static string DescribeMemory(MemoryRecord m)
    {
        if (m == null) return "记忆块：null";
        if (!m.ok) return "记忆块：未成立 —— " + m.note;
        string ab = "—";
        if (m.fitOk)
            ab = string.Format("A={0:F6} B={1:F6} C={2:F6} D={3:F6} E={4:F6} (RMS {5:E3}, CondEst {6:E3})",
                               m.A.Real, m.B.Real, m.Cc.Real, m.Dd.Real, m.E.Real,
                               m.fitResidualRms, m.fitCondEst);
        return string.Format(
            "记忆[{0}] n={1}\n" +
            "  v3={2}  C={3}  rp={4:F6}  d2={5:F4}°  phi={6:F4}°\n" +
            "  rho: min={7:F6} max={8:F6}\n" +
            "  f1={9}  f2={10}  a(概率尺度)={11:F6}\n" +
            "  残差向量 vss={12}\n" +
            "  四元数=({13:F6},{14:F6},{15:F6},{16:F6})\n" +
            "  ABCDE: {17}\n" +
            "  σ1={18:E3} σ2={19:E3}  概率 probTotal[0]={20:F6}\n" +
            "  格坐标角 θ∥={21:F6} rad  θ_b[0]={22:F6} rad",
            m.source, m.n,
            m.v3, m.C, m.rp, m.d2Deg, m.phiDeg,
            Min(m.rho), Max(m.rho),
            m.f1, m.f2, m.aWeight,
            m.residual,
            m.quat.x, m.quat.y, m.quat.z, m.quat.w,
            ab,
            m.sigma1, m.sigma2,
            m.probTotal != null && m.probTotal.Length > 0 ? m.probTotal[0] : 0f,
            m.thetaParRad,
            m.thetas != null && m.thetas.Length > 0 ? m.thetas[0] : 0.0);
    }

    /// <summary>落盘（与 JsonVectorParser.SavePoints 同样的 persistentDataPath 约定）。</summary>
    public static string Save(MemoryRecordSet rs, string dir, string filename)
    {
        if (rs == null) return "";
        string path = System.IO.Path.Combine(dir, filename + ".json");
        System.IO.File.WriteAllText(path, rs.ToJson(), System.Text.Encoding.UTF8);
        return path;
    }

    static float Min(float[] a)
    {
        if (a == null || a.Length == 0) return 0f;
        float v = a[0];
        foreach (var x in a) if (x < v) v = x;
        return v;
    }

    static float Max(float[] a)
    {
        if (a == null || a.Length == 0) return 0f;
        float v = a[0];
        foreach (var x in a) if (x > v) v = x;
        return v;
    }
}
