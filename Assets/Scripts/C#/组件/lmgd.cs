// =====================================================================
//  lmgd.cs —— 广度指导下的黎曼梯度下降（Lagrange Multiplier Gradient Descent）
//  v2：补齐 ThresholdLambda / AscentWithFixedLambda / GuidedAscent
//
//  零外部依赖：不用 UnityEngine、不用 System.Numerics、不用 MathNet。
//  只用 System / System.Collections.Generic，全 double，可单独编译自检。
//
//  编译自检（无 Unity）：
//      dotnet new console -o t && copy lmgd.cs t && 把 SelfTest 挂到 Main
//      或： csc /target:library lmgd.cs
// =====================================================================
//
//  一、在做什么
//  ------------------------------------------------------------------
//  锚点 a 在球面 |a| = scale 上移动。总损失把"地形"和"指导"相加：
//
//      L(a; λ) = U_cond(a) + λ · g(a)          g(a) = ½|a − target|²
//                  ↑ 地形        ↑ 广度（软指导）
//
//  两阶段：
//      阶段1 下降：λ = 0，地形主导，落到低能量区，落点任意
//      阶段2 上升：λ 从小到大，指导力主导，把落点拉向 target，抹掉起点依赖
//
//  二、四条已实测结论（都烧进本文件）
//  ------------------------------------------------------------------
//  (A) 【指导力取切向投影】
//      |a−target| = 2.606828，但切向只有 0.261070（法向占 99.50%，不做功）。
//      ⇒ 阈值里的 nU 与 nD 都必须取切向。
//
//  (B) 【收敛律 O(1/λ)，永不精确等于 target】
//      实测 |a−target| ∝ λ^(−0.963)：λ=1e2→2.675e-2，1e4→4.401e-4，1e8→4.434e-8。
//
//  (C) 【阈值是"切向力之比"，不是"能量比"】
//      λ* = |∇U_cond|_⊥ / |(a−target)_⊥|。
//      实测 6.9716/0.261070 = 26.71；而 U_cond(target)/(scale·|a−t|) 给 0.898（差 30 倍）。
//
//  (D) 【ALM 不可用，用上升法】
//      真 KKT 乘子 λ_K = |∇U|/|∇g| = |∇U|·λ/C ∝ λ ⇒ 发散。
//      ⇒ 用 λ ← 2λ 直到 g < tol。
//
//  (E) 【退化谷必须挡】
//      E = ∫k²/(1+k²v²)^{5/2}dv ≥ 0 且 E=0 ⟺ 区间上 k≡0。
//      Z→0（â∥d̂，2 个点）或 k→0（1 参数族）时 E→0，那是下确界不是极小。
//      ⇒ 平滑障碍（不能硬截断，否则梯度变 ±∞ 卡死）。
//
//  (F) 【λ 大时梯度必须拆开算】（本文件最关键的一处工程决策）
//      L = U_cond + λg，若对整个 L 做有限差分：
//          差分步 h 里 U_cond 变化 O(h)，罚项变化 O(λh) ⇒ 前者被淹没
//          ⇒ 梯度只剩罚项，方向几乎随机，锚点不动（实测 λ=1e6 时残差恒 2.428797）。
//      ⇒ 罚项用【解析切向梯度】λ·(a−target)_⊥，U_cond 用数值梯度，两者相加。
//
//  (G) 【λ 必须几何递增，不能直接上大 λ】
//      罚项沿测地线的有效曲率 ≈ λ(d_tan/d)² ⇒ 最优步长 ≈ 1/λ，
//      迭代收缩 d_{k+1} ≈ (1−1/λ)d_k ⇒ 从 d=2.43 走到 0.026 需 n ≈ λ·ln(d0/ε) 步。
//      实测 λ=1e6 ⇒ n ≈ 1.3e7 步，迭代预算内走不到。
//      ⇒ λ 从 λ* 开始 ×2 递增，小 λ 阶段自由靠近、大 λ 只小幅收尾。
//
//  三、用法
//  ------------------------------------------------------------------
//      var r = Lmgd.GuidedAscent(a0, target, scale, j1, j2, en1);
//      // r.anchor / r.lambda / r.g / r.rounds / r.ok
//
// =====================================================================


using Lmgd;
using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using Random = System.Random;
public static class LmgdBridge
{
    public static V3 ToV3(Vector3 v) => new V3(v.x, v.y, v.z);
    public static Vector3 ToUnity(V3 v) => new Vector3((float)v.X, (float)v.Y, (float)v.Z);

    // 你的 Vss 产出的 inter1/inter2 直接传进来
    public static GuidedResult RunWithTarget(Vector3 a0, Vector3 target,
                                             double scale,double en1,
                                             Vector3 q1, Vector3 q2)
    {
        return Lmgdmain.GuidedAscent(ToV3(a0), ToV3(target), scale,en1,
                                 ToV3(q1), ToV3(q2));
    }

    public static GuidedResult RunVote(Vector3 a0, double scale,
                                       Vector3 q1, Vector3 q2,
                                       double en1, double en2)
    {
        return Lmgdmain.GuidedAscent(ToV3(a0), scale,
                                 ToV3(q1), ToV3(q2), en1, en2);
    }
}
namespace Lmgd
{
    // =================================================================
    //  0. 三维向量（double）
    // =================================================================
    public struct V3
    {
        public double X, Y, Z;
        public V3(double x, double y, double z) { X = x; Y = y; Z = z; }

        public static readonly V3 Zero = new V3(0, 0, 0);
        public static readonly V3 Ex = new V3(1, 0, 0);
        public static readonly V3 Ey = new V3(0, 1, 0);
        public static readonly V3 Ez = new V3(0, 0, 1);

        public static V3 operator +(V3 a, V3 b) => new V3(a.X + b.X, a.Y + b.Y, a.Z + b.Z);
        public static V3 operator -(V3 a, V3 b) => new V3(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
        public static V3 operator -(V3 a) => new V3(-a.X, -a.Y, -a.Z);
        public static V3 operator *(V3 a, double s) => new V3(a.X * s, a.Y * s, a.Z * s);
        public static V3 operator *(double s, V3 a) => new V3(a.X * s, a.Y * s, a.Z * s);

        public double Norm => Math.Sqrt(X * X + Y * Y + Z * Z);
        public double SqrNorm => X * X + Y * Y + Z * Z;

        public static double Dot(V3 a, V3 b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        public static V3 Cross(V3 a, V3 b) => new V3(
            a.Y * b.Z - a.Z * b.Y,
            a.Z * b.X - a.X * b.Z,
            a.X * b.Y - a.Y * b.X);

        public V3 Unit()
        {
            double n = Norm;
            return n > 1e-300 ? new V3(X / n, Y / n, Z / n) : Zero;
        }

        /// <summary>去掉沿 nUnit 的分量（= 球面切向投影）</summary>
        public static V3 Reject(V3 a, V3 nUnit) => a - nUnit * Dot(a, nUnit);

        public static double Angle(V3 a, V3 b)
        {
            double c = Dot(a.Unit(), b.Unit());
            return Math.Acos(Math.Max(-1.0, Math.Min(1.0, c)));
        }

        public override string ToString() =>
            string.Format("({0:F6}, {1:F6}, {2:F6})", X, Y, Z);
    }

    // =================================================================
    //  1. 抛物线弧
    // =================================================================
    public struct Arc
    {
        public V3 E1, E2;
        public double L, Z, VA, VB, Alpha, Beta, Gamma, K, Energy;
        public bool Ok;
    }

    public static class ArcMath
    {
        public const double Eps = 1e-12;
        public const double DetEps = 1e-15;

        public static bool IsFinite(double x) => !double.IsNaN(x) && !double.IsInfinity(x);

        /// <summary>由 (anchor, j1, j2) 三点定弧；anchor 只提供轴向 â = anchor/|anchor|</summary>
        public static Arc Make(V3 anchor, V3 q1, V3 q2)
        {
            var a = new Arc(); a.Ok = false;
            double na = anchor.Norm;
            if (na < Eps) return a;
            V3 e1 = anchor * (1.0 / na);
            V3 d = q2 - q1;
            V3 perp = V3.Reject(d, e1);
            double ne = perp.Norm;
            if (ne < Eps) return a;
            V3 e2 = perp * (1.0 / ne);

            double vA = V3.Dot(q1, e2);
            double vB = V3.Dot(q2, e2);
            double Z = 0.5 * Math.Abs(vB - vA);
            if (Z < Eps) return a;

            double cA = V3.Dot(q1, e1);
            double cB = V3.Dot(q2, e1);
            double gamma = na;
            double det = vA * vA * vB - vB * vB * vA;
            if (Math.Abs(det) < DetEps) return a;

            double r1 = cA - gamma, r2 = cB - gamma;
            double alpha = (r1 * vB - r2 * vA) / det;
            double beta = (vA * vA * r2 - vB * vB * r1) / det;
            double k = 2.0 * Z * Z * alpha;

            a.E1 = e1; a.E2 = e2; a.L = na; a.Z = Z; a.VA = vA; a.VB = vB;
            a.Alpha = alpha; a.Beta = beta; a.Gamma = gamma; a.K = k;
            a.Energy = BendEnergy(k, vA, vB);
            a.Ok = true;
            return a;
        }

        static double AntiDeriv(double k, double v)
        {
            double k2 = k * k;
            double t = 1.0 + k2 * v * v;
            return k2 * v * (3.0 + 2.0 * k2 * v * v) / (3.0 * t * Math.Sqrt(t));
        }

        public static double BendEnergy(double k, double v0, double v1)
        {
            if (!IsFinite(k)) return double.PositiveInfinity;
            if (v1 < v0) { double t = v0; v0 = v1; v1 = t; }
            double e = AntiDeriv(k, v1) - AntiDeriv(k, v0);
            return IsFinite(e) ? e : double.PositiveInfinity;
        }

        /// <summary>κ(θ) = k/(1+k²θ²)^{3/2}</summary>
        public static double Kappa(Arc a, double v)
        {
            double t = 1.0 + a.K * a.K * v * v;
            return a.K / (t * Math.Sqrt(t));
        }
    }

    // =================================================================
    //  2. 条件场势 U_cond
    // =================================================================
    public sealed class CondField
    {
        public V3 Q1, Q2;
        public double Scale;
        public double en1;
        public double ZMin = 1e-3;
        // ── 可行性的第二条判据：两种形式，二选一（UseTForm 决定用哪个）──
        //
        //  形式 A（旧形，现行）：|k| ≥ KMin，带量纲（k = 2Z²α，量纲 1/长度）
        //  形式 B        ：t = |k|·Z ≥ TMin，无量纲
        //
        //  实测（py 侧检查 17，pwx_kmin_scan.py）：
        //   · KMin = 1e-2 时下降终点的 t = 1.07~1.20e-04（t/TMin 的 0.0022 倍）
        //     —— 比形状下限低约 450 倍，就是"针状弧"退化谷。
        //   · KMin 调到 2.0 时 4/4 终点的 t ≥ 0.05，可用。
        //   · 但形式 A 的可用带被两头卡死：[1.15, 2.23)
        //       下界：Kmin·Z_终点 ≥ 0.05 ⇒ Kmin ≥ 0.05/0.0437 ≈ 1.15
        //       上界：a0 自身的 |k| = 2.226 ⇒ Kmin 再大 a0 就不可行
        //             （target 的 |k| 只有 3.688）
        //     ⇒ 带内选值可行，但两端都是巧合，且随 Scale / 几何漂移。
        //   · 形式 B 无此问题：t 无量纲、下界有保证，且严格强于 A
        //     （A 放行的 24.06% 随机点被 B 拦掉）。
        //
        //  切换：UseTForm = true 即回到形式 B（只改这一个布尔）。
        public bool UseTForm = false;
        public double KMin = 2.0;    // 形式 A 的阈值（旧形，现行）
        // KMin 取值依据（py 检查 18，60 seed 实测，只统计"真的发生了下降"的起点）：
        //   1.0 ⇒ 23/32 终点满足 t ≥ 0.05（最低 Z_终点 = 0.0259，需要 0.05）  **不恒有效**
        //   1.5 ⇒ 25/25（最低 Z_终点 = 0.0435，需要 0.0333）  样本内通过，余量仅 1.31×
        //   2.0 ⇒ 22/22（最低 Z_终点 = 0.0510，需要 0.0250）  **余量 2.04×**
        //   2.5 ⇒ 20/20，但 a0 的 |k| = 2.2255 < 2.5 ⇒ a0 自己不可行，**不可用**
        // 硬上界：Kmin ≤ min(|k|_a0, |k|_target) = min(2.2255, 3.6882)
        // 临界下界：Kmin ≥ 0.05/Z_终点 ≈ 0.05/0.0259 ≈ 1.93
        // ⇒ 可用带 [1.93, 2.23)，KMin = 2.0 取在其中，两端各留 ~4% / 11% 余量。
        /// <summary>
        /// 形式 B 的阈值：无量纲形状门槛 t = |k|·Z = 2L/Z（L = 拱高，Z = 半弦长）。
        /// 正常弧 t ≈ 0.33~0.51；退化 t ≈ 7e-4。取 0.05 留 6~10 倍余量。
        /// </summary>
        public double TMin = 0.05;
        // 障碍权重必须【相对】于参考能量量级，否则会把目标函数压平
        // （实测：绝对权重 1.0 + 参考能量 0.7 ⇒ 障碍恒为 4.0，k 精确卡在旧的 KMin）
        public double BarrierW = 0.05;
        double _eref = 1.0;

        /// <summary>
        /// ★★ 可行性阈值是【外露参数】，也是【可训练输入】接口 ★★
        ///
        ///   三个参数都是 public 字段，构造时可传、构造后可改（SetThreshold）：
        ///     KMin        形式 A 的阈值：第二条判据 = |k| ≥ KMin        （带量纲）
        ///     TMin        形式 B 的阈值：第二条判据 = |k|·Z ≥ TMin      （无量纲）
        ///     UseTForm    选哪一个形式（false = A，true = B）
        ///     ZMin/BarrierW  另两个可调项（Z 的下界、障碍权重），同样外露
        ///
        ///   统一出口是 SecondRatio(arc) = 「相对余量比」：≥ 1 可行，= 1 在边界上。
        ///   Feasible / Margin / BarrierValue 全部由它派生 ⇒ 改阈值只有一处生效。
        ///
        ///   训练用法（两种都支持）：
        ///     ① 每个样本一个场：new CondField(q1, q2, scale, en1, kmin:…, useTForm:…)
        ///     ② 同一个场改阈值：cf.SetThreshold(kmin: 1.37);
        ///
        ///   可微性：SecondRatio / Margin / BarrierValue / Ucond 对 KMin/TMin 连续可导
        ///   （∂ratio/∂KMin = −|k|/KMin²）⇒ 可直接做梯度训练；
        ///   Feasible() 是硬布尔，不可导，只用于判定/筛选。
        ///   阈值被训练到 ≤ 0 时 SecondRatio 返回 +∞（= 判据关闭），不会 inf/nan 反传。
        /// </summary>
        public CondField(V3 q1, V3 q2, double scale,double en1,
                         double? kmin = null, double? tmin = null, bool? useTForm = null,
                         double? zmin = null, double? bw = null)
        {
            Q1 = q1; Q2 = q2; Scale = scale; this.en1 = en1;
            if (zmin.HasValue) ZMin = zmin.Value;
            if (kmin.HasValue) KMin = kmin.Value;
            if (tmin.HasValue) TMin = tmin.Value;
            if (useTForm.HasValue) UseTForm = useTForm.Value;
            if (bw.HasValue) BarrierW = bw.Value;
            Calibrate();
        }

        /// <summary>训练接口：就地改阈值（外露参数 / 可训练输入）</summary>
        public CondField SetThreshold(double? kmin = null, double? tmin = null, bool? useTForm = null)
        {
            if (kmin.HasValue) KMin = kmin.Value;
            if (tmin.HasValue) TMin = tmin.Value;
            if (useTForm.HasValue) UseTForm = useTForm.Value;
            return this;
        }

        /// <summary>当前阈值 + 由它导出的形状下界（供训练侧记录、裁剪、调度）</summary>
        public string ThresholdInfo()
        {
            if (UseTForm)
                return string.Format("形式 B: t=|k|·Z ≥ TMin = {0:G6}（无量纲）", TMin);
            return string.Format("形式 A: |k| ≥ KMin = {0:G6}（带量纲；隐含 t 下界 = KMin·ZMin = {1:G6}）",
                                 KMin, KMin * ZMin);
        }

        /// <summary>标定参考能量量级</summary>
        public void Calibrate()
        {
            V3 probe = (Q1 + Q2).Unit() * Scale;
            Arc a = Make(probe);
            double e = a.Ok ? a.Energy : 1.0;
            _eref = (ArcMath.IsFinite(e) && e > 1e-12) ? e : 1.0;
        }

        public Arc Make(V3 a) => ArcMath.Make(a, Q1, Q2);

        /// <summary>
        /// 障碍核：x ≥ 1（可行）→ 0；x ≤ 0（深度越界）→ 1；中间用 smoothstep 的补。
        ///
        /// ⚠ 修复记录（形状，与 py 侧同一处）：此前是 `9x² − 2x³`（在 [0,1) 上从 0
        /// 单调升到 7，而 x ≥ 1 时跳回 0）。两个后果，都有实测：
        ///   (a) ∂bar/∂x > 0 ⇒ 最小化 barrier 会把点推向更深的不可行区，没有恢复力
        ///       （py 检查 5：5/5 个不可行点 ⟨ĝ_barrier, ĝ_margin⟩ = +1.00000）。
        ///   (b) 边界 48.98 → 0 的断崖 ⇒ 有限差分探针跨边界时 |∇U_cond| 被放大
        ///       4.807e6 倍（py 检查 9），AscentWithFixedLambda 一步都走不动。
        /// 现改为 `1 − (3x² − 2x³)`：x→1⁻ 时 Bar→0 且 Bar′→0，跨边界不再有虚假梯度。
        /// 旧式保留以便回退：`return 9.0 * x * x - 2.0 * x * x * x;`
        /// </summary>
        static double Bar(double x)
        {
            if (x >= 1.0) return 0.0;
            if (x <= 0.0) return 1.0;
            return 1.0 - x * x * (3.0 - 2.0 * x);
        }

        /// <summary>
        /// 退化障碍：良态 = 0，趋近退化面 → 1。
        ///
        /// ⚠ 修复记录（与 py 侧同一处错）：此前写的是
        ///     b1 = 1.0 − Bar(Z/ZMin);  b2 = 1.0 − Bar(|k|/KMin);
        /// 而 Bar() 在良态返回 0 ⇒ 1−0 = 1 ⇒ 良态处 barrier = (1+1)² = 4（最大值），
        /// 退化处反而趋于 0。极性反了 ⇒ 障碍变成"把解推向退化面"的反向助推器。
        /// 实测后果：A0 与 TARGET 的障碍项恒为 4.0；下降终点全部停在
        /// |k|/KMin = 1.06~1.30（贴着可行边界）。正确极性就是直接用 Bar()。
        ///
        /// ⚠ 修复记录 2（第二判据）：见字段区 UseTForm 的说明。两种形式：
        ///   形式 A（现行）：b2 用 |k|/KMin，KMin = 2.0
        ///   形式 B        ：b2 用 t/TMin，t = |k|·Z，TMin = 0.05（无量纲、严格更强）
        /// 形式 A 的可用带只有 [1.15, 2.23)（下界取决于下降停在哪、上界是 a0 自身的 |k|）。
        ///
        /// ⚠ 修复记录 3（形状）：Bar() 本身从 9x²−2x³ 换成 1−(3x²−2x³)，
        /// 见 Bar() 的注释（边界断崖 ⇒ 有限差分梯度被放大 4.8e6 倍）。
        /// </summary>
        public double BarrierValue(Arc arc)
        {
            double b1 = Bar(arc.Z / ZMin);               // 良态 → 0；Z→ZMin → 1
            double r2 = SecondRatio(arc);                // = +∞ 表示该判据被关掉
            double b2 = double.IsPositiveInfinity(r2) ? 0.0 : Bar(r2);
            double b = b1 + b2;
            return b * b;
        }

        /// <summary>
        /// 第二条判据的「相对余量比」：≥ 1 可行，= 1 在边界上。
        ///
        /// 这是阈值 KMin / TMin 的【唯一出口】—— Feasible / Margin / BarrierValue 都由它派生。
        ///
        /// ⚠ 阈值 ≤ 0 时返回 +∞（= 该判据被关掉）。这是为"可训练输入"准备的：
        /// 训练中阈值可能被推到 0 或负数，直接做除法会得到 inf/nan 把梯度毁掉。
        /// </summary>
        public double SecondRatio(Arc arc)
        {
            double thr, val;
            if (UseTForm) { thr = TMin; val = Math.Abs(arc.K) * arc.Z; }
            else { thr = KMin; val = Math.Abs(arc.K); }
            if (!(thr > 0.0)) return double.PositiveInfinity;
            return val / thr;
        }

        /// <summary>U_cond(a) = E₂(a) + 相对障碍。处处有限 ⇒ 梯度处处可用。</summary>
        public double Ucond(V3 a)
        {
            Arc arc = Make(a);
            if (!arc.Ok) return 1e12;
            if (!ArcMath.IsFinite(arc.Energy)) return 1e12;
            return arc.Energy + BarrierW * _eref * BarrierValue(arc);
        }

        /// <summary>不含障碍的原始能量（报告用）</summary>
        public double UcondRaw(V3 a)
        {
            Arc arc = Make(a);
            return arc.Ok ? arc.Energy : double.PositiveInfinity;
        }

        /// <summary>可行性（报告用，不参与优化）</summary>
        public bool Feasible(V3 a, out Arc arc)
        {
            arc = Make(a);
            return arc.Ok && arc.Z >= ZMin && SecondRatio(arc) >= 1.0;
        }

        /// <summary>可行余量 m = min(Z/ZMin − 1, 第二判据余量)：≥0 可行，&lt;0 不可行。</summary>
        public double Margin(Arc arc) => Min(arc.Z / ZMin - 1.0, SecondRatio(arc) - 1.0);

        static double Min(double x, double y) => x < y ? x : y;
    }

    // =================================================================
    //  3. 球面微分工具
    // =================================================================
    public static class Sphere
    {
        public static void TangentBasis(V3 a, out V3 t1, out V3 t2)
        {
            V3 u = a.Unit();
            V3 seed = Math.Abs(u.X) < 0.9 ? V3.Ex : V3.Ey;
            t1 = V3.Cross(u, seed).Unit();
            if (t1.SqrNorm < 1e-24) t1 = V3.Cross(u, V3.Ez).Unit();
            t2 = V3.Cross(u, t1).Unit();
        }

        /// <summary>exp_â(s·ĝ)，落在 |a| = scale 上</summary>
        public static V3 Geodesic(V3 a, V3 ghat, double s, double scale)
        {
            V3 u = a.Unit();
            V3 g = V3.Reject(ghat, u).Unit();
            return (u * Math.Cos(s) + g * Math.Sin(s)) * scale;
        }

        /// <summary>
        /// 切平面梯度（中心差分）。
        /// 结论 (A)：必须是切向 —— 法向分量不做功。
        /// 注意：这个函数只用于 U_cond；含大 λ 罚项的总损失必须拆开算（结论 F）。
        /// </summary>
        public static void Grad(Func<V3, double> f, V3 a, double scale,
                                out double g1, out double g2, out V3 t1, out V3 t2)
        {
            TangentBasis(a, out t1, out t2);
            V3 u = a.Unit();
            const double h = 1e-6;
            g1 = (f((u + t1 * h).Unit() * scale) - f((u - t1 * h).Unit() * scale)) / (2 * h);
            g2 = (f((u + t2 * h).Unit() * scale) - f((u - t2 * h).Unit() * scale)) / (2 * h);
            if (!ArcMath.IsFinite(g1)) g1 = 0.0;
            if (!ArcMath.IsFinite(g2)) g2 = 0.0;
        }

        /// <summary>
        /// 结论 (F)：总损失的切平面梯度 = 数值∇U_cond + 解析∇(λ·½|a−t|²)
        /// 罚项的切向梯度：λ·(a−target)_⊥（严格解析，不受 λ 量级影响）
        /// </summary>
        public static V3 GradTotal(CondField cf, V3 a, V3 target, double lam,
                                   out V3 t1, out V3 t2)
        {
            double g1, g2;
            Grad(cf.Ucond, a, cf.Scale, out g1, out g2, out t1, out t2);
            V3 gU = t1 * g1 + t2 * g2;
            V3 u = a.Unit();
            V3 gPen = V3.Reject(a - target, u) * lam;   // 解析
            return gU + gPen;
        }

        /// <summary>切平面 2x2 Hessian（报告条件数用）</summary>
        public static void Hess(Func<V3, double> f, V3 a, double scale,
                                out double h11, out double h12, out double h22)
        {
            TangentBasis(a, out V3 t1, out V3 t2);
            V3 u = a.Unit();
            const double e = 1e-4;
            double fpp = f((u + t1 * e + t2 * e).Unit() * scale);
            double fpm = f((u + t1 * e - t2 * e).Unit() * scale);
            double fmp = f((u - t1 * e + t2 * e).Unit() * scale);
            double fmm = f((u - t1 * e - t2 * e).Unit() * scale);
            double faa = f((u + t1 * e).Unit() * scale) + f((u - t1 * e).Unit() * scale);
            double fbb = f((u + t2 * e).Unit() * scale) + f((u - t2 * e).Unit() * scale);
            double f00 = f(u * scale);
            h11 = (faa - 2 * f00) / (e * e);
            h22 = (fbb - 2 * f00) / (e * e);
            h12 = (fpp - fpm - fmp + fmm) / (4 * e * e);
        }

        /// <summary>
        /// 沿 ĝ 步长。三级：
        ///   ① 解析估计 s ≈ ⟨target−a, ĝ⟩/(1+λ)  —— λ 大时最优步长 ~1/λ（结论 G），
        ///      网格扫描分辨不出来，必须有这一级
        ///   ② FirstLocalMin（只找第一个极小）
        ///   ③ 比例步兜底
        /// </summary>
        public static double StepSize(Func<V3, double> f, V3 a, V3 ghat, double scale,
                                      double hCap, double lam, V3 target)
        {
            if (lam > 0)
            {
                double alpha = V3.Dot(target - a, ghat);
                double s1 = alpha / (1.0 + lam);
                if (ArcMath.IsFinite(s1) && s1 > 0 && s1 <= hCap)
                {
                    double e0 = f(a);
                    double e1 = f(Geodesic(a, ghat, s1, scale));
                    if (ArcMath.IsFinite(e1) && e1 < e0) return s1;
                }
            }
            double s2 = FirstLocalMin(f, a, ghat, scale, hCap);
            if (ArcMath.IsFinite(s2) && s2 > 0) return s2;
            double dNow = (a - target).Norm;
            return Math.Min(hCap, Math.Max(dNow / (1.0 + lam), 1e-9));
        }

        /// <summary>
        /// 沿 ĝ 的【第一个】局部极小步长（不找全局）。
        /// 必须"第一个"：E 的下确界在远处（退化谷那条直线），全局搜必被拉过去。
        /// </summary>
        public static double FirstLocalMin(Func<V3, double> f, V3 a, V3 ghat,
                                           double scale, double hCap, int nScan = 201)
        {
            if (hCap <= 0) return double.NaN;
            double prev2 = f(a);
            double prev1 = f(Geodesic(a, ghat, hCap / nScan, scale));
            for (int i = 2; i <= nScan; i++)
            {
                double s = hCap * i / nScan;
                double cur = f(Geodesic(a, ghat, s, scale));
                if (ArcMath.IsFinite(prev1) && prev1 <= prev2 && prev1 <= cur)
                {
                    double lo = hCap * (i - 2) / nScan, hi = s;
                    for (int it = 0; it < 60; it++)
                    {
                        double m1 = lo + 0.382 * (hi - lo);
                        double m2 = lo + 0.618 * (hi - lo);
                        if (f(Geodesic(a, ghat, m1, scale)) < f(Geodesic(a, ghat, m2, scale)))
                            hi = m2;
                        else
                            lo = m1;
                    }
                    return 0.5 * (lo + hi);
                }
                prev2 = prev1; prev1 = cur;
            }
            return double.NaN;
        }
    }

    // =================================================================
    //  4. 结果与主算法
    // =================================================================
    // =================================================================
    //  N 段架构：Plan / StageConfig / AscentSegment / Solve
    //
    //  设计要点：Solve 对任意段数工作，单段就是 Stages.Count == 1。
    //  以后加中间点、加预算分配、多阶段约束，都只构造不同的 Plan，
    //  不动 Solve。中间点与预算分配由【外层优化器】决定，Solve 只负责执行。
    //
    //  ⚠ 一处对参考实现的偏离：预算只累加【能量增量】，不累加 |ΔE|。
    //    实测能量剖面上存在尖峰（E 会先升后降），若把 |ΔE| 累加，
    //    尖峰处会瞬间吃光预算、整段提前中断。
    // =================================================================

    /// <summary>一段的配置</summary>
    public struct StageConfig
    {
        public double Lambda;   // 该段的广度强度（0 ⇒ 纯地形下降）
        public double Budget;   // 该段的能量预算（PositiveInfinity ⇒ 不限）
    }

    /// <summary>路径规划问题：起点、终点、总预算、中间点、每段配置</summary>
    public struct Plan
    {
        public V3 Start;
        public V3 Target;
        public double TotalBudget;
        public List<V3> Waypoints;        // 中间点，可为空（单段）
        public List<StageConfig> Stages;  // 每段配置；Count 必须 = 节点数 − 1
    }

    /// <summary>单段执行结果（含走过的路径 + 累计消耗）</summary>
    public struct AscentSegment
    {
        public bool Ok;
        public V3 Anchor;                 // 本段终点
        public List<V3> Path;             // 本段走过的锚点（含起点）
        public List<double> Cumulative;   // 每步后的【段内】累计消耗
        public double EnergyUsed;         // 段内消耗（只累加能量增量）
        public double EnergyNet;          // 段内净能量变化（末 − 首）
        public int Steps;
        public string Note;
    }

    /// <summary>整条路径的执行结果</summary>
    public struct PlanResult
    {
        public bool Feasible;
        public List<V3> Path;
        public List<double> Cumulative;   // 全程累计消耗
        public double EnergyUsed;
        public int StagesSolved;          // 【完全】到达自己目标的段数（seg.Ok）
        public int StagesAdvanced;        // 【跑过】的段数（含只走了一部分就停的）
        public string Note;

        // ── 段间诊断（每段一行；用于验证「N 段是否起作用」）──
        public List<double> StageLambda;     // 该段用的 λ
        public List<double> StageResidual;   // 该段结束时 |a_k − plan.Target|
        public List<double> StageUcond;      // 该段结束时 U_cond
        public List<int> StageSteps;         // 该段内层步数
        public List<double> StageBudget;     // 该段分到的预算
    }

    public struct GuidedResult
    {
        public bool Ok;
        public V3 Anchor;
        public double Lambda;       // 最终用的 λ
        public double LambdaStar;   // 阈值（起点 λ）
        public double G;            // ½|a−target|²
        public double Residual;     // |a−target|
        public double Ucond;
        public bool Feasible;
        public int Rounds;
        public int InnerIters;
        public List<double> LambdaSeq;
        public string Note;
    }
    public static class LevelSet
    {
        /// <summary>
        /// 提取一条等值线：随机撒种子 → 沿 u × ∇U 追踪（该方向 ∇U·d = 0）。
        /// E 不在值域时返回空列表。
        /// </summary>
        public static List<V3> Extract(CondField cf, double E,
                                       int nSeed = 500, int steps = 500,
                                       double h = 0.02, int rngSeed = 12345)
        {
            var rng = new Random(rngSeed);

            // 1. 找种子：UcondRaw 最接近 E 的可行点
            V3 seedA = V3.Zero;
            double bestDiff = double.MaxValue;
            for (int i = 0; i < nSeed; i++)
            {
                V3 a = RandUnit(rng) * cf.Scale;
                Arc arc; if (!cf.Feasible(a, out arc)) continue;
                double u1 = cf.UcondRaw(a);
                if (!ArcMath.IsFinite(u1)) continue;
                double diff = Math.Abs(u1 - E);
                if (diff < bestDiff) { bestDiff = diff; seedA = a; }
            }
            if (bestDiff > 0.1 * Math.Abs(E) + 1e-3)
                return new List<V3>();

            // 2. 沿等值线追踪（闭合曲线）
            var path = new List<V3> { seedA };
            V3 u = seedA.Unit();
            for (int i = 0; i < steps; i++)
            {
                double g1, g2; V3 t1, t2;
                Sphere.Grad(cf.UcondRaw, u * cf.Scale, cf.Scale,
                            out g1, out g2, out t1, out t2);
                V3 g = t1 * g1 + t2 * g2;
                if (g.Norm < 1e-10) break;

                // 等值线方向 = u × ∇U（切平面内，垂直于梯度）
                V3 ghat = V3.Cross(u, g).Unit();

                u = Sphere.Geodesic(u * cf.Scale, ghat, h, cf.Scale).Unit();
                path.Add(u * cf.Scale);

                // 闭合检测
                if (i > 5 && (u * cf.Scale - seedA).Norm < 0.5 * h) break;
            }
            return path;
        }

        /// <summary>在一条路径上找离 a 最近的点（欧氏距离）。</summary>
        public static V3 NearestOnPath(V3 a, List<V3> path)
        {
            if (path == null || path.Count == 0) return a;
            V3 best = path[0];
            double bestD = (a - path[0]).SqrNorm;
            for (int i = 1; i < path.Count; i++)
            {
                double d = (a - path[i]).SqrNorm;
                if (d < bestD) { bestD = d; best = path[i]; }
            }
            return best;
        }

        static V3 RandUnit(Random r)
        {
            double x, y, z, m;
            do
            {
                x = r.NextDouble() * 2 - 1;
                y = r.NextDouble() * 2 - 1;
                z = r.NextDouble() * 2 - 1;
                m = Math.Sqrt(x * x + y * y + z * z);
            } while (m < 1e-3);
            return new V3(x / m, y / m, z / m);
        }
    }

    // =================================================================
    //  5. 投票（v3 新增）
    //
    //  三合一：球面 Fermat 点 —— 到三个给定点测地距离之和最小的点。
    //  用于把 C1/C2/C3 上的三个最近点合并成一个 target。
    // =================================================================
    public static class Vote
    {
        /// <summary>
        /// 球面 Fermat 点（三合一）。初值 = normalize(p1+p2+p3)，切平面梯度下降精修。
        /// </summary>
        public static V3 SphereFermat(V3 p1, V3 p2, V3 p3, double scale, int iters = 80)
        {
            V3 u1 = p1.Unit(), u2 = p2.Unit(), u3 = p3.Unit();
            V3 q = (u1 + u2 + u3).Unit();
            if (q.SqrNorm < 1e-20) return p1;   // 三点近似对径，退化

            Func<V3, double> F = x =>
            {
                V3 xu = x.Unit();
                return (xu - u1).Norm + (xu - u2).Norm + (xu - u3).Norm;
            };

            double cur = F(q * scale);
            double h = 0.1;
            for (int it = 0; it < iters; it++)
            {
                double g1, g2; V3 t1, t2;
                Sphere.Grad(F, q * scale, scale, out g1, out g2, out t1, out t2);
                V3 g = t1 * g1 + t2 * g2;
                if (g.Norm < 1e-12) break;
                V3 ghat = -g.Unit();

                bool ok = false;
                double st = h;
                for (int k = 0; k < 30; k++)
                {
                    V3 cand = Sphere.Geodesic(q * scale, ghat, st, scale).Unit();
                    double e = F(cand * scale);
                    if (ArcMath.IsFinite(e) && e < cur)
                    { q = cand; cur = e; h = st; ok = true; break; }
                    st *= 0.5;
                }
                if (!ok) break;
            }
            return q * scale;
        }

        /// <summary>
        /// 对一个起点 a，在三条等值线上各取最近点 p1,p2,p3，三合一得到 target。
        /// lines 不足 3 条或任一条为空时返回 a。
        /// </summary>
        public static V3 VoteTarget(V3 a, List<List<V3>> lines, double scale)
        {
            if (lines == null || lines.Count < 3) return a;
            if (lines[0].Count == 0 || lines[1].Count == 0 || lines[2].Count == 0) return a;

            V3 p1 = LevelSet.NearestOnPath(a, lines[0]);
            V3 p2 = LevelSet.NearestOnPath(a, lines[1]);
            V3 p3 = LevelSet.NearestOnPath(a, lines[2]);
            return SphereFermat(p1, p2, p3, scale);
        }
    }
    public static class Lmgdmain
    {
        // ---- 安全阈值（不是性能旋钮）----
        public const double HCap = 1.2;        // 步长上界：实测尖峰在 s≈1.31/1.83
        public const double GradTol = 1e-14;   // 内层梯度停机
        public const int InnerIters = 800;     // 内层次数
        public const int MaxOuter = 30;        // 外层 λ 递增次数
        public const double Rho = 3.0;         // λ ← ρλ（结论 D）
        public const double DescentItersD = 4000;
        public const int DescentIters = 4000;

        // =================================================================
        //  随机撒点 + 可行性筛选：为内层上升找起点池
        //
        //  为什么需要：内层上升是局部方法。实测单纯从 a0 起步时，
        //  λ 一过 ~100 就停在 g=0.19 不再下降，再加大 λ 反而跳到 g=3.25
        //  （内层 800 次打满）—— 不是梯度算错，是【起点依赖】。
        //  惩罚项 λ·½|a−t|² 的正确洼地往往就在 target 附近，
        //  撒点能直接落进去，而单点起步落不进去。
        //
        //  筛选条件（结论 E）：Z ≥ ZMin 且 t = |k|·Z ≥ TMin（非退化，无量纲）
        //
        //  ★★ 起点规则（定稿）：**可行点里按 |a − target| 取最近，就这一条。**
        //     候选 = 通过 cf.Feasible 的点；起点 = 其中 |a − target| 最小的 keep 个。
        //
        //  规则里【没有】什么（都是刻意不加的）：
        //    · 不加 ρ 门槛；不加 U_cond 上限；不要求起点落在与 target 相同的能量区
        //      （不需要跨区，也不需要"对应"）；排序键不依赖 λ。
        //
        //  实测依据（py 侧 log 11.19，pwx_start_select.py）：
        //    · 末点与"选哪个最近点"无关：最近 TOP-8 各跑完整 λ 序列，
        //      末点 Ucond 逐位相同 3.062506，|a−t| 只在 8.8157e-4 ~ 8.8169e-4。
        //    · 首轮结果与起点距离也无关（Spearman +0.024）；步数只弱相关（+0.52，±7%）。
        //    · 选出来的点必然非退化（新判据下池里 t < 0.05 的点数为 0，
        //      实测最近点 t = 0.48~0.70）。
        //    · 最近点的 Ucond 通常 2.80~3.78（target 是 3.0664），但不保证：
        //      25 个样本里有 1 个是 26.4453。不影响正确性 —— 上升本来就会把 U 降下来。
        //    · "起点就在 target 附近"兑现不了：nSample=300 时 |a−t| ≤ 0.10 的点通常
        //      只有 0~1 个；nSample=10000 才有 14~19 个。池大小只是"起点能多近"的旋钮。
        //
        //  为什么"取最近"而不是"取最优"：所有对照都表明末点对起点选择不敏感
        //  （AscentMultiStart 是 max{暖启动臂, 撒点臂} 取 total 最小），
        //  规则的价值在【确定、可复现、必然非退化】，不在"更优"。
        // =================================================================
        public struct StartCandidate
        {
            public V3 A;
            public double Ucond;
            public double G;
            public double Total;
            public double Z, K;
        }

        public static List<StartCandidate> SampleStarts(CondField cf, V3 target, double lam,
                                                        int nSample = 300, int seed = 12345,
                                                        int keep = 4)
        {
            var rng = new Random(seed);
            var list = new List<StartCandidate>();
            for (int i = 0; i < nSample; i++)
            {
                V3 a = RandUnit(rng) * cf.Scale;
                Arc arc;
                if (!cf.Feasible(a, out arc)) continue;          // 可行性筛选
                double d = (a - target).Norm;
                double g = 0.5 * d * d;
                double u = cf.Ucond(a);
                if (!ArcMath.IsFinite(u)) continue;
                list.Add(new StartCandidate
                {
                    A = a, Ucond = u, G = g, Total = u + lam * g, Z = arc.Z, K = arc.K
                });
            }
            list.Sort((p, q) => p.G.CompareTo(q.G));   // G = ½|a−target|² ⇒ 按最近排序
            if (list.Count > keep) list.RemoveRange(keep, list.Count - keep);
            return list;
        }

        // =================================================================
        //  结论 (C)：阈值 = 切向力之比
        // =================================================================
        public static double ThresholdLambda(CondField cf, V3 a0, V3 target)
        {
            V3 u = a0.Unit();
            double g1, g2; V3 t1, t2;
            Sphere.Grad(cf.Ucond, a0, cf.Scale, out g1, out g2, out t1, out t2);
            double nU = Math.Sqrt(g1 * g1 + g2 * g2);          // 切向 |∇U_cond|
            V3 diffTan = V3.Reject(a0 - target, u);            // 切向指导力方向
            double nD = diffTan.Norm;
            if (nD < 1e-12) return 0.0;
            return nU / nD;
        }

        // =================================================================
        //  阶段 1：地形下降（λ = 0）
        //
        //  ★ 这是【正确性修复】，不是性能优化。
        //    障碍版的终点精确停在可行边界上（当时那条边界是 |k| = KMin，
        //    实测 8 个起点里 7 个都是 k = 1.000e-02，逐位相同），
        //    那里 |∇U_cond| ≈ 5.0e5（近奇异）；
        //    惩罚项压不住 5e5 的地形力，λ 涨到 4e6 仍无效。
        //    过滤版把 |∇U| 降到 1e-3 量级（换 t 判据后实测 |∇U| = 0.02~3.1，
        //    不再有 5e5 的近奇异边界）。
        //    C# 之前靠"每轮撒点"掩盖了这个坏起点，py 没有余量就暴露了。
        //
        //  线搜结构与 py 的 descend_raw 严格一致（否则两边数值不可比）：
        //    - 细扫 nScan=120（步长太粗会过早 break：第一个"能量更低"就被接受）
        //    - 必须出现"能量回升"或"走出可行域"才算拿到右括号；都没有才用 s=HCap
        //    - 拿到括号后黄金分割精修 25 次
        // =================================================================
        public static V3 Descend(CondField cf, V3 a0, int iters = DescentIters,
                                 int nScan = 120)
        {
            V3 u = a0.Unit();
            double cur = cf.UcondRaw(u * cf.Scale);
            if (!ArcMath.IsFinite(cur))
            {
                V3 t1, t2; Sphere.TangentBasis(u, out t1, out t2);
                for (int k = 1; k < 720 && !ArcMath.IsFinite(cur); k++)
                {
                    V3 cand = Sphere.Geodesic(u, t1, 0.01 * k, cf.Scale);
                    double e = cf.UcondRaw(cand);
                    if (ArcMath.IsFinite(e)) { u = cand.Unit(); cur = e; break; }
                }
                if (!ArcMath.IsFinite(cur)) return a0;
            }

            double ds = HCap / nScan;
            for (int it = 0; it < iters; it++)
            {
                // 原始能量的切平面梯度（不含障碍）
                double g1, g2; V3 t1, t2;
                Sphere.Grad(cf.UcondRaw, u * cf.Scale, cf.Scale, out g1, out g2, out t1, out t2);
                double gn = Math.Sqrt(g1 * g1 + g2 * g2);
                if (!ArcMath.IsFinite(gn) || gn < GradTol) break;
                V3 ghat = (-(g1 * t1 + g2 * t2)).Unit();

                double bestS = 0.0, bestE = cur, prevE = cur, hiS = double.NaN;
                for (int j = 1; j <= nScan; j++)
                {
                    double s = ds * j;
                    V3 aTry = Sphere.Geodesic(u, ghat, s, cf.Scale);
                    Arc ar; bool feas = cf.Feasible(aTry, out ar);
                    if (feas)
                    {
                        double e = cf.UcondRaw(aTry);
                        if (ArcMath.IsFinite(e) && e < prevE)
                        {
                            prevE = e; bestS = s; bestE = e;
                        }
                        else if (bestS > 0.0) { hiS = s; break; }   // 能量回升 ⇒ 右括号
                    }
                    else if (bestS > 0.0) { hiS = s; break; }        // 走出可行域 ⇒ 右括号
                    // 还没找到极小就不可行 ⇒ continue（不 break，与 py 一致）
                }
                if (bestS <= 0.0) break;
                if (!ArcMath.IsFinite(hiS)) hiS = HCap;

                double lo = Math.Max(0.0, bestS - ds), hi = hiS;
                for (int it2 = 0; it2 < 25; it2++)
                {
                    double m1 = lo + 0.382 * (hi - lo);
                    double m2 = lo + 0.618 * (hi - lo);
                    V3 a1 = Sphere.Geodesic(u, ghat, m1, cf.Scale);
                    V3 a2 = Sphere.Geodesic(u, ghat, m2, cf.Scale);
                    Arc ar1, ar2;
                    bool f1 = cf.Feasible(a1, out ar1);
                    bool f2 = cf.Feasible(a2, out ar2);
                    double e1 = f1 ? cf.UcondRaw(a1) : double.PositiveInfinity;
                    double e2 = f2 ? cf.UcondRaw(a2) : double.PositiveInfinity;
                    if (e1 < e2) hi = m2; else lo = m1;
                }
                double sOpt = 0.5 * (lo + hi);
                if (sOpt > bestS)
                {
                    V3 aOpt = Sphere.Geodesic(u, ghat, sOpt, cf.Scale);
                    Arc arO; bool fO = cf.Feasible(aOpt, out arO);
                    double eO = fO ? cf.UcondRaw(aOpt) : double.PositiveInfinity;
                    if (ArcMath.IsFinite(eO) && eO < bestE) { bestS = sOpt; bestE = eO; }
                }
                u = Sphere.Geodesic(u, ghat, bestS, cf.Scale).Unit();
                cur = bestE;
            }
            return u * cf.Scale;
        }

        /// <summary>对照实验用：障碍版下降（旧的错误实现，保留仅为 A/B 对比）</summary>
        public static V3 DescendBarrier(CondField cf, V3 a0, int iters = DescentIters)
        {
            V3 u = a0.Unit();
            double cur = cf.Ucond(u * cf.Scale);
            if (!ArcMath.IsFinite(cur)) return a0;
            for (int it = 0; it < iters; it++)
            {
                double g1, g2; V3 t1, t2;
                Sphere.Grad(cf.Ucond, u * cf.Scale, cf.Scale, out g1, out g2, out t1, out t2);
                double gn = Math.Sqrt(g1 * g1 + g2 * g2);
                if (!ArcMath.IsFinite(gn) || gn < GradTol) break;
                V3 ghat = (-(g1 * t1 + g2 * t2)).Unit();
                double s = Sphere.FirstLocalMin(cf.Ucond, u * cf.Scale, ghat, cf.Scale, HCap);
                if (!ArcMath.IsFinite(s) || s <= 0) break;
                V3 next = Sphere.Geodesic(u, ghat, s, cf.Scale);
                double e = cf.Ucond(next);
                if (!(e < cur)) break;
                u = next.Unit(); cur = e;
            }
            return u * cf.Scale;
        }

        static double GnAt(CondField cf, V3 a, bool raw)
        {
            double g1, g2; V3 t1, t2;
            if (raw) Sphere.Grad(cf.UcondRaw, a, cf.Scale, out g1, out g2, out t1, out t2);
            else Sphere.Grad(cf.Ucond, a, cf.Scale, out g1, out g2, out t1, out t2);
            return Math.Sqrt(g1 * g1 + g2 * g2);
        }

        /// <summary>对照实验：同一批起点，障碍版 vs 过滤版</summary>
        public static void SelfTestDescent(Action<string> log)
        {
            var q1 = new V3(0.433826, 0.316259, 0.300386);
            var q2 = new V3(0.124533, 0.297323, 0.375043);
            const double scale = 1.31;
            var cf = new CondField(q1, q2, scale, 20.72552270);
            var rng = new Random(5);
            var a0 = new V3(0.452831, 1.223553, 0.118157).Unit() * scale;
            var tgt = new V3(-0.669970, -1.106430, -0.207493).Unit() * scale;

            log("");
            log("=== 下降对照实验：DescendBarrier(旧) vs Descend(过滤版) ===");
            log(string.Format("    {0,3} {1,12} {2,12} {3,11} {4,11} {5,13} {6,13}",
                "#", "|a-t|障碍", "|a-t|过滤", "Z障碍", "Z过滤", "|gU|障碍", "|gU|过滤"));
            for (int i = 0; i < 6; i++)
            {
                V3 s = (i == 0) ? a0 : RandUnit(rng) * scale;
                V3 ab = DescendBarrier(cf, s);
                V3 af = Descend(cf, s);
                Arc arb, arf;
                cf.Feasible(ab, out arb); cf.Feasible(af, out arf);
                log(string.Format("    {0,3} {1,12:F6} {2,12:F6} {3,11:E3} {4,11:E3} {5,13:E3} {6,13:E3}",
                    i, (ab - tgt).Norm, (af - tgt).Norm, arb.Z, arf.Z,
                    GnAt(cf, ab, false), GnAt(cf, af, true)));
            }
            log("");
            log("    ⇒ 若过滤版的 |gU| 比障碍版小几个数量级 ⇒ 过滤版是正确实现");
        }

        // =================================================================
        //  阶段 2：固定 λ 的上升（结论 F 的拆开梯度 + 回溯线搜）
        // =================================================================
        public static V3 AscentWithFixedLambda(CondField cf, V3 a0, V3 target, double lam,
                                               out int innerUsed)
        {
            return AscentWithFixedLambda(cf, a0, target, lam, out innerUsed, 0);
        }

        public static V3 AscentWithFixedLambda(CondField cf, V3 a0, V3 target, double lam,
                                               out int innerUsed, int itersOverride)
        {
            // 结论 (G)：λ 大时最优步长 ~1/λ ⇒ 收缩因子 (1−1/λ)，
            // 从 d 走到 ε 需要 n ≈ λ·ln(d/ε) 步。
            // 所以内层次数必须随 λ 放大，否则大 λ 轮次会"打满但没收敛"。
            int iters = itersOverride > 0 ? itersOverride : InnerIters;
            if (lam > 1.0)
            {
                double need = 40.0 * lam;                 // 经验：40λ 足够覆盖 ln(d/ε) 的余量
                int cap = (int)Math.Min(Math.Max(need, InnerIters), 2000000.0);
                if (itersOverride <= 0) iters = Math.Max(iters, cap);
            }
            Func<V3, double> total = (x) =>
            {
                double d = (x - target).Norm;
                return cf.Ucond(x) + lam * 0.5 * d * d;
            };

            V3 u = a0.Unit();
            double cur = total(u * cf.Scale);
            innerUsed = 0;
            if (!ArcMath.IsFinite(cur)) return a0;

            for (int it = 0; it < iters; it++)
            {
                V3 aNow = u * cf.Scale;
                V3 t1, t2;
                V3 gTot = Sphere.GradTotal(cf, aNow, target, lam, out t1, out t2);
                double gn = gTot.Norm;
                if (!ArcMath.IsFinite(gn) || gn < GradTol) break;
                V3 ghat = (-gTot).Unit();

                double dNow = (aNow - target).Norm;
                double hcap = HCap;
                if (lam > 0) hcap = Math.Min(hcap, Math.Max(2.0 * dNow, 1e-3));

                double s = Sphere.StepSize(total, aNow, ghat, cf.Scale, hcap, lam, target);

                // 回溯：保证单调下降
                double st = s, ok = 0.0;
                for (int k = 0; k < 60; k++)
                {
                    V3 cand = Sphere.Geodesic(u, ghat, st, cf.Scale);
                    double e = total(cand);
                    if (ArcMath.IsFinite(e) && e < cur) { ok = st; break; }
                    st *= 0.5;
                    if (st < 1e-14) break;
                }
                if (ok == 0.0) break;
                u = Sphere.Geodesic(u, ghat, ok, cf.Scale).Unit();
                cur = total(u * cf.Scale);
                innerUsed++;
            }
            return u * cf.Scale;
        }

        // =================================================================
        //  内层上升（多起点版）：从起点池里每个点各跑一次，取 total 最小
        // =================================================================
        public static V3 AscentMultiStart(CondField cf, V3 a0, V3 target, double lam,
                                          out int innerTotal,
                                          int nSample = 300, int keep = 4, int seed = 12345)
        {
            var starts = new List<V3> { a0 };                       // 原起点保底
            var cands = SampleStarts(cf, target, lam, nSample, seed, keep);
            foreach (var c in cands) starts.Add(c.A);

            innerTotal = 0;
            V3 best = a0;
            double bestTotal = double.PositiveInfinity;
            foreach (var s in starts)
            {
                int inner;
                V3 a = AscentWithFixedLambda(cf, s, target, lam, out inner);
                innerTotal += inner;
                double d = (a - target).Norm;
                double t = cf.Ucond(a) + lam * 0.5 * d * d;
                if (ArcMath.IsFinite(t) && t < bestTotal) { bestTotal = t; best = a; }
            }
            return best;
        }

        // =================================================================
        //  主入口：GuidedAscent —— λ 从阈值开始 ×2 递增（结论 D + G）
        // =================================================================
        public static GuidedResult GuidedAscent(V3 a0, V3 target, double scale,double en1,
                                                V3 j1, V3 j2, 
                                                double gTol = 1e-6, int maxOuter = MaxOuter)
        {
            var cf = new CondField(j1, j2, scale,en1);
            return GuidedAscent(cf, a0, target, gTol, maxOuter);
        }
        
        public static GuidedResult GuidedAscent(V3 a0, double scale,
                                        V3 j1, V3 j2, double en1, double en2,
                                        double gTol = 1e-6, int maxOuter = MaxOuter)
        {
            var cf = new CondField(j1, j2, scale,en1);
            // 投票得到 target
            var lines = new List<List<V3>> {
        LevelSet.Extract(cf, en1),
        LevelSet.Extract(cf, en2),
        LevelSet.Extract(cf, en1 + en2)
    };
            V3 target = Vote.VoteTarget(a0, lines, scale);
            return GuidedAscent(cf, a0, target, gTol, maxOuter);
        }
        // =================================================================
        //  单段上升（带预算）：返回路径 + 累计消耗
        // =================================================================
        public static AscentSegment AscentWithBudget(CondField cf, V3 a0, V3 target,
                                                     double lam, double budget,
                                                     int maxSteps = 20000)
        {
            var seg = new AscentSegment();
            seg.Path = new List<V3> { a0 };
            seg.Cumulative = new List<double> { 0.0 };
            seg.Anchor = a0;
            seg.Ok = false;
            seg.Steps = 0;

            V3 u = a0.Unit();
            double ePrev = cf.Ucond(u * cf.Scale);
            double used = 0.0, net = 0.0;

            if (!ArcMath.IsFinite(ePrev))
            {
                seg.Note = "起点不可行";
                return seg;
            }

            for (int it = 0; it < maxSteps; it++)
            {
                V3 aNow = u * cf.Scale;
                V3 t1, t2;
                V3 gTot = Sphere.GradTotal(cf, aNow, target, lam, out t1, out t2);
                double gn = gTot.Norm;
                if (!ArcMath.IsFinite(gn) || gn < GradTol) break;
                V3 ghat = (-gTot).Unit();

                double dNow = (aNow - target).Norm;
                double hcap = HCap;
                if (lam > 0) hcap = Math.Min(hcap, Math.Max(2.0 * dNow, 1e-3));
                double s = Sphere.StepSize(
                    x => cf.Ucond(x) + lam * 0.5 * (x - target).SqrNorm,
                    aNow, ghat, cf.Scale, hcap, lam, target);

                // 回溯：保证 total 单调下降
                double st = s, okStep = 0.0;
                double eCur = cf.Ucond(aNow) + lam * 0.5 * (aNow - target).SqrNorm;
                for (int k = 0; k < 60; k++)
                {
                    V3 cand = Sphere.Geodesic(u, ghat, st, cf.Scale);
                    double e = cf.Ucond(cand) + lam * 0.5 * (cand - target).SqrNorm;
                    if (ArcMath.IsFinite(e) && e < eCur) { okStep = st; break; }
                    st *= 0.5;
                    if (st < 1e-14) break;
                }
                if (okStep == 0.0) break;

                V3 next = Sphere.Geodesic(u, ghat, okStep, cf.Scale);
                double eNext = cf.Ucond(next);
                double dE = eNext - ePrev;
                if (dE > 0) used += dE;        // 只累加增量（见本节开头的偏离说明）
                net += dE;

                seg.Path.Add(next);
                seg.Cumulative.Add(used);
                seg.Steps = it + 1;

                u = next.Unit();
                ePrev = eNext;

                // 到达检查
                if ((next - target).Norm < 1e-4)
                {
                    seg.Ok = true;
                    seg.Anchor = next;
                    seg.EnergyUsed = used; seg.EnergyNet = net;
                    seg.Note = string.Format("到达，消耗 {0:E3}，{1} 步", used, seg.Steps);
                    return seg;
                }
                // 预算检查
                if (used > budget)
                {
                    seg.Ok = false;
                    seg.Anchor = next;
                    seg.EnergyUsed = used; seg.EnergyNet = net;
                    seg.Note = string.Format("预算耗尽 {0:E3} > {1:E3}，{2} 步",
                                             used, budget, seg.Steps);
                    return seg;
                }
            }

            seg.Anchor = u * cf.Scale;
            seg.EnergyUsed = used; seg.EnergyNet = net;
            double resid = (seg.Anchor - target).Norm;
            seg.Ok = resid < 1e-3;
            seg.Note = seg.Ok
                ? string.Format("收敛，消耗 {0:E3}，{1} 步", used, seg.Steps)
                : string.Format("未到达，残差 {0:E3}，消耗 {1:E3}", resid, used);
            return seg;
        }

        // =================================================================
        //  Solve：对任意段数工作
        // =================================================================
        public static PlanResult Solve(CondField cf, Plan plan, bool continueOnIncomplete = true)
        {
            var res = new PlanResult();
            res.Path = new List<V3> { plan.Start };
            res.Cumulative = new List<double> { 0.0 };
            res.Feasible = false;
            res.StagesSolved = 0;
            res.EnergyUsed = 0.0;
            res.StageLambda = new List<double>();
            res.StageResidual = new List<double>();
            res.StageUcond = new List<double>();
            res.StageSteps = new List<int>();
            res.StageBudget = new List<double>();

            // 完整节点序列：Start → Waypoints → Target
            var nodes = new List<V3> { plan.Start };
            if (plan.Waypoints != null) nodes.AddRange(plan.Waypoints);
            nodes.Add(plan.Target);

            int nStage = nodes.Count - 1;
            if (plan.Stages == null || plan.Stages.Count != nStage)
            {
                res.Note = string.Format("段数不匹配：{0} 段需要 {1} 个节点，给了 {2} 段",
                    nStage, nodes.Count, plan.Stages == null ? 0 : plan.Stages.Count);
                return res;
            }

            V3 cur = plan.Start;
            double used = 0.0;

            for (int k = 0; k < plan.Stages.Count; k++)
            {
                StageConfig stage = plan.Stages[k];
                V3 next = nodes[k + 1];

                // 内层次数随 λ 放大（与 AscentWithFixedLambda 同一条规则）：
                // 大 λ 时收缩因子 (1−1/λ)，收敛需要 n ≈ λ·ln(d/ε) 步；
                // 固定 20000 步会在高 λ 段被截断，表现为"λ 涨了但残差不动"。
                int innerMax = 20000;
                if (stage.Lambda > 1.0)
                {
                    double need = 40.0 * stage.Lambda;
                    if (need > innerMax) innerMax = (int)Math.Min(need, 2000000.0);
                }

                AscentSegment seg = AscentWithBudget(cf, cur, next, stage.Lambda, stage.Budget, innerMax);

                // 追加路径（跳过重复的起点）
                for (int i = 1; i < seg.Path.Count; i++)
                {
                    res.Path.Add(seg.Path[i]);
                    res.Cumulative.Add(used + seg.Cumulative[i]);
                }

                used += seg.EnergyUsed;
                cur = seg.Anchor;

                // 段间诊断（残差一律对【最终 target】量，不对中途 waypoint）
                res.StageLambda.Add(stage.Lambda);
                res.StageBudget.Add(stage.Budget);
                res.StageResidual.Add((seg.Anchor - plan.Target).Norm);
                res.StageUcond.Add(cf.Ucond(seg.Anchor));
                res.StageSteps.Add(seg.Steps);
                res.StagesAdvanced = k + 1;

                // ★ 失败判据的修正（关键）：
                //   原来只要 `!seg.Ok` 就立刻 return ⇒ N 段永远走不到第 1 段，
                //   λ 递增也就永远没机会起作用（实测每一档 N 都"第 0 段失败"）。
                //   现在只有【一步都没走】(steps == 0，真卡死) 才中断；
                //   "走了但没到" 记为部分完成，继续下一段 —— 这才是分段上升的语义。
                if (seg.Steps == 0 || (!seg.Ok && !continueOnIncomplete))
                {
                    res.EnergyUsed = used;
                    res.Note = string.Format("第 {0} 段失败（{1} 步）：{2}", k, seg.Steps, seg.Note);
                    return res;
                }
                if (seg.Ok) res.StagesSolved = k + 1;   // ★ 完全到达才算 solved
                if (used > plan.TotalBudget)
                {
                    res.EnergyUsed = used;
                    res.Note = string.Format("总预算超限：{0:E3} > {1:E3}", used, plan.TotalBudget);
                    return res;
                }
            }

            res.Feasible = (res.StagesSolved == plan.Stages.Count);
            res.EnergyUsed = used;
            res.Note = res.Feasible
                ? string.Format("可行：{0} 段全部到达，总消耗 {1:E3}，预算 {2:E3}",
                    plan.Stages.Count, used, plan.TotalBudget)
                : string.Format("部分完成：{0}/{1} 段完全到达（跑过 {2} 段），总消耗 {3:E3}",
                    res.StagesSolved, plan.Stages.Count, res.StagesAdvanced, used);
            return res;
        }

        /// <summary>
        /// 便捷：由 nStages 自动插中间点（球面等分 slerp）+ 分配预算 + 生成段配置。
        ///
        /// ★ ① 段间 λ ← ρλ 递增（rampLambda = true，默认）
        ///       λ_k = λ_0 · ρ^k，ρ 默认取 Lmgd.Rho = 3.0（与 GuidedAscent 的递增一致）。
        ///       依据（残差定律，log 11.12）：d ≈ |∇U_cond|/λ
        ///         ⇒ 固定 λ ⇒ 固定残差 ⇒ N 段无意义
        ///         ⇒ λ 逐段 ×ρ ⇒ 残差应逐段 /ρ
        ///
        /// ★ 预算分配（原来每段都是 ∞ ⇒ 预算闸门形同虚设）
        ///       geometricBudget = true（默认，方案 B）：b_k ∝ ρ^−k，按几何递减归一化
        ///           b_k = B · (1 − 1/ρ) / (1 − 1/ρ^N) · (1/ρ^k)
        ///           （λ 大的段残差小 ⇒ 需要的预算少，几何递减与之匹配）
        ///       geometricBudget = false（方案 A）：b_k = B / N（均分）
        ///       B = ∞ 时两种方案都仍是 ∞（不限）。
        /// </summary>
        public static Plan BuildMultiStagePlan(CondField cf, V3 a0, V3 target,
                                               double budget, int nStages,
                                               double? lamOverride = null,
                                               double rho = Rho,
                                               bool geometricBudget = true,
                                               bool rampLambda = true)
        {
            var plan = new Plan();
            plan.Start = a0;
            plan.Target = target;
            plan.TotalBudget = budget;
            plan.Waypoints = new List<V3>();
            plan.Stages = new List<StageConfig>();

            V3 ua = a0.Unit(), ub = target.Unit();
            for (int k = 1; k < nStages; k++)
            {
                double t = (double)k / nStages;
                // 球面线性插值（slerp）
                double dot = Math.Max(-1.0, Math.Min(1.0, V3.Dot(ua, ub)));
                double om = Math.Acos(dot);
                V3 mid;
                if (om < 1e-9)
                    mid = ua;
                else
                {
                    double s0 = Math.Sin((1 - t) * om) / Math.Sin(om);
                    double s1 = Math.Sin(t * om) / Math.Sin(om);
                    mid = (ua * s0 + ub * s1).Unit();
                }
                plan.Waypoints.Add(mid * cf.Scale);
            }

            double lam0 = lamOverride ?? ThresholdLambda(cf, a0, target);
            if (!(rho > 0.0)) rho = 3.0;

            // 预算分配
            double[] bud = new double[nStages];
            if (double.IsPositiveInfinity(budget))
            {
                for (int k = 0; k < nStages; k++) bud[k] = double.PositiveInfinity;
            }
            else if (!geometricBudget)
            {
                double per = budget / nStages;                       // 方案 A：均分
                for (int k = 0; k < nStages; k++) bud[k] = per;
            }
            else
            {
                // 方案 B：b_k ∝ ρ^−k，归一化到总和 = budget
                double inv = 1.0 / rho;
                double num = 1.0 - inv;
                double den = 1.0 - Math.Pow(inv, nStages);
                double scaleB = (den > 0) ? budget * num / den : budget / nStages;
                for (int k = 0; k < nStages; k++) bud[k] = scaleB * Math.Pow(inv, k);
            }

            for (int k = 0; k < nStages; k++)
            {
                double lamK = rampLambda ? lam0 * Math.Pow(rho, k) : lam0;
                plan.Stages.Add(new StageConfig { Lambda = lamK, Budget = bud[k] });
            }

            return plan;
        }

        /// <summary>把 Plan 求值的标量（给外层优化器用）：不可行返回 +∞</summary>
        public static double EvaluatePlan(CondField cf, Plan plan)
        {
            PlanResult r = Solve(cf, plan);
            return r.Feasible ? r.EnergyUsed : double.PositiveInfinity;
        }

        // =================================================================
        //  向后兼容：GuidedAscent 改成单段 Plan 的包装
        // =================================================================
        public static GuidedResult GuidedAscent(CondField cf, V3 a0, V3 target,
                                                double gTol = 1e-6, int maxOuter = MaxOuter)
        {
            var res = new GuidedResult();
            res.LambdaSeq = new List<double>();
            res.LambdaStar = ThresholdLambda(cf, a0, target);
            double lam = res.LambdaStar > 0 ? res.LambdaStar : 1.0;
            res.Ok = false;

            V3 bestA = a0; double bestG = double.PositiveInfinity; double bestLam = lam;

            int k = 0;
            for (; k < maxOuter; k++)
            {
                int inner;
                V3 a = AscentMultiStart(cf, a0, target, lam, out inner, 300, 4, 12345);
                double d = (a - target).Norm;
                double g = 0.5 * d * d;
                res.LambdaSeq.Add(lam);
                res.InnerIters += inner;

                if (g < bestG) { bestG = g; bestA = a; bestLam = lam; }
                if (g < gTol) break;
                lam *= Rho;
            }

            res.Anchor = bestA;
            res.Lambda = bestLam;
            res.G = bestG;
            res.Residual = Math.Sqrt(2.0 * bestG);
            res.Ucond = cf.Ucond(bestA);
            Arc arc; res.Feasible = cf.Feasible(bestA, out arc);
            res.Rounds = k + 1;
            res.Ok = ArcMath.IsFinite(res.Ucond);
            res.Note = string.Format(
                "λ*={0:F4} → λ={1:F4}（{2} 轮）  g={3:E3}（判据 {4:E1}）  " +
                "|a−t|={5:E3}  U_cond={6:F6}  Z={7:E3} k={8:E3}  {9}",
                res.LambdaStar, res.Lambda, res.Rounds, res.G, gTol,
                res.Residual, res.Ucond,
                arc.Ok ? arc.Z : double.NaN, arc.Ok ? arc.K : double.NaN,
                res.Feasible ? "可行(非退化)" : "退化");
            return res;
        }

        // =================================================================
        //  自检
        // =================================================================
        public static void SelfTest(Action<string> log)
        {
            var q1 = new V3(0.433826, 0.316259, 0.300386);
            var q2 = new V3(0.124533, 0.297323, 0.375043);
            const double scale = 1.31;
            const double en1 = 20.72552270;
            var cf = new CondField(q1, q2, scale,en1);

            var a0 = new V3(0.452831, 1.223553, 0.118157).Unit() * scale;
            var target = new V3(-0.669970, -1.106430, -0.207493).Unit() * scale;

            log("=== lmgd.cs v2 SelfTest ===");
            log(string.Format("弦 |q2−q1| = {0:F6}   en1 = {1:F8}", (q2 - q1).Norm, en1));
            log(string.Format("a0 = {0}   target = {1}   |a0−target| = {2:F6}",
                a0, target, (a0 - target).Norm));

            // ---- 1. ThresholdLambda ----
            log("");
            log("【1】ThresholdLambda（结论 C）");
            double lamStar = ThresholdLambda(cf, a0, target);
            V3 diff = a0 - target;
            double nD = V3.Reject(diff, a0.Unit()).Norm;
            {
                double q1g, q2g; V3 qt1, qt2;
                Sphere.Grad(cf.Ucond, a0, cf.Scale, out q1g, out q2g, out qt1, out qt2);
                double gnU = Math.Sqrt(q1g * q1g + q2g * q2g);
                log(string.Format("    切向 |∇U_cond| = {0:F6}", gnU));
            }
            log(string.Format("    切向 |a−target| = {0:F6}（欧氏 {1:F6}，法向占 {2:F2}%）",
                nD, diff.Norm, 100.0 * Math.Abs(V3.Dot(diff, a0.Unit())) / diff.Norm));
            log(string.Format("    λ* = {0:F4}   （期望 ≈ 26.7）", lamStar));

            // ---- 2. AscentWithFixedLambda ----
            log("");
            log("【2】AscentWithFixedLambda（结论 B：g ∝ 1/λ）");
            log(string.Format("    {0,10} {1,16} {2,16} {3,14} {4,10}",
                "λ", "g", "|a−target|", "U_cond", "内层次数"));
            double[] lams = { 1e0, 1e1, 1e2, 1e3, 1e4 };
            foreach (double lm in lams)
            {
                int inner;
                V3 a = AscentWithFixedLambda(cf, a0, target, lm, out inner);
                double d = (a - target).Norm;
                log(string.Format("    {0,10:E0} {1,16:E6} {2,16:E6} {3,14:F6} {4,10}",
                    lm, 0.5 * d * d, d, cf.Ucond(a), inner));
            }

            // ---- 3. GuidedAscent ----
            log("");
            log("【3】GuidedAscent（λ 从 λ* 开始 ×2 递增）");
            var g1 = GuidedAscent(cf, a0, target);
            log("    " + g1.Note);
            log(string.Format("    外循环 {0} 轮，内层累计 {1} 次，λ 序列前 8 个: {2}",
                g1.Rounds, g1.InnerIters,
                string.Join(", ", g1.LambdaSeq.GetRange(0, Math.Min(8, g1.LambdaSeq.Count))
                    .ConvertAll(x => x.ToString("E2")).ToArray())));

            // ---- 4. 闭环：8 起点 ----
            log("");
            log("【4】闭环：8 个起点 → 下降 → 同一个 GuidedAscent → 落点是否收敛");
            var rng = new Random(5);
            var starts = new List<V3>();
            for (int i = 0; i < 8; i++) starts.Add(RandUnit(rng) * scale);

            var landings = new List<V3>();
            log(string.Format("    {0,3} {1,14} {2,14} {3,14} {4,12} {5,8}",
                "#", "下降终点 g", "上升后 g", "λ", "外轮数", "可行"));
            foreach (var s in starts)
            {
                V3 d = Descend(cf, s);
                double gd = 0.5 * (d - target).SqrNorm;
                var r = GuidedAscent(cf, d, target);
                landings.Add(r.Anchor);
                log(string.Format("    {0,3} {1,14:E4} {2,14:E4} {3,14:E3} {4,12} {5,8}",
                    landings.Count - 1, gd, r.G, r.Lambda, r.Rounds,
                    r.Feasible ? "是" : "否"));
            }

            double maxAng = 0.0;
            for (int i = 0; i < landings.Count; i++)
                for (int j = i + 1; j < landings.Count; j++)
                    maxAng = Math.Max(maxAng, V3.Angle(landings[i], landings[j]) * 180.0 / Math.PI);
            double maxG = 0.0, minG = double.PositiveInfinity;
            foreach (var a in landings)
            {
                double g = 0.5 * (a - target).SqrNorm;
                maxG = Math.Max(maxG, g); minG = Math.Min(minG, g);
            }
            log("");
            log(string.Format("    落点两两最大夹角 = {0:F4}°", maxAng));
            log(string.Format("    g 的范围 = [{0:E3}, {1:E3}]", minG, maxG));
            log(string.Format("    ⇒ {0}", maxAng < 1.0 ? "收敛 ✓（起点依赖被抹掉）"
                                                          : "不收敛 ✗（起点依赖仍在）"));
        }

        // =================================================================
        //  【5】N 段架构：单段(N=1) / 两段(N=2) / 三段(N=3) 走同一个 Solve
        // =================================================================
        public static void SelfTestPlan(Action<string> log)
        {
            var q1 = new V3(0.433826, 0.316259, 0.300386);
            var q2 = new V3(0.124533, 0.297323, 0.375043);
            const double scale = 1.31;
            var cf = new CondField(q1, q2, scale, 20.72552270);
            var a0 = new V3(0.452831, 1.223553, 0.118157).Unit() * scale;
            var target = new V3(-0.669970, -1.106430, -0.207493).Unit() * scale;

            log("");
            log("【5】N 段架构：Solve 对任意段数工作（单段 = N=1 特例）");
            log(string.Format("    a0 = {0}   target = {1}   |a0−target| = {2:F6}",
                a0, target, (a0 - target).Norm));

            V3 start = Descend(cf, a0);
            log(string.Format("    下降终点（可行性过滤版）= {0}   |a−t| = {1:F6}",
                start, (start - target).Norm));

            // ★ (a) 段 λ 的规则定稿：lam ← ThresholdLambda(【本段实际的起点】, target)
            //
            //   λ* = |∇U_cond|_⊥ / |(a−target)_⊥| 是【站在那个点上】的量，不是全局常数。
            //   下降终点处地形力已经很小，λ*(终点) ≈ 0.2；a0 处是 26.7。
            //   这里旧代码写成 `if (lam < lamStart) lam = lamStart;`（取两者较大者），
            //   等于把段 λ 又拽回 a0 的值 —— 与 (a) 的规则矛盾，已删除。
            //
            //   ⚠ 但要注意 λ 是【平衡点】：以 λ = λ* 上升，指导力恰好抵住地形力，
            //     点几乎不动。Solve 每段只做单次固定 λ 的上升，所以段 λ 必须带安全系数。
            //     故这里用 LAM_SAFETY × λ*(本段起点)，而不是裸的 λ*。
            //     （GuidedAscent 不需要这个系数：它靠外层 λ←ρλ 递增提供。）
            const double LAM_SAFETY = 3.0;
            double lamStart = ThresholdLambda(cf, a0, target);
            double lamOwn = ThresholdLambda(cf, start, target);
            double lam = lamOwn > 0 ? LAM_SAFETY * lamOwn : lamStart;
            log(string.Format("    λ*(a0) = {0:F4}   λ*(下降终点) = {1:F6}   ⇒ 段 λ = {2}×λ*(终点) = {3:F4}",
                lamStart, lamOwn, LAM_SAFETY, lam));
            log("");
            log("    (a) 段 λ = ThresholdLambda(本段起点, target) × 安全系数 3");
            log("        （裸的 λ* 是平衡点，单次固定 λ 上升会原地不动；见函数注释）");

            double[] budgets = { double.PositiveInfinity, 1.0, 0.2 };
            foreach (double B in budgets)
            {
                log("");
                log(string.Format("    ── 预算 B = {0} ──",
                    double.IsPositiveInfinity(B) ? "∞" : B.ToString("F3")));
                log(string.Format("    {0,4} {1,14} {2,14} {3,10} {4,10} {5,8} {6,10}",
                    "段数", "总消耗", "末段残差", "路径点数", "可行", "段完成", "备注"));
                for (int n = 1; n <= 4; n++)
                {
                    Plan plan = BuildMultiStagePlan(cf, start, target, B, n, lam);
                    PlanResult r = Solve(cf, plan);
                    double resid = (r.Path[r.Path.Count - 1] - target).Norm;
                    log(string.Format("    {0,4} {1,14:E3} {2,14:E3} {3,10} {4,10} {5,8} {6,10}",
                        n, r.EnergyUsed, resid, r.Path.Count,
                        r.Feasible ? "是" : "否",
                        r.StagesSolved + "/" + n,
                        r.Feasible ? "OK" : "中断"));
                }
            }

            log("");
            log("    ⇒ 若某个预算下段数越多越『可行』，说明 N 段架构确实在起作用；");
            log("      单段(N=1) 就是循环一次的特例，代码路径完全相同。");
        }

        static V3 RandUnit(Random r)
        {
            double x, y, z, m;
            do
            {
                x = r.NextDouble() * 2 - 1; y = r.NextDouble() * 2 - 1; z = r.NextDouble() * 2 - 1;
                m = Math.Sqrt(x * x + y * y + z * z);
            } while (m < 1e-3);
            return new V3(x / m, y / m, z / m);
        }
    }

    // =================================================================
    //  5. 控制台入口（脱离 Unity 直接 dotnet run 用）
    // =================================================================
    public static class Program
    {
        public static void Main()
        {
            Lmgdmain.SelfTest(Console.WriteLine);
            Lmgdmain.SelfTestDescent(Console.WriteLine);
        }
    }
}
