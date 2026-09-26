using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public static class Pwx
{
    
    public struct Arc
    {
        public double L;        // 拱高 = |anchor|
        public double Z;        // 半弦长 = |perp|/2
        public double k;        // 顶点曲率 = 2L/Z² = 1/(2p)
        public Vector3 e1;      // 轴向
        public Vector3 e2;      // 横向
        public double vA, vB;   // 两端点横向坐标（vB − vA = 2Z，顶点在 v=0）
        public double psi;      // e2 在叶面基 (ax1,ax2) 下的方位角
        public bool hasPsi;
        public bool ok;
    }

    public static double VertexCurvature(double L, double Z) { return 2.0 * L / (Z * Z); }   // :71
    public static double FocalParameter(double L, double Z) { return Z * Z / (4.0 * L); }    // :74
    public static double ParabolaA(double L, double Z) { return L / (Z * Z); }               // :68

    public static Arc BuildArc(Vector3 anchor, Vector3 q1, Vector3 q2, out Arc a)
    {
        a = new Arc(); a.psi = 0.0; a.hasPsi = false; a.ok = false;
        double na = anchor.magnitude;
        if (na < 1e-12) return a;

        Vector3 e1 = anchor / (float)na;                       // 轴向
        Vector3 d = q2 - q1;
        Vector3 perp = d - Vector3.Dot(d, e1) * e1;            // 弦的横向分量
        double np = perp.magnitude;
        if (np < 1e-12) return a;

        Vector3 e2 = perp / (float)np;                         // 横向

        a.e1 = e1; a.e2 = e2;
        a.L = na;                                             // 拱高
        a.Z = np * 0.5;                                       // 半弦长
        a.k = 2.0 * a.L / (a.Z * a.Z);                        // 顶点曲率
        a.vA = Vector3.Dot(q1, e2);                            // 端点横向坐标 A
        a.vB = Vector3.Dot(q2, e2);                            // 端点横向坐标 B
        a.ok = true;
        return a;
    }

    public static void SetPsi(ref Arc a, Vector3 ax1, Vector3 ax2)                            // 叶面基下的方位角
    {
        double c = Vector3.Dot(a.e2, ax1);
        double s = Vector3.Dot(a.e2, ax2);
        double m = Math.Sqrt(c * c + s * s);
        if (m < 1e-9) { a.psi = 0.0; a.hasPsi = false; return; }
        a.psi = Math.Atan2(s / m, c / m);
        a.hasPsi = true;
    }

    public static double Kappa(Arc a, double p)                                               // :80 [原文]
    {
        double t = 1.0 + a.k * a.k * p * p;
        return a.k / (t * Math.Sqrt(t));
    }

    public static double EnergyDensity(Arc a, double p)     // ∫κ²ds 被积函数 = sjy.cs:647 的 f(v)
    {
        double t = 1.0 + a.k * a.k * p * p;
        return a.k * a.k / (t * t * Math.Sqrt(t));
    }

    static double EnergyAnti(Arc a, double v)                                                 // :97 [原文]
    {
        double k2 = a.k * a.k;
        double t = 1.0 + k2 * v * v;
        return k2 * v * (3.0 + 2.0 * k2 * v * v) / (3.0 * t * Math.Sqrt(t));
    }

    public static double BendEnergy(Arc a, double v0, double v1)                              // :92 [原文]
    {
        // [修正] 原文未排序积分区间：v1 < v0 时 F(v1)-F(v0) 变负 ⇒ 能量非正定、搜索出伪极小
        if (v1 < v0) { double t = v0; v0 = v1; v1 = t; }
        return EnergyAnti(a, v1) - EnergyAnti(a, v0);
    }

    public static bool TrySolveCornerByCurvature(Arc a, double kappaTarget, out double v)     // :129 [原文]
    {
        v = 0.0;
        if (kappaTarget <= 0.0 || kappaTarget > a.k) return false;
        double r = Math.Pow(a.k / kappaTarget, 2.0 / 3.0) - 1.0;
        if (r < 0.0) return false;
        v = Math.Sqrt(r) / a.k;
        return true;
    }

    public static double CreaseMoment(double kappaMinus, double kappaPlus)                    // :142 [原文]
    {
        return Math.Abs(kappaMinus - kappaPlus);
    }

    // ==================================================================
    //  B. 锚点移动（能量驱动）                          [原文] AnchorLeastAction.cs:191-249
    // ==================================================================
    public static double SecondLayerEnergy(double[] anchor, double[] q1, double[] q2)         // :191 [原文]
    {
        double L2, Z2, vA, vB;
        if (!BuildSecondLayer(anchor, q1, q2, out L2, out Z2, out vA, out vB))
            return double.PositiveInfinity;
        if (L2 <= 1e-12 || Z2 <= 1e-12) return double.PositiveInfinity;
        Arc a = new Arc();
        a.L = L2; a.Z = Z2; a.k = 2.0 * L2 / (Z2 * Z2); a.vA = vA; a.vB = vB; a.ok = true;
        return BendEnergy(a, vA, vB);
    }

    public static bool BuildSecondLayer(double[] anchor, double[] q1, double[] q2,
                                        out double L2, out double Z2, out double vA, out double vB)  // :167 [原文]
    {
        L2 = Z2 = vA = vB = 0.0;
        double na;
        double[] e1 = Normalize(anchor, out na);
        if (na < 1e-12) return false;
        double[] d = Sub(q2, q1);
        double dproj = Dot3(d, e1);
        double[] perp = new double[3];
        for (int i = 0; i < 3; i++) perp[i] = d[i] - dproj * e1[i];
        double np = Norm(perp);
        if (np < 1e-12) return false;
        double[] e2 = new double[3];
        for (int i = 0; i < 3; i++) e2[i] = perp[i] / np;
        L2 = na; Z2 = np * 0.5;
        vA = Dot3(q1, e2); vB = Dot3(q2, e2);
        return true;
    }

    /// <summary>球面 Fibonacci 粗搜 + 切平面 8 向细化。scale 固定。 [:204 原文]</summary>
    public static double[] SearchFreedomAnchor(double scale, double[] q1, double[] q2,
                                              out double bestEnergy,
                                              int coarse = 2000, int refine = 60)
    {
        bestEnergy = double.PositiveInfinity;
        if (scale <= 1e-12) return new double[3];
        double best = double.PositiveInfinity;
        double[] bestDir = null;
        double ga = Math.PI * (3.0 - Math.Sqrt(5.0));
        for (int i = 0; i < coarse; i++)
        {
            double z = 1.0 - 2.0 * (i + 0.5) / coarse;
            double rr = Math.Sqrt(Math.Max(0.0, 1.0 - z * z));
            double th = ga * i;
            double[] dir = { rr * Math.Cos(th), rr * Math.Sin(th), z };
            double[] a = Scale(dir, scale);
            double e = SecondLayerEnergy(a, q1, q2);
            if (e < best) { best = e; bestDir = dir; }
        }
        if (bestDir == null) return new double[3];

        double[] cur = bestDir;
        double h = 0.5;
        double[] tang = Orthonormal(cur);
        for (int it = 0; it < refine; it++)
        {
            bool improved = false;
            for (int s = 0; s < 8; s++)
            {
                double ang = s * Math.PI / 4.0;
                double[] cand = Add(Scale(cur, Math.Cos(h)),
                                    Scale(Add(Scale(tang, Math.Cos(ang)),
                                              Scale(Cross(cur, tang), Math.Sin(ang))), Math.Sin(h)));
                cand = Normalize(cand, out _);
                double[] a = Scale(cand, scale);
                double e = SecondLayerEnergy(a, q1, q2);
                // [修正] 原为绝对阈值 best-1e-15，对尺度敏感 ⇒ 改相对
                if (e < best * (1.0 - 1e-9) - 1e-300) { best = e; cur = cand; improved = true; }
            }
            if (!improved) h *= 0.7;
            if (h < 1e-6) break;
        }
        bestEnergy = best;
        return Scale(cur, scale);
    }

    /// <summary>半径也可动的版本：方向细搜 × 尺度对数网格。原文件把 scale 当固定输入。</summary>
    public static double[] SearchAnchorFreeScale(double scaleMin, double scaleMax, int scaleSteps,
                                                 double[] q1, double[] q2,
                                                 out double bestEnergy, out double bestScale)
    {
        bestEnergy = double.PositiveInfinity; bestScale = 0.0;
        double[] bestA = new double[3];
        if (scaleMin <= 1e-12 || scaleMax <= scaleMin) return bestA;
        for (int s = 0; s < scaleSteps; s++)
        {
            double t = (scaleSteps == 1) ? 0.0 : (double)s / (scaleSteps - 1);
            double sc = scaleMin * Math.Pow(scaleMax / scaleMin, t);
            double en;
            double[] a = SearchFreedomAnchor(sc, q1, q2, out en, 600, 30);
            if (en < bestEnergy) { bestEnergy = en; bestScale = sc; bestA = a; }
        }
        return bestA;
    }

    /// <summary>
    /// [新增] 暖启动版锚点搜索：从 warmDir（上一圈的锚点方向）出发，只在切平面里局部细化。
    ///
    /// 为什么必须有这个版本（依据 log/pwx_junction_findings.md 与 _pwx_continuity_out.txt）：
    ///   SearchFreedomAnchor 每圈做【全局】Fibonacci 粗搜 ⇒ 输入变一点，极小点就跳到另一个谷。
    ///   实测沿同一条 dir 曲线走 41 步（每步 dir 只动 0.859°）：
    ///       全局搜索   相邻跳 最大 179.60°、中位 0.66°
    ///       暖启动     相邻跳 最大   5.16°、中位 0.52°
    ///   后果：前向映射【分段不连续】⇒ 雅可比不存在
    ///   （差商随 h 发散：h=1e-2→262、1e-3→3705、1e-4→26200）
    ///   ⇒ 反解器里的牛顿步是垃圾步，误差停在 2.1（判据 4.1e-3）。
    ///
    /// 用法：闭环里把上一圈的锚点方向传进来即可；首次调用 warmDir 给 null/零向量（退回全局搜）。
    /// 未收敛时（含起始能量为 ∞）自动退回全局搜索，保证不会比 SearchFreedomAnchor 更差。
    /// </summary>
    public static double[] SearchFreedomAnchorWarm(double scale, double[] q1, double[] q2,
                                                   double[] warmDir,
                                                   out double bestEnergy,
                                                   int refine = 80, double h0 = 0.25)
    {
        bestEnergy = double.PositiveInfinity;
        if (scale <= 1e-12) return new double[3];

        // 没给暖启动（null 或零向量）⇒ 退回全局搜
        if (warmDir == null)
            return SearchFreedomAnchor(scale, q1, q2, out bestEnergy);

        double na;
        double[] cur = Normalize(warmDir, out na);
        if (na < 1e-9)
            return SearchFreedomAnchor(scale, q1, q2, out bestEnergy);   // 起点退化 ⇒ 退回全局

        double best = SecondLayerEnergy(Scale(cur, scale), q1, q2);
        if (!(best < double.PositiveInfinity))
            return SearchFreedomAnchor(scale, q1, q2, out bestEnergy);   // 起点退化 ⇒ 退回全局

        double[] tang = Orthonormal(cur);
        double h = h0;
        for (int it = 0; it < refine; it++)
        {
            bool improved = false;
            for (int s = 0; s < 8; s++)
            {
                double ang = s * Math.PI / 4.0;
                double[] cand = Add(Scale(cur, Math.Cos(h)),
                                    Scale(Add(Scale(tang, Math.Cos(ang)),
                                              Scale(Cross(cur, tang), Math.Sin(ang))), Math.Sin(h)));
                cand = Normalize(cand, out _);
                double e = SecondLayerEnergy(Scale(cand, scale), q1, q2);
                if (e < best * (1.0 - 1e-12) - 1e-300) { best = e; cur = cand; improved = true; }
            }
            if (!improved) h *= 0.6;          // 0.6 比原来的 0.7 收得更稳，减少在鞍点附近来回
            if (h < 1e-9) break;
        }
        bestEnergy = best;
        return Scale(cur, scale);
    }

    // ==================================================================
    //  C. 从 sjy.cs 移过来的抛物线几何
    // ==================================================================
    /// <summary>
    /// 起点向量 v 与残差方向 dir 定出【起点 / 两叶端点 / 弦】。
    /// [原文] legacy/sjy.cs:472-527（原为实例方法，用字段 v3、r[]；此处改为参数）
    /// </summary>
    public static void Vss1(Vector3 v3, Vector3 dir, float zLength,
                            out Vector3 V, out Vector3 V_A, out Vector3 V_D,
                            out Vector3 V_q1, out Vector3 V_q2,
                            out Quaternion R_total)
    {
        Vector3 v_flat = v3;
        Vector3 v_2 = dir;

        Quaternion R_ray = Quaternion.FromToRotation(Vector3.forward, v_flat);
        Quaternion R_ray_inv = Quaternion.Inverse(R_ray);
        Vector3 v_bent = (R_ray_inv * v_2).normalized;
        Quaternion R_space = Quaternion.FromToRotation(v_flat, v_bent);

        R_total = R_ray * R_space;
        Vector3 axis = Vector3.Cross(v_flat, v_bent).normalized;
        float deltaAngle = Vector3.Angle(v_flat, v_bent);
        Quaternion R = Quaternion.AngleAxis(deltaAngle, axis);
        Vector3 ex_bent = R * Vector3.right;
        Vector3 ey_bent = R * Vector3.up;
        Vector3 ez_bent = R * Vector3.forward;

        // 主轴：按当前向量的【最大分量】选基向量（你的分支）
        // zLength：不再取 max|分量| —— ±e_x/±e_y/±e_z 六个方向会退化、附近病态；
        //          改回入参（原版语义 √r[2]），并夹取到 [1e-3, 1-1e-3]
        float ax = Mathf.Abs(v_flat.x), ay = Mathf.Abs(v_flat.y), az = Mathf.Abs(v_flat.z);
        int idx = (ax >= ay && ax >= az) ? 0 : (ay >= az ? 1 : 2);
        zLength = Mathf.Clamp(zLength, 1e-3f, 1f - 1e-3f);
        float z2 = 1f - zLength;

        Vector3 v_final;
        if (idx == 0) v_final = R_space * ex_bent * zLength;
        else if (idx == 1) v_final = R_space * ey_bent * zLength;
        else v_final = R_space * ez_bent * zLength;
        Vector3 V_3 = Vector3.Cross(v_final, v_2).normalized;

        V_A = V_3 * z2;
        V_D = -V_A;
        V = v_final;
        V_q1 = v_final + v_2 - V_A - (v_final / zLength) * z2;
        V_q2 = v_final + v_2 + V_A;
    }

    /// <summary>
    /// 两片抛物线在 v_c→v_c1 直线段上的交点（s 为直线参数 ∈[0,1]）。
    ///
    /// [修正] 相对 2026-09 之前的实现改了三处（依据 log/pwx_junction_findings.md）：
    ///   (1) e2 必须取 V_3 本身。旧实现取 Cross(V_3, e1) —— 它与 V_3【正交】
    ///       （|e1|=1、V_3⊥v_final ⇒ V_3×e1 = ±V_3 方向垂直的单位向量），
    ///       于是在那个基里弦两端横向坐标都变成 0 ⇒ dv ≡ 0 ⇒ A ≡ 0（结构恒等式）
    ///       ⇒ 每次 return false、永远走降级分支。
    ///       实测：e2=V_3 时 200/200 有解、返回点对真实弧的解析残差 5.6e-16；
    ///             旧基 0/200（A = 2.4e-32）。
    ///   (2) 判据放宽：交点若是近相切，disc 可能是极小负值；s 也允许在边界附近。
    ///   (3) 显式 return false，不再静默返回 (v_c, v_c1)。「降级」由调用方决定，
    ///       因为 v_c / v_c1 是【弦】的端点，不是弧的端点（到弧偏 0.4~0.7）。
    ///
    /// 注意：disc ≈ 0 或 A ≈ 0 时返回的 inter1 == inter2（相切/退化）。
    /// </summary>
    public static bool FindIntersections(Vector3 v_final, Vector3 V_A, Vector3 V_3,
                                         Vector3 v_c, Vector3 v_c1,
                                         out Vector3 inter1, out Vector3 inter2)
    {
        inter1 = inter2 = Vector3.zero;

        float zLength = v_final.magnitude;
        float z2 = V_A.magnitude;
        if (zLength < 1e-6f || z2 < 1e-6f) return false;
        if (V_3.sqrMagnitude < 1e-12f) return false;

        Vector3 e1 = v_final.normalized;
        Vector3 e2 = V_3.normalized;              // [修正 1] e2 = V_3（不是 Cross(V_3,e1)）

        float u0 = Vector3.Dot(v_c, e1), v0 = Vector3.Dot(v_c, e2);
        float u1 = Vector3.Dot(v_c1, e1), v1 = Vector3.Dot(v_c1, e2);

        float du = u1 - u0, dv = v1 - v0;
        float k = zLength / (z2 * z2);
        float A = k * dv * dv;
        float B = k * 2f * v0 * dv + du;
        float C = k * v0 * v0 + u0 - zLength;

        const float DISC_EPS = 1e-9f;
        const float S_EPS = 1e-6f;
        const float A_EPS = 1e-12f;

        float s1, s2;
        if (Math.Abs(A) < A_EPS)
        {
            // 退化为线性 B·s + C = 0（相切/退化兜底；正常情形走不到这里，A≈2.8）
            if (Math.Abs(B) < A_EPS) return false;
            float s = -C / B;
            if (s < -S_EPS || s > 1f + S_EPS) return false;
            s = Mathf.Clamp01(s);
            inter1 = inter2 = v_c + s * (v_c1 - v_c);
            return true;
        }

        float disc = B * B - 4f * A * C;
        if (disc < -DISC_EPS) return false;       // [修正 2] 真无解
        float sqrtD = Mathf.Sqrt(Mathf.Max(0f, disc));
        s1 = (-B - sqrtD) / (2f * A);
        s2 = (-B + sqrtD) / (2f * A);

        var sVals = new List<float>(2);
        if (s1 >= -S_EPS && s1 <= 1f + S_EPS) sVals.Add(Mathf.Clamp01(s1));
        if (s2 >= -S_EPS && s2 <= 1f + S_EPS) sVals.Add(Mathf.Clamp01(s2));
        sVals.Sort();

        if (sVals.Count < 2) return false;        // [修正 3] 显式失败
        inter1 = v_c + sVals[0] * (v_c1 - v_c);
        inter2 = v_c + sVals[1] * (v_c1 - v_c);
        return true;
    }

    /// <summary>
    /// 过四点 (p1..p4) 的抛物线顶点。平面内解 y = a x² + b x + c（用 p2,p3,p4），
    /// 顶点 x = −b/(2a)，再变回 3D。
    /// [原文] sjy.cs:529-598（我读到 575 行，576-598 的返回段未读到 ⇒ 尾部按上述数学补全，需比对）
    /// </summary>
    public static Vector3 GetVertexFromFourPoints(Vector3 p1, Vector3 p2, Vector3 p3, Vector3 p4)
    {
        Vector3 origin = p1;
        Vector3 xAxis = (p2 - p1).normalized;
        if (xAxis.sqrMagnitude < 1e-8f) return Vector3.zero;
        Vector3 normal = Vector3.Cross(p2 - p1, p3 - p1).normalized;
        if (normal.sqrMagnitude < 1e-8f) return Vector3.zero;
        Vector3 yAxis = Vector3.Cross(normal, xAxis).normalized;

        float x2 = Vector3.Dot(p2 - origin, xAxis), y2 = Vector3.Dot(p2 - origin, yAxis);
        float x3 = Vector3.Dot(p3 - origin, xAxis), y3 = Vector3.Dot(p3 - origin, yAxis);
        float x4 = Vector3.Dot(p4 - origin, xAxis), y4 = Vector3.Dot(p4 - origin, yAxis);

        float det = x2 * x2 * (x3 - x4) + x3 * x3 * (x4 - x2) + x4 * x4 * (x2 - x3);
        if (Mathf.Abs(det) < 1e-10f) return Vector3.zero;

        float a = (y2 * (x3 - x4) + y3 * (x4 - x2) + y4 * (x2 - x3)) / det;
        float b = (x2 * x2 * (y3 - y4) + x3 * x3 * (y4 - y2) + x4 * x4 * (y2 - y3)) / det;
        float c = (x2 * x2 * (x3 * y4 - x4 * y3) + x3 * x3 * (x4 * y2 - x2 * y4)
                 + x4 * x4 * (x2 * y3 - x3 * y2)) / det;
        if (Mathf.Abs(a) < 1e-12f) return Vector3.zero;

        float xv = -b / (2f * a);                  // [补全] 顶点
        float yv = a * xv * xv + b * xv + c;
        return origin + xv * xAxis + yv * yAxis;
    }

    /// <summary>Simpson 版弯曲能量（与 BendEnergy 闭式等价）[原文] sjy.cs:639-658</summary>
    public static float ComputeBendEnergy(float zLength, float z2, Vector3 e2,
                                          Vector3 start, Vector3 end, int segments = 64)
    {
        float v_start = Vector3.Dot(start, e2);
        float v_end = Vector3.Dot(end, e2);
        if (v_start > v_end) { float tmp = v_start; v_start = v_end; v_end = tmp; }
        float k = (2f * zLength) / (z2 * z2);
        float h = (v_end - v_start) / segments;
        float sum = F(v_start, k) + F(v_end, k);
        for (int i = 1; i < segments; i++)
        {
            float v = v_start + i * h;
            sum += (i % 2 == 0) ? 2f * F(v, k) : 4f * F(v, k);
        }
        return (h / 3f) * sum;
        // F(v,k) = k²/(1+k²v²)^{5/2}  ← [原文 647]
    }

    static float F(float v, float k) { return (k * k) / Mathf.Pow(1f + k * k * v * v, 2.5f); }

    /// <summary>
    /// 采样一条抛物线弧上的点 + 其能量。
    /// [重建] 原文 sjy.cs:659-736；我只读到 659-669（签名 + zLength/e1/e2 的构造），
    ///        采样点沿 e1 等参数铺开、高度沿 e2 按 y = a·x² 给出，能量用闭式 BendEnergy。
    ///        **参数化细节需与原文比对**（等参数 vs 等弧长、v 的正负约定）。
    /// </summary>
    public static void GetParabolaSegmentPoints(Vector3 v_final, Vector3 start, Vector3 end,
                                                out Vector3[] points, out double energy,
                                                int numPoints = 100)
    {
        points = new Vector3[Mathf.Max(numPoints, 2)];
        energy = 0.0;
        float zLength = v_final.magnitude;
        Vector3 e1 = v_final.normalized;
        Vector3 delta = end - start;
        Vector3 perp = delta - Vector3.Dot(delta, e1) * e1;
        if (perp.sqrMagnitude < 1e-9f) { points[0] = start; points[1] = end; return; }
        Vector3 e2 = perp.normalized;

        float vA = Vector3.Dot(start, e2), vB = Vector3.Dot(end, e2);
        float mid = 0.5f * (vA + vB);
        float Z = 0.5f * Mathf.Abs(vB - vA);
        if (Z < 1e-9f) { points[0] = start; points[1] = end; return; }
        float a = zLength / (Z * Z);              // y = a x²（拱高 zLength、半弦 Z）
        for (int i = 0; i < points.Length; i++)
        {
            float t = -1f + 2f * i / (points.Length - 1);
            float vv = Z * t;
            float du = vv - mid;                  // 沿 e1 的偏移（相对弦中点）
            float dv = a * vv * vv;               // 沿 e2 的高度
            points[i] = 0.5f * (start + end) + du * e1 + dv * e2;
        }
        Arc arc = new Arc();
        arc.L = zLength; arc.Z = Z; arc.k = 2.0 * zLength / (Z * Z); arc.ok = true;
        energy = BendEnergy(arc, vA - mid, vB - mid);
    }

    // ==================================================================
    //  D. 闭环：锚点回灌成新起点
    // ==================================================================
    public struct Step
    {
        public int k;
        public Vector3 start;       // 起点向量 v_k
        public Vector3 junction1, junction2;   // 交接处
        public Vector3 anchor;      // 本圈锚点（= 下一圈起点）
        public double energy1, energy2, energySum;
        public double moveDist;     // |v_{k+1} − v_k|
        public Arc arc1, arc2;
    }

    public struct LoopResult
    {
        public List<Step> steps;
        public bool converged;
        public int iters;
        public Vector3 fixedPoint;
    }

    /// <summary>
    /// 分段拼接闭环：
    ///   v_{k+1} = Anchor( Vss1(v3 ; v_k) )
    /// 每圈：Vss1 → 两叶端点/弦 → FindIntersections 得交接处 → 能量搜锚点（或公式顶点）→ 采样两段 → 回灌
    ///
    /// [修正] 锚点搜索改成【暖启动】：首圈全局搜，之后从上一圈锚点出发局部细化。
    ///        原来每圈重做全局 argmin，会使相邻输入的极小点跳谷（实测最大跳 179.6°），
    ///        前向映射因此分段不连续、雅可比不存在、反解失败。详见 SearchFreedomAnchorWarm。
    /// </summary>
    public static LoopResult BuildLoop(Vector3 v3, Vector3 residualDir, float zLength,
                                       float scale, bool useEnergyAnchor,
                                       int maxIter = 16, float tol = 1e-4f,
                                       int numPointsPerArc = 32)
    {
        var res = new LoopResult();
        res.steps = new List<Step>();
        res.converged = false;
        res.iters = 0;
        res.fixedPoint = Vector3.zero;

        Vector3 vk = Vector3.forward;   // 起始向量（可由调用方替换）
        var ax1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (ax1.sqrMagnitude < 1e-8f) ax1 = Vector3.Cross(v3, Vector3.forward).normalized;
        var ax2 = Vector3.Cross(v3, ax1).normalized;

        for (int k = 0; k < maxIter; k++)
        {
            Vector3 V, VA, VD, Vq1, Vq2;
            Quaternion R_total;
            Vss1(v3, vk, zLength, out V, out VA, out VD, out Vq1, out Vq2, out R_total);

            // 交接处
            Vector3 v_c = V - VA - V.normalized * (1f - zLength);
            Vector3 v_c1 = V + VA;
            Vector3 V_3 = Vector3.Cross(V, vk).normalized;
            Vector3 j1, j2;
            bool hit = FindIntersections(V, VA, V_3, v_c, v_c1, out j1, out j2);
            if (!hit) { j1 = v_c; j2 = v_c1; }

            // 锚点：能量搜索 或 公式顶点（保持两条路可对照）
            Vector3 anchor;
            if (useEnergyAnchor)
            {
                double[] q1 = { Vq1.x, Vq1.y, Vq1.z };
                double[] q2 = { Vq2.x, Vq2.y, Vq2.z };
                double best;
                // [修正] 暖启动：首圈全局搜，之后从上一圈锚点出发做局部细化。
                //   全局 argmin 每圈重搜会让相邻输入的极小点跳谷（实测最大跳 179.6°）
                //   ⇒ 前向映射不连续 ⇒ 雅可比不存在、反解失败。见 SearchFreedomAnchorWarm 注释。
                double[] warm = (k == 0) ? null : new double[] { vk.x, vk.y, vk.z };
                double[] a = SearchFreedomAnchorWarm(scale, q1, q2, warm, out best);
                anchor = new Vector3((float)a[0], (float)a[1], (float)a[2]);
            }
            else
            {
                anchor = GetVertexFromFourPoints(j1, j2, Vq1, Vq2);
            }
            if (anchor.sqrMagnitude < 1e-12f) anchor = Vq1;

            // 两段：起点弧（VA↔VD）与锚点弧（Vq1↔Vq2）
            Vector3[] pts1, pts2;
            double en1, en2;
            GetParabolaSegmentPoints(V, VA, VD, out pts1, out en1, numPointsPerArc);
            GetParabolaSegmentPoints(anchor, Vq1, Vq2, out pts2, out en2, numPointsPerArc);

            Arc a1, a2;
            BuildArc(V, VA, VD, out a1);  SetPsi(ref a1, ax1, ax2);
            BuildArc(anchor, Vq1, Vq2, out a2); SetPsi(ref a2, ax1, ax2);

            var st = new Step();
            st.k = k; st.start = vk; st.junction1 = j1; st.junction2 = j2;
            st.anchor = anchor; st.energy1 = en1; st.energy2 = en2; st.energySum = en1 + en2;
            st.moveDist = (anchor - vk).magnitude;
            st.arc1 = a1; st.arc2 = a2;
            res.steps.Add(st);
            res.iters = k + 1;

            if (st.moveDist < tol * Mathf.Max(1f, vk.magnitude))
            {
                res.converged = true;
                res.fixedPoint = anchor;
                break;
            }
            vk = anchor;                     // ← 闭环：锚点回灌成新起点
            res.fixedPoint = anchor;
        }
        return res;
    }

    // ==================================================================
    //  E. 逐点场 → 解析 Hessian → 刚度 → ABCDE（局部化，O(N)）
    // ==================================================================
    public struct Field
    {
        public float[] kappa1, kappa2, eDens, Vn;
    }

    public static float[] LogNormalize(double[] V)
    {
        int N = (V == null) ? 0 : V.Length;
        var o = new float[N];
        if (N == 0) return o;
        double lo = double.MaxValue, hi = double.MinValue;
        for (int i = 0; i < N; i++)
        {
            double lv = Math.Log(Math.Max(V[i], 1e-30));
            if (lv < lo) lo = lv;
            if (lv > hi) hi = lv;
        }
        double span = Math.Max(hi - lo, 1e-9);
        for (int i = 0; i < N; i++) o[i] = (float)((Math.Log(Math.Max(V[i], 1e-30)) - lo) / span);
        return o;
    }

    public static Field FillField(Arc a1, Arc a2, Vector2[] uvs)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var F = new Field { kappa1 = new float[N], kappa2 = new float[N], eDens = new float[N], Vn = new float[N] };
        if (N == 0) return F;
        double c1 = Math.Cos(a1.psi), s1 = Math.Sin(a1.psi);
        double c2 = Math.Cos(a2.psi), s2 = Math.Sin(a2.psi);
        var V = new double[N];
        for (int i = 0; i < N; i++)
        {
            double u = uvs[i].x, v = uvs[i].y;
            double p1 = a1.hasPsi ? (u * c1 + v * s1) : 0.0;
            double p2 = a2.hasPsi ? (u * c2 + v * s2) : 0.0;
            F.kappa1[i] = a1.ok ? (float)Kappa(a1, p1) : 1f;
            F.kappa2[i] = a2.ok ? (float)Kappa(a2, p2) : 1f;
            F.eDens[i] = (float)((a1.ok ? EnergyDensity(a1, p1) : 0.0)
                               + (a2.ok ? EnergyDensity(a2, p2) : 0.0));
            double kk = F.kappa1[i] * F.kappa2[i];
            V[i] = kk * kk;
        }
        F.Vn = LogNormalize(V);
        return F;
    }

    public struct Hess { public float[] H_uu, H_uv, H_vv; }

    public static Hess HessianFromArcs(Arc a1, Arc a2, Vector2[] uvs)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var H = new Hess { H_uu = new float[N], H_uv = new float[N], H_vv = new float[N] };
        if (N == 0) return H;
        double c1 = Math.Cos(a1.psi), s1 = Math.Sin(a1.psi);
        double c2 = Math.Cos(a2.psi), s2 = Math.Sin(a2.psi);
        for (int i = 0; i < N; i++)
        {
            double u = uvs[i].x, v = uvs[i].y;
            double p1 = a1.hasPsi ? (u * c1 + v * s1) : 0.0;
            double p2 = a2.hasPsi ? (u * c2 + v * s2) : 0.0;
            double k1 = a1.ok ? Kappa(a1, p1) : 0.0;
            double k2 = a2.ok ? Kappa(a2, p2) : 0.0;
            H.H_uu[i] = (float)(k1 * c1 * c1 + k2 * c2 * c2);
            H.H_uv[i] = (float)(k1 * c1 * s1 + k2 * c2 * s2);
            H.H_vv[i] = (float)(k1 * s1 * s1 + k2 * s2 * s2);
        }
        return H;
    }

    public static Complex[] StiffnessProjection(Vector2[] uvs, Hess H, float[] Vn)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var o = new Complex[N];
        for (int i = 0; i < N; i++)
        {
            double u = uvs[i].x, v = uvs[i].y;
            double re = 0.5 * (H.H_uu[i] * u + H.H_uv[i] * v);
            double im = 0.5 * (H.H_uv[i] * u + H.H_vv[i] * v);
            float wgt = (Vn == null) ? 1f : Vn[i];
            o[i] = new Complex(wgt * re, wgt * im);
        }
        return o;
    }

    /// <summary>能量的解析复梯度：e(p) = k²(1+k²p²)^{−5/2}，p = u cosψ + v sinψ
    /// ⇒ W_能量 = ½ e′(p)·e^{−iψ}，e′(p) = −5k⁴p(1+k²p²)^{−7/2}（不需要差分）</summary>
    public static Complex[] EnergyGradient(Arc a, Vector2[] uvs)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var o = new Complex[N];
        if (N == 0) return o;
        double c = Math.Cos(a.psi), s = Math.Sin(a.psi);
        double k2 = a.k * a.k, k4 = k2 * k2;
        for (int i = 0; i < N; i++)
        {
            double u = uvs[i].x, v = uvs[i].y;
            double p = a.hasPsi ? (u * c + v * s) : 0.0;
            double t = 1.0 + k2 * p * p;
            double dp = -5.0 * k4 * p / (t * t * t * Math.Sqrt(t));
            o[i] = new Complex(0.5 * dp * c, -0.5 * dp * s);
        }
        return o;
    }

    public struct Channels5
    {
        public Complex A, B, C, D, E;
        public int N;
        public double ResidualRms, CondEst;
        public bool ok;
    }

    public static Channels5 Fit5(Vector2[] uvs, Complex[] W)
    {
        var res = new Channels5();
        int N = (uvs == null) ? 0 : uvs.Length;
        if (N < 5 || W == null || W.Length != N) return res;
        const int n = 5;
        var XtX = new Complex[n, n];
        var Xtf = new Complex[n];
        for (int i = 0; i < N; i++)
        {
            Complex z = new Complex(uvs[i].x, uvs[i].y);
            Complex zb = Complex.Conjugate(z);
            var row = new Complex[n];
            row[0] = z; row[1] = zb; row[2] = z * z; row[3] = zb * zb; row[4] = z * zb;
            for (int r = 0; r < n; r++)
            {
                for (int c = 0; c < n; c++) XtX[r, c] += Complex.Conjugate(row[r]) * row[c];
                Xtf[r] += Complex.Conjugate(row[r]) * W[i];
            }
        }
        double cond;
        var sol = Solve5(XtX, Xtf, out cond);
        if (double.IsNaN(sol[0].Real)) return res;
        res.A = sol[0]; res.B = sol[1]; res.C = sol[2]; res.D = sol[3]; res.E = sol[4];
        res.N = N; res.CondEst = cond; res.ok = true;
        double acc = 0;
        for (int i = 0; i < N; i++)
        {
            Complex z = new Complex(uvs[i].x, uvs[i].y);
            Complex zb = Complex.Conjugate(z);
            Complex fit = res.A * z + res.B * zb + res.C * (z * z) + res.D * (zb * zb) + res.E * (z * zb);
            Complex d = W[i] - fit;
            acc += d.Real * d.Real + d.Imaginary * d.Imaginary;
        }
        res.ResidualRms = Math.Sqrt(acc / N);
        return res;
    }

    static Complex[] Solve5(Complex[,] A, Complex[] b, out double cond)
    {
        const int n = 5;
        var aug = new Complex[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) aug[i, j] = A[i, j];
            aug[i, n] = b[i];
        }
        double pmin = double.MaxValue, pmax = 0.0;
        for (int i = 0; i < n; i++)
        {
            int piv = i;
            for (int r = i + 1; r < n; r++) if (aug[r, i].Magnitude > aug[piv, i].Magnitude) piv = r;
            if (piv != i)
                for (int c = 0; c < n + 1; c++)
                { Complex t = aug[i, c]; aug[i, c] = aug[piv, c]; aug[piv, c] = t; }
            double pv = aug[i, i].Magnitude;
            if (pv < pmin) pmin = pv;
            if (pv > pmax) pmax = pv;
            if (pv < 1e-300)
            {
                cond = double.PositiveInfinity;
                var bad = new Complex[n];
                for (int q = 0; q < n; q++) bad[q] = new Complex(double.NaN, double.NaN);
                return bad;
            }
            for (int r = i + 1; r < n; r++)
            {
                Complex f = aug[r, i] / aug[i, i];
                for (int c = i; c < n + 1; c++) aug[r, c] -= f * aug[i, c];
            }
        }
        cond = (pmin > 0.0) ? pmax / pmin : double.PositiveInfinity;
        var x = new Complex[n];
        for (int r = n - 1; r >= 0; r--)
        {
            Complex t = aug[r, n];
            for (int c = r + 1; c < n; c++) t -= aug[r, c] * x[c];
            x[r] = t / aug[r, r];
        }
        return x;
    }

    // ==================================================================
    //  F. 叶面基（与 MapDoubleConeToLeaf 一致）
    // ==================================================================
    public static void LeafFrame(Vector3 v3, out Vector3 ax1, out Vector3 ax2)
    {
        ax1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (ax1.sqrMagnitude < 1e-8f) ax1 = Vector3.Cross(v3, Vector3.forward).normalized;
        ax2 = Vector3.Cross(v3, ax1).normalized;
    }

    /// <summary>残差向量在叶面基下的方位角（供 SetPsi 的 useResidual 分支）</summary>
    public static bool ResidualPsi(Vector3 v3, Vector3 vss, Vector3 ax1, Vector3 ax2, out double psi)
    {
        psi = 0.0;
        Vector3 perp = vss - Vector3.Dot(vss, v3) * v3;
        if (perp.magnitude < 1e-6f) return false;
        psi = Math.Atan2(Vector3.Dot(perp, ax2), Vector3.Dot(perp, ax1));
        return true;
    }

    // ==================================================================
    //  G. 小工具（3 元数组）
    // ==================================================================
    static double[] Normalize(double[] v, out double n)
    {
        n = Norm(v);
        var o = new double[3];
        if (n < 1e-300) return o;
        for (int i = 0; i < 3; i++) o[i] = v[i] / n;
        return o;
    }
    static double Norm(double[] v) { return Math.Sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
    static double[] Sub(double[] a, double[] b) { return new double[] { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
    static double Dot3(double[] a, double[] b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    static double[] Add(double[] a, double[] b) { return new double[] { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
    static double[] Scale(double[] a, double s) { return new double[] { a[0] * s, a[1] * s, a[2] * s }; }
    static double[] Cross(double[] a, double[] b)
    {
        return new double[] { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
    }
    // ==================================================================
    //  H. 段级版：每段一个量，直接参与
    //     —— 放弃 uvs / 逐点场 / 透镜体积 / Hessian / K 近邻
    //     权重与通道都只由抛物线的闭式量给出，规模 O(段数)
    // ==================================================================

    /// <summary>段间联通量：相邻两个残差向量（经抛物线定式）之间的"接通程度"</summary>
    public struct Link
    {
        public double linkDist;      // |anchor_{k+1} − anchor_k|
        public double kappaMinus;    // 上一段在交接处的曲率
        public double kappaPlus;     // 本段在交接处的曲率
        public double crease;        // |κ⁻ − κ⁺|（Weierstrass–Erdmann 失配）
        public double bend;          // 本段弯曲能量 ∫κ²ds（闭式）
        public bool ok;
    }

    public static Link SegmentLink(Arc aPrev, Arc aNext, Vector3 anchorPrev, Vector3 anchorNext)
    {
        var L = new Link();
        L.linkDist = (anchorNext - anchorPrev).magnitude;
        L.kappaMinus = (aPrev.ok) ? Kappa(aPrev, aPrev.vB) : 0.0;
        L.kappaPlus = (aNext.ok) ? Kappa(aNext, aNext.vA) : 0.0;
        L.crease = CreaseMoment(L.kappaMinus, L.kappaPlus);
        L.bend = (aNext.ok) ? BendEnergy(aNext, aNext.vA, aNext.vB) : 0.0;
        L.ok = aNext.ok;
        return L;
    }

    /// <summary>
    /// 段权重：一个数，直接参与（不展开成逐点）。
    /// 单调递减：这一段"联通越差/越弯"，权重越小。三个系数是可调参数组，
    /// 与残差序列、四元数、ABCDE 各自的参数互不混杂。
    /// </summary>
    public static double SegmentWeight(Link L,
                                       double wCrease = 2.0, double wBend = 1.0, double wLink = 1.0)
    {
        double d = wCrease * L.crease + wBend * L.bend + wLink * L.linkDist;
        return 1.0 / (1.0 + d);
    }

    /// <summary>跨段 log 秩归一化到 [0,1]（语义同上面的 LogNormalize，但返回 double[]）。
    /// [修正] 原名也叫 LogNormalize(double[]) ⇒ 与上面的 float[] 版构成
    ///        「仅返回类型不同」的重复定义，C# 直接报 CS0111，整个 pwx.cs 编译不过。
    ///        改成 LogNormalizeSeg；全仓无调用者，改名不影响任何行为。</summary>
    public static double[] LogNormalizeSeg(double[] V)
    {
        int N = (V == null) ? 0 : V.Length;
        var o = new double[N];
        if (N == 0) return o;
        double lo = double.MaxValue, hi = double.MinValue;
        for (int i = 0; i < N; i++)
        {
            double lv = Math.Log(Math.Max(V[i], 1e-30));
            if (lv < lo) lo = lv;
            if (lv > hi) hi = lv;
        }
        double span = Math.Max(hi - lo, 1e-9);
        for (int i = 0; i < N; i++) o[i] = (Math.Log(Math.Max(V[i], 1e-30)) - lo) / span;
        return o;
    }

    /// <summary>段级五通道：沿段序号的差分读出（不需要点集）</summary>
    public struct SegChannels
    {
        public int k;
        public Complex A, B, C, D, E;
        public double dE;        // 各向同性那一维的原始实部（|z|² 是实数列）
        public double W;         // 该段权重，直接乘进通道
        public bool ok;
    }

    /// <summary>
    /// 由"每段一个复场值"给出五通道：
    ///   一阶差分 Δ_k  = f_{k+1} − f_k             → 线性通道
    ///   二阶差分 Δ²_k = f_{k+1} − 2f_k + f_{k−1}   → 二次通道
    /// 一维轨迹上每阶只有 2 个实自由度，映射到 5 个通道是**约定**，此处显式固定
    /// （实部/虚部 → A/B、C/D；模长 → E 各向同性），不隐式混参数。
    /// </summary>
    public static SegChannels ChannelsFromSequence(Complex[] f, double[] W, int k)
    {
        var r = new SegChannels();
        r.k = k;
        r.W = (W != null && k >= 0 && k < W.Length) ? W[k] : 1.0;
        int n = (f == null) ? 0 : f.Length;
        if (k <= 0 || k >= n - 1) return r;

        Complex d1 = f[k + 1] - f[k];
        Complex d2 = f[k + 1] - 2.0 * f[k] + f[k - 1];

        r.A = new Complex(d1.Real * r.W, 0.0);
        r.B = new Complex(0.0, d1.Imaginary * r.W);
        r.C = new Complex(d2.Real * 0.5 * r.W, 0.0);
        r.D = new Complex(0.0, d2.Imaginary * 0.5 * r.W);
        r.dE = d2.Magnitude * 0.5;
        r.E = new Complex(r.dE * r.W, 0.0);
        r.ok = true;
        return r;
    }

    /// <summary>段级结果合成一个复数项：与残差项、四元数项平级，直接进 totalGrad</summary>
    public static Complex SegmentTerm(SegChannels c, Complex z)
    {
        Complex zb = Complex.Conjugate(z);
        return c.A * z + c.B * zb + c.C * (z * z) + c.D * (zb * zb) + c.E * (z * zb);
    }

    static double[] Orthonormal(double[] v)
    {
        double[] t = (Math.Abs(v[0]) < 0.9) ? new double[] { 1, 0, 0 } : new double[] { 0, 1, 0 };
        double[] c = Cross(v, t);
        double n;
        return Normalize(c, out n);
    }

    // ==================================================================
    //  J. 条件场势 + 轨迹场势 的平衡（拉格朗日修正）
    //
    //  条件场势 U_cond(a) = en1 + en2(a)
    //      en1 = 第一段弧 (v_final, V_A, V_D) 的弯曲能量  ← 【与 a 无关】，实测位级不变
    //      en2(a) = 第二段弧 (a, j1, j2) 的弯曲能量        ← 唯一随锚点变的部分
    //      弦 (j1, j2) = 交接处（FindIntersections 的真交点）
    //      ⇒ ∇U_cond = ∇en2，拉格朗日修正只作用在第二段
    //
    //  轨迹场势 g(a) = ½|a − target|²   （target = 你实际要走的轨迹点）
    //
    //  拉格朗日静止点： ∇U_cond(a*) + λ·∇g(a*) = 0
    //
    //  实测结论（python/pwx_equilibrium.py，已在独立台架复现）：
    //    ★ 没有【有限 λ】的精确平衡点：
    //      在 a*(λ) = argmin[U_cond + λg] 处恒有 λ_eff := |∇U_cond|/|∇g| ≡ scale·λ
    //      ⇒ h(λ) = λ − λ_eff = −(scale−1)·λ 恒不为 0；g = 0 只在 λ→∞ 达到。
    //      原因：球面切平面梯度里 |∇g| ≤ |a−target|，锚点越贴轨迹分母越小 ⇒ λ_eff→∞。
    //    ★ 但【方向上的平衡是精确的】：cos∠(∇U_cond, ∇g) = −1.000000（λ>0 时），
    //      比值恰为 λ_eff ⇒ 每个 λ 都给出一个精确静止点。
    //    ⇒ 可用的是【一参数平衡族】：λ ↔ 剩余距离 |a*−target| 一一对应。
    //      scale=1.31 实测：λ=1→0.3163、5→0.1728、20→0.0876、100→0.0302、
    //                       500→0.0076、2000→0.0020（= 目标步长的 0.74%）
    // ==================================================================

    /// <summary>平衡族的一个成员</summary>
    public struct EquilibriumPoint
    {
        public double lam;          // 约束力大小（λ=0 ⇒ 纯黎曼下降，无修正）
        public Vector3 anchor;      // 该 λ 下的静止点 a*(λ)
        public double distToTarget; // |a* − target|，λ 越大越小
        public double Ucond;        // en1 + en2(a*)
        public double lamEff;       // |∇U_cond| / |∇g|（应 = scale·λ）
        public double cosAngle;     // cos∠(∇U_cond, ∇g)，应 = −1
        public double en1, en2;
        public double kappa;        // Kappa(arc2, vB)，供 w·κ·z_k 用
        public bool ok;
    }

    /// <summary>
    /// 条件场势：由 (锚点, 残差) 走 Vss1 → 求交 → 弦 (j1,j2)，
    /// 给出 en1（常数）与 en2(a)（随锚点变）。
    /// </summary>
    public static bool CondFields(Vector3 anchor, Vector3 res, float zLength,
                                  out Vector3 j1, out Vector3 j2,
                                  out double en1, out int status)
    {
        j1 = j2 = Vector3.zero; en1 = 0.0; status = -1;
        Vector3 V, VA, VD, Vq1, Vq2;
        Quaternion Rtot;
        Vss1(anchor.normalized, res, zLength, out V, out VA, out VD, out Vq1, out Vq2, out Rtot);

        Arc arc1;
        BuildArc(V, VA, VD, out arc1);
        if (!arc1.ok) return false;
        en1 = BendEnergy(arc1, arc1.vA, arc1.vB);

        Vector3 v_c = V - VA - V.normalized * (1f - zLength);
        Vector3 v_c1 = V + VA;
        Vector3 V_3 = Vector3.Cross(V, res).normalized;
        Vector3 out1, out2;
        bool hit = FindIntersections(V, VA, V_3, v_c, v_c1, out out1, out out2);
        // status: 0 = 有真交点；1 = 显式降级（退回弦端点）
        status = hit ? 0 : 1;
        j1 = hit ? out1 : v_c;
        j2 = hit ? out2 : v_c1;
        return true;
    }

    /// <summary>en2(a) = 三点 (a, j1, j2) 定出的抛物线的弯曲能量</summary>
    public static double CondEnergy2(Vector3 a, Vector3 j1, Vector3 j2, out double kappa)
    {
        kappa = 0.0;
        Arc arc;
        BuildArc(a, j1, j2, out arc);
        if (!arc.ok) return double.PositiveInfinity;
        kappa = arc.k;
        return BendEnergy(arc, arc.vA, arc.vB);
    }

    static double Ucond(Vector3 a, Vector3 j1, Vector3 j2, double en1, out double kappa)
    {
        return en1 + CondEnergy2(a, j1, j2, out kappa);
    }

    /// <summary>球面切平面梯度：(∂U/∂t1, ∂U/∂t2)，中心差分</summary>
    static void SphereGrad(Func<Vector3, double> f, Vector3 u, float scale,
                           out double g1, out double g2, out Vector3 t1, out Vector3 t2)
    {
        LeafFrame(u, out t1, out t2);
        if (t1.sqrMagnitude < 1e-12f) { t1 = Vector3.right; t2 = Vector3.forward; }
        const float h = 1e-5f;
        g1 = (f(((u + h * t1).normalized) * scale) - f(((u - h * t1).normalized) * scale)) / (2f * h);
        g2 = (f(((u + h * t2).normalized) * scale) - f(((u - h * t2).normalized) * scale)) / (2f * h);
        if (double.IsNaN(g1) || double.IsInfinity(g1)) g1 = 0.0;
        if (double.IsNaN(g2) || double.IsInfinity(g2)) g2 = 0.0;
    }

    /// <summary>
    /// 纯黎曼梯度下降：在球面 |a| = scale 上最小化 U_cond(a)。**不带任何目标**。
    /// 这就是"没有目标时锚点按黎曼梯度正常下降"的那一步。
    /// </summary>
    public static Vector3 RiemannDescentUcond(Vector3 anchor, Vector3 res, float zLength,
                                              float scale, out double energy,
                                              int iters = 600, double step0 = 0.15,
                                              double gradTol = 1e-12)
    {
        energy = double.PositiveInfinity;
        Vector3 j1, j2;
        double en1;
        int status;
        if (!CondFields(anchor, res, zLength, out j1, out j2, out en1, out status))
            return Vector3.zero;

        Func<Vector3, double> f = (x) =>
        {
            double kp;
            return Ucond(x, j1, j2, en1, out kp);
        };

        Vector3 u = anchor.normalized;
        double cur = f(u * scale);
        for (int it = 0; it < iters; it++)
        {
            double d1, d2;
            Vector3 t1, t2;
            SphereGrad(f, u, scale, out d1, out d2, out t1, out t2);
            double gn = Math.Sqrt(d1 * d1 + d2 * d2);
            if (!(gn < double.MaxValue) || gn < gradTol) break;
            Vector3 ghat = (-(float)d1 * t1 - (float)d2 * t2).normalized;
            double st = step0, ok = 0.0;
            for (int k = 0; k < 40; k++)
            {
                Vector3 cand = ((float)Math.Cos(st) * u + (float)Math.Sin(st) * ghat).normalized;
                if (f(cand * scale) < cur - 1e-15) { ok = st; break; }
                st *= 0.5;
            }
            if (ok == 0.0) break;
            u = ((float)Math.Cos(ok) * u + (float)Math.Sin(ok) * ghat).normalized;
            cur = f(u * scale);
        }
        energy = cur;
        return u * scale;
    }

    /// <summary>
    /// 解平衡族：对每个 λ 求 a*(λ) = argmin_a [ U_cond(a) + λ·g(a) ]，g = ½|a−target|²。
    /// 返回该 λ 下的静止点及其力学指标（lamEff / cosAngle 用于验证平衡）。
    /// λ = 0 ⇒ 退化为纯黎曼下降（无修正），等价于 RiemannDescentUcond。
    /// </summary>
    public static EquilibriumPoint Equilibrium(Vector3 anchor, Vector3 res, Vector3 target,
                                               float zLength, float scale, double lam,
                                               int iters = 600, double step0 = 0.15)
    {
        var r = new EquilibriumPoint();
        r.ok = false; r.lam = lam;
        Vector3 j1, j2;
        double en1;
        int status;
        if (!CondFields(anchor, res, zLength, out j1, out j2, out en1, out status))
            return r;
        Vector3 tgt = target;
        r.en1 = en1;

        Func<Vector3, double> f = (x) =>
        {
            double kp;
            double u = Ucond(x, j1, j2, en1, out kp);
            double dx = x.x - tgt.x, dy = x.y - tgt.y, dz = x.z - tgt.z;
            return u + lam * 0.5 * (dx * dx + dy * dy + dz * dz);
        };

        Vector3 uu = anchor.normalized;
        double cur = f(uu * scale);
        for (int it = 0; it < iters; it++)
        {
            double d1, d2;
            Vector3 t1, t2;
            SphereGrad(f, uu, scale, out d1, out d2, out t1, out t2);
            double gn = Math.Sqrt(d1 * d1 + d2 * d2);
            if (!(gn < double.MaxValue) || gn < 1e-12) break;
            Vector3 ghat = (-(float)d1 * t1 - (float)d2 * t2).normalized;
            double st = step0, ok = 0.0;
            for (int k = 0; k < 40; k++)
            {
                Vector3 cand = ((float)Math.Cos(st) * uu + (float)Math.Sin(st) * ghat).normalized;
                if (f(cand * scale) < cur - 1e-15) { ok = st; break; }
                st *= 0.5;
            }
            if (ok == 0.0) break;
            uu = ((float)Math.Cos(ok) * uu + (float)Math.Sin(ok) * ghat).normalized;
            cur = f(uu * scale);
        }

        Vector3 a = uu * scale;
        double kappa;
        r.en2 = CondEnergy2(a, j1, j2, out kappa);
        r.Ucond = en1 + r.en2;
        r.kappa = kappa;
        r.anchor = a;
        r.distToTarget = (a - tgt).magnitude;

        // 力学指标：∇U_cond 与 ∇g 的夹角，以及静止点自身要求的乘子 |∇U|/|∇g|
        Func<Vector3, double> fU = (x) => { double kx; return Ucond(x, j1, j2, en1, out kx); };
        double a1, a2, b1, b2;
        Vector3 ta, tb, tc, td;
        SphereGrad(fU, a.normalized, scale, out a1, out a2, out ta, out tb);
        Func<Vector3, double> fG = (x) =>
        {
            double dx = x.x - tgt.x, dy = x.y - tgt.y, dz = x.z - tgt.z;
            return 0.5 * (dx * dx + dy * dy + dz * dz);
        };
        SphereGrad(fG, a.normalized, scale, out b1, out b2, out tc, out td);
        double nU = Math.Sqrt(a1 * a1 + a2 * a2);
        double nG = Math.Sqrt(b1 * b1 + b2 * b2);
        if (nU > 1e-14 && nG > 1e-14)
        {
            double dot = (a1 * b1 + a2 * b2) / (nU * nG);
            r.cosAngle = Math.Max(-1.0, Math.Min(1.0, dot));
            r.lamEff = nU / nG;
        }
        else { r.cosAngle = 0.0; r.lamEff = double.PositiveInfinity; }
        r.ok = true;
        return r;
    }

    /// <summary>
    /// 扫一整族 λ，给出 λ ↔ 剩余距离 |a*−target| 的对应表。
    /// 这就是本定式下"条件场势 vs 轨迹场势"的可选均衡（没有有限 λ 的精确平衡点，
    /// 见本节开头说明）。调用方按需要的贴合度挑 λ。
    /// </summary>
    public static List<EquilibriumPoint> EquilibriumFamily(Vector3 anchor, Vector3 res,
                                                           Vector3 target,
                                                           float zLength, float scale,
                                                           double[] lams = null,
                                                           int iters = 600)
    {
        if (lams == null) lams = new double[] { 0.0, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0, 500.0, 2000.0 };
        var list = new List<EquilibriumPoint>();
        for (int i = 0; i < lams.Length; i++)
            list.Add(Equilibrium(anchor, res, target, zLength, scale, lams[i], iters));
        return list;
    }

    // ==================================================================
    //  I. 黎曼细搜：切平面梯度 + 测地线步长线搜
    //     取代"8 向盲试"：方向精确（非 π/4 量化），步长由一维线搜给出
    //     每步求值次数 ≈ 4（梯度中心差分）+ 2·iterations（线搜），比 8 向盲试换得更快收敛
    // ==================================================================

    /// <summary>E₂(u) = SecondLayerEnergy(scale·u, q1, q2)，u 为单位方向</summary>
    static double EnergyAtUnit(Vector3 u, float scale, Vector3 q1, Vector3 q2)
    {
        // [修正] 原为 SecondLayerEnergy(u.normalized*scale, q1, q2) —— 该方法收 double[]，
        //        直接传 Vector3 报 CS1503，第 I 节（黎曼细搜）编译不过。此处补转换。
        Vector3 p = u.normalized * scale;
        return SecondLayerEnergy(new double[] { p.x, p.y, p.z },
                                 new double[] { q1.x, q1.y, q1.z },
                                 new double[] { q2.x, q2.y, q2.z });
    }

    /// <summary>切平面 (t1,t2) 上的黎曼梯度：中心差分，4 次求值（已在切平面内）</summary>
    static Vector3 RiemannGrad(Vector3 u, Vector3 t1, Vector3 t2,
                               float scale, Vector3 q1, Vector3 q2, double eps = 1e-5)
    {
        double g1 = (EnergyAtUnit((u + (float)eps * t1).normalized, scale, q1, q2)
                   - EnergyAtUnit((u - (float)eps * t1).normalized, scale, q1, q2)) / (2 * eps);
        double g2 = (EnergyAtUnit((u + (float)eps * t2).normalized, scale, q1, q2)
                   - EnergyAtUnit((u - (float)eps * t2).normalized, scale, q1, q2)) / (2 * eps);
        if (double.IsNaN(g1) || double.IsInfinity(g1)) g1 = 0.0;
        if (double.IsNaN(g2) || double.IsInfinity(g2)) g2 = 0.0;
        return (float)g1 * t1 + (float)g2 * t2;
    }

    /// <summary>沿大圆 u(h)=cos h·u + sin h·ĝ 的一维线搜（黄金分割），返回步长 h</summary>
    static double LineSearchGeodesic(Vector3 u, Vector3 ghat, double hMax,
                                     float scale, Vector3 q1, Vector3 q2, int iters = 20)
    {
        if (hMax <= 1e-12) return 0.0;
        const double gr = 0.6180339887498949;
        double a = 0.0, b = hMax;
        double c = b - gr * (b - a), d = a + gr * (b - a);
        double Fc = EnergyAtUnit(((float)Math.Cos(c) * u + (float)Math.Sin(c) * ghat), scale, q1, q2);
        double Fd = EnergyAtUnit(((float)Math.Cos(d) * u + (float)Math.Sin(d) * ghat), scale, q1, q2);
        for (int i = 0; i < iters; i++)
        {
            if (Fc < Fd)
            { b = d; d = c; Fd = Fc; c = b - gr * (b - a); Fc = EnergyAtUnit(((float)Math.Cos(c) * u + (float)Math.Sin(c) * ghat), scale, q1, q2); }
            else
            { a = c; c = d; Fc = Fd; d = a + gr * (b - a); Fd = EnergyAtUnit(((float)Math.Cos(d) * u + (float)Math.Sin(d) * ghat), scale, q1, q2); }
        }
        return 0.5 * (a + b);
    }

    /// <summary>
    /// 黎曼细搜：从 from 出发，用切平面梯度定方向、测地线线搜定步长，
    /// 逐步移动并记录整条轨迹（path / energies / steps）。
    /// 起点是给定的 from（上一圈锚点；首圈给 v3），不重新撒点。
    /// </summary>
    public static List<Vector3> FineWalkGrad(Vector3 from, float scale, Vector3 q1, Vector3 q2,
                                             out List<double> energies, out List<double> steps,
                                             double h0 = 0.25, int maxStep = 200,
                                             double hMin = 1e-6, double gradTol = 1e-7)
    {
        var path = new List<Vector3>();
        energies = new List<double>();
        steps = new List<double>();
        if (scale <= 1e-12f) return path;

        Vector3 cur = (from.sqrMagnitude < 1e-12f) ? Vector3.up : from.normalized;
        double h = h0;
        double e = EnergyAtUnit(cur, scale, q1, q2);
        path.Add(cur * scale); energies.Add(e); steps.Add(h);
        if (double.IsInfinity(e) || double.IsNaN(e)) return path;

        for (int it = 0; it < maxStep; it++)
        {
            Vector3 t0 = (Math.Abs(cur.x) < 0.9f) ? Vector3.right : Vector3.up;
            Vector3 t1 = Vector3.Cross(cur, t0).normalized;
            Vector3 t2 = Vector3.Cross(cur, t1);

            Vector3 g = RiemannGrad(cur, t1, t2, scale, q1, q2);
            double gn = g.magnitude;
            if (gn < gradTol) break;                       // 已到驻点

            Vector3 ghat = (-g / (float)gn);               // 下降方向 = −∇
            double hMax = Math.Min(2.0 * h, Math.PI / 2);
            double hOpt = LineSearchGeodesic(cur, ghat, hMax, scale, q1, q2, 20);
            if (hOpt < hMin) break;

            Vector3 next = ((float)Math.Cos(hOpt) * cur + (float)Math.Sin(hOpt) * ghat).normalized;
            double eNext = EnergyAtUnit(next, scale, q1, q2);
            if (!(eNext < e)) break;                       // 线搜后仍无下降 ⇒ 停

            cur = next; e = eNext; h = hOpt;
            path.Add(cur * scale); energies.Add(e); steps.Add(h);
        }
        return path;
    }
}
