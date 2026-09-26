// ==================================================================
//  sjypw.cs —— 抛物线常量版全流程所需的全部函数
//
//  设计要点（与 legacy/sjy.cs、v2sjy.cs 的关系）：
//    · 抛物线弧 = 七个常量 (L, Z, k, e1, e2, vA, vB)，不再采点
//    · 叶面逐点场走一次投影  p_i = u_i cosψ + v_i sinψ   → O(N)
//      κ(p) = k/(1+k²p²)^{3/2}    能量密度 e(p) = k²/(1+k²p²)^{5/2}
//    · Hessian 解析装配 H = κ₁n̂₁⊗n̂₁ + κ₂n̂₂⊗n̂₂，取代 K 近邻拟合
//    · 五通道最小二乘 W = A z + B z̄ + C z² + D z̄² + E z z̄
//    · 概率 ↔ 焦点闭环：p = exp(−d²/(2σ²))  ⇔  d = σ√(−2 ln p)
//
//  依赖：UnityEngine + System.Numerics + System。不用 MathNet / Numerics.NET。
// ==================================================================
using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public static class Sjypw
{
    // ==================================================================
    //  1. 抛物线弧的常量
    // ==================================================================
    public struct Arc
    {
        public double L;        // 拱高 = |anchor|
        public double Z;        // 半弦长 = |perp|/2
        public double k;        // 顶点曲率 = 2L/Z² = 1/(2p)
        public Vector3 e1;      // 轴向（原点 -> anchor）
        public Vector3 e2;      // 横向（弦的垂直分量）
        public double vA, vB;   // 两端点横向坐标（vB − vA = 2Z）
        public double psi;      // e2 在叶面基 (ax1,ax2) 下的方位角
        public bool hasPsi;     // false ⇒ e2 在叶面内投影退化
        public bool ok;
    }

    /// <summary>由 (anchor, q1, q2) 定出弧常量。与 AnchorLeastAction.BuildSecondLayer 同一套。</summary>
    public static bool BuildArc(Vector3 anchor, Vector3 q1, Vector3 q2, out Arc a)
    {
        a = new Arc();
        a.psi = 0.0; a.hasPsi = false; a.ok = false;

        double na = anchor.magnitude;
        if (na < 1e-12) return false;
        Vector3 e1 = anchor / (float)na;

        Vector3 d = q2 - q1;
        Vector3 perp = d - Vector3.Dot(d, e1) * e1;
        double np = perp.magnitude;
        if (np < 1e-12) return false;
        Vector3 e2 = perp / (float)np;

        a.e1 = e1; a.e2 = e2;
        a.L = na;
        a.Z = np * 0.5;
        a.k = 2.0 * a.L / (a.Z * a.Z);
        a.vA = Vector3.Dot(q1, e2);
        a.vB = Vector3.Dot(q2, e2);
        a.ok = true;
        return true;
    }

    /// <summary>e2 投到叶面基 (ax1,ax2) 得 ψ。退化时置 hasPsi=false，调用方改用常数权重。</summary>
    public static void SetPsi(ref Arc a, Vector3 ax1, Vector3 ax2, bool useResidual = false, Vector3 residual = default(Vector3))
    {
        Vector3 dir = a.e2;
        if (useResidual) dir = residual;                 // 可选：直接用残差方向定 ψ
        double c = Vector3.Dot(dir, ax1);
        double s = Vector3.Dot(dir, ax2);
        double m = Math.Sqrt(c * c + s * s);
        if (m < 1e-9) { a.psi = 0.0; a.hasPsi = false; return; }
        a.psi = Math.Atan2(s / m, c / m);
        a.hasPsi = true;
    }

    // 闭式量
    public static double VertexCurvature(double L, double Z) { return 2.0 * L / (Z * Z); }
    public static double FocalParameter(double L, double Z) { return Z * Z / (4.0 * L); }

    /// <summary>κ(p) = k/(1+k²p²)^{3/2}</summary>
    public static double Kappa(Arc a, double p)
    {
        double t = 1.0 + a.k * a.k * p * p;
        return a.k / (t * Math.Sqrt(t));
    }

    /// <summary>能量密度（∫κ²ds 的被积函数）= k²/(1+k²p²)^{5/2}</summary>
    public static double EnergyDensity(Arc a, double p)
    {
        double t = 1.0 + a.k * a.k * p * p;
        return a.k * a.k / (t * t * Math.Sqrt(t));
    }

    static double EnergyAnti(Arc a, double v)
    {
        double k2 = a.k * a.k;
        double t = 1.0 + k2 * v * v;
        return k2 * v * (3.0 + 2.0 * k2 * v * v) / (3.0 * t * Math.Sqrt(t));
    }

    /// <summary>弯曲能量 ∫_{v0}^{v1} κ²ds（闭式，等价于 Simpson 版 ComputeBendEnergy）</summary>
    public static double BendEnergy(Arc a, double v0, double v1)
    {
        return EnergyAnti(a, v1) - EnergyAnti(a, v0);
    }

    /// <summary>角条件：弧上曲率等于 κ_target 的位置 v² = ((k/κ_t)^{2/3} − 1)/k²</summary>
    public static bool TrySolveCornerByCurvature(Arc a, double kappaTarget, out double v)
    {
        v = 0.0;
        if (kappaTarget <= 0.0 || kappaTarget > a.k) return false;
        double r = Math.Pow(a.k / kappaTarget, 2.0 / 3.0) - 1.0;
        if (r < 0.0) return false;
        v = Math.Sqrt(r) / a.k;
        return true;
    }

    /// <summary>折痕力矩：两侧曲率差。0 = 完全合并</summary>
    public static double CreaseMoment(double kappaMinus, double kappaPlus)
    {
        return Math.Abs(kappaMinus - kappaPlus);
    }

    // ==================================================================
    //  2. 逐点场（O(N)，无采样、无最近邻）
    // ==================================================================
    public struct Field
    {
        public float[] kappa1, kappa2;   // 两条弧在各 uv 点的曲率
        public float[] eDens;            // 两条弧能量密度之和
        public float[] Vn;               // 刚度权重 = LogNormalize(κ₁²κ₂²)
    }

    /// <summary>V -> [0,1] 的 log 秩归一化（与 LensVolumeSimple.LogNormalize 同义）</summary>
    public static float[] LogNormalize(double[] V)
    {
        int N = (V == null) ? 0 : V.Length;
        var outp = new float[N];
        if (N == 0) return outp;
        double lo = double.MaxValue, hi = double.MinValue;
        for (int i = 0; i < N; i++)
        {
            double lv = Math.Log(Math.Max(V[i], 1e-30));
            if (lv < lo) lo = lv;
            if (lv > hi) hi = lv;
        }
        double span = Math.Max(hi - lo, 1e-9);
        for (int i = 0; i < N; i++)
            outp[i] = (float)((Math.Log(Math.Max(V[i], 1e-30)) - lo) / span);
        return outp;
    }

    public static Field FillField(Arc a1, Arc a2, Vector2[] uvs)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var F = new Field
        {
            kappa1 = new float[N],
            kappa2 = new float[N],
            eDens = new float[N],
            Vn = new float[N]
        };
        if (N == 0) return F;

        double c1 = Math.Cos(a1.psi), s1 = Math.Sin(a1.psi);
        double c2 = Math.Cos(a2.psi), s2 = Math.Sin(a2.psi);
        var V = new double[N];

        for (int i = 0; i < N; i++)
        {
            double u = uvs[i].x, v = uvs[i].y;
            double p1 = a1.hasPsi ? (u * c1 + v * s1) : 0.0;   // 一次两分量点乘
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

    // ==================================================================
    //  3. Hessian 与刚度项
    // ==================================================================
    public struct Hess { public float[] H_uu, H_uv, H_vv; }

    /// <summary>H = κ₁n̂₁⊗n̂₁ + κ₂n̂₂⊗n̂₂，n̂_j = (cos ψ_j, sin ψ_j)</summary>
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

    /// <summary>刚度 × 曲率：W = Vn · ½·H·(u,v)（与 StiffnessProjectionFromH 同式）</summary>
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

    /// <summary>复梯度：½(∂u − i∂v)，与 sjy.cs 的 AB_vals / quatGrad 约定一致</summary>
    public static Complex[] ComplexGradient(Vector2[] uvs, float[] f, int K = 12)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var o = new Complex[N];
        if (N == 0) return o;

        int k = Math.Min(K, N - 1);
        for (int i = 0; i < N; i++)
        {
            // 取 K 近邻（按 uv 距离，含自身，最小二乘带常数项）
            int[] idx = NearestK(uvs, i, k + 1);
            int m = idx.Length;
            if (m < 3) { o[i] = Complex.Zero; continue; }

            double suu = 0, suv = 0, svv = 0, sfu = 0, sfv = 0;
            for (int t = 0; t < m; t++)
            {
                int j = idx[t];
                double du = uvs[j].x - uvs[i].x, dv = uvs[j].y - uvs[i].y;
                double df = f[j] - f[i];
                suu += du * du; suv += du * dv; svv += dv * dv;
                sfu += du * df; sfv += dv * df;
            }
            double det = suu * svv - suv * suv;
            if (Math.Abs(det) < 1e-30) { o[i] = Complex.Zero; continue; }
            double gu = (svv * sfu - suv * sfv) / det;
            double gv = (suu * sfv - suv * sfu) / det;
            o[i] = new Complex(0.5 * gu, -0.5 * gv);
        }
        return o;
    }

    static int[] NearestK(Vector2[] uvs, int i, int K)
    {
        int N = uvs.Length;
        var dist = new double[N];
        for (int j = 0; j < N; j++)
        {
            double dx = uvs[j].x - uvs[i].x, dy = uvs[j].y - uvs[i].y;
            dist[j] = dx * dx + dy * dy;
        }
        var ord = new int[N];
        for (int j = 0; j < N; j++) ord[j] = j;
        Array.Sort(ord, delegate (int a, int b) { return dist[a].CompareTo(dist[b]); });
        int cap = Math.Min(K, N);
        var o = new int[cap];
        for (int j = 0; j < cap; j++) o[j] = ord[j];
        return o;
    }

    /// <summary>
    /// 四项求和：totalGrad = k·(刚度 + 外势 + 取向 + 能量)
    ///
    /// ★ 第 4 槽（energy）就是 Jacobi 场二阶变分势能该进的位置。
    ///   来源：IndexForm.Compute(arcA, arcB, R_s).UJacobi[]  （= −|J_⊥|²/R_s²，恒 ≤ 0）
    ///   传进来之前必须做两件事：
    ///     ① 取幅值（把 ≤0 变成 ≥0）；
    ///     ② 归一化到 [0,1]（它无下界，直接加会让最优解变成"把 J 放大到无穷"）。
    ///        用 LogNormalize 时【要排除两个端点】—— J_⊥ 在端点为 0，
    ///        log 尺度会被这两个 0 拉开 30+ 个数量级，把内部点全压到同一端。
    ///   它与 Vn 同索引、同源（都是同一个雅可比场 J 的泛函）⇒ 元素对元素相加。
    ///
    ///   实测（py 检查 22，真实采样面）：加入该项后 tau 随权重线性变化、不饱和 ——
    ///   α = 0 / 0.5 / 1 / 2 时 tau = 0.79046531 / 0.78855130 / 0.78665677 / 0.78292907
    ///   （每单位 α 约 −0.438%），说明它确实进了 ABCD，不是被 4 列基吸收掉。
    /// </summary>
    public static Complex[] TotalGrad(Complex[] stiff, Complex[] ab, Complex[] quat,
                                      Complex[] energy, double k = 6.0)
    {
        int N = (stiff == null) ? 0 : stiff.Length;
        var o = new Complex[N];
        for (int i = 0; i < N; i++)
        {
            Complex t = stiff[i];
            if (ab != null) t += ab[i];
            if (quat != null) t += quat[i];
            if (energy != null) t += energy[i];
            o[i] = k * t;
        }
        return o;
    }

    // ==================================================================
    //  4. 概率与焦点（闭环：p = exp(−d²/(2σ²))  ⇔  d = σ√(−2 ln p)）
    // ==================================================================
    /// <summary>椭圆偏差概率：delta = d1 + d2 − 2a，p = exp(−delta²/(8a²)) = exp(−delta²/(2(2a)²))</summary>
    public static float[] BatchProbability(Vector3[] pts, Vector3 F1, Vector3 F2, float a)
    {
        int N = (pts == null) ? 0 : pts.Length;
        var fff = new float[N];
        if (N == 0) return fff;
        if (a <= 0f) a = 1e-6f;
        for (int i = 0; i < N; i++)
        {
            float d1 = Vector3.Distance(pts[i], F1);
            float d2 = Vector3.Distance(pts[i], F2);
            float delta = d1 + d2 - 2f * a;
            fff[i] = Mathf.Exp(-(delta * delta) / (8f * a * a));
        }
        return fff;
    }

    /// <summary>两个独立的到焦点距离场 ⇒ 概率场（ExtractFoci 反演的正是这个）</summary>
    public static void BatchFocusProbabilities(Vector3[] pts, Vector3 F1, Vector3 F2,
                                               float sigma1, float sigma2,
                                               out float[] p1, out float[] p2)
    {
        int N = (pts == null) ? 0 : pts.Length;
        p1 = new float[N]; p2 = new float[N];
        if (N == 0) return;
        if (sigma1 <= 0f) sigma1 = 1e-6f;
        if (sigma2 <= 0f) sigma2 = 1e-6f;
        for (int i = 0; i < N; i++)
        {
            float d1 = Vector3.Distance(pts[i], F1);
            float d2 = Vector3.Distance(pts[i], F2);
            p1[i] = Mathf.Exp(-(d1 * d1) / (2f * sigma1 * sigma1));
            p2[i] = Mathf.Exp(-(d2 * d2) / (2f * sigma2 * sigma2));
        }
    }

    /// <summary>
    /// 概率场反演成距离 + 三边定位求焦点。
    /// 注意：Clamp(p,1e-6,1) 把可恢复距离封顶在 5.2565σ ⇒ 必须 σ ≥ max(d)/5.2565。
    /// </summary>
    public static void ExtractFoci(Vector3[] pts, float[] prob1, float sigma1,
                                   float[] prob2, float sigma2,
                                   out Vector3 F1, out Vector3 F2)
    {
        F1 = Vector3.zero; F2 = Vector3.zero;
        int n = (pts == null) ? 0 : pts.Length;
        if (n < 4 || prob1 == null || prob2 == null
            || prob1.Length != n || prob2.Length != n) return;

        var d1 = new float[n]; var d2 = new float[n];
        for (int i = 0; i < n; i++)
        {
            float p1 = Mathf.Clamp(prob1[i], 1e-6f, 1f - 1e-6f);
            float p2 = Mathf.Clamp(prob2[i], 1e-6f, 1f - 1e-6f);
            d1[i] = sigma1 * Mathf.Sqrt(-2f * Mathf.Log(p1));
            d2[i] = sigma2 * Mathf.Sqrt(-2f * Mathf.Log(p2));
        }
        F1 = FitFocus(pts, d1);
        F2 = FitFocus(pts, d2);
    }

    /// <summary>三边定位：由 |p_i − F| = d_i 解 F（减去第 0 个方程后线性最小二乘，法方程 3×3）</summary>
    public static Vector3 FitFocus(Vector3[] pts, float[] d)
    {
        int n = (pts == null) ? 0 : pts.Length;
        if (n < 4 || d == null || d.Length != n) return Vector3.zero;

        var A = new double[3, 3];
        var b = new double[3];
        var p0 = pts[0];
        double d0 = d[0];
        for (int i = 1; i < n; i++)
        {
            Vector3 diff = pts[i] - p0;
            double[] row = { 2.0 * diff.x, 2.0 * diff.y, 2.0 * diff.z };
            double rhs = (pts[i].sqrMagnitude - p0.sqrMagnitude)
                       - ((double)d[i] * d[i] - d0 * d0);
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++) A[r, c] += row[r] * row[c];
                b[r] += row[r] * rhs;
            }
        }
        var s = Solve3(A, b);
        return new Vector3((float)s[0], (float)s[1], (float)s[2]);
    }

    static double[] Solve3(double[,] A, double[] b)
    {
        int n = 3;
        var aug = new double[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) aug[i, j] = A[i, j];
            aug[i, n] = b[i];
        }
        for (int i = 0; i < n; i++)
        {
            int piv = i;
            for (int r = i + 1; r < n; r++)
                if (Math.Abs(aug[r, i]) > Math.Abs(aug[piv, i])) piv = r;
            if (Math.Abs(aug[piv, i]) < 1e-16) return new double[n];
            if (piv != i)
                for (int c = 0; c < n + 1; c++)
                {
                    double t = aug[i, c]; aug[i, c] = aug[piv, c]; aug[piv, c] = t;
                }
            for (int r = i + 1; r < n; r++)
            {
                double f = aug[r, i] / aug[i, i];
                for (int c = i; c < n + 1; c++) aug[r, c] -= f * aug[i, c];
            }
        }
        var x = new double[n];
        for (int r = n - 1; r >= 0; r--)
        {
            double t = aug[r, n];
            for (int c = r + 1; c < n; c++) t -= aug[r, c] * x[c];
            x[r] = t / aug[r, r];
        }
        return x;
    }

    // ==================================================================
    //  5. 色散方向（残差向量）：方向 → 加权平均频段号 → 平面拟合梯度
    // ==================================================================
    public static float[] AverageProbabilitySequence(Dictionary<Vector3, float[]> Q, int len)
    {
        var outp = new float[len];
        if (Q == null || Q.Count == 0) return outp;
        var acc = new double[len];
        int cnt = 0;
        foreach (var kv in Q)
        {
            var arr = kv.Value;
            if (arr == null) continue;
            int m = Math.Min(len, arr.Length);
            for (int i = 0; i < m; i++) acc[i] += arr[i];
            cnt++;
        }
        if (cnt == 0) return outp;
        for (int i = 0; i < len; i++) outp[i] = (float)(acc[i] / cnt);
        return outp;
    }

    /// <summary>拟合 f = A + Bx·x + By·y + Bz·z（方向上的线性色散），返回 (A, Bvec=残差方向)</summary>
    public static void FitDispersion(Dictionary<Vector3, float[]> Q, float[] freqBins,
                                     out float A, out Vector3 Bvec)
    {
        A = 0f; Bvec = Vector3.zero;
        if (Q == null || freqBins == null) return;
        int N = freqBins.Length;

        var xs = new List<Vector3>();
        var fs = new List<float>();
        foreach (var kv in Q)
        {
            var arr = kv.Value;
            if (arr == null) continue;
            double sumW = 0, sumF = 0;
            for (int i = 0; i < N && i < arr.Length; i++)
            {
                sumW += arr[i];
                sumF += arr[i] * freqBins[i];
            }
            if (sumW > 1e-8)
            {
                xs.Add(kv.Key);
                fs.Add((float)(sumF / sumW));
            }
        }
        int n = xs.Count;
        if (n < 4) return;

        var XtX = new double[4, 4];
        var Xtf = new double[4];
        for (int i = 0; i < n; i++)
        {
            double[] row = { 1.0, xs[i].x, xs[i].y, xs[i].z };
            double f = fs[i];
            for (int r = 0; r < 4; r++)
            {
                for (int c = 0; c < 4; c++) XtX[r, c] += row[r] * row[c];
                Xtf[r] += row[r] * f;
            }
        }
        var coeff = Solve4(XtX, Xtf);
        A = (float)coeff[0];
        Bvec = new Vector3((float)coeff[1], (float)coeff[2], (float)coeff[3]);
    }

    static double[] Solve4(double[,] A, double[] b)
    {
        int n = 4;
        var aug = new double[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) aug[i, j] = A[i, j];
            aug[i, n] = b[i];
        }
        for (int i = 0; i < n; i++)
        {
            int piv = i;
            for (int r = i + 1; r < n; r++)
                if (Math.Abs(aug[r, i]) > Math.Abs(aug[piv, i])) piv = r;
            if (piv != i)
                for (int c = 0; c < n + 1; c++)
                {
                    double t = aug[i, c]; aug[i, c] = aug[piv, c]; aug[piv, c] = t;
                }
            if (Math.Abs(aug[i, i]) < 1e-16) return new double[n];   // 奇异 ⇒ 返回 0，不产生 NaN
            for (int r = i + 1; r < n; r++)
            {
                double f = aug[r, i] / aug[i, i];
                for (int c = i; c < n + 1; c++) aug[r, c] -= f * aug[i, c];
            }
        }
        var x = new double[n];
        for (int r = n - 1; r >= 0; r--)
        {
            double t = aug[r, n];
            for (int c = r + 1; c < n; c++) t -= aug[r, c] * x[c];
            x[r] = t / aug[r, r];
        }
        return x;
    }

    // ==================================================================
    //  6. 五通道最小二乘：W = A z + B z̄ + C z² + D z̄² + E z z̄
    // ==================================================================
    public struct Channels5
    {
        public Complex A, B, C, D, E;
        public int N;
        public double ResidualRms;
        public double CondEst;      // 最大/最小主元比；> 1e8 视为点集不可辨识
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
        var s = Solve5(XtX, Xtf, out cond);
        if (double.IsNaN(s[0].Real)) return res;

        res.A = s[0]; res.B = s[1]; res.C = s[2]; res.D = s[3]; res.E = s[4];
        res.N = N; res.CondEst = cond; res.ok = true;

        double acc = 0;
        for (int i = 0; i < N; i++)
        {
            Complex z = new Complex(uvs[i].x, uvs[i].y);
            Complex zb = Complex.Conjugate(z);
            Complex fit = res.A * z + res.B * zb + res.C * (z * z)
                        + res.D * (zb * zb) + res.E * (z * zb);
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
            for (int r = i + 1; r < n; r++)
                if (aug[r, i].Magnitude > aug[piv, i].Magnitude) piv = r;
            if (piv != i)
                for (int c = 0; c < n + 1; c++)
                {
                    Complex t = aug[i, c]; aug[i, c] = aug[piv, c]; aug[piv, c] = t;
                }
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
    //  7. 一次性入口
    // ==================================================================
    /// <summary>
    /// 由两条弧的端点一次算到 ABCDE。
    ///   arc1：v_final 与 (V_A, V_D)    —— 第一层
    ///   arc2：锚点 vz2 与 (V_q1, V_q2) —— 第二层
    /// ab / quat 由调用方给（ResidualGradient / OrientationGradient），不需要则传 null。
    /// </summary>
    public static Channels5 Build(Vector3 v3, Vector2[] uvs,
                                  Vector3 anchor1, Vector3 chord1a, Vector3 chord1b,
                                  Vector3 anchor2, Vector3 chord2a, Vector3 chord2b,
                                  Complex[] ab, Complex[] quat,
                                  bool energyAsTerm,
                                  out Arc arc1, out Arc arc2, out Field field, out Hess H)
    {
        Arc a1, a2;
        BuildArc(anchor1, chord1a, chord1b, out a1);
        BuildArc(anchor2, chord2a, chord2b, out a2);

        Vector3 ax1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (ax1.sqrMagnitude < 1e-8f) ax1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 ax2 = Vector3.Cross(v3, ax1).normalized;

        SetPsi(ref a1, ax1, ax2);
        SetPsi(ref a2, ax1, ax2);
        arc1 = a1; arc2 = a2;

        field = FillField(a1, a2, uvs);
        H = HessianFromArcs(a1, a2, uvs);
        Complex[] stiff = StiffnessProjection(uvs, H, field.Vn);

        int N = (uvs == null) ? 0 : uvs.Length;
        Complex[] energy = null;
        if (energyAsTerm)
        {
            energy = new Complex[N];
            for (int i = 0; i < N; i++) energy[i] = new Complex(field.eDens[i], 0.0);
        }

        Complex[] total = TotalGrad(stiff, ab, quat, energy, 6.0);
        return Fit5(uvs, total);
    }

    /// <summary>外势项的复梯度：½(∂u − i∂v) of Dot(uvss[i], vss)</summary>
    public static Complex[] ResidualGradient(Vector2[] uvs, List<Vector3> uvss, Vector3 vss, int K = 12)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var f = new float[N];
        for (int i = 0; i < N; i++)
            f[i] = (uvss != null && i < uvss.Count) ? Vector3.Dot(uvss[i], vss) : 0f;
        return ComplexGradient(uvs, f, K);
    }

    /// <summary>诊断：把两条弧的常量与场的关键统计打出来</summary>
    public static string Describe(Arc a1, Arc a2, Field f)
    {
        return string.Format(
            "arc1: L={0:F4} Z={1:F4} k={2:F4} psi={3:F4}° hasPsi={4} vA={5:F4} vB={6:F4} en={7:F4}\n" +
            "arc2: L={8:F4} Z={9:F4} k={10:F4} psi={11:F4}° hasPsi={12} vA={13:F4} vB={14:F4} en={15:F4}\n" +
            "field: Vn ∈ [{16:F4},{17:F4}]  eDens ∈ [{18:E3},{19:E3}]",
            a1.L, a1.Z, a1.k, a1.psi * 180.0 / Math.PI, a1.hasPsi, a1.vA, a1.vB, BendEnergy(a1, a1.vA, a1.vB),
            a2.L, a2.Z, a2.k, a2.psi * 180.0 / Math.PI, a2.hasPsi, a2.vA, a2.vB, BendEnergy(a2, a2.vA, a2.vB),
            Min(f.Vn), Max(f.Vn), Min(f.eDens), Max(f.eDens));
    }

    static float Min(float[] a)
    {
        if (a == null || a.Length == 0) return 0f;
        float m = a[0];
        for (int i = 1; i < a.Length; i++) if (a[i] < m) m = a[i];
        return m;
    }

    static float Max(float[] a)
    {
        if (a == null || a.Length == 0) return 0f;
        float m = a[0];
        for (int i = 1; i < a.Length; i++) if (a[i] > m) m = a[i];
        return m;
    }
}
