// ==================================================================
//  ParabolaField —— 抛物线常量版（无采样、无最近邻、O(N)）
//
//  设计（与 sjy.cs / v2sjy.cs 的关系）：
//    旧:  GetParabolaSegmentPoints 采 100x2 点 -> LensVolumeSimple.ComputeLeafLens
//         -> NearestK(O(N^2 log N)) -> LocalQuadHessian -> StiffnessProjectionFromH
//    新:  弧 = 七个常量 (L, Z, k, e1, e2, vA, vB)      AnchorLeastAction 的闭式
//         叶面投影 psi_j = e2_j 在叶面基 (ax1,ax2) 下的方位角
//         逐点 p_i = u_i cos psi + v_i sin psi  ->  kappa(p_i), e(p_i)   O(N)
//         H = kappa1 * (n1 x n1) + kappa2 * (n2 x n2)                   解析
//
//  不依赖 MathNet / Numerics.NET / v2sjy，只依赖 UnityEngine 与 System.Numerics。
// ==================================================================
using System;
using System.Numerics;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public static class ParabolaField
{
    // ---------------- 一条弧的常量 ----------------
    public struct Arc
    {
        public double L;        // 拱高 = |anchor|
        public double Z;        // 半弦长 = |perp|/2
        public double k;        // 顶点曲率 = 2L/Z^2 = 1/(2p)
        public Vector3 e1;      // 轴向（原点 -> anchor）
        public Vector3 e2;      // 横向（弦的垂直分量）
        public double vA, vB;   // 两端点的横向坐标
        public double psi;      // e2 在叶面基下的方位角
        public bool hasPsi;     // false => e2 在叶面内投影退化，调用方应改用常数权重
        public bool ok;
    }

    /// <summary>由 (anchor, q1, q2) 定出弧的常量。与 AnchorLeastAction.BuildSecondLayer 同一套。</summary>
    public static bool BuildArc(Vector3 anchor, Vector3 q1, Vector3 q2, out Arc a)
    {
        a = new Arc();
        a.psi = 0.0; a.hasPsi = false; a.ok = false;

        double na = anchor.magnitude;
        if (na < 1e-12) return false;
        Vector3 e1 = (Vector3)(anchor / (float)na);

        Vector3 d = q2 - q1;
        Vector3 perp = d - Vector3.Dot(d, e1) * e1;
        double np = perp.magnitude;
        if (np < 1e-12) return false;
        Vector3 e2 = (Vector3)(perp / (float)np);

        a.e1 = e1; a.e2 = e2;
        a.L = na;
        a.Z = np * 0.5;
        a.k = 2.0 * a.L / (a.Z * a.Z);
        a.vA = Vector3.Dot(q1, e2);
        a.vB = Vector3.Dot(q2, e2);
        a.ok = true;
        return true;
    }

    /// <summary>e2 投到叶面基 (ax1,ax2) 上得到 psi。ax1/ax2 由 v3 造，见 MapDoubleConeToLeaf。</summary>
    public static void SetPsi(ref Arc a, Vector3 ax1, Vector3 ax2)
    {
        double c = Vector3.Dot(a.e2, ax1);
        double s = Vector3.Dot(a.e2, ax2);
        double m = Math.Sqrt(c * c + s * s);
        if (m < 1e-9) { a.psi = 0.0; a.hasPsi = false; return; }   // 退化：e2 平行于 v3
        a.psi = Math.Atan2(s / m, c / m);
        a.hasPsi = true;
    }

    // ---------------- 闭式曲率与能量 ----------------
    /// <summary>kappa(p) = k/(1+k^2 p^2)^{3/2}</summary>
    public static double Kappa(Arc a, double p)
    {
        double t = 1.0 + a.k * a.k * p * p;
        return a.k / (t * Math.Sqrt(t));
    }

    /// <summary>能量密度（∫kappa^2 ds 的被积函数）= k^2/(1+k^2 p^2)^{5/2}</summary>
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

    /// <summary>弯曲能量 int_{v0}^{v1} kappa^2 ds（闭式原函数，等价于 Simpson 版 ComputeBendEnergy）</summary>
    public static double BendEnergy(Arc a, double v0, double v1)
    {
        return EnergyAnti(a, v1) - EnergyAnti(a, v0);
    }

    // ---------------- 逐点场（O(N)，无采样、无最近邻） ----------------
    public struct Field
    {
        public float[] kappa1, kappa2;   // 两条弧在各 uv 点上的曲率
        public float[] eDens;            // 两条弧的能量密度之和
        public float[] Vn;               // 刚度权重 = LogNormalize(kappa1^2 * kappa2^2)，缺弧时为常数 1
    }

    /// <summary>V -> [0,1] 的 log 秩归一化（与 LensVolumeSimple.LogNormalize 同义）</summary>
    public static float[] LogNormalize(double[] V)
    {
        int N = V.Length;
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

            // 投影：一次两分量点乘
            double p1 = a1.hasPsi ? (u * c1 + v * s1) : 0.0;
            double p2 = a2.hasPsi ? (u * c2 + v * s2) : 0.0;

            F.kappa1[i] = a1.ok ? (float)Kappa(a1, p1) : 1f;
            F.kappa2[i] = a2.ok ? (float)Kappa(a2, p2) : 1f;
            F.eDens[i] = (float)((a1.ok ? EnergyDensity(a1, p1) : 0.0)
                               + (a2.ok ? EnergyDensity(a2, p2) : 0.0));

            double kk = F.kappa1[i] * F.kappa2[i];
            V[i] = kk * kk;                       // 两条弧都在场里（缺一条时退化为单弧的平方）
        }
        F.Vn = LogNormalize(V);
        return F;
    }

    // ---------------- 解析 Hessian ----------------
    public struct Hess { public float[] H_uu, H_uv, H_vv; }

    /// <summary>H = kappa1*(n1 x n1) + kappa2*(n2 x n2)，n_j = (cos psi_j, sin psi_j)</summary>
    public static Hess HessianFromArcs(Arc a1, Arc a2, Vector2[] uvs)
    {
        int N = (uvs == null) ? 0 : uvs.Length;
        var H = new Hess
        {
            H_uu = new float[N],
            H_uv = new float[N],
            H_vv = new float[N]
        };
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

    // ---------------- 刚度投影（与 LensVolumeSimple.StiffnessProjectionFromH 同式） ----------------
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

    // ---------------- 四项求和 ----------------
    /// <summary>totalGrad = k*(刚度 + 外势 + 取向 + 能量)。能量项由 eDens 的解析梯度给出（这里退化为直接取值）。</summary>
    public static Complex[] TotalGrad(Complex[] stiff, Complex[] ab, Complex[] quat,
                                      Complex[] energy, double k = 6.0)
    {
        int N = stiff.Length;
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

    // ---------------- 五通道最小二乘 ----------------
    public struct Channels5
    {
        public Complex A, B, C, D, E;
        public int N;
        public double ResidualRms;
        public double CondEst;              // 最大/最小主元比，>1e8 视为不可辨识
    }

    /// <summary>
    /// W_i = A z + B zbar + C z^2 + D zbar^2 + E z*zbar
    /// 正规方程 + 部分主元；顺带给出条件数估计与残差 RMS。
    /// </summary>
    public static Channels5 Fit5(Vector2[] uvs, Complex[] W)
    {
        var res = new Channels5();
        int N = (uvs == null) ? 0 : uvs.Length;
        if (N < 5 || W == null || W.Length != N) return res;

        int n = 5;
        var XtX = new Complex[n, n];
        var Xtf = new Complex[n];
        for (int i = 0; i < N; i++)
        {
            Complex z = new Complex(uvs[i].x, uvs[i].y);
            Complex zb = Complex.Conjugate(z);
            Complex[] row = new Complex[n];
            row[0] = z; row[1] = zb; row[2] = z * z; row[3] = zb * zb; row[4] = z * zb;
            for (int r = 0; r < n; r++)
            {
                for (int c = 0; c < n; c++) XtX[r, c] += Complex.Conjugate(row[r]) * row[c];
                Xtf[r] += Complex.Conjugate(row[r]) * W[i];
            }
        }

        var s = Solve5(XtX, Xtf, out double cond);
        if (double.IsNaN(s[0].Real)) return res;
        res.A = s[0]; res.B = s[1]; res.C = s[2]; res.D = s[3]; res.E = s[4];
        res.N = N;
        res.CondEst = cond;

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
        int n = 5;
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
            {
                for (int c = 0; c < n + 1; c++)
                {
                    Complex t = aug[i, c]; aug[i, c] = aug[piv, c]; aug[piv, c] = t;
                }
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
        cond = (pmin > 0) ? pmax / pmin : double.PositiveInfinity;

        var x = new Complex[n];
        for (int r = n - 1; r >= 0; r--)
        {
            Complex t = aug[r, n];
            for (int c = r + 1; c < n; c++) t -= aug[r, c] * x[c];
            x[r] = t / aug[r, r];
        }
        return x;
    }

    // ---------------- 一次性接口 ----------------
    /// <summary>
    /// 从两条弧的端点直接出 ABCDE。
    /// anchor2 = 锚点（第二层顶点），chord2 = (V_q1,V_q2)；anchor1 = v_final，chord1 = (V_A,V_D)。
    /// </summary>
    public static Channels5 Build(Vector3 v3, Vector2[] uvs,
                                  Vector3 anchor1, Vector3 c1a, Vector3 c1b,
                                  Vector3 anchor2, Vector3 c2a, Vector3 c2b,
                                  Complex[] ab, Complex[] quat,
                                  out Arc arc1, out Arc arc2, out Field field)
    {
        Arc a1, a2;
        BuildArc(anchor1, c1a, c1b, out a1);
        BuildArc(anchor2, c2a, c2b, out a2);

        Vector3 ax1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (ax1.sqrMagnitude < 1e-8f) ax1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 ax2 = Vector3.Cross(v3, ax1).normalized;

        SetPsi(ref a1, ax1, ax2);
        SetPsi(ref a2, ax1, ax2);
        arc1 = a1; arc2 = a2;

        field = FillField(a1, a2, uvs);
        Hess H = HessianFromArcs(a1, a2, uvs);
        Complex[] stiff = StiffnessProjection(uvs, H, field.Vn);

        // 能量项：直接用能量密度当势（逐点），若不需要传 null
        int N = (uvs == null) ? 0 : uvs.Length;
        var energy = new Complex[N];
        for (int i = 0; i < N; i++) energy[i] = new Complex(field.eDens[i], 0.0);

        Complex[] total = TotalGrad(stiff, ab, quat, energy, 6.0);
        return Fit5(uvs, total);
    }
}
