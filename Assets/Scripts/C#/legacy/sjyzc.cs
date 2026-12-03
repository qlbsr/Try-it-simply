using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public class sjyzc : MonoBehaviour
{
    public List<Vector3> vector3s;
    public float d2;          // jh 计算出的半顶角
    public float rp;                // 母线长
    public Vector3 v3;              // 主轴方向
    public int a2;
    public float e3;// 点云总数（在 jh 
    public Vector3 vss;
   
    public Vector2[] uvs;
    public Vector3 C;

    public float jh(int a1)
    {
        a2 = vector3s.Count;
        if (vector3s.Count <= 0f) return float.NaN;
        float e = Mathf.Pow(vector3s.Count, 1f / a1);

        float d1 = (float)Math.Asin(e / (1 + e * e));
        d2 = (float)(45 - (d1 * 180 / Math.PI));
        double d3 = (Mathf.Asin(e) - d1) * 180 / Math.PI;
        if (!double.IsNaN(d3) && d2 <= 30.0f) fjh(d1); else { fsy(d1, e); }
       ;
        Debug.Log(d2);
        return d2;
    }
    public void fjh(float d1)

    {
        double k = Math.Sin(d1);
        double dk = 1 - 4 * k * k;
        double jk = Math.Sqrt(dk);
        double e1 = (1 - jk) / (2 * k);
        double e2 = (1 + jk) / (2 * k);
        float sj = (float)((e2 * e2 - 1f) / (e2 * e2 + 1f));
        float jd2 = Mathf.Asin(sj) * Mathf.Rad2Deg;
    }
    public void fsy(float d1, float e)
    {
        Complex d0 = Complex.Asin(e);
        Complex d3 = (d0 - d1) * 180 / Math.PI;//复数角
        double k = Math.Sin(d2 * Mathf.Deg2Rad);
        double dk = 1 - 4 * k * k;
        double jk = Math.Sqrt(dk);
        Complex complexDk = new Complex(dk, 0);
        Complex jk_complex = Complex.Sqrt(complexDk);
    }
    

   
    public static double SolveT(double c2, double c3, double k)
    {
        if (c3 <= 0) throw new ArgumentException("c3 must be positive");
        if (k < 0) k = -k;
        if (k > 1.0 - 1e-12) k = 1.0 - 1e-12;

        double u = Math.Min(1.0, Math.Max(0.0, c2 / c3));

        double Efull = Carlsonfk.E(k);               // 完全第二类 (Carlsonfk 组装, 不用商业库)
        double target = u * 4.0 * Efull;

        return SolveTFromE(target, k);
    }

    public static double SolveTFromE(double target, double k)
    {
        double TwoPi = 2.0 * Math.PI;
        double Efull = Carlsonfk.E(k);
        double periodE = 4.0 * Efull;

        target = target % periodE;
        if (target < 0) target += periodE;

        double lo = 0.0, hi = TwoPi;
        for (int iter = 0; iter < 80; iter++)
        {
            double mid = 0.5 * (lo + hi);
            double Emid = Carlsonfk.EInc(mid, k);        // 不完全第二类 (带准周期归约)
            if (Emid < target) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }
    public static double ComputeK(double c2, double yH, double theta2)
    {
        double u = c2;
        double w = yH;
        double g = Math.Cos(theta2);

        double p = u * u + w * w;
        double q = u * w;

        double S2 = p * p - 2.0 * p * q * g + q * q * (4.0 * g * g - 3.0);
        double S = Math.Sqrt(Math.Max(0.0, S2));

        double denom = p - q * g + S;
        if (denom < 1e-12) return 0.0;

        double k2 = 2.0 * S / denom;
        if (k2 < 0.0) k2 = 0.0;
        if (k2 > 1.0 - 1e-12) k2 = 1.0 - 1e-12;

        return Math.Sqrt(k2);
    }
    // 在 sjyzc 类里新增：

    /// <summary>
    /// 由 (c2, yH, theta2) 解析参数化椭圆：
    ///   g = cos(theta2), p = c2²+yH², q = c2·yH
    ///   S = sqrt(max(0, (p-qg)² - 3q²(1-g²)))
    ///   k² = 2S/(p-qg+S), a_ell² = (p-qg+S)/6
    ///   c3 = 4·a_ell·E(k)   ← 和 k 同一个椭圆
    /// </summary>
    public static void ComputeEllipseParams(
        double c2, double yH, double theta2,
        out double k, out double a_ell, out double c3)
    {
        double g = Math.Cos(theta2);
        double p = c2 * c2 + yH * yH;
        double q = c2 * yH;

        double pg = p - q * g;
        double S2 = pg * pg - 3.0 * q * q * (1.0 - g * g);
        double S = Math.Sqrt(Math.Max(0.0, S2));

        double denom = pg + S;
        if (denom < 1e-12)
        {
            // 退化：椭圆塌缩
            k = 0.0;
            a_ell = Math.Sqrt(Math.Max(0.0, pg / 6.0));
            c3 = 2.0 * Math.PI * a_ell;
            return;
        }

        double k2 = 2.0 * S / denom;
        if (k2 < 0.0) k2 = 0.0;
        if (k2 > 1.0 - 1e-12) k2 = 1.0 - 1e-12;
        k = Math.Sqrt(k2);

        a_ell = Math.Sqrt(Math.Max(0.0, denom / 6.0));

        double Efull = Carlsonfk.E(k);
        c3 = 4.0 * a_ell * Efull;
    }

  

    public static Vector3[] th2(double theta, double H)
    {
        double s = Math.Sin(theta), c = Math.Cos(theta);
        if (Math.Abs(s) < 1e-300) s = s >= 0 ? 1e-300 : -1e-300;
        double tanX = -H / s;
        Vector3 c2 = new Vector3((float)Math.Atan(tanX), (float)H, (float)(tanX * c));
        double tanXLow = H / s;
        Vector3 c1 = new Vector3((float)Math.Atan(tanXLow), (float)H, (float)(tanXLow * c));
        return new Vector3[] { c1, c2 };
    }
    public static float ComputeC3(Vector3 A, Vector3 B, Vector3 C)
    {
        // 1. 法向量与平面基
        Vector3 n = Vector3.Cross(B - A, C - A);
        n.Normalize();
        Vector3 e1 = (C - A).normalized;
        Vector3 e2 = Vector3.Cross(n, e1).normalized;

        // 2. 投影到平面
        Vector2 A2 = Vector2.zero;
        Vector2 B2 = new Vector2(Vector3.Dot(B - A, e1), Vector3.Dot(B - A, e2));
        Vector2 C2 = new Vector2(Vector3.Dot(C - A, e1), Vector3.Dot(C - A, e2));

        // 3. 重心
        Vector2 center = (A2 + B2 + C2) / 3f;

        // 4. 协方差
        float sxx = (A2.x - center.x) * (A2.x - center.x)
                  + (B2.x - center.x) * (B2.x - center.x)
                  + (C2.x - center.x) * (C2.x - center.x);
        float syy = (A2.y - center.y) * (A2.y - center.y)
                  + (B2.y - center.y) * (B2.y - center.y)
                  + (C2.y - center.y) * (C2.y - center.y);
        float sxy = (A2.x - center.x) * (A2.y - center.y)
                  + (B2.x - center.x) * (B2.y - center.y)
                  + (C2.x - center.x) * (C2.y - center.y);

        // 5. 特征值
        float trace = sxx + syy;
        float det = sxx * syy - sxy * sxy;
        float disc = Mathf.Sqrt(Mathf.Max(0, trace * trace - 4f * det));
        float lambda1 = (trace + disc) * 0.5f;
        float lambda2 = (trace - disc) * 0.5f;

        // 6. 半轴
        float a_ell = Mathf.Sqrt(Mathf.Max(0, lambda1 / 2f));
        float b_ell = Mathf.Sqrt(Mathf.Max(0, lambda2 / 2f));

        // 7. 周长 = 4a·E(e)
        double e_mod = Math.Sqrt(Mathf.Max(0.0f, 1.0f - (b_ell * b_ell) / (a_ell * a_ell)));
        double C_ell = 4.0 * a_ell * Carlsonfk.E(e_mod);

        return (float)C_ell;
    }
    public static Vector2[] MapDoubleConeToLeaf(
    List<Vector3> points, Vector3 C, float d2, float rp, Vector3 v3)
    {
        d2 = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2);
        float R = rp * Mathf.Sin(d2);
        float H = Mathf.PI * R;
        float HR = 0.5f * h;
        Vector2[] uvs = new Vector2[points.Count];

        float theta2 = 0f;
        foreach (var z in ComplexAngleSolver.FindAllSolutions(d2))
        {
            float a2 = Mathf.Abs((float)ComplexToAngle.Jd2ToAngleRadius(z).angle);
            if (a2 > Mathf.PI / 2f) a2 = Mathf.PI - a2;
            if (a2 > theta2) theta2 = a2;
        }
        // ★ 原来这里的 Debug.Log 已删除（含多余的 FindAllSolutions 重复调用）

        Vector3 ax = v3.normalized;
        Vector3 refv = Mathf.Abs(Vector3.Dot(ax, Vector3.up)) < 0.9f
                        ? Vector3.up : Vector3.forward;
        Vector3 e1 = Vector3.Cross(ax, refv).normalized;
        Vector3 e2 = Vector3.Cross(ax, e1);

        for (int i = 0; i < points.Count; i++)
        {
            Vector3 rel = points[i] - C;
            float t_local = Vector3.Dot(rel, ax);
            Vector3 perp = rel - t_local * ax;
            float u_local = Vector3.Dot(perp, e1);
            float w_local = Vector3.Dot(perp, e2);

            Vector3[] v = th2(theta2, t_local);
            if (v == null || v.Length < 2) { uvs[i] = Vector2.zero; continue; }

            float h1 = Vector3.Distance(v[0], v[1]);
            if (Mathf.Abs(h) < 1e-9f) { uvs[i] = Vector2.zero; continue; }
            float y = h1 / h;
            if (float.IsNaN(y) || float.IsInfinity(y)) { uvs[i] = Vector2.zero; continue; }

            Vector3 u2 = (v[0] - v[1]).normalized;
            Quaternion q = Quaternion.FromToRotation(Vector3.up, u2);

            Vector3 v_ = new Vector3(u_local * y, t_local * y, w_local * y);
            v_ = q * v_;

            Vector3 Cl = new Vector3(0, y * H, 0);
            float c2 = v_.magnitude;
            if (c2 < 1e-9f) { uvs[i] = Vector2.zero; continue; }

            float c3 = ComputeC3(Vector3.zero, Cl, v_);
            if (float.IsNaN(c3) || float.IsInfinity(c3)) { uvs[i] = Vector2.zero; continue; }

            double k = ComputeK(c2, y * H, theta2);
            if (double.IsNaN(k) || k < 0 || k > 1.0 - 1e-9) { uvs[i] = Vector2.zero; continue; }

            double t = SolveT(c2, c3, k);
            if (double.IsNaN(t) || double.IsInfinity(t)) { uvs[i] = Vector2.zero; continue; }

            float Rs = Mathf.Pow(c2 / rp, 1.0f / Mathf.Sin(d2));
            if (float.IsNaN(Rs) || float.IsInfinity(Rs)) { uvs[i] = Vector2.zero; continue; }

            uvs[i] = new Vector2(Rs * Mathf.Cos((float)t), Rs * Mathf.Sin((float)t));
        }
        return uvs;
    }

    public static Vector3 th4(Vector2 uvs, float rp, float d2)
    {
        d2 = d2 * Mathf.Deg2Rad;
        float Rs = Mathf.Sqrt(uvs.x * uvs.x + uvs.y * uvs.y);   // 复平面模长
        float thetas = Mathf.Atan2(uvs.y, uvs.x);                // 复平面相位
        if (thetas < 0) thetas += 2 * Mathf.PI;

        float r = rp * Mathf.Pow(Rs, (float)Mathf.Sin(d2));  // r = rp·Rs^sin(d2)
        float phis = thetas;
        float rs = r * Mathf.Sin(d2);                        // r_perp = r·sin(d2)
        float zs = r * Mathf.Cos(d2);                        // z_axis = r·cos(d2)
        Vector3 vs3 = new Vector3(rs * Mathf.Cos(phis), rs * Mathf.Sin(phis), zs);
        // 旋转到 v3 方向
        return vs3;
    }

    public static Complex nth4(Vector3 vs3, float d2, float rp)
    {
        d2 = d2 * Mathf.Deg2Rad;

        // 1. 从 3D 点提取 rs, zs, phis
        float rs = Mathf.Sqrt(vs3.x * vs3.x + vs3.y * vs3.y);   // 到轴距离
        float zs = vs3.z;                                        // 沿轴距离
        float phis = Mathf.Atan2(vs3.y, vs3.x);                  // 方位角
        if (phis < 0) phis += 2 * Mathf.PI;

        // 2. 到顶点距离
        float r = Mathf.Sqrt(rs * rs + zs * zs);

        // 3. 复平面模长
        float sin_d2 = Mathf.Sin(d2);
        float Rs = Mathf.Pow(r / rp, 1.0f / sin_d2);

        // 4. 复平面相位
        float thetas = phis;   // ← 关键：th4 里 phis = thetas

        // 5. 归一化
        while (thetas < 0) thetas += 2 * Mathf.PI;
        while (thetas >= 2 * Mathf.PI) thetas -= 2 * Mathf.PI;

        // 6. 构造 uvs
        float u = Rs * Mathf.Cos(thetas);
        float v = Rs * Mathf.Sin(thetas);

        return new Complex(u, v);
    }
    public static (float A, Vector3 Bvec) FitDispersion(
    Dictionary<Vector3, float[]> Q,
    float[] freqBins)
    {
        List<Vector3> xs = new List<Vector3>();
        List<float> fs = new List<float>();
        int N = freqBins.Length;
        foreach (var kv in Q)
        {
            Vector3 dir = kv.Key;
            float[] arr = kv.Value;
            float sumW = 0f, sumF = 0f;
            for (int i = 0; i < N; i++)
            {
                sumW += arr[i];
                sumF += arr[i] * freqBins[i];
            }
            if (sumW > 1e-8f)
            {
                xs.Add(dir);
                fs.Add(sumF / sumW);
            }
        }
        int n = xs.Count;
        if (n < 4) // 至少需要4个点才能拟合三维平面
        {
            Debug.LogWarning("数据点不足，无法可靠拟合三维色散。");
            return (0f, Vector3.zero);
        }

        // 2. 构造矩阵 A (n x 4) 和向量 b (n)
        // 方程：f = A + Bx*x + By*y + Bz*z
        // 即 [1, x, y, z] * [A, Bx, By, Bz]^T = f
        // 用正规方程求解： (X^T X) * coeff = X^T f
        float[,] XtX = new float[4, 4];
        float[] Xtf = new float[4];

        for (int i = 0; i < n; i++)
        {
            float x = xs[i].x, y = xs[i].y, z = xs[i].z;
            float f = fs[i];
            // 构造行向量 [1, x, y, z]
            float[] row = { 1f, x, y, z };
            // 累加 X^T X
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    XtX[r, c] += row[r] * row[c];
            // 累加 X^T f
            for (int r = 0; r < 4; r++)
                Xtf[r] += row[r] * f;
        }

        // 3. 解线性方程组 (高斯消元)
        float[] coeff = SolveLinearSystem(XtX, Xtf);
        float A = coeff[0];
        Vector3 Bvec = new Vector3(coeff[1], coeff[2], coeff[3]);

        return (A, Bvec);
    }

    // 高斯消元（4x4）
    static float[] SolveLinearSystem(float[,] A, float[] b)
    {
        int n = 4;
        // 增广矩阵
        float[,] aug = new float[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                aug[i, j] = A[i, j];
            aug[i, n] = b[i];
        }

        // 前向消元
        for (int i = 0; i < n; i++)
        {
            // 选主元
            int maxRow = i;
            for (int k = i + 1; k < n; k++)
                if (Mathf.Abs(aug[k, i]) > Mathf.Abs(aug[maxRow, i]))
                    maxRow = k;
            // 交换行
            for (int j = i; j <= n; j++)
            {
                float tmp = aug[i, j];
                aug[i, j] = aug[maxRow, j];
                aug[maxRow, j] = tmp;
            }
            if (Mathf.Abs(aug[i, i]) < 1e-12f) continue;

            // 消去下方
            for (int k = i + 1; k < n; k++)
            {
                float factor = aug[k, i] / aug[i, i];
                for (int j = i; j <= n; j++)
                    aug[k, j] -= factor * aug[i, j];
            }
        }

        // 回代
        float[] x = new float[n];
        for (int i = n - 1; i >= 0; i--)
        {
            x[i] = aug[i, n];
            for (int j = i + 1; j < n; j++)
                x[i] -= aug[i, j] * x[j];
            x[i] /= aug[i, i];
        }
        return x;
    }



















    

    //四元数
    //焦点向量
    //f1 -f2 计算概率，但是点集会增加，先使所有的三维记忆不变，然后计算三维方向，计算概率对应，然后四元数要储存-》四元数梯度势能
    //格概率和记忆矩阵
    //

    public Dictionary<Vector3, float[]> q = new Dictionary<Vector3, float[]>();
    public List<Vector3> uvss;

    /// <summary>
    /// 逐点概率（原为悬空引用，全仓无定义 ⇒ Assembly-CSharp 一直编译不过）。
    /// 口径与 sjy112.ComputeProbabilities / BatchProbability 一致：
    ///   d2 半顶角(度)，C 圆心，f1/f2 由 h=rp·cos d2、e3=2cos d2/(1+sin d2) 定出，
    ///   概率 = exp(−|d1 + d2f − 2a| / (2a))，a = (rp + r)/2。
    /// 注意：同名参数 d2 会遮蔽字段 d2Deg，这里用 rp 由点集现算。
    /// </summary>
   
    /// <summary>
    /// 局部 xl1：轴方向对三维记忆的影响，不写记忆。
    ///
    /// vt 的语义 = "原本 v3 对应的概率序列"（监督信号）：
    ///   vt[i] = 用原 v3 算出的第 i 点概率。
    /// freqBins 取 0..N-1，于是 FitDispersion 里的"加权平均频段号"
    /// 等价于"以概率为权重的排名中心" —— 轴变了这个中心就变，Bvec（残差向量）就出来。
    ///
    /// ★ 关键（实测踩过）：Q 必须累积【全部候选轴】再一次性 FitDispersion ——
    ///   它要拟合 f = A + B·x 的平面，只放 1 个方向会因"数据点不足"直接返回 0。
    ///   这也正是原始 xl1 里 q 是"字典、逐次 Add"的原因：l 是累积器。
    /// </summary>
    public (float A, Vector3 vss, int nDirs, float meanProb) Xl1Local(
        List<Vector3> points, List<Vector3> axisDirs, float[] vt,
        Vector3 C, Vector3 v3, float rp, float d2Deg, int mode = 1, float phaseRad = 0f)
    {
        if (points == null || points.Count == 0 || axisDirs == null || axisDirs.Count == 0)
            return (0f, Vector3.zero, 0, 0f);

        int N = points.Count;
        var freqBins = new float[N];
        for (int i = 0; i < N; i++) freqBins[i] = i;

        // 累积所有候选轴：每个方向一份概率序列
        var Q = new Dictionary<Vector3, float[]>();
        double mpSum = 0;
        int nDirs = 0;
        foreach (var dir in axisDirs)
        {
            var prob = ComputeProbabilitiesLocal(points, d2Deg, C, dir, rp, mode, phaseRad);
            if (prob.Length != N) continue;
            Q[dir] = prob;
            double mp = 0;
            foreach (var v in prob) mp += v;
            mpSum += mp / Math.Max(1, N);
            nDirs++;
        }
        if (nDirs == 0) return (0f, Vector3.zero, 0, 0f);

        var (A, vss) = FitDispersion(Q, freqBins);
        return (A, vss, nDirs, (float)(mpSum / nDirs));
    }

    /// <summary>
    /// 稳健色散拟合：先【中心化 + 缩放】再走 FitDispersion。
    ///
    /// 为什么必须这么做（实测）：原始 FitDispersion 用正规方程 (XᵀX)，
    /// 而点云几乎落在锥面/近平面片上，坐标的某个方向几乎退化 ⇒ XᵀX 条件数巨大
    /// ⇒ 解出来的 A 和 Bvec 直接爆掉（实测 A=200、|Bvec|=2.8e9）。
    /// 中心化把坐标搬到原点、缩放把三轴拉到同量级之后，同一个正规方程就是良态的。
    /// 返回值里的 Bvec 已经换算回原坐标系（方向不变，模长 = 缩放后的 Bvec / scale）。
    /// </summary>
    public static (float A, Vector3 Bvec, float cond, int nDirs) FitDispersionRobust(
        Dictionary<Vector3, float[]> Q, float[] freqBins)
    {
        int nAll = Q.Count;
        if (nAll == 0) return (0f, Vector3.zero, float.PositiveInfinity, 0);

        // 1) 中心 + 尺度
        Vector3 ctr = Vector3.zero;
        foreach (var kv in Q) ctr += kv.Key;
        ctr /= nAll;

        float scale = 0f;
        foreach (var kv in Q) scale = Mathf.Max(scale, (kv.Key - ctr).magnitude);
        if (!(scale > 1e-12f)) scale = 1f;

        // 2) 归一化后拟合
        var Qn = new Dictionary<Vector3, float[]>();
        foreach (var kv in Q) Qn[(kv.Key - ctr) / scale] = kv.Value;

        var (A, Bn) = FitDispersion(Qn, freqBins);

        // 3) 换算回原坐标系：f = A + Bn·((x-ctr)/scale) = (A - Bn·ctr/scale) + (Bn/scale)·x
        Vector3 B = Bn / scale;
        float A0 = A - Vector3.Dot(Bn / scale, ctr);

        // 条件数估计：把 XtX 的 4×4 直接算出来看主元比
        float cond = CondEstimate(Qn);
        return (A0, B, cond, nAll);
    }

    static float CondEstimate(Dictionary<Vector3, float[]> Q)
    {
        double[,] XtX = new double[4, 4];
        foreach (var kv in Q)
        {
            double[] row = { 1.0, kv.Key.x, kv.Key.y, kv.Key.z };
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++) XtX[r, c] += row[r] * row[c];
        }
        // 对角主元比（粗略条件数）
        double lo = double.MaxValue, hi = 0;
        for (int i = 0; i < 4; i++)
        {
            double v = Math.Abs(XtX[i, i]);
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        return (lo > 1e-300) ? (float)(hi / lo) : float.PositiveInfinity;
    }

    /// <summary>把"原 v3 的逐点概率"折成频段序列（监督信号 vt 的配套）。</summary>
    public static float[] ProbToFreqBins(float[] prob)
    {
        int N = prob == null ? 0 : prob.Length;
        var fb = new float[N];
        if (N == 0) return fb;
        var order = new int[N];
        for (int i = 0; i < N; i++) order[i] = i;
        Array.Sort(order, (a, b) => prob[a].CompareTo(prob[b]));
        for (int r = 0; r < N; r++) fb[order[r]] = r;
        return fb;
    }

    /// <summary>
    /// 局部 xl1（阶段二）：把逐点得分 Dot(v_i - C, vss) 乘上概率当权重，再拟合一次色散。
    /// 这一步才是"分析数据方向对所有三维记忆的影响"：vss 给方向，
    /// 用它加权频率序列得到的第二个 Bvec 就是残差向量的修正量。
    /// </summary>
    public (float A, Vector3 Bvec, float meanScore, int npts) Xl1LocalStage2(
        List<Vector3> points, Vector3 C, Vector3 vss, float[] vt)
    {
        int N = points == null ? 0 : points.Count;
        if (N == 0 || vss.sqrMagnitude < 1e-18f) return (0f, Vector3.zero, 0f, 0);

        var freqBins = new float[N];
        var w = new float[N];
        for (int i = 0; i < N; i++)
        {
            freqBins[i] = i;
            w[i] = Mathf.Abs(Vector3.Dot(points[i] - C, vss))
                 * Mathf.Max(vt != null && i < vt.Length ? vt[i] : 1f, 1e-6f);
        }
        var Q = new Dictionary<Vector3, float[]>();
        Q[vss] = w;
        var (A, Bvec) = FitDispersion(Q, freqBins);

        double sc = 0;
        for (int i = 0; i < N; i++) sc += Vector3.Dot(points[i] - C, vss);
        return (A, Bvec, (float)(sc / N), N);
    }

    /// <summary>
    /// 修正版焦点几何：F± = C + h·v3 ± r·ê2，其中 ê2 ⊥ v3（由 phase 指定绕轴方位角）。
    /// 这是"焦点垂直于主轴"的那一版：h 是沿轴高、r 是垂距，两焦点严格对称于中高平面。
    /// 与旧版（焦点放在轴上）相比，c 从"h·e3"改成真正的半焦距 r = rp·sin d2。
    /// </summary>
    public static (Vector3 f1, Vector3 f2, Vector3 e2) FociPerp(
        Vector3 v3, Vector3 C, float rp, float d2Deg, float phaseRad = 0f)
    {
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        Vector3 ax = (v3.sqrMagnitude > 1e-12f) ? v3.normalized : Vector3.up;
        Vector3 u1 = Vector3.Cross(ax, Vector3.up).normalized;
        if (u1.sqrMagnitude < 1e-8f) u1 = Vector3.Cross(ax, Vector3.forward).normalized;
        Vector3 u2 = Vector3.Cross(ax, u1).normalized;
        Vector3 e2 = (Mathf.Cos(phaseRad) * u1 + Mathf.Sin(phaseRad) * u2).normalized;

        float h = rp * Mathf.Cos(d2Rad);
        float rr = rp * Mathf.Sin(d2Rad);
        Vector3 f1 = C + h * ax + rr * e2;
        Vector3 f2 = C + h * ax - rr * e2;
        return (f1, f2, e2);
    }

    /// <summary>
    /// 局部概率（不写记忆）：给定 (rp, d2, C, 轴) 直接返回逐点概率。
    /// mode: 0 = 旧版（焦点在轴上，L1 核）
    ///       1 = 修正版（焦点垂直 F± = C + h·v3 ± r·ê2，L1 核）
    ///       2 = ★ regime 自动切换：c/a ≤ 1 走椭球(L2 高斯)、c/a > 1 走双曲(L1)
    ///           —— 给神经网络预留的"线性 / 非线性"开关，由 a 决定落在哪一支。
    /// aWeight > 0 时用自由权重 a 当半长轴，否则用 (rp+r)/2。
    /// </summary>
    public float[] ComputeProbabilitiesLocal(List<Vector3> points, float d2Deg,
                                             Vector3 C, Vector3 v3, float rp,
                                             int mode = 1, float phaseRad = 0f, float aWeight = 0f)
    {
        if (points == null || points.Count == 0) return new float[0];
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        rp = Mathf.Max(rp, 1e-9f);
        float h = rp * Mathf.Cos(d2Rad);
        float rr = rp * Mathf.Sin(d2Rad);
        float a = (aWeight > 0f) ? aWeight : (rp + rr) * 0.5f;

        Vector3 ax = (v3.sqrMagnitude > 1e-12f) ? v3.normalized : Vector3.up;
        Vector3 f1, f2;
        if (mode == 0)
        {
            var fo = FociPerp(ax, C, rp, d2Deg, phaseRad);
            f1 = fo.f1; f2 = fo.f2;
        }
        else
        {
            float e3 = (float)(Math.Cos(d2Rad) * 2.0 / (1.0 + Math.Sin(d2Rad)));
            float c = h * e3;
            f1 = C + (h + c) * ax;
            f2 = C + (h - c) * ax;
        }

        // 核选择：mode 2 按 c/a = r/a 自动选；否则固定 L1
        int kernel = (mode == 2) ? ((rr <= a) ? 0 : 1) : 1;

        var fff = new float[points.Count];
        for (int i = 0; i < points.Count; i++)
        {
            float d1 = Vector3.Distance(points[i], f1);
            float d2f = Vector3.Distance(points[i], f2);
            if (kernel == 0)
            {
                double sig = Math.Max(a, 1e-9);
                double dlt = d1 + d2f - 2.0 * a;             // 椭球支：Gaussian（L2）
                fff[i] = (float)Math.Exp(-(dlt * dlt) / (2.0 * sig * sig));
            }
            else
            {
                float delta = d1 + d2f - 2f * a;             // 双曲支：Laplace（L1）
                fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));
            }
        }
        return fff;
    }

    /// <summary>
    /// regime 判定（神经网络里的"线性 / 非线性"门）：返回 (isElliptic, cOverA, a, c)。
    ///   cOverA = c/a = r/a；修正焦点几何下 c = 半焦距 = r = rp·sin d2。
    ///   cOverA ≤ 1 → 椭球支（线性）；> 1 → 双曲支（非线性）。
    /// aWeight > 0 时用自由权重 a，否则用 (rp+r)/2。
    /// </summary>
    public static (bool isElliptic, float cOverA, float a, float c) Regime(
        float rp, float d2Deg, float aWeight = 0f)
    {
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        float r = rp * Mathf.Sin(d2Rad);
        float a = (aWeight > 0f) ? aWeight : (rp + r) * 0.5f;
        float c = r;
        float cOverA = (a > 1e-12f) ? (c / a) : float.PositiveInfinity;
        return (cOverA <= 1f, cOverA, a, c);
    }

    /// <summary>
    /// 从三维记忆几何直接取 n 个候选轴方向 —— FitDispersion 至少要 4 个方向才能拟合平面，
    /// 这里正好补上（不需要外部提供方向）。
    /// </summary>
    public static List<Vector3> MemoryAxes(Vector3 v3, Vector3 C, float rp, float d2Deg, int n = 8)
    {
        var list = new List<Vector3>(n);
        if (n <= 0) return list;
        for (int k = 0; k < n; k++)
        {
            float ph = k * 2f * Mathf.PI / n;
            list.Add(FociPerp(v3, C, rp, d2Deg, ph).e2);
        }
        return list;
    }

    




}


public partial class ModularMemory
{
    // ============================================================
    // 核心存储：每步的**增量** X_delta_i
    // ============================================================
    public List<double[]> X_storage = new();

    // 参考起点（用于从 X 恢复 Ω）
    public Complex Omega_0;
    public Complex T30, T45;

    // ============================================================
    // 加入一个模变换（存增量，不存累积）
    // ============================================================
    public void AddModMatrix((int a, int b, int c, int d) M)
    {
        // M → X_delta（增量）
        var X_delta = MatrixToLie(M);
        X_storage.Add(X_delta);   // ← 只存增量
    }

    // ============================================================
    // 训练：加入梯度
    // ============================================================
    public void AddDelta(double[] dX)
    {
        X_storage.Add((double[])dX.Clone());
    }

    // ============================================================
    // 累积到第 n 步：X_total = Σ_{i≤n} X_delta_i
    // ============================================================
    public double[] GetCumulative(int n)
    {
        var X_total = new double[3];
        for (int i = 0; i <= n && i < X_storage.Count; i++)
            for (int k = 0; k < 3; k++)
                X_total[k] += X_storage[i][k];
        return X_total;
    }

    public double[] GetCurrentCumulative()
    {
        return GetCumulative(X_storage.Count - 1);
    }

    // ============================================================
    // 等差检验：看每步增量是否相同
    // ============================================================
    public bool CheckUniformity(double tol = 1e-3)
    {
        if (X_storage.Count < 2)
        {
            UnityEngine.Debug.LogWarning("存储不足 2 项");
            return false;
        }

        // 参考步长 = 第一步
        var d0 = X_storage[0];

        for (int n = 1; n < X_storage.Count; n++)
        {
            double diff = Norm(Sub(X_storage[n], d0));
            if (diff > tol)
            {
                UnityEngine.Debug.Log($"第 {n} 步不匀速: diff = {diff:E3}");
                return false;
            }
        }
        return true;
    }

    // ============================================================
    // 求平均步长（用于外推）
    // ============================================================
    public double[] GetMeanStep()
    {
        var d = new double[3];
        foreach (var Xi in X_storage)
            for (int k = 0; k < 3; k++)
                d[k] += Xi[k];
        for (int k = 0; k < 3; k++)
            d[k] /= X_storage.Count;
        return d;
    }

    // ============================================================
    // 外推：从当前状态走 n 步
    // ============================================================
    public double[] Extrapolate(int stepsAhead)
    {
        var d = GetMeanStep();
        var X_current = GetCurrentCumulative();
        var X_new = new double[3];
        for (int k = 0; k < 3; k++)
            X_new[k] = X_current[k] + stepsAhead * d[k];
        return X_new;
    }

    // ============================================================
    // 从 X 恢复 Ω 和 τ
    // ============================================================
    public Complex XToTau(double[] X)
    {
        var M = ExpToDiscrete(X);
        return ModMatrix.Apply(M, T30);
    }

    public (int a, int b, int c, int d) ExpToDiscrete(double[] X)
    {
        var matX = LieToMatrix(X);
        var Mc = Exp(matX);
        return QuantizeToSL2Z(Mc);
    }

    // ============================================================
    // 链式解码（在 X 空间做，加等差检验）
    // ============================================================
    public List<double[]> DecodeChain(double tol = 1e-2)
    {
        var result = new List<double[]>();

        // 用累积位置
        var cumul = new List<double[]>();
        var X_acc = new double[3];
        for (int i = 0; i < X_storage.Count; i++)
        {
            for (int k = 0; k < 3; k++)
                X_acc[k] += X_storage[i][k];
            cumul.Add((double[])X_acc.Clone());
        }

        // 等差检验
        if (!CheckUniformity(tol))
        {
            UnityEngine.Debug.LogWarning("增量非等差，返回原始累积");
            return cumul;
        }

        // 等差 → 用两端重建
        var X0 = cumul[0];
        var XN = cumul[cumul.Count - 1];
        int N = cumul.Count - 1;
        var d = new double[3];
        for (int k = 0; k < 3; k++)
            d[k] = (XN[k] - X0[k]) / N;

        for (int n = 0; n <= N; n++)
        {
            var X_n = new double[3];
            for (int k = 0; k < 3; k++)
                X_n[k] = X0[k] + n * d[k];
            result.Add(X_n);
        }
        return result;
    }

    // ============================================================
    // 重置
    // ============================================================
    public void Reset()
    {
        X_storage.Clear();
    }

    public double RegLoss()
    {
        var X = GetCurrentCumulative();
        double s = 0;
        for (int k = 0; k < 3; k++) s += X[k] * X[k];
        return s;
    }

    // ============================================================
    // 工具
    // ============================================================
    static double[] Sub(double[] a, double[] b)
    {
        var r = new double[a.Length];
        for (int i = 0; i < a.Length; i++) r[i] = a[i] - b[i];
        return r;
    }

    static double Norm(double[] v)
    {
        double s = 0;
        foreach (var x in v) s += x * x;
        return Math.Sqrt(s);
    }
    static double[] MatrixToLie((int a, int b, int c, int d) M)
    {
        // 单位矩阵 → 零
        if (M.a == 1 && M.b == 0 && M.c == 0 && M.d == 1)
            return new double[3];

        // 构造 Complex[,]（不是 Matrix<double>）
        var mat = new Complex[2, 2]
        {
        { new Complex(M.a, 0), new Complex(M.b, 0) },
        { new Complex(M.c, 0), new Complex(M.d, 0) }
        };

        // 调 LogComplex（Complex[,] → Complex[,]）
        var logM = LogComplex(mat);

        // 检查 NaN（分别检查 Real 和 Imaginary）
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                if (double.IsNaN(logM[i, j].Real) ||
                    double.IsNaN(logM[i, j].Imaginary))
                    return new double[3];

        // 提取 sl(2,ℝ) 的 3 维系数
        // 因为 M 是实数矩阵，logM 也是实数矩阵（虚部为 0）
        return new double[]
        {
        0.5 * (logM[0, 0].Real - logM[1, 1].Real),
        logM[0, 1].Real,
        logM[1, 0].Real
        };
    }
    public static Complex[,] LogComplex(Complex[,] M)
    {
        Complex tr = M[0, 0] + M[1, 1];
        Complex det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0];
        Complex disc = tr * tr - 4 * det;

        // 保护：det ≈ 0 时退化
        if (Complex.Abs(det) < 1e-15)
            return new Complex[2, 2]
            {
            { Complex.Zero, Complex.Zero },
            { Complex.Zero, Complex.Zero }
            };

        Complex sqrtDisc = Complex.Sqrt(disc);
        Complex l1 = (tr + sqrtDisc) / 2;
        Complex l2 = (tr - sqrtDisc) / 2;

        Complex alpha, beta;
        if (Complex.Abs(l1 - l2) < 1e-12)
        {
            // 重根
            if (Complex.Abs(l1) < 1e-15)
                return new Complex[2, 2];
            alpha = 1.0 / l1;
            beta = Complex.Log(l1) - 1;
        }
        else
        {
            Complex ll1 = Complex.Log(l1);
            Complex ll2 = Complex.Log(l2);
            alpha = (ll1 - ll2) / (l1 - l2);
            beta = (l1 * ll2 - l2 * ll1) / (l1 - l2);
        }

        return new Complex[2, 2]
        {
        { alpha * M[0, 0] + beta, alpha * M[0, 1] },
        { alpha * M[1, 0], alpha * M[1, 1] + beta }
        };
    }

    static Matrix<double> LieToMatrix(double[] c)
    {
        return Matrix<double>.Build.DenseOfArray(new double[,]
        {
            {  c[0], c[1] },
            {  c[2], -c[0] }
        });
    }

    static (int a, int b, int c, int d) QuantizeToSL2Z(Matrix<double> M)
    {
        int a = (int)Math.Round(M[0, 0]);
        int b = (int)Math.Round(M[0, 1]);
        int c = (int)Math.Round(M[1, 0]);
        int d = (int)Math.Round(M[1, 1]);

        if (a * d - b * c == 1) return (a, b, c, d);
        if (a != 0 && (1 + b * c) % a == 0)
        {
            d = (1 + b * c) / a;
            if (a * d - b * c == 1) return (a, b, c, d);
        }
        return (1, 0, 0, 1);
    }
    public static Matrix<double> Exp(Matrix<double> A)
    {
        double a = A[0, 0], b = A[0, 1], c = A[1, 0], d = A[1, 1];
        double tr = a + d;
        double det = a * d - b * c;
        double disc = tr * tr - 4 * det;

        double alpha, beta;

        if (disc > 1e-12)
        {
            // 实特征值
            double sq = Math.Sqrt(disc);
            double l1 = (tr + sq) / 2;
            double l2 = (tr - sq) / 2;
            double e1 = Math.Exp(l1);
            double e2 = Math.Exp(l2);
            alpha = (e1 - e2) / (l1 - l2);
            beta = (l1 * e2 - l2 * e1) / (l1 - l2);
        }
        else if (disc < -1e-12)
        {
            // 复特征值 re ± i·im
            double s = Math.Sqrt(-disc);
            double re = tr / 2;
            double im = s / 2;
            double er = Math.Exp(re);
            alpha = er * Math.Sin(im) / im;
            beta = er * (Math.Cos(im) - re * Math.Sin(im) / im);
        }
        else
        {
            // 重根
            double l = tr / 2;
            double el = Math.Exp(l);
            alpha = el;
            beta = el * (1 - l);
        }

        return Matrix<double>.Build.DenseOfArray(new double[,]
        {
            { alpha * a + beta, alpha * b },
            { alpha * c, alpha * d + beta }
        });
    }

    // Exp / Log（2×2 解析公式）
    public static Matrix<double> Log(Matrix<double> M)
    {
        double a = M[0, 0], b = M[0, 1], c = M[1, 0], d = M[1, 1];
        double tr = a + d;
        double det = a * d - b * c;
        double disc = tr * tr - 4 * det;

        if (det <= 1e-15)
            return Matrix<double>.Build.Dense(2, 2);   // 退化

        double alpha, beta;

        if (disc > 1e-12)
        {
            // 双曲：实特征值
            double sq = Math.Sqrt(disc);
            double l1 = (tr + sq) / 2;
            double l2 = (tr - sq) / 2;
            if (l1 <= 0 || l2 <= 0)
                return Matrix<double>.Build.Dense(2, 2);
            double ll1 = Math.Log(l1);
            double ll2 = Math.Log(l2);
            alpha = (ll1 - ll2) / (l1 - l2);
            beta = (l1 * ll2 - l2 * ll1) / (l1 - l2);
        }
        else if (disc < -1e-12)
        {
            // 椭圆：复特征值 re ± i·im
            double s = Math.Sqrt(-disc);
            double re = tr / 2;
            double im = s / 2;
            double logAbs = 0.5 * Math.Log(det);   // log|λ|
            double theta = Math.Atan2(im, re);
            alpha = theta / im;
            beta = logAbs - re * theta / im;
        }
        else
        {
            // 抛物：重根
            double l = tr / 2;
            if (l <= 0) return Matrix<double>.Build.Dense(2, 2);
            alpha = 1.0 / l;
            beta = Math.Log(l) - 1;
        }

        return Matrix<double>.Build.DenseOfArray(new double[,]
        {
            { alpha * a + beta, alpha * b },
            { alpha * c, alpha * d + beta }
        });
    }

}
public static class ModMatrix
{
    // ============================================================
    // 1. 从两点算模变换矩阵 M
    // ============================================================
    public static (int a, int b, int c, int d) Compute(
        Complex t_ref, Complex t_target)
    {
        var M_ref = ReduceToMatrix(t_ref);
        var M_target = ReduceToMatrix(t_target);

        // 不同轨道 → 返回单位
        Complex red_ref = Apply(M_ref, t_ref);
        Complex red_target = Apply(M_target, t_target);
        if ((red_ref - red_target).Magnitude > 1e-6)
        {
            UnityEngine.Debug.LogWarning(
                $"不同模轨道：{red_ref} vs {red_target}");
            return (1, 0, 0, 1);
        }

        // M = M_ref⁻¹ · M_target
        return Mul(Inverse(M_ref), M_target);
    }

    // ============================================================
    // 2. 应用矩阵：τ → (aτ+b)/(cτ+d)
    // ============================================================
    public static Complex Apply(
        (int a, int b, int c, int d) M, Complex tau)
    {
        Complex num = new Complex(M.a, 0) * tau + M.b;
        Complex den = new Complex(M.c, 0) * tau + M.d;
        return den.Magnitude < 1e-15 ? tau : num / den;
    }

    // ============================================================
    // 3. 矩阵乘法
    // ============================================================
    public static (int a, int b, int c, int d) Mul(
        (int a, int b, int c, int d) A,
        (int a, int b, int c, int d) B)
    {
        return (
            A.a * B.a + A.b * B.c,
            A.a * B.b + A.b * B.d,
            A.c * B.a + A.d * B.c,
            A.c * B.b + A.d * B.d
        );
    }

    // ============================================================
    // 4. 逆矩阵（SL(2,Z)：det = 1）
    // ============================================================
    public static (int a, int b, int c, int d) Inverse(
        (int a, int b, int c, int d) M)
    {
        return (M.d, -M.b, -M.c, M.a);
    }

    // ============================================================
    // 5. 验证
    // ============================================================
    public static bool IsValid(
        (int a, int b, int c, int d) M)
    {
        return M.a * M.d - M.b * M.c == 1;
    }

    // ============================================================
    // 6. 核心：约化到基本域，同时累积 S, T 矩阵
    // ============================================================
    public static (int a, int b, int c, int d) ReduceToMatrix(Complex tau)
    {
        // M 累积：从 τ 出发到基本域的变换
        // 每步 τ ← g·τ，同时 M ← g·M
        var M = (a: 1, b: 0, c: 0, d: 1);

        for (int iter = 0; iter < 100; iter++)
        {
            // 平移：Re τ → [-1/2, 1/2]
            int k = (int)Math.Round(tau.Real);
            if (k != 0)
            {
                tau -= k;
                // T^{-k} = [[1, -k], [0, 1]]
                M = Mul((1, -k, 0, 1), M);
            }

            // |τ| ≥ 1？停
            if (tau.Magnitude >= 1.0 - 1e-12) break;

            // S：τ → -1/τ
            tau = -1.0 / tau;
            M = Mul((0, -1, 1, 0), M);
        }

        return M;
    }
}
public static class ExactConvert
{
    /// <summary>
    /// 正向：返回 θ∥ + 每个 a_i 相对 θ∥ 的偏移
    /// </summary>
    public static (double thetaPar, double[] thetas, double[] deltaA)
        ExtractExact(Complex[] r, Complex[] tuas)
    {
        int N = r.Length;

        double[] aList = new double[N];
        double[] bList = new double[N];

        for (int i = 0; i < N; i++)
        {
            var (a, b) = GridCoords(r[i], tuas[i]);
            aList[i] = a;
            bList[i] = b;
        }

        // 圆平均得 θ∥
        double cosSum = 0, sinSum = 0;
        for (int i = 0; i < N; i++)
        {
            cosSum += Math.Cos(2 * Math.PI * aList[i]);
            sinSum += Math.Sin(2 * Math.PI * aList[i]);
        }
        double thetaPar = Math.Atan2(sinSum, cosSum);
        if (thetaPar < 0) thetaPar += 2 * Math.PI;

        double aPar = thetaPar / (2 * Math.PI);

        // 每个 a_i 的偏移
        var deltaA = new double[N];
        var thetas = new double[N];
        for (int i = 0; i < N; i++)
        {
            deltaA[i] = WrapToPi(2 * Math.PI * (aList[i] - aPar));
            thetas[i] = 2 * Math.PI * bList[i];
        }

        return (thetaPar, thetas, deltaA);
    }

    /// <summary>
    /// 反向：用 θ∥ + thetas + deltaA 精确恢复
    /// </summary>
    public static Complex[] Reconstruct(
    double thetaPar, double[] thetas, Complex[] taus)
    {
        int N = taus.Length;
        var r = new Complex[N];
        double a = thetaPar / (2 * Math.PI);
        a -= Math.Floor(a);

        for (int i = 0; i < N; i++)
        {
            double b = thetas[i] / (2 * Math.PI);
            b -= Math.Floor(b);
            r[i] = a + b * taus[i];
        }
        return r;
    }
    public static Complex[] ReconstructExact(
        double thetaPar, double[] thetas, double[] deltaA,
        Complex[] taus)
    {
        int N = taus.Length;
        var r = new Complex[N];

        double aPar = Mod1(thetaPar / (2 * Math.PI));

        for (int i = 0; i < N; i++)
        {
            double a = Mod1(aPar + deltaA[i] / (2 * Math.PI));
            double b = Mod1(thetas[i] / (2 * Math.PI));
            r[i] = a + b * taus[i];
        }
        return r;
    }

    public static double WrapToPi(double x)
    {
        while (x > Math.PI) x -= 2 * Math.PI;
        while (x < -Math.PI) x += 2 * Math.PI;
        return x;
    }

    public static double Mod1(double x)
    {
        x -= Math.Floor(x);
        if (x < 0) x += 1;
        return x;
    }

    public static (double a, double b) GridCoords(Complex z, Complex tau)
    {
        // 用 FastLattice（更快）
        Complex lambda = FastLattice.NearestLatticePoint(z, tau);
        Complex w = z - lambda;

        double b = w.Imaginary / tau.Imaginary;
        double a = w.Real - b * tau.Real;

        a -= Math.Floor(a);
        b -= Math.Floor(b);
        return (a, b);
    }

}
public static class FourKernel
{
    public enum Geo { Elliptic, Hyperbolic }
    public enum Ker { Gaussian, Laplacian }

    // ---------- 偏离量 ----------
    public static double Delta(double d1, double d2, double a, Geo geo)
        => geo == Geo.Elliptic
            ? (d1 + d2 - 2.0 * a)
            : (Math.Abs(d1 - d2) - 2.0 * a);

    // ---------- 四种碱基 ----------
    /// <summary>EG：椭圆 + 高斯</summary>
    public static double EG(double d1, double d2, double a)
    {
        double d = d1 + d2 - 2.0 * a;
        return Math.Exp(-(d * d) / (8.0 * a * a));
    }

    /// <summary>EL：椭圆 + 拉普拉斯</summary>
    public static double EL(double d1, double d2, double a)
    {
        double d = d1 + d2 - 2.0 * a;
        return Math.Exp(-Math.Abs(d) / (2.0 * a));
    }

    /// <summary>HG：双曲 + 高斯</summary>
    public static double HG(double d1, double d2, double a)
    {
        double d = Math.Abs(d1 - d2) - 2.0 * a;
        return Math.Exp(-(d * d) / (8.0 * a * a));
    }

    /// <summary>HL：双曲 + 拉普拉斯</summary>
    public static double HL(double d1, double d2, double a)
    {
        double d = Math.Abs(d1 - d2) - 2.0 * a;
        return Math.Exp(-Math.Abs(d) / (2.0 * a));
    }

    // ---------- 统一出口 ----------
    public static double Eval(double d1, double d2, double a, Geo geo, Ker ker)
    {
        if (a <= 0) a = 1e-12;
        switch (geo, ker)
        {
            case (Geo.Elliptic, Ker.Gaussian): return EG(d1, d2, a);
            case (Geo.Elliptic, Ker.Laplacian): return EL(d1, d2, a);
            case (Geo.Hyperbolic, Ker.Gaussian): return HG(d1, d2, a);
            case (Geo.Hyperbolic, Ker.Laplacian): return HL(d1, d2, a);
        }
        return 0.0;
    }

    // ---------- 单距离版本（给 prob1 / prob2 用） ----------
    /// <summary>单距离 + 高斯：exp(-d²/(2σ²))</summary>
    public static double SingleGauss(double d, double sigma)
    {
        if (sigma <= 0) sigma = 1e-12;
        return Math.Exp(-(d * d) / (2.0 * sigma * sigma));
    }

    /// <summary>单距离 + 拉普拉斯：exp(-|d|/b)</summary>
    public static double SingleLap(double d, double b)
    {
        if (b <= 0) b = 1e-12;
        return Math.Exp(-Math.Abs(d) / b);
    }

    // ---------- 按 c/a 自动选几何 ----------
    /// <summary>c/a < 1 → 椭圆；c/a > 1 → 双曲。</summary>
    public static Geo GeoFromC(double c, double a)
        => (c <= a) ? Geo.Elliptic : Geo.Hyperbolic;

    // ---------- 批量 ----------
    public static void Batch(List<Vector3> pts, Vector3 F1, Vector3 F2,
                             double a, Geo geo, Ker ker, double[] outp)
    {
        for (int i = 0; i < pts.Count; i++)
        {
            double d1 = Vector3.Distance(pts[i], F1);
            double d2 = Vector3.Distance(pts[i], F2);
            outp[i] = Eval(d1, d2, a, geo, ker);
        }
    }

    public static double[] Batch(List<Vector3> pts, Vector3 F1, Vector3 F2,
                                 double a, Geo geo, Ker ker)
    {
        var outp = new double[pts.Count];
        Batch(pts, F1, F2, a, geo, ker, outp);
        return outp;
    }
}
public class AVD
{
    
    public static Complex Fix(Complex z)
    {
        if (Math.Abs(z.Imaginary) < 1e-15)
            return new Complex(z.Real, 1.0);
        return z;
    }
    public static Complex[] FixAll(Complex[] z)
    {
        var result = new Complex[z.Length];
        for (int i = 0; i < z.Length; i++)
            result[i] = Fix(z[i]);
        return result;
    }
    public static double[][] ComputeProbabilitiesFromTaus(List<Complex> zs, Complex t30, Complex t45, double a)
    {
        int n = zs.Count;
        double[] d1Arr = new double[n];
        double[] d2Arr = new double[n];

        for (int i = 0; i < n; i++)
        {
            Complex d1z = FastLattice.NearestLatticePoint(zs[i], t30);
            Complex d2z = FastLattice.NearestLatticePoint(zs[i], t45);

            d1Arr[i] = (zs[i] - d1z).Magnitude;   // Complex.Magnitude 本来就是 double
            d2Arr[i] = (zs[i] - d2z).Magnitude;
        }

        double[] sigm = new double[3];

        // 2. 分别估计 sigma1 和 sigma2（RMS）
        double sigma1 = ComputeRMS(d1Arr);
        double sigma2 = ComputeRMS(d2Arr);
        sigm[1] = sigma1;
        sigm[2] = sigma2;

        // 3. 两个独立概率场
        double[] prob1 = new double[n];
        double[] prob2 = new double[n];

        for (int i = 0; i < n; i++)
        {
            prob1[i] = Math.Exp(-(d1Arr[i] * d1Arr[i]) / (2.0 * sigma1 * sigma1));
            prob2[i] = Math.Exp(-(d2Arr[i] * d2Arr[i]) / (2.0 * sigma2 * sigma2));
        }

        // 组合距离的 sigma
        double[] distTotal = new double[n];
        for (int i = 0; i < n; i++)
            distTotal[i] = d1Arr[i] + d2Arr[i] - 2.0 * a;

        double[] probTotal = new double[n];
        for (int i = 0; i < n; i++)
            probTotal[i] = Math.Exp(-Math.Abs(distTotal[i]) / (2.0 * a));

        // 返回四个数组（注意：原来是三个 prob + 一个 sigm，一共 4 个）
        return new double[][] { probTotal, prob1, prob2, sigm };
    }

    public static double ComputeRMS(double[] values)
    {
        double sumSq = 0.0;
        foreach (double v in values) sumSq += v * v;
        return Math.Sqrt(sumSq / values.Length);
    }













    public static float[] NormalizedProbabilities(
    List<Vector3> pts, Vector3 F1, Vector3 F2,
    float a, float T = 1f)
    {
        int n = pts.Count;
        var delta = new float[n];
        double sumSq = 0;
        for (int i = 0; i < n; i++)
        {
            float d1 = Vector3.Distance(pts[i], F1);
            float d2 = Vector3.Distance(pts[i], F2);
            delta[i] = d1 + d2 - 2f * a;
            sumSq += delta[i] * delta[i];
        }
        double rms = Math.Sqrt(sumSq / n);
        double sigma = Math.Max(T * rms, 1e-9);   // ★ T 独立

        var logit = new double[n];
        double maxLogit = double.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            logit[i] = -(delta[i] * delta[i]) / (2 * sigma * sigma);
            if (logit[i] > maxLogit) maxLogit = logit[i];
        }

        double Z = 0;
        var p = new double[n];
        for (int i = 0; i < n; i++)
        {
            p[i] = Math.Exp(logit[i] - maxLogit);
            Z += p[i];
        }
        var outp = new float[n];
        for (int i = 0; i < n; i++) outp[i] = (float)(p[i] / Z);
        return outp;   // Σ = 1
    }
    public static Complex[] EncodeToComplex(float[] p, double[] logit)
    {
        var z = new Complex[p.Length];
        for (int i = 0; i < p.Length; i++)
        {
            double pi = Math.Max(p[i], 1e-12);
            double phi = Math.PI / 2 - Math.Atan(pi);        // 相位：归一化概率
            double mag = Math.Sqrt(Math.Exp(logit[i]));       // 模长：未归一化似然
            z[i] = Complex.FromPolarCoordinates(mag, phi);
        }
        return z;
    }

   






    
    // ============================================================
    // 主函数：Kabsch → 新的 τ
    // ============================================================
    public static Complex KabschToNewTau(
        List<Vector3> modelDirs,
        List<Vector3> targetDirs,
        Complex tau_current,
        float[] weights = null)
    {
        // 1. Kabsch → 四元数
        var q = KabschAlign(modelDirs, targetDirs, weights);

        // 2. 四元数 → SU(2) 矩阵
        var M = QuaternionToSU2(q);

        // 3. SU(2) 作用在 τ 上
        return ApplySU2ToTau(M, tau_current);
    }

    // ============================================================
    // Kabsch（原版）
    // ============================================================
    public static Quaternion KabschAlign(
        List<Vector3> modelDirs,
        List<Vector3> targetDirs,
        float[] weights = null)
    {
        int n = modelDirs.Count;
        if (weights == null) weights = Enumerable.Repeat(1f, n).ToArray();

        // 1. 协方差矩阵
        double[,] H = new double[3, 3];
        for (int i = 0; i < n; i++)
        {
            Vector3 a = modelDirs[i];
            Vector3 b = targetDirs[i];
            double w = weights[i];
            H[0, 0] += w * a.x * b.x; H[0, 1] += w * a.x * b.y; H[0, 2] += w * a.x * b.z;
            H[1, 0] += w * a.y * b.x; H[1, 1] += w * a.y * b.y; H[1, 2] += w * a.y * b.z;
            H[2, 0] += w * a.z * b.x; H[2, 1] += w * a.z * b.y; H[2, 2] += w * a.z * b.z;
        }

        // 2. SVD
        var Hmat = Matrix<double>.Build.DenseOfArray(H);
        var svd = Hmat.Svd(computeVectors: true);
        var U = svd.U;
        var Vt = svd.VT;

        // 3. R = U · diag(1,1,det) · V^T
        double det = (U * Vt).Determinant();
        var D = Matrix<double>.Build.DenseIdentity(3);
        D[2, 2] = det >= 0 ? 1 : -1;
        var R = U * D * Vt;
        
        var S = svd.S;
        Debug.Log($"奇异值 = ({S[0]:F6}, {S[1]:F6}, {S[2]:F6})");
        // 4. 矩阵 → 四元数
        return MatrixToQuaternion(R);
    }

    // ============================================================
    // 四元数 → SU(2) 矩阵（2×2 复数）
    // ============================================================
    public static Complex[,] QuaternionToSU2(Quaternion q)
    {
        // 归一化
        float mag = Mathf.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (mag < 1e-12f) return IdentitySU2();
        float inv = 1f / mag;
        float x = q.x * inv, y = q.y * inv, z = q.z * inv, w = q.w * inv;

        // SU(2) 表示：
        // [[w + i·z,  y + i·x],
        //  [-y + i·x, w - i·z]]
        var M = new Complex[2, 2];
        M[0, 0] = new Complex(w, z);
        M[0, 1] = new Complex(y, x);
        M[1, 0] = new Complex(-y, x);
        M[1, 1] = new Complex(w, -z);
        return M;
    }

    static Complex[,] IdentitySU2()
    {
        return new Complex[2, 2]
        {
            { Complex.One, Complex.Zero },
            { Complex.Zero, Complex.One }
        };
    }

    // ============================================================
    // SU(2) 矩阵作用在 τ 上
    // ============================================================
    public static Complex ApplySU2ToTau(Complex[,] M, Complex tau)
    {
        Complex num = M[0, 0] * tau + M[0, 1];
        Complex den = M[1, 0] * tau + M[1, 1];
        if (den.Magnitude < 1e-15) return tau;

        Complex result = num / den;

        // 归一化到基本域（用 -1/τ 和 τ±1）
        for (int iter = 0; iter < 100; iter++)
        {
            if (result.Imaginary < 0)
                result = -Complex.One / result;
            if (Math.Abs(result.Imaginary) < 1e-6)
                result = new Complex(result.Real, 1e-6);

            if (result.Magnitude < 1)
            {
                result = -Complex.One / result;
                continue;
            }
            if (result.Real > 0.5) result -= Complex.One;
            else if (result.Real < -0.5) result += Complex.One;
            else break;
        }
        return result;
    }
    // ============================================================
    // 3×3 矩阵 → 四元数（Shepperd 方法）
    // ============================================================
    public static Quaternion MatrixToQuaternion(Matrix<double> R)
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

        // 归一化
        float mag = Mathf.Sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (mag > 1e-12f)
            return new Quaternion(qx / mag, qy / mag, qz / mag, qw / mag);
        return Quaternion.identity;
    }

}



public struct ModState
{
    public Complex Z;        // 记忆复数
    public Complex Tau;      // 当前模参数
    public double[] X;       // 累积李代数系数（3 维）
    public int TokenId;      // 原始 token 索引
}
public static class SL2ZEnum
{
    /// <summary>枚举 |a|,|b|,|c|,|d| ≤ bound 的 SL(2,Z) 元素。</summary>
    public static List<(int a, int b, int c, int d)> Enumerate(int bound = 2)
    {
        var list = new List<(int, int, int, int)>();
        for (int a = -bound; a <= bound; a++)
            for (int b = -bound; b <= bound; b++)
                for (int c = -bound; c <= bound; c++)
                    for (int d = -bound; d <= bound; d++)
                    {
                        if (a * d - b * c == 1)
                            list.Add((a, b, c, d));
                    }
        return list;
    }

    /// <summary>Hecke 算子 T_n 的所有代表元：{[[a,b],[0,d]] : a·d=n, 0≤b<d}。</summary>
    public static List<(int a, int b, int c, int d)> Hecke(int n)
    {
        var list = new List<(int, int, int, int)>();
        if (n <= 0) return list;
        for (int a = 1; a <= n; a++)
        {
            if (n % a != 0) continue;
            int d = n / a;
            for (int b = 0; b < d; b++)
                list.Add((a, b, 0, d));
        }
        return list;
    }
}
public static class Transition
{
    /// <summary>
    /// log P(z → M·z | τ) = -d(z, L_{M·τ})² / (2σ²)
    /// d 是 z 到格 L_{M·τ} 的最近距离。
    /// </summary>
    public static double LogProb(Complex z, Complex tau,
                                 (int a, int b, int c, int d) M,
                                 double sigma)
    {
        if (sigma <= 0) sigma = 1e-6;
        Complex tauNew = ModMatrix.Apply(M, tau);
        if (tauNew.Imaginary < 1e-9) tauNew = new Complex(tauNew.Real, 1e-9);

        Complex lambda = FastLattice.NearestLatticePoint(z, tauNew);
        double d = (z - lambda).Magnitude;
        return -(d * d) / (2 * sigma * sigma);
    }

    /// <summary>
    /// 模不变权重：用 |j(τ)| 或者 |q| 做修正，让远离 cusp 的转移不被过度惩罚。
    /// 默认不用（w = 1）。
    /// </summary>
    public static double ModWeight(Complex tau, Complex tauNew)
    {
        // 例如：|η(τ)| 的比值，或者 |q| = exp(-π·Im τ)
        double qOld = Math.Exp(-Math.PI * tau.Imaginary);
        double qNew = Math.Exp(-Math.PI * tauNew.Imaginary);
        return Math.Max(qNew / Math.Max(qOld, 1e-30), 1e-12);
    }
}
public static class MarkovMatrix
{
    /// <summary>
    /// 构造 N×N 转移矩阵。
    ///   P[i,j] = Σ_{M: M·τ_i ≈ τ_j} exp(-d(z_j, L_{M·τ_i})² / 2σ²)
    /// 简化版：对每个 i，遍历所有 M，把概率按 M·τ_i 落到最近的 τ_j 上。
    /// </summary>
    public static double[,] Build(
        ModState[] states,
        List<(int a, int b, int c, int d)> Ms,
        double sigma,
        double tauTol = 1e-6)
    {
        int N = states.Length;
        var P = new double[N, N];

        for (int i = 0; i < N; i++)
        {
            Complex tauI = states[i].Tau;
            for (int m = 0; m < Ms.Count; m++)
            {
                Complex tauNew = ModMatrix.Apply(Ms[m], tauI);
                if (tauNew.Imaginary < 1e-9)
                    tauNew = new Complex(tauNew.Real, 1e-9);

                // 找最近的 j（τ 相同或极近）
                for (int j = 0; j < N; j++)
                {
                    double dTau = (states[j].Tau - tauNew).Magnitude;
                    if (dTau > tauTol) continue;

                    // 用 z_j 在新格上的距离
                    Complex lambda = FastLattice.NearestLatticePoint(states[j].Z, tauNew);
                    double d = (states[j].Z - lambda).Magnitude;
                    double lp = -(d * d) / (2 * sigma * sigma);

                    // 模权重（可选）
                    lp += Math.Log(Transition.ModWeight(tauI, tauNew) + 1e-30);

                    P[i, j] += Math.Exp(lp);
                }
            }
        }
        return P;
    }

    /// <summary>行归一化；全零行变成均匀分布。</summary>
    public static void NormalizeRows(double[,] P)
    {
        int N = P.GetLength(0);
        for (int i = 0; i < N; i++)
        {
            double sum = 0;
            for (int j = 0; j < N; j++) sum += P[i, j];
            if (sum < 1e-30)
            {
                double u = 1.0 / N;
                for (int j = 0; j < N; j++) P[i, j] = u;
            }
            else
            {
                for (int j = 0; j < N; j++) P[i, j] /= sum;
            }
        }
    }

    /// <summary>加自环，保证链不早停。</summary>
    public static void AddSelfLoop(double[,] P, double eps = 1e-3)
    {
        int N = P.GetLength(0);
        for (int i = 0; i < N; i++)
        {
            P[i, i] += eps;
            double sum = 0;
            for (int j = 0; j < N; j++) sum += P[i, j];
            for (int j = 0; j < N; j++) P[i, j] /= sum;
        }
    }
}
public static class MarkovStats
{
    /// <summary>幂法求平稳分布 π（P 行随机）。</summary>
    public static double[] Stationary(double[,] P, int iters = 500, double tol = 1e-12)
    {
        int N = P.GetLength(0);
        var pi = new double[N];
        for (int i = 0; i < N; i++) pi[i] = 1.0 / N;

        var next = new double[N];
        for (int it = 0; it < iters; it++)
        {
            for (int j = 0; j < N; j++) next[j] = 0;
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++)
                    next[j] += pi[i] * P[i, j];

            double diff = 0;
            for (int j = 0; j < N; j++) diff += Math.Abs(next[j] - pi[j]);
            Array.Copy(next, pi, N);
            if (diff < tol) break;
        }
        double s = 0;
        for (int i = 0; i < N; i++) s += pi[i];
        if (s > 1e-30)
            for (int i = 0; i < N; i++) pi[i] /= s;
        return pi;
    }

    /// <summary>沿路径的累积 log 概率（用于训练）。</summary>
    public static double LogLikelihood(double[,] P, int[] path)
    {
        double lp = 0;
        for (int k = 0; k + 1 < path.Length; k++)
        {
            double p = P[path[k], path[k + 1]];
            lp += Math.Log(Math.Max(p, 1e-30));
        }
        return lp;
    }

    /// <summary>一步 forward：给定当前分布，走一步。</summary>
    public static double[] Forward(double[] dist, double[,] P)
    {
        int N = P.GetLength(0);
        var next = new double[N];
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                next[j] += dist[i] * P[i, j];
        return next;
    }
}
public partial class ModularMemory
{
    /// <summary>
    /// 由 X_storage 生成状态：每个增量对应一个 (z, τ)。
    /// z 由外部传入（记忆复数），τ 由 XToTau 给。
    /// </summary>
    public ModState[] BuildStates(Complex[] zs, Complex tRef)
    {
        int N = Math.Min(X_storage.Count, zs.Length);
        var states = new ModState[N];
        var X = new double[3];
        for (int i = 0; i < N; i++)
        {
            for (int k = 0; k < 3; k++) X[k] += X_storage[i][k];
            var M = ExpToDiscrete(X);
            Complex tau = ModMatrix.Apply(M, tRef);
            if (tau.Imaginary < 1e-9) tau = new Complex(tau.Real, 1e-9);

            states[i] = new ModState
            {
                Z = zs[i],
                Tau = tau,
                X = (double[])X.Clone(),
                TokenId = i
            };
        }
        return states;
    }

    /// <summary>加入 Hecke 算子 T_n 作为一族转移。</summary>
    public void AddHeckeOperator(int n)
    {
        foreach (var M in SL2ZEnum.Hecke(n))
            AddModMatrix(M);
    }
}
public static class ModularAttention
{
    /// <summary>
    /// 由记忆复数 + 模参数构造 attention 权重矩阵。
    /// 返回 (P, pi)：P 行随机转移矩阵，pi 平稳分布。
    /// </summary>
    public static (double[,] P, double[] pi) Build(
        Complex[] zs,
        Complex t30, Complex t45,
        double sigma = 1.0,
        int bound = 2,
        double selfLoop = 1e-3)
    {
        int N = zs.Length;
        if (N == 0) return (new double[0, 0], new double[0]);

        // 1. 状态：每个 z 配 t30 / t45 交替
        var states = new ModState[N];
        for (int i = 0; i < N; i++)
        {
            Complex tau = (i % 2 == 0) ? t30 : t45;
            states[i] = new ModState
            {
                Z = zs[i],
                Tau = tau,
                X = new double[3],
                TokenId = i
            };
        }

        // 2. 允许的 SL(2,Z) 元素
        var Ms = SL2ZEnum.Enumerate(bound);

        // 3. 转移矩阵
        var P = MarkovMatrix.Build(states, Ms, sigma);
        MarkovMatrix.AddSelfLoop(P, selfLoop);
        MarkovMatrix.NormalizeRows(P);

        // 4. 平稳分布
        var pi = MarkovStats.Stationary(P);

        return (P, pi);
    }

    /// <summary>
    /// 用 attention 做一次前向：
    ///   output_i = Σ_j P[i,j] · exp(i·θ_j) · z_j
    /// 其中 θ_j 来自格坐标角度。
    /// </summary>
    public static Complex[] Forward(
        Complex[] zs, double[,] P,
        Complex t30, Complex t45,
        double thetaPar)
    {
        int N = zs.Length;
        var output = new Complex[N];

        // 每个 token 的 b 相位
        var thetaB = new double[N];
        for (int j = 0; j < N; j++)
        {
            Complex tau = (j % 2 == 0) ? t30 : t45;
            var (a, b) = ExactConvert.GridCoords(zs[j], tau);
            thetaB[j] = 2 * Math.PI * b;
        }

        for (int i = 0; i < N; i++)
        {
            Complex acc = Complex.Zero;
            for (int j = 0; j < N; j++)
            {
                Complex rot = Complex.FromPolarCoordinates(
                    1.0, thetaB[j] + thetaPar);
                acc += P[i, j] * rot * zs[j];
            }
            output[i] = acc;
        }
        return output;
    }

    /// <summary>
    /// 训练用：沿路径的 log 似然。
    /// </summary>
    public static double LogLikelihood(double[,] P, int[] path)
        => MarkovStats.LogLikelihood(P, path);
}

