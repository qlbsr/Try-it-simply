using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using static LensVolumeSimple;
using Complex = System.Numerics.Complex;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

// ---- 主入口 ----

public class sjygx
{

    public static double SolveT(double c2, double c3, double k)
    {
        if (c3 <= 0) throw new ArgumentException("c3 must be positive");
        if (k < 0) k = -k;
        if (k > 1.0 - 1e-12) k = 1.0 - 1e-12;

        double u = Math.Min(1.0, Math.Max(0.0, c2 / c3));

        double Efull = Elliptic.E(k);               // 完全第二类 (Carlsonfk 组装, 不用商业库)
        double target = u * 4.0 * Efull;

        return SolveTFromE(target, k);
    }

    public static double SolveTFromE(double target, double k)
    {
        double TwoPi = 2.0 * Math.PI;
        double Efull = Elliptic.E(k);
        double periodE = 4.0 * Efull;

        target = target % periodE;
        if (target < 0) target += periodE;

        double lo = 0.0, hi = TwoPi;
        for (int iter = 0; iter < 80; iter++)
        {
            double mid = 0.5 * (lo + hi);
            double Emid = Elliptic.EInc(mid, k);        // 不完全第二类 (带准周期归约)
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
        double C_ell = 4.0 * a_ell * Elliptic.E(e_mod);

        return (float)C_ell;
    }

    
    
    public Vector3 th4(Vector2 uvs, float rp, float d2)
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

    public Complex nth4(Vector3 vs3, float d2, float rp)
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

    public static (Complex A, Complex B, Complex C, Complex D, Complex E)
 FitPolynomial(Complex[] f, Complex[] F)
    {
        int N = f.Length;

        // 1. 构造矩阵和向量
        var Xmat = Matrix<Complex>.Build.Dense(N, 5);
        var Yvec = Vector<Complex>.Build.Dense(N);

        for (int i = 0; i < N; i++)
        {
            Complex zBar = Complex.Conjugate(f[i]);
            Xmat[i, 0] = f[i];              // z
            Xmat[i, 1] = zBar;              // zbar
            Xmat[i, 2] = f[i] * f[i];       // z^2
            Xmat[i, 3] = zBar * zBar;       // zbar^2
            Xmat[i, 4] = f[i] * zBar;       // z*zbar = |z|^2   ← E 列（实数列）
            Yvec[i] = F[i];
        }

        // 2. SVD 分解
        var svd = Xmat.Svd();

        // 3. 用 SVD 求最小二乘解 beta = X⁺ · Y
        var beta = svd.Solve(Yvec);

        return (beta[0], beta[1], beta[2], beta[3], beta[4]);
    }

    public void Vss(Vector3 v3, Vector3 vss)
    {

        Vector3 v_flat = v3.normalized;
        Vector3 v_2 = vss;
        // 求 R_ray 及其逆
        Quaternion R_ray = Quaternion.FromToRotation(Vector3.forward, v_flat);
        Quaternion R_ray_inv = Quaternion.Inverse(R_ray);   // 等价于 FromToRotation(v_flat, Vector3.forward
        // 反解 v_bent
        Vector3 v_bent = (R_ray_inv * v_2).normalized;
        Quaternion R_space = Quaternion.FromToRotation(v_flat, v_bent);
        // 乘积：R_ray × R_space（空间先，折线后）
        Quaternion R_total = R_ray * R_space;
        Vector3 axis = Vector3.Cross(v_flat, v_bent).normalized;
        // 旋转角
        float deltaAngle = Vector3.Angle(v_flat, v_bent);
        // 旋转矩阵
        Quaternion R = Quaternion.AngleAxis(deltaAngle, axis);
        Vector3 ex = new Vector3(1, 0, 0);
        Vector3 ey = new Vector3(0, 1, 0);
        Vector3 ez = new Vector3(0, 0, 1);
        Vector3 ex_bent = R * ex;
        Vector3 ez_bent = R * ez;
        Vector3 ey_bent = R * ey;
        
        float ax = Mathf.Abs(v_flat.x);
        float ay = Mathf.Abs(v_flat.y);
        float az = Mathf.Abs(v_flat.z);
        float zLength = Mathf.Max(ax, Mathf.Max(ay, az));
        float z2 = 1 - zLength;
        Vector3 v_final;
        if (zLength == ax) { v_final = R_space * ex_bent * zLength; } 
        else {   if (zLength == ay)
            {
                v_final = R_space * ey_bent * zLength;
            }
            else
            {
                v_final = R_space * ez_bent * zLength;
            }
        }
        Vector3 V_3 = Vector3.Cross(v_final, v_2).normalized;

        Vector3 V_A = Vector3.zero + V_3 * z2;
        Vector3 V_D = Vector3.zero - V_3 * z2;
        Vector3 V = v_final;
        Vector3 d = v_final.normalized;
        Vector3 n = V_3.normalized;
        float a = zLength * 0.5f; // 沿光轴方向的延伸
        float b = z2;             // 沿法线方向的弯曲
        Vector3 v_c = v_final - V_A - v_final.normalized * z2;
        Vector3 v_c1 = v_final + V_A;
        Vector3 V_q1 = v_final + v_2 - V_A - (v_final / zLength) * z2;
        Vector3 V_q2 = v_final + v_2 + V_A;
        Vector3 inter1, inter2;
        FindIntersections(v_final, V_A, V_3, v_c, v_c1,out inter1,out inter2);
        Vector3 vz2 = GetVertexFromFourPoints(inter1, inter2, V_q1, V_q2);
     

        
    }
    static double EnergyAnti(Arc a, double v)
    {
        double k2 = a.k * a.k;
        double t = 1.0 + k2 * v * v;
        return k2 * v * (3.0 + 2.0 * k2 * v * v) / (3.0 * t * Math.Sqrt(t));
    }
    public static double BendEnergy(Arc a, double v0, double v1)
    {
        return EnergyAnti(a, v1) - EnergyAnti(a, v0);
    }

    public static bool BuildSecondLayer(Vector3 anchor, Vector3 q1, Vector3 q2,
                                    out double L2, out double Z2,
                                    out double vA, out double vB)
    {
        L2 = Z2 = vA = vB = 0.0;

        double na = anchor.magnitude;
        if (na < 1e-12) return false;

        Vector3 e1 = anchor / (float)na;          // 轴向

        Vector3 d = q2 - q1;
        float dproj = Vector3.Dot(d, e1);
        Vector3 perp = d - dproj * e1;            // 弦的横向分量
        float np = perp.magnitude;
        if (np < 1e-12f) return false;

        Vector3 e2 = perp / np;                   // 横向

        L2 = na;                                  // 拱高
        Z2 = np * 0.5;                            // 半弦长
        vA = Vector3.Dot(q1, e2);                 // 端点 A 横向坐标
        vB = Vector3.Dot(q2, e2);                 // 端点 B 横向坐标
        return true;
    }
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

    public static bool FindIntersections(
    Vector3 v_final, Vector3 V_A, Vector3 V_3, Vector3 v_c, Vector3 v_c1,out Vector3 inter1,out Vector3 inter2)
    {
        inter1 = inter2 = Vector3.zero;

        float zLength = v_final.magnitude;
        float z2 = V_A.magnitude;

        // 0) 硬性退化保护
        if (zLength < 1e-6f || z2 < 1e-6f) return false;
        if (V_3.sqrMagnitude < 1e-12f) return false;

        Vector3 e1 = v_final.normalized;
        Vector3 e2 = V_3.normalized;

        float u0 = Vector3.Dot(v_c, e1);
        float v0 = Vector3.Dot(v_c, e2);
        float u1 = Vector3.Dot(v_c1, e1);
        float v1 = Vector3.Dot(v_c1, e2);

        float du = u1 - u0;
        float dv = v1 - v0;

        float k = zLength / (z2 * z2);
        float A = k * dv * dv;
        float B = k * 2f * v0 * dv + du;
        float C = k * v0 * v0 + u0 - zLength;

        // 容差：交点是相切级别，必须放
        const float DISC_EPS = 1e-9f;
        const float S_EPS = 1e-6f;
        const float A_EPS = 1e-12f;

        float s1, s2;
        bool hasTwo = false;

        if (Mathf.Abs(A) < A_EPS)
        {
            // 1) 退化为线性方程 B·s + C = 0
            if (Mathf.Abs(B) < A_EPS) return false;
            float s = -C / B;
            if (s < -S_EPS || s > 1f + S_EPS) return false;
            s = Mathf.Clamp01(s);
            inter1 = v_c + s * (v_c1 - v_c);
            inter2 = inter1;          // 单根，调用方需知
            return true;              // 或返回 bool + 根数枚举
        }
        else
        {
            float disc = B * B - 4f * A * C;
            if (disc < -DISC_EPS) return false;   // 真无解
            float sqrtD = Mathf.Sqrt(Mathf.Max(0f, disc));
            s1 = (-B - sqrtD) / (2f * A);
            s2 = (-B + sqrtD) / (2f * A);
        }

        // 2) 放宽 s 区间，并裁剪回 [0,1]
        List<float> sVals = new List<float>(2);
        if (s1 >= -S_EPS && s1 <= 1f + S_EPS) sVals.Add(Mathf.Clamp01(s1));
        if (s2 >= -S_EPS && s2 <= 1f + S_EPS) sVals.Add(Mathf.Clamp01(s2));
        sVals.Sort();

        if (sVals.Count < 2) return false;   // 3) 明确失败，不再静默降级

        inter1 = v_c + sVals[0] * (v_c1 - v_c);
        inter2 = v_c + sVals[1] * (v_c1 - v_c);
        return true;
    }



    public static double SecondLayerEnergy(Vector3 anchor, Vector3 q1, Vector3 q2)
    {
        double L2, Z2, vA, vB;
        if (!BuildSecondLayer(anchor, q1, q2, out L2, out Z2, out vA, out vB))
            return double.PositiveInfinity;
        if (L2 <= 1e-12 || Z2 <= 1e-12)
            return double.PositiveInfinity;

        Arc a = new Arc();
        a.L = L2;
        a.Z = Z2;
        a.k = 2.0 * L2 / (Z2 * Z2);
        a.vA = vA;
        a.vB = vB;
        a.ok = true;

        return BendEnergy(a, vA, vB);
    }

    static double EnergyAtUnit(Vector3 u, float scale, Vector3 q1, Vector3 q2)
    {
        return SecondLayerEnergy(u.normalized * scale, q1, q2);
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






    public static Vector3 GetVertexFromFourPoints(Vector3 p1, Vector3 p2, Vector3 p3, Vector3 p4)
    {
        // 1. 建立平面局部坐标系
        Vector3 origin = p1;
        Vector3 xAxis = (p2 - p1).normalized;
        if (xAxis.sqrMagnitude < 1e-8f)
        {
            Debug.LogError("p1 和 p2 重合，无法建立坐标系");
            return Vector3.zero;
        }

        // 平面法线（取 p1,p2,p3）
        Vector3 normal = Vector3.Cross(p2 - p1, p3 - p1).normalized;
        if (normal.sqrMagnitude < 1e-8f)
        {
            Debug.LogError("三个点共线，无法确定平面");
            return Vector3.zero;
        }
        Vector3 yAxis = Vector3.Cross(normal, xAxis).normalized;
        float X2 = Vector3.Dot(p2 - origin, xAxis);
        float Y2 = Vector3.Dot(p2 - origin, yAxis);
        float X3 = Vector3.Dot(p3 - origin, xAxis);
        float Y3 = Vector3.Dot(p3 - origin, yAxis);
        float X4 = Vector3.Dot(p4 - origin, xAxis);
        float Y4 = Vector3.Dot(p4 - origin, yAxis);

        // 3. 用三个点 (p2, p3, p4) 求解 y = a x^2 + b x + c
        // 构造线性方程组：
        // [x2^2, x2, 1] [a]   [y2]
        // [x3^2, x3, 1] [b] = [y3]
        // [x4^2, x4, 1] [c]   [y4]
        float x2 = X2, y2 = Y2;
        float x3 = X3, y3 = Y3;
        float x4 = X4, y4 = Y4;

        float det = x2 * x2 * (x3 - x4) + x3 * x3 * (x4 - x2) + x4 * x4 * (x2 - x3);
        if (Mathf.Abs(det) < 1e-10f)
        {
            Debug.LogError("三个点的 x 坐标线性相关，无法求解");
            return Vector3.zero;
        }

        float a = (y2 * (x3 - x4) + y3 * (x4 - x2) + y4 * (x2 - x3)) / det;
        float b = (x2 * x2 * (y3 - y4) + x3 * x3 * (y4 - y2) + x4 * x4 * (y2 - y3)) / det;
        float c = (x2 * x2 * (x3 * y4 - x4 * y3) + x3 * x3 * (x4 * y2 - x2 * y4) + x4 * x4 * (x2 * y3 - x3 * y2)) / det;

        // （可选）验证 p1 是否满足该方程，若偏差微小则忽略

        // 4. 计算顶点局部坐标
        if (Mathf.Abs(a) < 1e-8f)
        {
            Debug.LogWarning("a 接近零，不是抛物线，可能是直线");
            return Vector3.zero;
        }
        float xv = -b / (2f * a);
        float yv = c - b * b / (4f * a);

        // 5. 转回世界坐标
        Vector3 vertex = origin + xv * xAxis + yv * yAxis;
        return vertex;
    }
   

    public static Complex[] StiffnessProjectionFromH(Vector2[] uvs, Hess H, float[] Vn)
    {
        int N = uvs.Length;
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
    public static LeafLens Compute(List<Vector3> pointsA, List<Vector3> pointsB)
    {
        if (pointsA == null || pointsB == null) return new LeafLens { d = new float[0], g = new float[0], I = new float[0], V = new float[0], Count = 0 };
        int N = Mathf.Min(pointsA.Count, pointsB.Count);
        var L = new LeafLens
        {
            d = new float[N],
            g = new float[N],
            I = new float[N],
            V = new float[N],
            Count = N
        };
        if (N < 2) return L;

        var J = new Vector3[N];
        for (int i = 0; i < N; i++)
        {
            J[i] = pointsB[i] - pointsA[i];
            L.d[i] = J[i].magnitude;
        }

        var ds = new float[N];
        for (int i = 1; i < N; i++)
            ds[i] = 0.5f * (Vector3.Distance(pointsA[i], pointsA[i - 1])
                          + Vector3.Distance(pointsB[i], pointsB[i - 1]));
        ds[0] = ds[1];

        const float eps = 1e-6f;
        for (int i = 0; i < N; i++)
        {
            Vector3 gJ;
            if (i == 0) gJ = (J[1] - J[0]) / Mathf.Max(ds[1], eps);
            else if (i == N - 1) gJ = (J[N - 1] - J[N - 2]) / Mathf.Max(ds[N - 1], eps);
            else
            {
                float step = Mathf.Max(0.5f * (ds[i] + ds[i + 1]), eps);
                gJ = (J[i + 1] - J[i - 1]) / (2f * step);
            }
            L.g[i] = gJ.magnitude + eps;

            float I = L.d[i] / L.g[i];
            L.I[i] = I;
            L.V[i] = I * I * I * I * (float)Phi(L.g[i]);
        }
        return L;
    }
    public float[] AverageProbabilitySequence(Dictionary<Vector3, float[]> Q)
    {
        int len = Q.First().Value.Length;
        float[] sum = new float[len];

        foreach (var kv in Q)
        {
            float[] arr = kv.Value;
            for (int i = 0; i < len; i++)
            {
                sum[i] += arr[i];
            }
        }

        // 求平均
        float count = Q.Count;
        for (int i = 0; i < len; i++)
        {
            sum[i] /= count;
        }

        return sum;
    }
    Dictionary<Vector3, float[]> p;
    public void rdf(Vector2[] uvs, Vector3[] uvss, Vector3 vss, Quaternion R_total, List<Vector3> points1, List<Vector3> points2)
    {


       













        float[] externalPotential = new float[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        { 
            externalPotential[i] = Vector3.Dot(uvss[i], vss);

        }
        Complex[] uvComplex = uvs.Select(uv => new Complex(uv.x, uv.y)).ToArray();
        Complex[] gradStandard = NumericalGradient(uvs, externalPotential, 12);

        // 第 3 步：转换为复梯度 ∂/∂z = 0.5 * (dw/du - i * dw/dv)
        Complex[] AB_vals = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            float dw_du = (float)gradStandard[i].Real;
            float dw_dv = (float)gradStandard[i].Imaginary;
            // 这就是您要的 "色散外力势梯度"！
            AB_vals[i] = 0.5f * new Complex(dw_du, -dw_dv);

        }
        float[] avg = new float[uvs.Length];
        for (int k = 0; k < uvs.Length; k++)
        {
            float sum = 0f;
            int count1 = 0;
            foreach (var dir in uvss)
            {
                if (p.ContainsKey(dir))
                {
                    //sum += Quaternion.Angle(p[dir][k], R_total);
                    count1++;
                }
            }
            avg[k] = sum / count1;
        }
        Complex[] gradSt = NumericalGradient(uvs, avg, 12);

        // 3. 转换为复梯度 ∂/∂z = 0.5 * (∂/∂u - i ∂/∂v)
        Complex[] quatGrad = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            float dw_du = (float)gradSt[i].Real;
            float dw_dv = (float)gradSt[i].Imaginary;
            quatGrad[i] = 0.5f * new Complex(dw_du, -dw_dv);

        }



    }
            private static Complex[] NumericalGradient(Vector2[] uv, float[] values, int K)
    {
        int N = uv.Length;
        Complex[] grad = new Complex[N];
        if (N < 3) return grad;

        for (int i = 0; i < N; i++)
        {
            // 1. 计算距离并排序
            var dists = new (int index, float dist)[N];
            for (int j = 0; j < N; j++)
            {
                float dx = uv[j].x - uv[i].x;
                float dy = uv[j].y - uv[i].y;
                dists[j] = (j, Mathf.Sqrt(dx * dx + dy * dy));
            }

            var neighbors = dists
                .OrderBy(d => d.dist)
                .Where(d => d.dist > 1e-8)
                .Take(Math.Min(K, N))
                .ToArray();

            int M = neighbors.Length;
            if (M < 3) { grad[i] = Complex.Zero; continue; }

            // 2. 构造矩阵 A 和向量 b
            var A = Matrix<double>.Build.Dense(M, 3);
            var b = Vector<double>.Build.Dense(M);
            for (int k = 0; k < M; k++)
            {
                int idx = neighbors[k].index;
                A[k, 0] = uv[idx].x;
                A[k, 1] = uv[idx].y;
                A[k, 2] = 1.0;
                b[k] = values[idx];
            }

            // 3. 用 SVD 求解最小二乘
            var svd = A.Svd();

            // 4. 手动用 SVD 求解 beta = V · S⁺ · U^T · b
            var U = svd.U;    // M × M
            var S = svd.S;          // min(M, 3) 个奇异值
            var V = svd.VT;    // 3 × 3

            int m = A.RowCount;    // = M
            int n = A.ColumnCount; // = 3
            int kk = S.Count;      // MathNet 的 Vector<T> 用 Count

            // UTy = U^T · b
            var UTy = Vector<double>.Build.Dense(kk);
            for (int r = 0; r < kk; r++)
            {
                double sum = 0;
                for (int c = 0; c < m; c++)
                    sum += U[c, r] * b[c];
                UTy[r] = sum;
            }

            // beta = V · S⁺ · UTy
            var beta = Vector<double>.Build.Dense(n);
            for (int r = 0; r < n; r++)
            {
                double sum = 0;
                for (int c = 0; c < kk; c++)
                {
                    double sInv = (S[c] > 1e-12) ? 1.0 / S[c] : 0.0;
                    sum += V[c, r] * (sInv * UTy[c]);  
                }
                beta[r] = sum;
            }

            grad[i] = new Complex(beta[0], beta[1]);
        }

        return grad;
    }







}



























   