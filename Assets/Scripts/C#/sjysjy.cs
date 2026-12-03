using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using static fx;
using static Sjypw;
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

  



    

   

    /// <summary>切平面 (t1,t2) 上的黎曼梯度：中心差分，4 次求值（已在切平面内）</summary>
    
    /// <summary>
    /// 黎曼细搜：从 from 出发，用切平面梯度定方向、测地线线搜定步长，
    /// 逐步移动并记录整条轨迹（path / energies / steps）。
    /// 起点是给定的 from（上一圈锚点；首圈给 v3），不重新撒点。
    /// </summary>
   




   
   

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
    Vector3[] F1F2V3;
    Quaternion[] Quaternions;
    public void rdf(Vector2[] uvs, Vector3[] uvss, Vector3 vss, Quaternion R_total, List<Vector3> points1, List<Vector3> points2)
    {


       













        float[] externalPotential = new float[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        { 
            externalPotential[i] = Vector3.Dot(F1F2V3[i], vss);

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
               
                    sum += Quaternion.Angle(Quaternions[k], R_total) * Mathf.Deg2Rad;
                    count1++;
                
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
        LocalLensVolumeExtractor.ComputeAllFeatures(points1, points2,
      out float[] I_arr, out float[] V_arr);
        Complex[] gradstv = NumericalGradient(uvs,V_arr , 12);
        Complex[] quatv = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            float dw_du = (float)gradSt[i].Real;
            float dw_dv = (float)gradSt[i].Imaginary;
            quatv[i] = 0.5f * new Complex(dw_du, -dw_dv);
        }

        Complex[] totalGrad = new Complex[uvs.Length];
        Complex[] f = new Complex[uvs.Length];



        int gradReplacedCount = 0;
        int uvReplacedCount = 0;

        for (int i = 0; i < uvs.Length; i++)
        {
            totalGrad[i] = (quatv[i] + AB_vals[i] + quatGrad[i]);
        }

        for (int i = 0; i < uvs.Length; i++)
        {
            f[i] = new Complex(uvs[i].x, uvs[i].y);
        }


        // 拟合 ABCD
        var (A, B, C, D,E) = FitPolynomial(f, totalGrad);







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
            var b = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(M);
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
            var UTy = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(kk);
            for (int r = 0; r < kk; r++)
            {
                double sum = 0;
                for (int c = 0; c < m; c++)
                    sum += U[c, r] * b[c];
                UTy[r] = sum;
            }

            // beta = V · S⁺ · UTy
            var beta = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(n);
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



























   