using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector3 = UnityEngine.Vector3;
using Complex = System.Numerics.Complex;
using MathNet.Numerics.LinearAlgebra;

public class n2sjy2 : MonoBehaviour
{
    public Complex[] r45;
    public Complex[] r30;
    public Complex[] r16;
    public Complex[] r74;
    public float rp;
    public float a;
    public Vector3 f1z;
    public Vector3 f2z;
    public List<Vector3> points;//角平方线就是两个向量相加
    public float angleDegodr;
    public float angleDegnew;

    public static double AngleDistanceSquared(
    double thetaPar, double theta30, double theta45,
    Complex t30, Complex t45)
    {
        // 转回 [0,1) 归一化坐标
        double aPar = thetaPar / (2 * Math.PI);
        double b30 = theta30 / (2 * Math.PI);
        double b45 = theta45 / (2 * Math.PI);

        // 把共享相位分给两个分量
        // a1 = aPar, a2 = aPar（假设对称）
        double a1 = aPar;
        double a2 = aPar;

        // z1 = a1 + b30·t30
        Complex z1 = new Complex(
            a1 + b30 * t30.Real,
            b30 * t30.Imaginary);

        // z2 = a2 + b45·t45
        Complex z2 = new Complex(
            a2 + b45 * t45.Real,
            b45 * t45.Imaginary);

        return z1.Magnitude * z1.Magnitude
             + z2.Magnitude * z2.Magnitude;
    }





    /// <summary>
    /// 从当前 t1,t2 出发，使用 Nelder-Mead 直接最小化 |Δ|。
    /// 输入已预处理的数据，避免重复计算 rp, cone, a, r30, r45, v, d0。
    /// </summary>

    public static float ComputeRp(List<Vector3> points)
    {
        if (points.Count == 0) return 0f;

        float sum = 0f;
        foreach (var p in points)
        {
            sum += p.magnitude; // sqrt(x² + y² + z²)
        }
        float rp = sum / points.Count;


        return rp;
    }



    public static Complex InverseTh4(Vector3 vs3, float d2, float rp)
    {
        d2 = d2 * Mathf.Deg2Rad;
        // 1. 计算 rs, zs, phis
        float rs = Mathf.Sqrt(vs3.x * vs3.x + vs3.y * vs3.y);
        float zs = vs3.z;
        float phis = Mathf.Atan2(vs3.y, vs3.x);
        if (phis < 0) phis += 2 * Mathf.PI;

        // 2. 计算 r 和 thetas
        float r = Mathf.Sqrt(rs * rs + zs * zs);
        float sin_d2 = Mathf.Sin(d2);
        float cos_d2 = Mathf.Cos(d2);
        // 验证：rs = r * sin_d2, zs = r * cos_d2，若不一致则可能有误差
        // 但假设数据一致，直接由 phis 求 thetas
        float thetas = phis / sin_d2;
        // 将 thetas 归一化到 [0, 2π)
        while (thetas < 0) thetas += 2 * Mathf.PI;
        while (thetas >= 2 * Mathf.PI) thetas -= 2 * Mathf.PI;

        // 3. 计算 Rs
        float Rs = Mathf.Pow(r / rp, 1.0f / sin_d2);

        // 4. 构造 uvs
        float u = Rs * Mathf.Cos(thetas);
        float v = Rs * Mathf.Sin(thetas);

        return new Complex(u, v);
    }
    public static List<(Complex x, Complex y)> yzqx(List<Vector3> points, out Complex[] r45, out Complex[] r30, out Complex[] r74, float rp)
    {
        if (points == null || points.Count == 0)
        {
            r45 = null;
            r30 = null;
            r74 = null;
            return new List<(Complex x, Complex y)>();
        }

        int count = points.Count;
        r45 = new Complex[count];
        r30 = new Complex[count];
        r74 = new Complex[count];
        // 第一步：计算原始值
        for (int i = 0; i < count; i++)
        {
            r45[i] = InverseTh4(points[i], 45, rp);
            r30[i] = InverseTh4(points[i], 30, rp);
            r74[i] = InverseTh4(points[i], 74, rp);
        }

        //Debug.Log($"[{string.Join(", ", r45.Select(v => v.ToString("F6")))}]");
        //Debug.Log($"[{string.Join(", ", r30.Select(v => v.ToString("F6")))}]");
        // 第二步：构造原始列表（包含所有组合）
        var rawList = new List<(Complex x, Complex y)>();

        for (int i = 0; i < count; i++)
        {
            rawList.Add((r30[i], r45[i]));
        }
        // 第三步：过滤无效值（NaN 或 Infinity）
        var validList = rawList
            .Where(t => !(double.IsNaN(t.x.Real) || double.IsInfinity(t.x.Real) ||
                          double.IsNaN(t.x.Imaginary) || double.IsInfinity(t.x.Imaginary) ||
                          double.IsNaN(t.y.Real) || double.IsInfinity(t.y.Real) ||
                          double.IsNaN(t.y.Imaginary) || double.IsInfinity(t.y.Imaginary)))
            .ToList();

        if (validList.Count == 0)
            return validList; // 全部无效，返回空列表

        // 第四步：过滤“极大值”（这里使用模长阈值）
        // 计算所有模长的绝对值，取 99.9% 分位数作为阈值，或直接定义固定阈值（例如 1e10）
        double threshold = 1e10; // 可根据数据调整
        var filteredList = validList
            .Where(t => t.x.Magnitude < threshold && t.y.Magnitude < threshold)
            .ToList();

        if (filteredList.Count == 0)
            return filteredList;

        double maxMagnitude = filteredList
       .SelectMany(t => new[] { t.x.Magnitude, t.y.Magnitude })
       .Max();

        if (maxMagnitude > 0)
        {
            var normalizedList = filteredList
                .Select(t => (x: t.x / maxMagnitude, y: t.y / maxMagnitude))
                .ToList();
            return normalizedList;
        }
        else
        {
            // 若最大模长为 0（全零），则无需归一化，直接返回
            return filteredList;
        }

    }
    public static (Vector3 F1, Vector3 F2) FitFociByProbability(
    List<Vector3> points, float[] trueProb,
    Vector3 initF1, Vector3 initF2, float a,
    int maxIter = 300, float learningRate = 0.0001f, float lambdaSep = 1.0f)
    {
        Vector3 F1 = initF1;
        Vector3 F2 = initF2;
        float eps = 1e-3f; // 更大的安全距离

        for (int iter = 0; iter < maxIter; iter++)
        {
            Vector3 gradF1 = Vector3.zero;
            Vector3 gradF2 = Vector3.zero;
            float loss = 0f;

            for (int i = 0; i < points.Count; i++)
            {
                Vector3 p = points[i];
                float d1 = Vector3.Distance(p, F1);
                float d2 = Vector3.Distance(p, F2);
                float safeD1 = Mathf.Max(d1, eps);
                float safeD2 = Mathf.Max(d2, eps);

                float delta = d1 + d2 - 2f * a;
                float fitProb = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));
                float diff = fitProb - trueProb[i];
                loss += diff * diff;

                float sign = delta >= 0 ? 1f : -1f;
                float coef = diff * fitProb * sign / (2f * a);

                Vector3 grad1 = coef * (p - F1) / safeD1;
                Vector3 grad2 = coef * (p - F2) / safeD2;

                // 单点梯度裁剪
                gradF1 += Vector3.ClampMagnitude(grad1, 1.0f);
                gradF2 += Vector3.ClampMagnitude(grad2, 1.0f);
            }

            // 焦点分离正则
            Vector3 sep = F1 - F2;
            float sepLoss = lambdaSep * sep.sqrMagnitude;
            loss += sepLoss;
            gradF1 += 2f * lambdaSep * sep;
            gradF2 -= 2f * lambdaSep * sep;

            // 整体梯度裁剪
            gradF1 = Vector3.ClampMagnitude(gradF1, 5f);
            gradF2 = Vector3.ClampMagnitude(gradF2, 5f);

            F1 -= learningRate * gradF1;
            F2 -= learningRate * gradF2;

            // 检查数值
            if (!IsFinite(F1) || !IsFinite(F2))
            {
                Debug.LogWarning("数值发散，停止迭代");
                break;
            }

            if (loss < 1e-12f) break;
        }

        return (F1, F2);
    }

    static bool IsFinite(Vector3 v)
    {
        return !float.IsNaN(v.x) && !float.IsNaN(v.y) && !float.IsNaN(v.z) &&
               !float.IsInfinity(v.x) && !float.IsInfinity(v.y) && !float.IsInfinity(v.z);
    }
    public static float[] BatchProbability(Vector3 F1, Vector3 F2, List<Vector3> points, float a)
    {
        float[] fff = new float[points.Count];
        for (int i = 0; i < points.Count; i++)
        {
            Vector3 p = points[i];
            float d1 = Vector3.Distance(p, F1);
            float d2 = Vector3.Distance(p, F2);
            float delta = d1 + d2 - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2 * a));
        }
        return fff;

    }


    public static class NelderMead
    {
        public delegate double Objective(double[] x);

        /// <summary>最小化 f(x), 返回 (最优x, 最优值, 求值次数)。stopF: 达到该目标值即提前停止。</summary>
        public static (double[] bestX, double bestF, int evals) Minimize(
            Objective f, double[] x0, double[] lb, double[] ub,
            int maxEvals = 2000, double stopF = double.NegativeInfinity, double tol = 1e-6)
        {
            int n = x0.Length;
            var X = new double[n + 1][];
            var fx = new double[n + 1];

            // 初始单纯形
            for (int i = 0; i <= n; i++)
            {
                var xi = (double[])x0.Clone();
                if (i > 0)
                {
                    double step = (xi[i - 1] == 0) ? 0.05 : 0.05 * Math.Abs(xi[i - 1]);
                    xi[i - 1] += step;
                }
                for (int k = 0; k < n; k++) xi[k] = Clamp(xi[k], lb[k], ub[k]);
                X[i] = xi;
            }
            int evals = 0;
            for (int i = 0; i <= n; i++) { fx[i] = f(X[i]); evals++; }
            double[] bestX = (double[])X[0].Clone();
            double bestF = fx[0];

            while (evals < maxEvals)
            {
                // 按 fx 升序排序 (X 同步)
                for (int i = 0; i <= n; i++)
                    for (int j = i + 1; j <= n; j++)
                        if (fx[j] < fx[i])
                        {
                            var tf = fx[i]; fx[i] = fx[j]; fx[j] = tf;
                            var tx = X[i]; X[i] = X[j]; X[j] = tx;
                        }

                if (fx[0] < bestF) { bestF = fx[0]; bestX = (double[])X[0].Clone(); }
                if (bestF <= stopF) break;

                // 收敛: 单纯形收缩
                double spread = 0;
                for (int k = 0; k < n; k++)
                {
                    double m = 0;
                    for (int i = 0; i < n; i++) m += X[i][k];
                    m /= n;
                    spread += (X[n][k] - m) * (X[n][k] - m);
                }
                if (spread < tol) break;

                // 质心 (去掉最差点 X[n])
                var centroid = new double[n];
                for (int k = 0; k < n; k++)
                {
                    double m = 0;
                    for (int i = 0; i < n; i++) m += X[i][k];
                    centroid[k] = m / n;
                }

                // 反射
                var xr = new double[n];
                for (int k = 0; k < n; k++)
                    xr[k] = Clamp(centroid[k] + 1.0 * (centroid[k] - X[n][k]), lb[k], ub[k]);
                double fr = f(xr);
                evals++;

                if (fr < fx[0])
                {
                    // 扩张
                    var xe = new double[n];
                    for (int k = 0; k < n; k++)
                        xe[k] = Clamp(centroid[k] + 2.0 * (xr[k] - centroid[k]), lb[k], ub[k]);
                    double fe = f(xe);
                    evals++;
                    if (fe < fr) { X[n] = xe; fx[n] = fe; }
                    else { X[n] = xr; fx[n] = fr; }
                }
                else if (fr < fx[n - 1])
                {
                    X[n] = xr;
                    fx[n] = fr;
                }
                else
                {
                    // 收缩
                    var xc = new double[n];
                    for (int k = 0; k < n; k++)
                        xc[k] = Clamp(centroid[k] + 0.5 * (X[n][k] - centroid[k]), lb[k], ub[k]);
                    double fc = f(xc);
                    evals++;
                    if (fc < fx[n]) { X[n] = xc; fx[n] = fc; }
                    else
                    {
                        // 整体收缩到最优点
                        for (int i = 1; i <= n; i++)
                            for (int k = 0; k < n; k++)
                                X[i][k] = Clamp(X[0][k] + 0.5 * (X[i][k] - X[0][k]), lb[k], ub[k]);
                        for (int i = 1; i <= n; i++) { fx[i] = f(X[i]); evals++; }
                    }
                }
            }
            return (bestX, bestF, evals);
        }

        private static double Clamp(double v, double lo, double hi)
        {
            return v < lo ? lo : (v > hi ? hi : v);
        }
    }
    public static class AbelianAngles
    {
        // =========================================================
        // 1. 在格 Λ(τ) = {m + n·τ} 中找离 z 最近的格点
        // =========================================================
        static Complex NearestLatticePoint(
            Complex z, Complex tau,
            int M = 30, int N = 30)
        {
            Complex best = Complex.Zero;
            double bestDist = double.MaxValue;

            for (int m = -M; m <= M; m++)
            {
                for (int n = -N; n <= N; n++)
                {
                    Complex lambda = new Complex(m, 0)
                                   + new Complex(n, 0) * tau;
                    double d = (z - lambda).Magnitude;
                    if (d < bestDist)
                    {
                        bestDist = d;
                        best = lambda;
                    }
                }
            }
            return best;
        }

        // =========================================================
        // 2. 把 z 分解为 z = λ + w，λ ∈ Λ(τ)，w = a + b·τ
        //    返回 (a, b)，均归一化到 [0, 1)
        // =========================================================
        public static (double a, double b) DecomposeOnLattice(
            Complex z, Complex tau,
            int M = 30, int N = 30)
        {
            Complex lambda = NearestLatticePoint(z, tau, M, N);
            Complex w = z - lambda;

            // w = a + b·τ
            // 虚部: Im(w) = b·Im(τ)  → b = Im(w) / Im(τ)
            // 实部: Re(w) = a + b·Re(τ) → a = Re(w) - b·Re(τ)
            double b = w.Imaginary / tau.Imaginary;
            double a = w.Real - b * tau.Real;

            // 归一化到 [0, 1)
            a = a - Math.Floor(a);
            b = b - Math.Floor(b);

            return (a, b);
        }

        // =========================================================
        // 3. 从 (z30, z45) 和 (t30, t45) 提取三个角
        // =========================================================
        /// <summary>
        /// θ∥  : 共享实轴方向的相位（a1、a2 的圆平均）
        /// θ30 : E_{t30} 独有方向的相位（b1）
        /// θ45 : E_{t45} 独有方向的相位（b2）
        /// 三个角均在 [0, 2π)
        /// </summary>
        public static (double thetaPar, double theta30, double theta45) Extract(
            Complex z30, Complex z45,
            Complex t30, Complex t45,
            int M = 30, int N = 30)
        {
            var (a1, b1) = DecomposeOnLattice(z30, t30, M, N);
            var (a2, b2) = DecomposeOnLattice(z45, t45, M, N);

            // 共享相位：用 sin/cos 做圆平均（正确处理 0/2π 环绕）
            double phi1 = 2 * Math.PI * a1;
            double phi2 = 2 * Math.PI * a2;
            double cosSum = Math.Cos(phi1) + Math.Cos(phi2);
            double sinSum = Math.Sin(phi1) + Math.Sin(phi2);
            double thetaPar = Math.Atan2(sinSum, cosSum);
            if (thetaPar < 0) thetaPar += 2 * Math.PI;

            return (
                thetaPar,
                2 * Math.PI * b1,
                2 * Math.PI * b2
            );
        }

        // =========================================================
        // 4. 批量计算：整组数据 → 三个角数组
        // =========================================================
        public static (double[] thetaPar, double[] theta30, double[] theta45)
            ExtractAll(
                Complex[] r30, Complex[] r45,
                Complex t30, Complex t45,
                int M = 30, int N = 30)
        {
            int n = r30.Length;
            var tp = new double[n];
            var t30a = new double[n];
            var t45a = new double[n];

            for (int i = 0; i < n; i++)
            {
                var (a, b, c) = Extract(r30[i], r45[i], t30, t45, M, N);
                tp[i] = a;
                t30a[i] = b;
                t45a[i] = c;
            }
            return (tp, t30a, t45a);
        }
    }
}