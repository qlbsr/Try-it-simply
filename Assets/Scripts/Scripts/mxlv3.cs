using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector3 = UnityEngine.Vector3;
public static class HeckeMarkov
{
    // ============================================================
    //  1. 构建转移矩阵：P_ij = softmax(⟨a_i, a_j⟩ / τ)
    // ============================================================
    public static double[,] BuildMatrix(
        Complex[][] a,
        double temperature = 1.0)
    {
        int N = a.Length;
        if (N == 0) return new double[0, 0];

        int K = a[0].Length - 1;   // K+1 维，a[0] 是常数项
        var P = new double[N, N];

        for (int i = 0; i < N; i++)
        {
            // 1.1 算所有 j 的相似度
            var sim = new double[N];
            double maxSim = double.NegativeInfinity;

            for (int j = 0; j < N; j++)
            {
                // 高维内积（跳过 n=0，因为 a[0]=1 是常数项，会加常数偏移）
                Complex inner = Complex.Zero;
                for (int n = 1; n <= K; n++)
                    inner += Complex.Conjugate(a[i][n]) * a[j][n];

                sim[j] = inner.Real / Math.Sqrt(K);   // 归一化，防止内积随 K 膨胀
                if (sim[j] > maxSim) maxSim = sim[j];
            }

            // 1.2 softmax（减 maxSim 防溢出）
            double sumExp = 0;
            for (int j = 0; j < N; j++)
            {
                P[i, j] = Math.Exp((sim[j] - maxSim) / temperature);
                sumExp += P[i, j];
            }
            for (int j = 0; j < N; j++)
                P[i, j] /= sumExp;
        }

        return P;
    }

    // ============================================================
    //  2. 幂法求平稳分布：π ← πP，迭代到收敛
    // ============================================================
    public static double[] Stationary(double[,] P, int maxIter = 200, double eps = 1e-10)
    {
        int N = P.GetLength(0);
        if (N == 0) return new double[0];

        // 初始分布：均匀
        var pi = new double[N];
        for (int i = 0; i < N; i++) pi[i] = 1.0 / N;

        var next = new double[N];

        for (int iter = 0; iter < maxIter; iter++)
        {
            // next = pi · P  (行向量乘矩阵)
            Array.Clear(next, 0, N);
            for (int i = 0; i < N; i++)
            {
                double pi_i = pi[i];
                if (pi_i < 1e-15) continue;
                for (int j = 0; j < N; j++)
                    next[j] += pi_i * P[i, j];
            }

            // 收敛判据：L1 差
            double diff = 0;
            for (int i = 0; i < N; i++)
                diff += Math.Abs(next[i] - pi[i]);

            // 交换
            for (int i = 0; i < N; i++) pi[i] = next[i];

            if (diff < eps) break;
        }

        // 归一化（防浮点误差）
        double sum = 0;
        for (int i = 0; i < N; i++) sum += pi[i];
        if (sum > 1e-12)
            for (int i = 0; i < N; i++) pi[i] /= sum;

        return pi;
    }

    // ============================================================
    //  3. 从 π 算步长：stepScale_i = 1 − α · π_i/max(π)
    // ============================================================
    public static double[] ComputeStepScales(double[] pi, double alpha = 0.5)
    {
        int N = pi.Length;
        if (N == 0) return new double[0];

        double maxPi = 0;
        for (int i = 0; i < N; i++)
            if (pi[i] > maxPi) maxPi = pi[i];

        if (maxPi < 1e-12)
        {
            // π 全零：返回全 1（无保护）
            var allOne = new double[N];
            for (int i = 0; i < N; i++) allOne[i] = 1.0;
            return allOne;
        }

        var stepScale = new double[N];
        for (int i = 0; i < N; i++)
        {
            double normalized = pi[i] / maxPi;   // ∈ [0, 1]
            stepScale[i] = 1.0 - alpha * normalized;   // ∈ [1−α, 1]
        }
        return stepScale;
    }

    // ============================================================
    //  4. 一步到位：BuildMatrix + Stationary + ComputeStepScales
    // ============================================================
    public static double[] ComputeFromCoeffs(
        Complex[][] a,
        double temperature = 1.0,
        double alpha = 0.5)
    {
        double[,] P = BuildMatrix(a, temperature);
        double[] pi = Stationary(P);
        return ComputeStepScales(pi, alpha);
    }

    // ============================================================
    //  5. 诊断：打印 π 的分布（看哪些是核心 token）
    // ============================================================
    public static void Diagnose(double[] pi, int topK = 10)
    {
        int N = pi.Length;
        var idx = new int[N];
        for (int i = 0; i < N; i++) idx[i] = i;
        Array.Sort((double[])pi.Clone(), idx);   // 按 π 排序

        double meanPi = 0;
        for (int i = 0; i < N; i++) meanPi += pi[i];
        meanPi /= N;

        Debug.Log($"[Markov] π 均值={meanPi:F6}  max={pi[idx[N - 1]]:F6}  min={pi[idx[0]]:F6}");
        Debug.Log($"[Markov] 前 {Mathf.Min(topK, N)} 个核心 token（π 最高）：");
        for (int k = 0; k < Mathf.Min(topK, N); k++)
        {
            int i = idx[N - 1 - k];
            Debug.Log($"[Markov]   排名 {k + 1}: token {i}  π={pi[i]:F6}  (×{pi[i] / meanPi:F2} 均值)");
        }
    }
}

public class v3w
{
    public Vector3 csv3;
    public Complex nth4zb;
   
    public static hdck hdhss(float[] floats, Vector3 f1, Vector3 f2, float threshold = 1e-6f)
    {
        var result = new hdck();
        if (floats == null || floats.Length == 0)
        {
            result.windows = new[] { Vector3.zero };
            result.signs = new[] { 0 };
            result.sign = 0;
            return result;
        }

        if (floats.Length < 3)
        {
            var padded = new float[3];
            Array.Copy(floats, padded, floats.Length);
            floats = padded;
        }

        int nWin = floats.Length - 2;
        var wins = new Vector3[nWin];
        for (int i = 0; i < nWin; i++)
            wins[i] = new Vector3(floats[i], floats[i + 1], floats[i + 2]);
        result.windows = wins;

        // ★ 按焦点距离算 sign（与 v3j.getsign 一致）
        var signs = new int[nWin];
        for (int i = 0; i < nWin; i++)
        {
            float d1 = Vector3.Distance(wins[i], f1);
            float d2 = Vector3.Distance(wins[i], f2);
            if (Mathf.Abs(d1 - d2) < threshold) signs[i] = 0;
            else signs[i] = (d1 < d2) ? 1 : -1;
        }
        result.signs = signs;
        result.sign = signs[nWin - 1];

        return result;
    }








}
// ============================================================
//  hdck：滑动窗口 + 每窗口 sign
// ============================================================
public struct hdck
{
    public Vector3[] windows;
    public int[] signs;      // 每窗口的 sign（按焦点距离）
    public int sign;         // 兼容：最后一个窗口的 sign
}

// ============================================================
//  hdhss：按焦点距离算 sign（与 v3j.getsign 逻辑一致）
// ============================================================

// ============================================================
//  mxl：补 FastLattice 最近格点 + signs 支持
// ============================================================
public class mxl
{
    public double x1, x2;
    public int LastIterCount { get; private set; }
    public double aPar;
    public double[] m1s, m2s;
    public int[] M1s, M2s, N1s, N2s;
    public double b1Par, b2Par;
    public double[] t30j, t45j;
    public double[] x1s, x2s;
    public int[] signs;   // 每点的锥归属

    public void Fit(List<Complex> r, double x1, double x2, int[] signs = null,
                    int maxIter = 100, double eps = 1e-12)
    {
        this.x1 = x1;
        this.x2 = x2;
        int n = r.Count;

        this.signs = signs ?? new int[n];   // 默认全 0

        m1s = new double[n]; m2s = new double[n];
        M1s = new int[n]; M2s = new int[n];
        N1s = new int[n]; N2s = new int[n];

        // 第 0 步
        var aInit = new List<double>(n);
        for (int i = 0; i < n; i++)
        {
            double x = r[i].Real;
            int M = (int)Math.Round(x);
            aInit.Add(x - M);
        }
        aPar = CircularMean(aInit);

        double prevAPar = double.NaN;

        // 迭代
        for (int iter = 0; iter < maxIter; iter++)
        {
            var aNew = new List<double>(n);

            for (int i = 0; i < n; i++)
            {
                double x = r[i].Real;
                double y = r[i].Imaginary;

                if (Math.Abs(y) < 1e-12)
                {
                    m1s[i] = 0; m2s[i] = 0;
                    M1s[i] = (int)Math.Round(x);
                    M2s[i] = M1s[i];
                    aNew.Add(x - M1s[i]);
                    continue;
                }

                // 更新 m1, m2
                double newM1 = (x - M1s[i] - aPar) * x1 / y;
                double newM2 = (x - M2s[i] - aPar) * x2 / y;
                m1s[i] = newM1;
                m2s[i] = newM2;

                // ★ 修正：用 FastLattice 算最近格点（原来是占位符 l1=l2=0）
                Complex tau1 = new Complex(m1s[i], x1);
                Complex tau2 = new Complex(m2s[i], x2);
                Complex l1 = FastLattice.NearestLatticePoint(r[i], tau1);
                Complex l2 = FastLattice.NearestLatticePoint(r[i], tau2);

                int N1 = (int)Math.Round(l1.Imaginary / x1);
                int N2 = (int)Math.Round(l2.Imaginary / x2);
                int M1 = (int)Math.Round(l1.Real - N1 * m1s[i]);
                int M2 = (int)Math.Round(l2.Real - N2 * m2s[i]);

                M1s[i] = M1; M2s[i] = M2;
                N1s[i] = N1; N2s[i] = N2;

                double a1 = x - M1 - (y / x1) * m1s[i];
                aNew.Add(a1);
            }

            aPar = CircularMean(aNew);
            LastIterCount = iter + 1;

            if (!double.IsNaN(prevAPar) && Math.Abs(aPar - prevAPar) < eps)
                break;
            prevAPar = aPar;
        }

        // 虚部方向
        var b1Arr = new double[n];
        var b2Arr = new double[n];
        for (int i = 0; i < n; i++)
        {
            b1Arr[i] = r[i].Imaginary / x1 - N1s[i];
            b2Arr[i] = r[i].Imaginary / x2 - N2s[i];
        }
        var (b1p, t30_) = CircularDecompose(new List<double>(b1Arr));
        var (b2p, t45_) = CircularDecompose(new List<double>(b2Arr));
        b1Par = b1p; b2Par = b2p;
        t30j = t30_; t45j = t45_;

        ReverseFitX(r);
    }
    public Complex[] Decode()
    {
        int n = m1s.Length;
        var result = new Complex[n];
        for (int i = 0; i < n; i++)
        {
            // 从虚部恢复 y
            double b1 = b1Par + t30j[i];
            double y = (N1s[i] + b1) * x1;

            // 从实部恢复 x（a1 = aPar，所以直接用 aPar）
            double x = M1s[i] + aPar + (y / x1) * m1s[i];

            result[i] = new Complex(x, y);
        }
        return result;
    }
    public void ReverseFitX(List<Complex> r)
    {
        int n = r.Count;
        x1s = new double[n];
        x2s = new double[n];

        for (int i = 0; i < n; i++)
        {
            double y = r[i].Imaginary;

            if (Math.Abs(y) < 1e-12)
            {
                x1s[i] = x1;
                x2s[i] = x2;
                continue;
            }

            double denom1 = N1s[i] + b1Par;
            double denom2 = N2s[i] + b2Par;

            // 防御：分母接近
            x1s[i] = y / denom1;
            x2s[i] = y / denom2;
        }
    }

    public Complex[] Decode2()
    {
        int n = m1s.Length;
        var result = new Complex[n];

        for (int i = 0; i < n; i++)
        {
            // ★ 用私有的 x1s, x2s
            // b1_i = b1Par（反向求 x1s 时已强制）
            double y = (N1s[i] + b1Par) * x1s[i];

            // a1_i = aPar → x_i = M1_i + aPar + (y/x1_i) · m1_i
            double x = M1s[i] + aPar + (y / x1s[i]) * m1s[i];

            result[i] = new Complex(x, y);
        }
        return result;
    }
    public static double CircularMean(List<double> values)
    {
        double cosSum = 0, sinSum = 0;
        for (int i = 0; i < values.Count; i++)
        {
            double angle = 2 * Math.PI * values[i];
            cosSum += Math.Cos(angle);
            sinSum += Math.Sin(angle);
        }
        double mean = Math.Atan2(sinSum, cosSum) / (2 * Math.PI);
        return mean - Math.Floor(mean);
    }

    public static (double mean, double[] residuals)
        CircularDecompose(List<double> values)
    {
        int n = values.Count;
        double cosSum = 0, sinSum = 0;
        for (int i = 0; i < n; i++)
        {
            double angle = 2 * Math.PI * values[i];
            cosSum += Math.Cos(angle);
            sinSum += Math.Sin(angle);
        }
        double mean = Math.Atan2(sinSum, cosSum) / (2 * Math.PI);
        mean -= Math.Floor(mean);
        var residuals = new double[n];
        for (int i = 0; i < n; i++)
        {
            double diff = values[i] - mean;
            diff -= Math.Round(diff);
            residuals[i] = diff;
        }
        return (mean, residuals);
    }
}


// ============================================================
//  SolveTauA：|λ|=1 直接解 y_a = 2*x2s - x1s
// ============================================================
public static class SolveTauA
{
    public struct Result
    {
        public double[] yA;
        public double[] f;
        public double[] lambdaMod;
        public int validCount;
    }

    public static Result Solve(mxl m, int[] signs = null)
    {
        int n = m.m1s.Length;
        var yA = new double[n];
        var f = new double[n];
        var lambdaMod = new double[n];
        int validCount = 0;

        for (int i = 0; i < n; i++)
        {
            Complex tau1 = new Complex(m.m1s[i], m.x1s[i]);
            Complex tau2 = new Complex(m.m2s[i], m.x2s[i]);
            Complex denom = tau1 - tau2;

            if (denom.Magnitude < 1e-12)
            {
                f[i] = 0; lambdaMod[i] = 0;
                continue;
            }

            // ★ 修正：|λ|=1 直接解 y_a = 2*x2s - x1s
            double y_a = 2.0 * m.x2s[i] - m.x1s[i];

            // 保护：确保上半平面
            if (y_a <= 1e-6) y_a = Math.Max(1e-6, m.x2s[i]);

            yA[i] = y_a;

            Complex tauA = new Complex(m.m1s[i], y_a);
            Complex lambda = (tauA - tau2) / denom;
            f[i] = lambda.Phase;
            lambdaMod[i] = lambda.Magnitude;

            if (Math.Abs(lambdaMod[i] - 1.0) < 1e-6) validCount++;
        }

        return new Result
        {
            yA = yA,
            f = f,
            lambdaMod = lambdaMod,
            validCount = validCount
        };
    }
}