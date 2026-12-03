using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector3 = UnityEngine.Vector3;

public static class FastLattice
{
    // 缓存归约基
    public static Dictionary<(Complex, int), (Complex b1, Complex b2)> cache
        = new Dictionary<(Complex, int), (Complex, Complex)>();

    public static Complex NearestLatticePoint(Complex z, Complex tau)
    {
        var (b1, b2) = GetReducedBasis(tau);

        // z = x1·b1 + x2·b2
        double det = b1.Real * b2.Imaginary - b1.Imaginary * b2.Real;
        if (Math.Abs(det) < 1e-15) return Complex.Zero;

        double x1 = (z.Real * b2.Imaginary - z.Imaginary * b2.Real) / det;
        double x2 = (b1.Real * z.Imaginary - b1.Imaginary * z.Real) / det;

        int n1 = (int)Math.Round(x1);
        int n2 = (int)Math.Round(x2);

        Complex best = Complex.Zero;
        double bestDist = double.MaxValue;
        for (int d1 = -1; d1 <= 1; d1++)
            for (int d2 = -1; d2 <= 1; d2++)
            {
                Complex lambda = (n1 + d1) * b1 + (n2 + d2) * b2;
                double dist = (z - lambda).Magnitude;
                if (dist < bestDist) { bestDist = dist; best = lambda; }
            }
        return best;
    }

    private static (Complex, Complex) GetReducedBasis(Complex tau)
    {
        // 用 tau 的量化值做 key（避免浮点误差）
        var key = (new Complex(
            Math.Round(tau.Real * 1e10) / 1e10,
            Math.Round(tau.Imaginary * 1e10) / 1e10), 0);

        if (cache.TryGetValue(key, out var cached))
            return cached;

        Complex b1 = Complex.One, b2 = tau;

        for (int iter = 0; iter < 100; iter++)
        {
            // 保证 |b1| <= |b2|
            if (b2.Magnitude < b1.Magnitude)
            {
                var tmp = b1; b1 = b2; b2 = tmp;
            }

            // 正确的归约判据
            double mu = (b1.Real * b2.Real + b1.Imaginary * b2.Imaginary)
                      / (b1.Real * b1.Real + b1.Imaginary * b1.Imaginary);
            double muRound = Math.Round(mu);
            Complex b2_new = b2 - muRound * b1;

            if ((b2_new - b2).Magnitude < 1e-12) break;
            b2 = b2_new;

            // 归约完成判据：|μ| ≤ 1/2 且 |b1| ≤ |b2|
            if (Math.Abs(mu) <= 0.5 && b1.Magnitude <= b2.Magnitude)
                break;
        }

        cache[key] = (b1, b2);
        return (b1, b2);
    }
}
public class ggl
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
    //相等锥
    public float[] tygl(List<Vector3> points, float d2, Vector3 v3, Vector3 C, float rp)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2Rad);//高恒定
        float r = rp * Mathf.Sin(d2Rad);//双锥的r可以随便变，只是不等时要用双曲线迭代
        //双锥权重，根据两个圆锥是否相等决定，如果相等其半径必为底的一半，如果不等（无偏移和移动情况下），则用双曲线
        Vector3 f1 = C + 0.5f * h * v3;//圆锥顶点
        Vector3 f2 = C - 0.5f * h * v3;
        float H = Mathf.PI * r;
        float a = (r + rp) * 0.5f;
        float[] fff = new float[points.Count];
        lplstsz(points, f1, f2, a, fff);
        return fff;
    }

    public static void lplstsz(List<Vector3> points, Vector3 F1, Vector3 F2, float a, float[] fff)
    {

        for (int i = 0; i < points.Count; i++)
        {
            Vector3 p = points[i];
            float d1 = Vector3.Distance(p, F1);
            float d2 = Vector3.Distance(p, F2); float delta = d1 + d2 - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));

        }

    }
    public float[] untygl(List<Vector3> points, float d21, float d22, float rp1, float rp2, float r1, float r2)//这种圆心偏移只有一种可能，那就是圆平面发生了折叠，所以圆锥不同
    {
        float[] fff = new float[points.Count];

        return fff;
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
}