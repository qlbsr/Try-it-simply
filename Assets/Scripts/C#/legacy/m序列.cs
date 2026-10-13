using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEditor.Build;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public class m序列 : MonoBehaviour
{
 
    public Complex[] uvs;
    public List<Complex> rs;
    public float a;
    private void Start()
    {

        VectorList vectorList = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vectorList.Vector3List;
       

        float d2 = 44.7135272767f;   // 半顶角（度）//

        // ================= 2. 旧骨架（对照，保持原样） =================
        var calc = new rpV3(points);
        var r = calc.Solve(
            phi0Deg: 0f,             // 起点，任意，迭代会自动收敛
            d2Deg: d2,
            iterateV3: true            // ← 关键：让 φ 迭代
        );
        if (r.ok)
        {
            Debug.Log($"v3  = {r.v3}");
            Debug.Log($"C   = {r.C}");
            Debug.Log($"rp  = {r.rp}");
            Debug.Log($"phi = {r.phiDeg}°  支撑点 = [{string.Join(",", r.supportIdx)}]");
        }
        else
        {
            Debug.LogError("求解失败: " + r.note);
        }
        Vector2[] uvs = sjyzc.MapDoubleConeToLeaf(points, d2, r.rp, r.v3);
     
        float[] fff = test.ComputeProbabilities(points, d2, r.v3, r.C, r.rp,a);
        rs = new List<Complex>();

        for (int i = 0; i < uvs.Length; i++)
        {
            Complex complex = new Complex(uvs[i].x, uvs[i].y);
            rs.Add(complex);
        }
        var mxl = new mxl();
        mxl.Fit(rs, x1: 1.279, x2: 1.0);

        // 看私有 x1s, x2s 的分布
        for (int i = 0; i < 5; i++)
        {
            Debug.Log($"点 {i}: x1s={mxl.x1s[i]:F4}, x2s={mxl.x2s[i]:F4}, " +
                      $"N1={mxl.N1s[i]}, b1Par={mxl.b1Par:F4}");
        }

        // 用私有 x1s, x2s 解相位
        var result = SolveTauA.Solve(mxl, mode: 1);


        for (int i = 0; i < result.f.Length; i++)
        {
            Debug.Log($"f[{i}] = {result.f[i]:F6}, " +
                      $"|λ| = {result.lambdaMod[i]:F6}, " +
                      $"y_a = {result.yA[i]:F6}");
        }
     
        Debug.Log($"有效解: {result.validCount}/{result.f.Length}");

        


    }



}
public class mxl
{

    public double x1, x2;

    // 输出
    public int LastIterCount { get; private set; }

    public double aPar;
    public double[] m1s, m2s;
    public int[] M1s, M2s, N1s, N2s;
    public double b1Par, b2Par;
    public double[] t30j, t45j;
    public double[] x1s, x2s;

    /// <summary>
    /// 不动点迭代：让所有点的 a1_i = a2_i = aPar
    /// </summary>
    public void Fit(List<Complex> r, double x1, double x2,
                    int maxIter = 100, double eps = 1e-12)
    {
        this.x1 = x1;
        this.x2 = x2;
        int n = r.Count;

        m1s = new double[n];
        m2s = new double[n];
        M1s = new int[n];
        M2s = new int[n];
        N1s = new int[n];
        N2s = new int[n];

        // ---- 第 0 步：m1 = m2 = 0 ----
        var aInit = new List<double>(n);
        for (int i = 0; i < n; i++)
        {
            double x = r[i].Real;
            int M = (int)Math.Round(x);
            aInit.Add(x - M);
        }
        aPar = CircularMean(aInit);

        double prevAPar = double.NaN;

        // ---- 迭代 ----
        for (int iter = 0; iter < maxIter; iter++)
        {
            var aNew = new List<double>(n);

            for (int i = 0; i < n; i++)
            {
                double x = r[i].Real;
                double y = r[i].Imaginary;

                if (Math.Abs(y) < 1e-12)
                {
                    m1s[i] = 0;
                    m2s[i] = 0;
                    M1s[i] = (int)Math.Round(x);
                    M2s[i] = M1s[i];
                    aNew.Add(x - M1s[i]);
                    continue;
                }

                // 用上一轮的 aPar 求 m1, m2
                double newM1 = (x - M1s[i] - aPar) * x1 / y;
                double newM2 = (x - M2s[i] - aPar) * x2 / y;

                m1s[i] = newM1;
                m2s[i] = newM2;

                // 用新 m 找最近格点
                Complex tau1 = new Complex(m1s[i], x1);
                Complex tau2 = new Complex(m2s[i], x2);
                Complex l1 = FastLattice.NearestLatticePoint(r[i], tau1);
                Complex l2 = FastLattice.NearestLatticePoint(r[i], tau2);

                int N1 = (int)Math.Round(l1.Imaginary / x1);
                int N2 = (int)Math.Round(l2.Imaginary / x2);
                int M1 = (int)Math.Round(l1.Real - N1 * m1s[i]);
                int M2 = (int)Math.Round(l2.Real - N2 * m2s[i]);

                M1s[i] = M1;
                M2s[i] = M2;
                N1s[i] = N1;
                N2s[i] = N2;

                // 用新的 M1 重算 a1
                double a1 = x - M1 - (y / x1) * m1s[i];
                aNew.Add(a1);
            }

            // 用所有 a1 更新 aPar
            aPar = CircularMean(aNew);

            Debug.Log($"迭代 {iter}: aPar = {aPar:F12}");

            LastIterCount = iter + 1;

            if (!double.IsNaN(prevAPar)
                && Math.Abs(aPar - prevAPar) < eps)
                break;

            prevAPar = aPar;

          
        }

        // ---- 虚部方向（一次算完） ----
        var b1Arr = new double[n];
        var b2Arr = new double[n];
        for (int i = 0; i < n; i++)
        {
            b1Arr[i] = r[i].Imaginary / x1 - N1s[i];
            b2Arr[i] = r[i].Imaginary / x2 - N2s[i];
        }
        var (b1p, t30_) = CircularDecompose(new List<double>(b1Arr));
        var (b2p, t45_) = CircularDecompose(new List<double>(b2Arr));


        b1Par = b1p;
        b2Par = b2p;
        t30j = t30_;
        t45j = t45_;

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
    /// <summary>
    /// 还原
    /// </summary>



}
public static class FindTargetLambda
{
    static readonly double[] TargetTable = { Math.Exp(-1), 1.0, Math.Exp(1) };
    static readonly int[] SignTable = { -1, 0, +1 };

    public struct Result
    {
        public Complex tauA, tau1, tau2;
        public Complex lambda;
        public double cA, c1, c2;
        public int mode;            // 0, 1, 2 → e^{-1}, 1, e
        public double targetMod;
    }

    public static Complex FindOnCurve(
        double theta, double c,
        double yLo = 1e-4, double yHi = 20.0, int scanN = 1000)
    {
        Func<double, double> g = (y) =>
        {
            Complex tau = new Complex(c, y);
            double diff = ComplexToAngle.TauToAngle(tau) - theta;
            diff -= 2 * Math.PI * Math.Round(diff / (2 * Math.PI));
            return diff;
        };

        double prev = g(yLo);
        double a = yLo, b = -1;
        for (int i = 1; i <= scanN; i++)
        {
            double y = yLo + (yHi - yLo) * i / scanN;
            double cur = g(y);
            if (prev * cur < 0)
            {
                a = yLo + (yHi - yLo) * (i - 1) / scanN;
                b = y;
                break;
            }
            prev = cur;
        }
        if (b < 0) throw new Exception($"FindOnCurve 失败: θ={theta}, c={c}");

        for (int iter = 0; iter < 80; iter++)
        {
            double mid = (a + b) / 2;
            if (g(a) * g(mid) < 0) b = mid; else a = mid;
            if (Math.Abs(b - a) < 1e-15) break;
        }
        return new Complex(c, (a + b) / 2);
    }

    /// <summary>
    /// 固定 c_1, c_2，扫描 c_a，找 |λ| = TargetTable[mode]
    /// </summary>
    public static Result Find(
        double thetaA, double theta1, double theta2,
        int mode,                    // 0 → e^{-1}, 1 → 1, 2 → e
        double c1 = 0.0, double c2 = 0.0,
        double cALo = -20.0, double cAHi = 20.0,
        int cAScanN = 500)
    {
        if (mode < 0 || mode > 2)
            throw new ArgumentOutOfRangeException(nameof(mode));

        double T = TargetTable[mode];

        Complex tau1 = FindOnCurve(theta1, c1);
        Complex tau2 = FindOnCurve(theta2, c2);
        double targetDist = T * (tau1 - tau2).Magnitude;

        double prevVal = double.NaN, cAPrev = 0;
        double cAFound = double.NaN;
        Complex tauAFound = Complex.Zero;

        for (int i = 0; i <= cAScanN; i++)
        {
            double cA = cALo + (cAHi - cALo) * i / cAScanN;
            Complex tauA;
            try { tauA = FindOnCurve(thetaA, cA); }
            catch { prevVal = double.NaN; continue; }

            double val = (tauA - tau2).Magnitude - targetDist;

            if (!double.IsNaN(prevVal) && prevVal * val < 0)
            {
                double a = cAPrev, b = cA;
                for (int iter = 0; iter < 80; iter++)
                {
                    double mid = (a + b) / 2;
                    Complex tm = FindOnCurve(thetaA, mid);
                    Complex ta = FindOnCurve(thetaA, a);
                    double vm = (tm - tau2).Magnitude - targetDist;
                    double va = (ta - tau2).Magnitude - targetDist;
                    if (va * vm < 0) b = mid; else a = mid;
                    if (Math.Abs(b - a) < 1e-14) break;
                }
                cAFound = (a + b) / 2;
                tauAFound = FindOnCurve(thetaA, cAFound);
                break;
            }
            prevVal = val;
            cAPrev = cA;
        }

        if (double.IsNaN(cAFound))
            throw new Exception($"mode={mode} (T={T}) 找不到解");

        Complex lambda = (tauAFound - tau2) / (tau1 - tau2);

        return new Result
        {
            tauA = tauAFound,
            tau1 = tau1,
            tau2 = tau2,
            lambda = lambda,
            cA = cAFound,
            c1 = c1,
            c2 = c2,
            mode = mode,
            targetMod = T
        };
    }

    /// <summary>
    /// 给定一个角度 θ，三进制符号 s ∈ {−1, 0, +1} → mode
    /// </summary>
    public static int SignToMode(int s)
    {
        if (s == -1) return 0;   // e^{-1}
        if (s == 0) return 1;    // 1
        if (s == 1) return 2;    // e
        throw new ArgumentException("符号必须是 −1, 0, +1");
    }
}
public static class SolveTauA
{
    static readonly double[] TargetTable = { Math.Exp(-1), 1.0, Math.Exp(1) };

    public struct Result
    {
        public double[] yA;
        public double[] f;
        public double[] lambdaMod;
        public int validCount;
    }

    /// <summary>
    /// 用私有 x1s, x2s 构造 τ_1, τ_2，解 τ_a 使 |λ| = T
    /// </summary>
    public static Result Solve(mxl m, int mode = 1)
    {
        int n = m.m1s.Length;
        double T = TargetTable[mode];

        var yA = new double[n];
        var f = new double[n];
        var lambdaMod = new double[n];
        int validCount = 0;

        for (int i = 0; i < n; i++)
        {
            // ★ 用私有的 x1s, x2s
            Complex tau1 = new Complex(m.m1s[i], m.x1s[i]);
            Complex tau2 = new Complex(m.m2s[i], m.x2s[i]);
            Complex denom = tau1 - tau2;

            if (denom.Magnitude < 1e-12)
            {
                f[i] = 0;
                lambdaMod[i] = 0;
                continue;
            }

            // τ_a 实部 = m1s[i]
            double tauAReal = m.m1s[i];
            double dx = tauAReal - m.m2s[i];
            double D2 = denom.Magnitude * denom.Magnitude;
            double disc = T * T * D2 - dx * dx;

            double y_a;
            if (disc >= 0)
            {
                // 取下方根
                y_a = m.x2s[i] - Math.Sqrt(disc);
                validCount++;
            }
            else
            {
                y_a = m.x2s[i];
            }
            yA[i] = y_a;

            Complex tauA = new Complex(tauAReal, y_a);
            Complex lambda = (tauA - tau2) / denom;
            f[i] = lambda.Phase;
            lambdaMod[i] = lambda.Magnitude;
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