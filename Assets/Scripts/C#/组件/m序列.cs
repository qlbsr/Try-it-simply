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
