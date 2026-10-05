using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEditor.Build;
using UnityEngine;

public class m序列 : MonoBehaviour
{
    public Complex complexs;
    public Complex[] uvs;
    public List<Complex> r;
    private void Start()
    {



        var mxl = new mxl();
        double x1 = 1.279;   // t30 虚部
        double x2 = 1.0;     // t45 虚部








    }



}
public class mxl
{
    public double x1, x2;

    // 输出
    public double aPar;
    public double[] m1s, m2s;
    public int[] M1s, M2s, N1s, N2s;
    public double b1Par, b2Par;
    public double[] t30j, t45j;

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
    }

    /// <summary>
    /// 还原
    /// </summary>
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

