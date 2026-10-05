using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
class text11 { 
    public float[] ComputeProbabilities(List<Vector3> points, float d2, Vector3 v3, Vector3 C, float rp)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2Rad);
        float r = rp * Mathf.Sin(d2Rad);
        float a = (rp + r) * 0.5f;//a权重，c跟随rp 和d2决定，c/a 大于1时，进去非线性 概率计算用双曲线 c/a小于 1 时用椭球计算
        Vector3 u1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (u1.sqrMagnitude < 1e-6f) u1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 center = h * v3;

        float e3 = (float)(Math.Cos(d2 * Mathf.Deg2Rad) * 2 / (1 + Math.Sin(d2 * Mathf.Deg2Rad)));
        float c = h * e3;
        Vector3 f1 = C + c * v3;
        Vector3 f2 = C - c * v3;
        float[] fff = new float[points.Count];
        BatchProbability(points, f1, f2, a, fff);
        return fff;
    }
    //如果是原点集那么直接计算椭球概率 尺度为2a即可，如果是sxxx构造那么就需要 高斯，
    //那么是否可以直接跳过sxxx只改变尺度，如果不构造的话 rp 怎么来 v3也不存在
    //所以必须先构造
    public static void BatchProbability(List<Vector3> points, Vector3 F1, Vector3 F2, float a, float[] fff)
    {

        for (int i = 0; i < points.Count; i++)
        {
            Vector3 p = points[i];
            float d1 = Vector3.Distance(p, F1);
            float d2 = Vector3.Distance(p, F2);
            float delta = d1 + d2 - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));
        }

    }
    public Quaternion[] quaternions;//四元数列表
    public Dictionary<Vector3, float[]> q;
    public Vector3[] F1F2V3;//轴向量列表
    public Vector3 C;//圆心坐标
    public Complex[] onecomplex(double[] s)
    {
        Complex[] s1 = new Complex[s.Length];
        for (int i = 0; i < s.Length; i++)
        {
            s1[i] = new Complex(s[i], 1);
        }
        return s1;
    }
    public Vector3 vss;
    public float d2;
    public float rp;

  
    public static (Complex tau1, Complex tau2) ComputeTaus(Complex n1, Complex n2)
    {
        Complex K2 = Carlsonfk.K(n1); // K(2)

        Complex Kprime2 = Carlsonfk.K(Complex.Sqrt(1 - n1 * n1)); // K(i√3)

        Complex tau1 = Complex.ImaginaryOne * Kprime2 / K2;      // 模参数 tau = i*K'/K


        Complex Ksqrt2 = Carlsonfk.K(n2); // K(√2)

        Complex KprimeSqrt2 = Carlsonfk.K(Complex.Sqrt(1 - n2 * n2)); // K(i)

        Complex tau2 = Complex.ImaginaryOne * KprimeSqrt2 / Ksqrt2;   // 模参数 tau = i*K'/K

        if (tau1.Imaginary < 0) tau1 = -tau1;
        if (tau2.Imaginary < 0) tau2 = -tau2;

        return (tau1, tau2);
    }

  
    public struct LatticeResult
    {
        public Complex Lambda;      // λ* = m + nτ
        public int m, n;            // 整数坐标
        public double d;            // |z - λ*|
        public Complex z, tau;      // 原始输入
    }

    public static LatticeResult NearestLatticePointWithGrad(Complex z, Complex tau)
    {
        Complex lambda = FastLattice.NearestLatticePoint(z, tau);

        // 反解 (m, n)：
        //   lambda = m + n·tau
        //   => n = Im(lambda) / Im(tau)
        //   => m = Re(lambda) - n·Re(tau)
        double n = lambda.Imaginary / tau.Imaginary;
        double m = lambda.Real - n * tau.Real;

        // 四舍五入到整数（消除浮点误差）
        int ni = (int)Math.Round(n);
        int mi = (int)Math.Round(m);

        return new LatticeResult
        {
            Lambda = lambda,
            m = mi,
            n = ni,
            d = (z - lambda).Magnitude,
            z = z,
            tau = tau
        };
    }

    /// <summary>
    /// 反向：从 ∂L/∂d 回传到 ∂L/∂z 和 ∂L/∂τ。
    /// </summary>
    public static void NearestLatticePointBackward(
        LatticeResult r, double dL_dd,
        out Complex dL_dz, out Complex dL_dtau)
    {
        Complex w = r.z - r.Lambda;
        double d = r.d;
        if (d < 1e-15) { dL_dz = Complex.Zero; dL_dtau = Complex.Zero; return; }

        // ∂d/∂z = (z - λ*)/d
        Complex dz = w / d;

        // ∂d/∂τ = -n·Re(w̄)/d
        // 注意：∂w/∂τ = -n（对实部和虚部都成立，因为 w = z - m - nτ）
        // 所以 ∂|w|/∂τ = Re(w̄ · (-n)) / |w| = -n·Re(w̄)/|w|
        double dReW = w.Real;
        double dtau_re = -r.n * dReW / d;   // ∂d/∂Re(τ)
        double dtau_im = 0.0;               // ∂d/∂Im(τ) = 0（因为 w 对 Im(τ) 的偏导只有 -n·i 部分）

        // 更严谨：w = z - m - nτ = z - m - n(Re τ + i Im τ)
        // ∂w/∂Re(τ) = -n
        // ∂w/∂Im(τ) = -n·i
        // ∂|w|/∂Re(τ) = Re(w̄ · (-n)) / |w| = -n·Re(w)/|w|
        // ∂|w|/∂Im(τ) = Re(w̄ · (-n·i)) / |w| = -n·Re(-i·w̄)/|w| = -n·Im(w)/|w|
        dtau_im = -r.n * w.Imaginary / d;

        dL_dz = dL_dd * dz;
        dL_dtau = new Complex(dL_dd * dtau_re, dL_dd * dtau_im);
    }
    public static double[][] ComputeProbabilitiesFromTausWithGrad(
    List<Complex> zs, Complex t30, Complex t45, float a,
    out LatticeResult[] r1s, out LatticeResult[] r2s)
    {
        int n = zs.Count;
        r1s = new LatticeResult[n];
        r2s = new LatticeResult[n];

        double[] d1Arr = new double[n];
        double[] d2Arr = new double[n];
        for (int i = 0; i < n; i++)
        {
            r1s[i] = NearestLatticePointWithGrad(zs[i], t30);
            r2s[i] = NearestLatticePointWithGrad(zs[i], t45);
            d1Arr[i] = r1s[i].d;
            d2Arr[i] = r2s[i].d;
        }

        // ... 原来的概率计算不变 ...
        // 但返回时带上 r1s, r2s，供反向使用
        return new double[][] {d1Arr,d2Arr };
    }

    public static void ComputeProbabilitiesFromTausBackward(
    List<Complex> zs, Complex t30, Complex t45,
    LatticeResult[] r1s, LatticeResult[] r2s,
    double[] dL_dprob1, double[] dL_dprob2, double[] dL_dprobTotal,
    double sigma1, double sigma2, double a,
    out Complex[] dL_dz, out Complex dL_dt30, out Complex dL_dt45)
    {
        int n = zs.Count;
        dL_dz = new Complex[n];
        dL_dt30 = Complex.Zero;
        dL_dt45 = Complex.Zero;

        for (int i = 0; i < n; i++)
        {
            double d1 = r1s[i].d;
            double d2 = r2s[i].d;

            // prob1 = exp(-d1²/2σ1²) => ∂prob1/∂d1 = -d1/σ1² · prob1
            double p1 = Math.Exp(-(d1 * d1) / (2 * sigma1 * sigma1));
            double dp1_dd1 = -d1 / (sigma1 * sigma1) * p1;

            // prob2 同理
            double p2 = Math.Exp(-(d2 * d2) / (2 * sigma2 * sigma2));
            double dp2_dd2 = -d2 / (sigma2 * sigma2) * p2;

            // probTotal = exp(-|δ|/2a)，δ = d1 + d2 - 2a
            double delta = d1 + d2 - 2 * a;
            double sign = Math.Sign(delta);
            double pT = Math.Exp(-Math.Abs(delta) / (2 * a));
            double dpT_dd1 = -sign / (2 * a) * pT;
            double dpT_dd2 = -sign / (2 * a) * pT;

            // 汇总到 d
            double dL_dd1 = dL_dprob1[i] * dp1_dd1 + dL_dprobTotal[i] * dpT_dd1;
            double dL_dd2 = dL_dprob2[i] * dp2_dd2 + dL_dprobTotal[i] * dpT_dd2;

            // 回传到 z, t30, t45
            Complex dz1, dtau1, dz2, dtau2;
            NearestLatticePointBackward(r1s[i], dL_dd1, out dz1, out dtau1);
            NearestLatticePointBackward(r2s[i], dL_dd2, out dz2, out dtau2);

            dL_dz[i] = dz1 + dz2;
            dL_dt30 += dtau1;
            dL_dt45 += dtau2;
        }
    }


}
