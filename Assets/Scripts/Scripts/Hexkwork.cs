using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector3 = UnityEngine.Vector3;

public class Hexk : MonoBehaviour
{
    public static Complex[] ExtractTauFromMxl(mxl m)
    {
        int n = m.m1s.Length;
        var tau = new Complex[n];
        for (int i = 0; i < n; i++)
        {
            double re = m.m1s[i];
            double im = m.x1s[i];
            if (im <= 1e-6) im = 1e-6;   // 保护：上半平面
            tau[i] = new Complex(re, im);
        }
        return tau;
    }
    public static Complex[] BuildPureCoeffs(Complex tau, int K)
    {
        var a = new Complex[K + 1];
        a[0] = Complex.One;

        // E_12 基：a_n = σ_11(n)
        for (int n = 1; n <= K; n++)
            a[n] = new Complex(DivisorSigma(n, 11), 0);

        // 多基叠加（可选）：Δ 基
        // var delta = DeltaCoeffsPure(K);
        // Complex c2 = new Complex(0.5 * r_i, 0);   // 只依赖几何，不依赖 τ
        // for (int n = 1; n <= K; n++) a[n] += c2 * delta[n];

        return a;
    }

    static double DivisorSigma(int n, int power)
    {
        double s = 0;
        for (int d = 1; d <= n; d++)
            if (n % d == 0) s += Math.Pow(d, power);
        return s;
    }
    public static Complex[] ApplyHeckeWithResidual(
    Complex[] a_i, Complex[] lambda_ext, int[] primes, int K,
    double alpha = 0.5)
    {
        Complex[] T = ApplyHeckeOperator(a_i, primes, lambda_ext, 12);

        var B = new Complex[K + 1];
        for (int n = 0; n <= K; n++)
            B[n] = a_i[n] + alpha * (T[n] - a_i[n]);   // ★ 残差连接
        return B;
    }

    static Complex[] ApplyHeckeOperator(Complex[] a, int[] primes, Complex[] lam, int k)
    {
        int K = a.Length - 1;
        var B = new Complex[K + 1];

        for (int t = 0; t < primes.Length; t++)
        {
            int p = primes[t];
            Complex l = lam[t];
            double pk1 = Math.Pow(p, k - 1);

            B[0] += l * (1.0 + pk1) * a[0];
            for (int n = 1; n <= K; n++)
            {
                if (n % p == 0) B[n / p] += l * a[n];
                long np = (long)n * p;
                if (np <= K) B[np] += l * pk1 * a[n];
            }
        }

        Complex norm = B[1];
        if (norm.Magnitude > 1e-12)
            for (int m = 0; m <= K; m++) B[m] /= norm;
        return B;
    }
    public static Complex TauFromLambda(Complex[] B, int[] primes, Complex tau_init)
    {
        // 提取新 λ
        Complex[] lam = ExtractLambda(B, primes);

        // 2D 牛顿：找 τ 使 BuildPureCoeffs(τ) 的 λ 匹配 lam
        Complex tau = tau_init;
        for (int it = 0; it < 20; it++)
        {
            Complex[] a = BuildPureCoeffs(tau, 64);
            Complex[] lam_cur = ExtractLambda(a, primes);

            Complex err = 0;
            for (int t = 0; t < primes.Length; t++)
                err += lam_cur[t] - lam[t];
            if (err.Magnitude < 1e-6) break;

            // 数值差分求 2×2 雅可比，解 Δτ
            double eps = 1e-5;
            Complex[] a_re = BuildPureCoeffs(new Complex(tau.Real + eps, tau.Imaginary), 64);
            Complex[] a_im = BuildPureCoeffs(new Complex(tau.Real, tau.Imaginary + eps), 64);
            Complex dErr_re = 0, dErr_im = 0;
            for (int t = 0; t < primes.Length; t++)
            {
                Complex l_re = ExtractLambda(a_re, primes)[t];
                Complex l_im = ExtractLambda(a_im, primes)[t];
                dErr_re += l_re - lam_cur[t];
                dErr_im += l_im - lam_cur[t];
            }
            dErr_re /= eps;
            dErr_im /= eps;

            // 简化为 1D 更新（实部虚部分开）
            tau = new Complex(
                tau.Real - 0.01 * err.Real * dErr_re.Real,
                tau.Imaginary - 0.01 * err.Real * dErr_im.Real);
            tau = ReduceToFundamentalDomain(tau);
        }
        return tau;
    }

    static Complex[] ExtractLambda(Complex[] a, int[] primes)
    {
        var lam = new Complex[primes.Length];
        if (a[1].Magnitude < 1e-12) return lam;
        for (int t = 0; t < primes.Length; t++)
            if (primes[t] < a.Length) lam[t] = a[primes[t]] / a[1];
        return lam;
    }

    static Complex ReduceToFundamentalDomain(Complex tau)
    {
        if (tau.Imaginary < 0) tau = Complex.Conjugate(tau);
        if (tau.Imaginary < 0.5) tau = new Complex(tau.Real, 0.5);   // 保证 Im ≥ 0.5
        double re = tau.Real - Math.Round(tau.Real);
        return new Complex(re, tau.Imaginary);
    }
    public void RunPipeline(
    List<Vector3> points, Rpv3 rp, fitv3 fv,
    float d2, int[] primes, int K, int maxIter = 5)
    {
        var tracker = new QuaternionTracker();
        tracker.Init(points.Count);

        for (int iter = 0; iter < maxIter; iter++)
        {
            int n = points.Count;

            // ── 段 1：点 → τ_i（用 QuaternionToTau，mxl 是另一条路径，选一） ──
            var tau_i = new Complex[n];
            for (int i = 0; i < n; i++)
            {
                Quaternion q_i = GetQuaternionFromPoint(points[i], rp);
                tau_i[i] = QuaternionToTau(q_i, Complex.ImaginaryOne, rp.v3);
            }

            // ── 段 2：τ_i → a_i（纯系数） ──
            var a_i = new Complex[n][];
            for (int i = 0; i < n; i++)
                a_i[i] = BuildPureCoeffs(tau_i[i], K);

            // ── 段 3：a_i × λ_ext → B_i（带残差） ──
            Complex[] λ_ext = ExtractLambda(a_i[0], primes);   // 外部λ（示例：用第一个点）
            var B_i = new Complex[n][];
            for (int i = 0; i < n; i++)
                B_i[i] = ApplyHeckeWithResidual(a_i[i], λ_ext, primes, K, alpha: 0.5);

            // ── 段 4：B_i → τ_new → Δτ ──
            var tau_new = new Complex[n];
            for (int i = 0; i < n; i++)
                tau_new[i] = TauFromLambda(B_i[i], primes, tau_i[i]);

            // ── 段 5a：Δτ → 四元数 → 旋转 ──
            for (int i = 0; i < n; i++)
            {
                Complex dTau = tau_new[i] - tau_i[i];
                float angle = (float)(dTau.Phase * Mathf.Rad2Deg);
                angle = Mathf.Clamp(angle, -15f, 15f);

                Quaternion q_delta = Quaternion.AngleAxis(angle, rp.v3.normalized);
                tracker.AppendRotation(i, q_delta);
                points[i] = rp.C + q_delta * (points[i] - rp.C);
            }

            // ── 段 5b：d2 从残差统计学习（不是残差连接） ──
            var J = JointProbV7.Compute(points, rp.welzv3, rp.C, fv.sysv3, d2, rp.rp, t30, t45);
            double meanE = 0;
            for (int i = 0; i < n; i++) meanE += J.e[i];
            meanE /= n;

            d2 -= 0.1f * (float)meanE;   // ★ d2 从残差均值学习
            d2 = Mathf.Clamp(d2, 0.5f, 89.5f);

            // ── 段 6：重算前提量（rpv3/fitv3） ──
            rp = new Rpv3().welizsolve(d2, points);
            fv = new fitv3(rp, t30, t45);

            Debug.Log($"[Iter {iter}] d2={d2:F4}°  mean(e)={meanE:F4}  residual={J.residual:E3}");
        }
    }
}
