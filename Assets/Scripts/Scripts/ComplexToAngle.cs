using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;

public static class ComplexToAngle
{
    // ============================================================
    // 1. 模参数 τ → 角度（via λ(τ) 的相位）
    // ============================================================
    public static double TauToAngle(Complex tau)
    {
        Complex q = Complex.Exp(new Complex(0, Math.PI) * tau);
        Complex t2 = Theta2(q);
        Complex t3 = Theta3(q);
        Complex lambda = Complex.Pow(t2 / t3, 4);
        return lambda.Phase;   // ∈ (-π, π]
    }

    // ============================================================
    // 2. 角度 → 模参数 τ（粗反解）
    // ============================================================
    public static Complex AngleToTau(double angle)
    {
        Complex lambda_target = Complex.FromPolarCoordinates(1, angle);
        Complex tau = new Complex(0, 1);   // 初值
        for (int iter = 0; iter < 30; iter++)
        {
            Complex q = Complex.Exp(new Complex(0, Math.PI) * tau);
            Complex t2 = Theta2(q);
            Complex t3 = Theta3(q);
            Complex lambda = Complex.Pow(t2 / t3, 4);

            Complex diff = lambda - lambda_target;
            if (diff.Magnitude < 1e-8) break;

            Complex h = new Complex(1e-6, 0);
            Complex qh = Complex.Exp(new Complex(0, Math.PI) * (tau + h));
            Complex lambda_h = Complex.Pow(Theta2(qh) / Theta3(qh), 4);
            Complex dlambda = (lambda_h - lambda) / h;

            if (dlambda.Magnitude < 1e-15) break;
            tau -= diff / dlambda;
        }
        return tau;
    }

    // ============================================================
    // 3. 复数角 jd2 → (角度, 半径)
    // ============================================================
    public static (double angle, double radius) Jd2ToAngleRadius(Complex jd2)
    {
        return (jd2.Phase, jd2.Magnitude);
    }

    // ============================================================
    // 4. (角度, 半径) → 复数角 jd2
    // ============================================================
    public static Complex AngleRadiusToJd2(double angle, double radius)
    {
        return Complex.FromPolarCoordinates(radius, angle);
    }

    // ============================================================
    // 5. ★ 核心修正：计算复数角 jd2 (即 d3)
    // ============================================================
    public static Complex ComputeComplexJd2(double d1, double d2)
    {
        // ★ 修正 1：利用绝对基准推导 d1。如果传入的 d1 不符合此关系，强制覆盖。
        // 正圆状态下 (d2 = 0) -> d1 = 45°
        double actual_d1 = 45.0 - d2;

        double k = Math.Sin(d2 * Math.PI / 180);

        // ★ 修正 2：处理正圆极限状态 (k -> 0)，不能直接返回 Zero。
        if (Math.Abs(k) < 1e-10)
        {
            // 当 k=0 时，e2 -> ∞, sj -> 1, Asin(1) = 90°
            // d3 = 90° - 45° = 45° (完美命中你的绝对基准)
            return new Complex(45.0, 0.0);
        }

        double dk = 1 - 4 * k * k;
        Complex jk = Complex.Sqrt(new Complex(dk, 0));

        Complex e2 = (1 + jk) / (2 * k);
        Complex sj = (e2 * e2 - 1) / (e2 * e2 + 1);

        // 使用复数 Asin 求解
        Complex asin_sj = Complex.Asin(sj);

        // ★ 修正 3：真正的 d3 必须是 复数Asin(sj) 减去基准偏置 d1
        Complex d3 = (asin_sj * (180 / Math.PI)) - actual_d1;

        return d3;
    }

    // ============================================================
    // 6. ★ 核心修正：从 jd2 反推 (d1, d2)
    // ============================================================
    public static (double d1, double d2) Jd2ToAngles(Complex jd2)
    {
        // 我们需要求解：jd2 = Asin(sj)*180/π - (45 - d2)
        // 所以：Asin(sj)*180/π = jd2 + 45 - d2
        // 这是一个隐函数，使用迭代法反推

        double d2_guess = 0;
        for (int iter = 0; iter < 10; iter++)
        {
            double d1_guess = 45.0 - d2_guess;

            // 1. 还原 Asin(sj) 的角度（带复数）
            Complex asin_val = (jd2 + d1_guess) * Math.PI / 180.0;

            // 2. 求出 sj
            Complex sj = Complex.Sin(asin_val);

            // 3. 反推 e2^2
            Complex e2_sq = (1 + sj) / (1 - sj);
            Complex e2 = Complex.Sqrt(e2_sq);

            // 4. ★ 精确反推 k：由代数关系 e2 = (1 + jk) / (2k) 
            // 推导出 k = e2 / (e2^2 + 1)
            Complex k_complex = e2 / (e2_sq + 1);

            // 5. 取模长得到 k = sin(d2)
            double k_abs = k_complex.Magnitude;

            // 边缘保护
            k_abs = Math.Max(1e-6, Math.Min(1.0, k_abs));

            // 6. 计算新的 d2
            d2_guess = Math.Asin(k_abs) * 180 / Math.PI;
        }

        double d2_final = d2_guess;
        double d1_final = 45.0 - d2_final;

        return (d1_final, d2_final);
    }

    // ============================================================
    // 7. 环面距离
    // ============================================================
    public static double TorusDistance(double a, double b)
    {
        double d = Math.Abs(a - b);
        return Math.Min(d, 2 * Math.PI - d);
    }

    public static double TorusDistanceN(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = TorusDistance(a[i], b[i]);
            sum += d * d;
        }
        return Math.Sqrt(sum);
    }

    // ============================================================
    // 8. 约束检查（4D/5D/6D）
    // ============================================================
    public static bool PassAllConstraints(Complex jd2)
    {
        if (double.IsNaN(jd2.Real) || double.IsNaN(jd2.Imaginary))
            return false;

        var (d1, d2) = Jd2ToAngles(jd2);
        if (d1 < -1e-5 || d1 > 45.0001) return false;
        if (d2 < -1e-5 || d2 > 45.0001) return false;

        double eta = jd2.Imaginary;
        if (Math.Abs(eta) > 10.0) return false;

        // 允许 eta 为 0 (正圆纯实数情况)
        if (Math.Abs(eta) > 1e-6 && !IsHeckeClosed(eta, 1.0)) return false;

        return true;
    }

    public static bool IsHeckeClosed(double eta, double latticePeriod,
                                     double tol = 1e-3, int maxT = 100)
    {
        if (Math.Abs(eta) < 1e-6) return true;
        for (int T = 1; T <= maxT; T++)
        {
            double product = eta * T / latticePeriod;
            if (Math.Abs(product - Math.Round(product)) < tol)
                return true;
        }
        return false;
    }

    // ============================================================
    // 9. Theta 函数
    // ============================================================
    public static Complex Theta2(Complex q)
    {
        Complex sum = Complex.Zero;
        for (int n = 0; n < 60; n++)
            sum += Complex.Pow(q, n * (n + 1));
        return 2 * Complex.Pow(q, 0.25) * sum;
    }

    public static Complex Theta3(Complex q)
    {
        Complex sum = Complex.One;
        for (int n = 1; n < 60; n++)
            sum += 2 * Complex.Pow(q, n * n);
        return sum;
    }
}