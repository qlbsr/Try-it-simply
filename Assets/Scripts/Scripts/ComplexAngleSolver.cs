using System;
using System.Collections.Generic;
using System.Numerics;

public static class ComplexAngleSolver
{
    // ============================================================
    //  1. 核心方程与数值工具
    // ============================================================
    public static Complex Cot(Complex z) => Complex.Cos(z) / Complex.Sin(z);

    /// <summary>核心方程 F(theta, alpha) = 0，alpha 为实数（弧度）。</summary>
    public static Complex Equation(Complex theta, double alpha)
    {
        double sa = Math.Sin(alpha);
        double ca = Math.Cos(alpha);
        Complex sinTheta = Complex.Sin(theta);
        Complex cotTheta = Cot(theta);

        Complex arg = Math.PI * sa / sinTheta;
        Complex atanVal = Complex.Atan(arg);

        Complex left = 4.0 * atanVal * atanVal
                     + 4.0 * Math.PI * Math.PI * sa * sa * cotTheta * cotTheta;

        return left - ca * ca;
    }

    public static Complex Derivative(Func<Complex, Complex> f, Complex z, double h = 1e-6)
        => (f(z + h) - f(z - h)) / (2.0 * h);

    // ============================================================
    //  2. 牛顿求解
    // ============================================================
    public static Complex NewtonSolve(Complex initialGuess, double alpha,
                                       int maxIter = 100, double tolerance = 1e-10)
    {
        Complex theta = initialGuess;
        for (int k = 0; k < maxIter; k++)
        {
            Complex f = Equation(theta, alpha);
            Complex df = Derivative(t => Equation(t, alpha), theta, 1e-8);
            if (Complex.Abs(df) < 1e-14) break;
            Complex delta = f / df;
            theta -= delta;
            if (Complex.Abs(delta) < tolerance) return theta;
        }
        return theta;
    }

    public const double RootTolerance = 1e-9;

    public static bool IsRoot(Complex theta, double alpha)
    {
        Complex f = Equation(theta, alpha);
        return !double.IsNaN(f.Real) && !double.IsNaN(f.Imaginary)
               && Complex.Abs(f) < RootTolerance;
    }

    // ============================================================
    //  3. 求根
    // ============================================================
    /// <summary>多初值复数牛顿，返回真正收敛的复根（可能含实根）。</summary>
    public static List<Complex> FindSolutions(double alpha)
    {
        var solutions = new List<Complex>();
        Complex[] guesses =
        {
            new Complex(Math.PI / 4, 0),
            new Complex(Math.PI / 2, 0),
            new Complex(0, 1),
            new Complex(0, -1),
            new Complex(Math.PI / 4, 1),
            new Complex(Math.PI / 4, -1),
            new Complex(-Math.PI / 4, 0),
            new Complex(-Math.PI / 4, 1),
        };
        foreach (var guess in guesses)
        {
            Complex root = NewtonSolve(guess, alpha);
            if (double.IsNaN(root.Real) || double.IsNaN(root.Imaginary)) continue;
            if (!IsRoot(root, alpha)) continue;
            bool isNew = true;
            foreach (var sol in solutions)
                if (Complex.Abs(root - sol) < 1e-6) { isNew = false; break; }
            if (isNew) solutions.Add(root);
        }
        return solutions;
    }

    /// <summary>实轴扫描找实根（d2 小时只有实根，复数牛顿找不到）。</summary>
    public static List<double> FindRealSolutions(double alpha, int scan = 600, int refine = 60)
    {
        var found = new List<double>();
        double hi = Math.PI / 2.0;
        double lo = 1e-10;
        double r = Math.Pow(lo / hi, 1.0 / scan);
        double prevT = hi, prevF = RealValue(hi, alpha);

        for (int i = 1; i <= scan; i++)
        {
            double t = hi * Math.Pow(r, i);
            double f = RealValue(t, alpha);
            if (IsFinite(prevF) && IsFinite(f) && prevF * f < 0.0)
            {
                double a = t, b = prevT, fa = f;
                for (int k = 0; k < refine; k++)
                {
                    double m = 0.5 * (a + b);
                    double fm = RealValue(m, alpha);
                    if (!IsFinite(fm)) break;
                    if (fa * fm <= 0.0) b = m; else { a = m; fa = fm; }
                }
                double root = 0.5 * (a + b);
                if (root > 0 && root < Math.PI) AddUnique(found, root);
            }
            prevT = t; prevF = f;
        }

        int n0 = found.Count;
        for (int i = 0; i < n0; i++)
        {
            double mir = Math.PI - found[i];
            if (mir > 0 && mir < Math.PI) AddUnique(found, mir);
        }
        return found;
    }

    /// <summary>实根 + 复根合并（供外部诊断）。</summary>
    public static List<Complex> FindAllSolutions(double alpha)
    {
        var all = new List<Complex>();
        foreach (var r in FindRealSolutions(alpha)) all.Add(new Complex(r, 0.0));
        foreach (var z in FindSolutions(alpha))
        {
            bool dup = false;
            foreach (var o in all) if (Complex.Abs(o - z) < 1e-6) { dup = true; break; }
            if (!dup) all.Add(z);
        }
        return all;
    }

    // ============================================================
    //  4. 核心分派：实根折叠 / 复根走 Jd2ToAngles
    // ============================================================
    /// <summary>
    /// 输入 alpha(弧度)，输出 theta2(弧度)。
    ///   实根：折叠 |Re| 到 [0, π/2]。
    ///   复根：不折叠，构造 jd2 = z·180/π − (45 − d2)，
    ///         走 Jd2ToAngles 得 d2pianli，直接作为 theta2（转弧度）。
    /// 返回 how：'r' 实根 / 'c' 复根 / '0' 无解。
    /// </summary>
    public static (double angle, char how) ConeAngleFromRoots(double alpha)
    {
        double best = -1.0;
        char how = '0';
        double d2Deg = alpha * 180.0 / Math.PI;

        // ── 实根：折叠 ──
        foreach (var r in FindRealSolutions(alpha))
        {
            double a = FoldToQuadrant(Math.Abs(r));
            if (a > best) { best = a; how = 'r'; }
        }

        // ── 复根：不折叠，走 Jd2ToAngles ──
        foreach (var z in FindSolutions(alpha))
        {
            if (Math.Abs(z.Imaginary) < 1e-6) continue;   // 跳过实根，已由上面处理

            Complex jd2 = z * (180.0 / Math.PI) - (45.0 - d2Deg);
            var (_, d2pianli) = ComplexToAngle.Jd2ToAngles(jd2);

            if (double.IsNaN(d2pianli) || d2pianli <= 0 || d2pianli >= 90) continue;

            double a = d2pianli * Math.PI / 180.0;
            if (a > best) { best = a; how = 'c'; }
        }

        return (best < 0 ? 0.0 : best, how);
    }

    /// <summary>兼容入口：实数 alpha 统一走 ConeAngleFromRoots。</summary>
    public static (double angle, char how) ConeAngleAny(double alpha)
        => ConeAngleFromRoots(alpha);

    // ============================================================
    //  5. 工具
    // ============================================================
    public static double FoldToQuadrant(double phi)
    {
        phi = Math.Abs(phi);
        while (phi > Math.PI) phi -= 2.0 * Math.PI;
        phi = Math.Abs(phi);
        if (phi > Math.PI / 2.0) phi = Math.PI - phi;
        if (phi < 0) phi = 0;
        return phi;
    }

    public static double RealValue(double theta, double alpha)
        => Equation(new Complex(theta, 0.0), alpha).Real;

    static bool IsFinite(double x) => !double.IsNaN(x) && !double.IsInfinity(x);

    static void AddUnique(List<double> xs, double x)
    {
        foreach (var q in xs) if (Math.Abs(q - x) < 1e-7) return;
        xs.Add(x);
    }
}