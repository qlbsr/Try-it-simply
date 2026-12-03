using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;

public static class ComplexAngleSolver
{

    public static Complex Cot(Complex z) => Complex.Cos(z) / Complex.Sin(z);

    public static Complex Acot(Complex z) => Complex.Atan(1.0 / z); // 主值
    public static Complex Equation(Complex theta, double alpha)
        => Equation(theta, new Complex(alpha, 0.0));

    /// <summary>复数 alpha 版本：d2 允许是复数（sin/cos 直接对复数取）。</summary>
    public static Complex Equation(Complex theta, Complex alpha)
    {
        Complex sinAlpha = Complex.Sin(alpha);
        Complex cosAlpha = Complex.Cos(alpha);
        Complex target = cosAlpha * cosAlpha;

        Complex sinTheta = Complex.Sin(theta);
        Complex cotTheta = Cot(theta);

        Complex arg = Math.PI * sinAlpha / sinTheta;
        Complex atanVal = Complex.Atan(arg);          // 主值

        Complex left = 4.0 * atanVal * atanVal
                     + 4.0 * Math.PI * Math.PI * sinAlpha * sinAlpha * cotTheta * cotTheta;

        return left - target;
    }

    // -----------------------------------------------------------
    // 数值导数（中心差分）
    // -----------------------------------------------------------
    public static Complex Derivative(Func<Complex, Complex> f, Complex z, double h = 1e-6)
    {
        return (f(z + h) - f(z - h)) / (2.0 * h);
    }
    public static Complex NewtonSolve(Complex initialGuess, double alpha,
                                       int maxIter = 100, double tolerance = 1e-10)
    {
        Complex theta = initialGuess;
        for (int k = 0; k < maxIter; k++)
        {
            Complex f = Equation(theta, alpha);
            Complex df = Derivative(t => Equation(t, alpha), theta, 1e-8);

            if (Complex.Abs(df) < 1e-14) break;   // 导数过小，避免除零

            Complex delta = f / df;
            theta -= delta;

            if (Complex.Abs(delta) < tolerance)
                return theta;
        }
        return theta; // 返回近似解
    }

    public const double RootTolerance = 1e-9;

    public static bool IsRoot(Complex theta, double alpha)
    {
        Complex f = Equation(theta, alpha);
        return !double.IsNaN(f.Real) && !double.IsNaN(f.Imaginary)
               && Complex.Abs(f) < RootTolerance;
    }

    // -----------------------------------------------------------
    // 方便调用的方法：输入 α (弧度)，返回【真正收敛】的解列表
    // -----------------------------------------------------------
    public static List<Complex> FindSolutions(double alpha, int numGuesses = 5)
    {
        var solutions = new List<Complex>();
        // 几个常见初始猜测：实轴、虚轴、45° 等
        Complex[] guesses = new Complex[]
        {
            new Complex(Math.PI / 4, 0),          // 45°
            new Complex(Math.PI / 2, 0),          // 90°
            new Complex(0, 1),                    // 纯虚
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
            if (!IsRoot(root, alpha)) continue;   // 卡住的迭代点直接丢掉（以前会当成解）
            // 去重（简单检查）
            bool isNew = true;
            foreach (var sol in solutions)
                if (Complex.Abs(root - sol) < 1e-6)
                { isNew = false; break; }
            if (isNew)
                solutions.Add(root);
        }
        return solutions;
    }

    // 只取实根；"实轴无根"时返回 false（旧写法会把卡住点当实根返回）
    public static bool TryFindRealSolution(double alpha, out double theta)
    {
        foreach (var z in FindSolutions(alpha))
            if (Mathf.Abs((float)z.Imaginary) < 1e-6f)
            {
                theta = (float)z.Real;
                return true;
            }
        theta = 0.0;
        return false;
    }

    // -----------------------------------------------------------
    // 实数解：F(theta) 在实轴上求根
    //   d2 小时（实测 d2 <= 9.4 度）方程【只有实数解】，复数牛顿法一个都找不到
    //   ⇒ 必须单独扫实轴。
    //   ★ 两个坑（都实测踩过）：
    //     1) 固定步长扫 [0,pi] 会漏根：d2 小时根挤在 theta 极小处
    //        （d2=1° 时根 ~0.135 rad，但 F 在 1e-4~1e-2 之间已经剧烈变化）
    //     2) 用对数/几何网格才抓得住：F 在 theta -> 0 是 ~1/theta^2 型
    //   ⇒ 这里在 (0, pi/2] 上用几何网格 r^i，再用二分细化；解成对 (theta, pi-theta)。
    // -----------------------------------------------------------
    public static List<double> FindRealSolutions(double alpha, int scan = 600, int refine = 60)
    {
        var found = new List<double>();
        double hi = Math.PI / 2.0;
        double lo = 1e-10;

        // 几何网格：t_i = hi * r^i ，r 由点数与范围定
        double r = Math.Pow(lo / hi, 1.0 / scan);
        double prevT = hi, prevF = RealValue(hi, alpha);

        for (int i = 1; i <= scan; i++)
        {
            double t = hi * Math.Pow(r, i);
            double f = RealValue(t, alpha);
            if (IsFinite(prevF) && IsFinite(f) && prevF * f < 0.0)
            {
                // 在 [t, prevT] 上二分
                double a = t, b = prevT, fa = f, fb = prevF;
                for (int k = 0; k < refine; k++)
                {
                    double m = 0.5 * (a + b);
                    double fm = RealValue(m, alpha);
                    if (!IsFinite(fm)) break;
                    if (fa * fm <= 0.0) { b = m; fb = fm; } else { a = m; fa = fm; }
                }
                double root = 0.5 * (a + b);
                if (root > 0 && root < Math.PI) AddUnique(found, root);
            }
            prevT = t; prevF = f;
        }

        // 对称解：theta 与 pi - theta 成对（实测恒成立），补上镜像支
        int n0 = found.Count;
        for (int i = 0; i < n0; i++)
        {
            double mir = Math.PI - found[i];
            if (mir > 0 && mir < Math.PI) AddUnique(found, mir);
        }
        return found;
    }

    /// <summary>实数解 + 复数解合并（实轴上有解时优先给实数解，并保留复数解以便对照）</summary>
    public static List<Complex> FindAllSolutions(double alpha)
    {
        var reals = FindRealSolutions(alpha);
        var all = new List<Complex>();
        foreach (var r in reals) all.Add(new Complex(r, 0.0));
        foreach (var z in FindSolutions(alpha))
        {
            bool dup = false;
            foreach (var o in all) if (Complex.Abs(o - z) < 1e-6) dup = true;
            if (!dup) all.Add(z);
        }
        return all;
    }

    /// <summary>
    /// 把根折成锥角，返回 (angle, how)：
    ///   how = 'r' 实数根，'c' 复数根，'0' 未找到
    /// 折法：phi -> |phi|，若 &gt; pi/2 取 pi - |phi|（等价于恒取 180 - phi 里落在 (0,90] 的那个）
    /// </summary>
    public static (double angle, char how) ConeAngleFromRoots(double alpha)
    {
        double best = -1.0;
        char how = '0';

        // 实数解只在 alpha 是实数时才有意义
        if (Math.Abs(alpha) <= 1e9)
        {
            foreach (var r in FindRealSolutions(alpha))
            {
                double a = FoldToQuadrant(Math.Abs(r));
                if (a > best) { best = a; how = 'r'; }
            }
        }
        foreach (var z in FindSolutions(alpha))
        {
            double a = FoldToQuadrant(Math.Abs(z.Phase));
            if (a > best) { best = a; how = 'c'; }
        }
        return (best < 0 ? 0.0 : best, how);
    }

    // -----------------------------------------------------------
    // 复数 alpha 版本：d2 是复数时用这一套（实轴扫描失效，只走复数牛顿 + 相位折叠）
    // -----------------------------------------------------------
    public static Complex NewtonSolveC(Complex initialGuess, Complex alpha,
                                       int maxIter = 200, double tolerance = 1e-12)
    {
        Complex theta = initialGuess;
        for (int k = 0; k < maxIter; k++)
        {
            Complex f = Equation(theta, alpha);
            Complex df = (Equation(theta + 1e-8, alpha) - Equation(theta - 1e-8, alpha)) / (2e-8);
            if (Complex.Abs(df) < 1e-14) break;
            Complex delta = f / df;
            theta -= delta;
            if (Complex.Abs(delta) < tolerance) return theta;
        }
        return theta;
    }

    public static List<Complex> FindSolutionsC(Complex alpha)
    {
        var solutions = new List<Complex>();
        var guesses = new Complex[]
        {
            new Complex(Math.PI / 4, 0), new Complex(Math.PI / 2, 0),
            new Complex(0, 1), new Complex(0, -1),
            new Complex(Math.PI / 4, 1), new Complex(Math.PI / 4, -1),
            new Complex(-Math.PI / 4, 0), new Complex(-Math.PI / 4, 1),
            new Complex(Math.PI / 2, 0.5), new Complex(Math.PI / 2, -0.5),
            new Complex(1.2, 0.3), new Complex(0.5, 0.8),
        };
        foreach (var g in guesses)
        {
            var root = NewtonSolveC(g, alpha);
            if (double.IsNaN(root.Real) || double.IsNaN(root.Imaginary)) continue;
            if (Complex.Abs(Equation(root, alpha)) > 1e-7) continue;
            bool dup = false;
            foreach (var o in solutions) if (Complex.Abs(o - root) < 1e-6) dup = true;
            if (!dup) solutions.Add(root);
        }
        return solutions;
    }

    /// <summary>复数 alpha 的锥角：先延拓跟踪根，再对相位折到 (0,90] 取最大。</summary>
    public static (double angle, int nRoots) ConeAngleFromRootsC(Complex alpha)
    {
        var sols = FindSolutionsC(alpha);
        double best = -1.0;
        foreach (var z in sols)
        {
            double a = FoldToQuadrant(Math.Abs(z.Phase));
            if (a > best) best = a;
        }
        return (best < 0 ? 0.0 : best, sols.Count);
    }

    // -----------------------------------------------------------
    // 延拓（continuation）求解：盲猜初值在复数 alpha 上找不到根（实测 0 解），
    // 改从"已知有解"的锚点沿参数路径连续跟踪：
    //   alpha0 = 44.7135272767 度（实数，已知 3 个复根）
    //   分段线性走到目标 alpha，每步用上一步的解当初值，并做一次牛顿抛光。
    // -----------------------------------------------------------
    public static List<Complex> FindSolutionsByContinuation(Complex alpha, int steps = 400)
    {
        Complex alpha0 = new Complex(44.7135272767 * Math.PI / 180.0, 0.0);
        var seeds = new List<Complex>();
        foreach (var z in FindSolutions(alpha0.Real)) seeds.Add(z);

        var cur = seeds;
        for (int k = 1; k <= steps; k++)
        {
            double t = (double)k / steps;
            Complex a = alpha0 * (1.0 - t) + alpha * t;
            var next = new List<Complex>();
            foreach (var s in cur)
            {
                var r = NewtonSolveC(s, a, 60, 1e-13);
                if (double.IsNaN(r.Real) || double.IsNaN(r.Imaginary)) continue;
                if (Complex.Abs(Equation(r, a)) > 1e-6) continue;
                bool dup = false;
                foreach (var o in next) if (Complex.Abs(o - r) < 1e-7) dup = true;
                if (!dup) next.Add(r);
            }
            if (next.Count == 0) { cur = next; break; }
            cur = next;
        }
        return cur;
    }

    /// <summary>延拓版锥角。返回 (angle, nRoots)；nRoots=0 表示路径断裂。</summary>
    public static (double angle, int nRoots) ConeAngleByContinuation(Complex alpha, int steps = 400)
    {
        var sols = FindSolutionsByContinuation(alpha, steps);
        double best = -1.0;
        foreach (var z in sols)
        {
            double a = FoldToQuadrant(Math.Abs(z.Phase));
            if (a > best) best = a;
        }
        return (best < 0 ? 0.0 : best, sols.Count);
    }

    // -----------------------------------------------------------
    // 统一入口：d2 取任意复数都用这个。级联顺序（每一步都实测过为什么需要）：
    //   (1) alpha 实数 && 实数支有解  -> 实数支      'r'
    //       实测：d2 < 9.84 度时【只有】实数解，复数支一个根都没有；
    //             而且实数根不在复数根的延拓路径上（是两个解族）
    //   (2) 延拓支                   -> 复数支      'c' / 'C'
    //       实测：复数 alpha 上盲猜初值的牛顿法返回 0 解，只有延拓能稳定找到
    //   (3) 实数轴兜底（取 Re(alpha)）  -> 数值支     'R'
    //       实测：延拓在 alpha 小的时候会整段丢失（路径断裂），此时实数轴仍有根
    //   (4) 复数牛顿兜底                            '0' = 确实无解
    // -----------------------------------------------------------
    public static (double angle, char how) ConeAngleAny(Complex alpha)
    {
        double best = -1.0;
        char how = '0';
        bool alphaReal = Math.Abs(alpha.Imaginary) < 1e-12;

        // (1) 实数支
        if (alphaReal)
        {
            foreach (var r in FindRealSolutions(alpha.Real))
            {
                double a = FoldToQuadrant(Math.Abs(r));
                if (a > best) { best = a; how = 'r'; }
            }
        }

        // (2) 延拓支
        var cont = FindSolutionsByContinuation(alpha);
        foreach (var z in cont)
        {
            double a = FoldToQuadrant(Math.Abs(z.Phase));
            if (a > best) { best = a; how = alphaReal ? 'c' : 'C'; }
        }

        // (3) 实数轴兜底
        if (best < 0)
        {
            foreach (var r in FindRealSolutions(alpha.Real))
            {
                double a = FoldToQuadrant(Math.Abs(r));
                if (a > best) { best = a; how = 'R'; }
            }
        }

        // (4) 复数牛顿兜底
        if (best < 0)
        {
            foreach (var z in FindSolutionsC(alpha))
            {
                double a = FoldToQuadrant(Math.Abs(z.Phase));
                if (a > best) { best = a; how = 'N'; }
            }
        }
        return (best < 0 ? 0.0 : best, how);
    }

    /// <summary>主根（|Phase| 最小的那个）—— 供需要单个根的调用方使用。</summary>
    public static Complex PrincipalRoot(Complex alpha)
    {
        var cont = FindSolutionsByContinuation(alpha);
        if (cont.Count == 0) cont = FindSolutionsC(alpha);
        Complex best = Complex.Zero;
        double bestAbs = double.MaxValue;
        foreach (var z in cont)
        {
            double ap = Math.Abs(z.Phase);
            if (ap < bestAbs) { bestAbs = ap; best = z; }
        }
        return best;
    }

    /// <summary>
    /// 网格播种求解（三级细化，够快）：粗网格找候选 -> 邻域细化 -> 牛顿抛光。
    /// 用于判定"到底有没有解"——盲猜初值的牛顿法会漏，延拓会断，这个不会。
    /// 说明：不能用"局部极小"当种子，|F| 的谷可能不是根（实测 (0,±1) 处 min|F|=3.27 却无根）。
    /// </summary>
    public static List<Complex> FindSolutionsGrid(Complex alpha,
                                                  double xr = 3.2, double yr = 2.0)
    {
        var sols = new List<Complex>();
        var cands = new List<Complex>();

        double coarse = 0.25, fine = 0.05;
        for (double xt = -xr; xt <= xr; xt += coarse)
            for (double yt = -yr; yt <= yr; yt += coarse)
            {
                var t = new Complex(xt, yt);
                double f = Complex.Abs(Equation(t, alpha));
                if (double.IsNaN(f) || double.IsInfinity(f)) continue;
                if (f < 5.0) cands.Add(t);       // 宽阈值：宁可多选候选
            }

        foreach (var c in cands)
        {
            for (double xt = c.Real - coarse; xt <= c.Real + coarse; xt += fine)
                for (double yt = c.Imaginary - coarse; yt <= c.Imaginary + coarse; yt += fine)
                {
                    var t0 = new Complex(xt, yt);
                    var r = NewtonSolveC(t0, alpha, 80, 1e-14);
                    if (double.IsNaN(r.Real) || double.IsNaN(r.Imaginary)) continue;
                    if (Complex.Abs(Equation(r, alpha)) > 1e-9) continue;
                    bool dup = false;
                    foreach (var o in sols) if (Complex.Abs(o - r) < 1e-6) dup = true;
                    if (!dup) sols.Add(r);
                }
        }
        return sols;
    }

    /// <summary>可行域判定：alpha 处是否存在解，以及折后锥角。</summary>
    public static (bool solvable, double angle, int nRoots) ProbeDomain(Complex alpha)
    {
        var sols = FindSolutionsGrid(alpha);
        if (sols.Count == 0)
        {
            var c = FindSolutionsByContinuation(alpha);
            foreach (var z in c) sols.Add(z);
        }
        if (sols.Count == 0) return (false, 0.0, 0);
        double best = -1.0;
        foreach (var z in sols)
        {
            double a = FoldToQuadrant(Math.Abs(z.Phase));
            if (a > best) best = a;
        }
        return (true, best < 0 ? 0.0 : best, sols.Count);
    }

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

    static double Bisect(double a, double b, double alpha)
    {
        double fa = RealValue(a, alpha);
        for (int i = 0; i < 200; i++)
        {
            double m = 0.5 * (a + b);
            double fm = RealValue(m, alpha);
            if (!IsFinite(fm)) { b = m; continue; }
            if (fa * fm > 0.0) { a = m; fa = fm; } else b = m;
            if (Math.Abs(b - a) < 1e-15) break;
        }
        return 0.5 * (a + b);
    }
}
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