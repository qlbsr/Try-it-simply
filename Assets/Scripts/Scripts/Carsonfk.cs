using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;

public static class Carlsonfk
{
    public const double ERRTOL_RF = 0.0025;
    public const double ERRTOL_RD = 0.0015;
    // ================================================================
    //  常量
    // ================================================================
    private const double Epsilon = 2.220446049250313e-16;  // double 机器精度

    // ================================================================
    //  K(k) = R_F(0, 1 - k², 1)
    // ================================================================
    public static Complex K(Complex k)
    {
        return RF(Complex.Zero, Complex.One - k * k, Complex.One);
    }

    // ================================================================
    //  复数域 R_F(x, y, z) —— Carlson 1995 算法（含 μ 修正）
    // ================================================================

    public static Complex RF(Complex x, Complex y, Complex z)
    {
        // ---- 输入合法性 ----
        if (double.IsNaN(x.Real) || double.IsNaN(x.Imaginary) ||
            double.IsNaN(y.Real) || double.IsNaN(y.Imaginary) ||
            double.IsNaN(z.Real) || double.IsNaN(z.Imaginary))
            return Complex.Zero;

        Complex A0 = (x + y + z) / 3.0;
        Complex A = A0;

        double maxDev = Math.Max(
            Math.Max((A0 - x).Magnitude, (A0 - y).Magnitude),
            (A0 - z).Magnitude);

        if (double.IsNaN(maxDev) || double.IsInfinity(maxDev) || maxDev > 1e100)
            return Complex.Zero;

        double Q = Math.Pow(Epsilon / 4.0, -1.0 / 6.0) * maxDev;

        int i;
        for (i = 0; i < 300; i++)   // ← 300 改 1000
        {
            Complex sx = Complex.Sqrt(x);
            Complex sy = Complex.Sqrt(y);
            Complex sz = Complex.Sqrt(z);

            Complex lambda = sx * sy + sy * sz + sz * sx;
            Complex e = sx * sy * sz;

            Complex mu = Complex.Zero;
            if (A != Complex.Zero && e != Complex.Zero)
            {
                Complex ratio = lambda / (A * e);
                if (ratio.Real < 0)
                    mu = 2.0 * e * (A / A.Magnitude);
            }

            A = (A + lambda + mu) / 4.0;
            x = (x + lambda + mu) / 4.0;
            y = (y + lambda + mu) / 4.0;
            z = (z + lambda + mu) / 4.0;

            Q /= 4.0;
            if (Q < A.Magnitude) break;
        }

        // ★ 不抛异常，返回近似
        if (i == 300)
        {
            if (A.Magnitude < 1e-300) return Complex.Zero;
            return 1.0 / Complex.Sqrt(A);
        }

        // ---- 收敛后的泰勒展开 ----
        Complex X = (A0 - x) / A;
        Complex Y = (A0 - y) / A;
        Complex Z = (A0 - z) / A;

        Complex E2 = X * Y - Z * Z;
        Complex E3 = X * Y * Z;
        return (1 + E2 * (E2 / 24 - E3 * 3.0 / 44 - 0.1) + E3 / 14)
               / Complex.Sqrt(A);
    }
    // ================================================================
    //  复数域 R_D(x, y, z) —— Carlson 1995 算法（含 μ 修正）
    // ================================================================
    public static Complex RD(Complex x, Complex y, Complex z)
    {
        // ---- 定义域检查 ----
        if (x == Complex.Zero && y == Complex.Zero)
            throw new ArgumentException("RD: x 和 y 不能同时为零");
        if (z == Complex.Zero)
            throw new ArgumentException("RD: z 不能为零");

        // ---- 对称性：RD 对 x,y 对称 ----
        if (x == z) Swap(ref x, ref y);

        // ---- 退化情形 ----
        if (y == z)
        {
            if (x == y)
                return 1.0 / (x * Complex.Sqrt(x));

            if (x == Complex.Zero)
                return 3.0 * Math.PI / (4.0 * y * Complex.Sqrt(y));
            // 其余情况走主迭代
        }

        Complex x0 = x, y0 = y, z0 = z;

        Complex An = (x + y + 3.0 * z) / 5.0;
        Complex A0 = An;

        double maxDev = Math.Max(
            Math.Max((An - x).Magnitude, (An - y).Magnitude),
            (An - z).Magnitude);
        double Q = Math.Pow(Epsilon / 4.0, -1.0 / 8.0) * maxDev * 1.2;

        double fn = 1.0;
        Complex RD_sum = Complex.Zero;

        int i;
        for (i = 0; i < 300; i++)
        {
            Complex sx = Complex.Sqrt(x);
            Complex sy = Complex.Sqrt(y);
            Complex sz = Complex.Sqrt(z);

            Complex lambda = sx * sy + sy * sz + sz * sx;
            Complex e = sx * sy * sz;

            // ---- μ 修正 ----
            Complex mu = Complex.Zero;
            if (An != Complex.Zero && e != Complex.Zero)
            {
                Complex ratio = lambda / (An * e);
                if (ratio.Real < 0)
                    mu = 2.0 * e * (An / An.Magnitude);
            }

            RD_sum += fn / (sz * (z + lambda + mu));

            An = (An + lambda + mu) / 4.0;
            x = (x + lambda + mu) / 4.0;
            y = (y + lambda + mu) / 4.0;
            z = (z + lambda + mu) / 4.0;

            fn /= 4.0;
            Q /= 4.0;

            if (Q < An.Magnitude) break;
        }
        if (i == 300)
        {
            if (An.Magnitude < 1e-300) return Complex.Zero;
            // 用 1/(z^1.5) 做粗略近似
            return 1.0 / (z0 * Complex.Sqrt(z0));
        }

        // ---- 11 阶泰勒展开（用原始 x0,y0,z0）----
        Complex X = fn * (A0 - x0) / An;
        Complex Y = fn * (A0 - y0) / An;
        Complex Z = -(X + Y) / 3.0;

        Complex E2 = X * Y - 6.0 * Z * Z;
        Complex E3 = (3.0 * X * Y - 8.0 * Z * Z) * Z;
        Complex E4 = 3.0 * (X * Y - Z * Z) * Z * Z;
        Complex E5 = X * Y * Z * Z * Z;

        Complex result = fn * Complex.Pow(An, -3.0 / 2.0) *
            (1.0
             - 3.0 * E2 / 14.0
             + E3 / 6.0
             + 9.0 * E2 * E2 / 88.0
             - 3.0 * E4 / 22.0
             - 9.0 * E2 * E3 / 52.0
             + 3.0 * E5 / 26.0
             - E2 * E2 * E2 / 16.0
             + 3.0 * E3 * E3 / 40.0
             + 3.0 * E2 * E4 / 20.0
             + 45.0 * E2 * E2 * E3 / 272.0
             - 9.0 * (E3 * E4 + E2 * E5) / 68.0);

        result += 3.0 * RD_sum;
        return result;
    }

    // ================================================================
    //  E(k) = R_F(0, 1-k², 1) - (k²/3) · R_D(0, 1-k², 1)
    // ================================================================

    public static Complex E(Complex k)
    {
        Complex k2 = k * k;
        Complex oneMinusK2 = Complex.One - k2;

        // ★ k = ±1 时 1-k² = 0，直接用极限值 E(1) = 1
        if (oneMinusK2.Magnitude < 1e-12)
            return Complex.One;

        return RF(Complex.Zero, oneMinusK2, Complex.One)
             - k2 / 3.0 * RD(Complex.Zero, oneMinusK2, Complex.One);
    }
    // ================================================================
    //  R_D(0, 1-k², 1) = 3/k² · (K - E)
    //  [FIX] k = 0 时返回极限 3π/4，避免 0/0
    // ================================================================
    public static Complex RD1z(Complex k)
    {
        if (k.Magnitude < 1e-10) return 3.0 * Math.PI / 4.0;
        return (3.0 / (k * k)) * (K(k) - E(k));
    }
    // ================================================================
    //  R_D(0, 1, 1-k²)  —— 直接调用 RD，避免复杂的代数关系
    //  [FIX] 原公式 (3E/(1-k²) - RD1z) 不鲁棒，改为直接调用
    // ================================================================
    public static Complex RDz1(Complex k)
    {
        return RD(Complex.Zero, Complex.One, Complex.One - k * k);
    }
    //return K(k) - 1.0 / 3.0 * k* k *RD(Complex.Zero, 1 - k * k, Complex.One);
    //return 1.0/3.0(1.0-k*K)[RD(0,1-k*k,1)+RD[0,1,1-k*K]] k=0?
    // K(k)=RD(0,1-k*k,1)+1/3(1-k*k)RD(0,1,1-k*k)


    // ================================================================
    //  dK/dk = [E - (1-k²)K] / [k(1-k²)]
    //  [FIX] k = 0 → 0；k = ±1 → 无穷
    // ================================================================
    public static Complex DK(Complex k)
    {
        if (k.Magnitude < 1e-10)
            return Complex.Zero;
        if (Complex.Abs(Complex.One - k * k) < 1e-12)
            return new Complex(double.PositiveInfinity, 0.0);   // 实部无穷，虚部 0

        return (E(k) - (1 - k * k) * K(k)) / (k * (1 - k * k));
    }

    // ================================================================
    //  反解 K(k) = aot（牛顿法 + 解析导数）
    //  [FIX] 移除未定义的 DDK/SchwarzianK；改用 DK
    //  [FIX] 智能初值，避免 k=0 的 DK=0 奇点
    //  [FIX] 保留负数保护（对纯实数 aot 语义正确）
    // ================================================================
    public static Complex NK(Complex aot)
    {
        // ---- 负数保护（仅对纯实数 aot 有意义）----
        if (Math.Abs(aot.Imaginary) < 1e-14 && aot.Real < 0)
        {
            aot = -aot;
            Debug.Log("NK: aot 实部为负，已取相反数");
        }

        // ---- 智能初值 ----
        double aMag = aot.Magnitude;
        Complex k;
        if (aMag <= Math.PI / 2 + 1e-12)
            k = Complex.Zero;
        else if (aMag < 2.5)
            k = new Complex(0.5, 0.0);
        else
        {
            // K(k) ~ ln(4/√(1-k²))，粗略反解
            double kk = 1.0 - 16.0 * Math.Exp(-2.0 * aMag);
            k = Complex.Sqrt(Math.Max(kk, 0.0));
        }

        // ---- 牛顿迭代 ----
        for (int i = 0; i < 200; i++)
        {
            Complex f = K(k) - aot;
            if (f.Magnitude < 1e-13) return k;

            Complex df = DK(k);

            // 导数奇异（k=0 或 k=±1），用二阶泰勒跳一次
            if (df.Magnitude < 1e-14)
            {
                Complex delta = aot - Math.PI / 2.0;
                k = Complex.Sqrt(delta * 8.0 / Math.PI);
                continue;
            }

            Complex step = f / df;
            double s = step.Magnitude;
            if (s > 0.3) step *= 0.3 / s;

            k -= step;
            if (step.Magnitude < 1e-14) return k;
        }

        Debug.LogWarning("NK: 未在 200 次内收敛");
        return k;
    }

    // ================================================================
    //  辅助：交换两个 Complex
    // ================================================================
    private static void Swap(ref Complex a, ref Complex b)
    {
        Complex t = a;
        a = b;
        b = t;
    }
    public static void JacobiSNCNDN(Complex u, Complex m,
                                out Complex sn, out Complex cn, out Complex dn)
    {
        // ---- m = 1 特例：解析式 sn = tanh(u), cn = dn = sech(u) ----
        if (Complex.Abs(m - Complex.One) < 1e-15)
        {
            Complex th = Complex.Tanh(u);
            Complex sech = 1.0 / Complex.Cosh(u);
            sn = th;
            cn = sech;
            dn = sech;
            return;
        }

        // ---- 递归迭代化，加深度上限 ----
        const int MaxDepth = 60;
        const double SmallM = 1e-12;

        // 保存每层的 k1，用于反向变换
        var k1Stack = new System.Collections.Generic.List<Complex>(MaxDepth);
        Complex uCur = u;
        Complex mCur = m;

        int depth = 0;
        while (Complex.Abs(mCur) >= SmallM && depth < MaxDepth)
        {
            Complex s = Complex.Sqrt(1.0 - mCur);
            Complex k1 = (1.0 - s) / (1.0 + s);
            k1Stack.Add(k1);

            uCur = uCur / (1.0 + k1);
            mCur = k1 * k1;
            depth++;
        }

        if (depth == MaxDepth)
            throw new Exception("JacobiSNCNDN: Landen 变换未收敛");

        // ---- 最内层：小 m 泰勒展开 ----
        Complex sinu = Complex.Sin(uCur);
        Complex cosu = Complex.Cos(uCur);

        Complex snC = sinu + mCur / 4.0 * (sinu * cosu - uCur) * cosu;
        Complex cnC = cosu + mCur / 4.0 * (-sinu * cosu + uCur) * sinu;
        Complex dnC = 1.0 + mCur / 4.0 * (cosu * cosu - sinu * sinu - 1.0);

        // ---- 反向递推 ----
        for (int i = k1Stack.Count - 1; i >= 0; i--)
        {
            Complex k1 = k1Stack[i];
            Complex denom = 1.0 + k1 * snC * snC;

            // 除零保护：sn1 落在极点附近时 denom 可能为零
            if (denom.Magnitude < 1e-300)
            {
                snC = new Complex(double.PositiveInfinity, 0);
                cnC = new Complex(double.PositiveInfinity, 0);
                dnC = new Complex(double.PositiveInfinity, 0);
                continue;
            }

            Complex snNew = (1.0 + k1) * snC / denom;
            Complex cnNew = cnC * dnC / denom;
            Complex dnNew = (dnC * dnC - (1.0 - k1)) / (1.0 + k1 - dnC * dnC);

            snC = snNew;
            cnC = cnNew;
            dnC = dnNew;
        }

        sn = snC;
        cn = cnC;
        dn = dnC;
    }
    /// <summary>实数 sn(u,k) = sin(Am(u,k))</summary>
    public static double Sn(double u, double k)
    {
        return Math.Sin(Am(u, k));
    }

    /// <summary>实数 cn(u,k) = cos(Am(u,k))</summary>
    public static double Cn(double u, double k)
    {
        return Math.Cos(Am(u, k));
    }

    /// <summary>实数 dn(u,k) = sqrt(1 - k² sn²(u,k))</summary>
    public static double Dn(double u, double k)
    {
        double s = Sn(u, k);
        return Math.Sqrt(Math.Max(0.0, 1.0 - k * k * s * s));
    }
    /// <summary>
    /// Jacobi 振幅函数 Am(u,k)：F 的反函数，支持任意 u（周期归约）
    /// 关系：F(Am(u,k), k) = u
    /// 周期：Am(u + 2nK(k), k) = Am(u, k) + nπ
    /// </summary>
    public static double Am(double u, double k)
    {
        if (k < 1e-12) return u;

        double Kk = Carlsonfk.K(k);
        if (double.IsInfinity(Kk) || double.IsNaN(Kk) || Kk < 1e-12) return u;

        double halfPeriod = 2.0 * Kk;
        double n = Math.Floor((u + Kk) / halfPeriod);
        double uRed = u - n * halfPeriod;

        // ★ 修正：去掉 sign，用 F 单调递增统一判断
        double lo = -Math.PI / 2.0;
        double hi = Math.PI / 2.0;
        if (Math.Abs(uRed) > 1e-15)
        {
            for (int iter = 0; iter < 100; iter++)
            {
                double mid = 0.5 * (lo + hi);
                double Fv = Carlsonfk.F(mid, k);
                if (Fv < uRed) lo = mid;
                else hi = mid;
                if (hi - lo < 1e-14) break;
            }
        }
        double phi = 0.5 * (lo + hi);

        return phi + n * Math.PI;
    }
    public static double K(double k)
    {
        return Carlsonfk.K(new Complex(k, 0.0)).Real;
    }

    /// <summary>完全第二类 E(k) = R_F(0,1-k^2,1) - (k^2/3) R_D(0,1-k^2,1)</summary>
    public static double E(double k)
    {
        return Carlsonfk.E(new Complex(k, 0.0)).Real;
    }

    /// <summary>Carlson 形式, 仅 0 &lt;= phi &lt;= pi/2</summary>
    static double FRaw(double phi, double k)
    {
        double s = Math.Sin(phi), c = Math.Cos(phi);
        Complex x = new Complex(c * c, 0.0);
        Complex y = new Complex(1.0 - k * k * s * s, 0.0);
        return (s * Carlsonfk.RF(x, y, Complex.One)).Real;
    }

    /// <summary>Carlson 形式, 仅 0 &lt;= phi &lt;= pi/2</summary>
    static double ERaw(double phi, double k)
    {
        double s = Math.Sin(phi), c = Math.Cos(phi);
        Complex x = new Complex(c * c, 0.0);
        Complex y = new Complex(1.0 - k * k * s * s, 0.0);
        Complex z = Complex.One;
        Complex rf = Carlsonfk.RF(x, y, z);
        Complex rd = Carlsonfk.RD(x, y, z);
        return (s * rf - (k * k / 3.0) * s * s * s * rd).Real;
    }

    /// <summary>不完全第一类 F(phi,k)</summary>
    public static double F(double phi, double k)
    {
        if (phi < 0.0) return -F(-phi, k);
        int n = (int)Math.Floor(phi / Math.PI);
        double t = phi - n * Math.PI;                 // t in [0, pi)
        double f = (t <= Math.PI / 2.0)
                 ? FRaw(t, k)
                 : 2.0 * K(k) - FRaw(Math.PI - t, k);
        return 2.0 * n * K(k) + f;
    }

    /// <summary>不完全第二类 E(phi,k)</summary>
    public static double EInc(double phi, double k)
    {
        if (phi < 0.0) return -EInc(-phi, k);
        int n = (int)Math.Floor(phi / Math.PI);
        double t = phi - n * Math.PI;                 // t in [0, pi)
        double e = (t <= Math.PI / 2.0)
                 ? ERaw(t, k)
                 : 2.0 * E(k) - ERaw(Math.PI - t, k);
        return 2.0 * n * E(k) + e;
    }








}



