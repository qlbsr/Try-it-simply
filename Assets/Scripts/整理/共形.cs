using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public class gxm : MonoBehaviour
{
    public Complex nth4_sign(Vector3 world_point, Vector3 C, Vector3 v3, float d2, float rp, int sign = 0)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;

        // 1. 减去圆心，转到局部坐标
        Vector3 rel = world_point - C;

        // 2. 把主轴 v3 旋转到标准 Z 轴
        Vector3 axis = v3.sqrMagnitude > 1e-12f ? v3.normalized : Vector3.forward;
        Quaternion q = Quaternion.FromToRotation(axis, Vector3.forward);
        Vector3 local = q * rel;

        // 3. 提取局部极坐标
        float rs = Mathf.Sqrt(local.x * local.x + local.y * local.y); // 径向距离
        float zs = local.z;                                           // 沿轴高度（带符号）
        float phis = Mathf.Atan2(local.y, local.x);                   // 真实极角
        if (phis < 0) phis += 2 * Mathf.PI;

        // 4. 模长与径向幂律
        float r = Mathf.Sqrt(rs * rs + zs * zs);
        float sin_d2 = Mathf.Sin(d2Rad);
        float Rs = Mathf.Pow(r / rp, 1.0f / sin_d2);

        // 5. 处理上下锥
        int actual_sign = (sign != 0) ? sign : (zs >= 0 ? 1 : -1);

        float thetas = phis;
        if (actual_sign < 0)
        {
            thetas += Mathf.PI; // 下锥的相位偏转 π
        }

        // 6. 归一化相位并合成复数
        while (thetas < 0) thetas += 2 * Mathf.PI;
        while (thetas >= 2 * Mathf.PI) thetas -= 2 * Mathf.PI;

        return new Complex(Rs * Mathf.Cos(thetas), Rs * Mathf.Sin(thetas));
    }
    public Vector3 th4_sign(Vector2 uvs, Vector3 C, Vector3 v3, float rp, float d2, int sign)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;

        // 1. 从复数提取模长与相位
        float Rs = Mathf.Sqrt(uvs.x * uvs.x + uvs.y * uvs.y);
        float thetas = Mathf.Atan2(uvs.y, uvs.x);
        if (thetas < 0) thetas += 2 * Mathf.PI;

        // 2. 逆径向幂律
        float r = rp * Mathf.Pow(Rs, Mathf.Sin(d2Rad));

        // 3. 逆相位偏置
        float phis = thetas;
        if (sign < 0)
        {
            phis -= Mathf.PI;
        }
        while (phis < 0) phis += 2 * Mathf.PI;
        while (phis >= 2 * Mathf.PI) phis -= 2 * Mathf.PI;

        // 4. 计算局部坐标系下的径向和高度
        float rs = r * Mathf.Sin(d2Rad);
        float zs = (sign >= 0) ? (r * Mathf.Cos(d2Rad)) : (-r * Mathf.Cos(d2Rad));

        // 5. 组合回局部 3D 向量
        Vector3 local = new Vector3(rs * Mathf.Cos(phis), rs * Mathf.Sin(phis), zs);

        // 6. ★ 逆旋转回世界坐标系并加回圆心
        Vector3 axis = v3.sqrMagnitude > 1e-12f ? v3.normalized : Vector3.forward;
        Quaternion q = Quaternion.FromToRotation(axis, Vector3.forward);
        Quaternion qInv = Quaternion.Inverse(q);

        Vector3 world_point = (qInv * local) + C;

        return world_point;
    }

    public static void ComputeEllipseParams(
    double c2, double yH, double theta2,
    out double k, out double a_ell, out double c3)
    {
        double g = Math.Cos(theta2);
        double p = c2 * c2 + yH * yH;
        double q = c2 * yH;

        double pg = p - q * g;
        double S2 = pg * pg - 3.0 * q * q * (1.0 - g * g);
        double S = Math.Sqrt(Math.Max(0.0, S2));

        double denom = pg + S;
        if (denom < 1e-12)
        {
            // 退化：椭圆塌缩
            k = 0.0;
            a_ell = Math.Sqrt(Math.Max(0.0, pg / 6.0));
            c3 = 2.0 * Math.PI * a_ell;   // k=0 时 E(0)=π/2，4a·E=2πa
            return;
        }

        double k2 = 2.0 * S / denom;
        if (k2 < 0.0) k2 = 0.0;
        if (k2 > 1.0 - 1e-12) k2 = 1.0 - 1e-12;
        k = Math.Sqrt(k2);

        a_ell = Math.Sqrt(Math.Max(0.0, denom / 6.0));

        double Efull = Carlsonfk.E(k);          // 完全第二类椭圆积分
        c3 = 4.0 * a_ell * Efull;              // 椭圆周长，和 k 同源
    }

    public static double SolveTFromE(double target, double k)
    {
        double Efull = Carlsonfk.E(k);
        double periodE = 4.0 * Efull;

        target = target % periodE;
        if (target < 0) target += periodE;

        double lo = 0.0, hi = 2.0 * Math.PI;
        for (int iter = 0; iter < 80; iter++)
        {
            double mid = 0.5 * (lo + hi);
            double Emid = Carlsonfk.EInc(mid, k);
            if (Emid < target) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    // 新 SolveT：直接用 c2/a_ell
    public static double SolveTParametric(double c2, double a_ell, double k)
    {
        double target = Math.Min(c2 / a_ell, 4.0 * Carlsonfk.E(k));
        return SolveTFromE(target, k);
    }






    public static Vector2[] MapDoubleConeToLeafWorldY(
    List<Vector3> points, Vector3 C, float d2, float rp, Vector3 v3)
    {
        d2 = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2);
        float R = rp * Mathf.Sin(d2);
        float r = 0.5f * R;
        float H = Mathf.PI * R;

        Vector2[] uvs = new Vector2[points.Count];

        float theta2 = 0f;
        foreach (var z in ComplexAngleSolver.FindAllSolutions(d2))
        {
            float a2 = Mathf.Abs((float)ComplexToAngle.Jd2ToAngleRadius(z).angle);
            if (a2 > Mathf.PI / 2f) a2 = Mathf.PI - a2;
            if (a2 > theta2) theta2 = a2;
        }

        Vector3 ax = v3.normalized;

        for (int i = 0; i < points.Count; i++)
        {

            Vector3[] v = sjyzc.th2(theta2, points[i].y);
            if (v == null || v.Length < 2) { uvs[i] = Vector2.zero; continue; }

            float h1 = Vector3.Distance(v[0], v[1]);
            if (h1 < 1e-9f) { uvs[i] = Vector2.zero; continue; }

            Vector3 u2 = (v[0] - v[1]).normalized;
            Quaternion q = Quaternion.FromToRotation(ax, u2);

            Vector3 v_ = q * points[i];                     // ★ 不乘 y
            float c2 = v_.magnitude;                  // = |rel|

            double yH = H;                            // ★ 不乘 y
            double k, a_ell, c3;
            Vector3 Cl = new Vector3(0, (float)yH, 0);
            double g_actual = Math.Abs(Vector3.Dot(v_.normalized, Cl.normalized));
            double theta2_point = Math.Acos(Math.Min(1.0, g_actual));


            ComputeEllipseParams(c2, yH, theta2_point, out k, out a_ell, out c3);
            if (double.IsNaN(k) || k < 0 || k > 1.0 - 1e-9) { uvs[i] = Vector2.zero; continue; }

            double Efull = Carlsonfk.E(k);
            double periodE = 4.0 * Efull;
            double u = Math.Min(periodE, Math.Max(0.0, c2 / a_ell));
            double t = SolveTFromE(u, k);
            if (double.IsNaN(t) || double.IsInfinity(t)) { uvs[i] = Vector2.zero; continue; }

            float Rs = Mathf.Pow(c2 / rp, 1.0f / Mathf.Sin(d2));   // ★ 与 nth4 一致
            if (float.IsNaN(Rs) || float.IsInfinity(Rs)) { uvs[i] = Vector2.zero; continue; }

            uvs[i] = new Vector2(Rs * Mathf.Cos((float)t), Rs * Mathf.Sin((float)t));
        }
        return uvs;
    }












    public static hdck hdhss(float[] floats, float threshold = 1e-6f)
    {
        var result = new hdck();

        if (floats == null || floats.Length == 0)
        {
            result.windows = new[] { Vector3.zero };
            result.sign = 0;
            return result;
        }

        if (floats.Length < 3)
        {
            var padded = new float[3];
            Array.Copy(floats, padded, floats.Length);
            floats = padded;
        }

        // 1. 生成三维数据（按 xyz, yzw 滑动窗口）
        int nWin = floats.Length - 2;
        var wins = new Vector3[nWin];
        for (int i = 0; i < nWin; i++)
        {
            wins[i] = new Vector3(floats[i], floats[i + 1], floats[i + 2]);
        }
        result.windows = wins;

        // 2. ★ 符号仅由最后一个数字决定，作用于全部窗口
        float lastVal = floats[floats.Length - 1];
        result.sign = (lastVal > threshold) ? 1 : (lastVal < -threshold) ? -1 : 0;

        return result;
    }







}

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










public struct hdck
{
    public Vector3[] windows;   // 滑动窗口生成的 3D 点（或单个 3D 点）
    public int sign;            // 仅由最后一个数字决定（-1, 0, +1）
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

public static class SolveTauA
{
    public struct Result
    {
        public double[] yA;
        public double[] f;
        public double[] lambdaMod;
        public int validCount;
    }

    /// <summary>
    /// 用私有 x1s, x2s 构造 τ_1, τ_2，解 τ_a 使 |λ| = 1
    /// </summary>
    public static Result Solve(mxl m)
    {
        int n = m.m1s.Length;
        double T = 1.0; // ★ 固定为 1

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

            // ★ 因为 T = 1，这里等价于 disc = D2 - dx * dx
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