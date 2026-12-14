using System;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
public static class Map
{

    public static Vector3[] th2(double theta, double H)
    {
        double s = Math.Sin(theta), c = Math.Cos(theta);
        if (Math.Abs(s) < 1e-300) s = s >= 0 ? 1e-300 : -1e-300;
        double tanX = -H / s;
        Vector3 c2 = new Vector3((float)Math.Atan(tanX), (float)H, (float)(tanX * c));
        double tanXLow = H / s;
        Vector3 c1 = new Vector3((float)Math.Atan(tanXLow), (float)H, (float)(tanXLow * c));
        return new Vector3[] { c1, c2 };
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
}
public class v3j
{
    public Vector3 csv3;      // 原始点
    public Vector3 ysv3;      // nth4 反推点
    public Vector3 fitv3;     // 当前 fitv3（定稿时用）
    public Rpv3 rpv3;
    public float sign;
    public Vector2 mapgezb;   // 当前 UV（定稿时用）

    // u2 缓存：只依赖 rpv3.theta2/rp/d2，所有 fitv3 候选共用
    private Vector3 _u2Cache;
    private bool _u2Valid;

    private float d2Rad => rpv3.d2 * Mathf.Deg2Rad;

    public v3j(Vector3 csv3, Rpv3 rpv3, Vector3 fitv3)
    {
        this.csv3 = csv3;
        this.rpv3 = rpv3;
        this.fitv3 = fitv3;
        this.mapgezb = ComputeUV(fitv3);
        this.sign = getsign();
        this.ysv3 = nth4(rpv3.welzv3);
    }

    // ============================================================
    //  u2 缓存：只依赖 rpv3，第一次算后复用
    // ============================================================
    private Vector3 GetU2()
    {
        if (!_u2Valid)
        {
            float rp = rpv3.rp;
            float H = Mathf.PI * rp * Mathf.Sin(d2Rad);
            _u2Cache = weliz.getnewv3(rpv3.theta2, H);   // 度, H
            _u2Valid = true;
        }
        return _u2Cache;
    }

    // ============================================================
    //  ComputeUV：纯函数，给定 fitv3 轴算 UV，不改任何状态
    //  solve 搜索时用这个，试 1000+ 候选不污染 v3j
    // ============================================================
    public Vector2 ComputeUV(Vector3 fitv3Axis)
    {
        float rp = rpv3.rp;
        if (rp <= 1e-9f) return Vector2.zero;

        float H = Mathf.PI * rp * Mathf.Sin(d2Rad);

        // ★ 用传入的 fitv3Axis，不是 this.fitv3
        Vector3 u2 = GetU2();
        Vector3 v_ = Quaternion.FromToRotation(fitv3Axis, u2) * csv3;
        float c2 = v_.magnitude;
        if (c2 <= 1e-9f) return Vector2.zero;

        double yH = H;
        Vector3 Cl = new Vector3(0, (float)yH, 0);
        double theta2_point = Math.Acos(Math.Min(1.0,
            Math.Abs(Vector3.Dot(v_.normalized, Cl.normalized))));

        double k, a_ell, c3;
        Map.ComputeEllipseParams(c2, yH, theta2_point, out k, out a_ell, out c3);
        if (double.IsNaN(k) || k < 0 || k > 1.0 - 1e-9) return Vector2.zero;

        double u = Math.Min(4.0 * Carlsonfk.E(k), Math.Max(0.0, c2 / a_ell));
        double t = Map.SolveTFromE(u, k);
        if (double.IsNaN(t) || double.IsInfinity(t)) return Vector2.zero;

        float Rs = Mathf.Pow(c2 / rp, 1.0f / Mathf.Sin(d2Rad));
        if (float.IsNaN(Rs) || float.IsInfinity(Rs)) return Vector2.zero;

        return new Vector2(Rs * Mathf.Cos((float)t), Rs * Mathf.Sin((float)t));
    }

    // ============================================================
    //  map：写状态，用当前 this.fitv3 算 UV
    //  等价 ComputeUV(this.fitv3)，保留给旧调用
    // ============================================================
    public void map()
    {
        this.mapgezb = ComputeUV(this.fitv3);
    }

    // ============================================================
    //  Refresh：fitv3 改变后刷新状态（mapgezb + ysv3）
    //  sign 不重算：getsign 用 welzv3，不用 fitv3
    // ============================================================
    public void Refresh(Vector3 newFitv3)
    {
        this.fitv3 = newFitv3;
        this.mapgezb = ComputeUV(newFitv3);
        this.ysv3 = nth4(newFitv3);
    }

    // ============================================================
    //  getsign：判上下锥，用 welzv3（不依赖 fitv3）
    // ============================================================
    public float getsign()
    {
        float h = rpv3.rp * Mathf.Cos(d2Rad);
        Vector3 ax = rpv3.welzv3.sqrMagnitude > 1e-12f
            ? rpv3.welzv3.normalized : Vector3.forward;
        Vector3 f1 = rpv3.C + 0.5f * h * ax;
        Vector3 f2 = rpv3.C - 0.5f * h * ax;

        float d1 = Vector3.Distance(csv3, f1);
        float d2f = Vector3.Distance(csv3, f2);
        return d1 > d2f ? -1f : 1f;
    }

    // ============================================================
    //  nth4：UV 反推 3D（用 mapgezb + sign）
    // ============================================================

    public Vector3 nth4(Vector3 fitv3Axis)
    {
        float Rs = mapgezb.magnitude;
        if (Rs <= 1e-9f) return csv3;

        float t = Mathf.Atan2(mapgezb.y, mapgezb.x);
        if (t < 0) t += 2 * Mathf.PI;

        float rp = rpv3.rp;
        float r = rp * Mathf.Pow(Rs, Mathf.Sin(d2Rad));
        float rho = r * Mathf.Sin(d2Rad);
        float zAxial = r * Mathf.Cos(d2Rad);
        float h = rp * Mathf.Cos(d2Rad);

        float phi = t - (sign < 0 ? Mathf.PI : 0f);
        if (phi < 0) phi += 2 * Mathf.PI;

        // ── 第 1 步：在 fitv3 锥上构造点（锥顶原点，轴 fitv3Axis） ──
        //   上锥（sign≥0）朝 -fitv3Axis，下锥朝 +fitv3Axis
        float zLocal = (sign >= 0 ? -1f : 1f) * zAxial;
        Vector3 local = new Vector3(
            rho * Mathf.Cos(phi),
            rho * Mathf.Sin(phi),
            zLocal);

        Vector3 n_fit = fitv3Axis.sqrMagnitude > 1e-12f
            ? fitv3Axis.normalized : Vector3.forward;
        Quaternion q1 = Quaternion.FromToRotation(Vector3.forward, n_fit);
        Vector3 p_fit = q1 * local;   // 锥顶原点，轴 fitv3Axis

        // ── 第 2 步：整体旋转到 rpv3 锥（fitv3Axis → welzv3） ──
        Vector3 n_rpv3 = rpv3.welzv3.sqrMagnitude > 1e-12f
            ? rpv3.welzv3.normalized : Vector3.forward;
        Quaternion R = Quaternion.FromToRotation(n_fit, n_rpv3);
        Vector3 p_rpv3 = R * p_fit;   // 锥顶原点，轴 welzv3

        // ── 第 3 步：平移到 f1 / f2（上锥顶点 f1，下锥顶点 f2） ──
        Vector3 f1 = rpv3.C + 0.5f * h * n_rpv3;
        Vector3 f2 = rpv3.C - 0.5f * h * n_rpv3;
        Vector3 coneTip = (sign >= 0) ? f1 : f2;

        return p_rpv3 + coneTip;
    }
}






































