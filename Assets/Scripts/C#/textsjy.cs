using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public class textsjy : MonoBehaviour
{
   
    void Start()
    {
        var vlist = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vlist.Vector3List;
        float d2 = 44.7135272767f;
        var r = new rpV3(points).Solve(phi0Deg: 0f, d2Deg: d2, iterateV3: true);
        var (t30, t45) = test.ComputeTaus();
        var fit0 = V3LatticeFitter.Fit(
    points, d2, r.rp, r.C, t30, t45,
    v3_init: r.v3, coarse: 20, refine: 5);
        var alt = AlternateRefine.Run(
        points, fit0, r, t30, t45, d2,
        maxOuter: 15,
        tolResidual: 1e-7,
        coarse: 60,
        searchRange: 30f,
        maxRefineRetry: 3,
        minSearchRange: 5f,
        verbose: true);
        //fit.v3 r.v3 alt.points points

        Debug.Log($"[{string.Join(", ", points.Select(v => v.ToString("F6")))}]");
        Debug.Log($"[{string.Join(", ", alt.points.Select(v => v.ToString("F6")))}]");



    }
    public struct hdck
    {
        public Vector3[] windows;   // 滑动窗口产生的 3D 点
        public float lastNum;       // 末尾那个数（或它的符号）
    }
    public static hdck hdhss(float[] floats)
    {
        var result = new hdck();

        // 1. 空/null → 一个全 0 窗口
        if (floats == null || floats.Length == 0)
        {
            Debug.LogWarning("[hdhss] 输入为空，填充全 0");
            result.windows = new[] { Vector3.zero };
            result.lastNum = 0f;
            return result;
        }

        // 2. 不足 3 个 → 尾部补 0 到 3 个
        if (floats.Length < 3)
        {
            Debug.LogWarning($"[hdhss] 输入只有 {floats.Length} 个分量，尾部补 0 到 3 个");
            var padded = new float[3];
            Array.Copy(floats, padded, floats.Length);
            // padded[floats.Length..2] 默认是 0
            floats = padded;
        }

        // 3. 正常滑动窗口
        int nWin = floats.Length - 2;
        var wins = new Vector3[nWin];
        for (int i = 0; i < nWin; i++)
            wins[i] = new Vector3(floats[i], floats[i + 1], floats[i + 2]);

        result.windows = wins;
        result.lastNum = floats[floats.Length - 1];
        return result;
    }
    public static float[] ComputeProbabilities(List<Vector3> points, float d2, Vector3 axis, Vector3 C, float rp, float a)
    {
        if (points == null || points.Count == 0) return new float[0];
        float d2Deg = d2 > 3.15f ? d2 : d2 * Mathf.Rad2Deg;
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        Vector3 ax = (axis.sqrMagnitude > 1e-12f) ? axis.normalized : Vector3.up;
        rp = Mathf.Max(rp, 1e-9f);

        float h = rp * Mathf.Cos(d2Rad);
        float R = rp * Mathf.Sin(d2Rad);
        a = (rp + R) * 0.5f;//// 自由参数初始化
        float e3 = (float)(Math.Cos(d2Rad) * 2.0 / (1.0 + Math.Sin(d2Rad)));
        float c = h * e3;
        Vector3 f1 = C + (h + c) * ax;//上锥
        Vector3 f2 = C + (h - c) * ax;//下锥
      
        float r = 0.5f * R;// 高 = |f1 − C|
        float hc = r / Mathf.Tan(d2Rad);
        Vector3 fhc1 = C + (h + hc) * ax;//偏移之后 判断是否大于2c，大于2c则需要双曲线
        Vector3 fhc2 = C + (h - hc) * ax;

        var fff = new float[points.Count];
        for (int i = 0; i < points.Count; i++)
        {
            float d1 = Vector3.Distance(points[i], f1);
            float d2f = Vector3.Distance(points[i], f2);
            float delta = d1 + d2f - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));
        }
        return fff;
    }
    public static Complex nth4(Vector3 vs3, float d2, float rp,
                              Vector3 v3, Vector3 C)
    {
        d2 = d2 * Mathf.Deg2Rad;

        // ---- 1. 变到局部坐标系：减 C，把 v3 转到 Z ----
        Vector3 local = vs3 - C;
        Vector3 axis = (v3.sqrMagnitude > 1e-12f) ? v3.normalized : Vector3.forward;
        Quaternion q = Quaternion.FromToRotation(axis, Vector3.forward);
        local = q * local;

        // ---- 2. 局部坐标系下，轴就是 Z ----
        float rs = Mathf.Sqrt(local.x * local.x + local.y * local.y);   // 到 Z 轴距离
        float zs = local.z;                                              // 沿 Z 轴
        float phis = Mathf.Atan2(local.y, local.x);                      // 绕 Z 方位角
        if (phis < 0) phis += 2 * Mathf.PI;

        // ---- 3. 到顶点距离（= 锥面上一点到锥顶的距离）----
        float r = Mathf.Sqrt(rs * rs + zs * zs);

        // ---- 4. 共形径向幂律 ----
        float sin_d2 = Mathf.Sin(d2);
        float Rs = Mathf.Pow(r / rp, 1.0f / sin_d2);

        // ---- 5. 相位 = 方位角 ----
        float thetas = phis;
        while (thetas < 0) thetas += 2 * Mathf.PI;
        while (thetas >= 2 * Mathf.PI) thetas -= 2 * Mathf.PI;

        // ---- 6. 复数 ----
        return new Complex(Rs * Mathf.Cos(thetas), Rs * Mathf.Sin(thetas));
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
            Vector3 Cl = new Vector3(0,(float)yH,0);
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



































}
