using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// rpV3 —— 最小宽度柱面求解器
///   min_{v3, C} max_i dist(p_i, line{C, v3})
///   约束: v3 = (sin φ, 0, cos φ)
///   规范: C 沿 v3 分量为 gauge, 只保留 C⊥ = (e1, e2) 平面 2 维
///
/// 结构:
///   SolveCircle2D       —— 2D 最小包围圆 (Welzl + 覆盖校正)
///   Theta2DegFromD2     —— d2 → theta2 (走 ComplexAngleSolver)
///   PhiFromRp           —— rp → v3 方位角 φ
///   Solve               —— 迭代: Basis → Project2D → SolveCircle2D → PhiFromRp
/// </summary>
public class rpV3
{
    public struct Result
    {
        public Vector3 v3;        // 主轴 (y = 0)
        public Vector3 e1, e2;    // 垂直平面基底
        public Vector3 C;         // 圆心 (只含垂直分量)
        public Vector2 Cperp2;    // C 在 (e1, e2) 下坐标
        public float rp;          // = max rho
        public float d2Deg;
        public float phiDeg;
        public float theta2Deg;   // 由 ComplexAngleSolver 自动算
        public int[] supportIdx;
        public int[] onCircleIdx;
        public float rhoMin, rhoMax;
        public bool cover;
        public bool ok;
        public string note;
    }

    public struct Circle2DResult
    {
        public Vector2 C2;
        public float rp;
        public int[] supportIdx;
        public int[] onCircleIdx;
        public float rhoMin, rhoMax;
        public bool cover;
        public bool ok;
        public string note;
    }

    public const float D2_DEFAULT_DEG = 44.7135272767f;
    public const float PHI_DEFAULT_DEG = 0.1322f;
    public const int SHUFFLE_SEED = 42;

    private readonly Vector3[] _pts;

    public rpV3(IList<Vector3> points)
    {
        if (points == null || points.Count == 0) { _pts = new Vector3[0]; return; }
        _pts = new Vector3[points.Count];
        for (int i = 0; i < points.Count; i++) _pts[i] = points[i];
    }

    // =================================================================
    //  1. 2D 最小包围圆
    // =================================================================
    public static Circle2DResult SolveCircle2D(Vector2[] P2d)
    {
        var r = new Circle2DResult
        {
            ok = false,
            note = "",
            supportIdx = new int[0],
            onCircleIdx = new int[0]
        };
        if (P2d == null || P2d.Length == 0) { r.note = "空点集"; return r; }

        Vector2 C2; float rp; int[] sup;
        if (!Welzl(P2d, out C2, out rp, out sup))
        {
            r.note = "Welzl 失败";
            return r;
        }

        int n = P2d.Length;
        float rmin = float.PositiveInfinity, rmax = 0f;
        for (int i = 0; i < n; i++)
        {
            float d = (P2d[i] - C2).magnitude;
            if (d < rmin) rmin = d;
            if (d > rmax) rmax = d;
        }

        // 覆盖保护: Welzl 的 "点在圆内" 有 (1+1e-6) 相对容差, 可能放行略在外点。
        // min rp 在正确解下 = max rho, 取两者较大值既安全又最优。
        if (rmax > rp)
        {
            r.note = string.Format("Welzl rp {0:E3} < max rho {1:E3}", rp, rmax);
            rp = rmax;
        }

        var onCirc = new List<int>();
        float onTol = 1e-5f * Mathf.Max(1f, rp);
        for (int i = 0; i < n; i++)
            if (Mathf.Abs((P2d[i] - C2).magnitude - rp) <= onTol) onCirc.Add(i);

        r.C2 = C2;
        r.rp = rp;
        r.supportIdx = sup ?? new int[0];
        r.onCircleIdx = onCirc.ToArray();
        r.rhoMin = rmin;
        r.rhoMax = rmax;
        r.cover = rmax <= rp * (1f + 1e-6f);
        r.ok = true;
        return r;
    }

    // ---- Welzl 内核 (private) ----
    private static bool Welzl(Vector2[] P2d, out Vector2 C, out float r, out int[] supIdx)
    {
        C = Vector2.zero; r = 0f; supIdx = new int[0];
        int n = P2d.Length;
        if (n == 0) return false;

        int[] order = Shuffle(n, SHUFFLE_SEED);
        var R = new List<int>(3);
        int[] sup = null;
        float rr = 0f;
        Vector2 cc = Vector2.zero;
        if (!WelzlRec(P2d, order, n, R, ref cc, ref rr, ref sup)) return false;

        C = cc; r = rr;
        supIdx = sup ?? new int[0];
        return true;
    }

    private static bool WelzlRec(Vector2[] P, int[] order, int count,
                                 List<int> R, ref Vector2 C, ref float r, ref int[] sup)
    {
        if (count == 0 || R.Count == 3)
            return TrivialCircle(P, R, out C, out r, out sup);

        int idx = order[count - 1];
        Vector2 p = P[idx];

        if (!WelzlRec(P, order, count - 1, R, ref C, ref r, ref sup)) return false;
        if ((p - C).magnitude <= r * (1f + 1e-6f)) return true;

        R.Add(idx);
        bool ok = WelzlRec(P, order, count - 1, R, ref C, ref r, ref sup);
        R.RemoveAt(R.Count - 1);
        return ok;
    }

    private static bool TrivialCircle(Vector2[] P, List<int> R,
                                      out Vector2 C, out float r, out int[] sup)
    {
        C = Vector2.zero; r = 0f; sup = new int[0];
        if (R.Count == 0) return true;
        if (R.Count == 1) { C = P[R[0]]; r = 0f; sup = new[] { R[0] }; return true; }
        if (R.Count == 2)
        {
            Vector2 a = P[R[0]], b = P[R[1]];
            C = (a + b) * 0.5f;
            r = (a - b).magnitude * 0.5f;
            sup = new[] { R[0], R[1] };
            return true;
        }
        return Circumcircle(P[R[0]], P[R[1]], P[R[2]], out C, out r, out sup,
                            R[0], R[1], R[2]);
    }

    public static bool Circumcircle(Vector2 p, Vector2 q, Vector2 s,
                                    out Vector2 C, out float r, out int[] sup,
                                    int i0 = 0, int i1 = 1, int i2 = 2)
    {
        C = Vector2.zero; r = 0f; sup = new[] { i0, i1, i2 };
        float d = 2f * (p.x * (q.y - s.y) + q.x * (s.y - p.y) + s.x * (p.y - q.y));
        if (Mathf.Abs(d) < 1e-12f)
        {
            float dab = (p - q).sqrMagnitude;
            float dac = (p - s).sqrMagnitude;
            float dbc = (q - s).sqrMagnitude;
            if (dab >= dac && dab >= dbc) { C = (p + q) * 0.5f; r = (p - q).magnitude * 0.5f; sup = new[] { i0, i1 }; }
            else if (dac >= dbc) { C = (p + s) * 0.5f; r = (p - s).magnitude * 0.5f; sup = new[] { i0, i2 }; }
            else { C = (q + s) * 0.5f; r = (q - s).magnitude * 0.5f; sup = new[] { i1, i2 }; }
            return true;
        }
        float a2 = p.sqrMagnitude, b2 = q.sqrMagnitude, c2 = s.sqrMagnitude;
        float ux = (a2 * (q.y - s.y) + b2 * (s.y - p.y) + c2 * (p.y - q.y)) / d;
        float uy = (a2 * (s.x - q.x) + b2 * (p.x - s.x) + c2 * (q.x - p.x)) / d;
        C = new Vector2(ux, uy);
        r = (C - p).magnitude;
        return true;
    }

    private static int[] Shuffle(int n, int seed)
    {
        var a = new int[n];
        for (int i = 0; i < n; i++) a[i] = i;
        uint state = (uint)seed * 1664525u + 1013904223u;
        for (int i = n - 1; i > 0; i--)
        {
            state = state * 1664525u + 1013904223u;
            int j = (int)(state % (uint)(i + 1));
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
        return a;
    }

    // =================================================================
    //  2. 反向映射: rp -> v3 (走 ComplexAngleSolver)
    //     H = π·rp·sin(d2)
    //     c1 - c2 = (2·atan(H/sin θ2), 0, 2·(H/sin θ2)·cos θ2)
    //     φ = atan2(x, z)
    // =================================================================
    public static float Theta2DegFromD2(float d2Deg)
    {
        float alphaRad = d2Deg * Mathf.Deg2Rad;
        float theta2Rad = 0f;

        foreach (var z in ComplexAngleSolver.FindAllSolutions(alphaRad))
        {
            float a2;
            if (Math.Abs(z.Imaginary) < 1e-6)
                a2 = Mathf.Abs((float)z.Real);                              // 实根: 直接用 Real
            else
                a2 = Mathf.Abs((float)ComplexToAngle.Jd2ToAngleRadius(z).angle); // 复根: ComplexToAngle

            if (a2 > Mathf.PI / 2f) a2 = Mathf.PI - a2;                     // 折到 (0, π/2]
            if (a2 > theta2Rad) theta2Rad = a2;
        }
        return theta2Rad * Mathf.Rad2Deg;
    }

    /// <summary>自动算 theta2</summary>
    public static float PhiFromRp(float rp, float d2Deg)
        => PhiFromRp(rp, d2Deg, Theta2DegFromD2(d2Deg));

    /// <summary>显式指定 theta2 (传 NaN 也走自动)</summary>
    public static float PhiFromRp(float rp, float d2Deg, float theta2Deg)
    {
        if (float.IsNaN(theta2Deg)) theta2Deg = Theta2DegFromD2(d2Deg);

        float t2 = theta2Deg * Mathf.Deg2Rad;
        float H = Mathf.PI * rp * Mathf.Sin(d2Deg * Mathf.Deg2Rad);
        float st = Mathf.Sin(t2);
        if (Mathf.Abs(st) < 1e-12f) return 0f;

        float Yc = H / st;
        float x = 2f * Mathf.Atan(Yc);
        float z = 2f * Yc * Mathf.Cos(t2);
        return Mathf.Atan2(x, z) * Mathf.Rad2Deg;
    }

    // =================================================================
    //  3. 主入口 (迭代编排)
    // =================================================================
    public Result Solve(float phi0Deg = PHI_DEFAULT_DEG,
                        float d2Deg = D2_DEFAULT_DEG,
                        bool iterateV3 = false,
                        int maxIter = 20,
                        float tolPhi = 1e-5f)
    {
        var res = new Result { ok = false, note = "" };
        if (_pts.Length == 0) { res.note = "空点集"; return res; }
        if (d2Deg <= 0f || d2Deg >= 90f) { res.note = "d2 必须在 (0,90)"; return res; }

        // theta2 循环外算一次
        float theta2Deg = Theta2DegFromD2(d2Deg);
        if (theta2Deg <= 0f) { res.note = "theta2 求解失败"; return res; }

        float phi = phi0Deg;

        for (int it = 0; it < Mathf.Max(1, maxIter); it++)
        {
            Vector3 v3, e1, e2;
            Basis(phi, out v3, out e1, out e2);

            Vector2[] P2d = Project2D(e1, e2);
            Circle2DResult cr = SolveCircle2D(P2d);
            if (!cr.ok) { res.note = "SolveCircle2D 失败: " + cr.note; return res; }

            res.v3 = v3;
            res.e1 = e1; res.e2 = e2;
            res.Cperp2 = cr.C2;
            res.C = cr.C2.x * e1 + cr.C2.y * e2;
            res.rp = cr.rp;
            res.d2Deg = d2Deg;
            res.phiDeg = phi;
            res.theta2Deg = theta2Deg;
            res.supportIdx = cr.supportIdx;
            res.onCircleIdx = cr.onCircleIdx;
            res.rhoMin = cr.rhoMin;
            res.rhoMax = cr.rhoMax;
            res.cover = cr.cover;
            res.note = cr.note ?? "";
            res.ok = true;

            if (!iterateV3) break;

            float phiNext = PhiFromRp(cr.rp, d2Deg, theta2Deg);
            if (Mathf.Abs(Mathf.DeltaAngle(phi, phiNext)) < tolPhi) break;
            phi = phiNext;
        }

        return res;
    }

    // =================================================================
    //  工具: 基底 / 投影
    // =================================================================
    public static void Basis(float phiDeg, out Vector3 v3, out Vector3 e1, out Vector3 e2)
    {
        float ph = phiDeg * Mathf.Deg2Rad;
        v3 = new Vector3(Mathf.Sin(ph), 0f, Mathf.Cos(ph));
        Vector3 refv = new Vector3(0f, 1f, 0f);
        Vector3 c = Vector3.Cross(v3, refv);
        float n = c.magnitude;
        e1 = n > 1e-12f ? c / n : Vector3.right;
        e2 = Vector3.Cross(v3, e1);
    }

    private Vector2[] Project2D(Vector3 e1, Vector3 e2)
    {
        var P2d = new Vector2[_pts.Length];
        for (int i = 0; i < _pts.Length; i++)
            P2d[i] = new Vector2(Vector3.Dot(_pts[i], e1), Vector3.Dot(_pts[i], e2));
        return P2d;
    }
}