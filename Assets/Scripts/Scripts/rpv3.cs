using System;
using System.Collections.Generic;
using UnityEngine;
public class Rpv3
{
    public List<Vector3> vectors;
    public float d2;
    public float theta2;      // 锥半顶角（由 d2 算）
    public float phiDeg;      // ★ φ 迭代收敛角（v3 在 XZ 的旋转角）
    public float rp;
    public Vector3 welzv3;
    public Vector3 C;
    public bool converged;    // ★ 诊断
    public int iterations;    // ★ 诊断
    public List<v3j> v3Js;

    public Rpv3 welizsolve(float d2Deg, List<Vector3> vectors)
    {
        this.d2 = d2Deg;
        this.vectors = vectors;

        // 1. 最小圆柱迭代（theta2 内部由 d2 算，返回 phi 等）
        var (v3, C, rp, phiDeg, converged, iterations) =
            weliz.Solve(vectors, d2Deg);

        // 2. 保存前提量
        this.rp = rp;
        this.welzv3 = v3;
        this.C = C;
        this.phiDeg = phiDeg;             // ★ 保存 phi
        this.converged = converged;        // ★ 保存诊断
        this.iterations = iterations;

        // 3. theta2 由 d2 算（锥半顶角，不是 phiDeg）
        this.theta2 = weliz.gettheta2(d2Deg);

        // 4. 所有前提量就绪后再建 v3j
        this.v3Js = makev3j();
        return this;
    }

    public List<v3j> makev3j()
    {
        if (vectors == null || vectors.Count == 0)
            return new List<v3j>();

        var list = new List<v3j>(vectors.Count);
        foreach (var p in vectors)
            list.Add(new v3j(p, this, welzv3));   // 初始 fitv3 = welzv3
        return list;
    }
}
public static class WelzlMec
{
    public const int SHUFFLE_SEED = 42;

    public struct Result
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

    // ============================ 主入口 ============================
    public static Result Solve(Vector2[] P2d, int seed = SHUFFLE_SEED)
    {
        var R = new Result
        {
            ok = false,
            note = "",
            supportIdx = new int[0],
            onCircleIdx = new int[0]
        };
        if (P2d == null || P2d.Length == 0) { R.note = "空点集"; return R; }

        Vector2 C2; float rp; int[] sup;
        if (!Welzl(P2d, seed, out C2, out rp, out sup))
        {
            R.note = "Welzl 失败";
            return R;
        }

        int n = P2d.Length;
        float rmin = float.PositiveInfinity, rmax = 0f;
        for (int i = 0; i < n; i++)
        {
            float d = (P2d[i] - C2).magnitude;
            if (d < rmin) rmin = d;
            if (d > rmax) rmax = d;
        }

        // 覆盖校正：Welzl 内部 (1+1e-6) 容差可能放过圆外点
        if (rmax > rp) rp = rmax;

        var onCirc = new List<int>();
        float onTol = 1e-5f * Mathf.Max(1f, rp);
        for (int i = 0; i < n; i++)
            if (Mathf.Abs((P2d[i] - C2).magnitude - rp) <= onTol) onCirc.Add(i);

        R.C2 = C2;
        R.rp = rp;
        R.supportIdx = sup ?? new int[0];
        R.onCircleIdx = onCirc.ToArray();
        R.rhoMin = rmin;
        R.rhoMax = rmax;
        R.cover = rmax <= rp * (1f + 1e-6f);
        R.ok = true;
        return R;
    }

    // ============================ 递归内核 ============================
    private static bool Welzl(Vector2[] P2d, int seed, out Vector2 C, out float r, out int[] supIdx)
    {
        C = Vector2.zero; r = 0f; supIdx = new int[0];
        int n = P2d.Length;
        if (n == 0) return false;

        int[] order = Shuffle(n, seed);
        var R = new List<int>(3);
        int[] sup = null;
        float rr = 0f;
        Vector2 cc = Vector2.zero;
        if (!WelzlRec(P2d, order, n, R, ref cc, ref rr, ref sup)) return false;

        C = cc; r = rr;
        supIdx = sup ?? new int[0];
        return true;
    }

    private static bool WelzlRec(Vector2[] P, int[] order, int count, List<int> R,
                                 ref Vector2 C, ref float r, ref int[] sup)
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

    // ============================ 平凡圆 ============================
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

    // ============================ 三点外接圆 ============================
    public static bool Circumcircle(Vector2 p, Vector2 q, Vector2 s,
                                    out Vector2 C, out float r, out int[] sup,
                                    int i0 = 0, int i1 = 1, int i2 = 2)
    {
        C = Vector2.zero; r = 0f; sup = new[] { i0, i1, i2 };
        float d = 2f * (p.x * (q.y - s.y) + q.x * (s.y - p.y) + s.x * (p.y - q.y));

        // 共线退化：最长边为直径
        if (Mathf.Abs(d) < 1e-12f)
        {
            float dab = (p - q).sqrMagnitude;
            float dac = (p - s).sqrMagnitude;
            float dbc = (q - s).sqrMagnitude;
            if (dab >= dac && dab >= dbc)
            { C = (p + q) * 0.5f; r = (p - q).magnitude * 0.5f; sup = new[] { i0, i1 }; }
            else if (dac >= dbc)
            { C = (p + s) * 0.5f; r = (p - s).magnitude * 0.5f; sup = new[] { i0, i2 }; }
            else
            { C = (q + s) * 0.5f; r = (q - s).magnitude * 0.5f; sup = new[] { i1, i2 }; }
            return true;
        }

        float a2 = p.sqrMagnitude, b2 = q.sqrMagnitude, c2 = s.sqrMagnitude;
        float ux = (a2 * (q.y - s.y) + b2 * (s.y - p.y) + c2 * (p.y - q.y)) / d;
        float uy = (a2 * (s.x - q.x) + b2 * (p.x - s.x) + c2 * (q.x - p.x)) / d;
        C = new Vector2(ux, uy);
        r = (C - p).magnitude;
        return true;
    }

    // ============================ Fisher-Yates（种子固定） ============================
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
}
public static class weliz
{
    // gettheta2 内部：
    public static float gettheta2(float d2Deg)
    {
        if (d2Deg <= 0f || d2Deg >= 90f) return 0f;

        double alphaRad = d2Deg * Mathf.Deg2Rad;
        var (angleRad, how) = ComplexAngleSolver.ConeAngleFromRoots(alphaRad);

        if (how == '0')
        {
            Debug.LogWarning($"[gettheta2] d2={d2Deg:F4}° 无解");
            return 0f;
        }
        return (float)(angleRad * Mathf.Rad2Deg);
    }
    public static Vector3 getnewv3(float theta2, float H)
    {
       
       
        double s = Math.Sin(theta2), c = Math.Cos(theta2);
        if (Math.Abs(s) < 1e-300) s = s >= 0 ? 1e-300 : -1e-300;
        double tanX = -H / s;
        Vector3 c2 = new Vector3((float)Math.Atan(tanX), (float)H, (float)(tanX * c));
        double tanXLow = H / s;
        Vector3 c1 = new Vector3((float)Math.Atan(tanXLow), (float)H, (float)(tanXLow * c));
        Vector3 v3 = (c1 - c2).normalized;
        return v3;
    }
    public static (Vector3 C, float rp) Fit(Vector3 v3, IList<Vector3> points)
    {
        v3 = v3.normalized;

        Vector3 c = Vector3.Cross(v3, Vector3.up);
        float n = c.magnitude;
        Vector3 e1 = n > 1e-12f ? c / n : Vector3.right;
        Vector3 e2 = Vector3.Cross(v3, e1);

        var P2d = new Vector2[points.Count];
        for (int i = 0; i < points.Count; i++)
            P2d[i] = new Vector2(Vector3.Dot(points[i], e1), Vector3.Dot(points[i], e2));

        var cr = WelzlMec.Solve(P2d);          // ★ 修正：调 Welzl，不是本类 Solve
        if (!cr.ok) return (Vector3.zero, 0f);

        Vector3 C = cr.C2.x * e1 + cr.C2.y * e2;
        return (C, cr.rp);
    }
    public static (Vector3 v3, Vector3 C, float rp, float phiDeg, bool converged, int iterations)
 Solve(IList<Vector3> points, float d2Deg,
       float phi0Deg = 0.1322f, int maxIter = 50, float tolDeg = 1e-6f)
    {
        if (points == null || points.Count == 0)
            return (Vector3.zero, Vector3.zero, 0f, phi0Deg, false, 0);
        if (d2Deg <= 0f || d2Deg >= 90f)
            return (Vector3.zero, Vector3.zero, 0f, phi0Deg, false, 0);

        // ★ theta2 由 d2 直接算（纯函数，无外部依赖）
        float theta2Deg = gettheta2(d2Deg);
        if (theta2Deg <= 0f)
            return (Vector3.zero, Vector3.zero, 0f, phi0Deg, false, 0);

        float d2Rad = d2Deg * Mathf.Deg2Rad;
        float ph0 = phi0Deg * Mathf.Deg2Rad;
        Vector3 v3 = new Vector3(Mathf.Sin(ph0), 0f, Mathf.Cos(ph0));
        Vector3 C = Vector3.zero;
        float rp = 0f;
        bool converged = false;
        int it = 0;

        for (; it < maxIter; it++)
        {
            (C, rp) = Fit(v3, points);
            if (rp <= 1e-9f) break;

            float H = Mathf.PI * rp * Mathf.Sin(d2Rad);
            Vector3 v3Next = getnewv3(theta2Deg, H);   // ★ 只传 2 个参数

            float angleDeg = Vector3.Angle(v3, v3Next);
            if (angleDeg < tolDeg) { converged = true; break; }

            v3 = v3Next;
        }

        float phiDeg = Mathf.Atan2(v3.x, v3.z) * Mathf.Rad2Deg;
        return (v3, C, rp, phiDeg, converged, it + 1);
    }


}
