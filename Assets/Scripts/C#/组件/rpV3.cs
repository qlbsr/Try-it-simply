using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// rpV3 —— 最小宽度柱面求解器 (Welzl C⊥ + rp = max rho + 可学习 log_d2)
/// =====================================================================
/// 对应 Python 侧 experiments/verify_mode4_welzl.py 的 Mode4。
///
/// 决策依据（已定）:
///   P5 要求 rp 最小            =>  rp = Welzl 半径 (不是 soft_max)
///   五条判据 A 组 5/5 通过      =>  Welzl C⊥ + rp = max rho
///   soft_max 只做监控, 不进主损失
///   d2 = 可学习标量 (反向迭代的权重), 与 rp 正交
///
/// 数学要点:
///   目标  min_{v3, C} max_i dist(p_i, line{C, v3})
///   C 沿 v3 的分量是【规范自由度】(gauge), 对目标零影响, 已从参数化中删掉。
///   只剩两个自由度: v3 的方位角 phi (y=0 约束) 与 C⊥  (2 维垂直平面)。
///
/// 基准 (points.json, N=200):
///   v3 = [+0.002307323224, 0, +0.999997338126]   (phi = 0.1322 deg)
///   rp = 1.309222647203
///   C_perp(3D) = [-0.044060302618, -0.019914197802, +0.000101661630]
///   支撑点 = [97, 47, 126]
///
/// 用法:
///   var calc = new rpV3(points);
///   var r = calc.Solve();                 // 用初始 phi / d2
///   var r2 = calc.Solve(phi0Deg: 10f);    // 指定起点
///   Debug.Log(r.rp);
/// </summary>
public class rpV3
{
    // ---------------- 公开结果 ----------------
    public struct Result
    {
        public Vector3 v3;        // 主轴 (y 恒为 0)
        public Vector3 e1, e2;    // 垂直平面基底 (e1, e2, v3 右手正交)
        public Vector3 C;         // 圆心 (3D), 只含垂直分量: C·v3 == 0
        public Vector2 Cperp2;    // 圆心在 (e1, e2) 下的坐标
        public float rp;          // = max_i rho_i  = Welzl 最小包围圆半径
        public float rpSoft;      // 监控用: soft_max(rho, beta) >= rp
        public float d2Deg;       // 半顶角 (度)
        public float phiDeg;      // v3 的方位角 (度)
        public int[] supportIdx;  // 支撑点索引 (1~3 个)
        public int[] onCircleIdx; // 所有落在圆上的点 (含支撑点)
        public float rhoMin, rhoMed, rhoMax;
        public bool cover;        // rhoMax <= rp
        public bool ok;
        public string note;
    }

    // ---------------- 配置 ----------------
    public const float D2_DEFAULT_DEG = 44.7135272767f;
    public const float PHI_DEFAULT_DEG = 0.1322f;
    public const float BETA_DEFAULT = 100f;
    public const int SHUFFLE_SEED = 42;

    // 基准 (供 PrintSelfCheck 对比)
    public const float RP_BASELINE = 1.309222647203f;
    public static readonly Vector3 C_BASELINE =
        new Vector3(-0.044060302618f, -0.019914197802f, 0.000101661630f);

    private readonly Vector3[] _pts;

    // ---------------- 构造 ----------------
    public rpV3(IList<Vector3> points)
    {
        if (points == null || points.Count == 0)
        {
            _pts = new Vector3[0];
            return;
        }
        _pts = new Vector3[points.Count];
        for (int i = 0; i < points.Count; i++) _pts[i] = points[i];
    }

    // =================================================================
    //  主入口
    // =================================================================
    /// <summary>
    /// 求解 (phi, C⊥, rp)。
    /// 若 iterateV3 = true, 额外做 rp -> th2 反推 v3 的定点迭代 (P2)。
    /// </summary>
    public Result Solve(float phi0Deg = PHI_DEFAULT_DEG,
                        float d2Deg = D2_DEFAULT_DEG,
                        bool iterateV3 = false,
                        int maxIter = 20,
                        float tolPhi = 1e-5f)
    {
        var res = new Result { ok = false, note = "" };
        if (_pts.Length == 0) { res.note = "空点集"; return res; }
        if (d2Deg <= 0f || d2Deg >= 90f) { res.note = "d2 必须在 (0,90)"; return res; }

        float phi = phi0Deg;

        for (int it = 0; it < Mathf.Max(1, maxIter); it++)
        {
            Vector3 v3, e1, e2;
            Basis(phi, out v3, out e1, out e2);

            // 投影到垂直平面
            Vector2[] P2d = Project2D(e1, e2);

            // Welzl: 支撑点 + 最小包围圆
            int[] sup;
            Vector2 C2;
            float rp;
            if (!Welzl(P2d, out C2, out rp, out sup))
            {
                res.note = "Welzl 失败";
                return res;
            }

            // 填充结果
            res.v3 = v3; res.e1 = e1; res.e2 = e2;
            res.Cperp2 = C2;
            res.C = C2.x * e1 + C2.y * e2;      // 只含垂直分量
            res.rp = rp;
            res.phiDeg = phi;
            res.d2Deg = d2Deg;
            res.supportIdx = sup;

            // rho 统计 + 覆盖
            float rmin = float.PositiveInfinity, rmax = 0f;
            float[] rho = new float[_pts.Length];
            List<int> onCirc = new List<int>();
            for (int i = 0; i < P2d.Length; i++)
            {
                float d = (P2d[i] - C2).magnitude;
                rho[i] = d;
                if (d < rmin) rmin = d;
                if (d > rmax) rmax = d;
                if (Mathf.Abs(d - rp) <= 1e-5f * Mathf.Max(1f, rp)) onCirc.Add(i);
            }

            // 覆盖保护: Welzl 的 "点在圆内" 判定用了 (1+1e-6) 的相对容差,
            // 极端情况下可能放行一个略在圆外的点。这里显式校正 ——
            // 因为 P5 的 min rp 在正确解下恰好等于 max rho, 取两者较大值
            // 既是安全的 (覆盖成立) 又是最优的 (Welzl 正确时二者相等)。
            if (rmax > rp)
            {
                res.note = string.Format("Welzl 半径 {0:E3} < max rho {1:E3}, 已用 max rho", rp, rmax);
                rp = rmax;
                onCirc.Clear();
                for (int i = 0; i < P2d.Length; i++)
                    if (Mathf.Abs(rho[i] - rp) <= 1e-5f * Mathf.Max(1f, rp)) onCirc.Add(i);
            }

            res.rhoMin = rmin; res.rhoMax = rmax;
            res.rhoMed = Median(rho);
            res.onCircleIdx = onCirc.ToArray();
            res.cover = rmax <= rp * (1f + 1e-6f);
            res.rpSoft = SoftMax(rho, BETA_DEFAULT);
            res.ok = true;

            if (!iterateV3) break;

            // ---- P2: rp -> th2 反推 v3 ----
            float phiNext = PhiFromRp(rp, d2Deg);
            if (Mathf.Abs(Mathf.DeltaAngle(phi, phiNext)) < tolPhi) break;
            phi = phiNext;
        }

        return res;
    }

    // =================================================================
    //  基底 (y=0 约束: v3 = (sin phi, 0, cos phi), ref = (0,1,0))
    //  注意: 与 sxxx 的 cs = normalize(cross(v3, up)) 同构;
    //        与 nn_dn_sx.py:91 的 ortho_frame 差 90 度平面内旋转,
    //        但 rp 与 C(3D) 基底不变 —— 只有 (a,b) 坐标不同。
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

    // =================================================================
    //  Welzl 最小包围圆
    //  递归实现, 深度最多 3 层 (R 最多 3 个点), 所以用显式栈不必要。
    //  用固定种子的 Fisher-Yates 保证结果可复现 —— 基准值依赖打乱顺序。
    // =================================================================
    public static bool Welzl(Vector2[] P2d, out Vector2 C, out float r, out int[] supIdx)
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
        {
            return TrivialCircle(P, R, out C, out r, out sup);
        }
        int idx = order[count - 1];
        Vector2 p = P[idx];

        if (!WelzlRec(P, order, count - 1, R, ref C, ref r, ref sup)) return false;

        if ((p - C).magnitude <= r * (1f + 1e-6f)) return true;   // 已在圆内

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
        if (R.Count == 1)
        {
            C = P[R[0]]; r = 0f; sup = new[] { R[0] }; return true;
        }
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

    /// <summary>三点外接圆。d≈0 (共线) 时退化为最长边的两点圆。</summary>
    public static bool Circumcircle(Vector2 p, Vector2 q, Vector2 s,
                                    out Vector2 C, out float r, out int[] sup,
                                    int i0 = 0, int i1 = 1, int i2 = 2)
    {
        C = Vector2.zero; r = 0f; sup = new[] { i0, i1, i2 };
        float d = 2f * (p.x * (q.y - s.y) + q.x * (s.y - p.y) + s.x * (p.y - q.y));
        if (Mathf.Abs(d) < 1e-12f)
        {
            // 共线: 取最长边为直径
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
        // 固定种子 LCG (不用 UnityEngine.Random, 保证跨平台可复现)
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
    //  P2: rp -> th2 反推 v3 的方位角
    //   H = pi * rp * sin(d2);  c1 - c2 = (2*atan(H/sin t2), 0, 2*(H/sin t2)*cos t2)
    //   v3 = normalize(c1 - c2)  =>  phi = atan2(v3.x, v3.z)
    //   theta2 由 d2 定 (ComplexAngleSolver 的最大 |angle| 折到 (0,90])
    // =================================================================
    public static float PhiFromRp(float rp, float d2Deg, float theta2Deg = 17.9755f)
    {
        float t2 = theta2Deg * Mathf.Deg2Rad;
        float H = Mathf.PI * rp * Mathf.Sin(d2Deg * Mathf.Deg2Rad);
        float st = Mathf.Sin(t2);
        if (Mathf.Abs(st) < 1e-12f) return 0f;
        float Yc = H / st;
        float x = 2f * Mathf.Atan(Yc);
        float z = 2f * Yc * Mathf.Cos(t2);
        return Mathf.Atan2(x, z) * Mathf.Rad2Deg;
    }

    /// <summary>反向: 由 phi 求 rp 会用的 H (便于对照)</summary>
    public static float HFromRp(float rp, float d2Deg)
        => Mathf.PI * rp * Mathf.Sin(d2Deg * Mathf.Deg2Rad);

    // =================================================================
    //  工具
    // =================================================================
    /// <summary>监控用: (1/beta) logsumexp(beta x) >= max(x), 可微上界。
    /// 注意正确写法是 max-shift, 不要在结果里再加 x_max。</summary>
    public static float SoftMax(IList<float> x, float beta)
    {
        float mx = float.NegativeInfinity;
        for (int i = 0; i < x.Count; i++) if (x[i] > mx) mx = x[i];
        if (float.IsNegativeInfinity(mx)) return 0f;
        double sum = 0.0;
        for (int i = 0; i < x.Count; i++) sum += Math.Exp(beta * (x[i] - mx));
        return mx + (float)(Math.Log(sum) / beta);
    }

    public static float Median(float[] a)
    {
        if (a == null || a.Length == 0) return 0f;
        var b = (float[])a.Clone();
        Array.Sort(b);
        int n = b.Length;
        return (n % 2 == 1) ? b[n / 2] : 0.5f * (b[n / 2 - 1] + b[n / 2]);
    }

    /// <summary>五条判据: 覆盖 / 边界 / 保拓扑 / 分布熵 / 无塌缩。
    /// Rs = (rho/rp)^(1/sin d2)。返回通过条数 (0~5), report 为逐条明细。
    /// 注意: "保拓扑" 在 Rs = rho^k (k = 1/sin d2 > 0) 时恒为满分,
    ///       因为 Rs 是 rho 的严格单调函数 (spearman 必为 1)。</summary>
    public int CheckMap(in Result r, out string report, int bins = 10)
    {
        var sb = new System.Text.StringBuilder();
        float sinA = Mathf.Sin(r.d2Deg * Mathf.Deg2Rad);
        if (!r.ok || sinA < 1e-9f) { report = "d2 退化或求解失败"; return 0; }
        float inv = 1f / sinA;

        Vector2 C2 = r.Cperp2;
        var Rs = new float[_pts.Length];
        int[] hist = new int[bins];
        float rsMin = float.PositiveInfinity, rsMax = 0f, rhoMax = 0f;
        for (int i = 0; i < _pts.Length; i++)
        {
            Vector2 p2 = new Vector2(Vector3.Dot(_pts[i], r.e1), Vector3.Dot(_pts[i], r.e2));
            float rho = (p2 - C2).magnitude;
            if (rho > rhoMax) rhoMax = rho;
            float v = Mathf.Pow(Mathf.Max(rho, 1e-30f) / Mathf.Max(r.rp, 1e-30f), inv);
            Rs[i] = v;
            if (v < rsMin) rsMin = v;
            if (v > rsMax) rsMax = v;
            int b = Mathf.Clamp((int)(v * bins), 0, bins - 1);
            hist[b]++;
        }
        Array.Sort(Rs);
        float med = (Rs.Length % 2 == 1) ? Rs[Rs.Length / 2]
                                         : 0.5f * (Rs[Rs.Length / 2 - 1] + Rs[Rs.Length / 2]);

        bool cov = rhoMax <= r.rp * (1f + 1e-6f);
        bool bnd = Mathf.Abs(rsMax - 1f) < 1e-3f;
        bool topo = true;                       // 结构性成立 (单调幂律)
        float H = 0f, Hmax = Mathf.Log(bins);
        int nTot = _pts.Length;
        for (int b = 0; b < bins; b++)
        {
            float p = (float)hist[b] / nTot + 1e-12f;
            H -= p * Mathf.Log(p);
        }
        bool ent = H > 0.7f * Hmax;
        bool coll = rsMin > 1e-3f;

        sb.AppendLine(string.Format("Rs: min {0:E6}  中位 {1:E6}  max {2:E6}  跨度 {3:F4} dex",
                                    rsMin, med, rsMax, Mathf.Log10(rsMax / Mathf.Max(rsMin, 1e-30f))));
        sb.AppendLine(string.Format("  覆盖 max(rho)<=rp     : {0}  (max rho={1:F9})", cov, rhoMax));
        sb.AppendLine(string.Format("  边界 |max(Rs)-1|<1e-3 : {0}  (max Rs-1={1:E3})", bnd, rsMax - 1f));
        sb.AppendLine(string.Format("  保拓扑 spearman>0.99  : {0}  (幂律单调, 结构性成立)", topo));
        sb.AppendLine(string.Format("  熵   H>0.7*log(bins)  : {0}  (H={1:F4}/{2:F4}, 比 {3:F4})",
                                    ent, H, Hmax, H / Hmax));
        sb.AppendLine(string.Format("  塌缩 min(Rs)>1e-3     : {0}  (min Rs={1:E6})", coll, rsMin));
        sb.AppendLine("  直方图 (" + bins + " 桶): [" + string.Join(", ", hist) + "]");
        sb.AppendLine(string.Format("  跨度放大: rho -> Rs 放大 {0:F6} 倍 (= 1/sin d2)", inv));

        int npass = (cov ? 1 : 0) + (bnd ? 1 : 0) + (topo ? 1 : 0) + (ent ? 1 : 0) + (coll ? 1 : 0);
        sb.AppendLine(string.Format("  => {0} / 5 通过", npass));
        report = sb.ToString();
        return npass;
    }

    // =================================================================
    //  自检: 与 Python 基准对照
    // =================================================================
    public string PrintSelfCheck(float phiDeg = PHI_DEFAULT_DEG, float d2Deg = D2_DEFAULT_DEG)
    {
        var r = Solve(phiDeg, d2Deg, false);
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("=== rpV3 自检 (对照 Python 基准) ===");
        if (!r.ok) { sb.AppendLine("求解失败: " + r.note); return sb.ToString(); }

        sb.AppendLine(string.Format("v3        = [{0:+0.000000000000;-0.000000000000}, {1}, {2:+0.000000000000;-0.000000000000}]", r.v3.x, r.v3.y, r.v3.z));
        sb.AppendLine(string.Format("e1        = [{0:+0.000000000000;-0.000000000000}, {1}, {2:+0.000000000000;-0.000000000000}]", r.e1.x, r.e1.y, r.e1.z));
        sb.AppendLine(string.Format("C (3D)    = [{0:+0.000000000000;-0.000000000000}, {1:+0.000000000000;-0.000000000000}, {2:+0.000000000000;-0.000000000000}]", r.C.x, r.C.y, r.C.z));
        sb.AppendLine(string.Format("C (2D)    = ({0:+0.000000000000;-0.000000000000}, {1:+0.000000000000;-0.000000000000})", r.Cperp2.x, r.Cperp2.y));
        sb.AppendLine(string.Format("rp        = {0:F12}    (基准 {1:F12}, 差 {2:E3})", r.rp, RP_BASELINE, Mathf.Abs(r.rp - RP_BASELINE)));
        sb.AppendLine(string.Format("rpSoft    = {0:F12}    比值 soft/rp = {1:F9}", r.rpSoft, r.rpSoft / Mathf.Max(r.rp, 1e-12f)));
        sb.AppendLine(string.Format("rho       : min {0:F9}  中位 {1:F9}  max {2:F9}", r.rhoMin, r.rhoMed, r.rhoMax));
        sb.AppendLine(string.Format("覆盖      = {0}  (rhoMax <= rp)", r.cover));
        sb.AppendLine("支撑点    = [" + string.Join(", ", r.supportIdx) + "]");
        sb.AppendLine("圆上点    = [" + string.Join(", ", r.onCircleIdx) + "]");

        float dC = (r.C - C_BASELINE).magnitude;
        sb.AppendLine(string.Format("|C - C_基准| = {0:E3}   {1}", dC, dC < 1e-4f ? "PASS" : "FAIL"));
        sb.AppendLine(string.Format("|rp - rp_基准| = {0:E3}   {1}", Mathf.Abs(r.rp - RP_BASELINE),
                                    Mathf.Abs(r.rp - RP_BASELINE) < 1e-4f ? "PASS" : "FAIL"));
        return sb.ToString();
    }
}
