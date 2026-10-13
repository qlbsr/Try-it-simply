using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector3 = UnityEngine.Vector3;

public class cls : MonoBehaviour
{

    private void Start()
    {


        // 1. 读点云
        var vlist = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vlist.Vector3List;

        // 2. 先用 rpV3 拿到 (d2, rp, C, v3_init)
        float d2 = 44.7135272767f;
        var r = new rpV3(points).Solve(phi0Deg: 0f, d2Deg: d2, iterateV3: true);
        if (!r.ok) { Debug.LogError(r.note); return; }

        // 3. 算两个格参数
        var (t30, t45) = test.ComputeTaus();
        var fit = V3LatticeFitter.Fit(points, d2, r.rp, r.C, t30, t45,
                              v3_init: r.v3, coarse: 20, refine: 5);

        Debug.Log($"v3    = {fit.v3}");
        Debug.Log($"残差  = {fit.residual:E6}");

        // 详细诊断
        var U = UnifiedProbability.Compute(points, fit.v3, r.C, d2, r.rp, t30, t45);
        Debug.Log($"=== 方案 C 诊断 ===");
        Debug.Log($"3D  mean_e1 = {U.mean1_3D:F6},  mean_e2 = {U.mean2_3D:F6}");
        Debug.Log($"格  mean_g1 = {U.mean1_grid:F6},  mean_g2 = {U.mean2_grid:F6}");
        Debug.Log($"logr1: mean = {U.mean_logr1:F6}, std = {U.std_logr1:F6}");
        Debug.Log($"logr2: mean = {U.mean_logr2:F6}, std = {U.std_logr2:F6}");
        Debug.Log($"残差 = std_logr1² + std_logr2² = {U.residual:E6}");
        Debug.Log($"v3 = {fit.v3}, 残差 = {fit.residual:E6}");

        var refine = PointsRefiner.Refine(
            points,
            v3: fit.v3,
            C: r.C,
            d2: d2, rp: r.rp,
            t30: t30, t45: t45,
            supportIdx: r.supportIdx,
            maxIter: 30, tol: 1e-4,
            nPhi: 11, nT: 7);

        Debug.Log(refine.note);

        // 验证 rp, C 不变
        var r_after = new rpV3(refine.points).Solve(0f, d2, iterateV3: false);
        Debug.Log($"Δrp = {Mathf.Abs(r_after.rp - r.rp):E6}");
        Debug.Log($"ΔC  = {(r_after.C - r.C).magnitude:E6}");

        // 最终残差
        var U_final = UnifiedProbability.Compute(refine.points, fit.v3, r.C, d2, r.rp, t30, t45);
        Debug.Log($"最终残差 = {U_final.residual:E6}");
        Vector3 v3_old = r.v3.normalized;
        Vector3 v3_new = fit.v3.normalized;
        Quaternion Q = Quaternion.FromToRotation(v3_old, v3_new);
        List<Vector3> vector3s = new List<Vector3>();
        for(int i=0;i< points.Count; i++)
        {
            Vector3 vector3 = Q*points[i];
            vector3s.Add(r.C + Q * (points[i] - r.C));
        }


        Vector3 v3_star = fit.v3;

        // 中心值
        double r_center = V3LatticeFitter.Residual(points, v3_star, d2, r.rp, r.C, t30, t45);
        Debug.Log($"=== 残差曲面诊断 === 中心 residual = {r_center:E6}");

        // 5×5 邻域扫描
        double[,] grid = new double[11, 11];
        double minR = double.MaxValue, maxR = double.MinValue;

        for (int t = -5; t <= 5; t++)
        {
            for (int p = -5; p <= 5; p++)
            {
                double dTheta = t * 0.02;   // 0.02 rad ≈ 1.15°
                double dPhi = p * 0.02;
                Vector3 v = V3LatticeFitter.RotateOnSphere(v3_star, dTheta, dPhi);
                double r1 = V3LatticeFitter.Residual(points, v, d2, r.rp, r.C, t30, t45);

                grid[t + 5, p + 5] = r1;
                if (r1 < minR) minR = r1;
                if (r1 > maxR) maxR = r1;
            }
        }

        Debug.Log($"网格残差: min={minR:E6}, max={maxR:E6}, 幅度={maxR - minR:E3}");
        Debug.Log($"相对变化: (max-min)/center = {(maxR - minR) / Math.Max(r_center, 1e-30):E3}");

        // 打印网格（按 11×11 输出）
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("残差网格 (行=dTheta, 列=dPhi):");
        for (int t = 0; t < 11; t++)
        {
            for (int p = 0; p < 11; p++)
            {
                sb.Append($"{grid[t, p]:F3} ");
            }
            sb.AppendLine();
        }
        Debug.Log(sb.ToString());














    }

    public static float[][] ComputeProbabilities(List<Vector3> points, float d2, Vector3 axis, Vector3 C, float rp, float a)
    {
        if (points == null || points.Count == 0) return new float[0][];
        float d2Deg = d2 > 3.15f ? d2 : d2 * Mathf.Rad2Deg;
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        Vector3 ax = (axis.sqrMagnitude > 1e-12f) ? axis.normalized : Vector3.up;
        rp = Mathf.Max(rp, 1e-9f);

        float h = rp * Mathf.Cos(d2Rad);
        float rr = rp * Mathf.Sin(d2Rad);
        a = (rp + rr) * 0.5f;//// 自由参数初始化
        float e3 = (float)(Math.Cos(d2Rad) * 2.0 / (1.0 + Math.Sin(d2Rad)));
        float c = h * e3;
        Vector3 f1 = C + (h + c) * ax;
        Vector3 f2 = C + (h - c) * ax;

        var fff = new float[points.Count];
        for (int i = 0; i < points.Count; i++)
        {
            float d1 = Vector3.Distance(points[i], f1);
            float d2f = Vector3.Distance(points[i], f2);
            float delta = d1 + d2f - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));
        }
        return new float[][] { };
    }










}


/// <summary>
/// 逐点修正 points，使 V3LatticeFitter.Residual 下降，
/// 同时严格保证 rp, C, v3 不变。
///
/// 几何原理：
///   p_i = C + rho_i·cos(phi_i)·e1 + rho_i·sin(phi_i)·e2 + t_i·v3
///   改 phi_i（垂直平面内旋转）→ rho_i 不变 → P2d 仍在圆内 → rp, C 不变
///   改 t_i  （沿 v3 移动）    → P2d 完全不变     → rp, C 不变
///   支撑点（rho_i = rp）两个自由度都禁用。
///
/// 缓存：
///   - theta2 (只依赖 d2)               → 不再每次 FindAllSolutions
///   - h, H, sinD2, invSinD2, e3       → 不再每次算
///   - F1_offset, F2_offset            → 不再每次算焦点
///   - e1, e2                          → 基底只算一次
///   - 每点 (rho, phi, t)              → 分解只算一次
/// </summary>
public static class PointsRefiner
{
    public struct Result
    {
        public bool ok;
        public string note;
        public List<Vector3> points;
        public double residualBefore, residualAfter;
        public double maxRho;      // 修正后所有点到 v3 轴的最大距离
        public double rpFrozen;    // 冻结的 rp
        public int iterations;
    }

    private class Cache
    {
        public int N;
        public float d2, rp;         // rp 冻结，不重算
        public Vector3 C, v3, e1, e2; // C 冻结，不重算
        public Complex t30, t45;
        public float theta2;

        public double[] rho, phi, t;
        public bool[] canMovePhi, canMoveT;
        public int[] supportIdx;
    }

    public static float ComputeTheta2(float d2Deg)
    {
        float d2 = d2Deg * Mathf.Deg2Rad;
        float t2 = 0f;
        foreach (var z in ComplexAngleSolver.FindAllSolutions(d2))
        {
            float a2 = Mathf.Abs((float)ComplexToAngle.Jd2ToAngleRadius(z).angle);
            if (a2 > Mathf.PI / 2f) a2 = Mathf.PI - a2;
            if (a2 > t2) t2 = a2;
        }
        return t2;
    }

    private static Cache BuildCache(
        List<Vector3> points, Vector3 v3, Vector3 C,
        float d2, float rp,
        Complex t30, Complex t45, int[] supportIdx)
    {
        var c = new Cache
        {
            N = points.Count,
            d2 = d2,
            rp = rp,           // ★ 冻结
            C = C,             // ★ 冻结
            v3 = v3.normalized,
            t30 = t30,
            t45 = t45,
        };

        Vector3 cc = Vector3.Cross(c.v3, Vector3.up);
        if (cc.sqrMagnitude < 1e-8f) cc = Vector3.Cross(c.v3, Vector3.forward);
        c.e1 = cc.normalized;
        c.e2 = Vector3.Cross(c.v3, c.e1);
        c.theta2 = ComputeTheta2(d2);

        c.rho = new double[c.N];
        c.phi = new double[c.N];
        c.t = new double[c.N];
        c.canMovePhi = new bool[c.N];
        c.canMoveT = new bool[c.N];

        var supSet = new HashSet<int>();
        if (supportIdx != null) foreach (var s in supportIdx) supSet.Add(s);

        for (int i = 0; i < c.N; i++)
        {
            Vector3 rel = points[i] - C;
            double ti = Vector3.Dot(rel, c.v3);
            Vector3 perp = rel - (float)ti * c.v3;
            double ui = Vector3.Dot(perp, c.e1);
            double wi = Vector3.Dot(perp, c.e2);
            c.t[i] = ti;
            c.rho[i] = Math.Sqrt(ui * ui + wi * wi);
            c.phi[i] = Math.Atan2(wi, ui);

            bool isSup = supSet.Contains(i);

            // ★ 支撑点必须完全不动（否则 (C, rp) 语义破坏）
            // ★ 非支撑点：phi 和 t 都可以动
            c.canMoveT[i] = !isSup;
            c.canMovePhi[i] = !isSup;
        }
        return c;
    }

    private static Vector3 RebuildOne(Cache c, int i)
    {
        return c.C
            + (float)(c.rho[i] * Math.Cos(c.phi[i])) * c.e1
            + (float)(c.rho[i] * Math.Sin(c.phi[i])) * c.e2
            + (float)c.t[i] * c.v3;
    }

    private static List<Vector3> RebuildAll(Cache c)
    {
        var pts = new List<Vector3>(c.N);
        for (int i = 0; i < c.N; i++) pts.Add(RebuildOne(c, i));
        return pts;
    }

    private static Complex MapSingle(Cache c, Vector3 p)
    {
        try
        {
            Vector3[] v = sjyzc.th2(c.theta2, p.y);
            if (v == null || v.Length < 2) return Complex.Zero;
            float h1 = Vector3.Distance(v[0], v[1]);
            float h = c.rp * Mathf.Cos(c.d2 * Mathf.Deg2Rad);
            if (h1 < 1e-9f || Mathf.Abs(h) < 1e-9f) return Complex.Zero;
            float y = h1 / h;
            if (float.IsNaN(y) || float.IsInfinity(y) || y < 1e-6f) return Complex.Zero;
            Vector3 u2 = (v[0] - v[1]).normalized;
            Quaternion q = Quaternion.FromToRotation(c.v3, u2);
            Vector3 v_ = new Vector3(p.x * y, p.y * y, p.z * y);
            v_ = q * v_;
            Vector3 Cl = new Vector3(0, y * Mathf.PI * c.rp * Mathf.Sin(c.d2 * Mathf.Deg2Rad), 0);
            float cc2 = v_.magnitude;
            if (cc2 < 1e-9f) return Complex.Zero;
            float cc3 = sjyzc.ComputeC3(Vector3.zero, Cl, v_);
            if (float.IsNaN(cc3) || float.IsInfinity(cc3)) return Complex.Zero;
            double k = sjyzc.ComputeK(cc2, y * Cl.y, c.theta2);
            if (double.IsNaN(k) || k < 0 || k > 1.0 - 1e-9) return Complex.Zero;
            double t_sol = sjyzc.SolveT(cc2, cc3, k);
            if (double.IsNaN(t_sol) || double.IsInfinity(t_sol)) return Complex.Zero;
            float Rs = Mathf.Pow(cc2 / c.rp, 1f / Mathf.Sin(c.d2 * Mathf.Deg2Rad));
            if (float.IsNaN(Rs) || float.IsInfinity(Rs)) return Complex.Zero;
            return new Complex(Rs * Mathf.Cos((float)t_sol), Rs * Mathf.Sin((float)t_sol));
        }
        catch { return Complex.Zero; }
    }

    private struct Stats
    {
        public double mean_e1, mean_e2, mean_g1, mean_g2;
        public double mean_logr1, mean_logr2;
        public double residual;
        public int validCount;
    }

    private static Stats ComputeStats(Cache c)
    {
        var s = new Stats { residual = double.MaxValue };
        var pts = RebuildAll(c);
        var U = UnifiedProbability.Compute(pts, c.v3, c.C, c.d2, c.rp, c.t30, c.t45);
        s.mean_e1 = U.mean1_3D; s.mean_e2 = U.mean2_3D;
        s.mean_g1 = U.mean1_grid; s.mean_g2 = U.mean2_grid;
        s.mean_logr1 = U.mean_logr1; s.mean_logr2 = U.mean_logr2;
        s.residual = U.residual;
        s.validCount = U.validCount;
        return s;
    }

    private static void GetFoci(Cache c, out Vector3 F1, out Vector3 F2)
    {
        float d2Rad = c.d2 * Mathf.Deg2Rad;
        float h = c.rp * Mathf.Cos(d2Rad);
        float e3 = (float)(Math.Cos(d2Rad) * 2.0 / (1.0 + Math.Sin(d2Rad)));
        float cCoef = h * e3;
        F1 = c.C + (h + cCoef) * c.v3;
        F2 = c.C + (h - cCoef) * c.v3;
    }

    private static double SingleLoss(Cache c, Vector3 pt, in Stats s)
    {
        if (float.IsNaN(pt.x) || float.IsNaN(pt.y) || float.IsNaN(pt.z)) return double.MaxValue;
        if (float.IsInfinity(pt.x) || float.IsInfinity(pt.y) || float.IsInfinity(pt.z)) return double.MaxValue;

        try
        {
            Vector3 F1, F2;
            GetFoci(c, out F1, out F2);
            double e1 = Vector3.Distance(pt, F1);
            double e2 = Vector3.Distance(pt, F2);

            Complex z = MapSingle(c, pt);
            if (z == Complex.Zero) return double.MaxValue;

            var l1 = FastLattice.NearestLatticePoint(z, c.t30);
            var l2 = FastLattice.NearestLatticePoint(z, c.t45);
            double g1 = (z - l1).Magnitude;
            double g2 = (z - l2).Magnitude;

            if (s.mean_e1 < 1e-12 || s.mean_e2 < 1e-12 || s.mean_g1 < 1e-12 || s.mean_g2 < 1e-12)
                return double.MaxValue;

            double logr1 = -e1 * e1 / (2 * s.mean_e1 * s.mean_e1) + g1 * g1 / (2 * s.mean_g1 * s.mean_g1);
            double logr2 = -e2 * e2 / (2 * s.mean_e2 * s.mean_e2) + g2 * g2 / (2 * s.mean_g2 * s.mean_g2);

            if (double.IsNaN(logr1) || double.IsNaN(logr2)) return double.MaxValue;

            double d1 = logr1 - s.mean_logr1;
            double d2 = logr2 - s.mean_logr2;
            return d1 * d1 + d2 * d2;
        }
        catch { return double.MaxValue; }
    }

    private static double OptimizeOneRound(Cache c, in Stats s, int nPhi = 9, int nT = 9, double spanPhi = 0.1, double spanT = 0.1)
    {
        if (s.residual == double.MaxValue) return 0;

        double totalDelta = 0;
        for (int i = 0; i < c.N; i++)
        {
            double phi0 = c.phi[i], t0 = c.t[i];
            double bestPhi = phi0, bestT = t0;
            double bestLoss = SingleLoss(c, RebuildOne(c, i), s);

            int np = c.canMovePhi[i] ? nPhi : 1;
            int nt = c.canMoveT[i] ? nT : 1;

            for (int ip = 0; ip < np; ip++)
            {
                double dphi = np == 1 ? 0 : -spanPhi + 2 * spanPhi * ip / (np - 1);
                double phiTry = phi0 + dphi;

                for (int it = 0; it < nt; it++)
                {
                    double dt = nt == 1 ? 0 : -spanT + 2 * spanT * it / (nt - 1);
                    double tTry = t0 + dt;

                    Vector3 pt = c.C
                        + (float)(c.rho[i] * Math.Cos(phiTry)) * c.e1
                        + (float)(c.rho[i] * Math.Sin(phiTry)) * c.e2
                        + (float)tTry * c.v3;

                    double loss = SingleLoss(c, pt, s);
                    if (loss < bestLoss) { bestLoss = loss; bestPhi = phiTry; bestT = tTry; }
                }
            }
            totalDelta += Math.Abs(bestPhi - phi0) + Math.Abs(bestT - t0);
            c.phi[i] = bestPhi;
            c.t[i] = bestT;
        }
        return totalDelta / c.N;
    }

    public static Result Refine(
        List<Vector3> points,
        Vector3 v3, Vector3 C,
        float d2, float rp,
        Complex t30, Complex t45,
        int[] supportIdx,
        int maxIter = 30, double tol = 1e-4,
        int nPhi = 9, int nT = 9,
        double spanPhi = 0.1, double spanT = 0.1)
    {
        var R = new Result { ok = false };
        if (points == null || points.Count < 4) { R.note = "点数不足"; return R; }

        var c = BuildCache(points, v3, C, d2, rp, t30, t45, supportIdx);
        R.rpFrozen = rp;

        var bestPhi = (double[])c.phi.Clone();
        var bestT = (double[])c.t.Clone();
        var s0 = ComputeStats(c);
        double bestResidual = s0.residual;
        R.residualBefore = s0.residual;

        double curSpanPhi = spanPhi, curSpanT = spanT;

        for (int iter = 0; iter < maxIter; iter++)
        {
            var sCur = ComputeStats(c);
            double delta = OptimizeOneRound(c, sCur, nPhi, nT, curSpanPhi, curSpanT);
            var sNow = ComputeStats(c);
            R.iterations = iter + 1;

            Debug.Log($"[Refiner] iter={iter}  Δ={delta:E3}  residual={sNow.residual:E6}  best={bestResidual:E6}");

            if (sNow.residual < bestResidual)
            {
                bestResidual = sNow.residual;
                Array.Copy(c.phi, bestPhi, c.N);
                Array.Copy(c.t, bestT, c.N);
            }
            else
            {
                Array.Copy(bestPhi, c.phi, c.N);
                Array.Copy(bestT, c.t, c.N);
                Debug.Log($"[Refiner] 回滚，早停 iter={iter}");
                break;
            }

            if (delta < tol) break;

            curSpanPhi *= 0.9;
            curSpanT *= 0.9;
        }

        // 最终用最优状态
        Array.Copy(bestPhi, c.phi, c.N);
        Array.Copy(bestT, c.t, c.N);

        R.residualAfter = bestResidual;
        R.points = RebuildAll(c);

        // 验证：所有点在圆内
        double maxRho = 0;
        foreach (var p in R.points)
        {
            Vector3 rel = p - C;
            double ti = Vector3.Dot(rel, c.v3);
            Vector3 perp = rel - (float)ti * c.v3;
            double rho = perp.magnitude;
            if (rho > maxRho) maxRho = rho;
        }
        R.maxRho = maxRho;

        R.ok = true;
        R.note = $"残差 {R.residualBefore:E3} → {R.residualAfter:E3}  " +
                 $"(iter={R.iterations}, maxRho={maxRho:F6}, rp={rp:F6})";
        return R;
    }
}
public static class UnifiedProbability
{
    public struct Result
    {
        // 3D 侧
        public float[] prob1_3D, prob2_3D;
        public float mean1_3D, mean2_3D;

        // 格侧
        public float[] prob1_grid, prob2_grid;
        public float mean1_grid, mean2_grid;

        // 逐点对数比（关键诊断量）
        public float[] logr1, logr2;

        // 残差 = Var(logr1) + Var(logr2)
        public double residual;
        public double mean_logr1, mean_logr2;
        public double std_logr1, std_logr2;

        public int validCount;
    }

    public static Result Compute(
        List<Vector3> points,
        Vector3 v3, Vector3 C,
        float d2, float rp,
        Complex t30, Complex t45)
    {
        int n = points.Count;
        var R = new Result();
        if (n == 0) return R;

        // ==========================================
        // 一、3D 侧
        // ==========================================
        var (F1, F2) = V3LatticeFitter.AxisFoci(v3, d2, rp, C);

        var e1 = new double[n];
        var e2 = new double[n];
        for (int i = 0; i < n; i++)
        {
            e1[i] = Vector3.Distance(points[i], F1);
            e2[i] = Vector3.Distance(points[i], F2);
        }

        double mean_e1 = 0, mean_e2 = 0;
        for (int i = 0; i < n; i++) { mean_e1 += e1[i]; mean_e2 += e2[i]; }
        mean_e1 /= n; mean_e2 /= n;
        if (mean_e1 < 1e-12) mean_e1 = 1e-12;
        if (mean_e2 < 1e-12) mean_e2 = 1e-12;

        R.mean1_3D = (float)mean_e1;
        R.mean2_3D = (float)mean_e2;

        R.prob1_3D = new float[n];
        R.prob2_3D = new float[n];
        for (int i = 0; i < n; i++)
        {
            R.prob1_3D[i] = (float)Math.Exp(-e1[i] * e1[i] / (2 * mean_e1 * mean_e1));
            R.prob2_3D[i] = (float)Math.Exp(-e2[i] * e2[i] / (2 * mean_e2 * mean_e2));
        }

        // ==========================================
        // 二、格侧
        // ==========================================
        var uvs = sjyzc.MapDoubleConeToLeaf(points, d2, rp, v3);
        var g1 = new double[n];
        var g2 = new double[n];
        for (int i = 0; i < n; i++)
        {
            var z = new Complex(uvs[i].x, uvs[i].y);
            var l1 = FastLattice.NearestLatticePoint(z, t30);
            var l2 = FastLattice.NearestLatticePoint(z, t45);
            g1[i] = (z - l1).Magnitude;
            g2[i] = (z - l2).Magnitude;
        }

        double mean_g1 = 0, mean_g2 = 0;
        for (int i = 0; i < n; i++) { mean_g1 += g1[i]; mean_g2 += g2[i]; }
        mean_g1 /= n; mean_g2 /= n;
        if (mean_g1 < 1e-12) mean_g1 = 1e-12;
        if (mean_g2 < 1e-12) mean_g2 = 1e-12;

        R.mean1_grid = (float)mean_g1;
        R.mean2_grid = (float)mean_g2;

        R.prob1_grid = new float[n];
        R.prob2_grid = new float[n];
        for (int i = 0; i < n; i++)
        {
            R.prob1_grid[i] = (float)Math.Exp(-g1[i] * g1[i] / (2 * mean_g1 * mean_g1));
            R.prob2_grid[i] = (float)Math.Exp(-g2[i] * g2[i] / (2 * mean_g2 * mean_g2));
        }

        // ==========================================
        // 三、对数比（方案 C）
        // ==========================================
        // logr1[i] = log(prob1_3D) − log(prob1_grid)
        //          = −e1²/(2·mean_e1²) + g1²/(2·mean_g1²)
        R.logr1 = new float[n];
        R.logr2 = new float[n];

        double inv2_me1_sq = 1.0 / (2 * mean_e1 * mean_e1);
        double inv2_me2_sq = 1.0 / (2 * mean_e2 * mean_e2);
        double inv2_mg1_sq = 1.0 / (2 * mean_g1 * mean_g1);
        double inv2_mg2_sq = 1.0 / (2 * mean_g2 * mean_g2);

        double s1 = 0, s1sq = 0, s2 = 0, s2sq = 0;
        for (int i = 0; i < n; i++)
        {
            double logr1 = -e1[i] * e1[i] * inv2_me1_sq + g1[i] * g1[i] * inv2_mg1_sq;
            double logr2 = -e2[i] * e2[i] * inv2_me2_sq + g2[i] * g2[i] * inv2_mg2_sq;

            R.logr1[i] = (float)logr1;
            R.logr2[i] = (float)logr2;

            s1 += logr1; s1sq += logr1 * logr1;
            s2 += logr2; s2sq += logr2 * logr2;
        }

        R.mean_logr1 = s1 / n;
        R.mean_logr2 = s2 / n;
        R.std_logr1 = Math.Sqrt(s1sq / n - R.mean_logr1 * R.mean_logr1);
        R.std_logr2 = Math.Sqrt(s2sq / n - R.mean_logr2 * R.mean_logr2);

        double var1 = s1sq / n - R.mean_logr1 * R.mean_logr1;
        double var2 = s2sq / n - R.mean_logr2 * R.mean_logr2;
        R.residual = var1 + var2;
        R.validCount = n;

        return R;
    }
}
public static class V3LatticeFitter
{
    // ============================================================
    // 主入口：在球面上搜索使残差最小的 v3
    // ============================================================
    public static Result Fit(
        List<Vector3> points,
        float d2, float rp, Vector3 C,
        Complex t30, Complex t45,
        Vector3 v3_init = default,
        int coarse = 20,
        int refine = 5)
    {
        var R = new Result { ok = false };

        if (points == null || points.Count < 4)
        {
            R.note = "点数不足";
            return R;
        }

        Vector3 v3 = (v3_init.sqrMagnitude > 1e-12f) ? v3_init.normalized : Vector3.up;
        double bestR = double.MaxValue;
        Vector3 bestV3 = v3;

        // ---- 第一轮：粗扫整个球面 ----
        Vector3 north = v3;
        Vector3 east = Vector3.Cross(north, Vector3.up).normalized;
        if (east.sqrMagnitude < 1e-8f)
            east = Vector3.Cross(north, Vector3.forward).normalized;
        Vector3 northEast = Vector3.Cross(north, east).normalized;

        for (int t = 0; t <= coarse; t++)
            for (int p = 0; p <= coarse * 2; p++)
            {
                double theta = Math.PI * t / coarse;
                double phi = 2 * Math.PI * p / (coarse * 2);
                Vector3 v = Mathf.Cos((float)theta) * north
                          + Mathf.Sin((float)theta) * (Mathf.Cos((float)phi) * east
                                                     + Mathf.Sin((float)phi) * northEast);

                double r = Residual(points, v, d2, rp, C, t30, t45);
                if (r < bestR) { bestR = r; bestV3 = v; }
            }

        // ---- 第二轮：局部细化 ----
        for (int round = 0; round < refine; round++)
        {
            double step = Mathf.PI / coarse / Mathf.Pow(2, round + 1);
            for (int t = -3; t <= 3; t++)
                for (int p = -3; p <= 3; p++)
                {
                    Vector3 v = RotateOnSphere(bestV3, t * step, p * step);
                    double r = Residual(points, v, d2, rp, C, t30, t45);
                    if (r < bestR) { bestR = r; bestV3 = v; }
                }
        }

        // ---- 填结果 ----
        var (f1, f2) = AxisFoci(bestV3, d2, rp, C);
        R.ok = true;
        R.v3 = bestV3;
        R.f1 = f1;
        R.f2 = f2;
        R.residual = bestR;
        R.note = $"残差 = {bestR:E3}";
        return R;
    }

    // ============================================================
    // 残差：距离比值的一致性
    // ============================================================
    public static double Residual(
     List<Vector3> points, Vector3 v3,
     float d2, float rp, Vector3 C,
     Complex t30, Complex t45)
    {
        var U = UnifiedProbability.Compute(points, v3, C, d2, rp, t30, t45);
        return U.residual;
    }
    // ============================================================
    // 轴约束焦点
    // ============================================================
    public static (Vector3 f1, Vector3 f2) AxisFoci(
        Vector3 v3, float d2, float rp, Vector3 C)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2Rad);
        float e3 = (float)(Math.Cos(d2Rad) * 2.0 / (1.0 + Math.Sin(d2Rad)));
        float c = h * e3;
        Vector3 ax = v3.normalized;
        return (C + (h + c) * ax, C + (h - c) * ax);
    }

    // ============================================================
    // 球面上旋转
    // ============================================================
    public static Vector3 RotateOnSphere(Vector3 v, double dTheta, double dPhi)
    {
        Vector3 east = Vector3.Cross(v, Vector3.up).normalized;
        if (east.sqrMagnitude < 1e-8f)
            east = Vector3.Cross(v, Vector3.forward).normalized;
        Vector3 northEast = Vector3.Cross(v, east).normalized;

        Vector3 delta = (float)(dTheta * Math.Cos(dPhi)) * east
                      + (float)(dTheta * Math.Sin(dPhi)) * northEast;
        return (v + delta).normalized;
    }

    // ============================================================
    // 结果容器
    // ============================================================
    public struct Result
    {
        public bool ok;
        public string note;
        public Vector3 v3;
        public Vector3 f1, f2;
        public double residual;
    }
}