using System.Collections.Generic;
using UnityEngine;

using System;
using System.Numerics;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;

public class db3 : MonoBehaviour
{
    private void Start()
    {
        // ============================================================
        // 1. 读点云
        // ============================================================
        var vlist = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vlist.Vector3List;
        Debug.Log($"[Init] N = {points.Count}");

        // ============================================================
        // 2. rpV3 求 (d2, rp, C, v3_init)
        // ============================================================
        float d2 = 44.7135272767f;
        var r = new rpV3(points).Solve(phi0Deg: 0f, d2Deg: d2, iterateV3: true);
        if (!r.ok) { Debug.LogError("[Init] rpV3 失败: " + r.note); return; }

        Debug.Log($"[Init] r.v3 = ({r.v3.x:F4},{r.v3.y:F4},{r.v3.z:F4})");
        Debug.Log($"[Init] r.C  = ({r.C.x:F4},{r.C.y:F4},{r.C.z:F4})");
        Debug.Log($"[Init] r.rp = {r.rp:F6}");

        // ============================================================
        // 3. 格参数
        // ============================================================
        var (t30, t45) = test.ComputeTaus();

        // ============================================================
        // 4. 初次 Fit
        // ============================================================
        var fit0 = V3LatticeFitter.Fit(
            points, d2, r.rp, r.C, t30, t45,
            v3_init: r.v3, coarse: 20, refine: 5);

        Debug.Log($"[Init] fit.v3 = ({fit0.v3.x:F4},{fit0.v3.y:F4},{fit0.v3.z:F4})  " +
                  $"residual = {fit0.residual:E6}  ok = {fit0.ok}");

        if (!fit0.ok) { Debug.LogError("[Init] Fit 失败: " + fit0.note); return; }

        // ============================================================
        // 5. 交替优化
        // ============================================================
        var alt = AlternateRefine.Run(
            points, fit0, r, t30, t45, d2,
            maxOuter: 15,
            tolResidual: 1e-7,
            coarse: 60,
            searchRange: 30f,
            maxRefineRetry: 3,
            minSearchRange: 5f,
            verbose: true);

        Debug.Log($"[Final] {alt.note}");
        Debug.Log($"[Final] fit.v3 = ({alt.fit.v3.x:F4},{alt.fit.v3.y:F4},{alt.fit.v3.z:F4})");
        Debug.Log($"[Final] r.v3  = ({r.v3.x:F4},{r.v3.y:F4},{r.v3.z:F4})");

        // ============================================================
        // 6. 最终诊断
        // ============================================================
        var U_final = UnifiedProbability.Compute(
            alt.points, alt.fit.v3, r.C, d2, r.rp, t30, t45);

        Debug.Log("=== 最终诊断 ===");
        Debug.Log($"3D  mean_e1 = {U_final.mean1_3D:F6},  mean_e2 = {U_final.mean2_3D:F6}");
        Debug.Log($"格  mean_g1 = {U_final.mean1_grid:F6},  mean_g2 = {U_final.mean2_grid:F6}");
        Debug.Log($"logr1: mean = {U_final.mean_logr1:F6}, std = {U_final.std_logr1:F6}");
        Debug.Log($"logr2: mean = {U_final.mean_logr2:F6}, std = {U_final.std_logr2:F6}");
        Debug.Log($"残差 = {U_final.residual:E6}");

        // 验证 rp 未超限
        double maxRho = 0;
        foreach (var p in alt.points)
        {
            Vector3 rel = p - r.C;
            float ti = Vector3.Dot(rel, r.v3);
            Vector3 perp = rel - ti * r.v3;
            if (perp.magnitude > maxRho) maxRho = perp.magnitude;
        }
        Debug.Log($"[Check] max rho = {maxRho:F6},  r.rp = {r.rp:F6},  " +
                  $"{(maxRho <= r.rp * 1.0001f ? "OK" : "超限!")}");

        // ============================================================
        // 7. 残差曲面诊断（11×11）
        // ============================================================
        var v3_star = alt.fit.v3;
        double r_center = V3LatticeFitter.Residual(
            alt.points, v3_star, d2, r.rp, r.C, t30, t45);
        Debug.Log($"=== 残差曲面诊断 === 中心 residual = {r_center:E6}");

        double[,] grid = new double[11, 11];
        double minR = double.MaxValue, maxR = double.MinValue;

        for (int t = -5; t <= 5; t++)
        {
            for (int p = -5; p <= 5; p++)
            {
                double dTheta = t * 0.02;
                double dPhi = p * 0.02;
                Vector3 v = V3LatticeFitter.RotateOnSphere(v3_star, dTheta, dPhi);
                double rr = V3LatticeFitter.Residual(alt.points, v, d2, r.rp, r.C, t30, t45);
                grid[t + 5, p + 5] = rr;
                if (rr < minR) minR = rr;
                if (rr > maxR) maxR = rr;
            }
        }

        Debug.Log($"网格残差: min={minR:E6}, max={maxR:E6}, 幅度={maxR - minR:E3}");
        Debug.Log($"相对变化: (max-min)/center = {(maxR - minR) / Math.Max(r_center, 1e-30):E3}");

        var sb = new System.Text.StringBuilder();
        sb.AppendLine("残差网格 (行=dTheta, 列=dPhi):");
        for (int t = 0; t < 11; t++)
        {
            for (int p = 0; p < 11; p++)
                sb.Append($"{grid[t, p]:F3} ");
            sb.AppendLine();
        }
        Debug.Log(sb.ToString());
    }
}
public static class ConeLeafMapWorldY
{
    private static readonly Dictionary<float, float> _theta2Cache = new();

    public static float GetTheta2(float d2Deg)
    {
        if (_theta2Cache.TryGetValue(d2Deg, out float cached)) return cached;
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        float t2 = 0f;
        foreach (var z in ComplexAngleSolver.FindAllSolutions(d2Rad))
        {
            float a2 = Mathf.Abs((float)ComplexToAngle.Jd2ToAngleRadius(z).angle);
            if (a2 > Mathf.PI / 2f) a2 = Mathf.PI - a2;
            if (a2 > t2) t2 = a2;
        }
        _theta2Cache[d2Deg] = t2;
        return t2;
    }

    public static Vector2[] Map(List<Vector3> points, float d2, float rp, Vector3 v3)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2Rad);
        float H = Mathf.PI * rp * Mathf.Sin(d2Rad);
        float theta2 = GetTheta2(d2);   // th2 仍用全局 theta2（展开几何定义）

        var uvs = new Vector2[points.Count];
        for (int i = 0; i < points.Count; i++)
            uvs[i] = MapOne(points[i], theta2, h, H, rp, d2Rad, v3);
        return uvs;
    }

    public static Vector2 MapOne(
        Vector3 point, float theta2, float h, float H,
        float rp, float d2Rad, Vector3 v3)
    {
        // ===== 1) 展开几何：th2 用全局 theta2（定义“高度 → 展开宽度”）=====
        Vector3[] v = sjyzc.th2(theta2, point.y);
        if (v == null || v.Length < 2) return Vector2.zero;

        float h1 = Vector3.Distance(v[0], v[1]);
        if (Mathf.Abs(h) < 1e-9f) return Vector2.zero;
        float y = h1 / h;
        if (float.IsNaN(y) || float.IsInfinity(y)) return Vector2.zero;

        Vector3 u2 = (v[0] - v[1]).normalized;
        Quaternion q = Quaternion.FromToRotation(v3, u2);

        Vector3 v_ = new Vector3(point.x * y, point.y * y, point.z * y);
        v_ = q * v_;

        Vector3 Cl = new Vector3(0, y * H, 0);
        float c2 = v_.magnitude;
        if (c2 < 1e-9f) return Vector2.zero;
        double yH = y * H;
        if (Math.Abs(yH) < 1e-12) return Vector2.zero;

        // ===== 2) ★ 逐点实际夹角：替代全局 theta2，保方位角 =====
        double dot = Vector3.Dot(v_, Cl);
        double g_actual = Math.Abs(dot) / (c2 * Math.Abs(yH));
        g_actual = Math.Min(1.0, Math.Max(0.0, g_actual));
        double theta2_point = Math.Acos(g_actual);

        // ===== 3) 用逐点夹角参数化椭圆：k、a_ell、c3 同源且含方位角 =====
        double k, a_ell, c3;
        sjyzc.ComputeEllipseParams(c2, yH, theta2_point, out k, out a_ell, out c3);
        if (double.IsNaN(k) || double.IsInfinity(k) || k < 0 || k > 1.0 - 1e-9)
            return Vector2.zero;
        if (double.IsNaN(a_ell) || a_ell < 1e-12) return Vector2.zero;

        // ===== 4) t = SolveTFromE(c2/a_ell, k)（c3 在比例里被约掉）=====
        double Efull = Carlsonfk.E(k);
        double periodE = 4.0 * Efull;
        if (periodE < 1e-15) return Vector2.zero;
        double u = Math.Min(periodE, Math.Max(0.0, c2 / a_ell));
        double t = sjyzc.SolveTFromE(u, k);
        if (double.IsNaN(t) || double.IsInfinity(t)) return Vector2.zero;

        // ===== 5) Rs 与 nth4 一致 =====
        float Rs = Mathf.Pow(c2 / rp, 1.0f / Mathf.Sin(d2Rad));
        if (float.IsNaN(Rs) || float.IsInfinity(Rs)) return Vector2.zero;

        return new Vector2(Rs * Mathf.Cos((float)t), Rs * Mathf.Sin((float)t));
    }
}
public class PointsRefiner3
{
    public rpV3.Result r;
    public Complex t30, t45;
    public float d2;
    public V3LatticeFitter.Result fit;
    public float s1, s2, s3, s4;

    private float theta2;

    public PointsRefiner3(V3LatticeFitter.Result fit, rpV3.Result r,
                          Complex t30, Complex t45, float d2)
    {
        this.fit = fit;
        this.r = r;
        this.t30 = t30;
        this.t45 = t45;
        this.d2 = d2;
        this.theta2 = ConeLeafMapWorldY.GetTheta2(d2);
    }

    public void UpdateFit(V3LatticeFitter.Result newFit) { this.fit = newFit; }

    public Vector3 Rotate(Vector3 point0, float nDeg)
    {
        Quaternion q = Quaternion.AngleAxis(nDeg, r.v3.normalized);
        return r.C + q * (point0 - r.C);
    }

    public void RecomputeStats(List<Vector3> points)
    {
        int n = points.Count;
        if (n == 0) { s1 = s2 = s3 = s4 = 1e-9f; return; }

        s1 = 0f; s2 = 0f; s3 = 0f; s4 = 0f;

        for (int i = 0; i < n; i++)
        {
            s1 += Vector3.Distance(points[i], fit.f1);
            s2 += Vector3.Distance(points[i], fit.f2);
        }
        s1 /= n; s2 /= n;

        var uvs = ConeLeafMapWorldY.Map(points, d2, r.rp, fit.v3);
        for (int i = 0; i < n; i++)
        {
            Complex z = new Complex(uvs[i].x, uvs[i].y);
            Complex l1 = FastLattice.NearestLatticePoint(z, t30);
            Complex l2 = FastLattice.NearestLatticePoint(z, t45);
            s3 += (float)(z - l1).Magnitude;
            s4 += (float)(z - l2).Magnitude;
        }
        s3 /= n; s4 /= n;

        if (s1 < 1e-9f) s1 = 1e-9f;
        if (s2 < 1e-9f) s2 = 1e-9f;
        if (s3 < 1e-9f) s3 = 1e-9f;
        if (s4 < 1e-9f) s4 = 1e-9f;
    }

    private void ComputeT(List<Vector3> points, out double T1, out double T2)
    {
        int n = points.Count;
        T1 = 0; T2 = 0;
        if (n == 0) return;

        for (int i = 0; i < n; i++)
        {
            Vector3 p0 = points[i];
            float ty1 = Vector3.Distance(p0, fit.f1);
            float ty2 = Vector3.Distance(p0, fit.f2);

            Vector2 v2 = Ma2(p0, r.C, d2, r.rp, fit.v3);
            Complex zs = new Complex(v2.x, v2.y);
            Complex l1 = FastLattice.NearestLatticePoint(zs, t30);
            Complex l2 = FastLattice.NearestLatticePoint(zs, t45);
            float ty3 = (float)(zs - l1).Magnitude;
            float ty4 = (float)(zs - l2).Magnitude;

            T1 += -(ty1 * ty1) / (2.0 * s1 * s1) + (ty3 * ty3) / (2.0 * s3 * s3);
            T2 += -(ty2 * ty2) / (2.0 * s2 * s2) + (ty4 * ty4) / (2.0 * s4 * s4);
        }
        T1 /= n;
        T2 /= n;
    }

    public float Loss(Vector3 point0, float nDeg,
                      Complex d1z_fixed, Complex d2z_fixed,
                      double T1, double T2,
                      out float gl1, out float gl2,
                      out float gl3, out float gl4)
    {
        Vector3 pRot = Rotate(point0, nDeg);

        float ty1 = Vector3.Distance(pRot, fit.f1);
        float ty2 = Vector3.Distance(pRot, fit.f2);
        gl1 = (float)Math.Exp(-(ty1 * ty1) / (2.0 * s1 * s1));
        gl2 = (float)Math.Exp(-(ty2 * ty2) / (2.0 * s2 * s2));

        Vector2 v2 = Ma2(pRot, r.C, d2, r.rp, fit.v3);
        Complex zs = new Complex(v2.x, v2.y);

        float ty3 = (float)(zs - d1z_fixed).Magnitude;
        float ty4 = (float)(zs - d2z_fixed).Magnitude;
        gl3 = (float)Math.Exp(-(ty3 * ty3) / (2.0 * s3 * s3));
        gl4 = (float)Math.Exp(-(ty4 * ty4) / (2.0 * s4 * s4));

        double logr1 = -(ty1 * ty1) / (2.0 * s1 * s1) + (ty3 * ty3) / (2.0 * s3 * s3);
        double logr2 = -(ty2 * ty2) / (2.0 * s2 * s2) + (ty4 * ty4) / (2.0 * s4 * s4);

        double e1 = logr1 - T1;
        double e2 = logr2 - T2;
        return (float)(e1 * e1 + e2 * e2);
    }

    public float Loss(Vector3 p0, float n,
                      Complex d1z, Complex d2z,
                      double T1, double T2)
        => Loss(p0, n, d1z, d2z, T1, T2, out _, out _, out _, out _);

    public float SolvePointN(Vector3 point0,
                             Complex d1z_fixed, Complex d2z_fixed,
                             double T1, double T2,
                             out float bestLoss,
                             float searchRange = 30f,
                             int coarse = 60,
                             int refineRounds = 3,
                             int refineSamples = 11)
    {
        float dN = 2f * searchRange / coarse;
        float bestN = 0f;
        bestLoss = float.MaxValue;

        for (int i = 0; i <= coarse; i++)
        {
            float n = -searchRange + i * dN;
            float L = Loss(point0, n, d1z_fixed, d2z_fixed, T1, T2);
            if (L < bestLoss) { bestLoss = L; bestN = n; }
        }

        float span = dN;
        for (int k = 0; k < refineRounds; k++)
        {
            float center = bestN;
            for (int i = -(refineSamples / 2); i <= refineSamples / 2; i++)
            {
                float n = center + i * span / (refineSamples - 1);
                float L = Loss(point0, n, d1z_fixed, d2z_fixed, T1, T2);
                if (L < bestLoss) { bestLoss = L; bestN = n; }
            }
            span /= 2f;
        }
        return bestN;
    }

    public List<Vector3> RefineOnce(List<Vector3> points,
                                    int coarse = 60,
                                    int refineRounds = 3,
                                    float searchRange = 30f,
                                    bool verbose = false)
    {
        double T1, T2;
        ComputeT(points, out T1, out T2);

        var newPoints = new List<Vector3>(points.Count);
        int nZeroMove = 0;
        float nSum = 0f;

        for (int i = 0; i < points.Count; i++)
        {
            Vector3 p0 = points[i];

            Vector2 v2_0 = Ma2(p0, r.C, d2, r.rp, fit.v3);
            Complex zs0 = new Complex(v2_0.x, v2_0.y);
            Complex d1z_fixed = FastLattice.NearestLatticePoint(zs0, t30);
            Complex d2z_fixed = FastLattice.NearestLatticePoint(zs0, t45);

            float bestLoss;
            float nBest = SolvePointN(p0, d1z_fixed, d2z_fixed, T1, T2,
                                      out bestLoss, searchRange, coarse, refineRounds, 11);

            if (Mathf.Abs(nBest) < 1e-6f) nZeroMove++;
            nSum += Mathf.Abs(nBest);

            newPoints.Add(Rotate(p0, nBest));
        }

        if (verbose)
            Debug.Log($"[RefineOnce] N={points.Count}  " +
                      $"mean|n|={nSum / points.Count:F3}°  " +
                      $"零移动={nZeroMove}  " +
                      $"T1={T1:F4}  T2={T2:F4}");

        return newPoints;
    }

    public Vector2 Ma2(Vector3 point, Vector3 C, float d2, float rp, Vector3 v3)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float hh = rp * Mathf.Cos(d2Rad);
        float HH = Mathf.PI * rp * Mathf.Sin(d2Rad);
        return ConeLeafMapWorldY.MapOne(point, theta2, hh, HH, rp, d2Rad, v3);
    }
}
public static class AlternateRefine
{
    public struct Result
    {
        public List<Vector3> points;
        public V3LatticeFitter.Result fit;
        public double residualBefore, residualAfter;
        public int outerIterations;
        public bool converged;
        public string note;
    }
    public static Result Run(
    List<Vector3> pointsIn,
    V3LatticeFitter.Result fitInit,
    rpV3.Result r,
    Complex t30, Complex t45,
    float d2,
    int maxOuter = 15,
    double tolResidual = 1e-7,
    int coarse = 60,
    float searchRange = 30f,
    int maxRefineRetry = 3,
    float minSearchRange = 5f,
    // ★ 新增
    float v3StableThreshold = 1e-4f,
    int stableRoundsBeforeSkip = 2,
    bool verbose = true)
    {
        var R = new Result();
        var points = new List<Vector3>(pointsIn);
        var fit = fitInit;

        var refiner = new PointsRefiner3(fit, r, t30, t45, d2);

        var bestPoints = new List<Vector3>(points);
        var bestFit = fit;
        double bestRes = V3LatticeFitter.Residual(points, fit.v3, d2, r.rp, r.C, t30, t45);
        R.residualBefore = bestRes;

        if (verbose)
            Debug.Log($"[Alternate] 起始 residual = {bestRes:E6}  " +
                      $"fit.v3 = ({fit.v3.x:F4},{fit.v3.y:F4},{fit.v3.z:F4})");

        int noImproveStreak = 0;

        // ★ 新增：v3 稳定跟踪
        int stableV3Count = 0;
        bool fitSkipped = false;

        for (int k = 0; k < maxOuter; k++)
        {
            refiner.UpdateFit(fit);
            refiner.RecomputeStats(points);

            // ============================================================
            // 1) 局部：RefineOnce
            // ============================================================
            double curSearchRange = searchRange;
            List<Vector3> localPoints = null;
            double localRes = double.MaxValue;
            int retry = 0;

            while (retry <= maxRefineRetry)
            {
                var trial = refiner.RefineOnce(
                    points, coarse, 3, (float)curSearchRange, verbose && retry == 0);
                double trialRes = V3LatticeFitter.Residual(
                    trial, fit.v3, d2, r.rp, r.C, t30, t45);

                if (verbose)
                    Debug.Log($"[Alt-local] iter={k} retry={retry} " +
                              $"range={curSearchRange:F1}°  " +
                              $"localRes={trialRes:E6}  best={bestRes:E6}");

                if (trialRes < bestRes)
                {
                    localPoints = trial;
                    localRes = trialRes;
                    break;
                }

                curSearchRange *= 0.5f;
                if (curSearchRange < minSearchRange) break;
                retry++;
            }

            if (localPoints == null)
            {
                if (verbose)
                    Debug.Log($"[Alt] iter={k} RefineOnce 多次重试仍推歪，停止");
                R.converged = true;
                break;
            }

            // ============================================================
            // 2) 全局：Fit —— ★ 如果 v3 已稳定就跳过
            // ============================================================
            V3LatticeFitter.Result newFit;

            if (!fitSkipped)
            {
                newFit = V3LatticeFitter.Fit(
                    localPoints, d2, r.rp, r.C, t30, t45,
                    v3_init: fit.v3, coarse: 20, refine: 5);

                float dV3 = newFit.ok ? (newFit.v3 - fit.v3).magnitude : 0f;

                if (verbose)
                    Debug.Log($"[Alt-Fit] iter={k}  " +
                              $"v3_before=({fit.v3.x:F4},{fit.v3.y:F4},{fit.v3.z:F4})  " +
                              $"v3_after =({newFit.v3.x:F4},{newFit.v3.y:F4},{newFit.v3.z:F4})  " +
                              $"Δv3={dV3:E3}  ok={newFit.ok}");

                // ★ 稳定判据
                if (newFit.ok && dV3 < v3StableThreshold)
                {
                    stableV3Count++;
                    if (stableV3Count >= stableRoundsBeforeSkip)
                    {
                        fitSkipped = true;
                        if (verbose)
                            Debug.Log($"[Alt] iter={k} v3 连续 {stableV3Count} 轮稳定 " +
                                      $"(Δv3 < {v3StableThreshold:E1})，跳过后续 Fit");
                    }
                }
                else
                {
                    stableV3Count = 0;
                }
            }
            else
            {
                // ★ 跳过 Fit：直接用当前 fit，globalRes 视为 localRes
                newFit = fit;
                if (verbose)
                    Debug.Log($"[Alt-Fit] iter={k} 跳过 Fit（v3 已稳定）");
            }

            // ============================================================
            // 3) 计算 globalRes
            // ============================================================
            double globalRes;
            if (fitSkipped)
            {
                // 跳过 Fit → v3 不变 → globalRes = localRes
                globalRes = localRes;
            }
            else
            {
                globalRes = newFit.ok ? newFit.residual : double.MaxValue;
            }

            if (verbose)
                Debug.Log($"[Alternate] iter={k}  " +
                          $"local:{localRes:E6}  global:{globalRes:E6}  best:{bestRes:E6}");

            // ============================================================
            // 4) 接受 / 拒绝
            // ============================================================
            bool acceptFull;
            bool acceptPoints;

            if (fitSkipped)
            {
                // ★ 跳过 Fit 时，没有"新 v3"的概念——只接受点云
                acceptFull = false;
                acceptPoints = localRes < bestRes - tolResidual;
            }
            else
            {
                acceptFull = newFit.ok && globalRes < bestRes - tolResidual;
                acceptPoints = localRes < bestRes - tolResidual;
            }

            if (acceptFull)
            {
                points = localPoints;
                fit = newFit;
                bestPoints = new List<Vector3>(localPoints);
                bestFit = newFit;
                bestRes = globalRes;
                noImproveStreak = 0;
            }
            else if (acceptPoints)
            {
                points = localPoints;
                bestPoints = new List<Vector3>(localPoints);
                bestRes = localRes;
                noImproveStreak = 0;
                if (verbose)
                    Debug.Log($"[Alt] iter={k} 只接受点云，v3 保持不动");
            }
            else
            {
                noImproveStreak++;
                if (verbose)
                    Debug.Log($"[Alt] iter={k} 无改善 (streak={noImproveStreak})");

                if (noImproveStreak >= 2)
                {
                    if (verbose)
                        Debug.Log($"[Alt] 连续 {noImproveStreak} 轮无改善，停止");
                    R.converged = true;
                    break;
                }
            }

            R.outerIterations = k + 1;
        }

        R.points = bestPoints;
        R.fit = bestFit;
        R.residualAfter = bestRes;
        R.note = $"残差 {R.residualBefore:E3} → {R.residualAfter:E3}, " +
                 $"iter={R.outerIterations}" +
                 (fitSkipped ? $" (Fit 从第 {stableRoundsBeforeSkip} 轮稳定后跳过)" : "") +
                 (R.converged ? " (收敛)" : "");
        return R;
    }

}
public static class UnifiedProbability
{
    public struct Result
    {
        public float[] prob1_3D, prob2_3D;
        public float mean1_3D, mean2_3D;

        public float[] prob1_grid, prob2_grid;
        public float mean1_grid, mean2_grid;

        public float[] logr1, logr2;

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

        // ========== 一、3D 侧 ==========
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

        // ========== 二、格侧：★ 统一到 ConeLeafMapWorldY ==========
        var uvs = ConeLeafMapWorldY.Map(points, d2, rp, v3);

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

        // ========== 三、对数比 + 残差 ==========
        R.logr1 = new float[n];
        R.logr2 = new float[n];

        double inv2_me1_sq = 1.0 / (2 * mean_e1 * mean_e1);
        double inv2_me2_sq = 1.0 / (2 * mean_e2 * mean_e2);
        double inv2_mg1_sq = 1.0 / (2 * mean_g1 * mean_g1);
        double inv2_mg2_sq = 1.0 / (2 * mean_g2 * mean_g2);

        double s1sum = 0, s1sq = 0, s2sum = 0, s2sq = 0;
        for (int i = 0; i < n; i++)
        {
            double logr1 = -e1[i] * e1[i] * inv2_me1_sq + g1[i] * g1[i] * inv2_mg1_sq;
            double logr2 = -e2[i] * e2[i] * inv2_me2_sq + g2[i] * g2[i] * inv2_mg2_sq;

            R.logr1[i] = (float)logr1;
            R.logr2[i] = (float)logr2;

            s1sum += logr1; s1sq += logr1 * logr1;
            s2sum += logr2; s2sq += logr2 * logr2;
        }

        R.mean_logr1 = s1sum / n;
        R.mean_logr2 = s2sum / n;

        // ★ Math.Max 保护，防 NaN
        double var1 = Math.Max(0.0, s1sq / n - R.mean_logr1 * R.mean_logr1);
        double var2 = Math.Max(0.0, s2sq / n - R.mean_logr2 * R.mean_logr2);
        R.std_logr1 = Math.Sqrt(var1);
        R.std_logr2 = Math.Sqrt(var2);
        R.residual = var1 + var2;
        R.validCount = n;

        return R;
    }
}
public static class V3LatticeFitter
{
    public struct Result
    {
        public bool ok;
        public string note;
        public Vector3 v3;
        public Vector3 f1, f2;
        public double residual;
    }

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

        for (int round = 0; round < refine; round++)
        {
            double step = Mathf.PI / coarse / Mathf.Pow(2, round + 1);
            for (int t = -3; t <= 3; t++)
                for (int p = -3; p <= 3; p++)
                {
                    if (t == 0 && p == 0) continue;
                    Vector3 v = RotateOnSphere(bestV3, t * step, p * step);
                    double r = Residual(points, v, d2, rp, C, t30, t45);
                    if (r < bestR) { bestR = r; bestV3 = v; }
                }
        }

        var (f1, f2) = AxisFoci(bestV3, d2, rp, C);
        R.ok = true;
        R.v3 = bestV3;
        R.f1 = f1;
        R.f2 = f2;
        R.residual = bestR;
        R.note = $"残差 = {bestR:E3}";
        return R;
    }

    public static double Residual(
        List<Vector3> points, Vector3 v3,
        float d2, float rp, Vector3 C,
        Complex t30, Complex t45)
    {
        var U = UnifiedProbability.Compute(points, v3, C, d2, rp, t30, t45);
        return U.residual;
    }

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
}
