using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class sjytext : MonoBehaviour
{
    private void Start()
    {
        var vlist = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vlist.Vector3List;

        // 2. 先用 rpV3 拿到 (d2, rp, C, v3_init)
        float d2 = 44.7135272767f;
        var r = new rpV3(points).Solve(phi0Deg: 0f, d2Deg: d2, iterateV3: true);
        if (!r.ok) { Debug.LogError(r.note); return; }

        // 3. 算两个格参数
        var (t30, t45) = test.ComputeTaus();
        // 4. 用 V3LatticeFitter 找最优 v3
        var fit = V3LatticeFitter.Fit(
            points,
            d2, r.rp, r.C,
            t30, t45,
            v3_init: r.v3,
            coarse: 20, refine: 5);
        Vector3 v3_old = r.v3.normalized;
        Vector3 v3_new = fit.v3.normalized;
        Debug.Log(v3_new);
        Quaternion Q = Quaternion.FromToRotation(v3_old, v3_new);
        //var mxl = new mxl();
        //mxl.Fit(rs, x1: 1.279, x2: 1.0);
        //var result = SolveTauA.Solve(mxl, mode: 1);
      
        Debug.Log($"ok = {fit.ok}");
        Debug.Log($"v3  = {fit.v3}");
        Debug.Log($"f1  = {fit.f1}");
        Debug.Log($"f2  = {fit.f2}");
        Debug.Log($"残差 = {fit.residual:E3}");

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
}
