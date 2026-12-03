using System.Collections;
using System.Collections.Generic;
using UnityEngine;

// ============================================================================
// d3d_v4调用更新版 —— 调用入口更新到 AlternateRefineV4 (v4 定稿链路)
//   变更点:
//     1) 主循环调用 AlternateRefineV4.Run(联合概率 + q_align + 梯度反传)
//     2) 诊断改用 JointProbV4.Compute(格侧不乘四元数 / 椭球侧乘 q_align*q_point)
//     3) 输出逐点累计局部四元数 qPoints 与整体对齐四元数 qAlign
//     4) 旧 AlternateRefineV2 / JointGridProbability 调用全部移除
//   保留不动: rpV3.Solve / V3LatticeFitter.Fit / AxisFoci / test.ComputeTaus
// ============================================================================
public class db3_v2 : MonoBehaviour
{
    private void Start()
    {
        var vlist = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vlist.Vector3List;

        float d2 = 44.7135272767f;
        var r = new rpV3(points).Solve(phi0Deg: 0f, d2Deg: d2, iterateV3: true);
        if (!r.ok) { Debug.LogError("[Init] rpV3 失败: " + r.note); return; }

        var (t30, t45) = test.ComputeTaus();

        // 初值: 旧 Fit 只跑一次给出"等效轴"方向参考, 之后不再更新真轴
        var fit0 = V3LatticeFitter.Fit(points, d2, r.rp, r.C, t30, t45,
                                       v3_init: r.v3, coarse: 20, refine: 5);
        Vector3 fitv3Init = fit0.ok ? fit0.v3 : r.v3;

        // ★ v4: 联合概率 + 整体四元数 + 梯度反传 (rpV3 先调, d2 后调)
        var alt = AlternateRefineV4.Run(
            points, r, fitv3Init, t30, t45, d2,
            maxIter: 40,
            tolResidual: 1e-7,
            noUpdateCap: 3,
            maxStepDeg: 8f,
            maxAxisDeg: 1.5f,
            maxD2StepDeg: 2.0f,
            verbose: true);

        Debug.Log("[Final] " + alt.note);
        Debug.Log(string.Format("[Final] d2={0:F5}  rpV3=({1:F4},{2:F4},{3:F4})  rp={4:F6}  C=({5:F4},{6:F4},{7:F4})",
                                alt.d2, alt.rpV3.x, alt.rpV3.y, alt.rpV3.z, alt.rp,
                                alt.C.x, alt.C.y, alt.C.z));
        Debug.Log(string.Format("[Final] qAlign=({0:F4},{1:F4},{2:F4},{3:F4})  残差 {4:E6} -> {5:E6}",
                                alt.qAlignLast.x, alt.qAlignLast.y, alt.qAlignLast.z, alt.qAlignLast.w,
                                alt.residualBefore, alt.residualAfter));

        // 诊断: v4 联合概率口径 (格侧不乘 / 椭球侧乘 q_align*q_point_i)
        var J = JointProbV4.Compute(alt.points, alt.qPoints, alt.qAlignLast,
                                    alt.rpV3, alt.C, alt.d2, alt.rp, t30, t45);
        Debug.Log(string.Format("[Diag] 联合残差={0:E6}  高斯均值={1:E3}  拉普拉斯均值={2:E3}  有效点={3}/{4}",
                                J.residual, J.gaussMean, J.lapMean, J.validCount, alt.points.Count));

        // 逐点输出: 联合残差 + 累计局部四元数 (供实际位置还原)
        for (int i = 0; i < alt.points.Count; i++)
        {
            Quaternion qi = alt.qPoints[i];
            float ang = 2f * Mathf.Acos(Mathf.Clamp(Mathf.Abs(qi.w), -1f, 1f)) * Mathf.Rad2Deg;
            Debug.Log(string.Format("[Point {0}] e={1:E3}  q_point=({2:F4},{3:F4},{4:F4},{5:F4})  累计转角={6:F3}deg",
                                    i, J.e[i], qi.x, qi.y, qi.z, qi.w, ang));
        }

        // 不变量核查: rho 覆盖
        double maxRho = 0;
        foreach (var p in alt.points)
        {
            Vector3 rel = p - alt.C;
            float ti = Vector3.Dot(rel, alt.rpV3);
            Vector3 perp = rel - ti * alt.rpV3;
            if (perp.magnitude > maxRho) maxRho = perp.magnitude;
        }
        Debug.Log(string.Format("[Check] max rho = {0:F6}, rp = {1:F6}, {2}",
                                maxRho, alt.rp,
                                maxRho <= alt.rp * 1.0001f ? "OK" : "超限!"));
    }
}
