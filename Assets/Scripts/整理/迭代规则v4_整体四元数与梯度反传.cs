// ============================================================
// 迭代规则 v4 —— 整体四元数 + 局部累计四元数 + 解析梯度反传
//   (需配合原 fitv3.cs / rpV3.cs 中的
//    ConeLeafMapWorldY, V3LatticeFitter, FastLattice, rpV3 使用)
//
//   相对 v2 的三项修正:
//   [修正1] 椭球概率通道必须乘整体四元数:
//       格概率通道: z = Map(P_原始)            -> g1,g2 -> p1*p2  (不乘, 保持共形口径)
//       椭球概率通道: P_rot = q_align * q_point * P_原始 -> d1+d2 -> L_3d  (乘!)
//       q_align = AxisLockV4.AlignQuaternion(rpV3, fitv3)   (v2 中定义但未使用的死代码, 此处启用)
//   [修正2] 局部更正使用逐点累计四元数:
//       每个点维护 q_point_i, 每次接受局部旋转时 q_point_i = q_step * q_point_i,
//       多次局部更正自然连乘, 三维坐标与格映射、椭球距离共用同一累计姿态。
//   [修正3] 轴更新顺序: 旋转收益耗尽的点集 -> 反传 rpV3 (先) -> 再反解 d2 (后)
//       失效点残差加权聚合 tau_i = P_i x dP_i 得 rpV3 移动方向;
//       rpV3 接受并刷新 v3/C/rp 后, 才用新口径对 d2 做解析(数值链式)牛顿步。
//
//   联合残差口径(全通道统一, 接受/回滚同一口径复算):
//       高斯格项:   g1^2/(2 s1^2) + g2^2/(2 s2^2)
//       拉普拉斯项: (d1 + d2_f) / (2 a)      (d1,d2 = 到焦点距离, 乘 q_align*q_point 后计算)
//       e = 高斯格项 - 拉普拉斯项,  残差 = mean(e^2)
//
//   解析更新(替代档位扫描):
//       逐点角:   theta* = -e / (de/dtheta)      中心差分梯度
//       rpV3 方向: dv3 = normalize( sum_i w_i * (P_i x dP_i) ), w_i = |e_i|
//       d2 步:    d2* = d2 - E / (dE/dd2)        数值链式梯度, 步长夹在 maxD2StepDeg 内
// ============================================================
using System;
using System.Collections.Generic;
using UnityEngine;
using System.Numerics;
using Vector3 = UnityEngine.Vector3;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;

/// <summary>
/// AxisLockV4 -- 轴规则 v4:
///   rpV3 是不变轴, 点的所有移动都是绕 rpV3 的刚体旋转(rho 恒定);
///   q_align 启用: 椭球概率通道计算前对点乘整体对齐四元数(rpV3->fitv3),
///   格概率(共形映射)通道不乘, 保持映射口径不变。
/// </summary>
public static class AxisLockV4
{
    /// <summary>fitv3 偏差 -> 整体对齐四元数(椭球概率通道专用, 格通道不使用)。</summary>
    public static Quaternion AlignQuaternion(Vector3 rpV3, Vector3 fitv3)
    {
        Vector3 a = rpV3.normalized;
        Vector3 b = fitv3.normalized;
        float dot = Vector3.Dot(a, b);
        if (dot > 1f - 1e-7f) return Quaternion.identity;
        if (dot < -1f + 1e-7f) return Quaternion.AngleAxis(180f, Orthogonal(a));
        Vector3 axis = Vector3.Cross(a, b).normalized;
        float ang = Mathf.Acos(Mathf.Clamp(dot, -1f, 1f)) * Mathf.Rad2Deg;
        return Quaternion.AngleAxis(ang, axis);
    }

    /// <summary>点绕 rpV3(过 C)刚体旋转 -- rho 恒定, rp 恒定。</summary>
    public static Vector3 RotateAroundInvariantAxis(Vector3 p, Vector3 C, Vector3 rpV3, float deg)
    {
        return C + Quaternion.AngleAxis(deg, rpV3.normalized) * (p - C);
    }

    /// <summary>椭球通道有效姿态 = 整体对齐 * 该点累计局部旋转 (先局部, 后整体)。</summary>
    public static Quaternion EffectiveQuaternion(Quaternion qAlign, Quaternion qPoint)
    {
        return qAlign * qPoint;
    }

    /// <summary>局部多次更正: 新步左乘累计(先旧后新, 保持时间序)。</summary>
    public static Quaternion Accumulate(Quaternion qPoint, Quaternion qStep)
    {
        return qStep * qPoint;
    }

    private static Vector3 Orthogonal(Vector3 v)
    {
        Vector3 t = Mathf.Abs(v.y) < 0.9f ? Vector3.up : Vector3.forward;
        return Vector3.Cross(v, t).normalized;
    }
}

/// <summary>
/// JointProbV4 -- 双通道联合概率与混合残差(唯一口径):
///   格侧(不乘 q_align):  uvs = Map(P_raw_i),  z -> 固定格参照 -> g1,g2
///   椭球侧(乘 q_align*q_point_i): P_rot_i -> d1,d2 到 rpV3 焦点 -> L3d=(d1+d2)/(2a)
///   e_i = [g1^2/(2s1^2)+g2^2/(2s2^2)] - L3d_i,  残差 = mean(e^2)
/// </summary>
public static class JointProbV4
{
    public struct Result
    {
        public float[] g1;             // 格距 1 (共形映射侧)
        public float[] g2;             // 格距 2
        public float[] dEll1;          // 椭球焦距 1 (乘姿态后)
        public float[] dEll2;          // 椭球焦距 2
        public float[] e;              // 每点联合残差
        public double s1, s2, a;       // 温度与半长轴
        public double residual;        // mean(e^2)
        public double gaussMean;       // 高斯格项均值(诊断)
        public double lapMean;         // 拉普拉斯项均值(诊断)
        public int validCount;
    }

    /// <summary>姿态表为 null 表示恒等(初始状态, 尚无局部更正)。</summary>
    public static Result Compute(
        List<Vector3> points,
        Quaternion[] qPoints,          // 逐点累计局部四元数(可为 null)
        Quaternion qAlign,             // 整体对齐(椭球通道)
        Vector3 v3, Vector3 C,         // v3 = rpV3 不变轴
        float d2Deg, float rp,
        Complex t30, Complex t45)
    {
        int n = points.Count;
        var R = new Result();
        if (n == 0) return R;

        float d2Rad = d2Deg * Mathf.Deg2Rad;
        float a = (rp * Mathf.Sin(d2Rad) + rp) * 0.5f;
        if (a < 1e-12f) a = 1e-12f;
        R.a = a;

        // ===== 格侧: 原始点 -> 共形映射(不乘任何四元数) =====
        var uvs = ConeLeafMapWorldY.Map(points, d2Deg, rp, v3);
        var g1 = new double[n];
        var g2 = new double[n];
        R.g1 = new float[n];
        R.g2 = new float[n];
        for (int i = 0; i < n; i++)
        {
            var z = new Complex(uvs[i].x, uvs[i].y);
            var l1 = FastLattice.NearestLatticePoint(z, t30);
            var l2 = FastLattice.NearestLatticePoint(z, t45);
            g1[i] = (z - l1).Magnitude;
            g2[i] = (z - l2).Magnitude;
            R.g1[i] = (float)g1[i];
            R.g2[i] = (float)g2[i];
        }

        double mg1 = 0, mg2 = 0;
        for (int i = 0; i < n; i++) { mg1 += g1[i]; mg2 += g2[i]; }
        mg1 /= n; mg2 /= n;
        double s1 = Math.Max(1e-12, mg1);
        double s2 = Math.Max(1e-12, mg2);
        R.s1 = s1; R.s2 = s2;

        // ===== 椭球侧: 点乘 q_align * q_point_i 后到 rpV3 焦点距离 =====
        var foci = V3LatticeFitter.AxisFoci(v3, d2Deg, rp, C);
        R.dEll1 = new float[n];
        R.dEll2 = new float[n];
        R.e = new float[n];
        double sumE2 = 0, sumG = 0, sumL = 0;
        for (int i = 0; i < n; i++)
        {
            Quaternion qEff = qPoints == null
                ? qAlign
                : AxisLockV4.EffectiveQuaternion(qAlign, qPoints[i]);
            Vector3 pRot = C + qEff * (points[i] - C);
            double e1 = Vector3.Distance(pRot, foci.f1);
            double e2 = Vector3.Distance(pRot, foci.f2);
            R.dEll1[i] = (float)e1;
            R.dEll2[i] = (float)e2;

            double gauss = g1[i] * g1[i] / (2 * s1 * s1) + g2[i] * g2[i] / (2 * s2 * s2);
            double lap = (e1 + e2) / (2 * a);
            double e = gauss - lap;
            R.e[i] = (float)e;
            sumE2 += e * e;
            sumG += gauss;
            sumL += lap;
        }

        R.gaussMean = sumG / n;
        R.lapMean = sumL / n;
        R.residual = sumE2 / n;
        R.validCount = n;
        return R;
    }
}

/// <summary>
/// GradientStepV4 -- 解析梯度步(替代档位扫描):
///   单点联合损失 loss_i(theta): 把点绕 rpV3 转 theta -> 单点映射 ->
///   到固定格参照的 g1,g2; 椭球侧用当前姿态再转 theta 后到焦点距离。
///   theta* = -e/(de/dtheta) 牛顿步, 步长夹在 maxStepDeg 内;
///   接受前用整轮 Compute 复核联合残差(同一口径)。
/// </summary>
public static class GradientStepV4
{
    /// <summary>单点解析角步(牛顿 + 夹幅 + 单点损失下降才保留)。</summary>
    public static float PointAngleStep(
        Vector3 p0, Vector3 C, Vector3 rpV3,
        Quaternion qEffNow,             // 该点当前椭球通道有效姿态
        float d2Deg, float rp,
        double s1, double s2,
        Complex ref1, Complex ref2,
        Vector3 f1, Vector3 f2,
        float maxStepDeg, float hDeg = 0.5f)
    {
        float a = (rp * Mathf.Sin(d2Deg * Mathf.Deg2Rad) + rp) * 0.5f;
        if (a < 1e-12f) a = 1e-12f;

        double L0 = LossAt(p0, 0f, C, rpV3, qEffNow, d2Deg, rp, a, s1, s2, ref1, ref2, f1, f2);
        double Lp = LossAt(p0, hDeg, C, rpV3, qEffNow, d2Deg, rp, a, s1, s2, ref1, ref2, f1, f2);
        double Lm = LossAt(p0, -hDeg, C, rpV3, qEffNow, d2Deg, rp, a, s1, s2, ref1, ref2, f1, f2);

        double dL = (Lp - Lm) / (2 * hDeg);
        double d2L = (Lp - 2 * L0 + Lm) / (hDeg * hDeg);

        float step;
        if (d2L > 1e-9)                       // 牛顿步(局部二次模型)
            step = (float)(-dL / d2L);
        else if (Math.Abs(dL) > 1e-12)        // 一阶梯度步兜底
            step = (float)(-dL / Math.Max(1.0, Math.Abs(dL)) * maxStepDeg * 0.5);
        else
            return 0f;

        step = Mathf.Clamp(step, -maxStepDeg, maxStepDeg);
        if (Mathf.Abs(step) < 1e-6f) return 0f;

        double Ls = LossAt(p0, step, C, rpV3, qEffNow, d2Deg, rp, a, s1, s2, ref1, ref2, f1, f2);
        return Ls < L0 - 1e-12 ? step : 0f;
    }

    /// <summary>单点混合损失: 高斯格项 - 拉普拉斯项 的平方(与 Compute 同口径)。</summary>
    public static double LossAt(
        Vector3 p0, float deg, Vector3 C, Vector3 rpV3,
        Quaternion qEffNow, float d2Deg, float rp, double a, double s1, double s2,
        Complex ref1, Complex ref2, Vector3 f1, Vector3 f2)
    {
        Quaternion qStep = Quaternion.AngleAxis(deg, rpV3.normalized);
        Vector3 pr = C + qStep * (p0 - C);

        // 格侧: 单点映射(几何与 Map 同款), 原始口径 = qPoint 更新后的点
        float theta2 = ConeLeafMapWorldY.GetTheta2(d2Deg);
        float d2Rad = d2Deg * Mathf.Deg2Rad;
        float hh = rp * Mathf.Cos(d2Rad);
        float HH = Mathf.PI * rp * Mathf.Sin(d2Rad);
        Vector2 v2 = ConeLeafMapWorldY.MapOne(pr, theta2, hh, HH, rp, d2Rad, rpV3);
        if (float.IsNaN(v2.x) || float.IsNaN(v2.y)) return 1e6;

        var z = new Complex(v2.x, v2.y);
        double g1 = (z - ref1).Magnitude;
        double g2 = (z - ref2).Magnitude;
        double gauss = g1 * g1 / (2 * s1 * s1) + g2 * g2 / (2 * s2 * s2);

        // 椭球侧: 新姿态 = 旋转步 * 当前累计姿态, 再整体对齐
        Vector3 pRot = C + qStep * qEffNow * (p0 - C);
        double d1 = Vector3.Distance(pRot, f1);
        double d2f = Vector3.Distance(pRot, f2);
        double lap = (d1 + d2f) / (2 * a);

        double e = gauss - lap;
        return e * e;
    }
}

/// <summary>
/// AxisBackpropV4 -- 轴反传更新器(v4 新顺序):
///   触发集: 逐点解析角步已无法满足的点(角步为 0 或残差未降)。
///   第一步(先): rpV3 方向 = 失效点残差加权扭矩 tau_i = (P_i - C) x dP_i 的聚合;
///              微动夹在 maxAxisDeg 内 -> rpV3.Solve 刷新 v3/C/rp -> 联合残差复核。
///   第二步(后): rpV3 接受或回滚后, 用新口径对 d2 做解析牛顿步(数值链式梯度),
///              d2 步长夹在 maxD2StepDeg 内, 同样真降才接受。
///   全程使用 JointProbV4.Compute 同一口径复核, 保证新旧残差可比。
/// </summary>
public static class AxisBackpropV4
{
    public struct Update
    {
        public bool axisApplied;
        public bool d2Applied;
        public float d2New;
        public Vector3 v3New;
        public Vector3 CNew;
        public float rpNew;
        public double residualAxis;    // rpV3 步后残差(接受则新值, 拒绝则原值)
        public double residualFinal;   // d2 步后最终残差
        public float axisMoveDeg;
        public string note;
    }

    public static Update TryUpdate(
        List<Vector3> points,
        Quaternion[] qPoints,          // 逐点累计四元数(与主循环共享)
        Vector3 rpV3, Vector3 C, float rp, float d2Deg,
        Complex t30, Complex t45,
        Vector3 fitv3,
        double currentResidual,
        int[] stalledIds,              // 旋转收益耗尽的点索引
        float[] pointResiduals,        // 每点 |e_i|
        float maxAxisDeg = 1.5f,
        float maxD2StepDeg = 2.0f)
    {
        var U = new Update { note = "", d2New = d2Deg, v3New = rpV3.normalized,
                             CNew = C, rpNew = rp, residualAxis = currentResidual,
                             residualFinal = currentResidual };

        // ======== 第一步(先): 失效点残差反传 -> rpV3 微动 ========
        Vector3 a = rpV3.normalized;
        Vector3 torque = Vector3.zero;
        float wSum = 0f;
        if (stalledIds != null)
        {
            for (int k = 0; k < stalledIds.Length; k++)
            {
                int i = stalledIds[k];
                if (i < 0 || i >= points.Count) continue;
                float w = pointResiduals != null ? pointResiduals[i] : 1f;
                w = Mathf.Abs(w);
                if (w < 1e-9f) continue;
                // 目标位置 = 该点乘整体对齐后的姿态修正方向(残差符号指向椭球侧)
                Quaternion qA = AxisLockV4.AlignQuaternion(a, fitv3);
                Vector3 rel = points[i] - C;
                Vector3 target = qA * rel;               // 期望姿态
                Vector3 cross = Vector3.Cross(rel, target - rel);
                torque += cross * w;
                wSum += w;
            }
        }
        // 兜底方向: 残差加权扭矩为零时退回 fitv3 方向参考
        Vector3 moveDir;
        if (torque.sqrMagnitude > 1e-12f && wSum > 1e-12f)
            moveDir = torque.normalized;
        else
            moveDir = fitv3.normalized;

        Vector3 axisRot = Vector3.Cross(a, moveDir);
        if (axisRot.sqrMagnitude < 1e-12f)
            axisRot = Vector3.Cross(a, AxisLockV4_Ort(a));   // 兜底: 绕任意正交方向微动
        if (axisRot.sqrMagnitude < 1e-12f)
        {
            U.note = "rpV3 方向退化, 轴步跳过";
            StepD2(ref U, points, qPoints, rpV3, C, rp, d2Deg, t30, t45,
                   fitv3, currentResidual, maxD2StepDeg);
            return U;
        }
        axisRot.Normalize();

        float angToTarget = Vector3.Angle(a, moveDir);
        float moveDeg = Mathf.Min(angToTarget, maxAxisDeg);
        Vector3 candV3 = (Quaternion.AngleAxis(moveDeg, axisRot) * a).normalized;

        var f2c = JointProbV4.Compute(points, qPoints,
                    AxisLockV4.AlignQuaternion(candV3, fitv3),
                    candV3, C, d2Deg, rp, t30, t45);
        bool axisOk = f2c.validCount > 0 && f2c.residual < currentResidual - 1e-12;
        if (axisOk)
        {
            // 刷新不变量: 重跑 rpV3 解, 保证 rp = max rho 约定不被破坏
            float phiDeg = Mathf.Atan2(candV3.x, candV3.z) * Mathf.Rad2Deg;
            var solver = new rpV3(points);
            var r2 = solver.Solve(phi0Deg: phiDeg, d2Deg: d2Deg, iterateV3: false);
            if (r2.ok)
            {
                var r2c = JointProbV4.Compute(points, qPoints,
                            AxisLockV4.AlignQuaternion(r2.v3, fitv3),
                            r2.v3, r2.C, d2Deg, r2.rp, t30, t45);
                if (r2c.validCount > 0 && r2c.residual <= f2c.residual + 1e-12)
                {
                    U.axisApplied = true;
                    U.v3New = r2.v3; U.CNew = r2.C; U.rpNew = r2.rp;
                    U.residualAxis = r2c.residual;
                    U.axisMoveDeg = moveDeg;
                }
            }
        }
        if (!axisOk)
            U.residualAxis = currentResidual;

        // ======== 第二步(后): 用 rpV3 步后的新口径反解 d2 ========
        StepD2(ref U, points, qPoints, U.v3New, U.CNew, U.rpNew, d2Deg, t30, t45,
               fitv3, U.residualAxis, maxD2StepDeg);
        if (!U.axisApplied) U.note = "rpV3 反传未接受; ";
        else U.note = string.Format("rpV3 微动 {0:F3}deg 接受, ", U.axisMoveDeg);
        U.note += U.d2Applied
            ? string.Format("d2 {0:F4}->{1:F4} 接受, 残差 {2:E3}->{3:E3}",
                            d2Deg, U.d2New, currentResidual, U.residualFinal)
            : "d2 解析步无收益";
        return U;
    }

    /// <summary>d2 解析牛顿步: E(d2) 用数值链式梯度, 步长夹幅, 真降才接受。</summary>
    private static void StepD2(ref Update U, List<Vector3> points, Quaternion[] qPoints,
                               Vector3 v3, Vector3 C, float rp, float d2Deg,
                               Complex t30, Complex t45, Vector3 fitv3,
                               double baseRes, float maxStep)
    {
        Quaternion qA = AxisLockV4.AlignQuaternion(v3, fitv3);
        float h = 0.25f;
        var E0 = JointProbV4.Compute(points, qPoints, qA, v3, C, d2Deg, rp, t30, t45);
        var Ep = JointProbV4.Compute(points, qPoints, qA, v3, C, d2Deg + h, rp, t30, t45);
        var Em = JointProbV4.Compute(points, qPoints, qA, v3, C, d2Deg - h, rp, t30, t45);
        if (E0.validCount == 0 || Ep.validCount == 0 || Em.validCount == 0) return;

        double dEd = (Ep.residual - Em.residual) / (2 * h);
        double d2Ed = (Ep.residual - 2 * E0.residual + Em.residual) / (h * h);
        double cand = d2Deg;
        if (d2Ed > 1e-9)
            cand = d2Deg - dEd / d2Ed;                     // 牛顿步
        else if (Math.Abs(dEd) > 1e-12)
            cand = d2Deg - Math.Sign(dEd) * maxStep * 0.5; // 梯度兜底
        cand = (float)Math.Min(Math.Max(cand, d2Deg - maxStep), d2Deg + maxStep);
        if (Math.Abs(cand - d2Deg) < 1e-5) return;
        if (cand <= 0.5f || cand >= 89.5f) return;

        var Ec = JointProbV4.Compute(points, qPoints, qA, v3, C, (float)cand, rp, t30, t45);
        if (Ec.validCount > 0 && Ec.residual < baseRes - 1e-12)
        {
            U.d2Applied = true;
            U.d2New = (float)cand;
            U.residualFinal = Ec.residual;
        }
        else
            U.residualFinal = baseRes;
    }

    private static Vector3 AxisLockV4_Ort(Vector3 v)
    {
        Vector3 t = Mathf.Abs(v.y) < 0.9f ? Vector3.up : Vector3.forward;
        return Vector3.Cross(v, t).normalized;
    }
}

/// <summary>
/// AlternateRefineV4 —— v4 主循环:
///   第 0 步: rpV3.Solve 初始参数(v3/C/rp) + q_align 初始化
///   第 1 步: 全局大对齐(绕 rpV3, 解析: 先粗相位再牛顿细化)
///   第 2 步: 逐点解析角步, 接受则 q_point_i = q_step * q_point_i 累计
///   第 3 步: 失效点(角步为 0)反传 rpV3(先) -> 再反解 d2(后), 同一口径复核
///   停止: 连续 noUpdateCap 轮无任何通道收益, 或残差达容差
/// </summary>
public static class AlternateRefineV4
{
    public struct Result
    {
        public List<Vector3> points;
        public Quaternion[] qPoints;   // 逐点累计局部四元数(交付, 供实际位置还原)
        public float d2;
        public Vector3 rpV3;
        public Vector3 C;
        public float rp;
        public Quaternion qAlignLast;
        public double residualBefore, residualAfter;
        public int outerIterations;
        public int d2Updates, axisUpdates, pointUpdates;
        public bool converged;
        public string note;
    }

    public static Result Run(
        List<Vector3> pointsIn,
        rpV3.Result r,                 // 第 0 步产物: v3/C/rp (rpV3 只有这三个字段)
        Vector3 fitv3Init,
        Complex t30, Complex t45,
        float d2,
        int maxIter = 40,
        double tolResidual = 1e-7,
        int noUpdateCap = 3,           // 放宽: 连续 3 轮无更新才停
        float maxStepDeg = 8f,         // 解析角步单步上限
        float maxAxisDeg = 1.5f,
        float maxD2StepDeg = 2.0f,
        bool verbose = true)
    {
        var R = new Result();
        var points = new List<Vector3>(pointsIn);
        int n = points.Count;
        // 初始化只复制 rpV3.Solve 实际存在的三个字段
        Vector3 rpV3 = r.v3.normalized;
        Vector3 C = r.C;
        float rp = r.rp;
        float curD2 = d2;
        Vector3 fitv3 = fitv3Init.normalized;
        var qPoints = new Quaternion[n];
        for (int i = 0; i < n; i++) qPoints[i] = Quaternion.identity;
        Quaternion qAlign = AxisLockV4.AlignQuaternion(rpV3, fitv3);

        var J0 = JointProbV4.Compute(points, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
        double bestRes = J0.residual;
        R.residualBefore = bestRes;
        if (verbose)
            Debug.Log(string.Format("[V4] 起始联合残差 = {0:E6} (高斯均值={1:E3}, 拉普拉斯均值={2:E3})",
                                    bestRes, J0.gaussMean, J0.lapMean));

        int noUpdate = 0;

        for (int iter = 0; iter < maxIter; iter++)
        {
            double resBeforeIter = bestRes;
            bool updated = false;

            // ---- 1) 全局大对齐: 绕 rpV3 粗相位(16 档) + 牛顿细化 ----
            float bestG = 0f;
            double bestGRes = bestRes;
            for (int g = 0; g < 16; g++)
            {
                float ang = -30f + 60f * g / 15f;
                var rot = RotateAll(points, C, rpV3, ang);
                var Jg = JointProbV4.Compute(rot, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
                if (Jg.validCount > 0 && Jg.residual < bestGRes) { bestGRes = Jg.residual; bestG = ang; }
            }
            // 牛顿细化一步
            {
                var rotP = RotateAll(points, C, rpV3, bestG + 1f);
                var rotM = RotateAll(points, C, rpV3, bestG - 1f);
                var Jp = JointProbV4.Compute(rotP, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
                var Jm = JointProbV4.Compute(rotM, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
                var Jc = JointProbV4.Compute(RotateAll(points, C, rpV3, bestG), qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
                if (Jp.validCount > 0 && Jm.validCount > 0 && Jc.validCount > 0)
                {
                    double dL = (Jp.residual - Jm.residual) / 2.0;
                    double d2L = Jp.residual - 2 * Jc.residual + Jm.residual;
                    if (d2L > 1e-9)
                    {
                        float refine = (float)(-dL / d2L);
                        refine = Mathf.Clamp(refine, -2f, 2f);
                        var Jr = JointProbV4.Compute(RotateAll(points, C, rpV3, bestG + refine), qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
                        if (Jr.validCount > 0 && Jr.residual < bestGRes) { bestGRes = Jr.residual; bestG += refine; }
                    }
                }
            }
            if (bestGRes < bestRes - 1e-12)
            {
                points = RotateAll(points, C, rpV3, bestG);
                // 全局旋转并入每点累计姿态(保持椭球通道与格通道一致)
                Quaternion qg = Quaternion.AngleAxis(bestG, rpV3.normalized);
                for (int i = 0; i < n; i++) qPoints[i] = AxisLockV4.Accumulate(qPoints[i], qg);
                bestRes = bestGRes;
                updated = true;
                if (verbose)
                    Debug.Log(string.Format("[V4-global] iter={0} 绕rpV3整体 {1:F3}deg, 残差->{2:E6}", iter, bestG, bestRes));
            }

            // ---- 2) 逐点解析角步 + 累计四元数 ----
            var foci = V3LatticeFitter.AxisFoci(rpV3, curD2, rp, C);
            var uvs0 = ConeLeafMapWorldY.Map(points, curD2, rp, rpV3);
            var ref1 = new Complex[n];
            var ref2 = new Complex[n];
            for (int i = 0; i < n; i++)
            {
                var z = new Complex(uvs0[i].x, uvs0[i].y);
                ref1[i] = FastLattice.NearestLatticePoint(z, t30);
                ref2[i] = FastLattice.NearestLatticePoint(z, t45);
            }
            var Jl = JointProbV4.Compute(points, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
            if (Jl.validCount == 0) break;
            double s1 = Jl.s1, s2 = Jl.s2;

            var stalled = new List<int>();
            var absE = new float[n];
            int moved = 0;
            for (int i = 0; i < n; i++)
            {
                absE[i] = Math.Abs(Jl.e[i]);
                Quaternion qEff = AxisLockV4.EffectiveQuaternion(qAlign, qPoints[i]);
                float step = GradientStepV4.PointAngleStep(
                    points[i], C, rpV3, qEff, curD2, rp, s1, s2,
                    ref1[i], ref2[i], foci.f1, foci.f2, maxStepDeg);
                if (Mathf.Abs(step) > 1e-6f)
                {
                    Quaternion qStep = Quaternion.AngleAxis(step, rpV3.normalized);
                    points[i] = C + qStep * (points[i] - C);
                    qPoints[i] = AxisLockV4.Accumulate(qPoints[i], qStep);   // 累计连乘
                    moved++;
                }
                else
                {
                    stalled.Add(i);     // 该点旋转收益耗尽 -> 反传候选
                }
            }
            R.pointUpdates += moved;
            if (moved > 0)
            {
                var Jn = JointProbV4.Compute(points, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45);
                if (Jn.validCount > 0)
                {
                    if (Jn.residual < bestRes - 1e-12) bestRes = Jn.residual;
                    updated = true;
                }
            }

            // ---- 3) 失效点反传 rpV3(先) -> d2 反解(后) ----
            if (stalled.Count > 0)
            {
                var upd = AxisBackpropV4.TryUpdate(
                    points, qPoints, rpV3, C, rp, curD2, t30, t45, fitv3,
                    bestRes, stalled.ToArray(), absE, maxAxisDeg, maxD2StepDeg);
                if (verbose)
                    Debug.Log(string.Format("[V4-axis] iter={0} 失效点={1} -> {2}", iter, stalled.Count, upd.note));
                if (upd.axisApplied) { R.axisUpdates++; rpV3 = upd.v3New; C = upd.CNew; rp = upd.rpNew; }
                if (upd.d2Applied) { R.d2Updates++; curD2 = upd.d2New; }
                if (upd.axisApplied || upd.d2Applied)
                {
                    bestRes = upd.residualFinal;
                    updated = true;
                }
            }

            // ---- 4) 刷新整体对齐(供椭球通道下轮使用) ----
            qAlign = AxisLockV4.AlignQuaternion(rpV3, fitv3);
            R.qAlignLast = qAlign;

            R.outerIterations = iter + 1;
            if (verbose)
                Debug.Log(string.Format("[V4] iter={0} 联合残差={1:E6} 高斯={2:E3} 拉普拉斯={3:E3} 局部移动={4} 累计更新={5}",
                                        iter, bestRes,
                                        JointProbV4.Compute(points, qPoints, qAlign, rpV3, C, curD2, rp, t30, t45).gaussMean,
                                        0.0, moved, updated));

            if (bestRes < tolResidual) { R.converged = true; break; }
            noUpdate = updated ? 0 : noUpdate + 1;
            if (noUpdate >= noUpdateCap) { R.converged = true; break; }
        }

        R.points = points;
        R.qPoints = qPoints;
        R.d2 = curD2;
        R.rpV3 = rpV3;
        R.C = C;
        R.rp = rp;
        R.residualAfter = bestRes;
        R.note = string.Format("联合残差 {0:E3} -> {1:E3}, iter={2}, 点累计旋转={3}次, d2更新={4}次, rpV3反传={5}次{6}",
                               R.residualBefore, bestRes, R.outerIterations,
                               R.pointUpdates, R.d2Updates, R.axisUpdates,
                               R.converged ? " (收敛)" : "");
        return R;
    }

    // ---- 全点集绕 rpV3(过 C)刚体旋转(不动 qPoints, 调用方负责累计) ----
    public static List<Vector3> RotateAll(List<Vector3> pts, Vector3 C, Vector3 rpV3, float deg)
    {
        Quaternion q = Quaternion.AngleAxis(deg, rpV3.normalized);
        var outp = new List<Vector3>(pts.Count);
        for (int i = 0; i < pts.Count; i++)
            outp.Add(C + q * (pts[i] - C));
        return outp;
    }
}
