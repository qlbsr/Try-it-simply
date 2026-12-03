using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEngine;
using Vector3 = UnityEngine.Vector3;
using Complex = System.Numerics.Complex;
using Quaternion = UnityEngine.Quaternion;
public static class LieAlgebra
{
    public const double Eps = 1e-12;

    // ============ 四元数 → so(3)（log 映射） ============
    public static double[] QuaternionToSo3(Quaternion q)
    {
        // 规范化 + 选 w ≥ 0 的表示
        double w = q.w, x = q.x, y = q.y, z = q.z;
        double norm = Math.Sqrt(w * w + x * x + y * y + z * z);
        if (norm < Eps) return new double[3];
        w /= norm; x /= norm; y /= norm; z /= norm;

        // 双覆盖规范：w ≥ 0
        if (w < 0) { w = -w; x = -x; y = -y; z = -z; }

        // w = cos(θ/2)，sin(θ/2) = sqrt(1 - w²)
        double sinHalf = Math.Sqrt(Math.Max(0, 1 - w * w));
        if (sinHalf < Eps) return new double[3]; // θ ≈ 0

        double theta = 2 * Math.Acos(Math.Clamp(w, -1, 1));
        double ax = x / sinHalf, ay = y / sinHalf, az = z / sinHalf;
        double axisNorm = Math.Sqrt(ax * ax + ay * ay + az * az);
        if (axisNorm < Eps) return new double[3];
        ax /= axisNorm; ay /= axisNorm; az /= axisNorm;

        return new double[] { theta * ax, theta * ay, theta * az };
    }

    // ============ so(3) → 四元数（exp 映射） ============
    public static Quaternion So3ToQuaternion(double[] X)
    {
        double theta = Math.Sqrt(X[0] * X[0] + X[1] * X[1] + X[2] * X[2]);
        if (theta < Eps) return Quaternion.identity;
        double ax = X[0] / theta, ay = X[1] / theta, az = X[2] / theta;
        // Unity 的 AngleAxis 接收旋转角（弧度→度）
        return Quaternion.AngleAxis((float)(theta * Mathf.Rad2Deg), new Vector3((float)ax, (float)ay, (float)az));
    }

    // ============ 投影到轴 ============
    public static double[] ProjectToAxis(double[] X, Vector3 axis)
    {
        Vector3 u = axis.normalized;
        double d = X[0] * u.x + X[1] * u.y + X[2] * u.z;
        return new double[] { d * u.x, d * u.y, d * u.z };
    }

    // ============ 累积：李代数加 ============
    public static double[] CumulativeSum(IList<double[]> Xs)
    {
        var total = new double[3];
        foreach (var X in Xs)
            for (int k = 0; k < 3; k++)
                total[k] += X[k];
        return total;
    }

    // ============ 累积：按序复合 ============
    public static Quaternion CumulativeCompose(IList<double[]> Xs, Quaternion q0 = default)
    {
        Quaternion q = (q0 == default) ? Quaternion.identity : q0;
        foreach (var X in Xs)
        {
            Quaternion qi = So3ToQuaternion(X);
            q = q * qi;   // 顺序：q_0 · q_1 · q_2 ...
        }
        return q;
    }

    // ============ 诊断：交换性残差 ============
    public static double CommutatorResidual(IList<double[]> Xs, Quaternion q0 = default)
    {
        var X_sum = CumulativeSum(Xs);
        Quaternion q_sum = So3ToQuaternion(X_sum);
        Quaternion q_seq = CumulativeCompose(Xs, q0);
        // 用四元数距离：|q_sum · conj(q_seq)|
        Quaternion diff = q_sum * Quaternion.Inverse(q_seq);
        // 取角度
        double w = Math.Abs(diff.w);
        return 2 * Math.Acos(Math.Clamp(w, -1, 1)); // 两个旋转之间的角度差
    }

    // ============ 完整过程：X_total → 投影 → 四元数 ============
    public static Quaternion XTotalToQuaternion(double[] X_total, Vector3 v3, bool projectToAxis = true)
    {
        double[] X_use = projectToAxis ? ProjectToAxis(X_total, v3) : X_total;
        return So3ToQuaternion(X_use);
    }
}