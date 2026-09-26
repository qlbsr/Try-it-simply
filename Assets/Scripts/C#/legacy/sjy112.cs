using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
using Vector4 = UnityEngine.Vector4;
public class sjy122 : MonoBehaviour
{
    void Start()
    {
        // ================= 1. 读输入 =================
        //  JsonVectorParser 支持 2/3/4/5/6 维：数组形式一律进 Vector3List，
        //  对象形式按 {x,y,z[,w[,h[,i]]]} 判维度。
        VectorList vectorList = JsonVectorParser.jsonpy("pyjson");
        List<Vector3> points = vectorList.Vector3List;

        float d2Deg = 44.7135272767f;   // 半顶角（度）

        // ================= 2. 旧骨架（对照，保持原样） =================
        var calc = new rpV3(points);
        var r = calc.Solve(
            phi0Deg: 0f,             // 起点，任意，迭代会自动收敛
            d2Deg: d2Deg,
            iterateV3: true            // ← 关键：让 φ 迭代
        );
        if (r.ok)
        {
            Debug.Log($"v3  = {r.v3}");
            Debug.Log($"C   = {r.C}");
            Debug.Log($"rp  = {r.rp}");
            Debug.Log($"phi = {r.phiDeg}°  支撑点 = [{string.Join(",", r.supportIdx)}]");
        }
        else
        {
            Debug.LogError("求解失败: " + r.note);
        }
        float[] gl = ComputeProbabilities(points, d2Deg, r.v3, r.C, r.rp);
        Vector2[] uvs = sjyzc.MapDoubleConeToLeaf(points, d2Deg, r.rp, r.v3);
        Complex n1 = 2;
        Complex n2 = Math.Sqrt(2);
        var (t1, t2) = ComputeTaus(n1, n2);
        Complex a1 = sjyzc.nth4(Vector3.zero, d2Deg, r.rp);
        List<Complex> d2 = new List<Complex>();
        d2.Add(a1);
        double[][] a2s = AVD.ComputeProbabilitiesFromTaus(d2, t1, t2, 2);

        // ================= 3. 输入路由（本次新增） =================
        //  3D  → 点集直接当记忆；  ≥4D → 拆成 3D 分量 + 复数对 + 角度
        MemoryRecordSet mem = MemoryInput.Process(vectorList, "pyjson", d2Deg, 0f, true);
        Debug.Log(MemoryInput.Summarize(mem));

        // 3D 分支：一份完整的「记忆」——ABCDE / 残差 / 四元数 / f1f2 / 记忆矩阵 / 格坐标角度
        if (mem.memory != null && mem.memory.ok)
        {
            MemoryRecord m = mem.memory;
            Debug.Log(MemoryInput.DescribeMemory(m));
            Debug.Log($"ABCDE = {m.A:F6} {m.B:F6} {m.Cc:F6} {m.Dd:F6} {m.E:F6}  (残差 {m.fitResidualRms:E3}, CondEst {m.fitCondEst:E3})");
            Debug.Log($"f1 = {m.f1}   f2 = {m.f2}   残差向量 = {m.residual}");
            Debug.Log($"四元数 = ({m.quat.x:F6},{m.quat.y:F6},{m.quat.z:F6},{m.quat.w:F6})");
            Debug.Log($"θ∥ = {m.thetaParRad:F6} rad   格坐标角 θ_b[0] = {(m.thetas != null && m.thetas.Length > 0 ? m.thetas[0] : 0):F6}");

            // 落盘：整份记忆 JSON（含 ABCDE / 残差 / 四元数 / SU(2) / 概率 / 格坐标角度）
            string path = MemoryInput.Save(mem, Application.persistentDataPath, "memory_" + mem.tag);
            Debug.Log("记忆 JSON → " + path);
        }
        else
        {
            Debug.LogWarning("记忆未成立：" + (mem.memory != null ? mem.memory.note : mem.note));
        }

        // ================= 4. 多维分支的对照（把 Vector4(1,2,3,4) 走一遍） =================
        //  原来这里写的是 u1..u41 = Complex(j,0)（虚部 0），
        //  按"虚部恒为 i 角度才有意义"改成复数对 z_j = q_{2j} + i·q_{2j+1}：
        //      (1,2,3,4) → z0 = 1+2i , z1 = 3+4i   （4 维 → 2 个复数）
        //  再 th4 回推三维：每个复数 → 一个 3D 分量。
        MemoryRecordSet demo = MemoryInput.ProcessVector(new double[] { 1, 2, 3, 4 }, "u4");
        Debug.Log($"4D 路由: {demo.route}  分量 {demo.components.Length} 个  复数对 {demo.th4Components.Length} 个");
        foreach (var c in demo.components)
            Debug.Log($"  3D 分量 ({c.i0},{c.i1},{c.i2}) p = {c.p}   z = {c.z}   格坐标角 a = {c.lattice.a:F6}");
        foreach (var t in demo.th4Components)
            Debug.Log($"  复数对 {t.pairIndex}: uv = {t.uv} → th4 = {t.p}   相位 = {t.phase * Mathf.Rad2Deg:F3}°");
        if (demo.axisPhase != null && demo.axisPhase.Length > 0)
            Debug.Log($"  逐轴相位(虚部恒 i) = [{string.Join(", ", Array.ConvertAll(demo.axisPhase, v => (v * Mathf.Rad2Deg).ToString("F3") + "°"))}]");
        Debug.Log($"  格坐标角 θ∥ = {demo.thetaPar:F6} rad   θ均值 = {demo.thetaMean:F6} rad   长度 = {demo.thetas?.Length ?? 0}");

        // 单点 3D 也可直接当记忆（th4 与 nth4 互逆，这里回读做自检）
        Vector2 uv2 = new Vector2(1f, 0f);
        Vector3 y1 = sjyzc.th4(uv2, r.rp, d2Deg);
        Complex zBack = sjyzc.nth4(y1, d2Deg, r.rp);
        Debug.Log($"th4({uv2}) = {y1} → nth4 回读 = {zBack}");
    }

    public float[] ComputeProbabilities(List<Vector3> points, float d2, Vector3 v3, Vector3 C, float rp)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2Rad);
        float r = rp * Mathf.Sin(d2Rad);
        float a = (rp + r) * 0.5f;//a权重，c跟随rp 和d2决定，c/a 大于1时，进去非线性 概率计算用双曲线 c/a小于 1 时用椭球计算
        Vector3 u1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (u1.sqrMagnitude < 1e-6f) u1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 center = h * v3;

        float e3 = (float)(Math.Cos(d2 * Mathf.Deg2Rad) * 2 / (1 + Math.Sin(d2 * Mathf.Deg2Rad)));
        float c = h * e3;
        Vector3 f1 = C + c * v3;
        Vector3 f2 = C - c * v3;
        float[] fff = new float[points.Count];
        BatchProbability(points, f1, f2, a, fff);
        return fff;
    }
    //如果是原点集那么直接计算椭球概率 尺度为2a即可，如果是sxxx构造那么就需要 高斯，
    //那么是否可以直接跳过sxxx只改变尺度，如果不构造的话 rp 怎么来 v3也不存在
    //所以必须先构造
    public static void BatchProbability(List<Vector3> points, Vector3 F1, Vector3 F2, float a, float[] fff)
    {

        for (int i = 0; i < points.Count; i++)
        {
            Vector3 p = points[i];
            float d1 = Vector3.Distance(p, F1);
            float d2 = Vector3.Distance(p, F2);
            float delta = d1 + d2 - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Abs(delta) / (2f * a));
        }

    }

    public static (Complex tau1, Complex tau2) ComputeTaus(Complex n1, Complex n2)
    {
        Complex K2 = Carlsonfk.K(n1); // K(2)

        Complex Kprime2 = Carlsonfk.K(Complex.Sqrt(1 - n1 * n1)); // K(i√3)

        Complex tau1 = Complex.ImaginaryOne * Kprime2 / K2;      // 模参数 tau = i*K'/K


        Complex Ksqrt2 = Carlsonfk.K(n2); // K(√2)

        Complex KprimeSqrt2 = Carlsonfk.K(Complex.Sqrt(1 - n2 * n2)); // K(i)

        Complex tau2 = Complex.ImaginaryOne * KprimeSqrt2 / Ksqrt2;   // 模参数 tau = i*K'/K

        if (tau1.Imaginary < 0) tau1 = -tau1;
        if (tau2.Imaginary < 0) tau2 = -tau2;

        return (tau1, tau2);
    }

    public static (Vector3 F1, Vector3 F2) ExtractFoci(
   List<Vector3> points,
   float[] probFocus1, float sigma1,   // 统一 float
   float[] probFocus2, float sigma2)
    {
        int n = points.Count;
        if (n < 4 || probFocus1.Length != n || probFocus2.Length != n)
            throw new System.ArgumentException("点数和概率数组长度不匹配或点数不足4");

        List<float> dist1 = new List<float>(n);
        List<float> dist2 = new List<float>(n);

        for (int i = 0; i < n; i++)
        {
            float p1 = Mathf.Clamp(probFocus1[i], 1e-6f, 1f - 1e-6f);
            float p2 = Mathf.Clamp(probFocus2[i], 1e-6f, 1f - 1e-6f);
            dist1.Add(sigma1 * Mathf.Sqrt(-2f * Mathf.Log(p1)));
            dist2.Add(sigma2 * Mathf.Sqrt(-2f * Mathf.Log(p2)));
        }

        Vector3 F1 = FitFocus(points, dist1);
        Vector3 F2 = FitFocus(points, dist2);
        return (F1, F2);
    }
    public static Vector3 FitFocus(List<Vector3> points, List<float> distances)
    {
        int n = points.Count;
        Vector3 p0 = points[0];
        float d0 = distances[0];

        // 构建线性系统 A * F = b

        var A = Matrix<double>.Build.Dense(n - 1, 3);
        var b = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(n - 1);  // System.Numerics.Vector<> 同名, 需全限定
        for (int i = 1; i < n; i++)
        {
            Vector3 diff = points[i] - p0;
            A[i - 1, 0] = 2.0 * diff.x;
            A[i - 1, 1] = 2.0 * diff.y;
            A[i - 1, 2] = 2.0 * diff.z;

            double right = points[i].sqrMagnitude - p0.sqrMagnitude
                           - (distances[i] * distances[i] - d0 * d0);
            b[i - 1] = right;
        }

        // 最小二乘解
        var At = A.Transpose();
        var AtA = At * A;
        var Atb = At * b;
        var solution = AtA.Solve(Atb);

        return new Vector3((float)solution[0], (float)solution[1], (float)solution[2]);
    }





}
