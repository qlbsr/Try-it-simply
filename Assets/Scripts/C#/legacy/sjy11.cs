using Lmgd;
using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Unity.VisualScripting;
using UnityEngine;
using UnityEngine.UIElements;
using static fx;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;



// ---------- test 类完整流程 ----------

public class test : MonoBehaviour
{

    public float d2;
    public List<Vector3> F1F2V3;
    public float a;
    public Complex[] zs;
    public Vector3[] v3s;//v3s就是更新的v3集
    public Vector3[] F1F2s;
    public Quaternion[] quaternions;
    public Quaternion R_total;
    public List<Vector3> points1;
    public List<Vector3> points2;

    private void Start()
    {


        // ================= 1. 读输入 =================
        //  JsonVectorParser 支持 2/3/4/5/6 维：数组形式一律进 Vector3List，
        //  对象形式按 {x,y,z[,w[,h[,i]]]} 判维度。
        VectorList vectorList = JsonVectorParser.jsonpy("points");
        List<Vector3> points = vectorList.Vector3List;

        float d2 = 44.7135272767f;   // 半顶角（度）//

        // ================= 2. 旧骨架（对照，保持原样） =================
        var calc = new rpV3(points);
        var r = calc.Solve(
            phi0Deg: 0f,             // 起点，任意，迭代会自动收敛
            d2Deg: d2,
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
        Vector2[] uvs = sjyzc.MapDoubleConeToLeaf(points, d2, r.rp, r.v3);
        float[] fff = ComputeProbabilities(points, d2, r.v3, r.C,r.rp,a);


     
        var (t30, t45) = ComputeTaus();
        zs = new Complex[uvs.Length];
        for(int i = 0; i < uvs.Length; i++)
        {
            zs[i] = new Complex(uvs[i].x, uvs[i].y);
        }
        float[][] floats = ComputeProbabilitiesFromTaus(zs, t30, t45);
        var (F1, F2) = ExtractFoci(points, floats[1], floats[3][1], floats[2], floats[3][2]);
        Vector3 F1F2 = (F1 - F2).normalized;
        F1F2V3.Add(F1F2);
        points.Add(F1F2);//->> 第一次积累      当记忆进入正常运行时输出四元数//
        v3s = new Vector3[uvs.Length + 3];
        F1F2s = new Vector3[uvs.Length + 3];
        v3s[0] = r.v3;
        F1F2s[0] = F1F2;
        var calc1 = new rpV3(points);
        var r1 = calc1.Solve(
            phi0Deg: 0f,             // 起点，任意，迭代会自动收敛
            d2Deg: d2,
            iterateV3: true            // ← 关键：让 φ 迭代
        );
        Vector2[] uvs1 = sjyzc.MapDoubleConeToLeaf(points, d2, r1.rp, r1.v3);
        zs = new Complex[uvs1.Length];
        for (int i = 0; i < uvs1.Length; i++)
        {
            zs[i] = new Complex(uvs1[i].x, uvs1[i].y);
        }
        float[][] floats1 = ComputeProbabilitiesFromTaus(zs, t30, t45);
        var (F11, F22) = ExtractFoci(points, floats1[1], floats1[3][1], floats1[2], floats1[3][2]);
        Vector3 F11F22 = (F11 - F22).normalized;
       
        points.Add(F11F22);//->第二次积累    V3’F1F2‘
        v3s[1] = r1.v3;
        F1F2s[1] = F11F22;
        var calc2 = new rpV3(points);
        var r2 = calc2.Solve(
            phi0Deg: 0f,             // 起点，任意，迭代会自动收敛
            d2Deg: d2,
            iterateV3: true            // ← 关键：让 φ 迭代
        );
        Vector2[] uvs22 = sjyzc.MapDoubleConeToLeaf(points, d2, r2.rp, r2.v3);
        zs = new Complex[uvs22.Length];
        for (int i = 0; i < uvs22.Length; i++)
        {
            zs[i] = new Complex(uvs22[i].x, uvs22[i].y);
        }
        float[][] floats2 = ComputeProbabilitiesFromTaus(zs, t30, t45);
        var (F111, F222) = ExtractFoci(points, floats2[1], floats2[3][1], floats2[2], floats2[3][2]);
        Vector3 F111F222 = (F111 - F222).normalized;
     
        points.Add(F111F222);

        //uvs.Length + 3;
        v3s[2] = r2.v3;
        F1F2s[2] = F111F222;//->>/第三次积累正式可以启动了 v3 F1F2  v3’ F1F2’ v3“ F1F2”//

        for(int i =1; i < uvs.Length; i++)
        {
            var calc3 = new rpV3(points);
            var r3 = calc3.Solve(
                phi0Deg: 0f,             // 起点，任意，迭代会自动收敛
                d2Deg: d2,
                iterateV3: true            // ← 关键：让 φ 迭代
            );
            Vector2[] uvs222 = sjyzc.MapDoubleConeToLeaf(points, d2, r3.rp, r3.v3);
            zs = new Complex[uvs222.Length];
            for (int i1 = 0; i1 < uvs222.Length; i1++)
            {
                zs[i1] = new Complex(uvs222[i1].x, uvs222[i1].y);
            }
            float[][] floats3 = ComputeProbabilitiesFromTaus(zs, t30, t45);
            var (F31, F32) = ExtractFoci(points, floats3[1], floats3[3][1], floats3[2], floats3[3][2]);
            Vector3 F3F23 = (F31 - F32).normalized;
            v3s[i+2] = r3.v3;
            F1F2s[i + 2] = F3F23;
            points[points.Count -1] = F3F23;
            F1F2V3.Add(F3F23);

        }
        Debug.Log(F1F2V3.Count);
        // 第 k 步：用当前 3 个状态和上一个四元数
        List<Vector3> modelDirs_k = new List<Vector3>();
        List<Vector3> targetDirs_k = new List<Vector3>();
        modelDirs_k.Add(v3s[0]);
        modelDirs_k.Add(v3s[1]);
        modelDirs_k.Add(v3s[2]);
        targetDirs_k.Add(F1F2s[0]);
        targetDirs_k.Add(F1F2s[1]);
        targetDirs_k.Add(F1F2s[2]);
        quaternions = new Quaternion[uvs.Length];
        Quaternion dQ_k = AVD.KabschAlign(modelDirs_k, targetDirs_k);
        quaternions[0] = dQ_k;
        ModularMemory memory = new ModularMemory();
        memory.T30 = t30;/* 参考 τ */;
        memory.T45 = t45;/* 参考 τ */;
        List<double[]> doubles = new List<double[]>();
        List<Complex> complexes = new List<Complex>();
       

        List<Complex> complexes1 = new List<Complex>();
        for (int i = 0;i< zs.Length;i++)
        {
            complexes1.Add(zs[i]);
        }
        var mxl = new mxl();
        mxl.Fit(complexes1, x1: 1.279, x2: 1.0);

        for (int i = 0; i < 5; i++)
        {
            Debug.Log($"点 {i}: x1s={mxl.x1s[i]:F4}, x2s={mxl.x2s[i]:F4}, " +
                      $"N1={mxl.N1s[i]}, b1Par={mxl.b1Par:F4}");
        }

        // 用私有 x1s, x2s 解相位
        var result = SolveTauA.Solve(mxl, mode: 1);


        for (int i = 0; i < result.f.Length; i++)
        {
            Debug.Log($"f[{i}] = {result.f[i]:F6}, " +
                      $"|λ| = {result.lambdaMod[i]:F6}, " +
                      $"y_a = {result.yA[i]:F6}");
        }


        for (int i = 1; i < uvs.Length; i++)
        {
            modelDirs_k.Add(v3s[2 + i]);
            targetDirs_k.Add(F1F2s[2 + i]);
            Quaternion Q = AVD.KabschAlign(modelDirs_k, targetDirs_k);
            quaternions[i] = Q;
            double[] X_delta = QuaternionToLie(Q);
            doubles.Add(X_delta);
            memory.AddDelta(X_delta);
            double[] X_total = memory.GetCurrentCumulative();
            Complex tau = memory.XToTau(X_total);
            complexes.Add(tau);
        }
        Debug.Log($"[{string.Join(", ", F1F2s.Select(v => v.ToString("F6")))}]");
        Debug.Log($"[{string.Join(", ", quaternions.Select(v => v.ToString("F6")))}]");
        Debug.Log($"[{string.Join(", ", complexes.Select(v => v.ToString("F6")))}]");






        VectorList vectorList1 = JsonVectorParser.jsonpy("points");

        Debug.Log(vectorList1.Vector3List.Count);
        xl1(vectorList1.Vector3List, d2, F1F2V3, r.C, r.rp);
        Vss(r.v3, vss,r);




















        float[] externalPotential = new float[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            externalPotential[i] = Vector3.Dot(F1F2V3[i].normalized, vss.normalized);

        }
        Complex[] uvComplex = uvs.Select(uv => new Complex(uv.x, uv.y)).ToArray();
        Complex[] gradStandard = NumericalGradient(uvs, externalPotential, 12);

        // 第 3 步：转换为复梯度 ∂/∂z = 0.5 * (dw/du - i * dw/dv)
        Complex[] AB_vals = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            float dw_du = (float)gradStandard[i].Real;
            float dw_dv = (float)gradStandard[i].Imaginary;
            // 这就是您要的 "色散外力势梯度"！
            AB_vals[i] = 0.5f * new Complex(dw_du, -dw_dv);

        }
        float[] avg = new float[uvs.Length];
        for (int k = 0; k < uvs.Length; k++)
        {
            float sum = 0f;
            sum += Quaternion.Angle(quaternions[k], R_total) * Mathf.Deg2Rad;
            avg[k] = sum /quaternions.Length ;
        }
        Complex[] gradSt = NumericalGradient(uvs, avg, 12);

        // 3. 转换为复梯度 ∂/∂z = 0.5 * (∂/∂u - i ∂/∂v)
        Complex[] quatGrad = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            float dw_du = (float)gradSt[i].Real;
            float dw_dv = (float)gradSt[i].Imaginary;
            quatGrad[i] = 0.5f * new Complex(dw_du, -dw_dv);

        }

        LocalLensVolumeExtractor.ComputeAllFeatures(points1, points2,
      out float[] I_arr, out float[] V_arr);
       
        Complex[] gradstv = NumericalGradient(uvs, V_arr, 12);
        Complex[] quatv = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
        {
            float dw_du = (float)gradstv[i].Real;
            float dw_dv = (float)gradstv[i].Imaginary;
            quatv[i] = 0.5f * new Complex(dw_du, -dw_dv);
        }

        Complex[] totalGrad = new Complex[uvs.Length];
      
        Complex[] ABN = NormalizeToRMS(AB_vals, 1.0);
        Complex[] quatGradN = NormalizeToRMS(quatGrad, 1.0);
        Complex[] quatvN = NormalizeToRMS(quatv, 1.0);


        for (int i = 0; i < uvs.Length; i++)
            totalGrad[i] = ABN[i] + quatGradN[i] + quatvN[i];
        Vector2 mean = Vector2.zero;
        for (int i = 0; i < uvs.Length; i++) mean += uvs[i];
        mean /= uvs.Length;

        float rmsUv = 0;
        for (int i = 0; i < uvs.Length; i++)
            rmsUv += (uvs[i] - mean).sqrMagnitude;
        rmsUv = Mathf.Sqrt(rmsUv / uvs.Length);

        // 2. 归一化 f
        Complex[] fNorm = new Complex[uvs.Length];
        for (int i = 0; i < uvs.Length; i++)
            fNorm[i] = new Complex(
                (uvs[i].x - mean.x) / rmsUv,
                (uvs[i].y - mean.y) / rmsUv);



        // 拟合 ABCD
        var (A, B, C, D, E) = FitPolynomial5(fNorm, totalGrad);
        Debug.Log((A, B, C, D, E));

        Debug.Log((r.v3,r1.v3,r2.v3));
     























    }
   

    public static double[] QuaternionToLie(Quaternion q)
    {
        float w = Mathf.Clamp(q.w, -1f, 1f);
        float theta = 2f * Mathf.Acos(w);

        Vector3 axis = new Vector3(q.x, q.y, q.z);
        float axisLen = axis.magnitude;
        if (axisLen < 1e-9f) return new double[3];
        axis /= axisLen;

        return new double[]
        {
        theta * axis.x,
        theta * axis.y,
        theta * axis.z
        };
    }

    static Complex[] NormalizeToRMS(Complex[] a, double targetRms = 1.0)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i].Magnitude * a[i].Magnitude;
        double rms = Math.Sqrt(s / a.Length);
        if (rms < 1e-30) return a;
        double scale = targetRms / rms;
        var o = new Complex[a.Length];
        for (int i = 0; i < a.Length; i++) o[i] = a[i] * scale;
        return o;
    }

    float rms(Complex[] a)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i].Magnitude * a[i].Magnitude;
        return Mathf.Sqrt((float)(s / a.Length));
    }

    public static Complex[] NumericalGradient(Vector2[] uv, float[] values, int K)
    {
        int N = uv.Length;
        Complex[] grad = new Complex[N];
        if (N < 3) return grad;

        for (int i = 0; i < N; i++)
        {
            // 1. 计算距离并排序
            var dists = new (int index, float dist)[N];
            for (int j = 0; j < N; j++)
            {
                float dx = uv[j].x - uv[i].x;
                float dy = uv[j].y - uv[i].y;
                dists[j] = (j, Mathf.Sqrt(dx * dx + dy * dy));
            }

            var neighbors = dists
                .OrderBy(d => d.dist)
                .Where(d => d.dist > 1e-8)
                .Take(Math.Min(K, N))
                .ToArray();

            int M = neighbors.Length;
            if (M < 3) { grad[i] = Complex.Zero; continue; }

            // 2. 构造矩阵 A 和向量 b
            var A = Matrix<double>.Build.Dense(M, 3);
            var b = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(M);
            for (int k = 0; k < M; k++)
            {
                int idx = neighbors[k].index;
                A[k, 0] = uv[idx].x;
                A[k, 1] = uv[idx].y;
                A[k, 2] = 1.0;
                b[k] = values[idx];
            }

            // 3. 用 SVD 求解最小二乘
            var svd = A.Svd();

            // 4. 手动用 SVD 求解 beta = V · S⁺ · U^T · b
            var U = svd.U;    // M × M
            var S = svd.S;          // min(M, 3) 个奇异值
            var V = svd.VT;    // 3 × 3

            int m = A.RowCount;    // = M
            int n = A.ColumnCount; // = 3
            int kk = S.Count;      // MathNet 的 Vector<T> 用 Count

            // UTy = U^T · b
            var UTy = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(kk);
            for (int r = 0; r < kk; r++)
            {
                double sum = 0;
                for (int c = 0; c < m; c++)
                    sum += U[c, r] * b[c];
                UTy[r] = sum;
            }

            // beta = V · S⁺ · UTy
            var beta = MathNet.Numerics.LinearAlgebra.Vector<double>.Build.Dense(n);
            for (int r = 0; r < n; r++)
            {
                double sum = 0;
                for (int c = 0; c < kk; c++)
                {
                    double sInv = (S[c] > 1e-12) ? 1.0 / S[c] : 0.0;
                    sum += V[c, r] * (sInv * UTy[c]);
                }
                beta[r] = sum;
            }

            grad[i] = new Complex(beta[0], beta[1]);
        }

        return grad;
    }
    public static (Complex A, Complex B, Complex C, Complex D, Complex E)
  FitPolynomial5(Complex[] f, Complex[] F)
    {
        int N = f.Length;
        var X = Matrix<Complex>.Build.Dense(N, 5);
        var Y = MathNet.Numerics.LinearAlgebra.Vector<Complex>.Build.Dense(N);

        for (int i = 0; i < N; i++)
        {
            Complex z = f[i];
            Complex zb = Complex.Conjugate(z);

            X[i, 0] = z;            // A 的基函数
            X[i, 1] = zb;           // B 的基函数
            X[i, 2] = z * z;        // C 的基函数
            X[i, 3] = zb * zb;      // D 的基函数
            X[i, 4] = z.Magnitude * z.Magnitude;  // E 的基函数 = |z|^2

            Y[i] = F[i];
        }

        var svd = X.Svd();
        var beta = svd.Solve(Y);

        return (beta[0], beta[1], beta[2], beta[3], beta[4]);
    }
    public void Vss(Vector3 v3, Vector3 vss,rpV3.Result r)
    {

        Vector3 v_flat = v3.normalized;
        Vector3 v_2 = vss;
        // 求 R_ray 及其逆
        Quaternion R_ray = Quaternion.FromToRotation(Vector3.forward, v_flat);
        Quaternion R_ray_inv = Quaternion.Inverse(R_ray);   // 等价于 FromToRotation(v_flat, Vector3.forward
        // 反解 v_bent
        Vector3 v_bent = (R_ray_inv * v_2).normalized;
        Quaternion R_space = Quaternion.FromToRotation(v_flat, v_bent);
        // 乘积：R_ray × R_space（空间先，折线后）
        R_total = R_ray * R_space;
        Vector3 axis = Vector3.Cross(v_flat, v_bent).normalized;
        // 旋转角
        float deltaAngle = Vector3.Angle(v_flat, v_bent);
        // 旋转矩阵
        Quaternion R = Quaternion.AngleAxis(deltaAngle, axis);
        Vector3 ex = new Vector3(1, 0, 0);
        Vector3 ey = new Vector3(0, 1, 0);
        Vector3 ez = new Vector3(0, 0, 1);
        Vector3 ex_bent = R * ex;
        Vector3 ez_bent = R * ez;
        Vector3 ey_bent = R * ey;

        float ax = Mathf.Abs(v_flat.x);
        float ay = Mathf.Abs(v_flat.y);
        float az = Mathf.Abs(v_flat.z);
        float zLength = Mathf.Max(ax, Mathf.Max(ay, az));
        float z2 = 1 - zLength;
        Vector3 v_final;
       
       
        if (zLength == ax) { v_final = R_space * ex_bent * zLength; }
        else
        {
            if (zLength == ay)
            {
                v_final = R_space * ey_bent * zLength;
            }
            if(zLength == az)
            {
                v_final = R_space * ez_bent * zLength;
            }
            else
            {
                v_final = R_space * ez_bent * zLength;
            }
        }

        if(z2 ==0)
        {
            z2 = 0.5f;
            zLength = 0.5f;
        }
        Vector3 V_3 = Vector3.Cross(v_final, v_2).normalized;
        Vector3 V_A = Vector3.zero + V_3 * z2;
        Vector3 V_D = Vector3.zero - V_3 * z2;
        Vector3 V = v_final;
        Vector3 d = v_final.normalized;
        Vector3 n = V_3.normalized;
        float a = zLength * 0.5f; // 沿光轴方向的延伸
        float b = z2;             // 沿法线方向的弯曲
        Vector3 v_c = v_final - V_A - v_final.normalized * z2;
        Vector3 v_c1 = v_final + V_A;
        Vector3 V_q1 = v_final + v_2 - V_A - (v_final / zLength) * z2;
        Vector3 V_q2 = v_final + v_2 + V_A;
        Vector3 inter1, inter2;
        FindIntersections(v_final, V_A, V_3, v_c, v_c1, out inter1, out inter2);
        Vector3 vz2 = GetVertexFromFourPoints(inter1, inter2, V_q1, V_q2);
        var (points1, en1) = GetParabolaSegmentPoints(v_final, V_A, V_D);
        var (points2, en2) = GetParabolaSegmentPoints(vz2, V_q1, V_q2);
        GuidedResult r2 = LmgdBridge.RunVote(v3, r.rp, inter1, inter2, en1, en2);
        this.points1 = points1;
        this.points2 = points2;
    }
    public static (List<Vector3> points, float energy) GetParabolaSegmentPoints(
   Vector3 v_final, Vector3 start, Vector3 end, int numPoints = 200)
    {
        float zLength = v_final.magnitude;
        Vector3 e1 = v_final.normalized;

        // 用 start 和 end 确定与 e1 正交的局部坐标轴 e2
        Vector3 delta = end - start;
        // 去掉 delta 在 e1 方向的分量，得到横向分量
        Vector3 perp = delta - Vector3.Dot(delta, e1) * e1;
        if (perp.sqrMagnitude < 1e-9f)
        {
            // 退化：start 和 end 都在对称轴上，无法确定平面，返回直线段
            List<Vector3> linePoints = new List<Vector3>(numPoints);
            for (int i = 0; i < numPoints; i++)
            {
                float t = i / (float)(numPoints - 1);
                linePoints.Add(Vector3.Lerp(start, end, t));
            }
            return (linePoints, 0f);
        }
        Vector3 e2 = perp.normalized;

        // 用 start 和 end 在 e2 上的投影确定积分区间
        float z2 = perp.magnitude * 0.5f;          // 半宽（基于区间长度的一半）
        float v_start = Vector3.Dot(start, e2);
        float v_end = Vector3.Dot(end, e2);

        // 确保 v_start < v_end
        float minV = Mathf.Min(v_start, v_end);
        float maxV = Mathf.Max(v_start, v_end);

        // 采样抛物线点
        List<Vector3> points = new List<Vector3>(numPoints);
        for (int i = 0; i < numPoints; i++)
        {
            float t = i / (float)(numPoints - 1);
            float vCoord = minV + (maxV - minV) * t;
            float uCoord = zLength - (zLength / (z2 * z2)) * vCoord * vCoord;
            Vector3 pt = uCoord * e1 + vCoord * e2;
            points.Add(pt);
        }

        // 计算弯曲能量
        float energy = ComputeBendEnergy(zLength, z2, e2, start, end, segments: numPoints * 2);

        return (points, energy);
    }
    private static float ComputeBendEnergy(float zLength, float z2, Vector3 e2, Vector3 start, Vector3 end, int segments)
    {
        // 获取局部 v 坐标
        float v_start = Vector3.Dot(start, e2);
        float v_end = Vector3.Dot(end, e2);
        if (v_start > v_end) { float tmp = v_start; v_start = v_end; v_end = tmp; }

        float k = (2f * zLength) / (z2 * z2);
        float f(float v) => (k * k) / Mathf.Pow(1f + k * k * v * v, 2.5f);

        // 辛普森积分
        float h = (v_end - v_start) / segments;
        float sum = f(v_start) + f(v_end);
        for (int i = 1; i < segments; i++)
        {
            float v = v_start + i * h;
            sum += (i % 2 == 0) ? 2f * f(v) : 4f * f(v);
        }
        return (h / 3f) * sum;
    }
    public static bool FindIntersections(
    Vector3 v_final, Vector3 V_A, Vector3 V_3, Vector3 v_c, Vector3 v_c1, out Vector3 inter1, out Vector3 inter2)
    {
        inter1 = inter2 = Vector3.zero;

        float zLength = v_final.magnitude;
        float z2 = V_A.magnitude;

        // 0) 硬性退化保护
        if (zLength < 1e-6f || z2 < 1e-6f) return false;
        if (V_3.sqrMagnitude < 1e-12f) return false;

        Vector3 e1 = v_final.normalized;
        Vector3 e2 = V_3.normalized;

        float u0 = Vector3.Dot(v_c, e1);
        float v0 = Vector3.Dot(v_c, e2);
        float u1 = Vector3.Dot(v_c1, e1);
        float v1 = Vector3.Dot(v_c1, e2);

        float du = u1 - u0;
        float dv = v1 - v0;

        float k = zLength / (z2 * z2);
        float A = k * dv * dv;
        float B = k * 2f * v0 * dv + du;
        float C = k * v0 * v0 + u0 - zLength;

        // 容差：交点是相切级别，必须放
        const float DISC_EPS = 1e-9f;
        const float S_EPS = 1e-6f;
        const float A_EPS = 1e-12f;

        float s1, s2;
        bool hasTwo = false;

        if (Mathf.Abs(A) < A_EPS)
        {
            // 1) 退化为线性方程 B·s + C = 0
            if (Mathf.Abs(B) < A_EPS) return false;
            float s = -C / B;
            if (s < -S_EPS || s > 1f + S_EPS) return false;
            s = Mathf.Clamp01(s);
            inter1 = v_c + s * (v_c1 - v_c);
            inter2 = inter1;          // 单根，调用方需知
            return true;              // 或返回 bool + 根数枚举
        }
        else
        {
            float disc = B * B - 4f * A * C;
            if (disc < -DISC_EPS) return false;   // 真无解
            float sqrtD = Mathf.Sqrt(Mathf.Max(0f, disc));
            s1 = (-B - sqrtD) / (2f * A);
            s2 = (-B + sqrtD) / (2f * A);
        }

        // 2) 放宽 s 区间，并裁剪回 [0,1]
        List<float> sVals = new List<float>(2);
        if (s1 >= -S_EPS && s1 <= 1f + S_EPS) sVals.Add(Mathf.Clamp01(s1));
        if (s2 >= -S_EPS && s2 <= 1f + S_EPS) sVals.Add(Mathf.Clamp01(s2));
        sVals.Sort();

        if (sVals.Count < 2) return false;   // 3) 明确失败，不再静默降级

        inter1 = v_c + sVals[0] * (v_c1 - v_c);
        inter2 = v_c + sVals[1] * (v_c1 - v_c);
        return true;
    }
    public static Vector3 GetVertexFromFourPoints(Vector3 p1, Vector3 p2, Vector3 p3, Vector3 p4)
    {
        // 1. 建立平面局部坐标系
        Vector3 origin = p1;
        Vector3 xAxis = (p2 - p1).normalized;
        if (xAxis.sqrMagnitude < 1e-8f)
        {
            Debug.LogError("p1 和 p2 重合，无法建立坐标系");
            return Vector3.zero;
        }

        // 平面法线（取 p1,p2,p3）
        Vector3 normal = Vector3.Cross(p2 - p1, p3 - p1).normalized;
        if (normal.sqrMagnitude < 1e-8f)
        {
            Debug.LogError("三个点共线，无法确定平面");
            return Vector3.zero;
        }
        Vector3 yAxis = Vector3.Cross(normal, xAxis).normalized;
        float X2 = Vector3.Dot(p2 - origin, xAxis);
        float Y2 = Vector3.Dot(p2 - origin, yAxis);
        float X3 = Vector3.Dot(p3 - origin, xAxis);
        float Y3 = Vector3.Dot(p3 - origin, yAxis);
        float X4 = Vector3.Dot(p4 - origin, xAxis);
        float Y4 = Vector3.Dot(p4 - origin, yAxis);

        // 3. 用三个点 (p2, p3, p4) 求解 y = a x^2 + b x + c
        // 构造线性方程组：
        // [x2^2, x2, 1] [a]   [y2]
        // [x3^2, x3, 1] [b] = [y3]
        // [x4^2, x4, 1] [c]   [y4]
        float x2 = X2, y2 = Y2;
        float x3 = X3, y3 = Y3;
        float x4 = X4, y4 = Y4;

        float det = x2 * x2 * (x3 - x4) + x3 * x3 * (x4 - x2) + x4 * x4 * (x2 - x3);
        if (Mathf.Abs(det) < 1e-10f)
        {
            Debug.LogError("三个点的 x 坐标线性相关，无法求解");
            return Vector3.zero;
        }

        float a = (y2 * (x3 - x4) + y3 * (x4 - x2) + y4 * (x2 - x3)) / det;
        float b = (x2 * x2 * (y3 - y4) + x3 * x3 * (y4 - y2) + x4 * x4 * (y2 - y3)) / det;
        float c = (x2 * x2 * (x3 * y4 - x4 * y3) + x3 * x3 * (x4 * y2 - x2 * y4) + x4 * x4 * (x2 * y3 - x3 * y2)) / det;

        // （可选）验证 p1 是否满足该方程，若偏差微小则忽略

        // 4. 计算顶点局部坐标
        if (Mathf.Abs(a) < 1e-8f)
        {
            Debug.LogWarning("a 接近零，不是抛物线，可能是直线");
            return Vector3.zero;
        }
        float xv = -b / (2f * a);
        float yv = c - b * b / (4f * a);

        // 5. 转回世界坐标
        Vector3 vertex = origin + xv * xAxis + yv * yAxis;
        return vertex;
    }

    public static float[][] ComputeProbabilitiesFromTaus(Complex[] zs, Complex t30, Complex t45)
    {
        // 生成两个一维椭圆曲线格


        int n = zs.Length;
        float[] d1Arr = new float[n];
        float[] d2Arr = new float[n];
        for (int i = 0; i < n; i++)
        {
            Complex d1z = FastLattice.NearestLatticePoint(zs[i], t30);
            Complex d2z = FastLattice.NearestLatticePoint(zs[i], t45);

            float d1 = (float)(zs[i] - d1z).Magnitude;
            float d2 = (float)(zs[i] - d2z).Magnitude;
            d1Arr[i] = d1;
            d2Arr[i] = d2;
        }
        float[] sigm = new float[3];
        // 2. 分别估计 sigma1 和 sigma2（使用 RMS）
        float sigma1 = ComputeRMS(d1Arr);
        float sigma2 = ComputeRMS(d2Arr);
        sigm[1] = sigma1;
        sigm[2] = sigma2;
        // 3. 计算两个独立概率场
        float[] prob1 = new float[n]; // 第一个焦点对应的概率
        float[] prob2 = new float[n]; // 第二个焦点对应的概率

        for (int i = 0; i < n; i++)
        {
            prob1[i] = Mathf.Exp((float)(-(d1Arr[i] * d1Arr[i]) / (2f * sigma1 * sigma1)));
            prob2[i] = Mathf.Exp((float)(-(d2Arr[i] * d2Arr[i]) / (2f * sigma2 * sigma2)));
        }

        // 可选：整体概率（使用组合距离的 sigma），但通常分开使用即可

      
        // 返回三个概率数组
        return new float[][] { prob1, prob2, sigm };
    }

    public static float ComputeRMS(float[] values)
    {
        double sumSq = 0f;
        foreach (double v in values) sumSq += v * v;
        return Mathf.Sqrt((float)(sumSq / values.Length));
    }
    public static (Complex tau1, Complex tau2) ComputeTaus()
    {
        // n = 2  →  k = 1/2，k' = √3/2
        double k1 = 0.5;
        double kp1 = Math.Sqrt(1.0 - k1 * k1);   // = √3/2
        double K1 = Elliptic.K(k1);
        double Kp1 = Elliptic.K(kp1);
        Complex tau1 = new Complex(0.0, Kp1 / K1);

        // n = √2 →  k = 1/√2，k' = 1/√2
        double k2 = 1.0 / Math.Sqrt(2.0);
        double kp2 = Math.Sqrt(1.0 - k2 * k2);   // = 1/√2
        double K2 = Elliptic.K(k2);
        double Kp2 = Elliptic.K(kp2);
        Complex tau2 = new Complex(0.0, Kp2 / K2);

        // τ 的虚部天然 > 0，不需要修正
        return (tau1, tau2);
    }
    public static (Vector3 F1, Vector3 F2) ExtractFoci(
 List<Vector3> points,
 float[] probFocus1, float sigma1,   // 统一 double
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












    /// <summary>
    /// </summary>
    /// <param name="Q"></param>
    /// <param name="freqBins"></param>
    /// <returns></returns>
    public static (float A, Vector3 Bvec) FitDispersion(
    Dictionary<Vector3, float[]> Q,
    float[] freqBins)
    {
        List<Vector3> xs = new List<Vector3>();
        List<float> fs = new List<float>();
        int N = freqBins.Length;
        foreach (var kv in Q)
        {
            Vector3 dir = kv.Key;
            float[] arr = kv.Value;
            float sumW = 0f, sumF = 0f;
            for (int i = 0; i < N; i++)
            {
                sumW += arr[i];
                sumF += arr[i] * freqBins[i];
            }
            if (sumW > 1e-8f)
            {
                xs.Add(dir);
                fs.Add(sumF / sumW);
            }
        }
        int n = xs.Count;
        if (n < 4) // 至少需要4个点才能拟合三维平面
        {
            Debug.LogWarning("数据点不足，无法可靠拟合三维色散。");
            return (0f, Vector3.zero);
        }

        // 2. 构造矩阵 A (n x 4) 和向量 b (n)
        // 方程：f = A + Bx*x + By*y + Bz*z
        // 即 [1, x, y, z] * [A, Bx, By, Bz]^T = f
        // 用正规方程求解： (X^T X) * coeff = X^T f
        float[,] XtX = new float[4, 4];
        float[] Xtf = new float[4];

        for (int i = 0; i < n; i++)
        {
            float x = xs[i].x, y = xs[i].y, z = xs[i].z;
            float f = fs[i];
            // 构造行向量 [1, x, y, z]
            float[] row = { 1f, x, y, z };
            // 累加 X^T X
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    XtX[r, c] += row[r] * row[c];
            // 累加 X^T f
            for (int r = 0; r < 4; r++)
                Xtf[r] += row[r] * f;
        }

        // 3. 解线性方程组 (高斯消元)
        float[] coeff = SolveLinearSystem(XtX, Xtf);
        float A = coeff[0];
        Vector3 Bvec = new Vector3(coeff[1], coeff[2], coeff[3]);

        return (A, Bvec);
    }

    // 高斯消元（4x4）
    static float[] SolveLinearSystem(float[,] A, float[] b)
    {
        int n = 4;
        // 增广矩阵
        float[,] aug = new float[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                aug[i, j] = A[i, j];
            aug[i, n] = b[i];
        }

        // 前向消元
        for (int i = 0; i < n; i++)
        {
            // 选主元
            int maxRow = i;
            for (int k = i + 1; k < n; k++)
                if (Mathf.Abs(aug[k, i]) > Mathf.Abs(aug[maxRow, i]))
                    maxRow = k;
            // 交换行
            for (int j = i; j <= n; j++)
            {
                float tmp = aug[i, j];
                aug[i, j] = aug[maxRow, j];
                aug[maxRow, j] = tmp;
            }
            if (Mathf.Abs(aug[i, i]) < 1e-12f) continue;

            // 消去下方
            for (int k = i + 1; k < n; k++)
            {
                float factor = aug[k, i] / aug[i, i];
                for (int j = i; j <= n; j++)
                    aug[k, j] -= factor * aug[i, j];
            }
        }

        // 回代
        float[] x = new float[n];
        for (int i = n - 1; i >= 0; i--)
        {
            x[i] = aug[i, n];
            for (int j = i + 1; j < n; j++)
                x[i] -= aug[i, j] * x[j];
            x[i] /= aug[i, i];
        }
        return x;
    }

    /// <summary>
    /// 轴向量版：轴由外部给（例如拟合出的 F1-F2），C 不变。
    /// 这是 xl1 想要的形式 —— "分析数据方向对所有三维记忆的影响"。
    /// 焦点放在【轴上】：f1/f2 = C + (h ± c)·axis。
    /// </summary>
    public static float[] ComputeProbabilities(List<Vector3> points, float d2, Vector3 axis, Vector3 C, float rp,float a)
    {
        if (points == null || points.Count == 0) return new float[0];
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
        return fff;
    }
    public Vector3 vss;
    public Dictionary<Vector3, float[]> q = new Dictionary<Vector3, float[]>();
    public void xl1(List<Vector3> points, float d2,List<Vector3> F1F2V3, Vector3 C, float rp)
    {

        for (int i = 0; i < points.Count; i++)
        {
            float[] fff = ComputeProbabilities(points, d2, F1F2V3[i], C, rp,a);
            if (!q.ContainsKey(F1F2V3[i]))
            {
                q.Add(F1F2V3[i], fff);
            }
        }
        float[] freqBins = new float[points.Count];
        for (int i = 0; i < points.Count; i++)
        {
            freqBins[i] = i;
        }
        var (a22, b22) = FitDispersion(q, freqBins);
        this.vss = b22;
        Debug.Log(vss.normalized);
    }

    /// <summary>
    /// 3D 点 → 记忆复数（th4 的逆）。
    ///
    /// 原版的假设（错）：
    ///   轴 = 世界 Z 轴，原点 = 世界原点。
    ///
    /// 修正后：
    ///   1) 平移到 C（锥底中心）；
    ///   2) 把 v3 旋转到 Z 轴（v3 = 局部 Z）；
    ///   3) 再做径向幂律 Rs = (r/rp)^(1/sin d2)。
    ///
    /// 这样 nth4 和 th4 在同一局部坐标系里，才真正互逆。
    /// </summary>
    public static Complex nth4(Vector3 vs3, float d2, float rp,
                               Vector3 v3, Vector3 C)
    {
        d2 = d2 * Mathf.Deg2Rad;

        // ---- 1. 变到局部坐标系：减 C，把 v3 转到 Z ----
        Vector3 local = vs3 - C;
        Vector3 axis = (v3.sqrMagnitude > 1e-12f) ? v3.normalized : Vector3.forward;
        Quaternion q = Quaternion.FromToRotation(axis, Vector3.forward);
        local = q * local;

        // ---- 2. 局部坐标系下，轴就是 Z ----
        float rs = Mathf.Sqrt(local.x * local.x + local.y * local.y);   // 到 Z 轴距离
        float zs = local.z;                                              // 沿 Z 轴
        float phis = Mathf.Atan2(local.y, local.x);                      // 绕 Z 方位角
        if (phis < 0) phis += 2 * Mathf.PI;

        // ---- 3. 到顶点距离（= 锥面上一点到锥顶的距离）----
        float r = Mathf.Sqrt(rs * rs + zs * zs);

        // ---- 4. 共形径向幂律 ----
        float sin_d2 = Mathf.Sin(d2);
        float Rs = Mathf.Pow(r / rp, 1.0f / sin_d2);

        // ---- 5. 相位 = 方位角 ----
        float thetas = phis;
        while (thetas < 0) thetas += 2 * Mathf.PI;
        while (thetas >= 2 * Mathf.PI) thetas -= 2 * Mathf.PI;

        // ---- 6. 复数 ----
        return new Complex(Rs * Mathf.Cos(thetas), Rs * Mathf.Sin(thetas));
    }
















}
