using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
using Vector4 = UnityEngine.Vector4;
using Complex = System.Numerics.Complex;
using MathNet.Numerics.LinearAlgebra;
public class sjy 
{
    public List<Vector3> vector3s;
    public float d2;          // jh 计算出的半顶角
    public float rp;                // 母线长
    public Vector3 v3;              // 主轴方向
    public int a2;
    public float e3;// 点云总数（在 jh 
    public Vector3 vss;
    public List<Vector3> uvss;
    public Vector2[] uvs;
    public List<float> ts;          // 点相对该椭圆的角度参数 t = atan2(ξ2/b, ξ1/a)（ξ = 点 - 椭圆心）
    public List<float> us;          // 归一化弧长 u(t) = s(t)/c3（等距意义下的位置）
    public List<float> argTaus;     // 切向方向角 arg tau = atan2(b cos t, -a sin t)
    public List<float> ds;          // 到局部轴 u2 = normalize(c1-c2) 的垂距 / rp（"准确位置"）
    public float theta2;
    public float H;
 
    public float jh(int a1)
    {
        a2 = vector3s.Count;
        if (vector3s.Count <= 0f) return float.NaN;
        float e = Mathf.Pow(vector3s.Count, 1f / a1);

        float d1 = (float)Math.Asin(e / (1 + e * e));
        d2 = (float)(45 - (d1 * 180 / Math.PI));
        double d3 = (Mathf.Asin(e) - d1) * 180 / Math.PI;
        if (!double.IsNaN(d3) && d2 <= 30.0f) fjh(d1); else { fsy(d1, e); }
        ;
        Debug.Log(d2);
        return d2;

    }
  

    public void fjh(float d1)

    {
        double k = Math.Sin(d1);
        double dk = 1 - 4 * k * k;
        double jk = Math.Sqrt(dk);
        double e1 = (1 - jk) / (2 * k);
        double e2 = (1 + jk) / (2 * k);
        float sj = (float)((e2 * e2 - 1f) / (e2 * e2 + 1f));
        float jd2 = Mathf.Asin(sj) * Mathf.Rad2Deg;
    }
    public void fsy(float d1, float e)
    {
        Complex d0 = Complex.Asin(e);
        Complex d3 = (d0 - d1) * 180 / Math.PI;//复数角
        double k = Math.Sin(d2 * Mathf.Deg2Rad);
        double dk = 1 - 4 * k * k;
        double jk = Math.Sqrt(dk);
        Complex complexDk = new Complex(dk, 0);
        Complex jk_complex = Complex.Sqrt(complexDk);
    }



    public Vector3[][] point1s;
    public Vector3[][] dn()
    {
        int jj = (int)(360 / d2);
        List<float> s = new List<float>();
        for (int i = 0; i < jj; i++)
        {
            float angleDeg = i * d2;
            if (angleDeg == 0 || angleDeg == 90)
                continue;
            float v = (float)Math.Tan(angleDeg * Mathf.Deg2Rad);
            s.Add(v);
        }

        Vector3[][] vector3s1 = new Vector3[jj][];
        for (int i = 0; i < jj; i++)
        {
            vector3s1[i] = new Vector3[a2];
        }

        for (int i2 = 0; i2 < a2; i2++)
        {
            for (int i = 0; i < s.Count; i++)
            {
                Vector3 v = new Vector3(
                    (float)(vector3s[i2].x * s[i]),
                    (float)(vector3s[i2].y * s[i]),
                    (float)(vector3s[i2].z * s[i])
                );
                vector3s1[i][i2] = v;
              
            }
        }
        this.point1s = vector3s1;
        return vector3s1;
    }
    
    public Vector3[][] point2;
    public Vector3[][] sxxx()
    {
        Vector3 v3 = nsjy.pca(vector3s);
        // 1. 计算主轴方向 v3
        Vector3[][] vector3s1 = point1s;
        // 2. 生成所有扇区的方向向量 vcsArray
        Vector3 cs = Vector3.Cross(v3, Vector3.up).normalized;
        int jj = (int)(360 / d2);
        Vector3[] vcsArray = new Vector3[jj];
        for (int i = 0; i < jj; i++)
            vcsArray[i] = Quaternion.AngleAxis(i * d2, v3) * cs;

        // 3. 计算总点数
        int totalPoints = 0;
        for (int s = 0; s < vector3s1.Length; s++)
            totalPoints += vector3s1[s].Length;

        // 4. 结果数组
        Vector3[][] vectors2 = new Vector3[2][];
        vectors2[0] = new Vector3[totalPoints];
        vectors2[1] = new Vector3[totalPoints];

        // 5. 计算每个扇区的局部 prmax（原始最大垂直距离）
        float[] prmax = new float[jj];
        for (int sectorIdx = 0; sectorIdx < jj; sectorIdx++)
        {
            Vector3[] points = vector3s1[sectorIdx];
            if (points == null || points.Length == 0) continue;
            Vector3 vcs = vcsArray[sectorIdx];
            float maxPerp = 0f;
            foreach (Vector3 point in points)
            {
                Vector3 Ap = point - vcs;
                Vector3 perp = Ap - Vector3.Project(Ap, vcs);
                float mag = perp.magnitude;
                if (mag > maxPerp) maxPerp = mag;
            }
            prmax[sectorIdx] = maxPerp;
        }

        // ★ 计算全局最大半径（所有扇区中最大的 prmax） ★
        rp = 0;
        for (int i = 0; i < jj; i++)
            if (prmax[i] > rp) rp = prmax[i];
        // 若所有 prmax 均为 0，则设为 0（或极小值以防除零，但这里仅输出）

        // 6. 第二遍：用原始 prmax 生成圆上交点（保持实际尺度）
        int idx = 0;
        for (int sectorIdx = 0; sectorIdx < jj; sectorIdx++)
        {
            Vector3[] points = vector3s1[sectorIdx];
            if (points == null || points.Length == 0) continue;
            Vector3 vcs = vcsArray[sectorIdx];
            float prmax_local = prmax[sectorIdx];

            foreach (Vector3 point in points)
            {
                Vector3 Ap = point - vcs;
                Vector3 pro = Vector3.Project(Ap, vcs);
                Vector3 perp = Ap - pro;
                float perpMag = perp.magnitude;
                float a = (float)Math.Sqrt(prmax_local * prmax_local - perpMag * perpMag);
                Vector3 dir = perpMag > 1e-6f ? perp.normalized : Vector3.zero;
                Vector3 v1 = pro + dir * a;
                Vector3 v2 = pro - dir * a;
                vectors2[0][idx] = v1;
                vectors2[1][idx] = v2;
                idx++;
            }
        }
        this.point2 = vectors2;
        return vectors2;
    }

    public float[] ComputeProbabilities(List<Vector3> points)
    {
        float d2Rad = d2 * Mathf.Deg2Rad;
        float h = rp * Mathf.Cos(d2Rad);
        float r = rp * Mathf.Sin(d2Rad);
        float a = (rp + r) * 0.5f;
        Vector3 u1 = Vector3.Cross(v3, Vector3.up).normalized;
        if (u1.sqrMagnitude < 1e-6f) u1 = Vector3.Cross(v3, Vector3.forward).normalized;
        Vector3 center = h * v3;
        float c = h * e3;

        Vector3 f1 = c * v3;
        Vector3 f2 = -c * v3;
        float[] fff = new float[points.Count];
        BatchProbability(points, f1, f2, a, fff);
        return fff;
    }

    public static void BatchProbability(List<Vector3> points, Vector3 F1, Vector3 F2, float a, float[] fff)
    {
       
        for (int i = 0; i < points.Count; i++)
        {
            Vector3 p = points[i];
            float d1 = Vector3.Distance(p, F1);
            float d2 = Vector3.Distance(p, F2);
            float delta = d1 + d2 - 2f * a;
            fff[i] = Mathf.Exp(-Mathf.Pow(delta, 2) /(8f * a * a));
        }

    }
   



    public float[] dd2(Vector3 A, Vector3 B, Vector3 C)
    {
        // 1. 计算平面法向量
        Vector3 n = Vector3.Cross(B - A, C - A);  // 以 A 为参考点更安
        n.Normalize();
        Vector3 e1 = (C - A).normalized;          // 以 AC 方向为 X 轴
        Vector3 e2 = Vector3.Cross(n, e1).normalized;

        // 2. 投影三个点到该平面（以 A 为原点）
        Vector2 A2 = Vector2.zero;
        Vector2 B2 = new Vector2(Vector3.Dot(B - A, e1), Vector3.Dot(B - A, e2));
        Vector2 C2 = new Vector2(Vector3.Dot(C - A, e1), Vector3.Dot(C - A, e2));

        // 3. 重心
        Vector2 center = (A2 + B2 + C2) / 3f;

        // 4. 协方差矩阵（使用投影后的二维坐标！）
        float sxx = (A2.x - center.x) * (A2.x - center.x) +
                    (B2.x - center.x) * (B2.x - center.x) +
                    (C2.x - center.x) * (C2.x - center.x);
        float syy = (A2.y - center.y) * (A2.y - center.y) +
                    (B2.y - center.y) * (B2.y - center.y) +
                    (C2.y - center.y) * (C2.y - center.y);
        float sxy = (A2.x - center.x) * (A2.y - center.y) +
                    (B2.x - center.x) * (B2.y - center.y) +
                    (C2.x - center.x) * (C2.y - center.y);

        // 5. 特征值
        float trace = sxx + syy;
        float det = sxx * syy - sxy * sxy;
        float disc = Mathf.Sqrt(Mathf.Max(0, trace * trace - 4f * det));
        float lambda1 = (trace + disc) * 0.5f;
        float lambda2 = (trace - disc) * 0.5f;
        // 6. 半轴（最大面积内切椭圆的半轴 = sqrt(λ/2)）
        float a_ell = Mathf.Sqrt(Mathf.Max(0, lambda1 / 2f));
        float b_ell = Mathf.Sqrt(Mathf.Max(0, lambda2 / 2f));
        // 不再造 b = 0.1a 的假椭圆：三个点不重合 => Steiner 内切椭圆良定义；
        // 极端扁平时 b->0、c3->4a 是正确极限（E(1)=1），精确的 4aE(e) 天然兼容；
        // 而 0.1a 那个兜底会把一个薄片伪造成 10:1 的椭圆，直接污染 c3/cAxis/vabc/q。
        // 7. 周长 = 4a·E(e)：完全第二类椭圆积分（模量 e）
        //    原写法是拉马努金 II 近似，在极端扁率下实测相对误差达 2.4e-3（与 scipy.ellipe 比对）。
        //    这里改用本仓库自带的 Carlson 实现 Elliptic.E(k)，把"环切面 = 椭圆积分"这一条做成精确的。
        double e_mod = Math.Sqrt(Math.Max(0.0, 1.0 - (double)b_ell * b_ell / ((double)a_ell * a_ell)));
        float C_ell = (float)(4.0 * (double)a_ell * Carlsonfk.E(e_mod));
        // 8. 点相对该椭圆的角度参数 t、归一化弧长 u(t)、切向方向 arg tau
        //    注意：点本身一般【不在】这个椭圆上（v_ 是三角形顶点，椭圆内切于三边中点），
        //    t 只是它在同一参数化 (a cos t, b sin t) 下的角度坐标，不是"点在椭圆上的位置"。
        //    s(t) = a*(E(e) - E(pi/2 - t, e))，  c3 = 4aE(e)，  u = s/c3 属于 [0,1)
        //    arg tau = atan2(b*cos t, -a*sin t)：该参数处切向的【方向】，不是位置
        double x1 = (double)C2.x - center.x;
        double x2 = (double)C2.y - center.y;
        double aD = Math.Max((double)a_ell, 1e-12);
        double bD = (double)b_ell;
        float tPar = (float)Math.Atan2(x2 / Math.Max(bD, 1e-12), x1 / aD);
        double c3D = 4.0 * aD * Carlsonfk.E(e_mod);
        double sT = aD * (Carlsonfk.E(e_mod) - Carlsonfk.EInc(Math.PI / 2.0 - tPar, e_mod));
        sT = ((sT % c3D) + c3D) % c3D;                 // 折回 [0, c3)
        float uArc = (float)(sT / c3D);
        float argTau = (float)Math.Atan2(bD * Math.Cos(tPar), -aD * Math.Sin(tPar));
        // 9. 返回 (C_ell, a, b, center.x, center.y, t, u, argTau)
        //    体积比 vabc/Vc 与 cAxis 已舍弃：c3/(2*pi*cAxis) 中位数 1.5333，不是圆柱
        //    （原来的 w1/w2 = sqrt((c3/c2)^2-1) 与 cAxis 因此一并删除）
        return new float[] { C_ell, a_ell, b_ell, center.x, center.y, tPar, uArc, argTau };
    }
    public Vector3[] th2(float theta, float H)
    {
        float sinRot = Mathf.Sin(theta);
        float cosRot = Mathf.Cos(theta);
        float tanX = -H / sinRot;
        // 上半段 (原始 tan > 0)
        // 因为 Y' = -tan(x) * sin(rotX)
        float x = Mathf.Atan(tanX);
        Vector3 c2 = new Vector3(
            x,
            H,
            tanX * cosRot
        );

        // 下半段 (原始 tan < 0)
        float tanX_lower = H / sinRot;        // Y' = tan(x) * sin(rotX)
        float x_lower = Mathf.Atan(tanX_lower);
        Vector3 c1 = new Vector3(
            x_lower,
            H,
            tanX_lower * cosRot
        );
        return new Vector3[] { c1, c2 };
    }
   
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
    public Dictionary<Vector3, float[]> q = new Dictionary<Vector3, float[]>();
    public void xl1(Vector3 v3, List<Vector3> points, float[] vt)
    {
        if (!q.ContainsKey(v3))
        {
            q.Add(v3, vt);
        
        }
       
        for (int i = 0; i < points.Count; i++)
        {

            List<Vector3> y = new List<Vector3>();
            Quaternion q1 = Quaternion.FromToRotation(points[i].normalized, uvss[i]);
            for (int x = 0; x < points.Count; x++)
            {
                y.Add(q1 * points[x]);

            }

            float[] fff = ComputeProbabilities(y);
            if (!q.ContainsKey(uvss[i]))
            {
                q.Add(uvss[i], fff);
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
    
    public List<Vector3> points1;
    public List<Vector3> points2;
    public Quaternion R_total;
    public float[] r;
    public void Vss1(Vector3 v, out Vector3 V, out Vector3 V_A, out Vector3 V_D,
                 out Vector3 V_q1, out Vector3 V_q2)
    {

        Vector3 v_flat = v3;
        Vector3 v_2 = vss;   

        // 求 R_ray 及其逆
        Quaternion R_ray = Quaternion.FromToRotation(Vector3.forward, v_flat);
        Quaternion R_ray_inv = Quaternion.Inverse(R_ray);   // 等价于 FromToRotation(v_flat, Vector3.forward
        // 反解 v_bent
        Vector3 v_bent = (R_ray_inv * v_2).normalized;
        float fj = Mathf.Atan2(v_bent.z, v_bent.x) * Mathf.Rad2Deg;
        float d2_new_rad = Mathf.Acos(v_bent.y);          // 弧度
        float d2_new_deg = d2_new_rad * Mathf.Rad2Deg;    // 度
        if (fj < 0) fj += 360f;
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
        Vector3 ey_bent = R * ey;
        Vector3 ez_bent = R * ez;
        float zLength = Mathf.Sqrt((float)r[2]); // 因为 r 是方差，标准差是其平方根，代表实际长度
        float z2 = 1 - zLength;
        Vector3 v_final = R_space * ez_bent * zLength;//圆锥的数据分布
















        Vector3 V_3 = Vector3.Cross(v_final, v_2).normalized;

        V_A = Vector3.zero + V_3 * z2;
        V_D = Vector3.zero - V_3 * z2;
        V = v_final;
        Vector3 d = v_final.normalized;
        Vector3 n = V_3.normalized;
        float a = zLength * 0.5f; // 沿光轴方向的延伸
        float b = z2;             // 沿法线方向的弯曲
        Vector3 v_c = v_final - V_A - v_final.normalized * z2;
        Vector3 v_c1 = v_final + V_A;
        V_q1 = v_final + v_2 - V_A - (v_final / zLength) * z2;
        V_q2 = v_final + v_2 + V_A;
        var (inter1, inter2) = FindIntersections(v_final, V_A, V_3, v_c, v_c1);
        Debug.Log((inter1 - inter2).normalized);
        Vector3 vz2 = GetVertexFromFourPoints(inter1, inter2, V_q1, V_q2);
        var (points1, en1) = GetParabolaSegmentPoints(v_final, V_A, V_D);
        var (points2, en2) = GetParabolaSegmentPoints(vz2, V_q1, V_q2);
        this.points1 = points1;
        this.points2 = points2;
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
    public static (Vector3 inter1, Vector3 inter2) FindIntersections(
        Vector3 v_final, Vector3 V_A, Vector3 V_3, Vector3 v_c, Vector3 v_c1)
    {
        float zLength = v_final.magnitude;
        float z2 = V_A.magnitude; // 等于 V_A 的长度
        Vector3 e1 = v_final.normalized;
        Vector3 e2 = V_3.normalized; // V_3 已经是单位向量吗？但确保归一化

        // 将直线端点投影到局部坐标系 (e1, e2)
        float u0 = Vector3.Dot(v_c, e1);
        float v0 = Vector3.Dot(v_c, e2);
        float u1 = Vector3.Dot(v_c1, e1);
        float v1 = Vector3.Dot(v_c1, e2);

        float du = u1 - u0;
        float dv = v1 - v0;

        // 构造二次方程 A*s^2 + B*s + C = 0，s 为直线参数 t ∈ [0,1]
        float A = (zLength / (z2 * z2)) * dv * dv;
        float B = (zLength / (z2 * z2)) * 2 * v0 * dv + du;
        float C = (zLength / (z2 * z2)) * v0 * v0 + u0 - zLength;

        float discriminant = B * B - 4 * A * C;
        List<float> sVals = new List<float>();

        if (discriminant >= 0)
        {
            float sqrtD = Mathf.Sqrt(discriminant);
            float s1 = (-B - sqrtD) / (2 * A);
            float s2 = (-B + sqrtD) / (2 * A);
            if (s1 >= 0 && s1 <= 1) sVals.Add(s1);
            if (s2 >= 0 && s2 <= 1) sVals.Add(s2);
            sVals.Sort();
        }

        if (sVals.Count >= 2)
        {
            Vector3 inter1 = v_c + sVals[0] * (v_c1 - v_c);
            Vector3 inter2 = v_c + sVals[1] * (v_c1 - v_c);

            return (inter1, inter2);
        }
        else
        {
            // 降级方案，返回端点
            return (v_c, v_c1);
        }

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
    public static (List<Vector3> points, float energy) GetParabolaSegmentPoints(
    Vector3 v_final, Vector3 start, Vector3 end, int numPoints = 100)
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
    public float[] AverageProbabilitySequence(Dictionary<Vector3, float[]> Q)
    {
        int len = Q.First().Value.Length;
        float[] sum = new float[len];

        foreach (var kv in Q)
        {
            float[] arr = kv.Value;
            for (int i = 0; i < len; i++)
            {
                sum[i] += arr[i];
            }
        }

        // 求平均
        float count = Q.Count;
        for (int i = 0; i < len; i++)
        {
            sum[i] /= count;
        }

        return sum;
    }
    public int com;
    // 诊断输出 (供外部读取)
    public Complex lastTau, lastJ, lastRatio;
    // ==================================================================
    //  rbf  —— 已替换 RBF 的主链
    //
    //  旧链 (保留为下方的 rbf_RBF 以便对照):
    //      Vss1(points1,points2) -> ComputeAllFeatures -> V2 (只有 100 点)
    //      -> MapUVToS3(uvs,V2) -> X       (V2 的逐点信息被压成 theta2 / meanR 两个全局标量)
    //      -> SphericalRBF(X, probs) -> w_pred -> 两层 NumericalGradient -> H
    //      -> stiffnessProj = 0.5*H*z      (名字叫刚度, 里面没有刚度)
    //
    //  新链:
    //      (u,v) -> 双锥两叶 A,B -> J = B - A
    //          d = ||J||,  g = ||[dJ/du, dJ/dv]||_F
    //          I = d/g,    V = I^4 * Phi(g)       闭式 (Phi 是 4 维球冠体积比)
    //      -> H = LensVolumeSimple.LocalQuadHessian(uvs, probs, 12)    叶面局部二次拟合
    //      -> stiffnessProj = Vn ⊙ 0.5*H*z     透镜体积作刚度系数
    //      不再需要: Vss1 抛物线 / MapUVToS3 / S^3 / SphericalRBF / 不完全 Beta
    // ==================================================================
    

    // ==================================================================
    //  势 -> totalGrad -> FitPolynomial -> ABCD -> tau -> j
    //  (原 rbf 尾部原样保留, 供新旧两条路共用)
    //
    //  ★ 本轮新增第 4 项：Jacobi 场二阶变分势能
    //      totalGrad[i] = 6 * ( 刚度[i] + 外势[i] + 取向[i] + jacobiTerm[i] )
    //    · jacobiTerm 由 IndexForm.cs 产出（逐点，长度必须 = uvs.Length）
    //      IndexForm.Result.UJacobi[] = -|J_perp|^2/R_s^2，恒 <= 0
    //    · 必须先归一化到 [0,1]（它无下界，直接加会让最优解变成"把 J 放大到无穷"）；
    //      用 LensVolumeSimple.LogNormalize 时【要排除两个端点】（J_perp 在端点为 0，
    //      log 尺度会被拉开 30+ 个数量级，把内部点全压到同一端）。
    //    · 与 Vn 同索引、同源（都是同一个雅可比场 J 的泛函）⇒ 元素对元素相加。
    //    · 置 null 即退回旧的三项行为。
    // ==================================================================

    /// <summary>
    /// Jacobi 场二阶变分势能项（可选第 4 项）。null = 退回旧的三项行为。
    ///
    /// ★ 一行接线（IndexForm 已经把取幅值 + 归一化都做好了）：
    ///     var idx = IndexForm.Compute(arcA, arcB, R_s, IndexForm.Correspondence.SameParameter);
    ///     jacobiTerm = IndexForm.ToComplex(idx.WjNorm);
    ///   长度必须 = uvs.Length（逐弧采样点，与 Vn 同索引）。
    ///
    ///   ⚠ 若手工构造：必须先取幅值（UJacobi 恒 &lt;= 0），再归一化到 [0,1]；
    ///     归一化的尺度要取【分位数】（默认 2%~98%），不能取 min/max ——
    ///     J_perp 在两端严格为 0，min/max 会把尺度拉开 30+ 个数量级，
    ///     内部点全被压到同一端，归一化后近似常数（等于白加）。
    /// </summary>
    public Complex[] jacobiTerm = null;

    private void BuildABCD(Complex[] stiffnessProj, Complex[] AB_vals, Complex[] quatGrad)
    {
        Complex replacement = 0;

        com = 70;

        Complex[] totalGrad = new Complex[uvs.Length];
        Complex[] f = new Complex[uvs.Length];



        int gradReplacedCount = 0;
        int uvReplacedCount = 0;

        for (int i = 0; i < uvs.Length; i++)
        {
            Complex jac = (jacobiTerm != null && i < jacobiTerm.Length)
                        ? jacobiTerm[i] : Complex.Zero;
            totalGrad[i] = 6 * (stiffnessProj[i] + AB_vals[i] + quatGrad[i] + jac);
            bool replaced = false;
            if (double.IsNaN(totalGrad[i].Real) || double.IsNaN(totalGrad[i].Imaginary))
            {
                totalGrad[i] = replacement;
                replaced = true;
            }
            else if (totalGrad[i].Magnitude > com)
            {
                totalGrad[i] = replacement;
                replaced = true;
            }
            if (replaced) gradReplacedCount++;
        }

        for (int i = 0; i < uvs.Length; i++)
        {
            f[i] = new Complex(uvs[i].x, uvs[i].y);
            bool replaced = false;
            if (double.IsNaN(f[i].Real) || double.IsNaN(f[i].Imaginary))
            {
                f[i] = replacement;
                replaced = true;
            }
            else if (f[i].Magnitude > com)
            {
                f[i] = replacement;
                replaced = true;
            }
            if (replaced) uvReplacedCount++;
        }
        Complex[] f_num = new Complex[f.Length];
        Complex[] grad_num = new Complex[totalGrad.Length];
        for (int i = 0; i < f.Length; i++)
            f_num[i] = new Complex(f[i].Real, f[i].Imaginary);

        for (int i = 0; i < totalGrad.Length; i++)
            grad_num[i] = new Complex(totalGrad[i].Real, totalGrad[i].Imaginary);
        // 拟合 ABCD
        var (A1, B1, C1, D1) = FitPolynomial(f_num, grad_num);
        Complex A= new Complex(A1.Real, A1.Imaginary);
        Complex B = new Complex(B1.Real, B1.Imaginary);
        Complex C = new Complex(C1.Real, C1.Imaginary);
        Complex D = new Complex(D1.Real, D1.Imaginary);
        Complex disc = B * B - 4.0 * A * C;
        Complex sqrtDisc = Complex.Sqrt(disc);
        Complex ratio = (B + sqrtDisc) / (B - sqrtDisc);


        if (ratio.Magnitude > 1)
            ratio = Complex.One / ratio;


        Complex tau = Complex.Log(ratio) / (2 * Math.PI * Complex.ImaginaryOne);   // tau = log(ratio)/(2*pi*i)
        Complex jk = JInvariant(tau);
        lastTau = tau; lastJ = jk; lastRatio = ratio;
        Debug.Log(jk);
        double discRatio = disc.Magnitude / Math.Max((B * B).Magnitude, 1e-30);
        Debug.Log($"|disc|/|B²| = {discRatio:E4}");
        var replaced1 = new List<double>();
        for (int i = 0; i < uvs.Length; i++)
            if (new Complex(uvs[i].x, uvs[i].y).Magnitude > com)
                replaced1.Add(Math.Atan2(uvs[i].y, uvs[i].x));

        double R = Math.Sqrt(
            Math.Pow(replaced1.Average(a => Math.Cos(a)), 2) +
            Math.Pow(replaced1.Average(a => Math.Sin(a)), 2));
        Debug.Log($"被过滤点的角度集中度 R = {R:F4}");
        // f 的模长直方图
        var fMag = f.Select(z => z.Magnitude).ToArray();
        Debug.Log($"f: mean={fMag.Average():F2}, median={fMag.OrderBy(x => x).ElementAt(fMag.Length / 2):F2}, max={fMag.Max():F2}");

        // f 的相位集中度
        var fPhase = f.Select(z => z.Phase).ToArray();
        double Rf = Math.Sqrt(
            Math.Pow(fPhase.Average(a => Math.Cos(a)), 2) +
            Math.Pow(fPhase.Average(a => Math.Sin(a)), 2));
        Debug.Log($"f 相位集中度 R = {Rf:F4}");






    }
    public static Complex JInvariant(Complex tau)
    {
        Complex q = Complex.Exp(2*Math.PI * Complex.ImaginaryOne * tau);   // q = exp(2*pi*i*tau) = ratio
        // j = (θ₂⁸ + θ₃⁸ + θ₄⁸)³ / (θ₂θ₃θ₄)⁸
        // 简化：用 q-级数
        Complex j = Complex.One / q + 744 + 196884 * q
                  + 21493760 * q * q + 864299970 * Complex.Pow(q, 3);
        return j;
    }

    public static class TwistMap
    {
        /// <summary>
        /// 从 ABCD 提取复数 α。
        /// </summary>
        /// 


        public static Complex AlphaFromABCD(Complex A, Complex B,
                                             Complex C, Complex D)
        {
            Complex disc = B * B - 4.0 * A * C;
            Complex sqrtDisc = Complex.Sqrt(disc);
            Complex ratio = (B + sqrtDisc) / (B - sqrtDisc);
            Complex tau = Complex.Log(ratio) / (2.0 * Math.PI * Complex.ImaginaryOne);   // tau = log(ratio)/(2*pi*i)

            // 约化到基本域
            tau = ReduceToFundamentalDomain(tau);

            // m = λ(τ) = (θ₂/θ₃)^4
            Complex m = MFromTau(tau);

            // α = 1/√m
            return 1.0 / Complex.Sqrt(m);
        }

        /// <summary>
        /// 对单个点施加扭曲 w = z^α（主分支）。
        /// </summary>
        public static Complex Twist(Complex z, Complex alpha)
        {
            if (z == Complex.Zero) return Complex.Zero;
            return Complex.Exp(alpha * Complex.Log(z));
        }

        /// <summary>
        /// 批量变换整个点集。
        /// </summary>
        public static Complex[] TransformAll(Complex[] z, Complex alpha)
        {
            Complex[] w = new Complex[z.Length];
            for (int i = 0; i < z.Length; i++)
                w[i] = Twist(z[i], alpha);
            return w;
        }

        /// <summary>
        /// 追踪一个点绕原点的"螺旋"——显示非叶状结构。
        /// 返回 (相位圈数, 幅度比)。
        /// </summary>
        public static (double phaseTurns, double ampRatio) TraceSpiral(
            Complex z, Complex alpha, int steps = 720)
        {
            Complex w0 = Twist(z, alpha);
            double totalPhase = 0;
            Complex prevW = w0;

            for (int k = 1; k <= steps; k++)
            {
                double t = 2 * Math.PI * k / steps;
                Complex curZ = z * Complex.FromPolarCoordinates(1, t);
                Complex curW = Twist(curZ, alpha);

                totalPhase += (curW / prevW).Phase;
                prevW = curW;
            }

            double ampRatio = prevW.Magnitude / w0.Magnitude;
            return (totalPhase / (2 * Math.PI), ampRatio);
        }

        private static Complex ReduceToFundamentalDomain(Complex tau)
        {
            while (true)
            {
                if (tau.Imaginary < 0) tau = -Complex.One / tau;
                if (tau.Magnitude < 1) { tau = -Complex.One / tau; continue; }
                if (tau.Real > 0.5) tau -= Complex.One;
                else if (tau.Real < -0.5) tau += Complex.One;
                else break;
            }
            return tau;
        }

        private static Complex MFromTau(Complex tau)
        {
            Complex q = Complex.Exp(Complex.ImaginaryOne * Math.PI * tau);   // theta 的 q = exp(i*pi*tau)
            Complex t2 = Theta2(q);
            Complex t3 = Theta3(q);
            return Complex.Pow(t2 / t3, 4);
        }

        private static Complex Theta2(Complex q)
        {
            Complex sum = Complex.Zero;
            for (int n = 0; n < 60; n++)
                sum += Complex.Pow(q, n * (n + 1));
            return 2 * Complex.Pow(q, 0.25) * sum;
        }

        private static Complex Theta3(Complex q)
        {
            Complex sum = Complex.One;
            for (int n = 1; n < 60; n++)
                sum += 2 * Complex.Pow(q, n * n);
            return sum;
        }
    }
    public static Complex Theta2(Complex q)
    {
        Complex sum = Complex.Zero;
        for (int n = 0; n < 60; n++)
            sum += Complex.Pow(q, n * (n + 1));
        return 2 * Complex.Pow(q, 0.25) * sum;
    }

    public static Complex Theta3(Complex q)
    {
        Complex sum = Complex.One;
        for (int n = 1; n < 60; n++)
            sum += 2 * Complex.Pow(q, n * n);
        return sum;
    }

    // 从 τ 反解模数平方 m = k²
    public static Complex MFromTau(Complex tau)
    {
        Complex q = Complex.Exp(Complex.ImaginaryOne * Math.PI * tau);   // theta 的 q = exp(i*pi*tau)
        Complex t2 = Theta2(q);
        Complex t3 = Theta3(q);
        return Complex.Pow(t2 / t3, 4);
    }

    // 从 τ 得 α = 1/k
    public static double AlphaFromTau(Complex tau)
    {
        if (tau.Imaginary < 0) tau = -Complex.One / tau;
        Complex m = MFromTau(tau);
        Complex k = Complex.Sqrt(m);
        return (1.0 / k).Real;
    }
    public static Complex[,] ComputeOmega(Complex A, Complex B, Complex C, Complex D)
{
    // 计算判别式
    Complex disc = B * B - 4.0 * A * C;
    if (disc == Complex.Zero) throw new DivideByZeroException("判别式为零");

    // 计算模参数 τ
    Complex sqrtDisc = Complex.Sqrt(disc);
    Complex ratio = (B + sqrtDisc) / (B - sqrtDisc);
    Complex tau = Complex.Log(ratio) / (2.0 * Math.PI * Complex.ImaginaryOne);   // tau = log(ratio)/(2*pi*i)

    // 构造 Ω = [[tau, i], [i, tau]]（可自由选择形式，这里取对称形式）
    Complex[,] omega = new Complex[2, 2];
    omega[0, 0] = tau;
    omega[0, 1] = new Complex(0, 1);
    omega[1, 0] = new Complex(0, 1);
    omega[1, 1] = tau;

    
    return omega;
}

    public static double[] ReduceToFundamentalDomain(double[] vector, double[,] lattice)
    {
        int rows = lattice.GetLength(0);
        int cols = lattice.GetLength(1);
        int n = vector.Length;     // vector 是 double[], 用 Length

        // 1. 手动构造矩阵（避免 Matrix.Create 弃用）
        var mat = Matrix<double>.Build.Dense(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                mat[i, j] = lattice[i, j];

        // 2. 手动构造向量
        var vec = Vector<double>.Build.Dense(n);
        for (int i = 0; i < n; i++)
            vec[i] = vector[i];

        // 3. 直接求解 mat * t = vec，比求逆再乘更稳
        var t = mat.Solve(vec);

        // 4. 取小数部分，归约到 [0, 1)
        double[] result = new double[n];
        for (int i = 0; i < n; i++)
        {
            double x = t[i];
            x = x - Math.Floor(x);
            if (x >= 1.0) x = 0.0;
            if (x < 0.0) x += 1.0;
            result[i] = x;
        }

        return result;
    }
    public static double[,] BuildLatticeFromOmega(Complex[,] omega)
    {
        double[,] lattice = new double[4, 4];
        // 前两列为标准基
        lattice[0, 0] = 1; lattice[1, 0] = 0; lattice[2, 0] = 0; lattice[3, 0] = 0;
        lattice[0, 1] = 0; lattice[1, 1] = 1; lattice[2, 1] = 0; lattice[3, 1] = 0;

        // 第三、四列来自 Ω 的列向量的实虚部
        // Ω = [[a, b], [c, d]]
        Complex a = omega[0, 0];
        Complex b = omega[0, 1];
        Complex c = omega[1, 0];
        Complex d = omega[1, 1];

        lattice[0, 2] = a.Real; lattice[1, 2] = c.Real; lattice[2, 2] = a.Imaginary; lattice[3, 2] = c.Imaginary;
        lattice[0, 3] = b.Real; lattice[1, 3] = d.Real; lattice[2, 3] = b.Imaginary; lattice[3, 3] = d.Imaginary;

        return lattice;
    }

    public static (Complex A, Complex B, Complex C, Complex D)
     FitPolynomial(Complex[] f, Complex[] F)
    {
        int N = f.Length;

        // 1. 构造矩阵和向量
        var Xmat = Matrix<Complex>.Build.Dense(N, 4);
        var Yvec = Vector<Complex>.Build.Dense(N);

        for (int i = 0; i < N; i++)
        {
            Complex zBar = Complex.Conjugate(f[i]);
            Xmat[i, 0] = f[i];
            Xmat[i, 1] = zBar;
            Xmat[i, 2] = f[i] * f[i];
            Xmat[i, 3] = zBar * zBar;
            Yvec[i] = F[i];
        }

        // 2. SVD 分解
        var svd = Xmat.Svd();

        // 3. 用 SVD 求最小二乘解 beta = X⁺ · Y
        var beta = svd.Solve(Yvec);

        return (beta[0], beta[1], beta[2], beta[3]);
    }

    // ---------- 便利函数：判别式 ----------
    public static Complex Discriminant(Complex A, Complex B, Complex C, Complex D)
    {
        Complex num = B * B - 4.0 * A * C;
        Complex den = D * D - 4.0 * B * C;
        return den.Magnitude > 1e-12 ? num / den : new Complex(double.NaN, double.NaN);
    }
    public Dictionary<Vector3, Quaternion[]> p = new Dictionary<Vector3, Quaternion[]>();
    public Dictionary<Vector3,Quaternion[]> xl4(Vector3[] points)
        {
        if (points == null || points.Length == 0) Debug.Log(1);
        if (!uvss.Contains(v3)) uvss.Add(v3);
        for (int i = 0; i < uvss.Count;i++)
        {
            Quaternion[] quaternions = new Quaternion[points.Length];
            for(int x = 0;x< points.Length;x++)
            {
                Quaternion q = Quaternion.FromToRotation(points[x], uvss[i]);
                quaternions[x] = q;
            }
           
            if (!p.ContainsKey(uvss[i]))
            {
                p.Add(uvss[i],quaternions);
            }
        }
        return p;
       

    }

    public static (float[] theta1, float theta2, float[] theta3) ExtractAngles(Vector2[] uv, Vector2[] V2)
    {
        int N = uv.Length;
        float[] theta1 = new float[N];
        float[] theta3 = new float[N];

        // 计算 uv 角度
        for (int i = 0; i < N; i++)
        {
            theta1[i] = Mathf.Atan2(uv[i].y, uv[i].x);
            if (theta1[i] < 0) theta1[i] += 2 * Mathf.PI;
        }

        // V2 平均角度（圆形平均）
        float sumSin = 0f, sumCos = 0f;
        foreach (var p in V2)
        {
            float phi = Mathf.Atan2(p.y, p.x);
            sumCos += Mathf.Cos(phi);
            sumSin += Mathf.Sin(phi);
        }
        float theta2 = Mathf.Atan2(sumSin, sumCos);
        if (theta2 < 0) theta2 += 2 * Mathf.PI;

        // 计算 V2 平均半径
        float meanR_V2 = 0f;
        foreach (var p in V2) meanR_V2 += p.magnitude;
        meanR_V2 /= V2.Length;

        // 第三个角度：基于径向比
        for (int i = 0; i < N; i++)
        {
            float r_uv = uv[i].magnitude;
            float ratio = Mathf.Clamp(r_uv / (meanR_V2 + 1e-6f), 0.1f, 10f);
            theta3[i] = Mathf.PI / 2f * (ratio - 1f) / (ratio + 1f);
            theta3[i] = Mathf.Clamp(theta3[i], -Mathf.PI / 2f, Mathf.PI / 2f);
        }

        return (theta1, theta2, theta3);
    }

   
    public static Vector4 AnglesToS3(float theta1, float theta2, float theta3)
    {
        float psi = theta3;   // 径向关系
        float theta = theta2; // V2 平均角度
        float phi = theta1;   // uv 角度

        return new Vector4(
            Mathf.Cos(psi) * Mathf.Cos(theta) * Mathf.Cos(phi),
            Mathf.Cos(psi) * Mathf.Cos(theta) * Mathf.Sin(phi),
            Mathf.Cos(psi) * Mathf.Sin(theta),
            Mathf.Sin(psi)
        );
    }

  
    public static Vector4[] MapUVToS3(Vector2[] uv, Vector2[] V2)
    {
        var (theta1, theta2, theta3) = ExtractAngles(uv, V2);
        int N = uv.Length;
        Vector4[] X = new Vector4[N];
        for (int i = 0; i < N; i++)
            X[i] = AnglesToS3(theta1[i], theta2, theta3[i]);
        return X;
    }
}
