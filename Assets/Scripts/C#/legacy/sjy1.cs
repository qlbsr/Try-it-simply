using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
using Vector4 = UnityEngine.Vector4;
using MathNet.Numerics.LinearAlgebra;


public class jdx {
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
}
public class SphericalRBF
{
    private Vector<double> weights;  // 权重 w
    private double c0;                       // 常数项（偏置）
    private Vector4[] centers;               // 中心点（训练点 X）
    private double sigma;                    // 角度带宽（弧度）
    private double lambda;                   // 正则化参数


    public SphericalRBF(Vector4[] X, double[] delta, double sigma, double lambda)
    {
        centers = X;
        this.sigma = sigma;
        this.lambda = lambda;
        var (w, c0_) = Solve(X, delta, sigma, lambda);
        weights = w;
        c0 = c0_;
    }

    // 测地线距离核函数（角度距离高斯核）
    private static double Kernel(Vector4 x, Vector4 y, double sigma)
    {
        float dot = Vector4.Dot(x, y);
        dot = Math.Clamp(dot, -1f, 1f);
        double angle = Math.Acos(dot);
        return Math.Exp(-angle * angle / (2.0 * sigma * sigma));
    }

    // 求解带常数项的线性系统 (K + λI) w + c0 = delta
    private static (Vector<double> w, double c0) Solve(
        Vector4[] X, double[] delta, double sigma, double lambda)
    {
        int N = X.Length;
        
        var K = Matrix<double>.Build.Dense(N,N);
       
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                K[i, j] = Kernel(X[i], X[j], sigma);

        int M = N + 1;

        var A = Matrix<double>.Build.Dense(M, M);
        var b = Vector<double>.Build.Dense(M);
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
                A[i, j] = K[i, j];
            A[i, i] += lambda;
        }
        for (int i = 0; i < N; i++)
            A[i, N] = 1.0;
        for (int j = 0; j < N; j++)
            A[N, j] = 1.0;
        for (int i = 0; i < N; i++)
            b[i] = delta[i];

        var sol = A.Solve(b);
        var w = sol.SubVector(0, N);   // MathNet: 参数是 (起点, 个数); 原来 GetSlice(0, N-1) 也是 N 个
        double c0 = sol[N];
        return (w, c0);
    }

    // GCV 评分（用于自动选择参数）
    private static double ComputeGCV(Vector4[] X, double[] delta,
                                  double sigma, double lambda)
    {
        int N = X.Length;
        var (w, c0) = Solve(X, delta, sigma, lambda);

        double[] pred = new double[N];
        for (int i = 0; i < N; i++)
        {
            double sum = c0;
            for (int j = 0; j < N; j++)
                sum += w[j] * Kernel(X[i], X[j], sigma);
            pred[i] = sum;
        }

        double mse = 0.0;
        for (int i = 0; i < N; i++)
        {
            double diff = pred[i] - delta[i];
            mse += diff * diff;
        }
        mse /= N;

        // 1. 构建核矩阵 K
        var K = Matrix<double>.Build.Dense(N, N);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                K[i, j] = Kernel(X[i], X[j], sigma);

        // 2. 构建 A = K + lambda * I（手动加单位矩阵）
        var A = Matrix<double>.Build.Dense(N, N);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                A[i, j] = K[i, j] + (i == j ? lambda : 0.0);

        // 3. 求 A 的逆（或直接求解）
        //    Numerics.NET 用 GetInverse()，若不存在则用 LU 分解
        var invA = A.Inverse();

        // 4. 计算 trace(invA * K)
        //    因为 A = K + lambda*I，所以 invA*K = I - lambda*invA
        //    trace(invA*K) = N - lambda * trace(invA)
        double traceInvA = 0.0;
        for (int i = 0; i < N; i++)
            traceInvA += invA[i, i];

        double traceS = N - lambda * traceInvA;

        double denom = (1.0 - traceS / N);
        denom *= denom;
        if (denom < 1e-12) return double.MaxValue;
        return mse / denom;
    }

    // 构造函数：自动搜索最优 sigma 和 lambda
    public SphericalRBF(Vector4[] X, double[] delta,
                        double sigmaMin = 0.01, double sigmaMax = 2.0, int numSigma = 20,
                        double lambdaMin = 1e-6, double lambdaMax = 1.0, int numLambda = 10)
    {
        this.centers = X; // 存储训练点
        double bestGCV = double.MaxValue;
        double bestSigma = 0.3;
        double bestLambda = 1e-6;

        for (int isig = 0; isig <= numSigma; isig++)
        {
            double s = sigmaMin + (sigmaMax - sigmaMin) * isig / numSigma;
            for (int ilam = 0; ilam <= numLambda; ilam++)
            {
                double lam = lambdaMin * Math.Pow(lambdaMax / lambdaMin, ilam / (double)numLambda);
                double gcv = ComputeGCV(X, delta, s, lam);
                if (gcv < bestGCV)
                {
                    bestGCV = gcv;
                    bestSigma = s;
                    bestLambda = lam;
                }
            }
        }

        sigma = bestSigma;
        lambda = bestLambda;
        var (w, c0_) = Solve(X, delta, sigma, lambda);
        weights = w;
        c0 = c0_;
    }

    // 预测任意点的位移
    public double Predict(Vector4 x)
    {
        double sum = c0;
        for (int i = 0; i < centers.Length; i++)
            sum += weights[i] * Kernel(x, centers[i], sigma);
        return sum;
    }

    public double Sigma => sigma;
    public double Lambda => lambda;
    public double[] GetWeights() => weights.ToArray();
    public Vector<double> Weights => weights;
}





































public class PCAScikitLearn
{
    public Matrix<double> Components { get; private set; }
    public Vector<double> ExplainedVariance { get; private set; }
    public Vector<double> ExplainedVarianceRatio { get; private set; }
    public Vector<double> Mean { get; private set; }
    public Vector<double> SingularValues { get; private set; }

    public void Fit(Matrix<double> X, int nComponents)
    {
        int n = X.RowCount;
        int dim = X.ColumnCount;

        // ========== 1. 列均值 ==========
        Mean = ComputeColumnMeans(X);

        // ========== 2. 中心化 ==========
        var X_centered = Matrix<double>.Build.Dense(n, dim);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++)
                X_centered[i, j] = X[i, j] - Mean[j];

        // ========== 3. SVD ==========
        var svd = X_centered.Svd();

        var S = svd.S;                       // 奇异值向量
        var V = svd.VT;                      // MathNet 给的是 V 的转置, 形状 dim × dim

        // ========== 4. 取前 nComponents 个主成分 ==========
        // Components 的每一行是一个主成分方向; VT 的第 i 行就是第 i 个主成分
        Components = Matrix<double>.Build.Dense(nComponents, dim);
        for (int i = 0; i < nComponents; i++)
            for (int j = 0; j < dim; j++)
                Components[i, j] = V[i, j];   // VT[i,j] = V_orig[j,i]

        // ========== 5. 奇异值 ==========
        SingularValues = Vector<double>.Build.Dense(nComponents);
        for (int i = 0; i < nComponents; i++)
            SingularValues[i] = S[i];

        // ========== 6. 解释方差 ==========
        ExplainedVariance = Vector<double>.Build.Dense(nComponents);
        for (int i = 0; i < nComponents; i++)
            ExplainedVariance[i] = (S[i] * S[i]) / (n - 1);

        // ========== 7. 方差比 ==========
        double totalVar = ComputeSum(ExplainedVariance);
        ExplainedVarianceRatio = Vector<double>.Build.Dense(nComponents);
        for (int i = 0; i < nComponents; i++)
            ExplainedVarianceRatio[i] = ExplainedVariance[i] / totalVar;
    }

    public Matrix<double> Transform(Matrix<double> X)
    {
        int n = X.RowCount;
        int dim = X.ColumnCount;

        // 中心化
        var X_centered = Matrix<double>.Build.Dense(n, dim);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++)
                X_centered[i, j] = X[i, j] - Mean[j];

        // X_centered * Components^T
        var result = Matrix<double>.Build.Dense(n, Components.RowCount);
        for (int i = 0; i < n; i++)
            for (int k = 0; k < Components.RowCount; k++)
            {
                double sum = 0.0;
                for (int j = 0; j < dim; j++)
                    sum += X_centered[i, j] * Components[k, j];
                result[i, k] = sum;
            }
        return result;
    }

    // ========== 手动实现列均值 ==========
    private Vector<double> ComputeColumnMeans(Matrix<double> matrix)
    {
        int rows = matrix.RowCount;
        int cols = matrix.ColumnCount;
        var means = Vector<double>.Build.Dense(cols);

        for (int j = 0; j < cols; j++)
        {
            double sum = 0;
            for (int i = 0; i < rows; i++)
                sum += matrix[i, j];
            means[j] = sum / rows;
        }
        return means;
    }

    // ========== 手动实现 Sum ==========
    private double ComputeSum(Vector<double> vector)
    {
        double sum = 0;
        for (int i = 0; i < vector.Count; i++)   // MathNet 的 Vector<T> 用 Count
            sum += vector[i];
        return sum;
    }
}
public class GeometricRationalDetector
{
    private float[][] _projectionRows;
    private int _hiddenDim;
    private float _epsilon;

    public GeometricRationalDetector(int hiddenDim, int seed = 42, float epsilon = 1e-6f)
    {
        _hiddenDim = hiddenDim;
        _epsilon = epsilon;
        _projectionRows = GenerateOrthogonalProjection(hiddenDim, seed);
    }

    public bool Detect(float[] h_before, float[] h_after)
    {
        if (h_before.Length != _hiddenDim || h_after.Length != _hiddenDim)
            throw new ArgumentException("向量维度必须与初始化一致");

        Vector4 v = Project(h_before);
        Vector4 vp = Project(h_after);

        // 楔积分量（六个独立分量）
        float c12 = v.x * vp.y - (v.y * vp.x);
        if (MathF.Abs(c12) > _epsilon) return false;

        float c13 = v.x * vp.z - v.z* vp.x;
        if (MathF.Abs(c13) > _epsilon) return false;

        float c14 = v.x * vp.w - v.w * vp.x;
        if (MathF.Abs(c14) > _epsilon) return false;

        float c23 = v.y * vp.z- v.z* vp.y;
        if (MathF.Abs(c23) > _epsilon) return false;

        float c24 = v.y * vp.w - v.w * vp.y;
        if (MathF.Abs(c24) > _epsilon) return false;

        float c34 = v.z * vp.w - v.w * vp.z;
        if (MathF.Abs(c34) > _epsilon) return false;

        return true; // 所有分量为零 → 线性相关 → 有理
    }

    private Vector4 Project(float[] h)
    {
        float x = 0, y = 0, z = 0, w = 0;
        for (int i = 0; i < _hiddenDim; i++)
        {
            float val = h[i];
            x += _projectionRows[0][i] * val;
            y += _projectionRows[1][i] * val;
            z += _projectionRows[2][i] * val;
            w += _projectionRows[3][i] * val;
        }
        return new Vector4(x, y, z, w);
    }
    private float[][] GenerateOrthogonalProjection(int dim, int seed)
    {
        var rand = new System.Random(seed);
        float[][] rows = new float[4][];
        for (int r = 0; r < 4; r++)
        {
            rows[r] = new float[dim];
            for (int c = 0; c < dim; c++)
            {
                double u1 = rand.NextDouble();
                double u2 = rand.NextDouble();
                double gaussian = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                rows[r][c] = (float)gaussian;
            }
        }

        // Gram-Schmidt 正交化
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < i; j++)
            {
                float dot = 0;
                for (int k = 0; k < dim; k++) dot += rows[i][k] * rows[j][k];
                for (int k = 0; k < dim; k++) rows[i][k] -= dot * rows[j][k];
            }
            float norm = 0;
            for (int k = 0; k < dim; k++) norm += rows[i][k] * rows[i][k];
            norm = MathF.Sqrt(norm);
            for (int k = 0; k < dim; k++) rows[i][k] /= norm;
        }
        return rows;
    }

}
public static class JsonVectorParser
{
    public static void SavePoints(List<Vector3> points, string filename)
    {
        // 转换为嵌套浮点列表
        List<List<float>> data = new List<List<float>>();
        foreach (Vector3 p in points)
        {
            data.Add(new List<float> { p.x, p.y, p.z });
        }

        string json = JsonConvert.SerializeObject(data, Formatting.Indented);
        string path = Path.Combine(Application.persistentDataPath, filename + ".json");
        File.WriteAllText(path, json);
        Debug.Log($"点集已保存至 {path}");
    }
    public static object ParseVector(JObject obj)
    {
        var keys = new HashSet<string>(obj.Properties().Select(p => p.Name));

        // 注意：优先匹配高维度（6维 → 5维 → 4维 → 3维 → 2维）
        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z") &&
            keys.Contains("w") && keys.Contains("h") && keys.Contains("i"))
        {
            return new Vector6(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"],
                (float)obj["w"],
                (float)obj["h"],
                (float)obj["i"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z") &&
            keys.Contains("w") && keys.Contains("h"))
        {
            return new Vector5(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"],
                (float)obj["w"],
                (float)obj["h"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z") && keys.Contains("w"))
        {
            return new Vector4(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"],
                (float)obj["w"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z"))
        {
            return new Vector3(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y"))
        {
            return new Vector2(
                (float)obj["x"],
                (float)obj["y"]
            );
        }

        Debug.LogWarning($"无法匹配类型，字段: {string.Join(", ", keys)}");
        return null;
    }
    public static VectorList jsonpy(string filename)
    {
#if DSH_VERIFY_HARNESS
        // 独立校验用：直接从磁盘读（不参与 Unity 编译，见 Assets/Scripts/C#/_tmp_verify）
        string jsonText = File.ReadAllText(filename);
#else
        UnityEngine.TextAsset jsonText = Resources.Load<UnityEngine.TextAsset>(filename);
#endif
        JArray jArray = JArray.Parse(jsonText.text);
        VectorList relist = new VectorList();
        foreach (var item in jArray)  // item 是 JToken 类型
        {
            if (item is JArray arr)  // 当前数据是三维坐标数组
            {
                float x = (float)arr[0];
                float y = (float)arr[1];
                float z = (float)arr[2];
                relist.Vector3List.Add(new Vector3(x, y, z));
            }
            else // 如果是对象，按原逻辑
            {
                JObject obj = (JObject)item; 
               object result = ParseVector(obj);

                if (result is Vector2 v2)
                {
                    relist.Vector2List.Add(v2);
                }
                else if (result is Vector3 v3)
                {
                    relist.Vector3List.Add(v3);
                }
                else if (result is Vector4 v4)
                {
                    relist.Vector4List.Add(v4);
                }
                else if (result is Vector5 v5)
                {
                    relist.Vector5List.Add(v5);
                }
                else if (result is Vector6 v6)
                {
                    relist.Vector6List.Add(v6);
                }
                else
                {
                    Debug.LogWarning("无法识别的类型");
                }
            }
        }
        return relist;
    }
}
public class VectorList
{
    public List<Vector2> Vector2List { get; private set; } = new List<Vector2>();
    public List<Vector3> Vector3List { get; private set; } = new List<Vector3>();
    public List<Vector4> Vector4List { get; private set; } = new List<Vector4>();
    public List<Vector5> Vector5List { get; private set; } = new List<Vector5>();
    public List<Vector6> Vector6List { get; private set; } = new List<Vector6>();
}
public struct Vector5
{
    public float x, y, z, w, h;

    public Vector5(float x, float y, float z, float w, float h)
    {
        this.x = x; this.y = y; this.z = z; this.w = w; this.h = h;
    }

    public override string ToString() => $"({x}, {y}, {z}, {w}, {h})";
}

// Vector6 结构体
[System.Serializable]
public struct Vector6
{
    public float x, y, z, w, h, i;

    public Vector6(float x, float y, float z, float w, float h, float i)
    {
        this.x = x; this.y = y; this.z = z; this.w = w; this.h = h; this.i = i;
    }

    public override string ToString() => $"({x}, {y}, {z}, {w}, {h}, {i})";
}
