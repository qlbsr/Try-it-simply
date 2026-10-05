using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
//链路1：反向改（F1-F2）和 椭球概率（双曲概率）
public class fx
{
    public struct FitDispersionCache
    {
        public float A;
        public Vector3 Bvec;
        public bool ok;

        // 前向缓存
        public List<Vector3> xs;
        public double[] sumW_list;
        public double[] f_list;

        // SVD 缓存（替代 M = (XᵀX)⁻¹Xᵀ）
        public double[,] U;      // n×4
        public double[] S;       // 4，奇异值
        public double[,] V;      // 4×4
        public double[] c;       // 4，[A, Bx, By, Bz]
    }
    public static FitDispersionCache FitDispersionWithCache(
        Dictionary<Vector3, float[]> Q,
        float[] freqBins)
    {
        var R = new FitDispersionCache { ok = false };
        if (Q == null || freqBins == null) return R;

        int N = freqBins.Length;
        var xs = new List<Vector3>();
        var fs = new List<float>();
        var sumW_list = new List<double>();
        var f_list = new List<double>();

        foreach (var kv in Q)
        {
            var arr = kv.Value;
            if (arr == null) continue;

            double sumW = 0, sumF = 0;
            int m = Math.Min(N, arr.Length);
            for (int i = 0; i < m; i++)
            {
                sumW += arr[i];
                sumF += arr[i] * freqBins[i];
            }
            if (sumW > 1e-8)
            {
                xs.Add(kv.Key);
                fs.Add((float)(sumF / sumW));
                sumW_list.Add(sumW);
                f_list.Add(sumF / sumW);
            }
        }

        int n = xs.Count;
        if (n < 4) return R;

        // X (n×4)
        var X = new double[n, 4];
        for (int i = 0; i < n; i++)
        {
            X[i, 0] = 1.0;
            X[i, 1] = xs[i].x;
            X[i, 2] = xs[i].y;
            X[i, 3] = xs[i].z;
        }

        // ★ SVD：X = U Σ Vᵀ
        var (U, S, V) = SVD4(X, n);

        // 解 c = X⁺ f = V Σ⁺ Uᵀ f
        var c = SolveBySVD(U, S, V, fs.ToArray(), n);

        R.A = (float)c[0];
        R.Bvec = new Vector3((float)c[1], (float)c[2], (float)c[3]);
        R.c = c;
        R.U = U; R.S = S; R.V = V;
        R.sumW_list = sumW_list.ToArray();
        R.f_list = f_list.ToArray();
        R.xs = xs;
        R.ok = true;
        return R;
    }
    public static (double[,], double[], double[,]) SVD4(double[,] X, int n)
    {
        var M = Matrix<double>.Build.DenseOfArray(X);
        var svd = M.Svd(computeVectors: true);

        var U = svd.U;    // n×4（thin SVD）
        var S = svd.S;    // 4
        var V = svd.VT.Transpose();   // 4×4

        var Ua = U.ToArray();
        var Sa = S.ToArray();
        var Va = V.ToArray();
        return (Ua, Sa, Va);
    }

    /// <summary>c = V Σ⁺ Uᵀ f</summary>
    public static double[] SolveBySVD(double[,] U, double[] S, double[,] V,
                               float[] f, int n)
    {
        // 1. y = Uᵀ f  (4)
        var y = new double[4];
        for (int r = 0; r < 4; r++)
        {
            double s = 0;
            for (int i = 0; i < n; i++) s += U[i, r] * f[i];
            y[r] = s;
        }
        // 2. z = Σ⁺ y
        var z = new double[4];
        for (int r = 0; r < 4; r++)
            z[r] = (S[r] > 1e-12) ? y[r] / S[r] : 0;
        // 3. c = V z
        var c = new double[4];
        for (int r = 0; r < 4; r++)
        {
            double s = 0;
            for (int k = 0; k < 4; k++) s += V[r, k] * z[k];
            c[r] = s;
        }
        return c;
    }
    public static void FitDispersionBackward(
        FitDispersionCache cache,
        Vector3 dL_dBvec,
        float[] freqBins,          // ★ 补上
        List<double[]> dL_darr)
    {
        int n = cache.f_list.Length;
        int N = freqBins.Length;

        // 第一段：Bvec → c
        double[] dL_dc = { 0, dL_dBvec.x, dL_dBvec.y, dL_dBvec.z };

        // 第二段：c → f，用 SVD
        //   ∂L/∂f = U Σ⁺ Vᵀ ∂L/∂c
        //   先算 p = Vᵀ dL_dc  (4)
        var p = new double[4];
        for (int r = 0; r < 4; r++)
        {
            double s = 0;
            for (int k = 0; k < 4; k++) s += cache.V[k, r] * dL_dc[k];
            p[r] = s;
        }
        //   q = Σ⁺ p
        var q = new double[4];
        for (int r = 0; r < 4; r++)
            q[r] = (cache.S[r] > 1e-12) ? p[r] / cache.S[r] : 0;
        //   ∂L/∂f = U q  (n)
        var dL_df = new double[n];
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            for (int r = 0; r < 4; r++) s += cache.U[i, r] * q[r];
            dL_df[i] = s;
        }

        // 第三段：f → arr
        for (int i = 0; i < n; i++)
        {
            double df_i = dL_df[i];
            double sumW = cache.sumW_list[i];
            double f_i = cache.f_list[i];
            if (Math.Abs(sumW) < 1e-12) continue;

            dL_darr[i] = new double[N];
            for (int k = 0; k < N; k++)
                dL_darr[i][k] = df_i * (freqBins[k] - f_i) / sumW;
        }
    }
    public static void FitDispersionBackwardToDirs(
        FitDispersionCache cache,
        Vector3 dL_dBvec,
        double[] dL_dx, double[] dL_dy, double[] dL_dz)
    {
        int n = cache.f_list.Length;
        if (dL_dx == null) dL_dx = new double[n];
        if (dL_dy == null) dL_dy = new double[n];
        if (dL_dz == null) dL_dz = new double[n];

        double[] dL_dc = { 0, dL_dBvec.x, dL_dBvec.y, dL_dBvec.z };

        // u = (XᵀX)⁻¹ dL_dc = V Σ⁻² Vᵀ dL_dc
        var p = new double[4];
        for (int r = 0; r < 4; r++)
        {
            double s = 0;
            for (int k = 0; k < 4; k++) s += cache.V[k, r] * dL_dc[k];
            p[r] = s;
        }
        var q = new double[4];
        for (int r = 0; r < 4; r++)
            q[r] = (cache.S[r] > 1e-12) ? p[r] / (cache.S[r] * cache.S[r]) : 0;
        var u = new double[4];
        for (int r = 0; r < 4; r++)
        {
            double s = 0;
            for (int k = 0; k < 4; k++) s += cache.V[r, k] * q[k];
            u[r] = s;
        }

        // 残差 r_i = f_i - X_i·c
        for (int i = 0; i < n; i++)
        {
            double xc = cache.c[0]
                      + cache.c[1] * cache.xs[i].x
                      + cache.c[2] * cache.xs[i].y
                      + cache.c[3] * cache.xs[i].z;
            double ri = cache.f_list[i] - xc;

            double Xi_dot_u = u[0]
                            + u[1] * cache.xs[i].x
                            + u[2] * cache.xs[i].y
                            + u[3] * cache.xs[i].z;

            dL_dx[i] = ri * u[1] - cache.c[1] * Xi_dot_u;
            dL_dy[i] = ri * u[2] - cache.c[2] * Xi_dot_u;
            dL_dz[i] = ri * u[3] - cache.c[3] * Xi_dot_u;
        }
    }
    //链2 
    public struct FitFocusCache
    {
        public Matrix<double> A;      // m×3
        public Matrix<double> V;      // 3×3
        public double[] S;            // 3
        public Vector3 p0;
        public bool ok;
    }

    public static FitFocusCache BuildFitFocusCache(List<Vector3> points)
    {
        var C = new FitFocusCache { ok = false };
        int n = points.Count;
        C.p0 = points[0];

        var A = Matrix<double>.Build.Dense(n - 1, 3);
        for (int i = 1; i < n; i++)
        {
            Vector3 diff = points[i] - C.p0;
            A[i - 1, 0] = 2.0 * diff.x;
            A[i - 1, 1] = 2.0 * diff.y;
            A[i - 1, 2] = 2.0 * diff.z;
        }

        var svd = A.Svd(computeVectors: true);
        C.A = A;
        C.V = svd.VT.Transpose();   // V: 3×3
        C.S = svd.S.ToArray();      // 奇异值
        C.ok = true;
        return C;
    }

    /// <summary>u = (AᵀA)⁻¹ · g = VΣ⁻²Vᵀ · g</summary>
    public static double[] SolveAtAinv(FitFocusCache C, double[] g)
    {
        // vg = Vᵀ g
        var vg = new double[3];
        for (int r = 0; r < 3; r++)
        {
            double s = 0;
            for (int c = 0; c < 3; c++) s += C.V[c, r] * g[c];
            vg[r] = s;
        }
        // coef = vg / S²
        var coef = new double[3];
        for (int r = 0; r < 3; r++)
            coef[r] = (C.S[r] > 1e-12) ? vg[r] / (C.S[r] * C.S[r]) : 0;
        // u = V · coef
        var u = new double[3];
        for (int c = 0; c < 3; c++)
        {
            double s = 0;
            for (int r = 0; r < 3; r++) s += C.V[c, r] * coef[r];
            u[c] = s;
        }
        return u;
    }
    // 前向
    public static Vector3 FitFocusCore(List<Vector3> points, List<float> dist, FitFocusCache C)
    {
        int n = points.Count;
        int m = n - 1;
        double d0 = dist[0];
        var b = new double[m];
        for (int i = 1; i < n; i++)
            b[i - 1] = points[i].sqrMagnitude - C.p0.sqrMagnitude
                       - ((double)dist[i] * dist[i] - d0 * d0);

        // Atb = Aᵀ b
        var Atb = new double[3];
        for (int r = 0; r < 3; r++)
        {
            double s = 0;
            for (int i = 0; i < m; i++) s += C.A[i, r] * b[i];
            Atb[r] = s;
        }
        var sol = SolveAtAinv(C, Atb);
        return new Vector3((float)sol[0], (float)sol[1], (float)sol[2]);
    }

    // 反向
    public static double[] FitFocusBackward(
        FitFocusCache C, List<Vector3> points, List<float> dist,
        Vector3 dL_dF)
    {
        int n = points.Count;
        int m = n - 1;

        double[] g = { dL_dF.x, dL_dF.y, dL_dF.z };
        var u = SolveAtAinv(C, g);

        var dL_db = new double[m];
        for (int j = 0; j < m; j++)
        {
            double s = 0;
            for (int c = 0; c < 3; c++) s += C.A[j, c] * u[c];
            dL_db[j] = s;
        }
        // ... 后面的 dist → b 段不变
        var dL_ddist = new double[n];
        double d0 = dist[0];
        double sum_db = 0;
        for (int j = 0; j < m; j++) sum_db += dL_db[j];
        dL_ddist[0] = sum_db * (2.0 * d0);
        for (int k = 1; k < n; k++)
            dL_ddist[k] = dL_db[k - 1] * (-2.0 * dist[k]);
        return dL_ddist;
    }
    //链3 ABCDE
    public struct Fit5Cache
    {
        public bool ok;
        public int N;
        public Complex[] z;      // 输入 z_i
        public Complex[] Y;      // 目标
        public Complex[] beta;   // 系数 [A,B,C,D,E]
        public Matrix<Complex> U;   // N×5
        public Matrix<Complex> V;   // 5×5
        public Complex[] S;         // 5 个奇异值
    }

    public static Fit5Cache FitPolynomial5WithCache(Complex[] z, Complex[] F)
    {
        var C = new Fit5Cache { ok = false };
        int N = z.Length;
        if (N < 5 || F.Length != N) return C;

        var X = Matrix<Complex>.Build.Dense(N, 5);
        var Y = MathNet.Numerics.LinearAlgebra.Vector<Complex>.Build.Dense(N);
        for (int i = 0; i < N; i++)
        {
            Complex zi = z[i], zb = Complex.Conjugate(zi);
            X[i, 0] = zi;
            X[i, 1] = zb;
            X[i, 2] = zi * zi;
            X[i, 3] = zb * zb;
            X[i, 4] = zi.Magnitude * zi.Magnitude;
            Y[i] = F[i];
        }

        var svd = X.Svd(computeVectors: true);
        var beta = svd.Solve(Y);

        C.N = N;
        C.z = (Complex[])z.Clone();
        C.Y = (Complex[])F.Clone();
        C.beta = beta.ToArray();
        C.U = svd.U;          // N×5
        C.V = svd.VT.Transpose();   // VT 是 5×5，转置得 V，但复 SVD 是 Vᴴ，所以要用 VT 本身
                                    // ★ 注意：MathNet 复 SVD 里 svd.VT 就是 Vᴴ，不用转置
        C.V = svd.VT;
        C.S = svd.S.ToArray();
        C.ok = true;
        return C;
    }
    public static void FitPolynomial5Backward(
        Fit5Cache C,
        Complex[] K,           // ∂L/∂β*，5 维
        out Complex[] dL_dY,   // ∂L/∂Y*，N 维
        out Complex[] dL_dz,   // ∂L/∂z*，N 维
        out Complex[] dL_dzb)  // ∂L/∂z̄*
    {
        int N = C.N;

        // ---- 1. P = U Σ⁺ Vᴴ K ----
        var P = new Complex[N];
        var yv = new Complex[5];
        for (int j = 0; j < 5; j++)
        {
            Complex s = Complex.Zero;
            for (int k = 0; k < 5; k++)
                s += Complex.Conjugate(C.V[k, j]) * K[k];
            yv[j] = s;
        }
        var sv = new Complex[5];
        for (int j = 0; j < 5; j++)
            sv[j] = (C.S[j].Magnitude > 1e-12) ? yv[j] / C.S[j] : Complex.Zero;
        for (int i = 0; i < N; i++)
        {
            Complex s = Complex.Zero;
            for (int j = 0; j < 5; j++)
                s += C.U[i, j] * sv[j];
            P[i] = s;
        }
        dL_dY = P;

        // ---- 2. w = V Σ⁻² Vᴴ K ----
        var w = new Complex[5];
        var wv = new Complex[5];
        for (int j = 0; j < 5; j++)
            wv[j] = (C.S[j].Magnitude > 1e-12)
                ? yv[j] / (C.S[j] * C.S[j]) : Complex.Zero;
        for (int j = 0; j < 5; j++)
        {
            Complex s = Complex.Zero;
            for (int k = 0; k < 5; k++)
                s += C.V[k, j] * wv[k];   // V·wv
            w[j] = s;
        }

        // ---- 3. r = Y - X β ----
        var r = new Complex[N];
        for (int i = 0; i < N; i++)
        {
            Complex zi = C.z[i], zb = Complex.Conjugate(zi);
            Complex Xb = zi * C.beta[0] + zb * C.beta[1]
                       + zi * zi * C.beta[2] + zb * zb * C.beta[3]
                       + (zi.Magnitude * zi.Magnitude) * C.beta[4];
            r[i] = C.Y[i] - Xb;
        }

        // ---- 4. G = ∂L/∂X* = -P βᴴ + r wᴴ ----
        var G = new Complex[N, 5];
        for (int i = 0; i < N; i++)
            for (int j = 0; j < 5; j++)
                G[i, j] = -P[i] * Complex.Conjugate(C.beta[j])
                        + r[i] * Complex.Conjugate(w[j]);

        // ---- 5. X → z ----
        dL_dz = new Complex[N];
        dL_dzb = new Complex[N];
        for (int i = 0; i < N; i++)
        {
            Complex zi = C.z[i];
            Complex zb = Complex.Conjugate(zi);
            Complex g0 = G[i, 0], g1 = G[i, 1], g2 = G[i, 2], g3 = G[i, 3], g4 = G[i, 4];

            Complex dz = Complex.Conjugate(g0)
                       + g1
                       + 2 * zi * Complex.Conjugate(g2)
                       + 2 * zi * g3
                       + zb * (Complex.Conjugate(g4) + g4);

            dL_dz[i] = dz;
            dL_dzb[i] = Complex.Conjugate(dz);
        }
    }
    //链4：四元数梯度，色散梯度，刚度梯度
    public class KDTree2D
    {
        private struct Node
        {
            public int PointIndex;     // 对应 uv[] 的索引
            public int Left, Right;    // 子节点在 _nodes 里的下标，-1 表示空
            public int Axis;           // 0 = x, 1 = y
        }

        private readonly Vector2[] _points;
        private readonly List<Node> _nodes;
        private int _root;

        public KDTree2D(Vector2[] points)
        {
            _points = points;
            _nodes = new List<Node>(points.Length);
            var idx = new int[points.Length];
            for (int i = 0; i < points.Length; i++) idx[i] = i;
            _root = Build(idx, 0, points.Length, 0);
        }

        private int Build(int[] idx, int lo, int hi, int depth)
        {
            if (lo >= hi) return -1;
            int axis = depth & 1;
            int mid = (lo + hi) / 2;

            // nth_element：按 axis 分
            NthElement(idx, lo, hi, mid, axis);

            int nodeIdx = _nodes.Count;
            _nodes.Add(new Node
            {
                PointIndex = idx[mid],
                Axis = axis,
                Left = -1,
                Right = -1
            });

            int left = Build(idx, lo, mid, depth + 1);
            int right = Build(idx, mid + 1, hi, depth + 1);

            var n = _nodes[nodeIdx];
            n.Left = left;
            n.Right = right;
            _nodes[nodeIdx] = n;
            return nodeIdx;
        }

        // 简化的 nth_element：把第 k 个放到正确位置，左边 ≤，右边 ≥
        private void NthElement(int[] idx, int lo, int hi, int k, int axis)
        {
            while (hi - lo > 1)
            {
                int mid = (lo + hi) / 2;
                if (Coord(idx[mid], axis) < Coord(idx[lo], axis)) Swap(idx, mid, lo);
                if (Coord(idx[hi - 1], axis) < Coord(idx[lo], axis)) Swap(idx, hi - 1, lo);
                if (Coord(idx[hi - 1], axis) < Coord(idx[mid], axis)) Swap(idx, hi - 1, mid);

                double pivot = Coord(idx[mid], axis);
                int i = lo, j = hi - 1;
                while (true)
                {
                    while (Coord(idx[i], axis) < pivot) i++;
                    while (Coord(idx[j], axis) > pivot) j--;
                    if (i >= j) break;
                    Swap(idx, i, j);
                    i++; j--;
                }
                if (k <= j) hi = j + 1;
                else if (k >= i) lo = i;
                else break;
            }
        }

        private double Coord(int pointIdx, int axis)
            => axis == 0 ? _points[pointIdx].x : _points[pointIdx].y;

        private static void Swap(int[] a, int i, int j)
        {
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }

        /// <summary>查询 K 个最近邻（不含自身），返回索引。</summary>
        public int[] KNearest(Vector2 query, int K, int excludeIndex = -1)
        {
            var heap = new MaxHeap(K);
            KNearestRecursive(_root, query, K, excludeIndex, heap);
            return heap.GetIndices();
        }

        private void KNearestRecursive(int node, Vector2 q, int K,
                                        int exclude, MaxHeap heap)
        {
            if (node < 0) return;
            var n = _nodes[node];

            if (n.PointIndex != exclude)
            {
                float dx = q.x - _points[n.PointIndex].x;
                float dy = q.y - _points[n.PointIndex].y;
                float d2 = dx * dx + dy * dy;
                heap.Push(n.PointIndex, d2);
            }

            int axis = n.Axis;
            float diff = axis == 0 ? q.x - _points[n.PointIndex].x
                                   : q.y - _points[n.PointIndex].y;

            int near = diff < 0 ? n.Left : n.Right;
            int far = diff < 0 ? n.Right : n.Left;

            KNearestRecursive(near, q, K, exclude, heap);

            // 如果 far 分支可能更近，继续搜
            if (heap.Count < K || diff * diff < heap.MaxDist2)
                KNearestRecursive(far, q, K, exclude, heap);
        }

        // 定长最大堆
        private class MaxHeap
        {
            private readonly int _cap;
            private readonly List<(int idx, float d2)> _data;

            public MaxHeap(int cap)
            {
                _cap = cap;
                _data = new List<(int, float)>(cap);
            }

            public int Count => _data.Count;
            public float MaxDist2 => _data.Count > 0 ? _data[0].d2 : float.MaxValue;

            public void Push(int idx, float d2)
            {
                if (_data.Count < _cap)
                {
                    _data.Add((idx, d2));
                    int i = _data.Count - 1;
                    while (i > 0)
                    {
                        int p = (i - 1) / 2;
                        if (_data[p].d2 < _data[i].d2) { SwapData(p, i); i = p; }
                        else break;
                    }
                }
                else if (d2 < _data[0].d2)
                {
                    _data[0] = (idx, d2);
                    int i = 0;
                    while (true)
                    {
                        int l = 2 * i + 1, r = 2 * i + 2, largest = i;
                        if (l < _data.Count && _data[l].d2 > _data[largest].d2) largest = l;
                        if (r < _data.Count && _data[r].d2 > _data[largest].d2) largest = r;
                        if (largest == i) break;
                        SwapData(i, largest); i = largest;
                    }
                }
            }

            public int[] GetIndices()
            {
                var arr = new int[_data.Count];
                for (int i = 0; i < _data.Count; i++) arr[i] = _data[i].idx;
                return arr;
            }

            private void SwapData(int i, int j)
            {
                var t = _data[i]; _data[i] = _data[j]; _data[j] = t;
            }
        }
    }
    public class LocalGradientSolver
    {
        private readonly int N;
        private readonly int[][] _neighbors;
        private readonly double[][,] _Apinv;
        private readonly double[][] _du;
        private readonly double[][] _dv;
        private readonly KDTree2D _kdTree;    // ★ 新增

        public LocalGradientSolver(Vector2[] uv, int K)
        {
            N = uv.Length;
            int Kuse = Math.Min(K, N - 1);
            _neighbors = new int[N][];
            _Apinv = new double[N][,];
            _du = new double[N][];
            _dv = new double[N][];

            // ★ 构造 KD-tree
            _kdTree = new KDTree2D(uv);

            for (int i = 0; i < N; i++)
            {
                // ★ 用 KD-tree 查 K 近邻（排除自身）
                _neighbors[i] = _kdTree.KNearest(uv[i], Kuse, excludeIndex: i);
                int M = _neighbors[i].Length;
                _du[i] = new double[M];
                _dv[i] = new double[M];

                double suu = 0, suv = 0, svv = 0;
                for (int k = 0; k < M; k++)
                {
                    int idx = _neighbors[i][k];
                    double du = uv[idx].x - uv[i].x;
                    double dv = uv[idx].y - uv[i].y;
                    _du[i][k] = du; _dv[i][k] = dv;
                    suu += du * du; suv += du * dv; svv += dv * dv;
                }
                double det = suu * svv - suv * suv;
                if (Math.Abs(det) < 1e-20) { _Apinv[i] = new double[2, M]; continue; }

                var Apinv = new double[2, M];
                for (int k = 0; k < M; k++)
                {
                    Apinv[0, k] = (svv * _du[i][k] - suv * _dv[i][k]) / det;
                    Apinv[1, k] = (suu * _dv[i][k] - suv * _du[i][k]) / det;
                }
                _Apinv[i] = Apinv;
            }
        }

        public Complex[] Compute(float[] values)
        {
            var grad = new Complex[N];
            for (int i = 0; i < N; i++)
            {
                var nb = _neighbors[i];
                var Apinv = _Apinv[i];
                int M = nb.Length;
                if (M < 3) continue;

                double gu = 0, gv = 0;
                for (int k = 0; k < M; k++)
                {
                    double f = values[nb[k]];
                    gu += Apinv[0, k] * f;
                    gv += Apinv[1, k] * f;
                }
                grad[i] = new Complex(gu, gv);
            }
            return grad;
        }
    }
    public static class LocalLensVolumeExtractor
    {

        public static void ComputeAllFeatures(
       List<Vector3> pointsA, List<Vector3> pointsB,
       out float[] I_arr, out float[] V_arr)
        {
            int N = Mathf.Min(pointsA.Count, pointsB.Count);
            I_arr = new float[N];

            V_arr = new float[N];

            if (N < 3) return;

            // 1. 雅可比场 J 和间距 d
            Vector3[] J = new Vector3[N];
            float[] d = new float[N];
            for (int i = 0; i < N; i++)
            {
                J[i] = pointsB[i] - pointsA[i];
                d[i] = J[i].magnitude;
            }

            // 2. 局部弧长步长 (两条路径的平均)
            float[] ds = new float[N];
            for (int i = 1; i < N; i++)
            {
                float dA = Vector3.Distance(pointsA[i], pointsA[i - 1]);
                float dB = Vector3.Distance(pointsB[i], pointsB[i - 1]);
                ds[i] = (dA + dB) * 0.5f;
            }
            if (N > 1) ds[0] = ds[1];

            // 3. 逐点计算 ∇_v J → R → I, C, V
            float eps = 1e-6f;
            for (int i = 0; i < N; i++)
            {
                // 3.1 协变导数 ∇_v J (中心差分)
                Vector3 gradJ;
                if (i == 0)
                {
                    float step = Mathf.Max(ds[1], eps);
                    gradJ = (J[1] - J[0]) / step;
                }
                else if (i == N - 1)
                {
                    float step = Mathf.Max(ds[N - 1], eps);
                    gradJ = (J[N - 1] - J[N - 2]) / step;
                }
                else
                {
                    float step = (ds[i] + ds[i + 1]) * 0.5f;
                    step = Mathf.Max(step, eps);
                    gradJ = (J[i + 1] - J[i - 1]) / (2.0f * step);
                }

                float normGrad = gradJ.magnitude + eps;
                float di = d[i];

                // 3.2 局部曲率半径 R = ||J|| / ||∇_v J||
                float R = di / normGrad;
                if (R < eps) R = eps;

                // 3.3 惯性刚度 I = R, 曲率聚焦 C = 1/R
                I_arr[i] = R;


                // 3.4 有效半径平方 R_eff^2 = R²
                

                // 3.5 不完全贝塔函数参数 x = 1 - d²/(4 R²)
                float x = 1.0f - (di * di) / (4.0f * R*R);
                x = Mathf.Clamp01(x);

                // 3.6 透镜体积 ∝ R^4 · I_x(5/2, 1/2)
                float Ix = BetaIncomplete((double)x, 2.5, 0.5);
                V_arr[i] = R*R*R*R*Ix;
            }
        }

        // ==================== 不完全贝塔函数 (数值近似) ====================
        // 此处提供两个版本：MathNet 版本 (推荐) 与连分数自实现 (备用)

        /// <summary> 使用 MathNet.Numerics 计算 (需导入 MathNet.Numerics.dll) </summary>
        private static float BetaIncomplete(double x, double a, double b)
        {
#if MATHNET_AVAILABLE
        return (float)MathNet.Numerics.SpecialFunctions.BetaIncomplete(x, a, b);
#else
            // 备用：连分数近似
            return (float)BetaIncompleteContinuedFraction(x, a, b);
#endif
        }

        /// <summary> 连分数近似不完全贝塔函数 (未包含完整 beta 函数归一化，仅供内部估算) </summary>
        public static double BetaIncompleteContinuedFraction(double x, double a, double b)
        {
            if (x <= 0.0) return 0.0;
            if (x >= 1.0) return 1.0;

            double q = 1.0;
            double d = 1.0 / (1.0 - (a + b) * x / (a + 1.0));
            double c = 1.0 + (a + b) * x / (a + 1.0);

            for (int m = 1; m < 100; m++)
            {
                double apm = a + m;
                double ap2m = a + 2.0 * m;
                double d1 = m * (b - m) * x / ((ap2m - 1.0) * ap2m);
                double d2 = -(a + m) * (a + b + m) * x / ((ap2m + 1.0) * ap2m);
                d = 1.0 / (1.0 + d1 * d);
                c = 1.0 + d2 / c;
                q *= c * d;
            }

            // 返回未归一化的近似值 (实际使用时还需乘以 x^a (1-x)^b / (a B(a,b))，
            // 但由于我们只需要相对体积，且后续 RBF 会自适应缩放，此近似已满足需求)
            double betainc = Math.Exp(a * Math.Log(x) + b * Math.Log(1.0 - x) - Math.Log(a) - BetaLn(a, b)) / a;
            return betainc * q;
        }

        private static double BetaLn(double a, double b)
        {
            // Gamma 函数对数，可使用 Math.Log 的 Gamma 函数近似
            return Math.Log(Gamma(a) * Gamma(b) / Gamma(a + b));
        }

        private static double Gamma(double x)
        {
            // 简易 Gamma 函数 (Lanczos 近似)
            double[] p = { 676.5203681218851, -1259.1392167224028, 771.32342877765313,
                       -176.61502916214059, 12.507343278686905, -0.13857109526572012,
                       9.9843695780195716e-6, 1.5056327351493116e-7 };
            if (x < 0.5)
                return Math.PI / (Math.Sin(Math.PI * x) * Gamma(1.0 - x));
            x -= 1.0;
            double a = 0.99999999999980993;
            for (int i = 0; i < p.Length; i++) a += p[i] / (x + i + 1.0);
            double t = x + p.Length - 0.5;
            return Math.Sqrt(2.0 * Math.PI) * Math.Pow(t, x + 0.5) * Math.Exp(-t) * a;
        }
    }
    

}













    
































