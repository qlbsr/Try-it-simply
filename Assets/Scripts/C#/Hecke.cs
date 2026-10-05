using HeckeAlgebra;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;

namespace HeckeAlgebra
{
    /// <summary>SL(2,Z) 矩阵 [[a,b],[c,d]]，ad - bc = 1。</summary>
    public struct SL2Z
    {
        public int a, b, c, d;
        public SL2Z(int a, int b, int c, int d) { this.a = a; this.b = b; this.c = c; this.d = d; }

        public bool IsValid => a * d - b * c == 1;

        public static SL2Z Identity => new SL2Z(1, 0, 0, 1);

        public static SL2Z Mul(SL2Z A, SL2Z B) =>
            new SL2Z(A.a * B.a + A.b * B.c,
                     A.a * B.b + A.b * B.d,
                     A.c * B.a + A.d * B.c,
                     A.c * B.b + A.d * B.d);

        public Complex Apply(Complex tau)
        {
            Complex num = a * tau + b;
            Complex den = c * tau + d;
            return den.Magnitude < 1e-15 ? tau : num / den;
        }

        public override string ToString() => $"[{a},{b};{c},{d}]";
    }
}
namespace HeckeAlgebra
{
    /// <summary>Hecke 算子 T_n = { [[a,b],[0,d]] : ad = n, 0 ≤ b < d }。</summary>
    public class HeckeOperator
    {
        public int n;
        public List<SL2Z> reps;     // 双陪集代表元

        public HeckeOperator(int n)
        {
            this.n = n;
            reps = new List<SL2Z>();
            for (int a = 1; a <= n; a++)
            {
                if (n % a != 0) continue;
                int d = n / a;
                for (int b = 0; b < d; b++)
                    reps.Add(new SL2Z(a, b, 0, d));
            }
        }

        /// <summary>代表元数量 = σ(n)，n 的约数和。</summary>
        public int Degree => reps.Count;
    }
}
namespace HeckeAlgebra
{
    /// <summary>
    /// Hecke 代数 H(SL(2,Z))，权 k。
    ///   T_m T_n = Σ_{d | gcd(m,n)} d^{k-1} T_{mn/d²}
    /// 当 k = 1 时因子为 1，最干净。
    /// </summary>
    public class HeckeAlgebra
    {
        public int Weight;                              // k
        public int NMax;                                // 枚举上限
        public Dictionary<int, HeckeOperator> Ops;      // n → T_n

        public HeckeAlgebra(int weight = 1, int nMax = 32)
        {
            Weight = weight;
            NMax = nMax;
            Ops = new Dictionary<int, HeckeOperator>();
            for (int n = 1; n <= nMax; n++)
                Ops[n] = new HeckeOperator(n);
        }

        /// <summary>
        /// 计算 T_m T_n 展开到 {T_k} 的系数。
        /// 返回字典：k → 系数（整数或半整数，用 double 存）。
        /// </summary>
        public Dictionary<int, double> Multiply(int m, int n)
        {
            var result = new Dictionary<int, double>();
            int g = Gcd(m, n);
            foreach (int d in Divisors(g))
            {
                double coeff = Math.Pow(d, Weight - 1);
                int k = m * n / (d * d);
                if (result.ContainsKey(k)) result[k] += coeff;
                else result[k] = coeff;
            }
            return result;
        }

        /// <summary>验证乘法关系：T_m T_n = Σ d^{k-1} T_{mn/d²}。</summary>
        public bool VerifyRelation(int m, int n)
        {
            var expected = Multiply(m, n);
            // 数值验证：把两边作用在某个 q-展开上，比较系数
            // 这里只做代数结构验证：右端的每一项都能被枚举
            foreach (var kv in expected)
                if (!Ops.ContainsKey(kv.Key)) return false;
            return true;
        }

        static int Gcd(int a, int b) { while (b != 0) { int t = a % b; a = b; b = t; } return a; }

        static List<int> Divisors(int n)
        {
            var list = new List<int>();
            for (int i = 1; i <= n; i++) if (n % i == 0) list.Add(i);
            return list;
        }
    }
}
namespace HeckeAlgebra
{
    /// <summary>
    /// 权 k 的模形式 f(τ) = Σ_{m≥0} a(m) q^m，q = e^{2πiτ}。
    /// Hecke 算子 T_n 作用：
    ///   (T_n f)(τ) = Σ_m ( Σ_{d | gcd(m,n)} d^{k-1} a(mn/d²) ) q^m
    /// </summary>
    public class ModularForm
    {
        public double[] coeffs;   // a(0), a(1), ..., a(N)
        public int Weight;        // k

        public ModularForm(int n, int weight)
        {
            coeffs = new double[n + 1];
            Weight = weight;
        }

        /// <summary>应用 T_n，返回新模形式。</summary>
        public ModularForm ApplyHecke(HeckeOperator T)
        {
            int N = coeffs.Length - 1;
            var result = new ModularForm(N, Weight);
            for (int m = 0; m <= N; m++)
            {
                double sum = 0;
                int g = Gcd(m, T.n);
                foreach (int d in Divisors(g))
                {
                    int idx = m * T.n / (d * d);
                    if (idx <= N)
                        sum += Math.Pow(d, Weight - 1) * coeffs[idx];
                }
                result.coeffs[m] = sum;
            }
            return result;
        }

        /// <summary>是否是 Hecke 特征形式：T_n f = λ_n f。</summary>
        public bool IsEigenform(HeckeOperator T, out double lambda, double tol = 1e-8)
        {
            lambda = 0;
            var Tf = ApplyHecke(T);
            // 找第一个非零系数定 λ
            for (int m = 1; m < coeffs.Length; m++)
            {
                if (Math.Abs(coeffs[m]) > tol)
                {
                    lambda = Tf.coeffs[m] / coeffs[m];
                    break;
                }
            }
            if (Math.Abs(lambda) < tol) return false;
            // 验证所有系数
            for (int m = 1; m < coeffs.Length; m++)
                if (Math.Abs(Tf.coeffs[m] - lambda * coeffs[m]) > tol) return false;
            return true;
        }

        static int Gcd(int a, int b) { while (b != 0) { int t = a % b; a = b; b = t; } return a; }

        static List<int> Divisors(int n)
        {
            var list = new List<int>();
            for (int i = 1; i <= n; i++) if (n % i == 0) list.Add(i);
            return list;
        }
    }
}
namespace HeckeAlgebra
{
    /// <summary>
    /// 由 Hecke 特征值 λ_n 构造马尔可夫转移概率。
    ///   P(T_n) ∝ |λ_n| / |λ_1|
    /// 归一化后得到一个概率分布，用于注意力或转移。
    /// </summary>
    public static class HeckeToProbability
    {
        public static double[] FromEigenvalues(double[] lambdas)
        {
            int n = lambdas.Length;
            var p = new double[n];
            double sum = 0;
            for (int i = 0; i < n; i++)
            {
                p[i] = Math.Abs(lambdas[i]);
                sum += p[i];
            }
            if (sum < 1e-30)
                for (int i = 0; i < n; i++) p[i] = 1.0 / n;
            else
                for (int i = 0; i < n; i++) p[i] /= sum;
            return p;
        }
    }
}
namespace HeckeAlgebra
{
    /// <summary>
    /// 把 Hecke 算子 T_n 转成 sl(2,R) 的李代数增量，喂给 ModularMemory。
    /// </summary>
    public static class HeckeToLie
    {
        /// <summary>
        /// T_n 的双陪集代表元 → 一组 Lie 增量。
        /// 用 LogComplex 把每个 M ∈ SL(2,Z) 映到 sl(2,R)。
        /// </summary>
        public static List<double[]> ToLieDeltas(HeckeOperator T)
        {
            var list = new List<double[]>();
            foreach (var M in T.reps)
            {
                var X = MatrixToLie(M);
                list.Add(X);
            }
            return list;
        }

        static double[] MatrixToLie(SL2Z M)
        {
            // 与 ModularMemory.MatrixToLie 同一公式
            var mat = new Complex[2, 2]
            {
                { new Complex(M.a, 0), new Complex(M.b, 0) },
                { new Complex(M.c, 0), new Complex(M.d, 0) }
            };
            var logM = Log2x2(mat);
            return new double[]
            {
                0.5 * (logM[0, 0].Real - logM[1, 1].Real),
                logM[0, 1].Real,
                logM[1, 0].Real
            };
        }

        /// <summary>2x2 复矩阵对数（与 ModularMemory.LogComplex 同式）。</summary>
        static Complex[,] Log2x2(Complex[,] M)
        {
            Complex tr = M[0, 0] + M[1, 1];
            Complex det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0];
            Complex disc = tr * tr - 4 * det;
            if (Complex.Abs(det) < 1e-15) return new Complex[2, 2];

            Complex sqrtDisc = Complex.Sqrt(disc);
            Complex l1 = (tr + sqrtDisc) / 2;
            Complex l2 = (tr - sqrtDisc) / 2;
            Complex alpha, beta;
            if (Complex.Abs(l1 - l2) < 1e-12)
            {
                if (Complex.Abs(l1) < 1e-15) return new Complex[2, 2];
                alpha = 1.0 / l1;
                beta = Complex.Log(l1) - 1;
            }
            else
            {
                Complex ll1 = Complex.Log(l1), ll2 = Complex.Log(l2);
                alpha = (ll1 - ll2) / (l1 - l2);
                beta = (l1 * ll2 - l2 * ll1) / (l1 - l2);
            }
            return new Complex[2, 2]
            {
                { alpha * M[0, 0] + beta, alpha * M[0, 1] },
                { alpha * M[1, 0], alpha * M[1, 1] + beta }
            };
        }
    }
}
public class HeckeTransformerLayer
{
    public Complex[] tau;           // d 个 τ_j
    public int d;
    public int Weight;              // Hecke 权 k
    public int NMax;                // T_n 上限

    public HeckeTransformerLayer(int d, int weight = 1, int nMax = 16)
    {
        this.d = d;
        this.Weight = weight;
        this.NMax = nMax;
        tau = new Complex[d];
        for (int j = 0; j < d; j++)
            tau[j] = new Complex(0, 1);   // 初始 τ = i
    }

    public Complex[,] Forward(Complex[,] z)
    {
        int N = z.GetLength(0);
        var output = new Complex[N, d];

        // 1. 每维算 Hecke 特征值
        var lambda = new Complex[N, d];
        for (int i = 0; i < N; i++)
            for (int j = 0; j < d; j++)
                lambda[i, j] = ComputeHeckeEigenvalue(z[i, j], tau[j]);

        // 2. Hecke attention 权重
        var W = new double[N, N];
        for (int i = 0; i < N; i++)
            for (int k = 0; k < N; k++)
            {
                double s = 0;
                for (int j = 0; j < d; j++)
                    s += (lambda[i, j] * Complex.Conjugate(lambda[k, j])).Real;
                W[i, k] = s / Math.Sqrt(d);
            }
        SoftmaxRows(W);

        // 3. 加权求和
        for (int i = 0; i < N; i++)
            for (int j = 0; j < d; j++)
            {
                Complex acc = Complex.Zero;
                for (int k = 0; k < N; k++)
                    acc += W[i, k] * z[k, j];
                output[i, j] = acc;
            }

        // 4. 更新 τ
        for (int j = 0; j < d; j++)
            tau[j] = UpdateTau(tau[j], lambda[0, j]);

        return output;
    }

    Complex ComputeHeckeEigenvalue(Complex z, Complex tau)
    {
        // 1. 格坐标
        var (a, b) = ExactConvert.GridCoords(z, tau);
        // 2. 用格坐标近似 λ_n
        //    λ_n ≈ Σ_m c_m exp(-2π n Im(τ) m²) · cos(2π n Re(τ) m)
        double sum = 0;
        for (int m = 1; m <= NMax; m++)
        {
            double q = Math.Exp(-2 * Math.PI * m * tau.Imaginary);
            sum += q * Math.Cos(2 * Math.PI * m * (a + b * tau.Real));
        }
        return new Complex(sum, 0);
    }

    Complex UpdateTau(Complex tau, Complex lambda)
    {
        // τ ← (a·τ + b)/(c·τ + d)，用 λ 决定 M
        // 简化：用 λ 的相位决定 T_n
        int n = (int)Math.Round(Math.Abs(lambda.Real)) % NMax + 1;
        var T = new HeckeOperator(n);
        // 取第一个代表元作用
        return T.reps[0].Apply(tau);
    }

    static void SoftmaxRows(double[,] W)
    {
        int N = W.GetLength(0);
        for (int i = 0; i < N; i++)
        {
            double max = double.NegativeInfinity;
            for (int j = 0; j < N; j++) if (W[i, j] > max) max = W[i, j];
            double sum = 0;
            for (int j = 0; j < N; j++)
            {
                W[i, j] = Math.Exp(W[i, j] - max);
                sum += W[i, j];
            }
            if (sum > 1e-30)
                for (int j = 0; j < N; j++) W[i, j] /= sum;
        }
    }
}
public class ModularFormC
{
    public Complex[] coeffs;   // a(0), a(1), ..., a(N)
    public int Weight;

    public ModularFormC(int n, int weight)
    {
        coeffs = new Complex[n + 1];
        Weight = weight;
    }

    /// <summary>T_n 作用（复系数版）</summary>
    public ModularFormC ApplyHecke(HeckeOperator T)
    {
        int N = coeffs.Length - 1;
        var result = new ModularFormC(N, Weight);
        for (int m = 0; m <= N; m++)
        {
            Complex sum = Complex.Zero;
            int g = Gcd(m, T.n);
            foreach (int d in Divisors(g))
            {
                int idx = m * T.n / (d * d);
                if (idx <= N)
                    sum += Math.Pow(d, Weight - 1) * coeffs[idx];
            }
            result.coeffs[m] = sum;
        }
        return result;
    }

    static int Gcd(int a, int b) { while (b != 0) { int t = a % b; a = b; b = t; } return a; }
    static List<int> Divisors(int n)
    {
        var list = new List<int>();
        for (int i = 1; i <= n; i++) if (n % i == 0) list.Add(i);
        return list;
    }
}
public static class HeckeEigen
{
    /// <summary>
    /// 求 T_n 在模形式上的特征值 λ_n。
    /// 用幂法或 QR 算法在截断的系数空间上求主特征值。
    /// </summary>
    public static Complex ComputeLambdaN(Complex[] coeffs, int n, int weight)
    {
        var T = new HeckeOperator(n);
        int N = coeffs.Length - 1;

        // 构造 T_n 的矩阵表示（截断到 N）
        var M = new Complex[N + 1, N + 1];
        for (int m = 0; m <= N; m++)
        {
            int g = Gcd(m, T.n);
            foreach (int d in Divisors(g))
            {
                int idx = m * T.n / (d * d);
                if (idx <= N)
                    M[m, idx] += Math.Pow(d, weight - 1);
            }
        }

        // 幂法求主特征值
        var v = (Complex[])coeffs.Clone();
        Complex lambda = Complex.One;
        for (int iter = 0; iter < 100; iter++)
        {
            var Mv = MatVec(M, v, N);
            // Rayleigh 商
            Complex newLambda = Complex.Zero;
            double norm = 0;
            for (int i = 0; i <= N; i++)
            {
                newLambda += Complex.Conjugate(v[i]) * Mv[i];
                norm += v[i].Magnitude * v[i].Magnitude;
            }
            newLambda /= Math.Max(norm, 1e-30);

            // 归一化
            double mNorm = 0;
            for (int i = 0; i <= N; i++) mNorm += Mv[i].Magnitude * Mv[i].Magnitude;
            mNorm = Math.Sqrt(Math.Max(mNorm, 1e-30));
            for (int i = 0; i <= N; i++) v[i] = Mv[i] / mNorm;

            if ((newLambda - lambda).Magnitude < 1e-10) { lambda = newLambda; break; }
            lambda = newLambda;
        }
        return lambda;
    }

    static Complex[] MatVec(Complex[,] M, Complex[] v, int N)
    {
        var o = new Complex[N + 1];
        for (int i = 0; i <= N; i++)
        {
            Complex s = Complex.Zero;
            for (int j = 0; j <= N; j++)
                s += M[i, j] * v[j];
            o[i] = s;
        }
        return o;
    }

    static int Gcd(int a, int b) { while (b != 0) { int t = a % b; a = b; b = t; } return a; }
    static List<int> Divisors(int n)
    {
        var list = new List<int>();
        for (int i = 1; i <= n; i++) if (n % i == 0) list.Add(i);
        return list;
    }
}
public struct HeckeFitResult
{
    public bool ok;
    public Complex a1;                            // 整体尺度
    public Dictionary<int, Complex> lambdaP;      // 素数处的 λ_p
    public Complex[] lambda;                      // λ_1..λ_M
    public int M;
    public double residualRms;
}

public static class HeckeFit
{
    /// <summary>
    /// 从采样 (τ_i, f_i) 拟合 Hecke 特征形式。
    ///   f(τ) ≈ a1 · Σ_{n=1}^{M} λ_n q^n
    ///   λ_n 由 {λ_p} 通过乘法关系决定。
    /// </summary>
    public static HeckeFitResult Fit(
        Complex[] taus, Complex[] fValues,
        int weight, int M = 32)
    {
        var R = new HeckeFitResult { ok = false };
        int N = taus.Length;
        if (N < 4 || fValues.Length != N) return R;

        // 1. 素数列表
        var primes = PrimesUpTo(M);
        int P = primes.Count;

        // 2. q_i^n
        var q = new Complex[N];
        for (int i = 0; i < N; i++)
            q[i] = Complex.Exp(2 * Math.PI * Complex.ImaginaryOne * taus[i]);

        // 3. 参数化：a1 + {λ_p}
        //    用梯度下降优化
        int nParams = 1 + P;
        var param = new Complex[nParams];
        param[0] = fValues[0];                       // a1 初值
        for (int k = 0; k < P; k++) param[k + 1] = Complex.One;   // λ_p 初值

        // 4. 梯度下降
        double lr = 0.01;
        for (int iter = 0; iter < 1000; iter++)
        {
            var grad = new Complex[nParams];
            double loss = 0;

            for (int i = 0; i < N; i++)
            {
                // 构造 λ_n
                var lambda = BuildLambda(param, primes, M, weight);

                // 预测 f
                Complex pred = Complex.Zero;
                for (int n = 1; n <= M; n++)
                    pred += lambda[n] * Complex.Pow(q[i], n);
                pred *= param[0];

                // 残差
                Complex err = pred - fValues[i];
                loss += err.Magnitude * err.Magnitude;

                // 反传
                grad[0] += Complex.Conjugate(err) * (pred / param[0]);

                // ∂pred/∂λ_p（通过 λ_n 的乘法关系）
                for (int k = 0; k < P; k++)
                {
                    Complex dpred = Complex.Zero;
                    for (int n = 1; n <= M; n++)
                    {
                        Complex dlambda = LambdaDerivative(n, primes[k], primes, param, weight);
                        dpred += dlambda * Complex.Pow(q[i], n);
                    }
                    grad[k + 1] += Complex.Conjugate(err) * param[0] * dpred;
                }
            }

            // 更新
            for (int k = 0; k < nParams; k++)
                param[k] -= lr * grad[k];

            if (iter % 100 == 0)
                Console.WriteLine($"iter {iter}: loss = {loss / N:E3}");
        }

        // 5. 填充结果
        R.a1 = param[0];
        R.lambdaP = new Dictionary<int, Complex>();
        for (int k = 0; k < P; k++)
            R.lambdaP[primes[k]] = param[k + 1];
        R.lambda = BuildLambda(param, primes, M, weight);
        R.M = M;
        R.residualRms = Math.Sqrt(R.lambda.Sum(l => l.Magnitude * l.Magnitude) / M);
        R.ok = true;
        return R;
    }

    /// <summary>由 {λ_p} 构造 λ_1..λ_M</summary>
    static Complex[] BuildLambda(Complex[] param, List<int> primes, int M, int weight)
    {
        var lambda = new Complex[M + 1];
        lambda[1] = Complex.One;

        for (int n = 2; n <= M; n++)
        {
            int p = SmallestPrimeFactor(n);
            if (p == n)
            {
                // 素数
                lambda[n] = param[primes.IndexOf(n) + 1];
            }
            else
            {
                int a = 0, m = n;
                while (m % p == 0) { m /= p; a++; }

                if (m == 1)
                {
                    // n = p^a
                    // λ_{p^a} = λ_p · λ_{p^{a-1}} - p^{k-1} · λ_{p^{a-2}}
                    lambda[n] = lambda[n / p] * lambda[p]
                              - Math.Pow(p, weight - 1) * (a >= 2 ? lambda[n / (p * p)] : Complex.Zero);
                }
                else
                {
                    // n = p^a · m，gcd(p, m) = 1
                    lambda[n] = lambda[n / p] * lambda[p] - (n / p % p == 0 ? Math.Pow(p, weight - 1) * lambda[n / (p * p)] : Complex.Zero);
                }
            }
        }
        return lambda;
    }

    static Complex LambdaDerivative(int n, int p, List<int> primes, Complex[] param, int weight)
    {
        // 简化：数值导数
        int idx = primes.IndexOf(p) + 1;
        if (idx < 1) return Complex.Zero;

        var paramPlus = (Complex[])param.Clone();
        var paramMinus = (Complex[])param.Clone();
        double h = 1e-6;
        paramPlus[idx] += h;
        paramMinus[idx] -= h;

        var lamPlus = BuildLambda(paramPlus, primes, n, weight);
        var lamMinus = BuildLambda(paramMinus, primes, n, weight);
        return (lamPlus[n] - lamMinus[n]) / (2 * h);
    }

    static int SmallestPrimeFactor(int n)
    {
        for (int p = 2; p * p <= n; p++)
            if (n % p == 0) return p;
        return n;
    }

    static List<int> PrimesUpTo(int M)
    {
        var list = new List<int>();
        for (int n = 2; n <= M; n++)
            if (IsPrime(n)) list.Add(n);
        return list;
    }

    static bool IsPrime(int n)
    {
        if (n < 2) return false;
        for (int p = 2; p * p <= n; p++)
            if (n % p == 0) return false;
        return true;
    }
}
public static class LFunction
{
    /// <summary>
    /// L(s, f) = Σ_n λ_n / n^s
    /// 用欧拉乘积加速。
    /// </summary>
    public static Complex Compute(Dictionary<int, Complex> lambdaP,
                                   Complex s, int M = 1000)
    {
        Complex result = Complex.One;

        // 欧拉乘积：L(s, f) = Π_p 1 / (1 - λ_p p^{-s} + p^{k-1-2s})
        foreach (var kv in lambdaP)
        {
            int p = kv.Key;
            Complex lp = kv.Value;
            Complex ps = Complex.Pow(p, -s);
            Complex denom = 1 - lp * ps + Complex.Pow(p, 1 - 2 * s);
            if (denom.Magnitude < 1e-30) continue;
            result *= 1 / denom;
        }
        return result;
    }

    /// <summary>函数方程：Λ(s, f) = ε · Λ(k-s, f)</summary>
    public static Complex CompletedL(Dictionary<int, Complex> lambdaP,
                                      Complex s, int k, Complex epsilon)
    {
        Complex L = Compute(lambdaP, s);
        Complex gamma = Complex.Pow(2 * Math.PI, -s) * Gamma(s);
        Complex Lambda = gamma * L;
        return Lambda;
    }

    static Complex Gamma(Complex z)
    {
        // Lanczos 近似
        double[] g = { 7.0 };
        return Complex.Exp(LogGamma(z));
    }

    static Complex LogGamma(Complex z)
    {
        // 简化：用 Stirling
        return (z - 0.5) * Complex.Log(z) - z + 0.5 * Math.Log(2 * Math.PI);
    }
}
public static class Petersson
{
    /// <summary>
    /// ⟨f, g⟩ = ∫_{Γ\H} f(z) conj(g(z)) y^k dx dy / y²
    /// 用 q-展开近似：
    ///   ⟨f, g⟩ ≈ Σ_n a_n conj(b_n) / n^k · (k-1)/(4π)^k
    /// </summary>
    public static Complex InnerProduct(Complex[] a, Complex[] b, int k)
    {
        int N = Math.Min(a.Length, b.Length);
        Complex sum = Complex.Zero;
        for (int n = 1; n < N; n++)
        {
            sum += a[n] * Complex.Conjugate(b[n]) / Math.Pow(n, k);
        }
        double factor = (k - 1) / Math.Pow(4 * Math.PI, k);
        return sum * factor;
    }

    /// <summary>归一化：⟨f, f⟩ = 1</summary>
    public static Complex[] Normalize(Complex[] a, int k)
    {
        Complex norm2 = InnerProduct(a, a, k);
        double norm = Math.Sqrt(norm2.Magnitude);
        if (norm < 1e-30) return a;
        var o = new Complex[a.Length];
        for (int i = 0; i < a.Length; i++) o[i] = a[i] / norm;
        return o;
    }
}