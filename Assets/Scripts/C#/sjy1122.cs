using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector3 = UnityEngine.Vector3;
using HeckeAlgebra1 = HeckeAlgebra.HeckeAlgebra;
public class sjy1122 : MonoBehaviour
{
    public float rp;
    public float a;
    public float d2;
    public List<Vector3> v3s;//v3s就是更新的v3集
    public List<Vector3> F1F2s;
    public Quaternion[] quaternions;
    public Complex t45;
    public Complex t30;
    public Quaternion q;
    public int[][] M_Zs;
    void Start()
    {
        Complex complex = new Complex(0, 1);
        float[] w = new float[v3s.Count];
      
        
       
       
       

        Complex[] s = new Complex[v3s.Count];
        Complex[] taus = new Complex[v3s.Count];
        
        // 数据就由角度 - 模变换矩阵 - 概率
        
        // int[][] → List<(a,b,c,d)>
        var Mseq = new List<(int a, int b, int c, int d)>();
        foreach (var m in M_Zs)
            Mseq.Add((m[0], m[1], m[2], m[3]));
        var dMs = new List<(int a, int b, int c, int d)>();
        for (int k = 1; k < Mseq.Count; k++)
        {
            var dM = ModMatrix.Mul(Mseq[k], ModMatrix.Inverse(Mseq[k - 1]));
            dMs.Add(dM);
        }



    }
    

}


/// <summary>
/// Hecke 筛子：从 M_Z 序列提取生成元，用 Hecke 关系检验，
/// 并递推补全到目标长度。
///
/// 数学流程：
///   1. M_Z^(k) → ΔM_k = M_Z^(k) · M_Z^(k-1)^{-1}       （相邻比值）
///   2. ΔM_k → λ_n                                        （矩阵特征值）
///   3. Hecke 关系 T_m T_n = Σ d^{k-1} T_{mn/d²}          （筛子）
///   4. ΔM_k → 唯一生成元 ΔM*                             （模式提取）
///   5. ΔM* → M_Z^(k) = ΔM*^k · M_Z^(0)                  （递推）
///   6. M_Z^(k) → τ_k = M_Z^(k) · T30                     （转 τ）
/// </summary>
public static class HeckeSieve
{
    // ============================================================
    // 结果容器
    // ============================================================
    public class Result
    {
        public bool ok;
        public string note = "";

        // 输入
        public List<(int a, int b, int c, int d)> M_input = new();

        // 中间结果
        public List<(int a, int b, int c, int d)> dMs = new();
        public Dictionary<int, Complex> lambdas = new();
        public bool heckeOk;
        public double heckeResidual;
        public int heckePairsChecked;

        // 生成元
        public (int a, int b, int c, int d) deltaM_star;

        // 输出
        public List<(int a, int b, int c, int d)> M_full = new();
        public Complex[] tauSeq;
    }

    // ============================================================
    // 主入口
    // ============================================================
    /// <summary>
    /// 从 M_Z 序列筛出生成元并递推补全。
    /// </summary>
    /// <param name="M_Zs">输入的模变换矩阵序列，每个是 int[4] = {a,b,c,d}</param>
    /// <param name="T30">参考 τ（用于 M_Z · T30 = τ）</param>
    /// <param name="N_target">目标序列长度（默认 100）</param>
    /// <param name="weight">Hecke 权 k（默认 1，因子 d^{k-1} = 1）</param>
    /// <param name="tol">Hecke 关系容差（默认 1e-6）</param>
    /// <param name="useGlobalLambda">true = 用全部 λ 检验；false = 只用素数处的 λ</param>
    public static Result Sieve(
        int[][] M_Zs,
        Complex T30,
        int N_target = 100,
        int weight = 1,
        double tol = 1e-6,
        bool useGlobalLambda = false)
    {
        var R = new Result();

        // ---- 0. 输入校验 ----
        if (M_Zs == null || M_Zs.Length < 2)
        {
            R.note = "需要至少 2 个 M_Z";
            return R;
        }

        // ---- 1. int[][] → 元组 ----
        R.M_input = new List<(int, int, int, int)>(M_Zs.Length);
        foreach (var m in M_Zs)
        {
            if (m == null || m.Length != 4)
            {
                R.note = "M_Z 格式错误（必须是 int[4]）";
                return R;
            }
            R.M_input.Add((m[0], m[1], m[2], m[3]));
        }

        // ---- 2. 相邻比值 ΔM_k ----
        //   ΔM_k = M_Z^(k) · M_Z^(k-1)^{-1}
        //   满足 ΔM_k · M_Z^(k-1) = M_Z^(k)
        for (int k = 1; k < R.M_input.Count; k++)
        {
            var dM = ModMatrix.Mul(
                R.M_input[k],
                ModMatrix.Inverse(R.M_input[k - 1]));
            R.dMs.Add(dM);
        }

        // ---- 3. 提取 λ ----
        R.lambdas = ExtractLambdas(R.dMs);

        // ---- 4. Hecke 关系检验 ----
        R.heckeOk = SatisfiesHeckeRelation(
            R.lambdas, weight, tol, useGlobalLambda,
            out R.heckeResidual, out R.heckePairsChecked);

        // ---- 5. 提取生成元 ----
        R.deltaM_star = PickGenerator(R.dMs);

        // ---- 6. 递推补全 ----
        R.M_full = new List<(int, int, int, int)>(N_target);
        R.M_full.Add(R.M_input[0]);           // 初值
        for (int k = 1; k < N_target; k++)
            R.M_full.Add(ModMatrix.Mul(R.deltaM_star, R.M_full[k - 1]));

        // ---- 7. → τ 序列 ----
        R.tauSeq = new Complex[N_target];
        for (int k = 0; k < N_target; k++)
            R.tauSeq[k] = ModMatrix.Apply(R.M_full[k], T30);

        // ---- 8. 结论 ----
        R.ok = R.heckeOk;
        if (R.ok)
            R.note = $"通过 Hecke 筛子（{R.heckePairsChecked} 对检验，残差 {R.heckeResidual:E3}）";
        else
            R.note = $"Hecke 检验不通过：残差 {R.heckeResidual:E3} > {tol:E3}";

        return R;
    }

    // ============================================================
    // 步骤 3：从 ΔM 提取 λ_n
    // ============================================================
    /// <summary>
    /// 对每个 ΔM = [[a,b],[c,d]]：
    ///   - trace  tr = a + d
    ///   - det    = ad - bc = 1
    ///   - 特征值 λ 满足 λ² − tr·λ + 1 = 0
    ///   - λ = (tr ± √(tr² − 4)) / 2
    ///
    /// "n" 的提取（启发式）：
    ///   SL(2,Z) 的 Hecke 代表元是 [[a,b],[0,d]]，n = ad，tr = a+d。
    ///   一般 ΔM 是共轭，迹不变。用 n ≈ |tr| 近似。
    ///   （更严格的 n 需要用模形式理论，或让调用方显式传入）
    /// </summary>
    static Dictionary<int, Complex> ExtractLambdas(
        List<(int a, int b, int c, int d)> dMs)
    {
        var lambdas = new Dictionary<int, Complex>();

        foreach (var dM in dMs)
        {
            // 跳过恒等
            if (dM.a == 1 && dM.b == 0 && dM.c == 0 && dM.d == 1)
                continue;

            int tr = dM.a + dM.d;

            // 启发式：n = |tr|，下限 2
            int n = Math.Max(2, Math.Abs(tr));

            if (!lambdas.ContainsKey(n))
                lambdas[n] = EigenvalueOfTrace(tr, +1);
        }

        return lambdas;
    }

    /// <summary>从 trace 算 λ（det = 1）</summary>
    static Complex EigenvalueOfTrace(double tr, int sign)
    {
        double disc = tr * tr - 4;
        if (disc >= 0)
            return new Complex((tr + sign * Math.Sqrt(disc)) / 2.0, 0);
        else
            return new Complex(tr / 2.0, sign * Math.Sqrt(-disc) / 2.0);
    }

    // ============================================================
    // 步骤 4：Hecke 关系检验（筛子核心）
    // ============================================================
    /// <summary>
    /// 检验：λ_m · λ_n = Σ_{d | gcd(m,n)} d^{k-1} · λ_{mn/d²}
    /// 对字典里所有 (m, n) 对检验，取最大残差。
    /// </summary>
    
    static bool SatisfiesHeckeRelation(
        Dictionary<int, Complex> lambdas,
        int weight,
        double tol,
        bool useGlobalLambda,
        out double residual,
        out int pairsChecked)
    {
        residual = 0;
        pairsChecked = 0;

        if (lambdas.Count < 2) return true;

        // 构造 Hecke 代数
        int nMax = Math.Max(32, lambdas.Keys.Max() * 2);
        var H = new HeckeAlgebra1(weight: weight, nMax: nMax);

        // 选择检验的键
        var keys = new List<int>(lambdas.Keys);
        if (!useGlobalLambda)
        {
            // 只用素数处 λ（Hecke 关系的"种子"）
            var primes = new[] { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31 };
            keys = keys.Where(k => primes.Contains(k)).ToList();
            if (keys.Count < 2) keys = new List<int>(lambdas.Keys);
        }

        // 对每对 (m, n) 检验
        foreach (var m in keys)
            foreach (var n in keys)
            {
                if (m * n > nMax) continue;

                var expanded = H.Multiply(m, n);   // T_m T_n = Σ coeff · T_k

                // 右端：Σ coeff_k · λ_k（只累加已知的 λ_k）
                Complex rhs = Complex.Zero;
                foreach (var kv in expanded)
                {
                    if (lambdas.ContainsKey(kv.Key))
                        rhs += kv.Value * lambdas[kv.Key];
                    else
                    {
                        // 未知的 λ_k，跳过（不计入残差）
                    }
                }

                // 左端：λ_m · λ_n
                Complex lhs = lambdas[m] * lambdas[n];

                double err = (lhs - rhs).Magnitude;
                if (err > residual) residual = err;

                pairsChecked++;
            }

        return residual < tol;
    }

    // ============================================================
    // 步骤 5：从 ΔM 列表提取生成元
    // ============================================================
    /// <summary>
    /// 策略：
    ///   1. 按 trace 聚类（同一共轭类 trace 相同）
    ///   2. 取出现次数最多的 trace
    ///   3. 返回该 trace 的任意一个 ΔM
    ///
    /// 更严格的做法：
    ///   - 用 trace + det 完全确定共轭类
    ///   - 或者用 SL(2,Z) 的类函数（不变量）
    /// </summary>
    static (int a, int b, int c, int d) PickGenerator(
        List<(int a, int b, int c, int d)> dMs)
    {
        if (dMs.Count == 0) return (1, 0, 0, 1);

        // 1. 按 trace 聚类
        var byTrace = new Dictionary<int, List<(int, int, int, int)>>();
        foreach (var dM in dMs)
        {
            int tr = dM.a + dM.d;
            if (!byTrace.ContainsKey(tr))
                byTrace[tr] = new List<(int, int, int, int)>();
            byTrace[tr].Add(dM);
        }

        // 2. 找最多的 trace
        int bestTrace = 0;
        int bestCount = -1;
        foreach (var kv in byTrace)
        {
            if (kv.Value.Count > bestCount)
            {
                bestCount = kv.Value.Count;
                bestTrace = kv.Key;
            }
        }

        // 3. 返回该 trace 的第一个
        var chosen = byTrace[bestTrace][0];

        Debug.Log($"[HeckeSieve] 生成元：trace = {bestTrace}，" +
                  $"出现 {bestCount}/{dMs.Count} 次");

        return chosen;
    }

    // ============================================================
    // 工具：直接输出 M_full 和 τ
    // ============================================================
    /// <summary>把 int[][] 直接转 τ 序列（不筛选，不递推）</summary>
    public static Complex[] ToTauSeq(int[][] M_Zs, Complex T30)
    {
        var tau = new Complex[M_Zs.Length];
        for (int k = 0; k < M_Zs.Length; k++)
        {
            var M = (M_Zs[k][0], M_Zs[k][1], M_Zs[k][2], M_Zs[k][3]);
            tau[k] = ModMatrix.Apply(M, T30);
        }
        return tau;
    }

    /// <summary>验证每个 M_Z 都是合法 SL(2,Z)</summary>
    public static bool ValidateInput(int[][] M_Zs, out string error)
    {
        error = "";
        if (M_Zs == null) { error = "null 输入"; return false; }

        for (int k = 0; k < M_Zs.Length; k++)
        {
            if (M_Zs[k] == null || M_Zs[k].Length != 4)
            {
                error = $"M_Z[{k}] 不是 int[4]";
                return false;
            }
            var (a, b, c, d) = (M_Zs[k][0], M_Zs[k][1], M_Zs[k][2], M_Zs[k][3]);
            if (a * d - b * c != 1)
            {
                error = $"M_Z[{k}] det ≠ 1: ad-bc = {a * d - b * c}";
                return false;
            }
        }
        return true;
    }
}